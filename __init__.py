"""H3 上下文解码：把上一段的尾部 latent 拼到本段前面，作为视频 VAE 解码的上下文。

MiniMax H3 的视频 VAE 按块解码（每块 7 个 latent token，块间 5 帧交叉淡化），块与块之间没有状态。
接力生成时，段 N 的开头是 Motion Context 钉住的上一段尾部（默认 22 帧），交付前要裁掉。
单独解码段 N 时，接缝后面的新帧只能看到"本段自己重画的钉住头"作为左侧上下文。
本节点改为解码 [上一段尾部 N 帧 latent] + [本段去掉钉住头后的 latent]，再裁掉前 N 帧：
新帧的左侧上下文变成上一段真实的尾部，解码分块与"整条拼接后一次解码"完全重合，
同时保留按段解码的结构（重抽某段只重解码那段）。

接缝色调补偿沿用 MiniMaxH3ToneCompensate 的 frame_shift 口径：
用本段钉住头的最后一帧对比上一段成片的最后一帧，估出每通道的偏移，整段减掉。
因为先裁后解码时钉住头已经不在，这里另外单独解码钉住头来当探针。
"""

import torch

try:  # 以 ComfyUI 里的实时定义为准，内置常量只是兜底
    from comfy.ldm.minimax.model import FRAME_PER_TOKEN as _LIVE
    FRAMES_PER_TOKEN = tuple(int(x) for x in _LIVE)
except Exception:
    FRAMES_PER_TOKEN = (1, 4, 4, 4, 4)          # H3 视频 latent：每 5 个 token 对应 17 帧
TOKENS_PER_GROUP = len(FRAMES_PER_TOKEN)
CONTEXT_FRAMES = ["22", "5", "39", "56"]         # 能换算成整数个 token 的帧数，与 Motion Context 的 context_length 一致


def _pixel_frames(tokens):
    """tokens 个视频 latent token 覆盖的像素帧数。"""
    return sum(FRAMES_PER_TOKEN[k % TOKENS_PER_GROUP] for k in range(tokens))


def _tokens_for_frames(frames):
    """恰好覆盖 frames 像素帧所需的 token 数（22 帧 → 7 个 token）；覆盖不到就报错。"""
    covered, tokens = 0, 0
    while covered < frames:
        covered += FRAMES_PER_TOKEN[tokens % TOKENS_PER_GROUP]
        tokens += 1
    if covered != frames or frames < 1:
        raise ValueError("上下文帧数换算不成整数个 latent token（可用：%s），收到 %d" % (", ".join(CONTEXT_FRAMES), frames))
    return tokens


def _video_stream(latent):
    """取出 H3 AV latent 的视频流 [B,24,T,H,W]；普通 4D/5D 视频 latent 也可以。"""
    samples = latent["samples"]
    if getattr(samples, "is_nested", False):
        samples = list(samples.unbind())[0]
    elif isinstance(samples, (tuple, list)):
        samples = samples[0]
    if not torch.is_tensor(samples):
        raise ValueError("H3上下文解码：latent 里没有视频张量")
    if samples.ndim == 4:
        samples = samples.unsqueeze(0)
    if samples.ndim != 5:
        raise ValueError("H3上下文解码：视频 latent 应为 [B,C,T,H,W]，收到 %s" % (tuple(samples.shape),))
    return samples


def _to_images(pixels):
    """VAE.decode 的 [B,T,H,W,C] → [T,H,W,C]。"""
    if pixels.ndim == 5:
        pixels = pixels.reshape(-1, pixels.shape[-3], pixels.shape[-2], pixels.shape[-1])
    return pixels


class H3ContextDecode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "vae": ("VAE", {"tooltip": "H3 视频 VAE"}),
                "context_latent": ("LATENT", {"tooltip": "上一段的采样器输出（和接到 Motion Context 的 context_latent 是同一个）"}),
                "latent": ("LATENT", {"tooltip": "本段的采样器输出"}),
                "context_frames": (CONTEXT_FRAMES, {"default": "22", "tooltip": "上一段尾部取多少帧当上下文，等于 Motion Context 的 context_length（钉住头长度）"}),
                "tone_compensate": ("BOOLEAN", {"default": True, "tooltip": "按 ToneCompensate frame_shift 的口径，整段减掉接缝处的色调偏移；需要接 tone_source"}),
            },
            "optional": {
                "tone_source": ("IMAGE", {"tooltip": "上一段的成片画面，只取最后一帧估色调偏移；接 Get_段N图像 即可"}),
            },
        }

    RETURN_TYPES = ("IMAGE", "INT")
    RETURN_NAMES = ("图像", "帧数")
    FUNCTION = "decode"
    CATEGORY = "H3/后期解码"
    DESCRIPTION = "把上一段尾部 latent 拼在本段前面一起解码，再裁掉，让接缝处的新帧看到真实的左侧上下文。输出即本段可直接交付的新帧。"

    def decode(self, vae, context_latent, latent, context_frames="22", tone_compensate=True, tone_source=None):
        frames = int(context_frames)
        steps = _tokens_for_frames(frames)
        prev_v = _video_stream(context_latent)
        cur_v = _video_stream(latent)
        if tuple(prev_v.shape[3:]) != tuple(cur_v.shape[3:]) or prev_v.shape[1] != cur_v.shape[1]:
            raise ValueError("H3上下文解码：两段分辨率不一致，latent 无法拼接（%s 与 %s）" % (tuple(prev_v.shape), tuple(cur_v.shape)))
        if prev_v.shape[0] != cur_v.shape[0]:
            raise ValueError("H3上下文解码：两段 batch 不一致（%d 与 %d）" % (prev_v.shape[0], cur_v.shape[0]))
        if steps > prev_v.shape[2]:
            raise ValueError("H3上下文解码：上一段只有 %d 个 token，取不出 %d 帧" % (prev_v.shape[2], frames))
        if steps >= cur_v.shape[2]:
            raise ValueError("H3上下文解码：本段只有 %d 个 token，装不下 %d 帧的钉住头" % (cur_v.shape[2], frames))

        # 窗口 = [上一段尾部] + [本段去掉钉住头]；token 数与本段相同，是一个合法的 H3 latent
        window_v = torch.cat([prev_v[:, :, -steps:], cur_v[:, :, steps:]], dim=2)
        window_frames = _pixel_frames(window_v.shape[2])

        images = _to_images(vae.decode(window_v))
        if images.shape[0] != window_frames:
            raise ValueError("H3上下文解码：窗口解码出 %d 帧，预期 %d 帧" % (images.shape[0], window_frames))
        out = images[frames:].clone()
        dtype = out.dtype
        del images

        if tone_compensate and tone_source is not None:
            # 探针：单独解码本段开头（钉住头 + 后面一组 token），前两个解码块与整段单独解码时完全相同
            probe_v = cur_v[:, :, :min(cur_v.shape[2], steps + TOKENS_PER_GROUP)].contiguous()
            probe = _to_images(vae.decode(probe_v))
            channels = min(probe.shape[-1], tone_source.shape[-1])
            drift = (probe[frames - 1, :, :, :channels].float().mean(dim=(0, 1))
                     - tone_source[-1, :, :, :channels].to(probe.device).float().mean(dim=(0, 1)))
            out = out.float()
            out[..., :channels] = (out[..., :channels] - drift).clamp_(0.0, 1.0)
            out = out.to(dtype)
        return (out, out.shape[0])


NODE_CLASS_MAPPINGS = {
    "H3ContextDecode": H3ContextDecode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "H3ContextDecode": "H3 上下文解码（上一段尾部作解码上下文）",
}
