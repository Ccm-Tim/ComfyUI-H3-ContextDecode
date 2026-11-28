# ComfyUI-H3-ContextDecode（H3 上下文解码）

MiniMax H3 多段接力生成工作流的后期解码节点：把上一段的尾部 latent 拼在本段前面一起解码，再裁掉，
让接缝处的新帧看到"真实的左侧上下文"，输出即本段可直接交付的画面。

## 解决什么问题

H3 的视频 VAE 按 latent 块解码（每块 7 个 latent token，块间交叉淡化），块与块之间没有状态。
多段接力生成时，每段开头有一段从上一段延续过来的"钉住头"（默认 22 帧），交付前要裁掉。
如果每段单独解码，接缝后面的新帧只能看到"本段自己重画的钉住头"作为左侧上下文；
本节点改用上一段的**真实尾部 latent** 做解码上下文，接缝过渡更自然。

工作方式与"把所有段拼成一整条再解码"等价——已用 ComfyUI 真实的 H3 分块/交叉淡化代码验证：
窗口解码（上一段尾部 + 本段去钉住头）的输出与整条拼接解码**逐位相同**，同时保留按段解码的结构
（重抽某段只需重解码那一段，每段仍可单独出片）。

## 节点说明

**H3 上下文解码**

| 输入 | 说明 |
|---|---|
| `vae` | H3 视频 VAE |
| `context_latent` | 上一段的采样器输出（AV latent，与接到 Motion Context 的 context_latent 是同一个） |
| `latent` | 本段的采样器输出 |
| `tone_source`（可选） | 上一段的成片画面，只取最后一帧估色调偏移；接上一段的最终图像即可 |
| `context_frames` | 上一段尾部取多少帧做上下文（5 / 22 / 39 / 56），与 Motion Context 的 context_length 保持一致（默认 22） |
| `tone_compensate` | 按 ToneCompensate（frame_shift）相同的口径校正接缝色调：本段钉住头末帧 对比 上一段成片末帧，整段减去每通道偏移 |

输出：`图像`（本段去掉钉住头后的全部帧，可直接合成视频）、`帧数`。

## 兼容性

- 需要 ComfyUI 自带 MiniMax H3 支持的版本（实测 ComfyUI 0.46.4 / 前端 1.59.6）；
- 接受 H3 采样器输出的嵌套 AV latent（视频 + 音频双流），也接受纯视频 latent；
- 两段分辨率 / batch 不一致、上下文帧数超出上一段长度等情况会直接报错提示，不做静默降级；
- 无额外依赖（仅 ComfyUI 自带的 torch）。

## 安装

放到 `ComfyUI/custom_nodes/` 下，重启 ComfyUI 即可：

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/Ccm-Tim/ComfyUI-H3-ContextDecode.git
```

节点位于 `H3/后期解码` 分类，名称：**H3 上下文解码（上一段尾部作解码上下文）**。

## 自检

仓库外的自检脚本（跑 ComfyUI 真实的 H3 VAE 分块代码 + 确定性替身解码器，纯 CPU）验证三件事：
窗口解码与整条拼接解码逐位相同、与本段单独解码只差接缝后 17 帧、色调偏移口径与
ToneCompensate 一致。ComfyUI 更新后可重跑自检确认前提仍然成立。

## 许可

MIT
