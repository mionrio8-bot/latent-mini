# Latent Mini v4

轻量、手机友好的 ComfyUI 单文件极简网页工作台（纯 Python 3 标准库，零额外依赖）。

支持模型：
- **Anima Turbo v1.2b**（文生图 / 图生图）
- **MOSS-Image**（文生图 / 图生图 + 默认关闭的 `8步 DMD` / `4步 Turbo` 加速 LoRA 开关）
- **Qwen-Image-2.1**（文生图 / 参考图指令改图 + 默认关闭的 `8步 Turbo` 加速 LoRA 开关）

内置功能：
- 可选登录密码锁（启动时设置环境变量 `MINI_PASS` 即可开启）
- 常驻步数 / CFG 快捷栏
- 内置 **LoRA 广场 & 管理**（直链下载 / ModelScope 仓库下载 / ModelScope & Civitai 搜索 / 进度条 / 一键选用与删除）

## 快速更新 & 启动

```bash
curl -fsSL https://raw.githubusercontent.com/mionrio8-bot/latent-mini/main/app.py -o /workspace/app.py
```

```bash
pkill -f "/workspace/app.py"; sleep 1
```

带密码锁启动（把 `你的密码` 换成你自己的密码）：

```bash
MINI_PASS="你的密码" nohup python3 /workspace/app.py > /workspace/app.log 2>&1 &
```

*(注：`app.py` 仅包含纯界面与代理代码，不包含任何密钥、密码或个人图片。)*

## v5 新增：🧪 训 LoRA 专区（MOSS-Image-SFT）

- 新增顶栏 `🧪 训 LoRA` 标签（同样受 `MINI_PASS` 保护，零额外端口）：有序批量传图 / `.zip` 压缩包（含同名 `.txt`）、触发词批量标注、按图数自动填参（含手动微调）、一键释放显存并调用 `KohakuMossTrainer`（W7900D ROCm 验证参数 + 自动检测 fused `qkv`）、实时进度与 SVG Loss 曲线、自动导出至 `ComfyUI/models/loras/` 与一键清理缓存。
- MOSS 生图页新增默认关闭的 `额外 / 自训 LoRA` 挂载选项。

## v5.1 新增：🌸 SDXL / ILL 底模支持

- 生图页新增 `🌸 SDXL/ILL` 标签（2×2 移动端网格），自动扫描 `ComfyUI/models/checkpoints/`（优先选中 `ZUKI`/`Illustrious`/`ILL`/`WAI`），走 `CheckpointLoaderSimple` + `CLIPSetLastLayer(-2)` + `LoraLoader`（同步 UNet 与 Text Encoder），支持文生图/图生图与正反向 Danbooru 标签。

## v5.2 新增：⚡ Z-Image Turbo & 🎨 Krea 2 Turbo

- 生图页升级为 6 标签网格（移动端 2×3、桌面端 3×2），新增：
  - **⚡ Z-Image Turbo**（Apache 2.0，原生中英双语）：`UNETLoader` → `ModelSamplingAuraFlow(shift=3.0)` → `CLIPLoader(lumina2)` + `ConditioningZeroOut` + `EmptySD3LatentImage`，默认 `8步 / CFG 1.0 / res_multistep / simple`。
  - **🎨 Krea 2 Turbo**（复用 Anima 的 `qwen_image_vae.safetensors`）：`UNETLoader` → `CLIPLoader(krea2)` + `ConditioningZeroOut` + `EmptyLatentImage`，默认 `8步 / CFG 1.0 / euler / simple`。
- `start.sh` 支持 `WITH_ZIMAGE=1/0` 与 `WITH_KREA2=1/0`，默认断点续传下载 BF16 版本（适配 W7900D `gfx1100`）。

