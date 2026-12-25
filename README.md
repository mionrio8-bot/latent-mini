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
