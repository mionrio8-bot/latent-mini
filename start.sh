#!/usr/bin/env bash
# Latent Mini v6.1.1 一键复活脚本（适配 AMD Radeon Cloud / PyTorch 2.12 + ComfyUI 0.45）
# 分工：
#   - 持久盘 /workspace (25 GB)：app.py、start.sh、my_loras/、train_datasets/
#   - 系统盘 /opt/ComfyUI/models (上限 190 GB)：Anima + ZUKI v6.0 + MOSS (+ Edit LoRA) + Z-Image Turbo + Krea 2 Turbo (可选 RAW) + Hunyuan3D-2mv
# 用法：
#   MINI_PASS="你的密码" bash /workspace/start.sh
# 可选环境变量：
#   WITH_MOSS=0          跳过下载 MOSS-Image-SFT 全家桶
#   WITH_MOSS_EDIT=0     跳过下载 MOSS 参考图改图 LoRA (~297 MB)
#   WITH_ZIMAGE=0        跳过下载 Z-Image Turbo (~20.7 GB)
#   WITH_KREA2=0         跳过下载 Krea 2 Turbo (~35.2 GB，复用 Anima VAE)
#   WITH_KREA2_RAW=1     额外下载 Krea 2 RAW 精修原版 (~26.3 GB，复用 Qwen3-VL-4B 与 Anima VAE)
#   WITH_HY3D_MV=0       跳过下载 Hunyuan3D-2mv 多视图转 3D 白模模型 (~4.93 GB)
#   FORCE_UPDATE_APP=1   强制重新拉取最新 app.py
#   COMFY_DIR=/path      自定义 ComfyUI 目录（默认自动探测 /opt/ComfyUI 或 /workspace/ComfyUI）

set -euo pipefail

APP_SHA="${APP_SHA:-56d74166b186b6b918a8b5fd8b2a4f1a09e363de}"
APP_URL="https://gh-proxy.org/https://raw.githubusercontent.com/mionrio8-bot/latent-mini/${APP_SHA}/app.py"
APP_PATH="/workspace/app.py"
APP_LOG="/workspace/app.log"
MY_LORAS_DIR="/workspace/my_loras"
WITH_MOSS="${WITH_MOSS:-1}"
WITH_MOSS_EDIT="${WITH_MOSS_EDIT:-1}"
WITH_ZIMAGE="${WITH_ZIMAGE:-1}"
WITH_KREA2="${WITH_KREA2:-1}"
WITH_KREA2_RAW="${WITH_KREA2_RAW:-0}"
WITH_HY3D_MV="${WITH_HY3D_MV:-1}"
FORCE_UPDATE_APP="${FORCE_UPDATE_APP:-0}"
HF_MIRROR="${HF_MIRROR:-https://hf-mirror.com}"

# 1. 检查/输入登录密码（不写入脚本）
if [[ -z "${MINI_PASS:-}" ]]; then
  if [[ -t 0 ]]; then
    read -rsp "请输入 Latent Mini 登录密码 (MINI_PASS): " MINI_PASS
    echo
  fi
fi
if [[ -z "${MINI_PASS:-}" ]]; then
  echo "❌ 请先设置密码：MINI_PASS=\"你的密码\" bash /workspace/start.sh"
  exit 1
fi
export MINI_PASS

# 2. 自动识别 ComfyUI 目录
if [[ -z "${COMFY_DIR:-}" ]]; then
  if [[ -d /opt/ComfyUI/models ]]; then
    COMFY_DIR="/opt/ComfyUI"
  elif [[ -d /workspace/ComfyUI/models ]]; then
    COMFY_DIR="/workspace/ComfyUI"
  else
    echo "❌ 未找到 ComfyUI/models 目录，请通过 COMFY_DIR=/path 指定。"
    exit 1
  fi
fi
export COMFY_DIR
M="${COMFY_DIR}/models"

mkdir -p \
  "$M/checkpoints" \
  "$M/diffusion_models" \
  "$M/text_encoders" \
  "$M/vae" \
  "$M/loras" \
  "$MY_LORAS_DIR" \
  /workspace/train_datasets

echo "=== Latent Mini v6.1.1 一键启动 ==="
echo "COMFY_DIR      : ${COMFY_DIR}"
echo "WITH_MOSS      : ${WITH_MOSS}"
echo "WITH_MOSS_EDIT : ${WITH_MOSS_EDIT}"
echo "WITH_ZIMAGE    : ${WITH_ZIMAGE}"
echo "WITH_KREA2     : ${WITH_KREA2}"
echo "WITH_KREA2_RAW : ${WITH_KREA2_RAW}"
echo "WITH_HY3D_MV   : ${WITH_HY3D_MV}"
echo "持久盘空间:"
df -h /workspace | tail -n 1 || true

# 3. 工具函数：断点续传 + 校验最小体积 + 原子落盘
dl() {
  local dest="$1"
  local url="$2"
  local min_bytes="$3"
  local label="$4"

  if [[ -f "$dest" ]]; then
    local cur_size
    cur_size=$(stat -c%s "$dest" 2>/dev/null || echo 0)
    if (( cur_size >= min_bytes )); then
      echo "✓ 已存在，跳过: ${label} ($(numfmt --to=iec-i --suffix=B "$cur_size" 2>/dev/null || echo "${cur_size}B"))"
      return 0
    fi
    echo "⚠ 文件偏小 (${cur_size}B)，重新下载: ${label}"
    rm -f "$dest"
  fi

  echo "↓ 下载中: ${label}"
  local part="${dest}.part"
  curl -fL -C - --retry 3 --retry-delay 2 --progress-bar "$url" -o "$part"

  local got_size
  got_size=$(stat -c%s "$part" 2>/dev/null || echo 0)
  if (( got_size < min_bytes )); then
    echo "❌ 下载异常，文件过小 (${got_size}B < ${min_bytes}B): ${label}"
    rm -f "$part"
    exit 1
  fi
  mv -f "$part" "$dest"
  echo "✓ 完成: ${label}"
}

# 4. 下载/更新 app.py 到持久盘
if [[ "$FORCE_UPDATE_APP" == "1" || ! -s "$APP_PATH" ]]; then
  echo "↓ 拉取 Latent Mini app.py (${APP_SHA:0:7}) ..."
  curl -fL --retry 3 --retry-delay 2 "$APP_URL" -o "${APP_PATH}.part"
  python3 -m py_compile "${APP_PATH}.part"
  mv -f "${APP_PATH}.part" "$APP_PATH"
  echo "✓ app.py 就绪"
else
  echo "✓ 已存在，跳过: ${APP_PATH}（如需更新加 FORCE_UPDATE_APP=1）"
fi

# 5. 下载模型到系统盘（不含 Qwen-Image-2.1）
echo "--- [1/5] Anima Turbo v1.2b (~5.3 GB) ---"
dl "$M/diffusion_models/anima-turbo-v1.2b.safetensors" \
   "${HF_MIRROR}/circlestone-labs/Anima/resolve/main/split_files/diffusion_models/anima-turbo-v1.2b.safetensors" \
   3500000000 "Anima Turbo v1.2b DiT"
dl "$M/text_encoders/qwen_3_06b_base.safetensors" \
   "${HF_MIRROR}/circlestone-labs/Anima/resolve/main/split_files/text_encoders/qwen_3_06b_base.safetensors" \
   1000000000 "Anima Qwen3-0.6B Text Encoder"
dl "$M/vae/qwen_image_vae.safetensors" \
   "${HF_MIRROR}/circlestone-labs/Anima/resolve/main/split_files/vae/qwen_image_vae.safetensors" \
   200000000 "Anima VAE"

echo "--- [2/5] ZUKI v6.0 SDXL/ILL (~7.1 GB) ---"
dl "$M/checkpoints/zukiCuteILL_v60.safetensors" \
   "${HF_MIRROR}/John6666/zuki-cute-ill-v60-sdxl/resolve/main/zukiCuteILL_v60.safetensors" \
   6500000000 "ZUKI Cute ILL v6.0 Checkpoint"

if [[ "$WITH_MOSS" == "1" ]]; then
  echo "--- [3/5] MOSS-Image-SFT BF16 + 加速 LoRA (~32 GB) ---"
  dl "$M/diffusion_models/moss_image_sft_bf16.safetensors" \
     "${HF_MIRROR}/Comfy-Org/MOSS-Image/resolve/main/diffusion_models/moss_image_sft_bf16.safetensors" \
     9500000000 "MOSS-Image-SFT BF16 DiT"
  dl "$M/text_encoders/qwen3.5_9b_bf16.safetensors" \
     "${HF_MIRROR}/Comfy-Org/MOSS-Image/resolve/main/text_encoders/qwen3.5_9b_bf16.safetensors" \
     18000000000 "MOSS Qwen3.5-9B BF16 Text Encoder"
  dl "$M/vae/flux2-vae.safetensors" \
     "${HF_MIRROR}/Comfy-Org/MOSS-Image/resolve/main/vae/flux2-vae.safetensors" \
     300000000 "FLUX.2 VAE (MOSS)"
  dl "$M/loras/moss_sft_8step_dmd.safetensors" \
     "${HF_MIRROR}/lodestones/MOSS-Image-SFT-8-steps-dmd/resolve/main/lora.safetensors" \
     500000000 "MOSS 8-step DMD LoRA"
  dl "$M/loras/moss_sft_4step_v2.safetensors" \
     "${HF_MIRROR}/akhaliq/MOSS-Image-SFT-4-steps/resolve/main/moss_image_sft_4step_v2.0.safetensors" \
     500000000 "MOSS 4-step Turbo v2 LoRA"
  if [[ "$WITH_MOSS_EDIT" == "1" ]]; then
    dl "$M/loras/moss_image_edit_lora_rank_64_bf16.safetensors" \
       "${HF_MIRROR}/Comfy-Org/MOSS-Image/resolve/main/loras/moss_image_edit_lora_rank_64_bf16.safetensors" \
       250000000 "MOSS-Image Edit LoRA (~297 MB)"
  fi
else
  echo "--- [3/5] 已跳过 MOSS-Image-SFT (WITH_MOSS=0) ---"
fi

if [[ "$WITH_ZIMAGE" == "1" ]]; then
  echo "--- [4/5] Z-Image Turbo BF16 (~20.7 GB) ---"
  dl "$M/diffusion_models/z_image_turbo_bf16.safetensors" \
     "${HF_MIRROR}/Comfy-Org/Z-Image-Turbo/resolve/main/split_files/diffusion_models/z_image_turbo_bf16.safetensors" \
     11000000000 "Z-Image Turbo BF16 DiT"
  dl "$M/text_encoders/qwen_3_4b.safetensors" \
     "${HF_MIRROR}/Comfy-Org/Z-Image-Turbo/resolve/main/split_files/text_encoders/qwen_3_4b.safetensors" \
     7000000000 "Z-Image Qwen3-4B Text Encoder"
  dl "$M/vae/ae.safetensors" \
     "${HF_MIRROR}/Comfy-Org/Z-Image-Turbo/resolve/main/split_files/vae/ae.safetensors" \
     300000000 "FLUX.1 VAE (Z-Image)"
else
  echo "--- [4/5] 已跳过 Z-Image Turbo (WITH_ZIMAGE=0) ---"
fi

if [[ "$WITH_KREA2" == "1" ]]; then
  echo "--- [5/5] Krea 2 Turbo BF16 (~35.2 GB，复用 Anima VAE) ---"
  dl "$M/diffusion_models/krea2_turbo_bf16.safetensors" \
     "${HF_MIRROR}/Comfy-Org/Krea-2/resolve/main/diffusion_models/krea2_turbo_bf16.safetensors" \
     24000000000 "Krea 2 Turbo BF16 DiT"
  dl "$M/text_encoders/qwen3vl_4b_bf16.safetensors" \
     "${HF_MIRROR}/Comfy-Org/Krea-2/resolve/main/text_encoders/qwen3vl_4b_bf16.safetensors" \
     8000000000 "Krea 2 Qwen3-VL-4B BF16 Text Encoder"
  dl "$M/vae/qwen_image_vae.safetensors" \
     "${HF_MIRROR}/circlestone-labs/Anima/resolve/main/split_files/vae/qwen_image_vae.safetensors" \
     200000000 "Qwen Image VAE (Krea 2)"
else
  echo "--- [5/5] 已跳过 Krea 2 Turbo (WITH_KREA2=0) ---"
fi

if [[ "$WITH_KREA2_RAW" == "1" ]]; then
  echo "--- [可选] Krea 2 RAW 精修原版 BF16 (~26.3 GB，复用 Qwen3-VL-4B 与 Anima VAE) ---"
  dl "$M/diffusion_models/krea2_raw_bf16.safetensors" \
     "${HF_MIRROR}/Comfy-Org/Krea-2/resolve/main/diffusion_models/krea2_raw_bf16.safetensors" \
     24000000000 "Krea 2 RAW BF16 DiT"
  dl "$M/text_encoders/qwen3vl_4b_bf16.safetensors" \
     "${HF_MIRROR}/Comfy-Org/Krea-2/resolve/main/text_encoders/qwen3vl_4b_bf16.safetensors" \
     8000000000 "Krea 2 Qwen3-VL-4B BF16 Text Encoder"
  dl "$M/vae/qwen_image_vae.safetensors" \
     "${HF_MIRROR}/circlestone-labs/Anima/resolve/main/split_files/vae/qwen_image_vae.safetensors" \
     200000000 "Qwen Image VAE (Krea 2)"
fi

if [[ "$WITH_HY3D_MV" == "1" ]]; then
  echo "--- [可选] Hunyuan3D-2mv 多视图转 3D 白模 (~4.93 GB) ---"
  dl "$M/checkpoints/hunyuan3d-dit-v2-mv_fp16.safetensors" \
     "${HF_MIRROR}/Comfy-Org/Hunyuan-3D-2.0/resolve/main/split_files/hunyuan3d-dit-v2-mv_fp16.safetensors" \
     4500000000 "Hunyuan3D-2mv FP16 (三视图转 .glb 白模)"
else
  echo "--- [可选] 已跳过 Hunyuan3D-2mv (WITH_HY3D_MV=0) ---"
fi

# 6. 自动把持久盘 /workspace/my_loras/ 里的自存 LoRA 软链进 ComfyUI
shopt -s nullglob
linked=0
for f in "$MY_LORAS_DIR"/*.safetensors; do
  ln -sf "$f" "$M/loras/$(basename "$f")"
  linked=$((linked + 1))
done
shopt -u nullglob
if (( linked > 0 )); then
  echo "✓ 已关联 ${linked} 个持久盘自存 LoRA (/workspace/my_loras -> loras/)"
fi

# 7. 启动 ComfyUI（如尚未在线）
if ! curl -sf --max-time 2 http://127.0.0.1:8188/system_stats >/dev/null 2>&1; then
  if command -v comfyui-start >/dev/null 2>&1; then
    echo ">>> 启动 ComfyUI (comfyui-start) ..."
    HF_ENDPOINT="${HF_ENDPOINT:-$HF_MIRROR}" nohup comfyui-start > /workspace/comfy-start.log 2>&1 < /dev/null &
    for _ in $(seq 1 45); do
      if curl -sf --max-time 2 http://127.0.0.1:8188/system_stats >/dev/null 2>&1; then
        break
      fi
      sleep 2
    done
  else
    echo "⚠ 未找到 comfyui-start，请确认 ComfyUI 已手动在 8188 端口启动。"
  fi
fi

# 8. 重启 Latent Mini v6.1.1
echo ">>> 启动 Latent Mini v6.1.1 (127.0.0.1:7860) ..."
pkill -f "/workspace/app.py" 2>/dev/null || true
sleep 1
nohup python3 "$APP_PATH" > "$APP_LOG" 2>&1 < /dev/null &
sleep 2

UI_CODE=$(curl -s -o /dev/null -w "%{http_code}" --max-time 3 http://127.0.0.1:7860/ || echo "ERR")
COMFY_CODE=$(curl -s -o /dev/null -w "%{http_code}" --max-time 3 http://127.0.0.1:8188/system_stats || echo "ERR")

echo "=== 启动完成 ==="
echo "UI    (7860): ${UI_CODE}  (期望 200)"
echo "Comfy (8188): ${COMFY_CODE}  (期望 200)"
echo "下一步在终端执行：rc-tunnel expose --port 7860"
