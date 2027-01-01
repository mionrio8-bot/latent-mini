#!/usr/bin/env bash
# Latent Mini v7.0 — 专精 3D 建模工坊一键部署脚本（AMD Radeon Cloud / ROCm 48 GB VRAM）
# 分工：
#   - 持久盘 /workspace (25 GB)：app.py、start_3d.sh、model-viewer.min.js（可选缓存）
#   - 系统盘 /opt/ComfyUI (上限 190 GB)：升级 ComfyUI >= 0.48.0、ComfyUI-3D-rocm、3D 模型权重（零 2D 冗余）
# 默认引擎优先级（满血 BF16）：
#   1. Pixal3D 多视图 + 单图 (BF16, 学术/非商用)
#   2. TRELLIS.2 单图 (BF16, MIT 可商用)
#   3. 可选 fallback: Hunyuan3D-2mv 白模 (WITH_HY3D_MV=1) + Hunyuan3D-2.1 Paint 重上色（首次运行自动下 ~9 GB）
# 用法：
#   MINI_PASS="你的密码" bash /workspace/start_3d.sh
# 可选环境变量：
#   QUANT=bf16             默认 bf16（48GB 满血画质）；设 int8 下载量化版（体积减半）
#   WITH_PIXAL3D_MV=1      下载 Pixal3D 多视图模型（默认 1）
#   WITH_PIXAL3D=1         下载 Pixal3D 单图模型 + MoGe 视角估计（默认 1）
#   WITH_TRELLIS2=1        下载 TRELLIS.2 单图模型（默认 1）
#   WITH_HY3D_MV=0         额外下载 Hunyuan3D-2mv 旧版白模兜底（默认 0）
#   SKIP_COMFY_UPGRADE=0   设为 1 跳过升级 ComfyUI
#   RESTART_COMFY=auto     auto=仅在升级/新装节点后重启；1=强制重启；0=不重启
#   FORCE_UPDATE_APP=auto  auto=不存在或低于 v7.0 时更新；1=强制覆盖；0=跳过
#   COMFY_DIR=/path        自定义 ComfyUI 目录（默认自动探测 /opt/ComfyUI 或 /workspace/ComfyUI）
#   PY_BIN=/path/python    指定 ComfyUI 使用的 Python（默认自动探测 /opt/venv/bin/python 或 python3）
#   DEFAULT_VIEW=3d        启动后默认打开的页面（默认 3d）

set -euo pipefail

APP_SHA="${APP_SHA:-2e52b14c6ff03c3e63f66106b24431a4333c9601}"
APP_PATH="/workspace/app.py"
APP_LOG="/workspace/app.log"
VIEWER_JS="/workspace/model-viewer.min.js"

QUANT="${QUANT:-bf16}"
WITH_PIXAL3D_MV="${WITH_PIXAL3D_MV:-1}"
WITH_PIXAL3D="${WITH_PIXAL3D:-1}"
WITH_TRELLIS2="${WITH_TRELLIS2:-1}"
WITH_HY3D_MV="${WITH_HY3D_MV:-0}"
SKIP_COMFY_UPGRADE="${SKIP_COMFY_UPGRADE:-0}"
RESTART_COMFY="${RESTART_COMFY:-auto}"
FORCE_UPDATE_APP="${FORCE_UPDATE_APP:-auto}"
DEFAULT_VIEW="${DEFAULT_VIEW:-3d}"
HF_MIRROR="${HF_MIRROR:-https://hf-mirror.com}"
HF_MIRROR="${HF_MIRROR%/}"
GH_PROXY="${GH_PROXY:-https://gh-proxy.org}"
if [[ -n "$GH_PROXY" ]]; then
  GH_PROXY="${GH_PROXY%/}/"
fi
APP_URL="${GH_PROXY}https://raw.githubusercontent.com/mionrio8-bot/latent-mini/${APP_SHA}/app.py"
APP_URL_FALLBACK="https://raw.githubusercontent.com/mionrio8-bot/latent-mini/${APP_SHA}/app.py"

COMFY_UPGRADE_NEEDED=0
NODES_UPDATED=0

# 1. 检查/输入登录密码（不写入脚本）
if [[ -z "${MINI_PASS:-}" ]]; then
  if [[ -t 0 ]]; then
    read -rsp "请输入 Latent Mini 登录密码 (MINI_PASS): " MINI_PASS
    echo
  fi
fi
if [[ -z "${MINI_PASS:-}" ]]; then
  echo "❌ 请先设置密码：MINI_PASS=\"你的密码\" bash /workspace/start_3d.sh"
  exit 1
fi
export MINI_PASS DEFAULT_VIEW

# 2. 自动识别 ComfyUI 目录与 Python 环境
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

if [[ -z "${PY_BIN:-}" ]]; then
  if [[ -x /opt/venv/bin/python ]]; then
    PY_BIN="/opt/venv/bin/python"
  elif [[ -x "${COMFY_DIR}/venv/bin/python" ]]; then
    PY_BIN="${COMFY_DIR}/venv/bin/python"
  else
    PY_BIN="$(command -v python3)"
  fi
fi

mkdir -p \
  "$M/checkpoints" \
  "$M/diffusion_models" \
  "$M/vae" \
  "$M/clip_vision" \
  "$M/background_removal" \
  "$M/geometry_estimation" \
  "${COMFY_DIR}/custom_nodes" \
  "${COMFY_DIR}/input" \
  "${COMFY_DIR}/output/3d" \
  /workspace/my_loras

echo "=== Latent Mini v7.0 · 3D 工坊一键启动 ==="
echo "COMFY_DIR       : ${COMFY_DIR}"
echo "PY_BIN          : ${PY_BIN}"
echo "QUANT           : ${QUANT}"
echo "PIXAL3D_MV/1V   : ${WITH_PIXAL3D_MV} / ${WITH_PIXAL3D}"
echo "TRELLIS2        : ${WITH_TRELLIS2}"
echo "HY3D_MV (兜底)  : ${WITH_HY3D_MV}"
echo "持久盘空间 (/workspace):"
df -h /workspace | tail -n 1 || true
echo "模型盘空间 (${M}):"
df -h "$M" | tail -n 1 || true

# 记录并锁死原始 ROCm PyTorch 版本，严防 pip 直接或传递覆盖
echo "--- [0/6] 检查 ROCm PyTorch 环境 ---"
TORCH_INFO="$("$PY_BIN" -c 'import torch; print(torch.__version__, getattr(torch.version, "hip", None), torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NO_GPU")' 2>/dev/null || echo "TORCH_CHECK_FAILED")"
echo "PyTorch (升级前): ${TORCH_INFO}"

TORCH_CONSTRAINTS="$(mktemp)"
trap 'rm -f "$TORCH_CONSTRAINTS"' EXIT
"$PY_BIN" -c '
import importlib.metadata as im
for pkg in ("torch", "torchvision", "torchaudio", "triton", "pytorch-triton-rocm", "xformers"):
    try:
        v = im.version(pkg)
        print(f"{pkg}=={v}")
    except Exception:
        pass
' > "$TORCH_CONSTRAINTS" 2>/dev/null || true

verify_rocm_torch() {
  local after
  if ! after="$("$PY_BIN" -c 'import torch; ok = bool(getattr(torch.version, "hip", None)) and torch.cuda.is_available(); print(torch.__version__, getattr(torch.version, "hip", None), torch.cuda.is_available()); raise SystemExit(0 if ok else 2)' 2>/dev/null)"; then
    echo "❌ ROCm GPU 校验失败！PyTorch 可能被替换或损坏，已中止以防进一步污染环境。"
    exit 1
  fi
  echo "PyTorch (校验)  : ${after}"
}

pip_install_safe() {
  local req_file="$1"
  [[ -f "$req_file" ]] || return 0
  local filtered
  filtered="$(mktemp)"
  grep -viE '^\s*(#|$|-r\b|--requirement\b|-i\b|--index-url\b|--extra-index-url\b|-f\b|--find-links\b|--trusted-host\b|(torch|torchvision|torchaudio|triton|pytorch-triton-rocm|xformers)([<>=!~ \[]|$))' "$req_file" > "$filtered" || true
  if [[ -s "$filtered" ]]; then
    local c_args=()
    [[ -s "$TORCH_CONSTRAINTS" ]] && c_args=(-c "$TORCH_CONSTRAINTS")
    if ! "$PY_BIN" -m pip install --no-cache-dir "${c_args[@]}" -r "$filtered"; then
      echo "⚠ 默认源安装失败，尝试清华镜像重试..."
      "$PY_BIN" -m pip install --no-cache-dir -i https://pypi.tuna.tsinghua.edu.cn/simple "${c_args[@]}" -r "$filtered"
    fi
  fi
  rm -f "$filtered"
}

git_fetch_safe() {
  local dir="$1"
  local repo_path="$2"
  local ref="${3:-master}"
  local url_direct="https://github.com/${repo_path}.git"
  if [[ -n "$GH_PROXY" ]]; then
    local url_proxy="${GH_PROXY}${url_direct}"
    if git -C "$dir" fetch --tags "$url_proxy" "$ref" 2>/dev/null; then
      return 0
    fi
  fi
  git -C "$dir" fetch --tags "$url_direct" "$ref" 2>/dev/null
}

git_clone_safe() {
  local repo_path="$1"
  local dest="$2"
  local url_direct="https://github.com/${repo_path}.git"
  if [[ -n "$GH_PROXY" ]]; then
    if git clone --depth 1 "${GH_PROXY}${url_direct}" "$dest"; then
      return 0
    fi
    rm -rf "$dest"
  fi
  git clone --depth 1 "$url_direct" "$dest"
}

dl() {
  local dest="$1"
  local rel_hf="$2"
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

  local part="${dest}.part"
  local primary="${HF_MIRROR}/${rel_hf}"
  local fallback="https://huggingface.co/${rel_hf}"
  echo "↓ 下载中: ${label}"
  if ! curl -fL -C - --connect-timeout 15 --speed-limit 10000 --speed-time 60 --retry 3 --retry-delay 2 --progress-bar "$primary" -o "$part"; then
    if [[ "$primary" != "$fallback" ]]; then
      echo "⚠ 镜像下载失败，切换直连 huggingface.co 重试: ${label}"
      curl -fL -C - --connect-timeout 15 --speed-limit 10000 --speed-time 60 --retry 3 --retry-delay 2 --progress-bar "$fallback" -o "$part"
    else
      exit 1
    fi
  fi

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

read_comfy_version() {
  "$PY_BIN" - "$COMFY_DIR" <<'PY' 2>/dev/null || echo "0.0.0"
import pathlib, re, sys
p = pathlib.Path(sys.argv[1]) / "comfyui_version.py"
t = p.read_text(encoding="utf-8") if p.exists() else ""
m = re.search(r'__version__\s*=\s*["\']([^"\']+)', t)
print(m.group(1) if m else "0.0.0")
PY
}

# 3. 检查并升级 ComfyUI 到 >= 0.48.0（原生 Pixal3D / TRELLIS.2 / RemeshMesh / Save3DAdvanced 必需）
echo "--- [1/6] 检查 ComfyUI 版本（需 >= 0.48.0） ---"
CUR_VER="$(read_comfy_version)"
echo "当前 ComfyUI 版本: ${CUR_VER}"

NEED_UPGRADE="$("$PY_BIN" - "$CUR_VER" <<'PY' 2>/dev/null || echo "1"
import sys
def parse(v):
    nums = []
    for part in v.split("."):
        d = "".join(c for c in part if c.isdigit())
        nums.append(int(d) if d else 0)
    while len(nums) < 3:
        nums.append(0)
    return tuple(nums[:3])
print("1" if parse(sys.argv[1]) < (0, 48, 0) else "0")
PY
)"

if [[ "$SKIP_COMFY_UPGRADE" == "1" ]]; then
  echo "⏭ 已跳过 ComfyUI 升级 (SKIP_COMFY_UPGRADE=1)"
elif [[ "$NEED_UPGRADE" == "1" ]]; then
  if [[ -d "${COMFY_DIR}/.git" ]]; then
    echo "↑ 正在升级 ComfyUI (${CUR_VER} -> 最新 >= 0.48.0，锁定 ROCm PyTorch) ..."
    STASHED=0
    if ! git -C "$COMFY_DIR" diff --quiet 2>/dev/null || ! git -C "$COMFY_DIR" diff --cached --quiet 2>/dev/null; then
      if git -C "$COMFY_DIR" stash push -m "latent-mini-auto-backup-$(date +%s)"; then
        STASHED=1
      fi
    fi
    if git_fetch_safe "$COMFY_DIR" "Comfy-Org/ComfyUI" "master"; then
      git -C "$COMFY_DIR" checkout --detach FETCH_HEAD
      pip_install_safe "${COMFY_DIR}/requirements.txt"
      verify_rocm_torch
      COMFY_UPGRADE_NEEDED=1
      NEW_VER="$(read_comfy_version)"
      echo "✓ ComfyUI 已升级到: ${NEW_VER}"
      if (( STASHED == 1 )); then
        echo "ℹ 你之前的 ComfyUI 本地改动已暂存在 git stash list 中。"
      fi
    else
      if (( STASHED == 1 )); then
        git -C "$COMFY_DIR" stash pop || echo "⚠ 恢复 stash 失败，请手动执行 git -C ${COMFY_DIR} stash pop"
      fi
      echo "⚠ 无法拉取 ComfyUI 更新，继续使用当前版本 (${CUR_VER})。注意：Pixal3D/TRELLIS.2 原生节点需要 >= 0.48.0。"
    fi
  else
    echo "⚠ ${COMFY_DIR} 不是 Git 仓库，跳过自动升级。"
  fi
else
  echo "✓ ComfyUI 版本已满足 >= 0.48.0 (${CUR_VER})"
fi

# 4. 安装 TwelveNights/ComfyUI-3D-rocm（含 Hunyuan3D-2.1 Paint 重上色节点，零 CUDA 编译）
echo "--- [2/6] 安装 ComfyUI-3D-rocm ---"
NODE_DIR="${COMFY_DIR}/custom_nodes/ComfyUI-3D-rocm"
if [[ ! -d "$NODE_DIR/.git" ]]; then
  echo "↓ 克隆 TwelveNights/ComfyUI-3D-rocm ..."
  git_clone_safe "TwelveNights/ComfyUI-3D-rocm" "$NODE_DIR"
  pip_install_safe "${NODE_DIR}/requirements.txt"
  verify_rocm_torch
  NODES_UPDATED=1
  echo "✓ ComfyUI-3D-rocm 安装完成"
else
  echo "✓ 已存在 ComfyUI-3D-rocm，跳过克隆"
  if [[ -f "${NODE_DIR}/requirements.txt" ]]; then
    "$PY_BIN" -c 'import trimesh, xatlas, diffusers' >/dev/null 2>&1 || {
      echo "↓ 补齐 ComfyUI-3D-rocm 缺失依赖 ..."
      pip_install_safe "${NODE_DIR}/requirements.txt"
      verify_rocm_torch
      NODES_UPDATED=1
    }
  fi
fi

# 5. 下载/更新 app.py (v7.0) 与本地可选 3D 预览引擎
echo "--- [3/6] 拉取 Latent Mini v7.0 app.py ---"
NEED_APP_DL=0
if [[ "$FORCE_UPDATE_APP" == "1" || ! -s "$APP_PATH" ]]; then
  NEED_APP_DL=1
elif [[ "$FORCE_UPDATE_APP" == "auto" ]] && ! grep -q 'APP_VERSION = "v7.1"' "$APP_PATH" 2>/dev/null; then
  NEED_APP_DL=1
fi
if (( NEED_APP_DL == 1 )); then
  if ! curl -fL --connect-timeout 15 --retry 3 --retry-delay 2 "$APP_URL" -o "${APP_PATH}.part"; then
    curl -fL --connect-timeout 15 --retry 3 --retry-delay 2 "$APP_URL_FALLBACK" -o "${APP_PATH}.part"
  fi
  "$PY_BIN" -m py_compile "${APP_PATH}.part"
  mv -f "${APP_PATH}.part" "$APP_PATH"
  echo "✓ app.py (v7.0) 就绪"
else
  echo "✓ 已存在 v7.0 app.py，跳过覆盖（如需强制更新加 FORCE_UPDATE_APP=1）"
fi

# 可选：把 @google/model-viewer 缓存到持久盘（~1 MB），手机端离线也能交互旋转预览 .glb
if [[ ! -s "$VIEWER_JS" ]]; then
  echo "↓ 尝试缓存内置 3D 预览器 (model-viewer.min.js, ~1 MB，失败不影响主功能) ..."
  if curl -fL --connect-timeout 10 --max-time 25 --retry 2 "https://cdn.jsdelivr.net/npm/@google/model-viewer@4.4.0/dist/model-viewer.min.js" -o "${VIEWER_JS}.part" 2>/dev/null; then
    if (( $(stat -c%s "${VIEWER_JS}.part" 2>/dev/null || echo 0) > 100000 )); then
      mv -f "${VIEWER_JS}.part" "$VIEWER_JS"
      echo "✓ 本地 3D 预览器已缓存，手机直连零 CDN 依赖！"
    else
      rm -f "${VIEWER_JS}.part"
    fi
  else
    rm -f "${VIEWER_JS}.part"
    echo "⚠ 跳过本地预览器缓存（前端会自动走 CDN 或提供外部网页/下载兜底）"
  fi
else
  echo "✓ 已存在本地 3D 预览器缓存: ${VIEWER_JS}"
fi

# 6. 下载 3D 模型栈到系统盘（零 2D 大模型冗余）
echo "--- [4/6] 下载 3D 模型栈 (${QUANT^^} 模式 -> ${M}) ---"
if [[ "$QUANT" == "int8" ]]; then
  P3D_MV_FILE="pixal3d_multiview_int8_convrot.safetensors"
  P3D_MV_MIN=4800000000
  P3D_SV_FILE="pixal3d_int8_convrot.safetensors"
  P3D_SV_MIN=4800000000
  TR2_FILE="trellis_2_int8_convrot.safetensors"
  TR2_MIN=4500000000
else
  P3D_MV_FILE="pixal3d_multiview_bf16.safetensors"
  P3D_MV_MIN=9000000000
  P3D_SV_FILE="pixal3d_bf16.safetensors"
  P3D_SV_MIN=9000000000
  TR2_FILE="trellis_2_bf16.safetensors"
  TR2_MIN=8500000000
fi

NEED_SHARED=0
if [[ "$WITH_PIXAL3D_MV" == "1" || "$WITH_PIXAL3D" == "1" || "$WITH_TRELLIS2" == "1" ]]; then
  NEED_SHARED=1
fi

if (( NEED_SHARED == 1 )); then
  echo ">>> 共享编码器与 VAE (~3.5 GB) ..."
  dl "$M/vae/trellis_2_shape_vae_bf16.safetensors" \
     "Comfy-Org/TRELLIS.2/resolve/main/vae/trellis_2_shape_vae_bf16.safetensors" \
     850000000 "TRELLIS.2 Shape VAE (BF16)"
  dl "$M/vae/trellis_2_texture_vae_bf16.safetensors" \
     "Comfy-Org/TRELLIS.2/resolve/main/vae/trellis_2_texture_vae_bf16.safetensors" \
     750000000 "TRELLIS.2 Texture VAE (BF16)"
  dl "$M/clip_vision/dino_v3_L_naf_fp32.safetensors" \
     "Comfy-Org/Pixal3D/resolve/main/clip_vision/dino_v3_L_naf_fp32.safetensors" \
     900000000 "DINOv3-L + NAF CLIP Vision (FP32)"
  dl "$M/background_removal/birefnet.safetensors" \
     "Comfy-Org/BiRefNet/resolve/main/background_removal/birefnet.safetensors" \
     350000000 "BiRefNet 自动抠图模型"
fi

if [[ "$WITH_PIXAL3D_MV" == "1" ]]; then
  dl "$M/diffusion_models/${P3D_MV_FILE}" \
     "Comfy-Org/Pixal3D/resolve/main/diffusion_models/${P3D_MV_FILE}" \
     "$P3D_MV_MIN" "Pixal3D 多视图主模型 (${QUANT^^})"
fi

if [[ "$WITH_PIXAL3D" == "1" ]]; then
  dl "$M/diffusion_models/${P3D_SV_FILE}" \
     "Comfy-Org/Pixal3D/resolve/main/diffusion_models/${P3D_SV_FILE}" \
     "$P3D_SV_MIN" "Pixal3D 单图主模型 (${QUANT^^})"
  dl "$M/geometry_estimation/moge_2_vitl_normal_fp16.safetensors" \
     "Comfy-Org/MoGe/resolve/main/geometry_estimation/moge_2_vitl_normal_fp16.safetensors" \
     500000000 "MoGe-2 相机视角/法线估计 (FP16)"
fi

if [[ "$WITH_TRELLIS2" == "1" ]]; then
  dl "$M/diffusion_models/${TR2_FILE}" \
     "Comfy-Org/TRELLIS.2/resolve/main/diffusion_models/${TR2_FILE}" \
     "$TR2_MIN" "TRELLIS.2 单图主模型 (${QUANT^^}, MIT 可商用)"
fi

if [[ "$WITH_HY3D_MV" == "1" ]]; then
  dl "$M/checkpoints/hunyuan3d-dit-v2-mv_fp16.safetensors" \
     "Comfy-Org/Hunyuan-3D-2.0/resolve/main/split_files/hunyuan3d-dit-v2-mv_fp16.safetensors" \
     4500000000 "Hunyuan3D-2mv 旧版白模兜底 (FP16)"
fi

# 7. 启动或重启 ComfyUI（使 0.48+ 与 ComfyUI-3D-rocm 生效）
echo "--- [5/6] 检查/启动 ComfyUI (8188) ---"
SHOULD_RESTART=0
if [[ "$RESTART_COMFY" == "1" ]]; then
  SHOULD_RESTART=1
elif [[ "$RESTART_COMFY" == "auto" && ( "$COMFY_UPGRADE_NEEDED" == "1" || "$NODES_UPDATED" == "1" ) ]]; then
  SHOULD_RESTART=1
fi

if [[ "$SHOULD_RESTART" == "1" ]]; then
  echo "↻ 检测到 ComfyUI 或 3D 插件已更新，重启 ComfyUI ..."
  pkill -f "python.*${COMFY_DIR}/main.py" 2>/dev/null || pkill -f "main.py.*--port 8188" 2>/dev/null || true
  sleep 2
fi

if ! curl -sf --max-time 2 http://127.0.0.1:8188/system_stats >/dev/null 2>&1; then
  if command -v comfyui-start >/dev/null 2>&1 && [[ "$COMFY_DIR" == "/opt/ComfyUI" ]]; then
    echo ">>> 启动 ComfyUI (comfyui-start) ..."
    HF_ENDPOINT="${HF_ENDPOINT:-$HF_MIRROR}" nohup comfyui-start > /workspace/comfy-start.log 2>&1 < /dev/null &
  else
    [[ "$COMFY_DIR" != "/opt/ComfyUI" ]] && echo "ℹ 使用自定义 COMFY_DIR=${COMFY_DIR} 直接启动 main.py"
    echo ">>> 启动 ComfyUI (${PY_BIN} ${COMFY_DIR}/main.py) ..."
    HF_ENDPOINT="${HF_ENDPOINT:-$HF_MIRROR}" nohup "$PY_BIN" "${COMFY_DIR}/main.py" --listen 127.0.0.1 --port 8188 > /workspace/comfy-start.log 2>&1 < /dev/null &
  fi
  for _ in $(seq 1 60); do
    if curl -sf --max-time 2 http://127.0.0.1:8188/system_stats >/dev/null 2>&1; then
      break
    fi
    sleep 2
  done
fi

# 8. 启动 Latent Mini v7.0（默认进入 3D 工坊）
echo "--- [6/6] 启动 Latent Mini v7.0 (127.0.0.1:7860, DEFAULT_VIEW=${DEFAULT_VIEW}) ---"
pkill -f "python.*${APP_PATH}" 2>/dev/null || true
sleep 1
HF_ENDPOINT="${HF_ENDPOINT:-$HF_MIRROR}" nohup "$PY_BIN" "$APP_PATH" > "$APP_LOG" 2>&1 < /dev/null &
UI_CODE="ERR"
for _ in $(seq 1 10); do
  UI_CODE=$(curl -s -o /dev/null -w "%{http_code}" --max-time 2 http://127.0.0.1:7860/ || echo "ERR")
  [[ "$UI_CODE" == "200" ]] && break
  sleep 2
done
COMFY_CODE=$(curl -s -o /dev/null -w "%{http_code}" --max-time 3 http://127.0.0.1:8188/system_stats || echo "ERR")

echo "=== 启动完成 ==="
echo "UI    (7860): ${UI_CODE}  (期望 200)"
echo "Comfy (8188): ${COMFY_CODE}  (期望 200)"
if [[ "$COMFY_CODE" == "200" ]]; then
  "$PY_BIN" - <<'PY' 2>/dev/null || true
import json, urllib.request
try:
    info = json.loads(urllib.request.urlopen("http://127.0.0.1:8188/object_info", timeout=5).read().decode())
except Exception:
    info = {}
for node in (
    "Pixal3DMultiViewConditioning",
    "Pixal3DConditioning",
    "Trellis2Conditioning",
    "Trellis2ShapeStage",
    "RemeshMesh",
    "Hunyuan3DPaintLoaderROCm",
    "Hunyuan3DPaintROCm",
    "Save3DAdvanced",
    "SaveGLB",
):
    ok = isinstance(info.get(node), dict)
    print(f"  节点 {node}: {'✓' if ok else '✗'}")
PY
fi
echo "模型盘剩余空间:"
df -h "$M" | tail -n 1 || true
echo "下一步在终端执行：rc-tunnel expose --port 7860"
