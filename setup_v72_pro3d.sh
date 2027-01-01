#!/usr/bin/env bash
# Latent Mini v7.2 — Pro 3D 增量升级脚本（Direct3D-V3 1.1 几何精修 + UltraTex 2K/4K 重绘贴图）
# 不会重新下载已有的 Pixal3D / TRELLIS.2 / Paint 权重！
# 适用：AMD Radeon Cloud 48 GB VRAM (ROCm gfx1100)，需约 33 GB (BF16) 或 20 GB (INT8) 系统盘空闲空间。
# 用法：
#   MINI_PASS="你的密码" bash /workspace/setup_v72_pro3d.sh
# 可选环境变量：
#   QUANT=bf16               默认 bf16（满血画质，~32.9 GB）；设 int8 省空间（~19.8 GB）
#   WITH_DIRECT3D_V3=1       下载 Direct3D-V3 1.1 精修模型（MIT，~11.4 GB BF16 / ~7.0 GB INT8）
#   WITH_ULTRATEX=1          下载 UltraTex 重绘模型（FLUX 非商用权重，~21.5 GB BF16 / ~12.7 GB INT8）
#   SKIP_COMFY_UPGRADE=0     设为 1 跳过升级 ComfyUI
#   RESTART_COMFY=auto       auto=仅在升级后重启；1=强制重启；0=不重启
#   FORCE_UPDATE_APP=auto    auto=不存在或非 v7.2 时更新；1=强制覆盖；0=跳过
#   COMFY_DIR=/path          自定义 ComfyUI 目录（默认自动探测 /opt/ComfyUI 或 /workspace/ComfyUI）
#   PY_BIN=/path/python      指定 ComfyUI Python（默认 /opt/venv/bin/python）
#   DEFAULT_VIEW=3d          启动后默认进入 3D 工坊

set -euo pipefail

APP_SHA="${APP_SHA:-ec76007bb80fa23255768ebc0fc9f023814e1e93}"
APP_PATH="/workspace/app.py"
APP_LOG="/workspace/app.log"
VIEWER_JS="/workspace/model-viewer.min.js"

QUANT="${QUANT:-bf16}"
if [[ "$QUANT" != "bf16" && "$QUANT" != "int8" ]]; then
  echo "❌ 不支持的 QUANT=${QUANT}（仅支持 bf16 或 int8）"
  exit 1
fi
WITH_DIRECT3D_V3="${WITH_DIRECT3D_V3:-1}"
WITH_ULTRATEX="${WITH_ULTRATEX:-1}"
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

# 1. 检查/输入登录密码（不写入脚本，且不 export 给 ComfyUI 子进程）
if [[ -z "${MINI_PASS:-}" ]]; then
  if [[ -t 0 ]]; then
    read -rsp "请输入 Latent Mini 登录密码 (MINI_PASS): " MINI_PASS
    echo
  fi
fi
if [[ -z "${MINI_PASS:-}" ]]; then
  echo "❌ 请先设置密码：MINI_PASS=\"你的密码\" bash /workspace/setup_v72_pro3d.sh"
  exit 1
fi
export -n MINI_PASS 2>/dev/null || true
export DEFAULT_VIEW

# 2. 自动识别 ComfyUI 目录与 Python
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
  "$M/diffusion_models" \
  "$M/vae" \
  "$M/clip_vision" \
  "$M/loras" \
  "$M/embeddings" \
  "$M/background_removal" \
  "${COMFY_DIR}/input/3d" \
  "${COMFY_DIR}/output/3d"

echo "=== Latent Mini v7.2 · Direct3D-V3 1.1 + UltraTex 增量升级 ==="
echo "COMFY_DIR        : ${COMFY_DIR}"
echo "PY_BIN           : ${PY_BIN}"
echo "QUANT            : ${QUANT}"
echo "DIRECT3D_V3 1.1  : ${WITH_DIRECT3D_V3}"
echo "ULTRATEX         : ${WITH_ULTRATEX}"
echo "模型盘空间 (${M}):"
df -h "$M" | tail -n 1 || true

# 检查剩余磁盘是否够用（防止下载到一半爆盘）
FREE_GB="$(df -P -BG "$M" | awk 'NR==2 {gsub(/G/,"",$4); print $4}' || echo "")"
NEED_GB=0
if [[ "$QUANT" == "int8" ]]; then
  [[ "$WITH_DIRECT3D_V3" == "1" ]] && NEED_GB=$((NEED_GB + 8))
  [[ "$WITH_ULTRATEX" == "1" ]] && NEED_GB=$((NEED_GB + 14))
else
  [[ "$WITH_DIRECT3D_V3" == "1" ]] && NEED_GB=$((NEED_GB + 13))
  [[ "$WITH_ULTRATEX" == "1" ]] && NEED_GB=$((NEED_GB + 23))
fi
if [[ "$FREE_GB" =~ ^[0-9]+$ ]]; then
  if (( FREE_GB < NEED_GB )); then
    echo "⚠ 模型盘当前剩余 ${FREE_GB} GB，低于全量下载安全阈值 ${NEED_GB} GB（若已下载部分权重可忽略，否则建议加 QUANT=int8 或清理旧权重）。"
  fi
else
  echo "⚠ 无法读取模型盘剩余空间，请确认 ${M} 至少有 ~${NEED_GB} GB 空闲。"
fi

# 3. 锁定原始 ROCm PyTorch 版本，严防 pip 直接或传递覆盖
echo "--- [0/5] 检查并锁定 ROCm PyTorch ---"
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
verify_rocm_torch

pip_install_safe() {
  local req_file="$1"
  [[ -f "$req_file" ]] || return 0
  local filtered rc=0
  filtered="$(mktemp)"
  grep -viE '^\s*(#|$|-r\b|--requirement\b|-i\b|--index-url\b|--extra-index-url\b|-f\b|--find-links\b|--trusted-host\b|(torch|torchvision|torchaudio|triton|pytorch-triton-rocm|xformers|comfyui-workflow-templates)([<>=!~ \[-]|$))' "$req_file" > "$filtered" || true
  if [[ -s "$filtered" ]]; then
    local c_args=()
    [[ -s "$TORCH_CONSTRAINTS" ]] && c_args=(-c "$TORCH_CONSTRAINTS")
    if ! "$PY_BIN" -m pip install --no-cache-dir "${c_args[@]}" -r "$filtered"; then
      echo "⚠ 默认源安装失败，尝试清华镜像重试..."
      "$PY_BIN" -m pip install --no-cache-dir -i https://pypi.tuna.tsinghua.edu.cn/simple "${c_args[@]}" -r "$filtered" || rc=$?
    fi
  fi
  rm -f "$filtered"
  return "$rc"
}

git_fetch_safe() {
  local dir="$1"
  local repo_path="$2"
  local ref="${3:-master}"
  local url_direct="https://github.com/${repo_path}.git"
  if [[ -n "$GH_PROXY" ]]; then
    if git -C "$dir" fetch --tags "${GH_PROXY}${url_direct}" "$ref" 2>/dev/null; then
      return 0
    fi
  fi
  git -C "$dir" fetch --tags "$url_direct" "$ref" 2>/dev/null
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
      echo "⚠ 镜像下载失败，清理临时分片并切换直连 huggingface.co 重试: ${label}"
      rm -f "$part"
      curl -fL --connect-timeout 15 --speed-limit 10000 --speed-time 60 --retry 3 --retry-delay 2 --progress-bar "$fallback" -o "$part"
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

# 4. 检查 ComfyUI 版本与原生节点（Direct3D-V3 需 >= 0.49.0；UltraTex 需 >= 0.46.0）
echo "--- [1/5] 检查 ComfyUI 版本与 Direct3D-V3 / UltraTex 原生节点 ---"
CUR_VER="$(read_comfy_version)"
echo "当前 ComfyUI 版本: ${CUR_VER}"

NEED_UPGRADE="$("$PY_BIN" - "$CUR_VER" "$COMFY_DIR" <<'PY' 2>/dev/null || echo "1"
import json, pathlib, sys, urllib.request
ver, comfy_dir = sys.argv[1], pathlib.Path(sys.argv[2])
def parse(v):
    nums = []
    for part in v.split("."):
        d = "".join(c for c in part if c.isdigit())
        nums.append(int(d) if d else 0)
    while len(nums) < 3:
        nums.append(0)
    return tuple(nums[:3])

ver_old = parse(ver) < (0, 49, 0)
files_missing = not (comfy_dir / "comfy_extras" / "nodes_direct3d_v3.py").is_file() or not (comfy_dir / "comfy_extras" / "nodes_ultratex.py").is_file()
nodes_missing = False
try:
    info = json.loads(urllib.request.urlopen("http://127.0.0.1:8188/object_info", timeout=4).read().decode())
    for n in ("Direct3DV3Conditioning", "Direct3DV3UpsampleStage", "Direct3DV3Decode", "UltraTexConditioning", "CreateCameraOrbit", "BakeTextureFromViews", "SplitImageChannels"):
        if not isinstance(info.get(n), dict):
            nodes_missing = True
            break
except Exception:
    pass
print("1" if (ver_old or files_missing or nodes_missing) else "0")
PY
)"

tarball_upgrade_comfy() {
  local tmpd tgz src_dir
  tmpd="$(mktemp -d)"
  tgz="${tmpd}/comfyui.tar.gz"
  local url_direct="https://github.com/Comfy-Org/ComfyUI/archive/refs/heads/master.tar.gz"
  echo "↓ 无 .git 目录，改用官方 master 源码包安全覆盖升级（保留 models/custom_nodes/input/output/user/venv）..."
  if [[ -n "$GH_PROXY" ]]; then
    if ! curl -fL --connect-timeout 15 --max-time 180 --retry 2 "${GH_PROXY}${url_direct}" -o "$tgz"; then
      rm -f "$tgz"
      curl -fL --connect-timeout 15 --max-time 180 --retry 2 "$url_direct" -o "$tgz"
    fi
  else
    curl -fL --connect-timeout 15 --max-time 180 --retry 2 "$url_direct" -o "$tgz"
  fi
  if ! tar -xzf "$tgz" -C "$tmpd"; then
    rm -rf "$tmpd"
    echo "❌ 解压 ComfyUI 源码包失败。"
    return 1
  fi
  src_dir="$(find "$tmpd" -mindepth 1 -maxdepth 1 -type d -name 'ComfyUI-*' | head -n 1)"
  if [[ -z "$src_dir" || ! -f "${src_dir}/main.py" || ! -f "${src_dir}/comfy_extras/nodes_direct3d_v3.py" ]]; then
    rm -rf "$tmpd"
    echo "❌ 下载的 ComfyUI 源码包不完整（缺少 main.py 或 nodes_direct3d_v3.py）。"
    return 1
  fi
  # Strictly remove user-data folders from extracted source so live data can never be touched
  rm -rf "${src_dir}/models" "${src_dir}/custom_nodes" "${src_dir}/input" "${src_dir}/output" "${src_dir}/user" "${src_dir}/venv" "${src_dir}/.git"
  cp -a "${src_dir}/." "${COMFY_DIR}/"
  rm -rf "$tmpd"
  return 0
}

if [[ "$SKIP_COMFY_UPGRADE" == "1" ]]; then
  echo "⏭ 已跳过 ComfyUI 升级 (SKIP_COMFY_UPGRADE=1)"
elif [[ "$NEED_UPGRADE" == "1" ]]; then
  if [[ -d "${COMFY_DIR}/.git" ]]; then
    echo "↑ 正在升级 ComfyUI (${CUR_VER} -> 最新 master >= 0.49.0，锁定 ROCm PyTorch) ..."
    STASHED=0
    if ! git -C "$COMFY_DIR" diff --quiet 2>/dev/null || ! git -C "$COMFY_DIR" diff --cached --quiet 2>/dev/null; then
      if git -C "$COMFY_DIR" stash push -m "latent-mini-v72-backup-$(date +%s)"; then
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
        git -C "$COMFY_DIR" stash pop || echo "⚠ 恢复 stash 失败，请手动检查 git stash list"
      fi
      echo "❌ 无法拉取 ComfyUI 更新！Direct3D-V3 需要 ComfyUI >= 0.49.0。"
      exit 1
    fi
  else
    if tarball_upgrade_comfy; then
      pip_install_safe "${COMFY_DIR}/requirements.txt"
      verify_rocm_torch
      COMFY_UPGRADE_NEEDED=1
      NEW_VER="$(read_comfy_version)"
      echo "✓ ComfyUI 已通过源码包升级到: ${NEW_VER}"
    else
      echo "❌ ComfyUI 升级失败！Direct3D-V3 需要 ComfyUI >= 0.49.0。"
      exit 1
    fi
  fi
else
  echo "✓ ComfyUI 已满足 Direct3D-V3 / UltraTex 节点要求 (${CUR_VER})"
fi

# 5. 下载/更新 app.py (v7.2) 与本地 3D 预览器缓存
echo "--- [2/5] 拉取 Latent Mini v7.2 app.py ---"
NEED_APP_DL=0
if [[ "$FORCE_UPDATE_APP" == "1" || ! -s "$APP_PATH" ]]; then
  NEED_APP_DL=1
elif [[ "$FORCE_UPDATE_APP" == "auto" ]] && ! grep -q 'APP_VERSION = "v7.2"' "$APP_PATH" 2>/dev/null; then
  NEED_APP_DL=1
fi
if (( NEED_APP_DL == 1 )); then
  if ! curl -fL --connect-timeout 15 --retry 3 --retry-delay 2 "$APP_URL" -o "${APP_PATH}.part"; then
    curl -fL --connect-timeout 15 --retry 3 --retry-delay 2 "$APP_URL_FALLBACK" -o "${APP_PATH}.part"
  fi
  "$PY_BIN" -m py_compile "${APP_PATH}.part"
  mv -f "${APP_PATH}.part" "$APP_PATH"
  echo "✓ app.py (v7.2) 就绪"
else
  echo "✓ 已存在 v7.2 app.py，跳过覆盖（FORCE_UPDATE_APP=1 可强制更新）"
fi

if [[ ! -s "$VIEWER_JS" ]]; then
  if curl -fL --connect-timeout 10 --max-time 25 --retry 2 "https://cdn.jsdelivr.net/npm/@google/model-viewer@4.4.0/dist/model-viewer.min.js" -o "${VIEWER_JS}.part" 2>/dev/null; then
    if (( $(stat -c%s "${VIEWER_JS}.part" 2>/dev/null || echo 0) > 100000 )); then
      mv -f "${VIEWER_JS}.part" "$VIEWER_JS"
      echo "✓ 本地 3D 预览器已缓存: ${VIEWER_JS}"
    else
      rm -f "${VIEWER_JS}.part"
    fi
  else
    rm -f "${VIEWER_JS}.part"
  fi
fi

# 6. 下载 Direct3D-V3 1.1 & UltraTex 模型权重
echo "--- [3/5] 下载 Pro 3D 模型权重 (${QUANT^^} 模式 -> ${M}) ---"

if [[ "$WITH_DIRECT3D_V3" == "1" ]]; then
  echo ">>> Direct3D-V3 1.1 几何精修 (MIT 许可) ..."
  if [[ "$QUANT" == "int8" ]]; then
    D3D_SFX="int8_convrot"
    D3D_MIN=1450000000
  else
    D3D_SFX="bf16"
    D3D_MIN=2900000000
  fi
  for stage in 512 1024 1536; do
    dl "$M/diffusion_models/direct3d_v3_1.1_${stage}_${D3D_SFX}.safetensors" \
       "Comfy-Org/Direct3D-v3/resolve/main/diffusion_models/direct3d_v3_1.1_${stage}_${D3D_SFX}.safetensors" \
       "$D3D_MIN" "Direct3D-V3 1.1 (${stage} ${QUANT^^})"
  done
  dl "$M/clip_vision/dino_v3_vit_h_bf16.safetensors" \
     "Comfy-Org/Direct3D-v3/resolve/main/clip_vision/dino_v3_vit_h_bf16.safetensors" \
     1550000000 "DINOv3 ViT-H/16+ (BF16)"
  dl "$M/background_removal/birefnet_v2_dis5k_bf16.safetensors" \
     "Comfy-Org/BiRefNet-v2/resolve/main/background_removal/birefnet_v2_dis5k_bf16.safetensors" \
     580000000 "BiRefNet v2 DIS5K 抠图 (BF16)"
fi

if [[ "$WITH_ULTRATEX" == "1" ]]; then
  echo ">>> UltraTex 2K/4K 贴图重绘 (FLUX.2 Klein 9B，非商用权重) ..."
  if [[ "$QUANT" == "int8" ]]; then
    UT_BASE="flux-2-klein-base-9b_int8_convrot.safetensors"
    UT_MIN=9000000000
  else
    UT_BASE="flux-2-klein-base-9b_bf16.safetensors"
    UT_MIN=17500000000
  fi
  dl "$M/diffusion_models/${UT_BASE}" \
     "Comfy-Org/UltraTex/resolve/main/diffusion_models/${UT_BASE}" \
     "$UT_MIN" "FLUX.2 Klein Base 9B (${QUANT^^})"
  dl "$M/loras/flux-2-klein-9b_distill_lora_avg_rank_345_bf16.safetensors" \
     "Comfy-Org/UltraTex/resolve/main/loras/flux-2-klein-9b_distill_lora_avg_rank_345_bf16.safetensors" \
     1850000000 "FLUX.2 Klein Distill LoRA (BF16)"
  dl "$M/loras/ultratex_flux2_klein_9b_albedo_lora_bf16.safetensors" \
     "Comfy-Org/UltraTex/resolve/main/loras/ultratex_flux2_klein_9b_albedo_lora_bf16.safetensors" \
     440000000 "UltraTex Albedo LoRA (BF16)"
  dl "$M/loras/ultratex_flux2_klein_9b_metallic_roughness_lora_bf16.safetensors" \
     "Comfy-Org/UltraTex/resolve/main/loras/ultratex_flux2_klein_9b_metallic_roughness_lora_bf16.safetensors" \
     440000000 "UltraTex Metallic/Roughness LoRA (BF16)"
  dl "$M/embeddings/flux-2-klein-9b_empty_prompt.safetensors" \
     "Comfy-Org/UltraTex/resolve/main/embeddings/flux-2-klein-9b_empty_prompt.safetensors" \
     20000000 "FLUX.2 Klein 空提示词向量"
  dl "$M/vae/ultratex_flux2_vae_fp32.safetensors" \
     "Comfy-Org/UltraTex/resolve/main/vae/ultratex_flux2_vae_fp32.safetensors" \
     300000000 "UltraTex 前景感知 VAE (FP32)"
  dl "$M/background_removal/birefnet.safetensors" \
     "Comfy-Org/BiRefNet/resolve/main/background_removal/birefnet.safetensors" \
     350000000 "BiRefNet 抠图模型（复用已有）"
fi

# 7. 启动/重启 ComfyUI
echo "--- [4/5] 检查/重启 ComfyUI (8188) ---"
SHOULD_RESTART=0
if [[ "$RESTART_COMFY" == "1" ]]; then
  SHOULD_RESTART=1
elif [[ "$RESTART_COMFY" == "auto" && "$COMFY_UPGRADE_NEEDED" == "1" ]]; then
  SHOULD_RESTART=1
fi

if [[ "$SHOULD_RESTART" == "1" ]]; then
  echo "↻ 检测到 ComfyUI 已升级，正在停止旧进程以加载新节点 ..."
  OLD_PIDS="$("$PY_BIN" - "$COMFY_DIR" <<'PY' 2>/dev/null || true
import os, pathlib, sys
target = os.path.realpath(sys.argv[1])
pids = []
for p in pathlib.Path("/proc").iterdir():
    if not p.name.isdigit():
        continue
    pid = int(p.name)
    if pid == os.getpid():
        continue
    try:
        cmd = (p / "cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", "ignore")
        if "main.py" not in cmd:
            continue
        cwd = os.path.realpath(str(p / "cwd"))
        if cwd == target or target in cmd:
            pids.append(str(pid))
    except Exception:
        pass
print(" ".join(pids))
PY
)"
  if [[ -n "$OLD_PIDS" ]]; then
    echo "  停止 PID: ${OLD_PIDS}"
    kill -TERM $OLD_PIDS 2>/dev/null || true
    for _ in $(seq 1 20); do
      ALIVE=0
      for pid in $OLD_PIDS; do
        kill -0 "$pid" 2>/dev/null && ALIVE=1
      done
      (( ALIVE == 0 )) && break
      sleep 1
    done
    for pid in $OLD_PIDS; do
      kill -0 "$pid" 2>/dev/null && kill -KILL "$pid" 2>/dev/null || true
    done
    sleep 1
  fi
fi

if ! curl -sf --max-time 2 http://127.0.0.1:8188/system_stats >/dev/null 2>&1; then
  if command -v comfyui-start >/dev/null 2>&1 && [[ "$COMFY_DIR" == "/opt/ComfyUI" ]]; then
    echo ">>> 启动 ComfyUI (comfyui-start) ..."
    HF_ENDPOINT="${HF_ENDPOINT:-$HF_MIRROR}" nohup comfyui-start > /workspace/comfy-start.log 2>&1 < /dev/null &
  else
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

# 8. 重启 Latent Mini v7.2（仅对 app.py 注入 MINI_PASS，不泄露到 ComfyUI）
echo "--- [5/5] 启动 Latent Mini v7.2 (127.0.0.1:7860, DEFAULT_VIEW=${DEFAULT_VIEW}) ---"
pkill -f "python.*${APP_PATH}" 2>/dev/null || true
for _ in $(seq 1 10); do
  if ! pgrep -f "python.*${APP_PATH}" >/dev/null 2>&1; then
    break
  fi
  sleep 1
done
MINI_PASS="$MINI_PASS" HF_ENDPOINT="${HF_ENDPOINT:-$HF_MIRROR}" nohup "$PY_BIN" "$APP_PATH" > "$APP_LOG" 2>&1 < /dev/null &
UI_CODE="ERR"
for _ in $(seq 1 10); do
  UI_CODE=$(curl -s -o /dev/null -w "%{http_code}" --max-time 2 http://127.0.0.1:7860/ || echo "ERR")
  [[ "$UI_CODE" == "200" ]] && break
  sleep 2
done
COMFY_CODE=$(curl -s -o /dev/null -w "%{http_code}" --max-time 3 http://127.0.0.1:8188/system_stats || echo "ERR")

echo "=== v7.2 升级完成 ==="
echo "UI    (7860): ${UI_CODE}  (期望 200)"
echo "Comfy (8188): ${COMFY_CODE}  (期望 200)"
if [[ "$COMFY_CODE" == "200" ]]; then
  "$PY_BIN" - <<'PY' 2>/dev/null || true
import json, urllib.request
try:
    info = json.loads(urllib.request.urlopen("http://127.0.0.1:8188/object_info", timeout=6).read().decode())
except Exception:
    info = {}
for node in (
    "Direct3DV3Conditioning",
    "Direct3DV3UpsampleStage",
    "Direct3DV3Decode",
    "UltraTexConditioning",
    "CreateCameraOrbit",
    "RenderMesh",
    "BakeTextureFromViews",
    "ConditioningLoader",
    "EmptyFlux2LatentImage",
    "Load3DAdvanced",
    "Get3DComponents",
    "UnwrapMesh",
    "SplitImageChannels",
    "ResizeAndPadImage",
    "ApplyTextureToMesh",
    "SaveGLB",
):
    ok = isinstance(info.get(node), dict)
    print(f"  节点 {node}: {'✓' if ok else '✗'}")
PY
fi
echo "模型盘剩余空间:"
df -h "$M" | tail -n 1 || true
if [[ "$UI_CODE" != "200" || "$COMFY_CODE" != "200" ]]; then
  echo "❌ 服务健康检查未全部返回 200，请查看 /workspace/app.log 或 /workspace/comfy-start.log"
  exit 1
fi
echo "若隧道已断开，在终端执行：rc-tunnel expose --port 7860"
