#!/usr/bin/env python3
"""Latent Mini v7.2 — 3D Studio (Pixal3D + TRELLIS.2 + Direct3D-V3 1.1 + UltraTex + Hy3D Paint ROCm) + image gen + LoRA web UI."""
from __future__ import annotations

import base64
import binascii
import codecs
import hmac
import ipaddress
import json
import math
import mimetypes
import os
import random
import re
import secrets
import shutil
import signal
import socket
import struct
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

APP_VERSION = "v7.2"
HOST = os.environ.get("HOST", "127.0.0.1")
PORT = int(os.environ.get("PORT", "7860"))
COMFY_URL = os.environ.get("COMFY_URL", "http://127.0.0.1:8188").rstrip("/")
COMFY_DIR = os.environ.get("COMFY_DIR", "/workspace/ComfyUI")
GEN_TIMEOUT = float(os.environ.get("GEN_TIMEOUT", "420"))
GEN_3D_TIMEOUT = float(os.environ.get("GEN_3D_TIMEOUT", "1800"))
MINI_PASS = os.environ.get("MINI_PASS", "")
DEFAULT_VIEW = os.environ.get("DEFAULT_VIEW", "3d").strip().lower()
if DEFAULT_VIEW not in ("gen", "3d", "lora", "train"):
    DEFAULT_VIEW = "3d"
VIEWER_JS_PATH = os.environ.get("VIEWER_JS_PATH", "/workspace/model-viewer.min.js")
TRAIN_DIR = os.environ.get("TRAIN_DIR", "/workspace/train_datasets")
MY_LORAS_DIR = os.environ.get("MY_LORAS_DIR", "/workspace/my_loras")
KM_REPO = os.environ.get("KM_REPO", "/workspace/KohakuMossTrainer")
KM_PYTHON = os.environ.get("KM_PYTHON", "/workspace/km-venv/bin/python")
KM_KOGINE = os.environ.get("KM_KOGINE", "/workspace/km-venv/bin/kogine")

MAX_BODY_BYTES = 25 * 1024 * 1024
MAX_UPLOAD_JSON_BYTES = 64 * 1024 * 1024
MAX_LORA_BYTES = 4 * 1024 * 1024 * 1024  # 4 GB single LoRA cap
MAX_UPLOAD_CHUNK_BYTES = 32 * 1024 * 1024  # 32 MB chunk cap (UI sends 8 MB)
MAX_ZIP_BYTES = 250 * 1024 * 1024
MAX_ZIP_UNCOMPRESSED = 2 * 1024 * 1024 * 1024
MAX_DATASET_IMAGES = 300
MAX_SINGLE_IMG_BYTES = 50 * 1024 * 1024
MAX_CAPTION_BYTES = 64 * 1024
MAX_SAFETENSORS_HEADER_BYTES = 64 * 1024 * 1024
MIN_TRAIN_DISK_GB = 0.8
WARN_TRAIN_DISK_GB = 2.0
MAX_REDIRECTS = 5
SESSION_TTL_SEC = 7 * 24 * 3600
SESSION_COOKIE = "lm_session"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
LORA_EXTS = {".safetensors"}
MIME_TO_EXT = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp"}
REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
BAD_FILENAME_CHARS = re.compile(r'[\x00-\x1f\x7f<>:"|?*]')
JOB_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,40}$")
ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)")
ALLOWED_TRAIN_ALGOS = {"lora", "lokr", "loha"}
ALLOWED_TRAIN_RESOLUTIONS = {512, 768, 1024}

SESSIONS: dict[str, float] = {}
SESSIONS_LOCK = threading.Lock()
DOWNLOAD_TASKS: dict[str, dict[str, Any]] = {}
TASKS_LOCK = threading.Lock()
MAX_TASKS_KEPT = 25

TRAIN_LOCK = threading.Lock()
TRAIN_PROC: subprocess.Popen[bytes] | None = None
TRAIN_STATE: dict[str, Any] = {
    "running": False,
    "phase": "idle",
    "job_id": None,
    "out_name": None,
    "step": 0,
    "total_steps": 0,
    "pct": 0,
    "loss": None,
    "lr": None,
    "grad_norm": None,
    "speed": "",
    "eta": "",
    "elapsed": "",
    "loss_history": [],
    "log_tail": [],
    "exported_file": None,
    "exported_size": 0,
    "exported_path": None,
    "error": None,
    "warning": None,
    "stop_requested": False,
    "started_at": None,
    "finished_at": None,
}

MODEL_DEFAULTS: dict[str, dict[str, Any]] = {
    "anima": {"steps": 10, "cfg": 1.0, "sampler": "euler", "scheduler": "simple", "clip_type": "stable_diffusion"},
    "moss": {"steps": 25, "cfg": 2.5, "sampler": "er_sde", "scheduler": "simple", "clip_type": "moss_image"},
    "qwen21": {"steps": 25, "cfg": 1.0, "sampler": "euler", "scheduler": "simple", "clip_type": "qwen_image"},
    "sdxl": {"steps": 28, "cfg": 5.5, "sampler": "euler_ancestral", "scheduler": "karras", "clip_type": "sdxl"},
    "zimage": {"steps": 8, "cfg": 1.0, "sampler": "res_multistep", "scheduler": "simple", "clip_type": "lumina2"},
    "krea2": {"steps": 8, "cfg": 1.0, "sampler": "euler", "scheduler": "simple", "clip_type": "krea2"},
}
ACCEL_PRESETS: dict[str, dict[str, Any]] = {
    "8step": {"label": "8步 DMD (稳)", "steps": 8, "cfg": 1.0, "sampler": "euler", "scheduler": "simple"},
    "4step": {"label": "4步 Turbo (快)", "steps": 4, "cfg": 1.0, "sampler": "euler", "scheduler": "simple"},
}
QWEN_ACCEL_PRESETS: dict[str, dict[str, Any]] = {
    "8step": {"label": "8步 Turbo", "steps": 8, "cfg": 1.0, "sampler": "euler", "scheduler": "simple"},
}
MAX_MOSS_EDIT_REFS = 4
MOSS_EDIT_LORA_FILENAME = "moss_image_edit_lora_rank_64_bf16.safetensors"
MOSS_EDIT_LORA_URL = "https://hf-mirror.com/Comfy-Org/MOSS-Image/resolve/main/loras/moss_image_edit_lora_rank_64_bf16.safetensors"
MOSS_EDIT_PRESET: dict[str, Any] = {
    "steps": 30,
    "cfg": 4.0,
    "sampler": "euler",
    "scheduler": "normal",
    "edit_format": "Moss-Image-Edit",
}
GLB_EXTS = {".glb"}
MESH_UPLOAD_EXTS = {".glb", ".gltf", ".obj", ".stl"}
MAX_MESH_UPLOAD_BYTES = 32 * 1024 * 1024  # 32 MB raw upload cap (~42.7 MB b64, leaves room for ref PNGs in 64 MB JSON body)
HY3D_MV_FILENAME = "hunyuan3d-dit-v2-mv_fp16.safetensors"
HY3D_MV_URL = "https://hf-mirror.com/Comfy-Org/Hunyuan-3D-2.0/resolve/main/split_files/hunyuan3d-dit-v2-mv_fp16.safetensors"
MAX_3D_CKPT_BYTES = 16 * 1024 * 1024 * 1024  # 16 GB cap for BF16 3D models
HY3D_OUT_SUBDIR = "latent_mini_3d"
T3D_OUT_SUBDIR = "3d"
ALLOWED_3D_ENGINES = {"pixal3d_mv", "pixal3d", "trellis2", "hy3d_mv"}
ALLOWED_3D_TEX_MODES = {"native", "paint", "mesh"}
HY3D_QUALITY_PRESETS: dict[str, dict[str, Any]] = {
    "fast": {"label": "快速草稿", "steps": 15, "octree_resolution": 192, "resolution": 3072, "cfg": 7.5},
    "std": {"label": "标准清晰", "steps": 25, "octree_resolution": 256, "resolution": 3072, "cfg": 7.5},
    "hq": {"label": "精细建模", "steps": 30, "octree_resolution": 320, "resolution": 4096, "cfg": 7.5},
    "ultra": {"label": "超精测试", "steps": 40, "octree_resolution": 512, "resolution": 4096, "cfg": 5.5},
}
T3D_QUALITY_PRESETS: dict[str, dict[str, Any]] = {
    "fast": {
        "label": "快速草稿",
        "struct_res": "32",
        "upsample_res": 1024,
        "remesh_res": 384,
        "steps_struct": 8,
        "steps_shape": 12,
        "steps_upsample": 8,
        "steps_tex": 8,
    },
    "std": {
        "label": "标准清晰",
        "struct_res": "32",
        "upsample_res": 1024,
        "remesh_res": 512,
        "steps_struct": 12,
        "steps_shape": 16,
        "steps_upsample": 12,
        "steps_tex": 12,
    },
    "hq": {
        "label": "精细建模",
        "struct_res": "32",
        "upsample_res": 1536,
        "remesh_res": 768,
        "steps_struct": 12,
        "steps_shape": 20,
        "steps_upsample": 12,
        "steps_tex": 12,
    },
    "ultra": {
        "label": "48GB 满血",
        "struct_res": "32",  # Avoid upstream Trellis2UpsampleStage 64-grid overflow (ComfyUI #16100)
        "upsample_res": 1536,
        "remesh_res": 768,
        "steps_struct": 16,
        "steps_shape": 24,
        "steps_upsample": 16,
        "steps_tex": 16,
    },
}


# ---------------------------------------------------------------------------
# Auth & Session helpers
# ---------------------------------------------------------------------------

def _auth_enabled() -> bool:
    return bool(MINI_PASS)


def _create_session() -> str:
    tok = secrets.token_urlsafe(32)
    now = time.time()
    with SESSIONS_LOCK:
        expired = [k for k, ts in SESSIONS.items() if now - ts > SESSION_TTL_SEC]
        for k in expired:
            SESSIONS.pop(k, None)
        SESSIONS[tok] = now
    return tok


def _verify_session(cookie_header: str | None) -> bool:
    if not _auth_enabled():
        return True
    if not cookie_header:
        return False
    c = SimpleCookie()
    try:
        c.load(cookie_header)
    except Exception:
        return False
    morsel = c.get(SESSION_COOKIE)
    if not morsel or not morsel.value:
        return False
    tok = morsel.value
    now = time.time()
    with SESSIONS_LOCK:
        ts = SESSIONS.get(tok)
        if ts is None or now - ts > SESSION_TTL_SEC:
            SESSIONS.pop(tok, None)
            return False
    return True


def _revoke_session(cookie_header: str | None) -> None:
    if not cookie_header:
        return
    c = SimpleCookie()
    try:
        c.load(cookie_header)
    except Exception:
        return
    morsel = c.get(SESSION_COOKIE)
    if morsel and morsel.value:
        with SESSIONS_LOCK:
            SESSIONS.pop(morsel.value, None)


# ---------------------------------------------------------------------------
# Model discovery & ComfyUI probes
# ---------------------------------------------------------------------------

def _scan_safetensors(subdir: str, comfy_dir: str | None = None) -> list[str]:
    base = os.path.join(comfy_dir or COMFY_DIR, "models", subdir)
    if not os.path.isdir(base):
        return []
    out: list[str] = []
    for root, _, files in os.walk(base):
        for name in files:
            if name.lower().endswith(".safetensors"):
                out.append(os.path.relpath(os.path.join(root, name), base).replace(os.sep, "/"))
    return sorted(out, key=str.lower)


def _pick_first(files: list[str], patterns: list[str], exclude: tuple[str, ...] = ()) -> str | None:
    lowered = [(f, f.lower()) for f in files]
    for pat in patterns:
        p = pat.lower()
        for orig, low in lowered:
            if p in low and not any(ex in low for ex in exclude):
                return orig
    return None


def _pick_prefer_bf16(files: list[str], patterns: list[str], exclude: tuple[str, ...] = ()) -> str | None:
    lowered = [(f, f.lower()) for f in files]
    for pat in patterns:
        p = pat.lower()
        matches = [orig for orig, low in lowered if p in low and not any(ex in low for ex in exclude)]
        if matches:
            for m in matches:
                if "bf16" in m.lower():
                    return m
            return matches[0]
    return None


def _match_accel(loras: list[str]) -> dict[str, dict[str, Any]]:
    f8 = _pick_first(loras, ["moss_sft_8step_dmd.safetensors", "8step", "8-step", "dmd"], ("qwen", "anima"))
    f4 = _pick_first(loras, ["moss_sft_4step_v2.safetensors", "4step", "4-step"], ("qwen", "anima"))
    return {
        "8step": {"ready": bool(f8), "file": f8, **ACCEL_PRESETS["8step"]},
        "4step": {"ready": bool(f4), "file": f4, **ACCEL_PRESETS["4step"]},
    }


def _match_qwen_accel(loras: list[str]) -> dict[str, dict[str, Any]]:
    f8 = _pick_first(loras, ["qwen_image_2.1_turbo_lora", "qwen_image_2_1_turbo_lora"])
    if not f8:
        for orig in loras:
            low = orig.lower()
            if "qwen" in low and "turbo" in low and "moss" not in low:
                f8 = orig
                break
    if not f8:
        for orig in loras:
            low = orig.lower()
            if "qwen" in low and "lightning" in low and "moss" not in low:
                f8 = orig
                break
    return {
        "8step": {"ready": bool(f8), "file": f8, **QWEN_ACCEL_PRESETS["8step"]},
    }


def _match_moss_edit(loras: list[str]) -> dict[str, Any]:
    f = _pick_prefer_bf16(
        loras,
        [MOSS_EDIT_LORA_FILENAME, "moss_image_edit", "moss-image-edit", "moss_edit", "moss-edit"],
        ("qwen", "anima", "krea"),
    )
    return {
        "ready": bool(f),
        "file": f,
        "download_url": MOSS_EDIT_LORA_URL,
        "filename": MOSS_EDIT_LORA_FILENAME,
        **MOSS_EDIT_PRESET,
    }


def _match_hy3d_mv(ckpts: list[str]) -> dict[str, Any]:
    f = _pick_first(
        ckpts,
        [
            HY3D_MV_FILENAME,
            "hunyuan3d-dit-v2-mv",
            "hunyuan3d_dit_v2_mv",
            "hy3d-dit-v2-mv",
            "hunyuan3d-2mv",
        ],
    )
    is_turbo = bool(f and "turbo" in f.lower())
    return {
        "ready": bool(f),
        "file": f,
        "is_turbo": is_turbo,
        "download_url": HY3D_MV_URL,
        "filename": HY3D_MV_FILENAME,
        "presets": HY3D_QUALITY_PRESETS,
    }


def _http_get_json(url: str, timeout: float = 2.0, headers: dict[str, str] | None = None) -> Any:
    hdrs = {"Accept": "application/json"}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, headers=hdrs)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def check_comfy_ok(comfy_url: str | None = None) -> bool:
    try:
        return isinstance(_http_get_json(f"{(comfy_url or COMFY_URL).rstrip('/')}/system_stats", 2.0), dict)
    except Exception:
        return False


def check_slg_available(comfy_url: str | None = None) -> bool:
    try:
        data = _http_get_json(f"{(comfy_url or COMFY_URL).rstrip('/')}/object_info/SkipLayerGuidanceDiTSimple", 2.0)
        return isinstance(data, dict) and bool(data)
    except Exception:
        return False


def check_qwen_edit_available(comfy_url: str | None = None) -> bool:
    try:
        data = _http_get_json(f"{(comfy_url or COMFY_URL).rstrip('/')}/object_info/TextEncodeQwenImage21", 2.0)
        return isinstance(data, dict) and bool(data)
    except Exception:
        return False


def check_moss_edit_available(comfy_url: str | None = None) -> bool:
    try:
        data = _http_get_json(f"{(comfy_url or COMFY_URL).rstrip('/')}/object_info/TextEncodeMOSSImageEdit", 2.0)
        return isinstance(data, dict) and bool(data)
    except Exception:
        return False


def check_hy3d_mv_available(comfy_url: str | None = None) -> bool:
    base = (comfy_url or COMFY_URL).rstrip("/")
    try:
        d1 = _http_get_json(f"{base}/object_info/Hunyuan3Dv2ConditioningMultiView", 2.0)
        d2 = _http_get_json(f"{base}/object_info/SaveGLB", 2.0)
        return isinstance(d1, dict) and bool(d1) and isinstance(d2, dict) and bool(d2)
    except Exception:
        return False


def check_hy3d_paint_available(comfy_url: str | None = None) -> bool:
    base = (comfy_url or COMFY_URL).rstrip("/")
    try:
        d1 = _http_get_json(f"{base}/object_info/Hunyuan3DPaintLoaderROCm", 2.0)
        d2 = _http_get_json(f"{base}/object_info/Hunyuan3DPaintROCm", 2.0)
        return isinstance(d1, dict) and bool(d1) and isinstance(d2, dict) and bool(d2)
    except Exception:
        return False


def _get_comfy_version(comfy_url: str | None = None) -> str | None:
    try:
        data = _http_get_json(f"{(comfy_url or COMFY_URL).rstrip('/')}/system_stats", 2.0)
        if isinstance(data, dict):
            sys_info = data.get("system")
            if isinstance(sys_info, dict) and sys_info.get("comfyui_version"):
                return str(sys_info["comfyui_version"])
    except Exception:
        pass
    return None


def _node_exists(class_type: str, comfy_url: str | None = None) -> bool:
    try:
        data = _http_get_json(f"{(comfy_url or COMFY_URL).rstrip('/')}/object_info/{urllib.parse.quote(class_type)}", 2.0)
        return isinstance(data, dict) and bool(data)
    except Exception:
        return False


def _node_supports_input(class_type: str, field_name: str, comfy_url: str | None = None) -> bool:
    try:
        data = _http_get_json(f"{(comfy_url or COMFY_URL).rstrip('/')}/object_info/{urllib.parse.quote(class_type)}", 2.0)
        node = data.get(class_type) if isinstance(data, dict) else None
        inp = node.get("input", {}) if isinstance(node, dict) else {}
        for bucket in ("required", "optional"):
            sec = inp.get(bucket)
            if isinstance(sec, dict) and field_name in sec:
                return True
    except Exception:
        pass
    return False


def _coerce_combo_from_options(opts: list[Any], value: int) -> int | str:
    if opts:
        if any(type(o) is int and o == value for o in opts):
            return value
        if str(value) in opts:
            return str(value)
    return str(value)


def _node_combo_options(info_map: dict[str, Any], class_type: str, field_name: str) -> list[Any]:
    node = info_map.get(class_type)
    inp = node.get("input", {}) if isinstance(node, dict) else {}
    for bucket in ("required", "optional"):
        sec = inp.get(bucket)
        if isinstance(sec, dict) and field_name in sec:
            return _extract_combo_options(sec[field_name])
    return []


def _check_3d_nodes(comfy_url: str | None = None) -> dict[str, Any]:
    base = (comfy_url or COMFY_URL).rstrip("/")
    comfy_ver = _get_comfy_version(base)
    info_map: dict[str, Any] = {}
    try:
        raw = _http_get_json(f"{base}/object_info", 5.0)
        if isinstance(raw, dict):
            info_map = raw
    except Exception:
        info_map = {}

    def has(*names: str) -> bool:
        return all(n in info_map and isinstance(info_map.get(n), dict) for n in names)

    rm_node = info_map.get("RemoveBackground") if isinstance(info_map.get("RemoveBackground"), dict) else {}
    rm_inp = rm_node.get("input", {}) if isinstance(rm_node, dict) else {}
    rm_has_res = any(isinstance(rm_inp.get(b), dict) and "resolution" in rm_inp.get(b, {}) for b in ("required", "optional"))

    return {
        "comfy_version": comfy_ver,
        "pixal3d_mv": has("Pixal3DMultiViewConditioning"),
        "pixal3d": has("Pixal3DConditioning"),
        "trellis2": has("Trellis2Conditioning"),
        "trellis_core": has(
            "EmptyTrellis2LatentStructure",
            "Trellis2ShapeStage",
            "Trellis2UpsampleStage",
            "VaeDecodeStructureTrellis2",
            "VaeDecodeShapeTrellis",
            "CFGOverride",
            "RescaleCFG",
            "ModelSamplingSD3",
        ),
        "trellis_tex": has("Trellis2TextureStage", "VaeDecodeTextureTrellis"),
        "post_mesh": has("GetMeshInfo", "RemeshMesh", "DecimateMesh", "MeshSmoothNormals", "UnwrapMesh"),
        "pbr_bake": has("BakeTextureFromVoxel", "BakeNormalMapFromMesh", "BakeAmbientOcclusion", "ApplyTextureToMesh"),
        "bg_remove": has("LoadBackgroundRemovalModel", "RemoveBackground", "ImageCropToMask"),
        "rm_has_res": rm_has_res,
        "moge": has("LoadMoGeModel", "MoGeInference", "MoGeGeometryToFOV"),
        "save_3d_adv": has("MeshToFile3D", "Save3DAdvanced"),
        "save_glb": has("SaveGLB"),
        "hy3d_mv": has("Hunyuan3Dv2ConditioningMultiView", "SaveGLB"),
        "hy3d_paint": has("Hunyuan3DPaintLoaderROCm", "Hunyuan3DPaintROCm"),
        "paint_view_res_opts": _node_combo_options(info_map, "Hunyuan3DPaintLoaderROCm", "view_resolution"),
        "paint_tex_size_opts": _node_combo_options(info_map, "Hunyuan3DPaintLoaderROCm", "texture_size"),
        "unwrap_mesh": has("UnwrapMesh"),
        "block_sparse_attn": has("BlockSparseAttention"),
        "model_attn_backend": has("ModelAttentionBackend"),
        "direct3d_v3": has(
            "Load3DAdvanced",
            "Get3DComponents",
            "CLIPVisionLoader",
            "Direct3DV3Conditioning",
            "Direct3DV3UpsampleStage",
            "Direct3DV3Decode",
            "CFGOverride",
            "KSampler",
            "RemeshMesh",
            "DecimateMesh",
            "SaveGLB",
        ),
        "ultratex": has(
            "Load3DAdvanced",
            "Get3DComponents",
            "CreateCameraOrbit",
            "RenderMesh",
            "UltraTexConditioning",
            "ConditioningLoader",
            "EmptyFlux2LatentImage",
            "LoraLoaderModelOnly",
            "VAELoader",
            "VAEDecode",
            "BakeTextureFromViews",
            "SplitImageChannels",
            "ResizeAndPadImage",
            "ApplyTextureToMesh",
            "SaveGLB",
        ),
    }


def _describe_3d_file(files: list[str], patterns: list[str], exclude: tuple[str, ...] = ()) -> dict[str, Any]:
    f = _pick_prefer_bf16(files, patterns, exclude)
    low = (f or "").lower()
    return {
        "ready": bool(f),
        "file": f,
        "precision": ("bf16" if "bf16" in low else ("int8" if "int8" in low else ("fp16" if "fp16" in low else ("fp32" if "fp32" in low else "")))),
    }


def discover_3d_stack(
    comfy_dir: str | None = None,
    comfy_url: str | None = None,
    check_remote: bool = True,
    comfy_ok: bool | None = None,
) -> dict[str, Any]:
    unets = _scan_safetensors("diffusion_models", comfy_dir)
    vaes = _scan_safetensors("vae", comfy_dir)
    clips = _scan_safetensors("clip_vision", comfy_dir)
    bgs = _scan_safetensors("background_removal", comfy_dir)
    geos = _scan_safetensors("geometry_estimation", comfy_dir)
    ckpts = _scan_safetensors("checkpoints", comfy_dir)
    loras = _scan_safetensors("loras", comfy_dir)
    embeds = _scan_safetensors("embeddings", comfy_dir)

    p3d_mv = _describe_3d_file(unets, ["pixal3d_multiview", "pixal3d_mv"])
    p3d_sv = _describe_3d_file(unets, ["pixal3d_bf16", "pixal3d_int8", "pixal3d"], ("multiview", "_mv"))
    tr2 = _describe_3d_file(unets, ["trellis_2", "trellis2"], ("vae", "shape", "texture"))
    shape_vae = _describe_3d_file(vaes, ["trellis_2_shape_vae", "trellis2_shape_vae"])
    tex_vae = _describe_3d_file(vaes, ["trellis_2_texture_vae", "trellis2_texture_vae"])
    dino = _describe_3d_file(clips, ["dino_v3_l_naf", "dino_v3_vit_l", "dino_v3", "dinov3"], ("vit_h",))
    birefnet = _describe_3d_file(bgs, ["birefnet.safetensors", "birefnet"], ("birefnet_v2",))
    birefnet_v2 = _describe_3d_file(bgs, ["birefnet_v2_dis5k", "birefnet_v2"])
    moge = _describe_3d_file(geos, ["moge_2", "moge2", "moge"])
    hy3d = _match_hy3d_mv(ckpts)

    # Pro 3D: Direct3D-V3 1.1 (prefer v1.1 bf16 -> v1.1 int8 -> v1.0 fp16/int8)
    d3d_512 = _describe_3d_file(unets, ["direct3d_v3_1.1_512", "direct3d_v3_512"], ("texture",))
    d3d_1024 = _describe_3d_file(unets, ["direct3d_v3_1.1_1024", "direct3d_v3_1024"], ("texture",))
    d3d_1536 = _describe_3d_file(unets, ["direct3d_v3_1.1_1536", "direct3d_v3_1536"], ("texture",))
    dino_h = _describe_3d_file(clips, ["dino_v3_vit_h"])

    # Pro 3D: UltraTex (FLUX.2 Klein base 9B)
    ut_base = _describe_3d_file(unets, ["flux-2-klein-base-9b", "flux2-klein-base-9b", "flux_2_klein_base_9b"])
    ut_distill = _describe_3d_file(loras, ["flux-2-klein-9b_distill_lora", "klein-9b_distill"])
    ut_albedo = _describe_3d_file(loras, ["ultratex_flux2_klein_9b_albedo_lora", "ultratex_flux2_klein_9b_lora_albedo", "ultratex_albedo"])
    ut_mr = _describe_3d_file(loras, ["ultratex_flux2_klein_9b_metallic_roughness_lora", "ultratex_flux2_mr", "ultratex_metallic_roughness"])
    ut_empty = _describe_3d_file(embeds, ["flux-2-klein-9b_empty_prompt", "klein-9b_empty_prompt"])
    ut_vae = _describe_3d_file(vaes, ["ultratex_flux2_vae"])

    online = (check_comfy_ok(comfy_url) if comfy_ok is None else bool(comfy_ok)) if check_remote else False
    nodes = _check_3d_nodes(comfy_url) if online else None

    shared_ok = bool(shape_vae["ready"] and tex_vae["ready"] and dino["ready"])

    def _engine_missing(key: str) -> list[str]:
        miss: list[str] = []
        if key == "pixal3d_mv":
            if not p3d_mv["ready"]:
                miss.append("pixal3d_multiview 模型")
            if not shape_vae["ready"]:
                miss.append("shape VAE")
            if not dino["ready"]:
                miss.append("DINOv3 视觉编码器")
            if nodes is not None and not (
                nodes["pixal3d_mv"] and nodes["trellis_core"] and nodes["post_mesh"] and (nodes["save_3d_adv"] or nodes["save_glb"])
            ):
                miss.append("ComfyUI 原生节点 (需 >=0.48.0)")
        elif key == "pixal3d":
            if not p3d_sv["ready"]:
                miss.append("pixal3d 单图模型")
            if not shape_vae["ready"]:
                miss.append("shape VAE")
            if not dino["ready"]:
                miss.append("DINOv3 视觉编码器")
            if not moge["ready"]:
                miss.append("MoGe-2 相机估计")
            if nodes is not None and not (
                nodes["pixal3d"] and nodes["moge"] and nodes["trellis_core"] and nodes["post_mesh"] and (nodes["save_3d_adv"] or nodes["save_glb"])
            ):
                miss.append("ComfyUI 原生节点 (需 >=0.48.0)")
        elif key == "trellis2":
            if not tr2["ready"]:
                miss.append("trellis_2 模型")
            if not shape_vae["ready"]:
                miss.append("shape VAE")
            if not dino["ready"]:
                miss.append("DINOv3 视觉编码器")
            if nodes is not None and not (
                nodes["trellis2"] and nodes["trellis_core"] and nodes["post_mesh"] and (nodes["save_3d_adv"] or nodes["save_glb"])
            ):
                miss.append("ComfyUI 原生节点 (需 >=0.48.0)")
        elif key == "hy3d_mv":
            if not hy3d["ready"]:
                miss.append(HY3D_MV_FILENAME)
            if nodes is not None and not nodes["hy3d_mv"]:
                miss.append("Hunyuan3D 原生节点")
        return miss

    d3d_miss: list[str] = []
    if not d3d_512["ready"]:
        d3d_miss.append("Direct3D-V3 512")
    if not d3d_1024["ready"]:
        d3d_miss.append("Direct3D-V3 1024")
    if not d3d_1536["ready"]:
        d3d_miss.append("Direct3D-V3 1536")
    if not dino_h["ready"]:
        d3d_miss.append("DINOv3 ViT-H")
    if nodes is not None and not nodes.get("direct3d_v3"):
        d3d_miss.append("ComfyUI 节点 (需 >=0.49.0)")

    ut_miss: list[str] = []
    if not ut_base["ready"]:
        ut_miss.append("FLUX.2 Klein 9B")
    if not ut_distill["ready"]:
        ut_miss.append("Distill LoRA")
    if not ut_albedo["ready"]:
        ut_miss.append("Albedo LoRA")
    if not ut_empty["ready"]:
        ut_miss.append("empty_prompt 向量")
    if not ut_vae["ready"]:
        ut_miss.append("UltraTex VAE")
    if nodes is not None and not nodes.get("ultratex"):
        ut_miss.append("ComfyUI 节点 (需 >=0.46.0)")

    d3d_ver = "1.1" if any("1.1" in (x.get("file") or "") for x in (d3d_512, d3d_1024, d3d_1536)) else ("1.0" if d3d_512["ready"] else "")
    pro: dict[str, dict[str, Any]] = {
        "direct3d_v3": {
            "label": "Direct3D-V3 精修",
            "license": "MIT 可商用",
            "commercial": True,
            "version": d3d_ver,
            "ready": bool(d3d_512["ready"] and dino_h["ready"]),
            "usable": len(d3d_miss) == 0,
            "precision": d3d_1536.get("precision") or d3d_1024.get("precision") or d3d_512.get("precision") or "",
            "files": {
                "m512": d3d_512,
                "m1024": d3d_1024,
                "m1536": d3d_1536,
                "dino_h": dino_h,
                "birefnet_v2": birefnet_v2 if birefnet_v2["ready"] else birefnet,
            },
            "missing": d3d_miss,
        },
        "ultratex": {
            "label": "UltraTex 重绘贴图",
            "license": "FLUX 非商用权重",
            "commercial": False,
            "ready": bool(ut_base["ready"] and ut_albedo["ready"] and ut_empty["ready"] and ut_vae["ready"] and ut_distill["ready"]),
            "mr_ready": bool(ut_mr["ready"]),
            "usable": len(ut_miss) == 0,
            "precision": ut_base.get("precision") or "",
            "files": {
                "base": ut_base,
                "distill_lora": ut_distill,
                "albedo_lora": ut_albedo,
                "mr_lora": ut_mr,
                "empty_prompt": ut_empty,
                "vae": ut_vae,
                "birefnet": birefnet if birefnet["ready"] else birefnet_v2,
            },
            "missing": ut_miss,
        },
    }

    engines: dict[str, dict[str, Any]] = {
        "pixal3d_mv": {
            "label": "Pixal3D 多视图",
            "license": "学术/非商用 (不含 EU)",
            "commercial": False,
            "multiview": True,
            **p3d_mv,
            "missing": _engine_missing("pixal3d_mv"),
        },
        "pixal3d": {
            "label": "Pixal3D 单图",
            "license": "学术/非商用 (不含 EU)",
            "commercial": False,
            "multiview": False,
            **p3d_sv,
            "missing": _engine_missing("pixal3d"),
        },
        "trellis2": {
            "label": "TRELLIS.2 单图",
            "license": "MIT 可商用",
            "commercial": True,
            "multiview": False,
            **tr2,
            "missing": _engine_missing("trellis2"),
        },
        "hy3d_mv": {
            "label": "Hunyuan3D-2mv 白模",
            "license": "商业友好 (<1亿 MAU)",
            "commercial": True,
            "multiview": True,
            "ready": bool(hy3d["ready"]),
            "file": hy3d["file"],
            "precision": "fp16" if hy3d["ready"] else "",
            "missing": _engine_missing("hy3d_mv"),
        },
    }
    for k, eng in engines.items():
        eng["usable"] = len(eng["missing"]) == 0

    return {
        "shared_ok": shared_ok,
        "helpers": {
            "shape_vae": shape_vae,
            "texture_vae": tex_vae,
            "dino_v3": dino,
            "birefnet": birefnet,
            "birefnet_v2": birefnet_v2,
            "moge2": moge,
        },
        "nodes": nodes,
        "engines": engines,
        "pro": pro,
        "presets": T3D_QUALITY_PRESETS,
        "hy3d_presets": HY3D_QUALITY_PRESETS,
    }


def _extract_combo_options(raw: Any) -> list[Any]:
    """Support both ComfyUI V1 ([[opts...], meta]) and V3 (['COMBO', {'options': [opts...]}]) schemas."""
    if not isinstance(raw, list) or not raw:
        return []
    first = raw[0]
    if isinstance(first, list):
        return first
    if isinstance(first, str) and first.upper() == "COMBO" and len(raw) >= 2 and isinstance(raw[1], dict):
        opts = raw[1].get("options")
        if isinstance(opts, list):
            return opts
    return []


def _coerce_paint_combo(field_name: str, value: int, comfy_url: str | None = None) -> int | str:
    """Match integer vs string combo schema declared by Hunyuan3DPaintLoaderROCm."""
    base = (comfy_url or COMFY_URL).rstrip("/")
    try:
        info = _http_get_json(f"{base}/object_info/Hunyuan3DPaintLoaderROCm", 2.0)
        node = info.get("Hunyuan3DPaintLoaderROCm") if isinstance(info, dict) else None
        inp = node.get("input", {}) if isinstance(node, dict) else {}
        raw = None
        for bucket in ("required", "optional"):
            sec = inp.get(bucket)
            if isinstance(sec, dict) and field_name in sec:
                raw = sec[field_name]
                break
        opts = _extract_combo_options(raw)
        if opts:
            if any(type(o) is int and o == value for o in opts):
                return value
            if str(value) in opts:
                return str(value)
    except Exception:
        pass
    return str(value)


def get_comfy_loaded_loras(comfy_url: str | None = None) -> set[str] | None:
    try:
        data = _http_get_json(f"{(comfy_url or COMFY_URL).rstrip('/')}/object_info/LoraLoaderModelOnly", 1.5)
        node = data.get("LoraLoaderModelOnly") if isinstance(data, dict) else None
        raw = node.get("input", {}).get("required", {}).get("lora_name", []) if isinstance(node, dict) else []
        if raw and isinstance(raw[0], list):
            return {str(x).replace("\\", "/") for x in raw[0]}
    except Exception:
        pass
    return None


def discover_models(comfy_dir: str | None = None, comfy_url: str | None = None, check_remote: bool = True) -> dict[str, Any]:
    unets = _scan_safetensors("diffusion_models", comfy_dir)
    clips = _scan_safetensors("text_encoders", comfy_dir)
    vaes = _scan_safetensors("vae", comfy_dir)
    loras = _scan_safetensors("loras", comfy_dir)
    ckpts = _scan_safetensors("checkpoints", comfy_dir)

    a_unet = _pick_first(unets, ["anima"])
    a_clip = _pick_first(clips, ["qwen_3_06b", "06b", "0.6b", "anima"]) or _pick_first(clips, ["qwen"], ("moss", "3_5", "3.5", "9b", "vl", "8b"))
    a_vae = (
        _pick_first(vaes, ["qwen_image_vae", "anima", "qwen"], ("moss", "flux2", "flux_2", "2.1", "2_1", "texture_fix"))
        or _pick_first(vaes, ["ae.safetensors", "vae"], ("moss", "flux2", "flux_2", "2.1", "2_1", "texture_fix"))
    )

    m_unet = _pick_first(unets, ["moss"])
    m_clip = _pick_first(clips, ["moss", "qwen_3_5", "qwen3.5", "qwen3_5", "qwen_3.5", "9b"])
    m_vae = _pick_first(vaes, ["moss", "flux2", "flux_2", "ae.safetensors", "ae"], ("qwen_image",)) or _pick_first(vaes, ["vae"], ("qwen_image", "2.1", "2_1"))

    q_unet = _pick_prefer_bf16(unets, ["qwen_image_2.1", "qwen_image_2_1", "qwen_image"])
    q_clip = _pick_first(clips, ["qwen3vl_8b", "qwen3_vl_8b", "qwen3vl", "qwen_2.5_vl"], ("06b", "4b", "qwen_3_5", "qwen3.5"))
    q_vae = _pick_first(
        vaes,
        ["qwen_image_2.1_vae", "qwen_image_2_1_vae", "texture_fix_vae_for_qwen_image_2.1"],
        ("qwen_image_vae", "flux2"),
    )

    z_unet = _pick_prefer_bf16(unets, ["z_image_turbo", "z_image", "zimage"])
    z_clip = _pick_first(clips, ["qwen_3_4b", "qwen3_4b"], ("vl", "06b", "9b", "8b"))
    z_vae = _pick_first(vaes, ["ae.safetensors", "z_image", "zimage"], ("flux2", "flux_2", "qwen_image", "2.1", "2_1"))

    k_turbo = _pick_prefer_bf16(unets, ["krea2_turbo", "krea_2_turbo"])
    k_raw = _pick_prefer_bf16(unets, ["krea2_raw", "krea_2_raw"])
    k_unet = k_turbo or k_raw or _pick_prefer_bf16(unets, ["krea2", "krea_2"])
    k_clip = _pick_first(clips, ["qwen3vl_4b", "qwen3_vl_4b", "krea2"], ("8b", "9b", "06b"))
    k_vae = _pick_first(vaes, ["qwen_image_vae", "krea2", "krea"], ("2.1", "2_1", "flux2", "flux_2", "texture_fix"))

    sdxl_ckpts = [c for c in ckpts if "hunyuan3d" not in c.lower() and "hy3d" not in c.lower() and "hunyuan_3d" not in c.lower()]
    comfy_ok = check_comfy_ok(comfy_url) if check_remote else False
    stack3d = discover_3d_stack(comfy_dir=comfy_dir, comfy_url=comfy_url, check_remote=check_remote, comfy_ok=comfy_ok)
    nodes3d = stack3d.get("nodes") or {}
    return {
        "anima": {"ready": bool(a_unet and a_clip and a_vae), "unet": a_unet, "clip": a_clip, "vae": a_vae, "defaults": dict(MODEL_DEFAULTS["anima"])},
        "moss": {"ready": bool(m_unet and m_clip and m_vae), "unet": m_unet, "clip": m_clip, "vae": m_vae, "defaults": dict(MODEL_DEFAULTS["moss"])},
        "qwen21": {"ready": bool(q_unet and q_clip and q_vae), "unet": q_unet, "clip": q_clip, "vae": q_vae, "defaults": dict(MODEL_DEFAULTS["qwen21"])},
        "zimage": {"ready": bool(z_unet and z_clip and z_vae), "unet": z_unet, "clip": z_clip, "vae": z_vae, "defaults": dict(MODEL_DEFAULTS["zimage"])},
        "krea2": {
            "ready": bool(k_unet and k_clip and k_vae),
            "unet": k_unet,
            "clip": k_clip,
            "vae": k_vae,
            "variants": {"turbo": k_turbo, "raw": k_raw},
            "defaults": dict(MODEL_DEFAULTS["krea2"]),
        },
        "sdxl": {
            "ready": bool(sdxl_ckpts),
            "checkpoint": _pick_first(sdxl_ckpts, ["zuki", "illustrious", "ill", "wai"]) or (sdxl_ckpts[0] if sdxl_ckpts else None),
            "checkpoints": sdxl_ckpts,
            "loras": loras,
            "accel": {},
            "defaults": dict(MODEL_DEFAULTS["sdxl"]),
        },
        "moss_accel": _match_accel(loras),
        "moss_edit": {
            **_match_moss_edit(loras),
            "node_ok": (check_moss_edit_available(comfy_url) if (check_remote and comfy_ok) else None),
        },
        "hy3d_mv": {
            **_match_hy3d_mv(ckpts),
            "node_ok": (bool(nodes3d.get("hy3d_mv")) if (check_remote and comfy_ok) else None),
            "paint_node_ok": (bool(nodes3d.get("hy3d_paint")) if (check_remote and comfy_ok) else None),
        },
        "stack3d": stack3d,
        "qwen_accel": _match_qwen_accel(loras),
        "loras": loras,
        "comfy_ok": comfy_ok,
        "auth_enabled": _auth_enabled(),
        "version": APP_VERSION,
        "default_view": DEFAULT_VIEW,
    }


# ---------------------------------------------------------------------------
# Path, filename & SSRF safety helpers
# ---------------------------------------------------------------------------

def _clamp_dim(val: Any, default: int = 1024, step: int = 16) -> int:
    try:
        n = int(float(val))
    except (TypeError, ValueError):
        n = default
    n = max(256, min(2048, n))
    return max(256, (n // step) * step)


def _clamp_float(val: Any, lo: float, hi: float, default: float) -> float:
    try:
        return max(lo, min(hi, float(val)))
    except (TypeError, ValueError):
        return default


def _resolve_safe_file(base_dir: str, rel_name: str, allowed_exts: set[str] | None = None) -> str | None:
    if not rel_name or "\x00" in rel_name or "\\" in rel_name:
        return None
    decoded = urllib.parse.unquote(rel_name)
    if not decoded or "\x00" in decoded or "\\" in decoded or decoded.startswith("/"):
        return None
    parts = decoded.split("/")
    if any(p in ("", ".", "..") for p in parts):
        return None
    real_base = os.path.realpath(base_dir)
    target = os.path.realpath(os.path.join(real_base, *parts))
    try:
        if os.path.commonpath([real_base, target]) != real_base:
            return None
    except ValueError:
        return None
    if not os.path.isfile(target):
        return None
    if allowed_exts and os.path.splitext(target)[1].lower() not in allowed_exts:
        return None
    return target


def _sanitize_lora_name(name: str) -> str:
    if not isinstance(name, str):
        raise ValueError("LoRA 文件名必须为字符串")
    s = name.strip()
    if not s:
        raise ValueError("LoRA 文件名不能为空")
    if "\x00" in s or "/" in s or "\\" in s or ".." in s:
        raise ValueError("LoRA 文件名包含非法路径字符")
    if BAD_FILENAME_CHARS.search(s):
        raise ValueError("LoRA 文件名包含非法字符")
    if s.startswith("."):
        raise ValueError("LoRA 文件名不能以 . 开头")
    if len(s) > 180:
        raise ValueError("LoRA 文件名过长")
    stem, ext = os.path.splitext(s)
    if not ext:
        s = s + ".safetensors"
        stem, ext = os.path.splitext(s)
    elif ext.lower() != ".safetensors":
        raise ValueError("仅支持 .safetensors 格式的 LoRA 文件")
    if not stem or stem in (".", ".."):
        raise ValueError("LoRA 文件名无效")
    return stem + ".safetensors"


def _derive_lora_name_from_url(url: str) -> str:
    path = urllib.parse.unquote(urllib.parse.urlsplit(url).path)
    base = os.path.basename(path.rstrip("/"))
    if base:
        try:
            return _sanitize_lora_name(base)
        except ValueError:
            pass
    return f"lora_{int(time.time())}_{secrets.token_hex(3)}.safetensors"


def _validate_repo(repo: str) -> str:
    if not isinstance(repo, str):
        raise ValueError("仓库名无效")
    r = repo.strip()
    if not REPO_RE.match(r) or ".." in r:
        raise ValueError("仓库名格式应为 owner/repo")
    owner, name = r.split("/", 1)
    if owner in (".", "..") or name in (".", ".."):
        raise ValueError("仓库名包含非法段")
    return r


def _validate_modelscope_file(file_path: str) -> str:
    s = file_path.strip()
    if not s:
        return ""
    if "\x00" in s or "\\" in s or s.startswith("/"):
        raise ValueError("ModelScope 文件路径非法")
    parts = s.split("/")
    if any(p in ("", ".", "..") for p in parts):
        raise ValueError("ModelScope 文件路径非法")
    if not s.lower().endswith(".safetensors"):
        raise ValueError("ModelScope 指定文件须为 .safetensors 格式")
    return s


def _is_forbidden_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        return _is_forbidden_ip(ip_obj.ipv4_mapped)
    return (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    )


def _validate_public_url(url: str) -> tuple[str, str, int]:
    if not isinstance(url, str) or not url.strip():
        raise ValueError("下载链接不能为空")
    u = url.strip()
    if any(ch in u for ch in ("\x00", "\r", "\n")):
        raise ValueError("下载链接包含非法字符")
    parsed = urllib.parse.urlsplit(u)
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        raise ValueError("仅支持 http / https 下载链接")
    if parsed.username or parsed.password:
        raise ValueError("不允许在下载链接中包含账号密码")
    host = parsed.hostname
    if not host:
        raise ValueError("下载链接缺少域名")
    try:
        port = parsed.port or (443 if scheme == "https" else 80)
    except ValueError as exc:
        raise ValueError("下载链接端口无效") from exc
    if port < 1 or port > 65535:
        raise ValueError("下载链接端口超出范围")

    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise ValueError(f"无法解析目标主机: {host}") from exc
    if not infos:
        raise ValueError(f"无法解析目标主机: {host}")

    for info in infos:
        addr = info[4][0]
        try:
            ip_obj = ipaddress.ip_address(addr.split("%", 1)[0])
        except ValueError as exc:
            raise ValueError("目标 IP 地址无效") from exc
        if _is_forbidden_ip(ip_obj):
            raise ValueError("禁止访问内网、本地回环或保留 IP 地址")
    return u, host, port


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    def __init__(self, max_redirects: int = MAX_REDIRECTS) -> None:
        super().__init__()
        self.max_redirects = max_redirects
        self._seen = 0

    def redirect_request(self, req: urllib.request.Request, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> urllib.request.Request:
        self._seen += 1
        if self._seen > self.max_redirects:
            raise ValueError("重定向次数过多")
        abs_url = urllib.parse.urljoin(req.full_url, newurl)
        orig_host = (urllib.parse.urlsplit(req.full_url).hostname or "").lower()
        _, new_host, _ = _validate_public_url(abs_url)
        new_req = super().redirect_request(req, fp, code, msg, headers, abs_url)
        if new_req is not None and new_host.lower() != orig_host:
            # Strip Authorization on cross-host redirect (safer & compatible with HF/S3 signed URLs)
            new_req.headers.pop("Authorization", None)
            new_req.unredirected_hdrs.pop("Authorization", None)
        return new_req


# ---------------------------------------------------------------------------
# Gallery & Reference image helpers
# ---------------------------------------------------------------------------

def _list_gallery(comfy_dir: str | None = None, limit: int = 18) -> list[dict[str, Any]]:
    out_dir = os.path.join(comfy_dir or COMFY_DIR, "output")
    if not os.path.isdir(out_dir):
        return []
    items: list[dict[str, Any]] = []
    for name in os.listdir(out_dir):
        if os.path.splitext(name)[1].lower() in IMAGE_EXTS:
            path = _resolve_safe_file(out_dir, name, IMAGE_EXTS)
            if path:
                st = os.stat(path)
                items.append({"filename": name, "url": f"/output/{urllib.parse.quote(name)}", "mtime": int(st.st_mtime), "size": st.st_size})
    items.sort(key=lambda x: (x["mtime"], x["filename"]), reverse=True)
    return items[:limit]


def _save_ref_b64(data_str: str, input_dir: str) -> str:
    ext, raw_b64 = "", data_str.strip()
    if raw_b64.startswith("data:"):
        header, _, payload = raw_b64.partition(",")
        if not payload or ";base64" not in header.lower():
            raise ValueError("参考图数据格式无效")
        ext = MIME_TO_EXT.get(header[5:].split(";", 1)[0].strip().lower(), "")
        raw_b64 = payload
    try:
        raw = base64.b64decode("".join(raw_b64.split()), validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("参考图 Base64 解码失败") from exc
    if not raw or len(raw) > 20 * 1024 * 1024:
        raise ValueError("参考图为空或超过 20MB 限制")
    if not ext:
        if raw.startswith(b"\x89PNG\r\n\x1a\n"):
            ext = ".png"
        elif raw.startswith(b"\xff\xd8"):
            ext = ".jpg"
        elif raw.startswith(b"RIFF") and raw[8:12] == b"WEBP":
            ext = ".webp"
        else:
            raise ValueError("仅支持 PNG / JPG / WEBP 图片格式")
    os.makedirs(input_dir, exist_ok=True)
    fname = f"ref_{int(time.time() * 1000)}_{secrets.token_hex(4)}{ext}"
    with open(os.path.join(input_dir, fname), "wb") as f:
        f.write(raw)
    return fname


def _copy_ref_output(ref_output_file: str, comfy_dir: str) -> str:
    src = _resolve_safe_file(os.path.join(comfy_dir, "output"), ref_output_file, IMAGE_EXTS)
    if not src:
        raise ValueError("指定的输出图片不存在或路径非法")
    in_dir = os.path.join(comfy_dir, "input")
    os.makedirs(in_dir, exist_ok=True)
    fname = f"ref_{int(time.time() * 1000)}_{secrets.token_hex(4)}{os.path.splitext(src)[1].lower()}"
    shutil.copy2(src, os.path.join(in_dir, fname))
    return fname


# ---------------------------------------------------------------------------
# LoRA management, background download & plaza search
# ---------------------------------------------------------------------------

def _disk_free_gb(path: str) -> float:
    probe = path
    while probe and not os.path.exists(probe):
        parent = os.path.dirname(probe)
        if parent == probe:
            break
        probe = parent
    try:
        return round(shutil.disk_usage(probe or "/").free / (1024 ** 3), 2)
    except Exception:
        return 0.0


def _prune_tasks_locked() -> None:
    if len(DOWNLOAD_TASKS) <= MAX_TASKS_KEPT:
        return
    ordered = sorted(DOWNLOAD_TASKS.items(), key=lambda kv: kv[1].get("created_at", 0))
    for k, v in ordered:
        if len(DOWNLOAD_TASKS) <= MAX_TASKS_KEPT:
            break
        if v.get("status") != "downloading":
            DOWNLOAD_TASKS.pop(k, None)


def _create_task(filename: str, source: str) -> str:
    tid = secrets.token_hex(6)
    with TASKS_LOCK:
        DOWNLOAD_TASKS[tid] = {
            "id": tid,
            "filename": filename,
            "source": source,
            "status": "downloading",
            "downloaded": 0,
            "total": 0,
            "speed_mbps": 0.0,
            "error": None,
            "created_at": time.time(),
        }
        _prune_tasks_locked()
    return tid


def _update_task(tid: str, **fields: Any) -> None:
    with TASKS_LOCK:
        t = DOWNLOAD_TASKS.get(tid)
        if t:
            t.update(fields)


def _list_tasks() -> list[dict[str, Any]]:
    with TASKS_LOCK:
        items = [dict(v) for v in DOWNLOAD_TASKS.values()]
    items.sort(key=lambda x: x.get("created_at", 0), reverse=True)
    return items


def _resolve_lora_file(loras_dir: str, rel_name: str) -> tuple[str | None, str | None]:
    """Resolve a LoRA under loras_dir, also permitting symlinks pointing into MY_LORAS_DIR.
    Returns (entry_path, real_target_path) or (None, None)."""
    safe_target = _resolve_safe_file(loras_dir, rel_name, LORA_EXTS)
    if safe_target:
        return safe_target, safe_target
    if not rel_name or "\x00" in rel_name or "\\" in rel_name:
        return None, None
    decoded = urllib.parse.unquote(rel_name)
    if not decoded or "\x00" in decoded or "\\" in decoded or decoded.startswith("/"):
        return None, None
    parts = decoded.split("/")
    if any(p in ("", ".", "..") for p in parts):
        return None, None
    entry = os.path.join(os.path.realpath(loras_dir), *parts)
    if not os.path.islink(entry):
        return None, None
    real_target = os.path.realpath(entry)
    real_my = os.path.realpath(MY_LORAS_DIR)
    try:
        if os.path.commonpath([real_my, real_target]) != real_my:
            return None, None
    except ValueError:
        return None, None
    if not os.path.isfile(real_target) or os.path.splitext(real_target)[1].lower() not in LORA_EXTS:
        return None, None
    return entry, real_target


def _list_loras_payload(comfy_dir: str | None = None, comfy_url: str | None = None, check_remote: bool = True) -> dict[str, Any]:
    cdir = comfy_dir or COMFY_DIR
    loras_dir = os.path.join(cdir, "models", "loras")
    loaded_set = get_comfy_loaded_loras(comfy_url) if check_remote else None
    items: list[dict[str, Any]] = []
    for rel in _scan_safetensors("loras", cdir):
        _, full = _resolve_lora_file(loras_dir, rel)
        if not full:
            continue
        st = os.stat(full)
        comfy_loaded: bool | None = (rel in loaded_set) if loaded_set is not None else None
        items.append({"name": rel, "size": st.st_size, "mtime": int(st.st_mtime), "comfy_loaded": comfy_loaded})
    return {
        "ok": True,
        "loras": items,
        "tasks": _list_tasks(),
        "disk_free_gb": _disk_free_gb(loras_dir),
    }


_UPLOAD_LOCK = threading.Lock()
_UPLOAD_SESSIONS: dict[str, dict[str, Any]] = {}
_UPLOAD_ID_RE = re.compile(r"^[a-f0-9]{16,32}$")
_UPLOAD_TTL_SEC = 1800


def _validate_safetensors_file(path: str) -> bool:
    try:
        file_size = os.path.getsize(path)
        if file_size < 10:
            return False
        with open(path, "rb") as f:
            raw_len = f.read(8)
            if len(raw_len) != 8:
                return False
            header_len = struct.unpack("<Q", raw_len)[0]
            if header_len <= 0 or header_len > MAX_SAFETENSORS_HEADER_BYTES or (8 + header_len) > file_size:
                return False
            raw_header = f.read(header_len)
            if len(raw_header) != header_len:
                return False
        header = json.loads(raw_header.decode("utf-8"))
        return isinstance(header, dict)
    except Exception:
        return False


def _prune_upload_sessions_locked() -> None:
    now = time.monotonic()
    expired = [uid for uid, s in _UPLOAD_SESSIONS.items() if (now - float(s.get("updated_at", 0))) > _UPLOAD_TTL_SEC]
    for uid in expired:
        sess = _UPLOAD_SESSIONS.pop(uid, None)
        if sess and sess.get("part_path"):
            try:
                if os.path.exists(sess["part_path"]):
                    os.remove(sess["part_path"])
            except OSError:
                pass


def _pick_lora_upload_target(filename: str, total_size: int, persist: bool, comfy_dir: str | None = None) -> tuple[str, str, bool, str | None]:
    cdir = comfy_dir or COMFY_DIR
    loras_dir = os.path.join(cdir, "models", "loras")
    os.makedirs(loras_dir, exist_ok=True)
    warn: str | None = None
    if persist:
        try:
            os.makedirs(MY_LORAS_DIR, exist_ok=True)
            free_bytes = shutil.disk_usage(MY_LORAS_DIR).free
            # Keep at least 256 MB buffer on persistent /workspace
            if free_bytes >= total_size + 256 * 1024 * 1024:
                return MY_LORAS_DIR, loras_dir, True, None
            warn = f"持久盘剩余空间不足（{free_bytes / (1024**3):.1f} GB），已改存到临时目录 models/loras/"
        except OSError:
            warn = "无法写入持久盘 /workspace/my_loras，已改存到临时目录 models/loras/"
    return loras_dir, loras_dir, False, warn


def _finalize_lora_upload(part_path: str, dest_dir: str, loras_dir: str, safe_name: str, persisted: bool) -> int:
    if not _validate_safetensors_file(part_path):
        try:
            os.remove(part_path)
        except OSError:
            pass
        raise ValueError("文件内容不是有效的 .safetensors 模型（可能下载不完整或选错了文件）")
    final_path = os.path.join(dest_dir, safe_name)
    os.replace(part_path, final_path)
    if persisted and os.path.realpath(dest_dir) != os.path.realpath(loras_dir):
        link_path = os.path.join(loras_dir, safe_name)
        if os.path.islink(link_path) or os.path.exists(link_path):
            os.remove(link_path)
        os.symlink(final_path, link_path)
    return os.path.getsize(final_path)


def _download_url_worker(tid: str, url: str, filename: str, loras_dir: str, token: str | None = None, max_bytes: int = MAX_LORA_BYTES) -> None:
    part_path = os.path.join(loras_dir, filename + ".part")
    final_path = os.path.join(loras_dir, filename)
    t0 = time.monotonic()
    downloaded = 0
    lim_gb = max(1, round(max_bytes / (1024 ** 3)))
    try:
        safe_url, _, _ = _validate_public_url(url)
        os.makedirs(loras_dir, exist_ok=True)
        headers = {"User-Agent": "LatentMini/6.0"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        req = urllib.request.Request(safe_url, headers=headers)
        opener = urllib.request.build_opener(_SafeRedirectHandler())
        with opener.open(req, timeout=30) as resp:
            cl_raw = resp.headers.get("Content-Length")
            total = int(cl_raw) if (cl_raw and cl_raw.isdigit()) else 0
            if total > max_bytes:
                raise ValueError(f"文件超过 {lim_gb} GB 上限，已取消下载")
            free = shutil.disk_usage(loras_dir).free
            if total > 0 and free < total + 64 * 1024 * 1024:
                raise ValueError("磁盘剩余空间不足")
            if free < 128 * 1024 * 1024:
                raise ValueError("磁盘剩余空间低于 128 MB")
            _update_task(tid, total=total)

            last_report = 0.0
            with open(part_path, "wb") as f:
                while True:
                    chunk = resp.read(256 * 1024)
                    if not chunk:
                        break
                    downloaded += len(chunk)
                    if downloaded > max_bytes:
                        raise ValueError(f"文件超过 {lim_gb} GB 上限，已中止下载")
                    f.write(chunk)
                    now = time.monotonic()
                    if now - last_report >= 0.25:
                        elapsed = max(0.05, now - t0)
                        _update_task(tid, downloaded=downloaded, speed_mbps=round((downloaded / (1024 * 1024)) / elapsed, 2))
                        last_report = now

        if downloaded <= 0:
            raise ValueError("下载内容为空")
        os.replace(part_path, final_path)
        elapsed = max(0.05, time.monotonic() - t0)
        _update_task(
            tid,
            status="done",
            downloaded=downloaded,
            total=downloaded,
            speed_mbps=round((downloaded / (1024 * 1024)) / elapsed, 2),
        )
    except Exception as exc:
        try:
            if os.path.exists(part_path):
                os.remove(part_path)
        except OSError:
            pass
        msg = str(exc)
        if token and token in msg:
            msg = msg.replace(token, "***")
        _update_task(tid, status="error", error=msg[:300] or "下载失败")


def _download_modelscope_worker(
    tid: str, repo: str, ms_file: str, custom_filename: str | None, loras_dir: str, token: str | None = None
) -> None:
    tmp_dir: str | None = None
    try:
        ms_bin = shutil.which("modelscope")
        if not ms_bin:
            raise RuntimeError("未安装 modelscope CLI（可改用直链下载，或先安装 modelscope）")
        os.makedirs(loras_dir, exist_ok=True)
        free = shutil.disk_usage(loras_dir).free
        if free < 128 * 1024 * 1024:
            raise ValueError("磁盘剩余空间低于 128 MB")

        tmp_dir = tempfile.mkdtemp(prefix=".ms_lora_", dir=loras_dir)
        cmd = [ms_bin, "download", "--model", repo]
        if ms_file:
            cmd.append(ms_file)
        cmd.extend(["--local_dir", tmp_dir])

        env = os.environ.copy()
        if token:
            env["MODELSCOPE_API_TOKEN"] = token

        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        out_tail: list[str] = []
        assert proc.stdout is not None
        for line in proc.stdout:
            out_tail.append(line.strip())
            if len(out_tail) > 20:
                out_tail.pop(0)
        rc = proc.wait()
        if rc != 0:
            err_msg = " | ".join(out_tail[-3:]) or f"modelscope 退出码 {rc}"
            raise RuntimeError(err_msg)

        found: list[tuple[int, str]] = []
        for root, _, files in os.walk(tmp_dir):
            for name in files:
                if name.lower().endswith(".safetensors"):
                    full = os.path.join(root, name)
                    if os.path.isfile(full):
                        found.append((os.path.getsize(full), full))
        if not found:
            raise RuntimeError("仓库下载完成，但未找到 .safetensors 文件")
        found.sort(key=lambda x: x[0], reverse=True)
        size, src = found[0]
        if size > MAX_LORA_BYTES:
            raise ValueError("文件超过 4 GB 上限，已取消导入")

        target_name = _sanitize_lora_name(custom_filename) if custom_filename else _sanitize_lora_name(os.path.basename(src))
        final_path = os.path.join(loras_dir, target_name)
        part_path = final_path + ".part"
        try:
            os.replace(src, part_path)
        except OSError:
            shutil.copy2(src, part_path)
        os.replace(part_path, final_path)
        _update_task(tid, filename=target_name, status="done", downloaded=size, total=size, speed_mbps=0.0)
    except Exception as exc:
        msg = str(exc)
        if token and token in msg:
            msg = msg.replace(token, "***")
        _update_task(tid, status="error", error=msg[:300] or "ModelScope 下载失败")
    finally:
        if tmp_dir and os.path.isdir(tmp_dir):
            shutil.rmtree(tmp_dir, ignore_errors=True)


def _safe_thumb(url: Any) -> str:
    if not isinstance(url, str):
        return ""
    u = url.strip()
    if u.lower().startswith(("http://", "https://")):
        return u
    return ""


def _search_loras(source: str, query: str, token: str | None = None) -> dict[str, Any]:
    src = (source or "civitai").strip().lower()
    q = (query or "").strip()
    headers = {"User-Agent": "LatentMini/5.0", "Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    if src == "civitai":
        params: dict[str, Any] = {"types": "LORA", "limit": 12}
        if q:
            params["query"] = q
        url = "https://civitai.com/api/v1/models?" + urllib.parse.urlencode(params)
        try:
            data = _http_get_json(url, timeout=8.0, headers=headers)
        except Exception as exc:
            return {"ok": False, "error": f"Civitai 搜索失败：{str(exc)[:180]}", "items": []}
        raw_items = data.get("items", []) if isinstance(data, dict) else []
        items: list[dict[str, Any]] = []
        for m in raw_items:
            if not isinstance(m, dict):
                continue
            versions = m.get("modelVersions") or []
            ver = versions[0] if versions and isinstance(versions[0], dict) else {}
            files = ver.get("files") or []
            f0 = files[0] if files and isinstance(files[0], dict) else {}
            imgs = ver.get("images") or []
            img0 = imgs[0] if imgs and isinstance(imgs[0], dict) else {}
            dl_url = str(f0.get("downloadUrl") or ver.get("downloadUrl") or "")
            size_kb = f0.get("sizeKB") or 0
            try:
                size_bytes = int(float(size_kb) * 1024)
            except (TypeError, ValueError):
                size_bytes = 0
            fname = str(f0.get("name") or "")
            items.append({
                "source": "civitai",
                "name": str(m.get("name") or "未命名 LoRA"),
                "base_model": str(ver.get("baseModel") or ""),
                "thumbnail": _safe_thumb(img0.get("url")),
                "size": size_bytes,
                "url": dl_url if dl_url.lower().startswith(("http://", "https://")) else "",
                "filename": fname if fname.lower().endswith(".safetensors") else "",
                "repo": "",
            })
        return {"ok": True, "items": items}

    if src == "modelscope":
        ms_url = "https://www.modelscope.cn/api/v1/dolphin/models"
        payload = json.dumps({
            "PageSize": 12,
            "PageNumber": 1,
            "SortBy": "Downloads",
            "Name": q,
            "Criterion": [],
        }).encode("utf-8")
        try:
            req = urllib.request.Request(
                ms_url,
                data=payload,
                headers={**headers, "Content-Type": "application/json"},
                method="PUT",
            )
            with urllib.request.urlopen(req, timeout=8.0) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
        except Exception as exc:
            return {"ok": False, "error": f"ModelScope 搜索暂不可用，可直接在上方填写 owner/repo 下载（{str(exc)[:140]}）", "items": []}

        raw_models: list[Any] = []
        if isinstance(data, dict):
            d_obj = data.get("Data") or data.get("data") or {}
            if isinstance(d_obj, dict):
                m_obj = d_obj.get("Model") or d_obj.get("model") or {}
                if isinstance(m_obj, dict) and isinstance(m_obj.get("Models"), list):
                    raw_models = m_obj["Models"]
                elif isinstance(d_obj.get("Models"), list):
                    raw_models = d_obj["Models"]
            elif isinstance(d_obj, list):
                raw_models = d_obj
        items = []
        for m in raw_models[:12]:
            if not isinstance(m, dict):
                continue
            org = m.get("Organization")
            path_part = str(m.get("Path") or (org.get("Name", "") if isinstance(org, dict) else ""))
            name_part = str(m.get("Name") or m.get("ChineseName") or "")
            repo_id = f"{path_part}/{name_part}" if (path_part and name_part and "/" not in name_part) else name_part
            items.append({
                "source": "modelscope",
                "name": str(m.get("ChineseName") or m.get("Name") or repo_id),
                "base_model": str(m.get("Task") or "ModelScope"),
                "thumbnail": _safe_thumb(m.get("Avatar") or m.get("Cover")),
                "size": 0,
                "url": "",
                "filename": "",
                "repo": repo_id if REPO_RE.match(repo_id) else "",
            })
        return {"ok": True, "items": items}

    return {"ok": False, "error": "不支持的搜索源（仅支持 civitai / modelscope）", "items": []}


# ---------------------------------------------------------------------------
# ComfyUI workflow builder & runner
# ---------------------------------------------------------------------------

def build_workflow(
    model: str,
    prompt: str,
    negative_prompt: str = "",
    width: int = 1024,
    height: int = 1024,
    steps: int | None = None,
    cfg: float | None = None,
    seed: int | str | None = None,
    sampler: str | None = None,
    scheduler: str | None = None,
    clip_type: str | None = None,
    ref_image_name: str | None = None,
    denoise: float = 0.65,
    accel_enabled: bool = False,
    accel_mode: str = "8step",
    accel_strength: float = 1.0,
    extra_lora: str | None = None,
    extra_lora_strength: float = 0.8,
    custom_lora: str | None = None,
    custom_lora_strength: float = 0.8,
    checkpoint: str | None = None,
    krea2_variant: str = "turbo",
    moss_edit_enabled: bool = False,
    moss_edit_refs: list[str] | None = None,
    moss_edit_strength: float = 1.0,
    moss_edit_follow_size: bool = True,
    moss_edit_fast: bool = False,
    models_info: dict[str, Any] | None = None,
    has_slg: bool | None = None,
    has_qwen_edit: bool | None = None,
    has_moss_edit: bool | None = None,
    comfy_dir: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if model not in MODEL_DEFAULTS:
        raise ValueError(f"不支持的模型: {model}")
    info = models_info if models_info is not None else discover_models(comfy_dir=comfy_dir, check_remote=False)
    m_info = info[model]
    ckpt_name: str | None = None
    krea2_variant_used: str | None = None
    if model == "sdxl":
        ckpts = [str(c).replace("\\", "/") for c in (m_info.get("checkpoints") or [])]
        req_ckpt = (checkpoint or "").strip() if checkpoint is not None else ""
        if req_ckpt:
            norm_ckpt = req_ckpt.replace("\\", "/")
            if (
                "\x00" in req_ckpt
                or ".." in norm_ckpt.split("/")
                or norm_ckpt.startswith("/")
                or os.path.isabs(req_ckpt)
                or norm_ckpt not in ckpts
            ):
                raise ValueError(f"无效或未找到的 SDXL/ILL 底模: {req_ckpt}")
            ckpt_name = norm_ckpt
        else:
            cand = str(m_info.get("checkpoint") or (ckpts[0] if ckpts else "")).strip().replace("\\", "/")
            if not cand or cand not in ckpts:
                raise ValueError("未找到 SDXL/ILL 底模，请放到 ComfyUI/models/checkpoints/")
            ckpt_name = cand
    elif not m_info.get("ready"):
        missing = [k for k in ("unet", "clip", "vae") if not m_info.get(k)]
        raise ValueError(f"{model} 模型文件缺失: {', '.join(missing)}")

    dim_step = 32 if model == "qwen21" else 16
    w, h = _clamp_dim(width, step=dim_step), _clamp_dim(height, step=dim_step)
    d = MODEL_DEFAULTS[model]
    eff_clip_type = (clip_type or "").strip() or d["clip_type"]
    eff_sampler = (sampler or "").strip() or d["sampler"]
    eff_scheduler = (scheduler or "").strip() or d["scheduler"]
    eff_cfg = _clamp_float(cfg, 0.0, 20.0, d["cfg"]) if cfg is not None else d["cfg"]
    try:
        eff_steps = max(1, min(100, int(float(steps)) if steps not in (None, "") else int(d["steps"])))
    except (TypeError, ValueError):
        eff_steps = int(d["steps"])

    if seed in (None, "", -1, "-1"):
        eff_seed = random.randint(0, 2**32 - 1)
    else:
        try:
            s_int = int(seed)
            eff_seed = random.randint(0, 2**32 - 1) if s_int < 0 else (s_int % (2**53))
        except (TypeError, ValueError):
            eff_seed = random.randint(0, 2**32 - 1)

    eff_denoise = _clamp_float(denoise, 0.15, 1.0, 0.65) if ref_image_name else 1.0
    warnings: list[str] = []
    accel_used: str | None = None
    accel_file: str | None = None
    use_moss_edit = False
    moss_edit_fast_used = False
    clean_edit_refs: list[str] = []
    wf: dict[str, Any] = {}
    seq = 1

    def add(class_type: str, inputs: dict[str, Any]) -> str:
        nonlocal seq
        nid = str(seq)
        seq += 1
        wf[nid] = {"class_type": class_type, "inputs": inputs}
        return nid

    if model == "sdxl":
        ckpt_id = add("CheckpointLoaderSimple", {"ckpt_name": ckpt_name})
        model_ref: list[Any] = [ckpt_id, 0]
        clip_ref: list[Any] = [ckpt_id, 1]
        vae_ref: list[Any] = [ckpt_id, 2]

        known_loras = set(info.get("loras", []))
        applied_extra: str | None = None
        req_extra = (extra_lora or "").strip()
        if req_extra:
            if req_extra in known_loras:
                applied_extra = req_extra
                l_str = _clamp_float(extra_lora_strength, -5.0, 5.0, 0.8)
                lora_id = add(
                    "LoraLoader",
                    {
                        "model": model_ref,
                        "clip": clip_ref,
                        "lora_name": req_extra,
                        "strength_model": l_str,
                        "strength_clip": l_str,
                    },
                )
                model_ref = [lora_id, 0]
                clip_ref = [lora_id, 1]
            else:
                warnings.append(f"未找到叠加 LoRA：{req_extra}，已跳过加载。")

        req_custom = (custom_lora or "").strip()
        if req_custom and req_custom != applied_extra:
            if req_custom in known_loras:
                c_str = _clamp_float(custom_lora_strength, -5.0, 5.0, 0.8)
                lora_id = add(
                    "LoraLoader",
                    {
                        "model": model_ref,
                        "clip": clip_ref,
                        "lora_name": req_custom,
                        "strength_model": c_str,
                        "strength_clip": c_str,
                    },
                )
                model_ref = [lora_id, 0]
                clip_ref = [lora_id, 1]
            else:
                warnings.append(f"未找到自训/额外 LoRA：{req_custom}，已跳过加载。")

        clip_skip_id = add("CLIPSetLastLayer", {"clip": clip_ref, "stop_at_clip_layer": -2})
        clip_ref = [clip_skip_id, 0]

        pos_id = add("CLIPTextEncode", {"text": prompt, "clip": clip_ref})
        neg_id = add("CLIPTextEncode", {"text": negative_prompt, "clip": clip_ref})
        if ref_image_name:
            load_id = add("LoadImage", {"image": ref_image_name})
            scale_id = add("ImageScale", {"image": [load_id, 0], "upscale_method": "lanczos", "width": w, "height": h, "crop": "center"})
            latent_id = add("VAEEncode", {"pixels": [scale_id, 0], "vae": vae_ref})
        else:
            latent_id = add("EmptyLatentImage", {"width": w, "height": h, "batch_size": 1})
        pos_ref, neg_ref, latent_ref = [pos_id, 0], [neg_id, 0], [latent_id, 0]
    else:
        unet_name = m_info["unet"]
        if model == "krea2":
            req_var = "raw" if str(krea2_variant or "turbo").strip().lower() == "raw" else "turbo"
            variants = m_info.get("variants") or {}
            if variants.get(req_var):
                unet_name = variants[req_var]
                krea2_variant_used = req_var
            else:
                other_var = "turbo" if req_var == "raw" else "raw"
                if variants.get(other_var):
                    unet_name = variants[other_var]
                    krea2_variant_used = other_var
                    warnings.append(f"未找到 Krea 2 {req_var.upper()} 权重，已自动回退为 {other_var.upper()}。")
                else:
                    krea2_variant_used = "raw" if "raw" in str(unet_name).lower() else "turbo"
        model_id = add("UNETLoader", {"unet_name": unet_name, "weight_dtype": "default"})
        clip_id = add("CLIPLoader", {"clip_name": m_info["clip"], "type": eff_clip_type})
        vae_id = add("VAELoader", {"vae_name": m_info["vae"]})

        clean_edit_refs = [r for r in (moss_edit_refs or []) if isinstance(r, str) and r.strip()][:MAX_MOSS_EDIT_REFS]
        use_moss_edit = (model == "moss" and bool(moss_edit_enabled))
        moss_edit_file: str | None = None
        if use_moss_edit:
            if not clean_edit_refs:
                raise ValueError("参考图改图模式至少需要上传 1 张参考图（图1）。")
            edit_entry = info.get("moss_edit") or {}
            if not edit_entry.get("ready") or not edit_entry.get("file"):
                raise ValueError(f"未找到 MOSS 改图 LoRA（{MOSS_EDIT_LORA_FILENAME}），请先点击「一键下载 (297MB)」。")
            if not (check_moss_edit_available() if has_moss_edit is None else bool(has_moss_edit)):
                raise ValueError("当前 ComfyUI 不支持 TextEncodeMOSSImageEdit 节点（需要 ComfyUI >= 0.43.0）。")
            moss_edit_file = str(edit_entry["file"])
            eff_denoise = 1.0
            if accel_enabled and not moss_edit_fast:
                warnings.append("参考图改图精修模式已自动关闭加速 LoRA（建议使用 30步 / CFG 4.0）。")
            model_id = add(
                "LoraLoaderModelOnly",
                {"model": [model_id, 0], "lora_name": moss_edit_file, "strength_model": _clamp_float(moss_edit_strength, 0.0, 1.5, 1.0)},
            )

        use_accel = False
        if use_moss_edit and moss_edit_fast:
            entry8 = info.get("moss_accel", {}).get("8step", {})
            if entry8.get("ready") and entry8.get("file"):
                use_accel, accel_file, accel_used, moss_edit_fast_used = True, entry8["file"], "8step", True
                model_id = add(
                    "LoraLoaderModelOnly",
                    {"model": [model_id, 0], "lora_name": accel_file, "strength_model": _clamp_float(accel_strength, 0.0, 1.5, 0.85)},
                )
                eff_cfg, eff_sampler, eff_scheduler = 1.0, "euler", "simple"
                if steps in (None, "", 0, "0") or eff_steps > 12:
                    eff_steps = 8
            else:
                warnings.append("未找到 MOSS 8步 DMD 加速 LoRA，已回退为 30步精修改图。")
        elif model == "moss" and accel_enabled and not use_moss_edit:
            mode = accel_mode if accel_mode in ACCEL_PRESETS else "8step"
            entry = info.get("moss_accel", {}).get(mode, {})
            if entry.get("ready") and entry.get("file"):
                use_accel, accel_file, accel_used = True, entry["file"], mode
                model_id = add(
                    "LoraLoaderModelOnly",
                    {"model": [model_id, 0], "lora_name": accel_file, "strength_model": _clamp_float(accel_strength, 0.0, 1.5, 1.0)},
                )
                eff_cfg, eff_sampler, eff_scheduler = 1.0, "euler", "simple"
                if steps in (None, "", 0, "0") or eff_steps > 12:
                    eff_steps = 4 if mode == "4step" else 8
            else:
                warnings.append(f"未找到 MOSS {ACCEL_PRESETS[mode]['label']} LoRA，已回退为标准模式。")
        elif model == "qwen21" and accel_enabled:
            entry = info.get("qwen_accel", {}).get("8step", {})
            if entry.get("ready") and entry.get("file"):
                use_accel, accel_file, accel_used = True, entry["file"], "8step"
                model_id = add(
                    "LoraLoaderModelOnly",
                    {"model": [model_id, 0], "lora_name": accel_file, "strength_model": _clamp_float(accel_strength, 0.0, 1.5, 1.0)},
                )
                eff_cfg, eff_sampler, eff_scheduler = 1.0, "euler", "simple"
                if steps in (None, "", 0, "0") or eff_steps > 12:
                    eff_steps = 8
            else:
                warnings.append("未找到 Qwen 8步 Turbo LoRA，已回退为标准模式。")

        known_loras = set(info.get("loras", []))
        applied_extra = None
        req_extra = (extra_lora or "").strip()
        if req_extra and req_extra != accel_file and req_extra != moss_edit_file:
            if req_extra in known_loras:
                applied_extra = req_extra
                model_id = add(
                    "LoraLoaderModelOnly",
                    {"model": [model_id, 0], "lora_name": req_extra, "strength_model": _clamp_float(extra_lora_strength, -5.0, 5.0, 0.8)},
                )
            else:
                warnings.append(f"未找到叠加 LoRA：{req_extra}，已跳过加载。")

        req_custom = (custom_lora or "").strip()
        if req_custom and req_custom != accel_file and req_custom != applied_extra and req_custom != moss_edit_file:
            if req_custom in known_loras:
                model_id = add(
                    "LoraLoaderModelOnly",
                    {"model": [model_id, 0], "lora_name": req_custom, "strength_model": _clamp_float(custom_lora_strength, -5.0, 5.0, 0.8)},
                )
            else:
                warnings.append(f"未找到自训/额外 LoRA：{req_custom}，已跳过加载。")

        if model == "moss" and not use_accel:
            if check_slg_available() if has_slg is None else bool(has_slg):
                slg_inputs = (
                    {"model": [model_id, 0], "double_layers": "", "single_layers": "22", "start_percent": 0.0, "end_percent": 1.0}
                    if use_moss_edit
                    else {"model": [model_id, 0], "double_layers": "", "single_layers": "22", "scale": 3.0, "start_percent": 0.01, "end_percent": 0.15, "rescaling_scale": 0.0}
                )
                model_id = add("SkipLayerGuidanceDiTSimple", slg_inputs)

        if model == "qwen21":
            qwen_edit = check_qwen_edit_available() if has_qwen_edit is None else bool(has_qwen_edit)
            if qwen_edit:
                resolution = (max(w, h) // 32) * 32
                if ref_image_name:
                    load_id = add("LoadImage", {"image": ref_image_name})
                    te_id = add(
                        "TextEncodeQwenImage21",
                        {
                            "clip": [clip_id, 0],
                            "prompt": prompt,
                            "negative_prompt": negative_prompt,
                            "vae": [vae_id, 0],
                            "resolution": resolution,
                            "image_1": [load_id, 0],
                        },
                    )
                    pos_ref, neg_ref, latent_ref = [te_id, 0], [te_id, 1], [te_id, 2]
                    eff_denoise = 1.0
                else:
                    te_id = add(
                        "TextEncodeQwenImage21",
                        {
                            "clip": [clip_id, 0],
                            "prompt": prompt,
                            "negative_prompt": negative_prompt,
                            "vae": [vae_id, 0],
                            "resolution": resolution,
                        },
                    )
                    latent_id = add("EmptyLatentImage", {"width": w, "height": h, "batch_size": 1})
                    pos_ref, neg_ref, latent_ref = [te_id, 0], [te_id, 1], [latent_id, 0]
            else:
                pos_id = add("CLIPTextEncode", {"text": prompt, "clip": [clip_id, 0]})
                neg_id = add("CLIPTextEncode", {"text": negative_prompt, "clip": [clip_id, 0]})
                if ref_image_name:
                    load_id = add("LoadImage", {"image": ref_image_name})
                    scale_id = add("ImageScale", {"image": [load_id, 0], "upscale_method": "lanczos", "width": w, "height": h, "crop": "center"})
                    latent_id = add("VAEEncode", {"pixels": [scale_id, 0], "vae": [vae_id, 0]})
                else:
                    latent_id = add("EmptyLatentImage", {"width": w, "height": h, "batch_size": 1})
                pos_ref, neg_ref, latent_ref = [pos_id, 0], [neg_id, 0], [latent_id, 0]
        elif model in ("zimage", "krea2"):
            if model == "zimage":
                model_id = add("ModelSamplingAuraFlow", {"model": [model_id, 0], "shift": 3.0})
            pos_id = add("CLIPTextEncode", {"text": prompt, "clip": [clip_id, 0]})
            if eff_cfg <= 1.001:
                neg_id = add("ConditioningZeroOut", {"conditioning": [pos_id, 0]})
            else:
                neg_id = add("CLIPTextEncode", {"text": negative_prompt, "clip": [clip_id, 0]})
            if ref_image_name:
                load_id = add("LoadImage", {"image": ref_image_name})
                scale_id = add("ImageScale", {"image": [load_id, 0], "upscale_method": "lanczos", "width": w, "height": h, "crop": "center"})
                latent_id = add("VAEEncode", {"pixels": [scale_id, 0], "vae": [vae_id, 0]})
            else:
                latent_cls = "EmptySD3LatentImage" if model == "zimage" else "EmptyLatentImage"
                latent_id = add(latent_cls, {"width": w, "height": h, "batch_size": 1})
            pos_ref, neg_ref, latent_ref = [pos_id, 0], [neg_id, 0], [latent_id, 0]
        elif use_moss_edit:
            ref_inputs: dict[str, Any] = {}
            first_scaled_ref: list[Any] | None = None
            for idx, rname in enumerate(clean_edit_refs):
                load_id = add("LoadImage", {"image": rname})
                scale_id = add(
                    "ImageScaleToTotalPixels",
                    {
                        "image": [load_id, 0],
                        "megapixels": 1.0 if idx == 0 else 0.6,
                        "resolution_steps": 16,
                        "upscale_method": "lanczos",
                    },
                )
                ref_inputs[f"images.image_{idx}"] = [scale_id, 0]
                if idx == 0:
                    first_scaled_ref = [scale_id, 0]
            pos_id = add(
                "TextEncodeMOSSImageEdit",
                {
                    "clip": [clip_id, 0],
                    "vae": [vae_id, 0],
                    "edit_format": "Moss-Image-Edit",
                    "image_strength": 1.0,
                    "prompt": prompt,
                    **ref_inputs,
                },
            )
            neg_id = add(
                "TextEncodeMOSSImageEdit",
                {
                    "clip": [clip_id, 0],
                    "vae": [vae_id, 0],
                    "edit_format": "Moss-Image-Edit",
                    "image_strength": 1.0,
                    "prompt": negative_prompt,
                    **ref_inputs,
                },
            )
            if moss_edit_follow_size and first_scaled_ref is not None:
                gs_id = add("GetImageSize", {"image": first_scaled_ref})
                latent_id = add("EmptyFlux2LatentImage", {"width": [gs_id, 0], "height": [gs_id, 1], "batch_size": 1})
            else:
                latent_id = add("EmptyFlux2LatentImage", {"width": w, "height": h, "batch_size": 1})
            pos_ref, neg_ref, latent_ref = [pos_id, 0], [neg_id, 0], [latent_id, 0]
        else:
            pos_id = add("CLIPTextEncode", {"text": prompt, "clip": [clip_id, 0]})
            neg_id = add("CLIPTextEncode", {"text": negative_prompt, "clip": [clip_id, 0]})
            if ref_image_name:
                load_id = add("LoadImage", {"image": ref_image_name})
                scale_id = add("ImageScale", {"image": [load_id, 0], "upscale_method": "lanczos", "width": w, "height": h, "crop": "center"})
                latent_id = add("VAEEncode", {"pixels": [scale_id, 0], "vae": [vae_id, 0]})
            else:
                latent_id = add("EmptyFlux2LatentImage" if model == "moss" else "EmptyLatentImage", {"width": w, "height": h, "batch_size": 1})
            pos_ref, neg_ref, latent_ref = [pos_id, 0], [neg_id, 0], [latent_id, 0]

        model_ref = [model_id, 0]
        vae_ref = [vae_id, 0]

    ks_id = add(
        "KSampler",
        {
            "model": model_ref,
            "positive": pos_ref,
            "negative": neg_ref,
            "latent_image": latent_ref,
            "seed": eff_seed,
            "steps": eff_steps,
            "cfg": eff_cfg,
            "sampler_name": eff_sampler,
            "scheduler": eff_scheduler,
            "denoise": eff_denoise,
        },
    )
    dec_id = add("VAEDecode", {"samples": [ks_id, 0], "vae": vae_ref})
    save_prefix = "latent_mini_moss_edit" if use_moss_edit else f"latent_mini_{model}"
    add("SaveImage", {"images": [dec_id, 0], "filename_prefix": save_prefix})

    meta: dict[str, Any] = {
        "model": model,
        "width": w,
        "height": h,
        "steps": eff_steps,
        "cfg": eff_cfg,
        "seed": eff_seed,
        "sampler": eff_sampler,
        "scheduler": eff_scheduler,
        "denoise": eff_denoise,
        "accel_used": accel_used,
        "warnings": warnings,
    }
    if ckpt_name:
        meta["checkpoint"] = ckpt_name
    if krea2_variant_used:
        meta["krea2_variant"] = krea2_variant_used
    if use_moss_edit:
        meta["moss_edit"] = True
        meta["moss_edit_fast"] = moss_edit_fast_used
        meta["ref_count"] = len(clean_edit_refs)
        meta["size_follows_ref"] = bool(moss_edit_follow_size)
    return wf, meta


def _friendly_error(raw: str) -> str:
    low = raw.lower()
    if "not in list" in low or "value_not_in_list" in low:
        if any(k in low for k in ("ckpt_name", "lora_name", "unet_name", "vae_name", "clip_name")):
            return f"ComfyUI 尚未识别该模型或 LoRA（请重启 ComfyUI 后刷新重试）。详情：{raw}"
        return f"ComfyUI 节点参数值与当前插件版本不匹配：{raw}"
    if "out of memory" in low or "oom" in low or "hip error" in low:
        return f"显存不足或 ROCm 计算异常，可尝试降低分辨率。详情：{raw}"
    if "connection refused" in low or "failed to establish" in low:
        return "无法连接 ComfyUI，请确认后端服务正在运行。"
    return raw


def _submit_and_wait(workflow: dict[str, Any]) -> dict[str, str]:
    body = json.dumps({"prompt": workflow, "client_id": secrets.token_hex(8)}).encode("utf-8")
    req = urllib.request.Request(f"{COMFY_URL}/prompt", data=body, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            res = json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(_friendly_error(exc.read().decode("utf-8", errors="replace")[:600])) from exc
    except Exception as exc:
        raise RuntimeError(_friendly_error(str(exc))) from exc

    prompt_id = res.get("prompt_id")
    if not prompt_id:
        raise RuntimeError(_friendly_error(json.dumps(res, ensure_ascii=False)[:600]))

    deadline = time.monotonic() + GEN_TIMEOUT
    while time.monotonic() < deadline:
        time.sleep(0.8)
        try:
            hist = _http_get_json(f"{COMFY_URL}/history/{urllib.parse.quote(prompt_id)}", 5.0)
        except Exception:
            continue
        entry = hist.get(prompt_id) if isinstance(hist, dict) else None
        if not entry:
            continue
        status = entry.get("status", {})
        if status.get("status_str") == "error":
            msgs = [str(m) for m in status.get("messages", []) if "error" in str(m).lower()]
            raise RuntimeError(_friendly_error(" | ".join(msgs)[:500] or "执行失败，请检查 ComfyUI 日志。"))
        for node_out in entry.get("outputs", {}).values():
            imgs = node_out.get("images") if isinstance(node_out, dict) else None
            if imgs:
                return imgs[0]
    raise RuntimeError("生成超时，请检查 ComfyUI 队列与日志。")


_GEN_LOCK = threading.Lock()
_GEN_JOBS: dict[str, dict[str, Any]] = {}
_GEN_JOB_LIMIT = 32


def _build_gen_result(img: dict[str, str], meta: dict[str, Any], t0: float) -> dict[str, Any]:
    fname = str(img.get("filename", ""))
    sub = str(img.get("subfolder", ""))
    itype = str(img.get("type", "output"))
    img_url = (
        "/view?" + urllib.parse.urlencode({"filename": fname, "subfolder": sub, "type": itype})
        if (sub or itype != "output")
        else f"/output/{urllib.parse.quote(fname)}"
    )
    out_path = _resolve_safe_file(os.path.join(COMFY_DIR, "output"), fname, IMAGE_EXTS) if (not sub and itype == "output") else None
    if out_path and meta["width"] * meta["height"] >= 512 * 512 and os.path.getsize(out_path) < 4096:
        meta["warnings"].append("输出图片文件异常偏小（可能为纯黑图），请检查 ComfyUI 日志。")
    res: dict[str, Any] = {
        "ok": True,
        "image_url": img_url,
        "filename": fname,
        "seed": meta["seed"],
        "elapsed": round(time.monotonic() - t0, 2),
        "width": meta["width"],
        "height": meta["height"],
        "steps": meta["steps"],
        "cfg": meta["cfg"],
        "sampler": meta["sampler"],
        "scheduler": meta["scheduler"],
        "accel_used": meta["accel_used"],
    }
    if meta.get("checkpoint"):
        res["checkpoint"] = meta["checkpoint"]
    if meta.get("krea2_variant"):
        res["krea2_variant"] = meta["krea2_variant"]
    if meta.get("moss_edit"):
        res["moss_edit"] = True
        res["moss_edit_fast"] = bool(meta.get("moss_edit_fast", False))
        res["ref_count"] = int(meta.get("ref_count") or 0)
        res["size_follows_ref"] = bool(meta.get("size_follows_ref", False))
    if meta["warnings"]:
        res["warning"] = "；".join(meta["warnings"])
    return res


def _prune_gen_jobs_locked() -> None:
    if len(_GEN_JOBS) <= _GEN_JOB_LIMIT:
        return
    finished = sorted(
        ((jid, j["created_at"]) for jid, j in _GEN_JOBS.items() if j.get("status") != "running"),
        key=lambda kv: kv[1],
    )
    while len(_GEN_JOBS) > _GEN_JOB_LIMIT and finished:
        jid, _ = finished.pop(0)
        _GEN_JOBS.pop(jid, None)


def _start_gen_job(wf: dict[str, Any], meta: dict[str, Any], t0: float) -> str:
    job_id = secrets.token_hex(8)
    with _GEN_LOCK:
        _GEN_JOBS[job_id] = {"status": "running", "created_at": time.monotonic(), "t0": t0, "result": None}
        _prune_gen_jobs_locked()

    def _worker() -> None:
        try:
            img = _submit_and_wait(wf)
            res = _build_gen_result(img, meta, t0)
            payload = {"status": "done", "result": res}
        except Exception as exc:
            payload = {"status": "error", "result": {"ok": False, "error": _friendly_error(str(exc))}}
        with _GEN_LOCK:
            entry = _GEN_JOBS.get(job_id)
            if entry is not None:
                entry["status"] = payload["status"]
                entry["result"] = payload["result"]
                entry["finished_at"] = time.monotonic()

    threading.Thread(target=_worker, name=f"gen-{job_id}", daemon=True).start()
    return job_id


def _get_gen_job(job_id: str) -> dict[str, Any] | None:
    with _GEN_LOCK:
        entry = _GEN_JOBS.get(job_id)
        if entry is None:
            return None
        if entry["status"] == "running":
            return {"ok": True, "status": "running", "elapsed": round(time.monotonic() - entry["t0"], 1)}
        res = dict(entry["result"] or {"ok": False, "error": "未知错误"})
        res["status"] = entry["status"]
        return res


# ---------------------------------------------------------------------------
# Multi-view 3D generation (native ComfyUI Hunyuan3D-2mv -> .glb)
# ---------------------------------------------------------------------------

def _patch_glb_preview_header(full_path: str, mode: str) -> tuple[bytes, int, int] | None:
    """Rewrite only the glTF 2.0 JSON chunk of a .glb for instant 'unlit' or 'clay' preview.
    Returns (new_header_and_json_chunk, bin_offset, bin_size) or None if fallback to raw file.
    """
    if mode not in ("unlit", "clay"):
        return None
    try:
        file_size = os.path.getsize(full_path)
        if file_size < 20:
            return None
        with open(full_path, "rb") as f:
            hdr = f.read(20)
            if len(hdr) < 20:
                return None
            magic, version, total_len, chunk_len, chunk_type = struct.unpack("<4sIIII", hdr)
            if magic != b"glTF" or version != 2 or chunk_type != 0x4E4F534A:  # "JSON"
                return None
            if chunk_len <= 0 or chunk_len > 32 * 1024 * 1024 or 20 + chunk_len > file_size:
                return None
            raw_json = f.read(chunk_len)
            if len(raw_json) != chunk_len:
                return None
        gltf = json.loads(raw_json.decode("utf-8"))
        if not isinstance(gltf, dict):
            return None
        mats = gltf.get("materials")
        if not isinstance(mats, list) or not mats:
            return None
        if mode == "unlit":
            ext_used = gltf.get("extensionsUsed")
            if not isinstance(ext_used, list):
                ext_used = []
            if "KHR_materials_unlit" not in ext_used:
                ext_used.append("KHR_materials_unlit")
            gltf["extensionsUsed"] = ext_used
            for m in mats:
                if not isinstance(m, dict):
                    continue
                exts = m.get("extensions")
                if not isinstance(exts, dict):
                    exts = {}
                exts["KHR_materials_unlit"] = {}
                m["extensions"] = exts
                m.pop("occlusionTexture", None)
                m.pop("normalTexture", None)
                m.pop("emissiveTexture", None)
                m["emissiveFactor"] = [0.0, 0.0, 0.0]
                pbr = m.get("pbrMetallicRoughness")
                if isinstance(pbr, dict):
                    pbr.pop("metallicRoughnessTexture", None)
                    pbr["metallicFactor"] = 0.0
                    pbr["roughnessFactor"] = 1.0
        elif mode == "clay":
            for m in mats:
                if not isinstance(m, dict):
                    continue
                exts = m.get("extensions")
                if isinstance(exts, dict):
                    exts.pop("KHR_materials_unlit", None)
                    if not exts:
                        m.pop("extensions", None)
                m.pop("occlusionTexture", None)
                m.pop("normalTexture", None)
                m.pop("emissiveTexture", None)
                m["emissiveFactor"] = [0.0, 0.0, 0.0]
                m["pbrMetallicRoughness"] = {
                    "baseColorFactor": [0.86, 0.86, 0.90, 1.0],
                    "metallicFactor": 0.0,
                    "roughnessFactor": 0.92,
                }
        new_json = json.dumps(gltf, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        pad = (-len(new_json)) % 4
        if pad:
            new_json += b" " * pad
        bin_offset = 20 + chunk_len
        bin_size = max(0, file_size - bin_offset)
        new_total = 12 + 8 + len(new_json) + bin_size
        out_hdr = struct.pack("<4sIIII", b"glTF", 2, new_total, len(new_json), 0x4E4F534A) + new_json
        return out_hdr, bin_offset, bin_size
    except Exception:
        return None


def _list_3d_outputs(comfy_dir: str | None = None, limit: int = 24) -> list[dict[str, Any]]:
    out_dir = os.path.join(comfy_dir or COMFY_DIR, "output")
    if not os.path.isdir(out_dir):
        return []
    items: list[dict[str, Any]] = []
    for root, dirs, files in os.walk(out_dir):
        rel_root = os.path.relpath(root, out_dir)
        depth = 0 if rel_root == "." else len(rel_root.split(os.sep))
        if depth >= 2:
            dirs[:] = []
        for name in files:
            if os.path.splitext(name)[1].lower() not in GLB_EXTS:
                continue
            rel = name if rel_root == "." else f"{rel_root.replace(os.sep, '/')}/{name}"
            full = _resolve_safe_file(out_dir, rel, GLB_EXTS)
            if not full:
                continue
            try:
                st = os.stat(full)
            except OSError:
                continue
            items.append({
                "name": rel,
                "filename": os.path.basename(full),
                "url": "/3d/file?name=" + urllib.parse.quote(rel),
                "size": st.st_size,
                "mtime": int(st.st_mtime),
            })
    items.sort(key=lambda x: (x["mtime"], x["name"]), reverse=True)
    return items[:limit]


def build_3d_workflow(
    views: dict[str, str],
    steps: int = 25,
    cfg: float = 7.5,
    seed: int | str | None = None,
    octree_resolution: int = 256,
    resolution: int = 3072,
    paint_enabled: bool = False,
    texture_size: int = 2048,
    target_faces: int = 40000,
    models_info: dict[str, Any] | None = None,
    has_hy3d: bool | None = None,
    has_paint: bool | None = None,
    comfy_dir: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    info = models_info if models_info is not None else discover_models(comfy_dir=comfy_dir, check_remote=False)
    h_info = info.get("hy3d_mv") or {}
    if not h_info.get("ready") or not h_info.get("file"):
        raise ValueError(f"未找到多视图 3D 模型（{HY3D_MV_FILENAME}），请先在「🧊 3D」页签点击一键下载（~4.93 GB）。")
    if not (check_hy3d_mv_available() if has_hy3d is None else bool(has_hy3d)):
        raise ValueError("当前 ComfyUI 缺少原生 Hunyuan3D 多视图节点（Hunyuan3Dv2ConditioningMultiView / SaveGLB），请确认 ComfyUI 版本。")
    if paint_enabled and not (check_hy3d_paint_available() if has_paint is None else bool(has_paint)):
        raise ValueError("未检测到上色节点（Hunyuan3DPaintROCm），请先重启 ComfyUI 后刷新重试。")

    clean_views = {k: str(v).strip() for k, v in (views or {}).items() if k in ("front", "left", "back", "right") and v and str(v).strip()}
    if not clean_views.get("front"):
        raise ValueError("请至少上传「正面」参考图。")

    try:
        eff_steps = max(4, min(60, int(float(steps))))
    except (TypeError, ValueError):
        eff_steps = 25
    eff_cfg = _clamp_float(cfg, 1.0, 15.0, 7.5)
    try:
        eff_octree = max(128, min(512, int(round(int(float(octree_resolution)) / 64.0) * 64)))
    except (TypeError, ValueError):
        eff_octree = 256
    try:
        eff_res = max(1024, min(4096, int(float(resolution))))
    except (TypeError, ValueError):
        eff_res = 3072
    try:
        eff_tex = int(float(texture_size))
        if eff_tex not in (1024, 2048, 4096):
            eff_tex = 2048
    except (TypeError, ValueError):
        eff_tex = 2048
    try:
        eff_faces = max(0, min(500000, int(float(target_faces))))
    except (TypeError, ValueError):
        eff_faces = 40000

    if seed in (None, "", -1, "-1"):
        eff_seed = random.randint(0, 2**32 - 1)
    else:
        try:
            s_int = int(seed)
            eff_seed = random.randint(0, 2**32 - 1) if s_int < 0 else (s_int % (2**53))
        except (TypeError, ValueError):
            eff_seed = random.randint(0, 2**32 - 1)

    wf: dict[str, Any] = {}
    seq = 1

    def add(class_type: str, inputs: dict[str, Any]) -> str:
        nonlocal seq
        nid = str(seq)
        seq += 1
        wf[nid] = {"class_type": class_type, "inputs": inputs}
        return nid

    ckpt_name = str(h_info["file"])
    ckpt_id = add("ImageOnlyCheckpointLoader", {"ckpt_name": ckpt_name})
    ms_id = add("ModelSamplingAuraFlow", {"model": [ckpt_id, 0], "sampling": "flow", "shift": 1.0})

    cond_inputs: dict[str, Any] = {}
    front_load_id: str | None = None
    for slot in ("front", "left", "back", "right"):
        fname = clean_views.get(slot)
        if not fname:
            continue
        load_id = add("LoadImage", {"image": fname})
        if slot == "front":
            front_load_id = load_id
        enc_id = add("CLIPVisionEncode", {"clip_vision": [ckpt_id, 1], "crop": "none", "image": [load_id, 0]})
        cond_inputs[slot] = [enc_id, 0]

    cond_id = add("Hunyuan3Dv2ConditioningMultiView", cond_inputs)
    lat_id = add("EmptyLatentHunyuan3Dv2", {"batch_size": 1, "resolution": eff_res})
    ks_id = add(
        "KSampler",
        {
            "model": [ms_id, 0],
            "positive": [cond_id, 0],
            "negative": [cond_id, 1],
            "latent_image": [lat_id, 0],
            "seed": eff_seed,
            "steps": eff_steps,
            "cfg": eff_cfg,
            "sampler_name": "euler",
            "scheduler": "normal",
            "denoise": 1.0,
        },
    )
    vae_id = add(
        "VAEDecodeHunyuan3D",
        {"samples": [ks_id, 0], "vae": [ckpt_id, 2], "num_chunks": 8000, "octree_resolution": eff_octree},
    )
    mesh_id = add("VoxelToMesh", {"voxel": [vae_id, 0], "algorithm": "surface net", "threshold": 0.6})
    out_mesh_ref: list[Any] = [mesh_id, 0]
    save_prefix = f"{HY3D_OUT_SUBDIR}/hy3d_mv"
    if paint_enabled and front_load_id is not None:
        view_res_val = _coerce_paint_combo("view_resolution", 512) if has_paint is None else 512
        tex_size_val = _coerce_paint_combo("texture_size", eff_tex) if has_paint is None else eff_tex
        pl_id = add(
            "Hunyuan3DPaintLoaderROCm",
            {
                "views": 6,
                "view_resolution": view_res_val,
                "texture_size": tex_size_val,
                "downsample": False,
                "target_faces": eff_faces,
            },
        )
        p_id = add(
            "Hunyuan3DPaintROCm",
            {
                "paint": [pl_id, 0],
                "mesh": [mesh_id, 0],
                "image": [front_load_id, 0],
                "attention": "auto",
                "keep_loaded": False,
                "seed": eff_seed % (2**32),
                "staged": False,
                "tile_size": 0,
            },
        )
        out_mesh_ref = [p_id, 0]
        save_prefix = f"{HY3D_OUT_SUBDIR}/hy3d_mv_painted"
    add("SaveGLB", {"mesh": out_mesh_ref, "filename_prefix": save_prefix})

    meta: dict[str, Any] = {
        "model": "hy3d_mv",
        "checkpoint": ckpt_name,
        "views": list(clean_views.keys()),
        "steps": eff_steps,
        "cfg": eff_cfg,
        "seed": eff_seed,
        "octree_resolution": eff_octree,
        "resolution": eff_res,
        "painted": bool(paint_enabled),
    }
    if paint_enabled:
        meta["texture_size"] = eff_tex
        meta["target_faces"] = eff_faces
    return wf, meta


def build_pixal_trellis_workflow(
    engine: str,
    views: dict[str, str],
    quality: str = "hq",
    texture_mode: str = "native",
    texture_size: int = 2048,
    target_faces: int = 100000,
    bg_remove: bool = True,
    clean_pbr: bool = False,
    fov: float = 20.0,
    seed: int | str | None = None,
    struct_res: str | None = None,
    upsample_res: int | None = None,
    remesh_res: int | None = None,
    steps_struct: int | None = None,
    steps_shape: int | None = None,
    steps_upsample: int | None = None,
    steps_tex: int | None = None,
    models_info: dict[str, Any] | None = None,
    nodes_info: dict[str, Any] | None = None,
    comfy_dir: str | None = None,
    comfy_url: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    eng_key = str(engine or "pixal3d_mv").strip().lower()
    if eng_key not in ("pixal3d_mv", "pixal3d", "trellis2"):
        raise ValueError(f"不支持的 3D 引擎：{eng_key}")
    tex_mode = str(texture_mode or "native").strip().lower()
    if tex_mode not in ALLOWED_3D_TEX_MODES:
        tex_mode = "native"

    info = models_info if models_info is not None else discover_models(comfy_dir=comfy_dir, check_remote=False)
    s3d = info.get("stack3d") if isinstance(info.get("stack3d"), dict) else discover_3d_stack(comfy_dir=comfy_dir, check_remote=False)
    engines_map = s3d.get("engines") or {}
    helpers = s3d.get("helpers") or {}
    eng_entry = engines_map.get(eng_key) or {}
    if not eng_entry.get("ready") or not eng_entry.get("file"):
        raise ValueError(f"未找到 {eng_entry.get('label', eng_key)} 模型权重，请先运行 start_3d.sh 部署 3D 模型栈。")

    shape_vae_file = (helpers.get("shape_vae") or {}).get("file")
    tex_vae_file = (helpers.get("texture_vae") or {}).get("file")
    dino_file = (helpers.get("dino_v3") or {}).get("file")
    birefnet_file = (helpers.get("birefnet") or {}).get("file")
    moge_file = (helpers.get("moge2") or {}).get("file")
    if not shape_vae_file or not dino_file:
        raise ValueError("缺少共享编码器（trellis_2_shape_vae_bf16 / dino_v3_L_naf_fp32），请先运行 start_3d.sh。")
    if tex_mode == "native" and not tex_vae_file:
        raise ValueError("原生 PBR 贴图需要 trellis_2_texture_vae_bf16.safetensors，请切换为「仅白模」或先运行 start_3d.sh。")
    if eng_key == "pixal3d" and not moge_file:
        raise ValueError("Pixal3D 单图需要 moge_2_vitl_normal_fp16.safetensors，请先运行 start_3d.sh。")

    nodes = nodes_info if nodes_info is not None else (s3d.get("nodes") or _check_3d_nodes(comfy_url))
    if eng_key == "pixal3d_mv" and not nodes.get("pixal3d_mv"):
        raise ValueError("当前 ComfyUI 缺少 Pixal3DMultiViewConditioning 节点（需 ComfyUI >= 0.48.0）。")
    if eng_key == "pixal3d" and not (nodes.get("pixal3d") and nodes.get("moge")):
        raise ValueError("当前 ComfyUI 缺少 Pixal3DConditioning 或 MoGe 节点（需 ComfyUI >= 0.48.0）。")
    if eng_key == "trellis2" and not nodes.get("trellis2"):
        raise ValueError("当前 ComfyUI 缺少 Trellis2Conditioning 节点（需 ComfyUI >= 0.48.0）。")
    if not nodes.get("trellis_core"):
        raise ValueError("当前 ComfyUI 缺少 TRELLIS.2 核心采样/解码节点（需 ComfyUI >= 0.48.0）。")
    if not nodes.get("post_mesh"):
        raise ValueError("当前 ComfyUI 缺少 RemeshMesh / MeshSmoothNormals / UnwrapMesh 节点（需 ComfyUI >= 0.48.0）。")
    if tex_mode == "native" and not (nodes.get("trellis_tex") and nodes.get("pbr_bake")):
        raise ValueError("当前 ComfyUI 缺少原生 PBR 贴图烘焙节点（需 ComfyUI >= 0.48.0），可先切换为「Hy3D-2.1 重上色」或「仅白模」。")
    if tex_mode == "paint" and not nodes.get("hy3d_paint"):
        raise ValueError("未检测到 Hunyuan3D-2.1 Paint 重上色节点（ComfyUI-3D-rocm），请先安装插件并重启 ComfyUI。")
    use_save_3d_adv = bool(nodes.get("save_3d_adv"))
    if not use_save_3d_adv and not nodes.get("save_glb"):
        raise ValueError("当前 ComfyUI 缺少 Save3DAdvanced / SaveGLB 导出节点。")
    use_bg_rm = bool(bg_remove and birefnet_file and nodes.get("bg_remove"))

    clean_views = {k: str(v).strip() for k, v in (views or {}).items() if k in ("front", "left", "back", "right") and v and str(v).strip()}
    if not clean_views.get("front"):
        raise ValueError("请至少上传「正面」参考图。")

    preset = T3D_QUALITY_PRESETS.get(str(quality or "hq").lower(), T3D_QUALITY_PRESETS["hq"])
    eff_struct_res = str(struct_res or preset["struct_res"])
    if eff_struct_res not in ("32", "64"):
        eff_struct_res = "32"
    try:
        eff_upsample = int(upsample_res or preset["upsample_res"])
        if eff_upsample not in (1024, 1536):
            eff_upsample = 1536 if eff_upsample > 1280 else 1024
    except (TypeError, ValueError):
        eff_upsample = int(preset["upsample_res"])
    try:
        eff_remesh = int(remesh_res or preset["remesh_res"])
        eff_remesh = max(256, min(1024, eff_remesh))
    except (TypeError, ValueError):
        eff_remesh = int(preset["remesh_res"])
    def _clamp_steps(val: Any, fallback: int) -> int:
        try:
            return max(4, min(40, int(float(val)))) if val not in (None, "") else fallback
        except (TypeError, ValueError):
            return fallback

    eff_steps_struct = _clamp_steps(steps_struct, int(preset["steps_struct"]))
    eff_steps_shape = _clamp_steps(steps_shape, int(preset["steps_shape"]))
    eff_steps_upsample = _clamp_steps(steps_upsample, int(preset["steps_upsample"]))
    eff_steps_tex = _clamp_steps(steps_tex, int(preset["steps_tex"]))
    eff_fov = _clamp_float(fov, 10.0, 90.0, 20.0)
    try:
        eff_tex = int(float(texture_size))
        if eff_tex not in (1024, 2048, 4096):
            eff_tex = 2048
    except (TypeError, ValueError):
        eff_tex = 2048
    try:
        eff_faces = max(0, min(700000, int(float(target_faces))))
    except (TypeError, ValueError):
        eff_faces = 100000

    if seed in (None, "", -1, "-1"):
        eff_seed = random.randint(0, 2**32 - 1)
    else:
        try:
            s_int = int(seed)
            eff_seed = random.randint(0, 2**32 - 1) if s_int < 0 else (s_int % (2**32))
        except (TypeError, ValueError):
            eff_seed = random.randint(0, 2**32 - 1)

    wf: dict[str, Any] = {}
    seq = 1

    def add(class_type: str, inputs: dict[str, Any]) -> str:
        nonlocal seq
        nid = str(seq)
        seq += 1
        wf[nid] = {"class_type": class_type, "inputs": inputs}
        return nid

    rm_has_res = bool(nodes.get("rm_has_res")) if "rm_has_res" in nodes else (
        use_bg_rm and nodes_info is None and _node_supports_input("RemoveBackground", "resolution", comfy_url)
    )
    bg_model_id = add("LoadBackgroundRemovalModel", {"bg_removal_name": birefnet_file}) if use_bg_rm else None

    def _prep_view(fname: str) -> tuple[str, str]:
        load_id = add("LoadImage", {"image": fname})
        if not use_bg_rm or bg_model_id is None:
            return load_id, load_id
        rm_inp: dict[str, Any] = {"bg_removal_model": [bg_model_id, 0], "image": [load_id, 0]}
        if rm_has_res:
            rm_inp["resolution"] = 1024
        rm_id = add("RemoveBackground", rm_inp)
        cropped_id = add(
            "ImageCropToMask",
            {
                "background": "#000000",
                "grow_mask": 0,
                "height": 1024,
                "images": [load_id, 0],
                "masks": [rm_id, 0],
                "pad_factor": 1.1,
                "width": 1024,
            },
        )
        return load_id, cropped_id

    clip_id = add("CLIPVisionLoader", {"clip_name": dino_file})
    svae_id = add("VAELoader", {"vae_name": shape_vae_file})
    unet_id = add("UNETLoader", {"unet_name": str(eng_entry["file"]), "weight_dtype": "default"})

    used_views: list[str] = []
    front_raw_id = ""
    front_img_id = ""
    if eng_key == "pixal3d_mv":
        cond_in: dict[str, Any] = {"clip_vision_model": [clip_id, 0], "fov": eff_fov}
        for slot in ("front", "left", "back", "right"):
            fname = clean_views.get(slot)
            if not fname:
                continue
            raw_id, img_id = _prep_view(fname)
            cond_in[slot] = [img_id, 0]
            used_views.append(slot)
            if slot == "front":
                front_raw_id = raw_id
                front_img_id = img_id
        cond_id = add("Pixal3DMultiViewConditioning", cond_in)
    elif eng_key == "pixal3d":
        front_raw_id, front_img_id = _prep_view(clean_views["front"])
        used_views.append("front")
        moge_loader = add("LoadMoGeModel", {"model_name": moge_file})
        moge_inf = add(
            "MoGeInference",
            {
                "apply_mask": True,
                "batch_size": 4,
                "force_projection": True,
                "fov_x_degrees": 0,
                "image": [front_img_id, 0],
                "moge_model": [moge_loader, 0],
                "refine_steps": 3,
                "resolution_level": 9,
            },
        )
        fov_id = add("MoGeGeometryToFOV", {"axis": "horizontal", "moge_geometry": [moge_inf, 0], "unit": "degrees"})
        cond_id = add(
            "Pixal3DConditioning",
            {"camera_angle_x": [fov_id, 0], "clip_vision_model": [clip_id, 0], "image": [front_img_id, 0]},
        )
    else:
        front_raw_id, front_img_id = _prep_view(clean_views["front"])
        used_views.append("front")
        cond_id = add("Trellis2Conditioning", {"clip_vision_model": [clip_id, 0], "image": [front_img_id, 0]})

    # Sparse structure stage
    cfg_struct = add("CFGOverride", {"cfg": 1, "end_percent": 1, "model": [unet_id, 0], "start_percent": 0.667})
    res_struct = add("RescaleCFG", {"model": [cfg_struct, 0], "multiplier": 0.7})
    ms_struct = add("ModelSamplingSD3", {"model": [res_struct, 0], "shift": 5})
    empty_struct = add("EmptyTrellis2LatentStructure", {"batch_size": 1})
    ks_struct = add(
        "KSampler",
        {
            "cfg": 7.5,
            "denoise": 1,
            "latent_image": [empty_struct, 0],
            "model": [ms_struct, 0],
            "negative": [cond_id, 1],
            "positive": [cond_id, 0],
            "sampler_name": "euler",
            "scheduler": "normal",
            "seed": eff_seed,
            "steps": eff_steps_struct,
        },
    )
    dec_struct = add("VaeDecodeStructureTrellis2", {"resolution": eff_struct_res, "samples": [ks_struct, 0], "vae": [svae_id, 0]})

    # Shape + upsample stages
    cfg_shape = add("CFGOverride", {"cfg": 1, "end_percent": 1, "model": [unet_id, 0], "start_percent": 0.769})
    res_shape = add("RescaleCFG", {"model": [cfg_shape, 0], "multiplier": 0.5})
    shape_stage = add("Trellis2ShapeStage", {"negative": [cond_id, 1], "positive": [cond_id, 0], "voxel": [dec_struct, 0]})
    ks_shape = add(
        "KSampler",
        {
            "cfg": 7.5,
            "denoise": 1,
            "latent_image": [shape_stage, 2],
            "model": [res_shape, 0],
            "negative": [shape_stage, 1],
            "positive": [shape_stage, 0],
            "sampler_name": "euler",
            "scheduler": "normal",
            "seed": (eff_seed + 1) % (2**32),
            "steps": eff_steps_shape,
        },
    )
    up_stage = add(
        "Trellis2UpsampleStage",
        {
            "negative": [shape_stage, 1],
            "positive": [shape_stage, 0],
            "shape_latent": [ks_shape, 0],
            "target_resolution": eff_upsample,
            "vae": [svae_id, 0],
        },
    )
    ks_up = add(
        "KSampler",
        {
            "cfg": 7.5,
            "denoise": 1,
            "latent_image": [up_stage, 2],
            "model": [res_shape, 0],
            "negative": [up_stage, 1],
            "positive": [up_stage, 0],
            "sampler_name": "euler",
            "scheduler": "simple",
            "seed": (eff_seed + 1) % (2**32),
            "steps": eff_steps_upsample,
        },
    )
    dec_shape = add("VaeDecodeShapeTrellis", {"samples": [ks_up, 0], "vae": [svae_id, 0]})

    # Mesh post-processing (Remesh -> optional Decimate -> SmoothNormals)
    mesh_info = add("GetMeshInfo", {"mesh": [dec_shape, 0]})
    remesh_id = add(
        "RemeshMesh",
        {
            "band": 1,
            "drop_small_components": 0.01,
            "fix_poles": False,
            "mesh": [mesh_info, 0],
            "precluster_max_verts": 20000000,
            "project_back": 0,
            "resolution": eff_remesh,
            "sign_mode": "solid",
            "sign_mode.fill": 20,
            "sign_mode.qef": False,
            "smooth_iters": 20,
        },
    )
    cur_mesh_id = (
        add("DecimateMesh", {"mesh": [remesh_id, 0], "placement_mode": "midpoint", "target_face_count": eff_faces})
        if eff_faces > 0
        else remesh_id
    )
    smooth_id = add("MeshSmoothNormals", {"crease_angle": 180, "mesh": [cur_mesh_id, 0]})

    out_mesh_ref: list[Any] = [smooth_id, 0]
    save_prefix = f"{T3D_OUT_SUBDIR}/{eng_key}_{tex_mode}"
    if tex_mode == "native" and tex_vae_file:
        tvae_id = add("VAELoader", {"vae_name": tex_vae_file})
        tex_stage = add("Trellis2TextureStage", {"negative": [up_stage, 1], "positive": [up_stage, 0], "shape_latent": [ks_up, 0]})
        ks_tex = add(
            "KSampler",
            {
                "cfg": 1,
                "denoise": 1,
                "latent_image": [tex_stage, 2],
                "model": [unet_id, 0],
                "negative": [tex_stage, 1],
                "positive": [tex_stage, 0],
                "sampler_name": "euler",
                "scheduler": "normal",
                "seed": (eff_seed + 2) % (2**32),
                "steps": eff_steps_tex,
            },
        )
        dec_tex = add("VaeDecodeTextureTrellis", {"samples": [ks_tex, 0], "shape_subdivides": [dec_shape, 1], "vae": [tvae_id, 0]})
        unwrap_id = add(
            "UnwrapMesh",
            {"mesh": [smooth_id, 0], "padding": 1, "resolution": eff_tex, "segmenter": "pec", "weld_distance": 0.0002},
        )
        bake_tex = add(
            "BakeTextureFromVoxel",
            {"mesh": [unwrap_id, 0], "reference_mesh": [dec_shape, 0], "texture_size": eff_tex, "voxel_colors": [dec_tex, 0]},
        )
        if clean_pbr:
            apply_id = add(
                "ApplyTextureToMesh",
                {
                    "base_color": [bake_tex, 0],
                    "mesh": [unwrap_id, 0],
                },
            )
            save_prefix = f"{T3D_OUT_SUBDIR}/{eng_key}_clean"
        else:
            bake_nrm = add(
                "BakeNormalMapFromMesh",
                {"cage_distance": 0.05, "high_poly": [remesh_id, 0], "ignore_backfaces": True, "low_poly": [unwrap_id, 0], "resolution": min(eff_tex, 2048)},
            )
            bake_ao = add(
                "BakeAmbientOcclusion",
                {"bias": 0.01, "high_poly": [remesh_id, 0], "low_poly": [unwrap_id, 0], "max_distance": 0.71, "resolution": 1024, "samples": 64, "strength": 1},
            )
            apply_id = add(
                "ApplyTextureToMesh",
                {
                    "base_color": [bake_tex, 0],
                    "mesh": [unwrap_id, 0],
                    "metallic": [bake_tex, 1],
                    "normal_map": [bake_nrm, 0],
                    "occlusion": [bake_ao, 0],
                    "roughness": [bake_tex, 2],
                },
            )
        final_smooth = add("MeshSmoothNormals", {"crease_angle": 180, "mesh": [apply_id, 0]})
        out_mesh_ref = [final_smooth, 0]
    elif tex_mode == "paint":
        if "paint_view_res_opts" in nodes:
            view_res_val = _coerce_combo_from_options(nodes["paint_view_res_opts"], 512)
        else:
            view_res_val = _coerce_paint_combo("view_resolution", 512, comfy_url) if nodes_info is None else 512
        if "paint_tex_size_opts" in nodes:
            tex_size_val = _coerce_combo_from_options(nodes["paint_tex_size_opts"], eff_tex)
        else:
            tex_size_val = _coerce_paint_combo("texture_size", eff_tex, comfy_url) if nodes_info is None else eff_tex
        pl_id = add(
            "Hunyuan3DPaintLoaderROCm",
            {
                "views": 6,
                "view_resolution": view_res_val,
                "texture_size": tex_size_val,
                "downsample": False,
                "target_faces": 0,
            },
        )
        p_id = add(
            "Hunyuan3DPaintROCm",
            {
                "paint": [pl_id, 0],
                "mesh": [smooth_id, 0],
                "image": [front_raw_id or front_img_id, 0],
                "attention": "auto",
                "keep_loaded": False,
                "seed": eff_seed,
                "staged": False,
                "tile_size": 0,
            },
        )
        out_mesh_ref = [p_id, 0]

    if use_save_3d_adv:
        m2f_id = add("MeshToFile3D", {"mesh": out_mesh_ref})
        add("Save3DAdvanced", {"filename_prefix": save_prefix, "height": 1024, "model_3d": [m2f_id, 0], "viewport_state": "", "width": 1024})
    else:
        add("SaveGLB", {"filename_prefix": save_prefix, "mesh": out_mesh_ref})

    meta: dict[str, Any] = {
        "engine": eng_key,
        "model": eng_key,
        "checkpoint": str(eng_entry["file"]),
        "precision": eng_entry.get("precision", ""),
        "views": used_views,
        "quality": quality,
        "struct_res": eff_struct_res,
        "upsample_res": eff_upsample,
        "remesh_res": eff_remesh,
        "steps": eff_steps_shape,
        "steps_struct": eff_steps_struct,
        "steps_upsample": eff_steps_upsample,
        "steps_tex": eff_steps_tex,
        "texture_mode": tex_mode,
        "clean_pbr": bool(clean_pbr and tex_mode == "native"),
        "painted": tex_mode in ("native", "paint"),
        "texture_size": eff_tex,
        "target_faces": eff_faces,
        "bg_remove": use_bg_rm,
        "seed": eff_seed,
        "save_prefix": save_prefix,
    }
    if eng_key == "pixal3d_mv":
        meta["fov"] = eff_fov
    return wf, meta


def _submit_and_wait_3d(workflow: dict[str, Any], t0_wall: float, expected_prefix: str = "") -> dict[str, str]:
    body = json.dumps({"prompt": workflow, "client_id": secrets.token_hex(8)}).encode("utf-8")
    req = urllib.request.Request(f"{COMFY_URL}/prompt", data=body, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            res = json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(_friendly_error(exc.read().decode("utf-8", errors="replace")[:800])) from exc
    except Exception as exc:
        raise RuntimeError(_friendly_error(str(exc))) from exc

    node_errors = res.get("node_errors")
    if isinstance(node_errors, dict) and node_errors:
        raise RuntimeError(_friendly_error("节点校验失败：" + json.dumps(node_errors, ensure_ascii=False)[:700]))

    prompt_id = res.get("prompt_id")
    if not prompt_id:
        raise RuntimeError(_friendly_error(json.dumps(res, ensure_ascii=False)[:600]))

    deadline = time.monotonic() + max(GEN_3D_TIMEOUT, 60.0)
    while time.monotonic() < deadline:
        time.sleep(1.0)
        try:
            hist = _http_get_json(f"{COMFY_URL}/history/{urllib.parse.quote(prompt_id)}", 5.0)
        except Exception:
            continue
        entry = hist.get(prompt_id) if isinstance(hist, dict) else None
        if not entry:
            continue
        status = entry.get("status", {})
        if status.get("status_str") == "error":
            msgs = [str(m) for m in status.get("messages", []) if "error" in str(m).lower()]
            raise RuntimeError(_friendly_error(" | ".join(msgs)[:500] or "3D 生成失败，请检查 ComfyUI 日志。"))
        # Scan every output bucket (ComfyUI versions may report under '3d', 'mesh', 'gltf', 'files', or 'images')
        for node_out in entry.get("outputs", {}).values():
            if not isinstance(node_out, dict):
                continue
            for val in node_out.values():
                if not isinstance(val, list):
                    continue
                for item in val:
                    if isinstance(item, dict) and str(item.get("filename", "")).lower().endswith(".glb"):
                        return {
                            "filename": str(item.get("filename", "")),
                            "subfolder": str(item.get("subfolder", "")),
                            "type": str(item.get("type", "output")),
                        }
        if status.get("completed"):
            pref = expected_prefix.strip("/").lower()
            recent = [x for x in _list_3d_outputs(COMFY_DIR, limit=12) if x.get("mtime", 0) >= int(t0_wall) - 2]
            if pref:
                matched = [x for x in recent if str(x.get("name", "")).lower().startswith(pref)]
                if matched:
                    recent = matched
            if recent:
                rel = recent[0]["name"]
                sub, _, fn = rel.rpartition("/")
                return {"filename": fn, "subfolder": sub, "type": "output"}
            raise RuntimeError("3D 任务已完成但未找到生成的 .glb 文件，请检查 ComfyUI 日志。")
    raise RuntimeError("3D 生成超时，请检查 ComfyUI 队列与日志。")


def _start_3d_job(
    wf: dict[str, Any],
    meta: dict[str, Any],
    t0: float,
    t0_wall: float,
    cleanup_paths: list[str] | None = None,
) -> str:
    job_id = secrets.token_hex(8)
    to_clean = list(cleanup_paths or [])
    with _GEN_LOCK:
        _GEN_JOBS[job_id] = {"status": "running", "created_at": time.monotonic(), "t0": t0, "result": None}
        _prune_gen_jobs_locked()

    def _worker() -> None:
        try:
            glb = _submit_and_wait_3d(wf, t0_wall, str(meta.get("save_prefix", "")))
            fname = glb["filename"]
            sub = glb["subfolder"].strip("/")
            rel = f"{sub}/{fname}" if sub else fname
            out_path = _resolve_safe_file(os.path.join(COMFY_DIR, "output"), rel, GLB_EXTS)
            size_bytes = os.path.getsize(out_path) if out_path else 0
            res = {
                "ok": True,
                "name": rel,
                "filename": fname,
                "url": "/3d/file?name=" + urllib.parse.quote(rel),
                "size": size_bytes,
                "elapsed": round(time.monotonic() - t0, 2),
                **meta,
            }
            payload = {"status": "done", "result": res}
        except Exception as exc:
            payload = {"status": "error", "result": {"ok": False, "error": _friendly_error(str(exc))}}
        finally:
            for p in to_clean:
                try:
                    os.unlink(p)
                except OSError:
                    pass
        with _GEN_LOCK:
            entry = _GEN_JOBS.get(job_id)
            if entry is not None:
                entry["status"] = payload["status"]
                entry["result"] = payload["result"]
                entry["finished_at"] = time.monotonic()

    threading.Thread(target=_worker, name=f"gen3d-{job_id}", daemon=True).start()
    return job_id


def _parse_safe_int(val: Any, lo: int, hi: int, default: int) -> int:
    if isinstance(val, bool) or val in (None, ""):
        return default
    try:
        num = float(val)
        if not math.isfinite(num):
            return default
        return max(lo, min(hi, int(num)))
    except (TypeError, ValueError, OverflowError):
        return default


def _parse_safe_seed(seed: Any) -> int:
    if isinstance(seed, bool) or seed in (None, "", -1, "-1"):
        return random.randint(0, 2**32 - 1)
    try:
        s_int = int(seed)
        return random.randint(0, 2**32 - 1) if s_int < 0 else (s_int % (2**32))
    except (TypeError, ValueError, OverflowError):
        return random.randint(0, 2**32 - 1)


def _save_mesh_b64(data_str: str, filename: str, input_3d_dir: str) -> tuple[str, str]:
    """Decode base64 mesh (.glb/.gltf/.obj/.stl) into ComfyUI/input/3d/ and return (rel_for_load3d, abs_path)."""
    if not isinstance(data_str, str) or not data_str.strip():
        raise ValueError("模型文件内容为空。")
    payload = data_str.strip()
    if payload.startswith("data:"):
        hdr, sep, rest = payload.partition(",")
        if not sep or ";base64" not in hdr.lower():
            raise ValueError("模型 data URI 必须是 base64 编码。")
        payload = rest
    payload = re.sub(r"\s+", "", payload)
    ext = os.path.splitext(str(filename or "upload.glb").strip())[1].lower()
    if ext not in MESH_UPLOAD_EXTS:
        raise ValueError("仅支持上传 .glb / .gltf / .obj / .stl 模型文件。")
    if len(payload) > (MAX_MESH_UPLOAD_BYTES * 4 // 3) + 64:
        raise ValueError(f"上传模型超过 {MAX_MESH_UPLOAD_BYTES // (1024 * 1024)} MB 限制。")
    try:
        raw = base64.b64decode(payload, validate=True)
    except Exception as exc:
        raise ValueError("模型 base64 数据损坏，请重新选择文件。") from exc
    if not raw:
        raise ValueError("模型文件内容为空。")
    if len(raw) > MAX_MESH_UPLOAD_BYTES:
        raise ValueError(f"上传模型超过 {MAX_MESH_UPLOAD_BYTES // (1024 * 1024)} MB 限制。")
    if ext == ".glb":
        if len(raw) < 20 or raw[:4] != b"glTF":
            raise ValueError("无效的 .glb 文件头（非 glTF 2.0 二进制格式）。")
        ver, total_len = struct.unpack_from("<II", raw, 4)
        if ver != 2 or total_len > len(raw) or total_len < 20:
            raise ValueError("无效或已截断的 glTF 2.0 .glb 文件。")
    os.makedirs(input_3d_dir, exist_ok=True)
    fname = f"src_{int(time.time())}_{secrets.token_hex(4)}{ext}"
    abs_path = os.path.join(input_3d_dir, fname)
    with open(abs_path, "wb") as f:
        f.write(raw)
    return f"3d/{fname}", abs_path


def _stage_source_mesh(source_glb: str, comfy_dir: str | None = None) -> tuple[str, str]:
    """Copy an existing output .glb into ComfyUI/input/3d/ so Load3DAdvanced can load it safely."""
    base_dir = comfy_dir or COMFY_DIR
    out_dir = os.path.join(base_dir, "output")
    src = _resolve_safe_file(out_dir, str(source_glb or "").strip(), GLB_EXTS)
    if not src:
        raise ValueError("未找到指定的源 .glb 模型，请先刷新模型列表或重新上传。")
    in_3d_dir = os.path.join(base_dir, "input", "3d")
    os.makedirs(in_3d_dir, exist_ok=True)
    ext = os.path.splitext(src)[1].lower() or ".glb"
    fname = f"src_{int(time.time())}_{secrets.token_hex(4)}{ext}"
    dst = os.path.join(in_3d_dir, fname)
    shutil.copy2(src, dst)
    return f"3d/{fname}", dst


def build_direct3d_v3_workflow(
    mesh_rel_path: str,
    views: dict[str, str],
    stage_max: str = "1536",
    remesh_res: int = 384,
    target_faces: int = 200000,
    steps: int = 15,
    cfg_override: float = 4.0,
    bg_remove: bool = True,
    seed: int | str | None = None,
    models_info: dict[str, Any] | None = None,
    nodes_info: dict[str, Any] | None = None,
    comfy_dir: str | None = None,
    comfy_url: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    mesh_rel = str(mesh_rel_path or "").strip().replace("\\", "/")
    if not mesh_rel or not mesh_rel.startswith("3d/") or ".." in mesh_rel.split("/"):
        raise ValueError("源模型路径非法。")
    clean_views = {
        k: str(v).strip()
        for k, v in (views or {}).items()
        if k in ("front", "left", "back", "right", "top", "bottom") and v and str(v).strip()
    }
    if not clean_views.get("front"):
        raise ValueError("Direct3D-V3 精修请至少上传「正面」参考图。")

    s_max = str(stage_max or "1536").strip()
    if s_max not in ("512", "1024", "1536"):
        s_max = "1536"

    info = models_info if models_info is not None else discover_models(comfy_dir=comfy_dir, check_remote=False)
    s3d = info.get("stack3d") if isinstance(info.get("stack3d"), dict) else discover_3d_stack(comfy_dir=comfy_dir, check_remote=False)
    d3d = ((s3d.get("pro") or {}).get("direct3d_v3")) or {}
    files = d3d.get("files") or {}
    m512 = (files.get("m512") or {}).get("file")
    m1024 = (files.get("m1024") or {}).get("file")
    m1536 = (files.get("m1536") or {}).get("file")
    dino_h = (files.get("dino_h") or {}).get("file")
    bg_file = (files.get("birefnet_v2") or {}).get("file")

    if not m512 or not dino_h:
        raise ValueError("未找到 Direct3D-V3 512 或 DINOv3 ViT-H 权重，请先运行 setup_v72_pro3d.sh。")
    if s_max in ("1024", "1536") and not m1024:
        raise ValueError("缺少 Direct3D-V3 1024 权重，请先运行 setup_v72_pro3d.sh 或切到 512 档。")
    if s_max == "1536" and not m1536:
        raise ValueError("缺少 Direct3D-V3 1536 权重，请先运行 setup_v72_pro3d.sh 或切到 1024 档。")

    nodes = nodes_info if nodes_info is not None else (s3d.get("nodes") or _check_3d_nodes(comfy_url))
    if not nodes.get("direct3d_v3"):
        raise ValueError("当前 ComfyUI 缺少 Direct3D-V3 原生节点（需 ComfyUI >= 0.49.0），请先运行 setup_v72_pro3d.sh 升级。")

    use_bg_rm = bool(bg_remove and bg_file and nodes.get("bg_remove"))
    rm_has_res = bool(nodes.get("rm_has_res")) if "rm_has_res" in nodes else (
        use_bg_rm and nodes_info is None and _node_supports_input("RemoveBackground", "resolution", comfy_url)
    )

    eff_remesh = _parse_safe_int(remesh_res, 256, 768, 384)
    eff_faces = _parse_safe_int(target_faces, 0, 600000, 200000)
    eff_steps = _parse_safe_int(steps, 6, 30, 15)
    eff_cfg = _clamp_float(cfg_override, 1.0, 10.0, 4.0)
    eff_seed = _parse_safe_seed(seed)

    wf: dict[str, Any] = {}
    seq = 1

    def add(class_type: str, inputs: dict[str, Any]) -> str:
        nonlocal seq
        nid = str(seq)
        seq += 1
        wf[nid] = {"class_type": class_type, "inputs": inputs}
        return nid

    load3d_id = add("Load3DAdvanced", {"model_file": mesh_rel, "viewport_state": "", "width": 1024, "height": 1024})
    comp_id = add("Get3DComponents", {"model_3d": [load3d_id, 0]})
    clip_id = add("CLIPVisionLoader", {"clip_name": dino_h})
    bg_model_id = add("LoadBackgroundRemovalModel", {"bg_removal_name": bg_file}) if use_bg_rm else None

    cond_in: dict[str, Any] = {
        "clip_vision": [clip_id, 0],
        "resolution": "512",
        "mesh": [comp_id, 0],
    }
    used_views: list[str] = []
    for slot in ("front", "left", "back", "right", "top", "bottom"):
        fname = clean_views.get(slot)
        if not fname:
            continue
        ld_id = add("LoadImage", {"image": fname})
        cond_in[f"{slot}_image"] = [ld_id, 0]
        if use_bg_rm and bg_model_id is not None:
            rm_inp: dict[str, Any] = {"bg_removal_model": [bg_model_id, 0], "image": [ld_id, 0]}
            if rm_has_res:
                rm_inp["resolution"] = 1024
            rm_id = add("RemoveBackground", rm_inp)
            cond_in[f"{slot}_mask"] = [rm_id, 0]
        used_views.append(slot)

    cond_id = add("Direct3DV3Conditioning", cond_in)

    # Stage 512
    u512 = add("UNETLoader", {"unet_name": m512, "weight_dtype": "default"})
    c512 = add("CFGOverride", {"model": [u512, 0], "cfg": eff_cfg, "start_percent": 0.1, "end_percent": 0.9})
    ks_last = add(
        "KSampler",
        {
            "model": [c512, 0],
            "positive": [cond_id, 0],
            "negative": [cond_id, 1],
            "latent_image": [cond_id, 2],
            "seed": eff_seed,
            "steps": eff_steps,
            "cfg": 1.0,
            "sampler_name": "lcm",
            "scheduler": "simple",
            "denoise": 1.0,
        },
    )
    cond_last = cond_id
    stages_run = ["512"]

    if s_max in ("1024", "1536") and m1024:
        u1024 = add("UNETLoader", {"unet_name": m1024, "weight_dtype": "default"})
        c1024 = add("CFGOverride", {"model": [u1024, 0], "cfg": eff_cfg, "start_percent": 0.1, "end_percent": 0.9})
        up1024 = add("Direct3DV3UpsampleStage", {"positive": [cond_last, 0], "samples": [ks_last, 0], "resolution": "1024"})
        ks_last = add(
            "KSampler",
            {
                "model": [c1024, 0],
                "positive": [up1024, 0],
                "negative": [up1024, 1],
                "latent_image": [up1024, 2],
                "seed": eff_seed,
                "steps": eff_steps,
                "cfg": 1.0,
                "sampler_name": "lcm",
                "scheduler": "simple",
                "denoise": 1.0,
            },
        )
        cond_last = up1024
        stages_run.append("1024")

    if s_max == "1536" and m1536:
        # Skip ModelAttentionBackend("comfy kitchen attention") on AMD ROCm for safety
        u1536 = add("UNETLoader", {"unet_name": m1536, "weight_dtype": "default"})
        c1536 = add("CFGOverride", {"model": [u1536, 0], "cfg": eff_cfg, "start_percent": 0.1, "end_percent": 0.9})
        up1536 = add("Direct3DV3UpsampleStage", {"positive": [cond_last, 0], "samples": [ks_last, 0], "resolution": "1536"})
        ks_last = add(
            "KSampler",
            {
                "model": [c1536, 0],
                "positive": [up1536, 0],
                "negative": [up1536, 1],
                "latent_image": [up1536, 2],
                "seed": eff_seed,
                "steps": eff_steps,
                "cfg": 1.0,
                "sampler_name": "lcm",
                "scheduler": "simple",
                "denoise": 1.0,
            },
        )
        stages_run.append("1536")

    dec_id = add("Direct3DV3Decode", {"samples": [ks_last, 0]})
    remesh_id = add(
        "RemeshMesh",
        {
            "mesh": [dec_id, 0],
            "resolution": eff_remesh,
            "sign_mode": "solid",
            "sign_mode.fill": 20,
            "sign_mode.qef": False,
            "band": 2.5,
            "project_back": 0,
            "fix_poles": False,
            "smooth_iters": 4,
            "drop_small_components": 0.01,
            "precluster_max_verts": 20000000,
        },
    )
    out_id = (
        add("DecimateMesh", {"mesh": [remesh_id, 0], "target_face_count": eff_faces, "placement_mode": "midpoint"})
        if eff_faces > 0
        else remesh_id
    )
    save_prefix = f"{T3D_OUT_SUBDIR}/direct3d_v3_refine"
    add("SaveGLB", {"mesh": [out_id, 0], "filename_prefix": save_prefix})

    meta: dict[str, Any] = {
        "engine": "direct3d_v3",
        "model": "direct3d_v3",
        "version": d3d.get("version", ""),
        "precision": d3d.get("precision", ""),
        "views": used_views,
        "stage_max": s_max,
        "stages_run": stages_run,
        "remesh_res": eff_remesh,
        "target_faces": eff_faces,
        "steps": eff_steps,
        "cfg_override": eff_cfg,
        "bg_remove": use_bg_rm,
        "painted": False,
        "texture_mode": "mesh",
        "seed": eff_seed,
        "save_prefix": save_prefix,
    }
    return wf, meta


def build_ultratex_workflow(
    mesh_rel_path: str,
    views: dict[str, str],
    orbit_mode: str = "6",
    render_res: int = 1024,
    texture_size: int = 4096,
    pbr_mode: str = "albedo",
    auto_unwrap: bool = False,
    fill_unseen: bool = True,
    blend_exponent: float = 4.0,
    bg_remove: bool = True,
    steps_albedo: int = 4,
    steps_mr: int = 8,
    use_sparse_attn: bool = False,
    seed: int | str | None = None,
    models_info: dict[str, Any] | None = None,
    nodes_info: dict[str, Any] | None = None,
    comfy_dir: str | None = None,
    comfy_url: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    mesh_rel = str(mesh_rel_path or "").strip().replace("\\", "/")
    if not mesh_rel or not mesh_rel.startswith("3d/") or ".." in mesh_rel.split("/"):
        raise ValueError("源模型路径非法。")
    clean_views = {
        k: str(v).strip()
        for k, v in (views or {}).items()
        if k in ("front", "right", "back", "left", "top", "bottom") and v and str(v).strip()
    }
    if not clean_views.get("front"):
        raise ValueError("UltraTex 重绘贴图请至少上传「正面」参考图。")

    orbit_6 = str(orbit_mode or "6").strip() != "4"
    pmode = str(pbr_mode or "albedo").strip().lower()
    if pmode not in ("albedo", "pbr"):
        pmode = "albedo"

    info = models_info if models_info is not None else discover_models(comfy_dir=comfy_dir, check_remote=False)
    s3d = info.get("stack3d") if isinstance(info.get("stack3d"), dict) else discover_3d_stack(comfy_dir=comfy_dir, check_remote=False)
    ut = ((s3d.get("pro") or {}).get("ultratex")) or {}
    files = ut.get("files") or {}
    base_file = (files.get("base") or {}).get("file")
    distill_file = (files.get("distill_lora") or {}).get("file")
    albedo_file = (files.get("albedo_lora") or {}).get("file")
    mr_file = (files.get("mr_lora") or {}).get("file")
    empty_file = (files.get("empty_prompt") or {}).get("file")
    vae_file = (files.get("vae") or {}).get("file")
    bg_file = (files.get("birefnet") or {}).get("file")

    if not (base_file and distill_file and albedo_file and empty_file and vae_file):
        raise ValueError("UltraTex 模型不完整，请先运行 setup_v72_pro3d.sh 下载权重。")
    if pmode == "pbr" and not mr_file:
        raise ValueError("缺少 UltraTex Metallic/Roughness LoRA，请先运行 setup_v72_pro3d.sh 或切到「二次元纯色 Albedo」。")

    nodes = nodes_info if nodes_info is not None else (s3d.get("nodes") or _check_3d_nodes(comfy_url))
    if not nodes.get("ultratex"):
        raise ValueError("当前 ComfyUI 缺少 UltraTex 原生节点（需 ComfyUI >= 0.46.0），请先运行 setup_v72_pro3d.sh 升级。")
    if auto_unwrap and not nodes.get("unwrap_mesh"):
        raise ValueError("当前 ComfyUI 缺少 UnwrapMesh 自动展 UV 节点。")

    use_bg_rm = bool(bg_remove and bg_file and nodes.get("bg_remove"))
    rm_has_res = bool(nodes.get("rm_has_res")) if "rm_has_res" in nodes else (
        use_bg_rm and nodes_info is None and _node_supports_input("RemoveBackground", "resolution", comfy_url)
    )
    apply_sparse = bool(use_sparse_attn and nodes.get("block_sparse_attn"))

    eff_render = _parse_safe_int(render_res, 512, 2048, 1024)
    if eff_render not in (512, 768, 1024, 1536, 2048):
        eff_render = 1024
    eff_tex = _parse_safe_int(texture_size, 1024, 4096, 4096)
    if eff_tex not in (1024, 2048, 4096):
        eff_tex = 4096
    eff_steps_alb = _parse_safe_int(steps_albedo, 2, 20, 4)
    eff_steps_mr = _parse_safe_int(steps_mr, 2, 24, 8)
    eff_blend = _clamp_float(blend_exponent, 0.5, 16.0, 4.0)
    eff_seed = _parse_safe_seed(seed)

    wf: dict[str, Any] = {}
    seq = 1

    def add(class_type: str, inputs: dict[str, Any]) -> str:
        nonlocal seq
        nid = str(seq)
        seq += 1
        wf[nid] = {"class_type": class_type, "inputs": inputs}
        return nid

    load3d_id = add("Load3DAdvanced", {"model_file": mesh_rel, "viewport_state": "", "width": eff_render, "height": eff_render})
    comp_id = add("Get3DComponents", {"model_3d": [load3d_id, 0]})
    mesh_ref: list[Any] = [comp_id, 0]
    if auto_unwrap:
        unwrap_id = add(
            "UnwrapMesh",
            {
                "mesh": [comp_id, 0],
                "segmenter": "pec",
                "resolution": min(eff_tex, 4096),
                "padding": 1,
                "weld_distance": 0.0002,
            },
        )
        mesh_ref = [unwrap_id, 0]

    orbit_id = add(
        "CreateCameraOrbit",
        {
            "camera_info": mesh_ref,
            "count": 4,
            "yaw": 360.0,
            "pitch": 0.0,
            "poles": "top and bottom" if orbit_6 else "none",
        },
    )
    render_id = add(
        "RenderMesh",
        {
            "mesh": mesh_ref,
            "mode": "world normal",
            "width": eff_render,
            "height": eff_render,
            "background": "#ffffff",
            "camera_info": [orbit_id, 0],
        },
    )

    front_ld = add("LoadImage", {"image": clean_views["front"]})
    front_pad = add(
        "ResizeAndPadImage",
        {
            "image": [front_ld, 0],
            "target_width": eff_render,
            "target_height": eff_render,
            "padding_color": "white",
            "interpolation": "area",
        },
    )
    ut_cond_in: dict[str, Any] = {}
    if use_bg_rm:
        bg_model_id = add("LoadBackgroundRemovalModel", {"bg_removal_name": bg_file})
        rm_inp: dict[str, Any] = {"bg_removal_model": [bg_model_id, 0], "image": [front_pad, 0]}
        if rm_has_res:
            rm_inp["resolution"] = 1024
        rm_id = add("RemoveBackground", rm_inp)
        ut_cond_in["reference_mask"] = [rm_id, 0]

    allowed_extras = ("right", "back", "left", "top", "bottom") if orbit_6 else ("right", "back", "left")
    extra_used: list[str] = []
    extra_links: dict[str, Any] = {}
    for slot in allowed_extras:
        fname = clean_views.get(slot)
        if not fname:
            continue
        ld_e = add("LoadImage", {"image": fname})
        pad_e = add(
            "ResizeAndPadImage",
            {
                "image": [ld_e, 0],
                "target_width": eff_render,
                "target_height": eff_render,
                "padding_color": "white",
                "interpolation": "area",
            },
        )
        extra_links[f"extra_views.{slot}"] = [pad_e, 0]
        extra_used.append(slot)

    cond_ld = add("ConditioningLoader", {"conditioning_name": empty_file})
    vae_id = add("VAELoader", {"vae_name": vae_file})
    ut_cond_in.update(
        {
            "conditioning": [cond_ld, 0],
            "vae": [vae_id, 0],
            "normals": [render_id, 0],
            "masks": [render_id, 1],
            "reference": [front_pad, 0],
            "extra_views": "on" if extra_used else "off",
        }
    )
    ut_cond_in.update(extra_links)
    ut_cond_id = add("UltraTexConditioning", ut_cond_in)

    lat_id = add(
        "EmptyFlux2LatentImage",
        {"width": eff_render, "height": eff_render, "batch_size": 6 if orbit_6 else 4},
    )

    unet_id = add("UNETLoader", {"unet_name": base_file, "weight_dtype": "default"})
    base_model_ref: list[Any] = [unet_id, 0]
    if apply_sparse:
        sparse_id = add(
            "BlockSparseAttention",
            {
                "model": [unet_id, 0],
                "selection": "spark-attn",
                "selection.keep_percent": 20.0,
                "start_percent": 0.0,
                "end_percent": 1.0,
                "dense_blocks": "",
                "min_tokens": 12288,
            },
        )
        base_model_ref = [sparse_id, 0]

    # Albedo pass (distill 0.5 + albedo 1.0, 4 steps)
    distill_id = add("LoraLoaderModelOnly", {"model": base_model_ref, "lora_name": distill_file, "strength_model": 0.5})
    alb_lora_id = add("LoraLoaderModelOnly", {"model": [distill_id, 0], "lora_name": albedo_file, "strength_model": 1.0})
    ks_alb = add(
        "KSampler",
        {
            "model": [alb_lora_id, 0],
            "positive": [ut_cond_id, 0],
            "negative": [ut_cond_id, 0],
            "latent_image": [lat_id, 0],
            "seed": eff_seed,
            "steps": eff_steps_alb,
            "cfg": 1.0,
            "sampler_name": "euler",
            "scheduler": "simple",
            "denoise": 1.0,
        },
    )
    dec_alb = add("VAEDecode", {"samples": [ks_alb, 0], "vae": [vae_id, 0]})
    bake_alb = add(
        "BakeTextureFromViews",
        {
            "mesh": mesh_ref,
            "images": [dec_alb, 0],
            "camera_info": [orbit_id, 0],
            "resolution": eff_tex,
            "blend_exponent": eff_blend,
            "fill_unseen": bool(fill_unseen),
        },
    )

    if pmode == "pbr" and mr_file:
        mr_lora_id = add("LoraLoaderModelOnly", {"model": base_model_ref, "lora_name": mr_file, "strength_model": 1.0})
        ks_mr = add(
            "KSampler",
            {
                "model": [mr_lora_id, 0],
                "positive": [ut_cond_id, 0],
                "negative": [ut_cond_id, 0],
                "latent_image": [lat_id, 0],
                "seed": (eff_seed + 3) % (2**32),
                "steps": eff_steps_mr,
                "cfg": 1.0,
                "sampler_name": "euler",
                "scheduler": "simple",
                "denoise": 1.0,
            },
        )
        dec_mr = add("VAEDecode", {"samples": [ks_mr, 0], "vae": [vae_id, 0]})
        bake_mr = add(
            "BakeTextureFromViews",
            {
                "mesh": mesh_ref,
                "images": [dec_mr, 0],
                "camera_info": [orbit_id, 0],
                "resolution": eff_tex,
                "blend_exponent": eff_blend,
                "fill_unseen": bool(fill_unseen),
            },
        )
        split_mr = add("SplitImageChannels", {"image": [bake_mr, 0]})
        apply_id = add(
            "ApplyTextureToMesh",
            {
                "mesh": mesh_ref,
                "base_color": [bake_alb, 0],
                "roughness": [split_mr, 1],
                "metallic": [split_mr, 2],
            },
        )
        save_prefix = f"{T3D_OUT_SUBDIR}/ultratex_pbr"
    else:
        apply_id = add("ApplyTextureToMesh", {"mesh": mesh_ref, "base_color": [bake_alb, 0]})
        save_prefix = f"{T3D_OUT_SUBDIR}/ultratex_albedo"

    add("SaveGLB", {"mesh": [apply_id, 0], "filename_prefix": save_prefix})

    meta: dict[str, Any] = {
        "engine": "ultratex",
        "model": "ultratex",
        "precision": ut.get("precision", ""),
        "views": ["front"] + extra_used,
        "orbit_views": 6 if orbit_6 else 4,
        "render_res": eff_render,
        "texture_size": eff_tex,
        "pbr_mode": pmode,
        "auto_unwrap": bool(auto_unwrap),
        "fill_unseen": bool(fill_unseen),
        "bg_remove": use_bg_rm,
        "sparse_attn": apply_sparse,
        "steps_albedo": eff_steps_alb,
        "steps_mr": eff_steps_mr if pmode == "pbr" else 0,
        "painted": True,
        "texture_mode": "ultratex",
        "seed": eff_seed,
        "save_prefix": save_prefix,
    }
    return wf, meta


# ---------------------------------------------------------------------------
# MOSS-Image-SFT LoRA Training (KohakuMossTrainer, pure stdlib)
# ---------------------------------------------------------------------------

_CAPTION_RE = re.compile(r"^\s*(\d+)\s*caption\b[^\[]*(?:\[[^,\]]*,\s*([^\]]+)\])?", re.IGNORECASE)
_LATENT_RE = re.compile(r"^\s*(\d+)\s*latent\b[^\[]*(?:\[[^,\]]*,\s*([^\]]+)\])?", re.IGNORECASE)
_WROTE_RE = re.compile(r"wrote\s+(\d+)\s+(embeddings|latents)\s+to\s+(.+)", re.IGNORECASE)
_TQDM_STEP_RE = re.compile(
    r"(?:train\s*:\s*)?(\d{1,3})%\|[^|]*\|\s*(\d+)/(\d+)\s*\[([^<\]]+)<([^,\]]+),\s*([^,\]]+)"
)
_KV_LOSS_RE = re.compile(r"\bloss=([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)")
_KV_LR_RE = re.compile(r"\blr=([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)")
_KV_GN_RE = re.compile(r"\bgrad_norm=([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)")
_EXPORTED_RE = re.compile(r"\bexported\s+(.+?\.safetensors)\s*$", re.IGNORECASE)
_TRAINSTATE_STEP_RE = re.compile(r"TrainState\(.*?\bstep=(\d+)")
_TRAINSTATE_OK_RE = re.compile(r"\bok=(True|False)\b")
_NUM_PREFIX_RE = re.compile(r"^(\d+)")
_MONITOR_STEP_RE = re.compile(r"\bstep\s+(\d+)\s*\[([^\]]*loss=[^\]]+)\]", re.IGNORECASE)


def _detect_gpu_vram_gb() -> float:
    """Detect largest AMD GPU VRAM in GiB via sysfs (pure stdlib, 0 if unavailable)."""
    best = 0
    drm_root = "/sys/class/drm"
    try:
        if os.path.isdir(drm_root):
            for entry in os.listdir(drm_root):
                if not entry.startswith("card") or "-" in entry:
                    continue
                p = os.path.join(drm_root, entry, "device", "mem_info_vram_total")
                if os.path.isfile(p):
                    with open(p, "r", encoding="utf-8") as f:
                        val = int(f.read().strip())
                    if val > best:
                        best = val
    except Exception:
        return 0.0
    return best / (1024 ** 3)


def _fmt_eta(seconds: float) -> str:
    s = max(0, int(round(seconds)))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m:02d}:{sec:02d}"


def sanitize_job_id(job_id: str) -> str:
    if not isinstance(job_id, str):
        raise ValueError("任务名必须为字符串")
    s = job_id.strip()
    if not JOB_ID_RE.match(s) or s in (".", ".."):
        raise ValueError("任务名仅支持字母、数字、下划线和短横线（1–40 字符）")
    return s


def _train_job_dir(job_id: str, train_dir: str | None = None, must_exist: bool = False) -> str:
    jid = sanitize_job_id(job_id)
    base = os.path.realpath(train_dir or TRAIN_DIR)
    target = os.path.realpath(os.path.join(base, jid))
    if os.path.commonpath([base, target]) != base or target == base:
        raise ValueError("非法任务路径")
    if must_exist and not os.path.isdir(target):
        raise ValueError(f"任务不存在：{jid}")
    return target


def _job_paths(job_dir: str) -> dict[str, str]:
    return {
        "job": job_dir,
        "images": os.path.join(job_dir, "images"),
        "cache": os.path.join(job_dir, "cache"),
        "runs": os.path.join(job_dir, "runs"),
        "configs": os.path.join(job_dir, "configs"),
        "meta": os.path.join(job_dir, "meta.json"),
    }


def _dir_size_bytes(path: str) -> int:
    if not os.path.isdir(path):
        return 0
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            fp = os.path.join(root, name)
            try:
                if os.path.isfile(fp) and not os.path.islink(fp):
                    total += os.path.getsize(fp)
            except OSError:
                pass
    return total


def _read_job_meta(job_dir: str) -> dict[str, Any]:
    mp = os.path.join(job_dir, "meta.json")
    if os.path.isfile(mp):
        try:
            with open(mp, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return {"caption_mode": "nl", "trigger_word": "", "created_at": int(time.time())}


def _write_job_meta(job_dir: str, meta: dict[str, Any]) -> None:
    os.makedirs(job_dir, exist_ok=True)
    mp = os.path.join(job_dir, "meta.json")
    tmp = mp + ".part"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    os.replace(tmp, mp)


def _detect_image_ext(raw: bytes) -> str:
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if raw.startswith(b"\xff\xd8"):
        return ".jpg"
    if raw.startswith(b"RIFF") and len(raw) >= 12 and raw[8:12] == b"WEBP":
        return ".webp"
    return ""


def _read_caption_text(img_path: str) -> str:
    stem, _ = os.path.splitext(img_path)
    txt_path = stem + ".txt"
    if not os.path.isfile(txt_path):
        return ""
    try:
        with open(txt_path, "rb") as f:
            raw = f.read(MAX_CAPTION_BYTES)
        return raw.decode("utf-8", errors="replace").replace("\x00", "").strip()
    except OSError:
        return ""


def _write_caption_text(img_path: str, caption: str) -> None:
    stem, _ = os.path.splitext(img_path)
    txt_path = stem + ".txt"
    clean = str(caption or "").replace("\x00", "")
    raw = clean.encode("utf-8")[:MAX_CAPTION_BYTES]
    tmp = txt_path + ".part"
    with open(tmp, "wb") as f:
        f.write(raw)
    os.replace(tmp, txt_path)


def _image_sort_key(name: str) -> tuple[int, int, str]:
    m = _NUM_PREFIX_RE.match(name)
    if m:
        return (0, int(m.group(1)), name.lower())
    return (1, 0, name.lower())


def _list_job_images(ds_dir: str) -> list[dict[str, Any]]:
    if not os.path.isdir(ds_dir):
        return []
    names: list[str] = []
    for name in os.listdir(ds_dir):
        if name.startswith(".") or os.path.splitext(name)[1].lower() not in IMAGE_EXTS:
            continue
        if _resolve_safe_file(ds_dir, name, IMAGE_EXTS):
            names.append(name)
    names.sort(key=_image_sort_key)
    out: list[dict[str, Any]] = []
    for idx, name in enumerate(names, start=1):
        fp = os.path.join(ds_dir, name)
        try:
            sz = os.path.getsize(fp)
        except OSError:
            sz = 0
        out.append({
            "index": idx,
            "filename": name,
            "caption": _read_caption_text(fp),
            "size_bytes": sz,
        })
    return out


def _next_image_index(ds_dir: str) -> int:
    max_idx = 0
    if os.path.isdir(ds_dir):
        for name in os.listdir(ds_dir):
            if os.path.splitext(name)[1].lower() not in IMAGE_EXTS:
                continue
            m = _NUM_PREFIX_RE.match(name)
            if m:
                max_idx = max(max_idx, int(m.group(1)))
    return max_idx + 1


def _sanitize_run_slug(name: str) -> str:
    stem, _ = os.path.splitext(str(name or "").strip())
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", stem).strip("_-")
    return (slug[:40] or "moss_lora")


def detect_fused_qkv(safetensors_path: str) -> bool:
    """Inspect safetensors JSON header to detect fused QKV DiT attention weights."""
    if not safetensors_path or not os.path.isfile(safetensors_path):
        return False
    try:
        with open(safetensors_path, "rb") as f:
            raw_len = f.read(8)
            if len(raw_len) != 8:
                return False
            header_len = struct.unpack("<Q", raw_len)[0]
            if header_len <= 0 or header_len > MAX_SAFETENSORS_HEADER_BYTES:
                return False
            raw_header = f.read(header_len)
            if len(raw_header) != header_len:
                return False
        header = json.loads(raw_header.decode("utf-8"))
        if not isinstance(header, dict):
            return False
        for key in header.keys():
            if key == "__metadata__":
                continue
            low = key.lower()
            if ".qkv." in low or "_qkv" in low or "proj.qkv" in low:
                return True
        return False
    except Exception:
        return False


def discover_train_models(comfy_dir: str | None = None) -> dict[str, Any]:
    cdir = comfy_dir or COMFY_DIR
    weights_dir = os.path.join(cdir, "models")
    unets = _scan_safetensors("diffusion_models", cdir)
    clips = _scan_safetensors("text_encoders", cdir)
    vaes = _scan_safetensors("vae", cdir)

    tr = _pick_prefer_bf16(unets, ["moss_image_sft", "moss"]) or "moss_image_sft_bf16.safetensors"
    te = _pick_prefer_bf16(clips, ["qwen3.5_9b", "qwen_3_5_9b", "qwen3_5", "qwen3.5", "9b", "moss"]) or "qwen3.5_9b_bf16.safetensors"
    vae = _pick_first(vaes, ["flux2-vae.safetensors", "flux2", "flux_2", "moss"], ("qwen_image",)) or "flux2-vae.safetensors"

    tr_path = os.path.join(weights_dir, "diffusion_models", tr)
    te_path = os.path.join(weights_dir, "text_encoders", te)
    vae_path = os.path.join(weights_dir, "vae", vae)

    missing: list[str] = []
    if not os.path.isfile(tr_path):
        missing.append(f"diffusion_models/{tr}")
    if not os.path.isfile(te_path):
        missing.append(f"text_encoders/{te}")
    if not os.path.isfile(vae_path):
        missing.append(f"vae/{vae}")

    return {
        "weights_dir": weights_dir,
        "transformer": tr,
        "text_encoder": te,
        "vae": vae,
        "transformer_path": tr_path,
        "text_encoder_path": te_path,
        "vae_path": vae_path,
        "ready": len(missing) == 0,
        "missing": missing,
        "detected_fused_qkv": detect_fused_qkv(tr_path) if os.path.isfile(tr_path) else False,
    }


def compute_recommended_params(n_images: int) -> dict[str, Any]:
    n = max(1, int(n_images or 1))
    if n <= 5:
        steps = max(100, n * 60)
        dim, alpha, lr = 16, 16, 1e-4
    elif n <= 15:
        steps = max(200, int(round((n * 40) / 50.0) * 50))
        dim, alpha, lr = 16, 16, 1e-4
    elif n <= 35:
        steps = max(500, min(1000, int(round((n * 30) / 50.0) * 50)))
        dim, alpha, lr = 32, 32, 1e-4
    elif n <= 80:
        steps = max(900, min(1800, int(round((n * 24) / 50.0) * 50)))
        dim, alpha, lr = 32, 32, 1e-4
    elif n <= 150:
        steps = max(1600, min(2600, int(round((n * 18) / 100.0) * 100)))
        dim, alpha, lr = 32, 32, 8e-5
    else:
        steps = max(2400, min(4000, int(round((n * 14) / 100.0) * 100)))
        dim, alpha, lr = 64, 64, 8e-5

    warmup = 0 if steps <= 10 else min(100, max(1, steps // 10))
    save_every = steps if steps <= 300 else max(100, min(steps, int(round((steps / 4.0) / 50.0) * 50)))
    return {
        "n_images": n,
        "steps": steps,
        "warmup": warmup,
        "dim": dim,
        "alpha": alpha,
        "lr": lr,
        "resolution": 1024,
        "save_every": save_every,
        "algo": "lora",
        "preset": "attn-mlp",
        "flip": False,
        "fused_qkv": "auto",
        "caption_variants": 1,
        "tunable_op": True,
    }


def normalize_train_params(raw: dict[str, Any], n_images: int) -> dict[str, Any]:
    rec = compute_recommended_params(n_images)
    mode = str(raw.get("param_mode") or "auto").strip().lower()
    src = rec if mode == "auto" else {**rec, **raw}

    try:
        steps = int(float(src.get("steps", rec["steps"])))
    except (TypeError, ValueError):
        steps = rec["steps"]
    steps = max(1, min(10000, steps))

    if steps <= 10:
        warmup = 0
    else:
        try:
            w_val = src.get("warmup")
            warmup = min(100, max(0, steps // 10)) if w_val in (None, "") else int(float(w_val))
        except (TypeError, ValueError):
            warmup = min(100, max(0, steps // 10))
        warmup = max(0, min(steps - 1, warmup))

    try:
        dim = int(float(src.get("dim", rec["dim"])))
    except (TypeError, ValueError):
        dim = rec["dim"]
    dim = max(4, min(256, dim))

    try:
        alpha = int(float(src.get("alpha", dim)))
    except (TypeError, ValueError):
        alpha = dim
    alpha = max(1, min(256, alpha))

    try:
        lr = float(src.get("lr", rec["lr"]))
    except (TypeError, ValueError):
        lr = rec["lr"]
    lr = max(1e-7, min(1e-2, lr))

    try:
        res = int(float(src.get("resolution", rec["resolution"])))
    except (TypeError, ValueError):
        res = rec["resolution"]
    if res not in ALLOWED_TRAIN_RESOLUTIONS:
        res = min(ALLOWED_TRAIN_RESOLUTIONS, key=lambda r: abs(r - res))

    try:
        save_every = int(float(src.get("save_every", rec["save_every"])))
    except (TypeError, ValueError):
        save_every = rec["save_every"]
    save_every = max(1, min(steps, save_every))

    algo = str(src.get("algo", "lora")).strip().lower()
    if algo not in ALLOWED_TRAIN_ALGOS:
        algo = "lora"

    preset = str(src.get("preset", "attn-mlp")).strip() or "attn-mlp"
    if not re.match(r"^[a-zA-Z0-9_-]{1,32}$", preset):
        preset = "attn-mlp"

    flip = bool(src.get("flip", False))
    caption_mode = str(raw.get("caption_mode") or src.get("caption_mode") or "nl").strip().lower()
    if caption_mode not in ("nl", "tags"):
        caption_mode = "nl"

    try:
        cap_vars = int(float(src.get("caption_variants", 1)))
    except (TypeError, ValueError):
        cap_vars = 1
    cap_vars = max(1, min(4 if caption_mode == "tags" else 2, cap_vars))

    fused_raw = src.get("fused_qkv", "auto")
    if isinstance(fused_raw, bool):
        fused_qkv = "true" if fused_raw else "false"
    else:
        fused_qkv = str(fused_raw or "auto").strip().lower()
        if fused_qkv not in ("auto", "true", "false"):
            fused_qkv = "auto"

    return {
        "steps": steps,
        "warmup": warmup,
        "dim": dim,
        "alpha": alpha,
        "lr": lr,
        "resolution": res,
        "save_every": save_every,
        "algo": algo,
        "preset": preset,
        "flip": flip,
        "caption_mode": caption_mode,
        "caption_variants": cap_vars,
        "fused_qkv": fused_qkv,
        "tunable_op": (
            raw["tunable_op"]
            if isinstance(raw.get("tunable_op"), bool)
            else str(raw.get("tunable_op", "1")).strip().lower() not in ("0", "false", "no", "off")
        ),
        "log_every": 1 if steps <= 50 else 10,
    }


def generate_km_configs(
    *,
    ds_dir: str,
    cache_dir: str,
    runs_dir: str,
    run_name: str,
    weights_dir: str,
    transformer: str,
    text_encoder: str,
    vae: str,
    params: dict[str, Any],
    detected_fused_qkv: bool = False,
) -> tuple[str, str]:
    """Generate two separate KohakuMossTrainer configs: (data_py, train_py).

    CRITICAL: data.py MUST NOT define TRANSFORMER, TEXT_ENCODER, or VAE so it does not
    shadow cache_text.py's Python factory dotted path!
    """
    steps = max(1, min(10000, int(params["steps"])))
    if steps <= 10:
        warmup = 0
    else:
        raw_w = params.get("warmup")
        warmup = min(100, max(0, steps // 10)) if raw_w is None else max(0, min(steps - 1, int(raw_w)))

    res = int(params.get("resolution", 1024))
    if res not in ALLOWED_TRAIN_RESOLUTIONS:
        res = 1024
    target_area = res * res

    cap_mode = str(params.get("caption_mode", "nl")).lower()
    if cap_mode not in ("nl", "tags"):
        cap_mode = "nl"
    cap_variants = max(1, min(4 if cap_mode == "tags" else 2, int(params.get("caption_variants", 1))))

    if cap_mode == "tags":
        caption_cfg: dict[str, Any] = {
            "template": "tags",
            "keep": ["artist"],
            "shuffle": True,
            "tag_dropout": 0.1,
            "underscores": True,
            "unescape": True,
        }
    else:
        caption_cfg = {"template": "nl"}

    datasets_cfg = [{"source": "folder", "path": ds_dir, "txt_as": cap_mode}]

    fused_opt = params.get("fused_qkv", "auto")
    if isinstance(fused_opt, bool):
        save_fused_qkv = fused_opt
    else:
        low_opt = str(fused_opt).strip().lower()
        if low_opt == "true":
            save_fused_qkv = True
        elif low_opt == "false":
            save_fused_qkv = False
        else:
            save_fused_qkv = bool(detected_fused_qkv)

    algo = str(params.get("algo", "lora")).strip().lower()
    if algo not in ALLOWED_TRAIN_ALGOS:
        algo = "lora"
    preset = str(params.get("preset", "attn-mlp")).strip() or "attn-mlp"
    dim = max(4, min(256, int(params.get("dim", 32))))
    alpha = max(1, min(256, int(params.get("alpha", dim))))
    lr = float(params.get("lr", 1e-4))
    save_every = max(1, min(steps, int(params.get("save_every", steps))))
    log_every = 1 if steps <= 50 else max(1, int(params.get("log_every", 10)))
    flip = bool(params.get("flip", False))

    shared_lines = [
        f"DATASETS = {datasets_cfg!r}",
        f"CAPTION = {caption_cfg!r}",
        f"CAPTION_VARIANTS = {cap_variants!r}",
        f"CACHE_DIR = {cache_dir!r}",
        'CACHE_DTYPE = "bf16"',
        'RESOLUTION_MODE = "resize"',
        f"TARGET_AREA = {target_area!r}",
        "SIZE_STEP = 16",
        'VAE_ENCODE = {"memory": "resident", "compile": "off"}',
        'TEXT_ENCODE = {"memory": "offload", "dtype": "bf16"}',
    ]

    data_py = "# Auto-generated by Latent Mini v5.7 (data caching config)\n" + "\n".join(shared_lines) + "\n"

    req_prof = str(params.get("memory_profile") or "").strip().lower()
    if req_prof in ("speed", "ckpt-resident", "balanced", "low", "minimal"):
        mem_profile = req_prof
    else:
        mem_profile = "ckpt-resident" if _detect_gpu_vram_gb() >= 24.0 else "balanced"

    train_lines = [
        "# Auto-generated by Latent Mini v6.3.1 (MOSS-Image-SFT LoRA config)",
        f"WEIGHTS = {weights_dir!r}",
        'VARIANT = "sft"',
        f"TRANSFORMER = {transformer!r}",
        f"TEXT_ENCODER = {text_encoder!r}",
        f"VAE = {vae!r}",
        *shared_lines,
        'LATENT_CACHE = "offline"',
        'TEXT_CACHE = "offline"',
        f"ALGO = {algo!r}",
        f"PRESET = {preset!r}",
        f"DIM = {dim!r}",
        f"ALPHA = {alpha!r}",
        'ADAPTER_MODE = "bypass"',
        f"FLIP = {flip!r}",
        'PRECISION = "bf16"',
        f'MEMORY_PROFILE = "{mem_profile}"',
        'TUNE = "off"',
        'COMPILE = "off"',
        'KERNELS = {"lycoris": "torch"}',
        f'SCHEDULE = {{"mode": "cosine", "warmup": {warmup!r}, "end": -1, "min_value": 0.1}}',
        f"LR = {lr!r}",
        f"STEPS = {steps!r}",
        f"SAVE_EVERY = {save_every!r}",
        "KEEP_LAST = 1",
        f"LOG_EVERY = {log_every!r}",
        "SAMPLE_EVERY = 0",
        'SAVE_FORMAT = "comfy"',
        f"SAVE_FUSED_QKV = {save_fused_qkv!r}",
        "CHECKPOINT_EXPORT = False",
        "FINAL_CHECKPOINT = False",
        "NUM_WORKERS = 0",
        "PIN_MEMORY = False",
        f"OUTPUT_DIR = {runs_dir!r}",
        f"RUN_NAME = {run_name!r}",
    ]
    train_py = "\n".join(train_lines) + "\n"
    return data_py, train_py


def _strip_ansi(line: str) -> str:
    return ANSI_RE.sub("", line or "")


def parse_train_log_line(raw_line: str) -> dict[str, Any]:
    """Parse real KohakuMossTrainer stdout/stderr progress lines."""
    clean = _strip_ansi(raw_line).strip()
    out: dict[str, Any] = {"clean": clean}
    if not clean:
        return out

    m_exp = _EXPORTED_RE.search(clean)
    if m_exp:
        out["exported_path"] = m_exp.group(1).strip()
        return out

    m_step = _TQDM_STEP_RE.search(clean)
    if m_step:
        out["kind"] = "progress"
        out["pct"] = max(0, min(100, int(m_step.group(1))))
        out["step"] = int(m_step.group(2))
        out["total_steps"] = int(m_step.group(3))
        out["elapsed"] = m_step.group(4).strip()
        out["eta"] = m_step.group(5).strip()
        out["speed"] = m_step.group(6).strip()
        m_l = _KV_LOSS_RE.search(clean)
        if m_l:
            out["loss"] = float(m_l.group(1))
        m_lr = _KV_LR_RE.search(clean)
        if m_lr:
            out["lr"] = float(m_lr.group(1))
        m_gn = _KV_GN_RE.search(clean)
        if m_gn:
            out["grad_norm"] = float(m_gn.group(1))
        return out

    m_mon = _MONITOR_STEP_RE.search(clean)
    if m_mon:
        out["kind"] = "monitor_step"
        out["step"] = int(m_mon.group(1))
        body = m_mon.group(2)
        ml = _KV_LOSS_RE.search(body)
        if ml:
            out["loss"] = float(ml.group(1))
        mlr = _KV_LR_RE.search(body)
        if mlr:
            out["lr"] = float(mlr.group(1))
        mgn = _KV_GN_RE.search(body)
        if mgn:
            out["grad_norm"] = float(mgn.group(1))
        return out

    if "TrainState(" in clean:
        out["kind"] = "train_state"
        ms = _TRAINSTATE_STEP_RE.search(clean)
        if ms:
            out["step"] = int(ms.group(1))
        ml = _KV_LOSS_RE.search(clean)
        if ml:
            out["loss"] = float(ml.group(1))
        mlr = _KV_LR_RE.search(clean)
        if mlr:
            out["lr"] = float(mlr.group(1))
        mok = _TRAINSTATE_OK_RE.search(clean)
        if mok:
            out["ok"] = (mok.group(1) == "True")
        return out

    m_w = _WROTE_RE.search(clean)
    if m_w:
        out["kind"] = "wrote_cache"
        out["cache_count"] = int(m_w.group(1))
        out["cache_type"] = m_w.group(2).lower()
        return out

    m_c = _CAPTION_RE.match(clean)
    if m_c:
        out["kind"] = "caption_progress"
        out["done"] = int(m_c.group(1))
        if m_c.group(2):
            out["speed"] = m_c.group(2).strip()
        return out

    m_lt = _LATENT_RE.match(clean)
    if m_lt:
        out["kind"] = "latent_progress"
        out["done"] = int(m_lt.group(1))
        if m_lt.group(2):
            out["speed"] = m_lt.group(2).strip()
        return out

    return out


def _validate_zip_entry_name(raw_name: str) -> str:
    if "\x00" in raw_name or "\\" in raw_name:
        raise ValueError(f"压缩包包含非法路径字符：{raw_name[:60]}")
    if raw_name.startswith("/"):
        raise ValueError(f"压缩包包含绝对路径，已拒绝：{raw_name[:60]}")
    # Reject Windows drive letters like C:/foo
    first = raw_name.split("/", 1)[0]
    if ":" in first:
        raise ValueError(f"压缩包包含非法盘符路径，已拒绝：{raw_name[:60]}")
    parts = raw_name.split("/")
    if any(p == ".." for p in parts):
        raise ValueError(f"压缩包包含路径穿越（..），已拒绝：{raw_name[:60]}")
    # Normalize benign leading "./" or repeated slashes
    clean_parts = [p for p in parts if p not in ("", ".")]
    return "/".join(clean_parts)


def extract_zip_safely(zip_path: str, ds_dir: str, existing_count: int | None = None) -> dict[str, Any]:
    """Safely extract images + matching .txt sidecar captions from a ZIP archive."""
    os.makedirs(ds_dir, exist_ok=True)
    cur_count = len(_list_job_images(ds_dir)) if existing_count is None else int(existing_count)
    try:
        zf = zipfile.ZipFile(zip_path, "r")
    except zipfile.BadZipFile as exc:
        raise ValueError("ZIP 压缩包损坏或格式无效") from exc

    with zf:
        total_declared = 0
        img_entries: list[tuple[zipfile.ZipInfo, str, str, str]] = []  # (info, dir_key, stem_low, ext)
        txt_by_dir_stem: dict[tuple[str, str], zipfile.ZipInfo] = {}
        txt_by_stem: dict[str, zipfile.ZipInfo] = {}
        skipped = 0

        # Pass 1: strictly validate ALL entries before writing anything
        for info in zf.infolist():
            raw_name = info.filename
            # Reject symlinks
            if ((info.external_attr >> 16) & 0o170000) == 0o120000:
                raise ValueError(f"压缩包包含符号链接，已拒绝：{raw_name[:60]}")
            clean = _validate_zip_entry_name(raw_name)
            if info.is_dir() or not clean:
                continue
            parts = clean.split("/")
            # Skip __MACOSX metadata and dotfiles
            if "__MACOSX" in parts or any(p.startswith(".") for p in parts):
                skipped += 1
                continue
            if info.file_size < 0:
                raise ValueError("压缩包条目大小异常")
            total_declared += info.file_size
            if total_declared > MAX_ZIP_UNCOMPRESSED:
                raise ValueError("压缩包解压总大小超过 2 GB 限制")

            base = parts[-1]
            dir_key = "/".join(parts[:-1]).lower()
            stem, ext = os.path.splitext(base)
            ext_low = ext.lower()
            if ext_low in IMAGE_EXTS:
                if info.file_size > MAX_SINGLE_IMG_BYTES:
                    raise ValueError(f"单张图片超过 {MAX_SINGLE_IMG_BYTES // (1024 * 1024)} MB 限制：{base[:60]}")
                img_entries.append((info, dir_key, stem.lower(), ext_low))
            elif ext_low == ".txt":
                if info.file_size <= MAX_CAPTION_BYTES:
                    txt_by_dir_stem[(dir_key, stem.lower())] = info
                    txt_by_stem.setdefault(stem.lower(), info)
            else:
                skipped += 1

        if not img_entries:
            raise ValueError("压缩包中未找到支持的 PNG / JPG / WEBP 图片")
        if cur_count + len(img_entries) > MAX_DATASET_IMAGES:
            raise ValueError(f"图片总数将超过上限 {MAX_DATASET_IMAGES} 张（当前 {cur_count} + 新增 {len(img_entries)}）")

        img_entries.sort(key=lambda t: _image_sort_key(os.path.basename(t[0].filename)))

        # Pass 2: stream-extract with real byte accounting (guards spoofed headers)
        next_idx = _next_image_index(ds_dir)
        actual_total = 0
        added: list[dict[str, Any]] = []
        captioned = 0

        for info, dir_key, stem_low, ext_low in img_entries:
            buf = bytearray()
            with zf.open(info, "r") as src:
                while True:
                    chunk = src.read(256 * 1024)
                    if not chunk:
                        break
                    buf.extend(chunk)
                    actual_total += len(chunk)
                    if len(buf) > MAX_SINGLE_IMG_BYTES:
                        raise ValueError("单张图片实际解压大小超过限制")
                    if actual_total > MAX_ZIP_UNCOMPRESSED:
                        raise ValueError("压缩包实际解压总大小超过 2 GB 限制")
            raw = bytes(buf)
            magic_ext = _detect_image_ext(raw)
            if not magic_ext:
                skipped += 1
                continue
            final_ext = magic_ext or ext_low
            out_name = f"{next_idx:03d}{final_ext}"
            out_path = os.path.join(ds_dir, out_name)
            while os.path.exists(out_path):
                next_idx += 1
                out_name = f"{next_idx:03d}{final_ext}"
                out_path = os.path.join(ds_dir, out_name)
            next_idx += 1

            with open(out_path, "wb") as dst:
                dst.write(raw)

            cap_text = ""
            txt_info = txt_by_dir_stem.get((dir_key, stem_low)) or txt_by_stem.get(stem_low)
            if txt_info is not None:
                with zf.open(txt_info, "r") as tsrc:
                    traw = tsrc.read(MAX_CAPTION_BYTES + 1)
                actual_total += len(traw)
                if actual_total > MAX_ZIP_UNCOMPRESSED:
                    raise ValueError("压缩包实际解压总大小超过 2 GB 限制")
                cap_text = traw[:MAX_CAPTION_BYTES].decode("utf-8", errors="replace").replace("\x00", "").strip()
                if cap_text:
                    _write_caption_text(out_path, cap_text)
                    captioned += 1

            added.append({"filename": out_name, "size_bytes": len(raw), "has_caption": bool(cap_text)})

        if not added:
            raise ValueError("压缩包中的图片文件格式校验未通过（仅支持真实 PNG / JPG / WEBP）")
        return {"added_count": len(added), "captioned_count": captioned, "skipped_count": skipped, "added": added}


def _train_snapshot() -> dict[str, Any]:
    with TRAIN_LOCK:
        snap = dict(TRAIN_STATE)
        snap["loss_history"] = list(TRAIN_STATE.get("loss_history", []))
        snap["log_tail"] = list(TRAIN_STATE.get("log_tail", []))
    return snap


def _train_update(**fields: Any) -> None:
    with TRAIN_LOCK:
        TRAIN_STATE.update(fields)


def _train_append_log(line: str, is_tqdm: bool = False) -> None:
    clean = _strip_ansi(line).strip()
    if not clean:
        return
    with TRAIN_LOCK:
        tail: list[str] = TRAIN_STATE["log_tail"]
        if is_tqdm and tail and ("%|" in tail[-1] or "caption [" in tail[-1] or "latent [" in tail[-1]):
            tail[-1] = clean[:400]
        else:
            tail.append(clean[:400])
            if len(tail) > 80:
                del tail[:-80]


def _train_record_loss(step: int, loss: float) -> None:
    with TRAIN_LOCK:
        hist: list[dict[str, Any]] = TRAIN_STATE["loss_history"]
        pt = {"step": int(step), "loss": round(float(loss), 6)}
        if hist and hist[-1]["step"] == pt["step"]:
            hist[-1] = pt
        else:
            hist.append(pt)
        if len(hist) > 200:
            # Keep first, every second point, and latest
            TRAIN_STATE["loss_history"] = [hist[0]] + hist[1:-1:2] + [hist[-1]]


def _train_is_job_active(job_id: str) -> bool:
    with TRAIN_LOCK:
        return bool(TRAIN_STATE.get("running") and TRAIN_STATE.get("job_id") == job_id)


def _free_comfy_vram(comfy_url: str | None = None) -> None:
    url = f"{(comfy_url or COMFY_URL).rstrip('/')}/free"
    payload = json.dumps({"unload_models": True, "free_memory": True}).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            resp.read(1024)
        _train_append_log("[ComfyUI] 已请求释放显存 (/free)")
    except Exception as exc:
        _train_append_log(f"[ComfyUI] /free 跳过（{str(exc)[:100]}）")


def _kill_proc_group(proc: subprocess.Popen[bytes], grace_sec: float = 5.0) -> None:
    if proc.poll() is not None:
        return
    try:
        pgid = os.getpgid(proc.pid)
    except OSError:
        return
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + grace_sec
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return
        time.sleep(0.15)
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def _stop_active_train() -> dict[str, Any]:
    global TRAIN_PROC
    with TRAIN_LOCK:
        if not TRAIN_STATE.get("running"):
            return {"ok": True, "stopped": False, "message": "当前没有正在运行的训练任务"}
        TRAIN_STATE["stop_requested"] = True
        TRAIN_STATE["phase"] = "stopping"
        proc = TRAIN_PROC
    _train_append_log("[系统] 收到停止请求，正在结束训练进程...")
    if proc is not None:
        threading.Thread(target=_kill_proc_group, args=(proc, 5.0), daemon=True).start()
    return {"ok": True, "stopped": True}


def _find_exported_safetensors(runs_dir: str, run_name: str, parsed_path: str | None) -> str | None:
    if parsed_path and os.path.isfile(parsed_path):
        return parsed_path
    run_root = os.path.join(runs_dir, run_name)
    for base in (os.path.join(run_root, "export"), run_root):
        if not os.path.isdir(base):
            continue
        candidates: list[tuple[float, str]] = []
        for root, _, files in os.walk(base):
            for name in files:
                if name.lower().endswith("-comfy.safetensors"):
                    fp = os.path.join(root, name)
                    try:
                        candidates.append((os.path.getmtime(fp), fp))
                    except OSError:
                        pass
        if candidates:
            candidates.sort(key=lambda x: x[0], reverse=True)
            return candidates[0][1]
    # Secondary fallback: any safetensors under export/
    exp_dir = os.path.join(run_root, "export")
    if os.path.isdir(exp_dir):
        candidates = []
        for name in os.listdir(exp_dir):
            if name.lower().endswith(".safetensors"):
                fp = os.path.join(exp_dir, name)
                if os.path.isfile(fp):
                    candidates.append((os.path.getmtime(fp), fp))
        if candidates:
            candidates.sort(key=lambda x: x[0], reverse=True)
            return candidates[0][1]
    return None


def _run_km_step(
    phase: str,
    cmd: list[str],
    cwd: str,
    extra_env: dict[str, str] | None = None,
) -> tuple[int, str | None]:
    global TRAIN_PROC
    with TRAIN_LOCK:
        if TRAIN_STATE.get("stop_requested"):
            return (-1, None)
        TRAIN_STATE["phase"] = phase
        TRAIN_STATE["speed"] = ""
        TRAIN_STATE["eta"] = ""
    _train_append_log(f"[{phase}] 启动：{' '.join(os.path.basename(c) if i == 0 else c[:80] for i, c in enumerate(cmd))}")

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    if extra_env:
        env.update(extra_env)
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        env=env,
    )
    with TRAIN_LOCK:
        TRAIN_PROC = proc

    exported_path: str | None = None
    _last_mon: tuple[int, float] | None = None
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    buf = ""
    assert proc.stdout is not None
    fd = proc.stdout.fileno()
    try:
        while True:
            try:
                chunk = os.read(fd, 4096)
            except OSError:
                break
            if not chunk:
                break
            buf += decoder.decode(chunk)
            parts = re.split(r"[\r\n]+", buf)
            buf = parts.pop()
            for raw_line in parts:
                parsed = parse_train_log_line(raw_line)
                clean = parsed.get("clean", "")
                if not clean:
                    continue
                kind = parsed.get("kind")
                is_tqdm = kind in ("progress", "caption_progress", "latent_progress")
                _train_append_log(clean, is_tqdm=is_tqdm)
                if parsed.get("exported_path"):
                    exported_path = parsed["exported_path"]
                if kind == "progress":
                    updates: dict[str, Any] = {
                        "step": parsed["step"],
                        "total_steps": parsed["total_steps"],
                        "pct": parsed["pct"],
                        "elapsed": parsed.get("elapsed", ""),
                        "eta": parsed.get("eta", ""),
                        "speed": parsed.get("speed", ""),
                    }
                    if "loss" in parsed:
                        updates["loss"] = parsed["loss"]
                        _train_record_loss(parsed["step"], parsed["loss"])
                    if "lr" in parsed:
                        updates["lr"] = parsed["lr"]
                    if "grad_norm" in parsed:
                        updates["grad_norm"] = parsed["grad_norm"]
                    _train_update(**updates)
                elif kind == "monitor_step":
                    st = int(parsed["step"])
                    now_m = time.monotonic()
                    snap = _train_snapshot()
                    tot = int(snap.get("total_steps") or 0)
                    updates = {"step": st}
                    if tot > 0:
                        updates["pct"] = max(0, min(100, int(round(st * 100.0 / tot))))
                    if "loss" in parsed:
                        updates["loss"] = parsed["loss"]
                        _train_record_loss(st, parsed["loss"])
                    if "lr" in parsed:
                        updates["lr"] = parsed["lr"]
                    if "grad_norm" in parsed:
                        updates["grad_norm"] = parsed["grad_norm"]
                    if _last_mon is not None and st > _last_mon[0] and now_m > _last_mon[1]:
                        sec_per_step = (now_m - _last_mon[1]) / (st - _last_mon[0])
                        updates["speed"] = f"{sec_per_step:.2f}s/it" if sec_per_step >= 1.0 else f"{1.0 / sec_per_step:.2f}it/s"
                        if tot > st:
                            updates["eta"] = _fmt_eta(sec_per_step * (tot - st))
                    _last_mon = (st, now_m)
                    _train_update(**updates)
                elif kind == "train_state":
                    updates = {}
                    if "step" in parsed:
                        updates["step"] = parsed["step"]
                    if "loss" in parsed:
                        updates["loss"] = parsed["loss"]
                        _train_record_loss(parsed.get("step", 0), parsed["loss"])
                    if "lr" in parsed:
                        updates["lr"] = parsed["lr"]
                    if updates:
                        _train_update(**updates)
                elif kind in ("caption_progress", "latent_progress"):
                    if parsed.get("speed"):
                        _train_update(speed=parsed["speed"])
        tail_txt = buf + decoder.decode(b"", final=True)
        for raw_line in re.split(r"[\r\n]+", tail_txt):
            parsed = parse_train_log_line(raw_line)
            if parsed.get("clean"):
                _train_append_log(parsed["clean"])
            if parsed.get("exported_path"):
                exported_path = parsed["exported_path"]
        rc = proc.wait()
    finally:
        with TRAIN_LOCK:
            if TRAIN_PROC is proc:
                TRAIN_PROC = None
    return rc, exported_path


def _atomic_copy_file(src: str, dst: str) -> int:
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    part = dst + ".part"
    try:
        with open(src, "rb") as fsrc, open(part, "wb") as fdst:
            shutil.copyfileobj(fsrc, fdst, length=1024 * 1024)
            fdst.flush()
            try:
                os.fsync(fdst.fileno())
            except OSError:
                pass
        os.replace(part, dst)
        return os.path.getsize(dst)
    except Exception:
        if os.path.exists(part):
            try:
                os.remove(part)
            except OSError:
                pass
        raise


def _train_worker(
    job_id: str,
    job_dir: str,
    out_filename: str,
    overwrite: bool,
    run_name: str,
    data_py: str,
    train_py: str,
    te_path: str,
    vae_path: str,
    total_steps: int,
    params: dict[str, Any],
) -> None:
    paths = _job_paths(job_dir)
    loras_dir = os.path.join(COMFY_DIR, "models", "loras")
    target_lora = os.path.join(loras_dir, out_filename)
    try:
        _train_update(phase="freeing_vram")
        _free_comfy_vram()

        if _train_snapshot().get("stop_requested"):
            raise InterruptedError("已手动停止训练")

        te_kwargs = json.dumps({"path": te_path, "device": "cuda", "plan": {"memory": "offload", "dtype": "bf16"}})
        rc, _ = _run_km_step(
            "cache_text",
            [KM_KOGINE, "run", "scripts/data/cache_text.py", "--config", data_py, "--set", f"TEXT_ENCODER_KWARGS={te_kwargs}"],
            KM_REPO,
        )
        if _train_snapshot().get("stop_requested"):
            raise InterruptedError("已手动停止训练")
        if rc != 0:
            raise RuntimeError(f"文本特征缓存失败（退出码 {rc}）")

        vae_kwargs = json.dumps({"path": vae_path, "device": "cuda"})
        rc, _ = _run_km_step(
            "cache_latents",
            [KM_KOGINE, "run", "scripts/data/cache_latents.py", "--config", data_py, "--set", f"IMAGE_ENCODER_KWARGS={vae_kwargs}"],
            KM_REPO,
        )
        if _train_snapshot().get("stop_requested"):
            raise InterruptedError("已手动停止训练")
        if rc != 0:
            raise RuntimeError(f"Latent 缓存失败（退出码 {rc}）")

        train_env: dict[str, str] = {}
        if params.get("tunable_op"):
            base_dir = os.path.dirname(os.path.abspath(TRAIN_DIR))
            os.makedirs(base_dir, exist_ok=True)
            tune_csv = os.path.join(base_dir, ".tunableop_gfx1100.csv")
            train_env["PYTORCH_TUNABLEOP_ENABLED"] = "1"
            train_env["PYTORCH_TUNABLEOP_FILENAME"] = tune_csv
            _train_append_log(f"[TunableOp] 已开启 AMD 矩阵调优（缓存：{tune_csv}，首轮预热稍慢）")

        rc, exported_path = _run_km_step(
            "training",
            [KM_KOGINE, "run", "scripts/train/moss.py", "--config", train_py],
            KM_REPO,
            extra_env=train_env or None,
        )
        if _train_snapshot().get("stop_requested"):
            raise InterruptedError("已手动停止训练")
        if rc != 0:
            raise RuntimeError(f"模型训练失败（退出码 {rc}）")

        _train_update(phase="exporting")
        found = _find_exported_safetensors(paths["runs"], run_name, exported_path)
        if not found:
            raise RuntimeError("训练已完成，但未找到导出的 .safetensors 文件")

        if os.path.exists(target_lora) and not overwrite:
            raise RuntimeError(f"目标文件已存在：{out_filename}（未勾选允许覆盖）")

        copied_size = _atomic_copy_file(found, target_lora)
        _train_append_log(f"[导出] 已复制至 models/loras/{out_filename} ({copied_size / (1024 * 1024):.1f} MB)")

        meta = _read_job_meta(job_dir)
        meta["last_params"] = params
        meta["last_exported"] = out_filename
        meta["last_exported_at"] = int(time.time())
        _write_job_meta(job_dir, meta)

        _train_update(
            running=False,
            phase="done",
            step=total_steps,
            total_steps=total_steps,
            pct=100,
            exported_file=out_filename,
            exported_size=copied_size,
            exported_path=target_lora,
            error=None,
            finished_at=time.time(),
        )
    except InterruptedError:
        _train_append_log("[系统] 训练已停止")
        _train_update(running=False, phase="stopped", error="已手动停止训练", finished_at=time.time())
    except Exception as exc:
        msg = str(exc)[:400] or "训练失败"
        _train_append_log(f"[错误] {msg}")
        _train_update(running=False, phase="error", error=msg, finished_at=time.time())


def _train_info_payload() -> dict[str, Any]:
    models = discover_train_models()
    km_repo_ok = os.path.isdir(KM_REPO)
    km_kogine_ok = (os.path.isfile(KM_KOGINE) and os.access(KM_KOGINE, os.X_OK)) or bool(shutil.which(KM_KOGINE))
    km_python_ok = (os.path.isfile(KM_PYTHON) and os.access(KM_PYTHON, os.X_OK)) or bool(shutil.which(KM_PYTHON))

    jobs: list[dict[str, Any]] = []
    if os.path.isdir(TRAIN_DIR):
        for entry in sorted(os.listdir(TRAIN_DIR)):
            if not JOB_ID_RE.match(entry):
                continue
            jdir = os.path.join(TRAIN_DIR, entry)
            if not os.path.isdir(jdir):
                continue
            paths = _job_paths(jdir)
            imgs = _list_job_images(paths["images"])
            meta = _read_job_meta(jdir)
            jobs.append({
                "job_id": entry,
                "image_count": len(imgs),
                "captioned_count": sum(1 for x in imgs if x["caption"]),
                "caption_mode": meta.get("caption_mode", "nl"),
                "trigger_word": meta.get("trigger_word", ""),
                "images_mb": round(_dir_size_bytes(paths["images"]) / (1024 * 1024), 2),
                "cache_mb": round(_dir_size_bytes(paths["cache"]) / (1024 * 1024), 2),
                "runs_mb": round(_dir_size_bytes(paths["runs"]) / (1024 * 1024), 2),
                "last_exported": meta.get("last_exported"),
            })

    snap = _train_snapshot()
    return {
        "ok": True,
        "km_repo_ok": km_repo_ok,
        "km_kogine_ok": km_kogine_ok,
        "km_python_ok": km_python_ok,
        "models_ok": models["ready"],
        "models": {
            "transformer": models["transformer"],
            "text_encoder": models["text_encoder"],
            "vae": models["vae"],
            "missing": models["missing"],
        },
        "detected_fused_qkv": models["detected_fused_qkv"],
        "disk_free_gb": _disk_free_gb(TRAIN_DIR if os.path.exists(TRAIN_DIR) else COMFY_DIR),
        "jobs": jobs,
        "active": {
            "running": snap["running"],
            "phase": snap["phase"],
            "job_id": snap["job_id"],
            "out_name": snap["out_name"],
            "step": snap["step"],
            "total_steps": snap["total_steps"],
            "pct": snap["pct"],
            "exported_file": snap["exported_file"],
        },
    }


def _train_job_payload(job_id: str) -> dict[str, Any]:
    jdir = _train_job_dir(job_id, must_exist=True)
    paths = _job_paths(jdir)
    images = _list_job_images(paths["images"])
    meta = _read_job_meta(jdir)
    return {
        "ok": True,
        "job_id": sanitize_job_id(job_id),
        "meta": meta,
        "images": images,
        "image_count": len(images),
        "captioned_count": sum(1 for x in images if x["caption"]),
        "cache_mb": round(_dir_size_bytes(paths["cache"]) / (1024 * 1024), 2),
        "runs_mb": round(_dir_size_bytes(paths["runs"]) / (1024 * 1024), 2),
        "recommended": compute_recommended_params(len(images)),
        "disk_free_gb": _disk_free_gb(jdir),
    }


def _move_dataset_image(ds_dir: str, filename: str, direction: str) -> list[dict[str, Any]]:
    images = _list_job_images(ds_dir)
    names = [x["filename"] for x in images]
    if filename not in names:
        raise ValueError("未找到指定图片")
    idx = names.index(filename)
    if direction == "up":
        target_idx = idx - 1
    elif direction == "down":
        target_idx = idx + 1
    else:
        raise ValueError("direction 仅支持 up 或 down")
    if target_idx < 0 or target_idx >= len(names):
        return images

    f1, f2 = names[idx], names[target_idx]
    p1 = os.path.join(ds_dir, f1)
    p2 = os.path.join(ds_dir, f2)
    s1, e1 = os.path.splitext(f1)
    s2, e2 = os.path.splitext(f2)

    # Swap leading numeric prefixes while preserving each file's actual extension
    m1, m2 = _NUM_PREFIX_RE.match(s1), _NUM_PREFIX_RE.match(s2)
    if m1 and m2:
        new_f1 = f"{m2.group(1)}{e1}"
        new_f2 = f"{m1.group(1)}{e2}"
    else:
        idx1, idx2 = idx + 1, target_idx + 1
        new_f1 = f"{idx2:03d}{e1}"
        new_f2 = f"{idx1:03d}{e2}"

    t1 = os.path.join(ds_dir, f".swap_{secrets.token_hex(4)}{e1}")
    t2 = os.path.join(ds_dir, f".swap_{secrets.token_hex(4)}{e2}")
    c1 = os.path.join(ds_dir, s1 + ".txt")
    c2 = os.path.join(ds_dir, s2 + ".txt")
    tc1 = os.path.splitext(t1)[0] + ".txt"
    tc2 = os.path.splitext(t2)[0] + ".txt"
    has_c1, has_c2 = os.path.isfile(c1), os.path.isfile(c2)

    os.replace(p1, t1)
    os.replace(p2, t2)
    if has_c1:
        os.replace(c1, tc1)
    if has_c2:
        os.replace(c2, tc2)

    os.replace(t1, os.path.join(ds_dir, new_f1))
    os.replace(t2, os.path.join(ds_dir, new_f2))
    if has_c1:
        os.replace(tc1, os.path.join(ds_dir, os.path.splitext(new_f1)[0] + ".txt"))
    if has_c2:
        os.replace(tc2, os.path.join(ds_dir, os.path.splitext(new_f2)[0] + ".txt"))

    return _list_job_images(ds_dir)


# ---------------------------------------------------------------------------
# HTML pages
# ---------------------------------------------------------------------------

LOGIN_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1,viewport-fit=cover">
<title>Latent Mini v7.2 · 登录</title>
<style>
:root{--bg:#0b0d12;--card:#131722;--card2:#191f2e;--line:rgba(255,255,255,.09);--txt:#eef2ff;--mut:#8d99b3;--acc:#7c8cff;--acc2:#5a6dff;--r:16px}
*{box-sizing:border-box;-webkit-tap-highlight-color:transparent}
html,body{margin:0;padding:0;min-height:100vh;background:var(--bg);color:var(--txt);font:15px/1.45 -apple-system,BlinkMacSystemFont,"PingFang SC","Noto Sans SC",sans-serif;display:flex;align-items:center;justify-content:center;padding:20px}
.box{width:100%;max-width:360px;background:var(--card);border:1px solid var(--line);border-radius:var(--r);padding:24px 20px;box-shadow:0 20px 50px rgba(0,0,0,.45)}
.brand{display:flex;align-items:center;justify-content:center;gap:8px;font-weight:700;font-size:21px;margin-bottom:6px}
.ver{font-size:11px;font-weight:600;padding:2px 8px;border-radius:99px;background:rgba(124,140,255,.18);color:#c7d0ff}
.sub{text-align:center;color:var(--mut);font-size:13px;margin-bottom:20px}
input{width:100%;min-height:46px;padding:0 14px;border-radius:12px;border:1px solid var(--line);background:var(--card2);color:var(--txt);font:inherit;outline:none;margin-bottom:12px}
input:focus{border-color:var(--acc)}
button{width:100%;min-height:46px;border:none;border-radius:12px;background:linear-gradient(135deg,var(--acc),var(--acc2));color:#fff;font-size:15px;font-weight:700;cursor:pointer}
button:disabled{opacity:.6}
.err{display:none;margin-top:12px;padding:9px 12px;border-radius:10px;background:rgba(239,68,68,.14);border:1px solid rgba(239,68,68,.4);color:#fecaca;font-size:13px;text-align:center}
.err.show{display:block}
</style>
</head>
<body>
<form class="box" id="loginForm">
  <div class="brand">Latent Mini <span class="ver">v7.2</span></div>
  <div class="sub">请输入访问密码以进入工作台</div>
  <input id="pw" name="password" type="password" placeholder="访问密码" autocomplete="current-password" required autofocus>
  <button id="subBtn" type="submit">进入工作台</button>
  <div class="err" id="errBox"></div>
</form>
<script>
const form = document.getElementById("loginForm"), errBox = document.getElementById("errBox"), btn = document.getElementById("subBtn");
form.onsubmit = async (e) => {
  e.preventDefault(); errBox.classList.remove("show"); btn.disabled = true; btn.textContent = "验证中...";
  try {
    const resp = await fetch("/login", { method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({ password: document.getElementById("pw").value }) });
    const d = await resp.json();
    if (resp.ok && d.ok) { location.replace("/"); return; }
    errBox.textContent = d.error || "密码错误"; errBox.classList.add("show");
  } catch (err) { errBox.textContent = "网络请求失败"; errBox.classList.add("show"); }
  finally { btn.disabled = false; btn.textContent = "进入工作台"; }
};
</script>
</body>
</html>
"""


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1,viewport-fit=cover">
<title>Latent Mini v7.2 · 3D 工坊</title>
<style>
:root{--bg:#0b0d12;--card:#131722;--card2:#191f2e;--line:rgba(255,255,255,.09);--txt:#eef2ff;--mut:#8d99b3;--acc:#7c8cff;--acc2:#5a6dff;--ok:#22c55e;--warn:#f59e0b;--err:#ef4444;--r:14px}
*{box-sizing:border-box;-webkit-tap-highlight-color:transparent}
html,body{margin:0;padding:0;background:var(--bg);color:var(--txt);font:15px/1.45 -apple-system,BlinkMacSystemFont,"PingFang SC","Noto Sans SC",sans-serif;overflow-x:hidden}
.wrap{max-width:760px;margin:0 auto;padding:12px 12px 56px}
.hdr{display:flex;align-items:center;justify-content:space-between;gap:8px;padding:4px 2px 10px;flex-wrap:wrap}
.hdr-r{display:flex;align-items:center;gap:6px}
.brand{display:flex;align-items:center;gap:8px;font-weight:700;font-size:18px}
.ver{font-size:11px;font-weight:600;padding:2px 7px;border-radius:99px;background:rgba(124,140,255,.18);color:#c7d0ff}
.conn{font-size:12px;color:var(--mut);background:var(--card);border:1px solid var(--line);border-radius:99px;padding:6px 11px;cursor:pointer;min-height:34px;display:flex;align-items:center;gap:6px}
.dot{width:8px;height:8px;border-radius:50%;background:#525d73;display:inline-block;flex-shrink:0}
.dot.ok{background:var(--ok);box-shadow:0 0 8px rgba(34,197,94,.6)}
.dot.warn{background:var(--warn)}
.nopass{margin-bottom:10px;padding:6px 10px;border-radius:99px;font-size:11px;text-align:center;background:rgba(245,158,11,.12);border:1px solid rgba(245,158,11,.35);color:#fcd34d}
.view-switch{display:grid;grid-template-columns:repeat(4,1fr);gap:5px;background:var(--card);border:1px solid var(--line);border-radius:var(--r);padding:5px;margin-bottom:12px}
.vbtn{border:none;background:transparent;color:var(--mut);font-weight:700;font-size:13px;min-height:40px;border-radius:10px;cursor:pointer;white-space:nowrap;padding:0 4px}
.vbtn.active{background:rgba(124,140,255,.22);color:#fff}
.tabs{display:grid;grid-template-columns:repeat(2,1fr);gap:7px;margin-bottom:12px}
@media(min-width:560px){.tabs{grid-template-columns:repeat(3,1fr)}}
.seg,.grid2{display:grid;grid-template-columns:1fr 1fr;gap:8px}
.seg{margin-top:10px}.grid2{margin-top:10px;gap:9px}
.tab{border:1px solid var(--line);background:var(--card);color:var(--mut);border-radius:var(--r);padding:10px 8px;cursor:pointer;text-align:left;min-height:58px}
.tab.active{border-color:var(--acc);background:linear-gradient(180deg,rgba(124,140,255,.18),rgba(124,140,255,.06));color:var(--txt)}
.tab-t{font-weight:700;font-size:13px;display:block;line-height:1.25}.tab-s{font-size:11px;margin-top:4px;display:flex;align-items:center;gap:4px;color:var(--mut)}
.card{background:var(--card);border:1px solid var(--line);border-radius:var(--r);padding:13px;margin-bottom:11px}
.lbl{display:flex;justify-content:space-between;align-items:center;gap:6px;font-size:13px;font-weight:600;color:#cfd7ec;margin-bottom:6px}
.lbl .sub{font-weight:400;font-size:12px;color:var(--mut)}
.mode-pill{font-size:11px;font-weight:600;padding:2px 8px;border-radius:99px;background:var(--card2);border:1px solid var(--line);color:#cbd5f5;white-space:nowrap}
.mode-pill.on{background:rgba(124,140,255,.2);border-color:rgba(124,140,255,.5);color:#e4e8ff}
textarea,input[type=number],input[type=text],input[type=url],input[type=password],select{width:100%;background:var(--card2);color:var(--txt);border:1px solid var(--line);border-radius:11px;padding:10px 12px;font:inherit;outline:none;min-height:42px}
textarea:focus,input:focus,select:focus{border-color:var(--acc)}
textarea{resize:vertical;min-height:82px}textarea.neg{min-height:56px}.dimmed{opacity:.48}.accel-off{opacity:.55;transition:.2s}
.pills,.badges,.meta,.actions,.ref-row{display:flex;flex-wrap:wrap;gap:6px;margin-top:8px;align-items:center}
.pill{background:var(--card2);border:1px solid var(--line);color:#cbd5f5;border-radius:99px;padding:6px 11px;font-size:12px;cursor:pointer;min-height:34px}
.pill.active{border-color:var(--acc);background:rgba(124,140,255,.24);color:#fff;font-weight:600}
.tip{margin-top:8px;padding:8px 10px;border-radius:10px;font-size:12px;background:rgba(245,158,11,.13);border:1px solid rgba(245,158,11,.35);color:#fcd34d;display:none}
.tip.show{display:block}.tip.soft{background:rgba(124,140,255,.1);border-color:rgba(124,140,255,.32);color:#c7d0ff}
.accel-hd{display:flex;align-items:center;justify-content:space-between;gap:10px}
.switch{position:relative;display:inline-block;width:50px;height:28px;flex-shrink:0}.switch input{opacity:0;width:0;height:0}
.slider{position:absolute;inset:0;background:#2a3245;border-radius:99px;cursor:pointer;transition:.2s}
.slider:before{content:"";position:absolute;width:22px;height:22px;left:3px;top:3px;background:#fff;border-radius:50%;transition:.2s}
.switch input:checked+.slider{background:var(--acc)}.switch input:checked+.slider:before{transform:translateX(22px)}
.badge{font-size:11px;padding:3px 8px;border-radius:99px;background:var(--card2);border:1px solid var(--line);color:var(--mut);display:inline-flex;align-items:center;gap:5px;white-space:nowrap}
.badge.ok{color:#bbf7d0;border-color:rgba(34,197,94,.32);background:rgba(34,197,94,.1)}
.badge.warn{color:#fde68a;border-color:rgba(245,158,11,.35);background:rgba(245,158,11,.12)}
.badge.err{color:#fecaca;border-color:rgba(239,68,68,.35);background:rgba(239,68,68,.12)}
.seg button{min-height:42px;border-radius:10px;border:1px solid var(--line);background:var(--card2);color:var(--mut);font-weight:600;font-size:13px;cursor:pointer}
.seg button.active{border-color:var(--acc);background:rgba(124,140,255,.22);color:#fff}.seg button:disabled{opacity:.4;cursor:not-allowed}
.range-row{display:flex;align-items:center;gap:10px;margin-top:8px}.range-row input[type=range]{flex:1;accent-color:var(--acc);min-height:32px}
.range-val{min-width:42px;text-align:right;font-variant-numeric:tabular-nums;font-size:13px;color:#dbe2f8}
.file-btn{position:relative;overflow:hidden;display:inline-flex;align-items:center;padding:0 14px;min-height:42px;border-radius:10px;border:1px dashed rgba(124,140,255,.5);background:rgba(124,140,255,.08);color:#d7deff;font-size:13px;font-weight:600;cursor:pointer}
.file-btn input{position:absolute;inset:0;opacity:0;cursor:pointer}
.btn-sm{min-height:38px;padding:0 12px;border-radius:10px;border:1px solid var(--line);background:var(--card2);color:var(--txt);font-size:13px;cursor:pointer;text-decoration:none;display:inline-flex;align-items:center;justify-content:center;gap:5px;white-space:nowrap}
.btn-sm.pri{background:rgba(124,140,255,.2);border-color:rgba(124,140,255,.5);color:#e4e8ff;font-weight:600}
.btn-sm.danger{background:rgba(239,68,68,.18);border-color:rgba(239,68,68,.55);color:#fecaca;font-weight:600}
.ref-prev{width:64px;height:64px;object-fit:cover;border-radius:10px;border:1px solid var(--line);display:none}
.gen-btn{width:100%;min-height:50px;border:none;border-radius:var(--r);background:linear-gradient(135deg,var(--acc),var(--acc2));color:#fff;font-size:16px;font-weight:700;cursor:pointer;box-shadow:0 6px 20px rgba(90,109,255,.32);margin-bottom:11px}
.gen-btn:disabled{opacity:.6;cursor:wait}
.msg{display:none;padding:10px 12px;border-radius:11px;font-size:13px;margin-bottom:11px;word-break:break-word}
.msg.err{display:block;background:rgba(239,68,68,.14);border:1px solid rgba(239,68,68,.4);color:#fecaca}
.msg.warn{display:block;background:rgba(245,158,11,.14);border:1px solid rgba(245,158,11,.4);color:#fde68a}
.msg.ok{display:block;background:rgba(34,197,94,.14);border:1px solid rgba(34,197,94,.4);color:#bbf7d0}
.res-img{width:100%;border-radius:12px;display:block;background:#090b10}
.meta span{font-size:12px;color:var(--mut);background:var(--card2);padding:3px 8px;border-radius:99px;border:1px solid var(--line)}
details>summary{cursor:pointer;font-weight:600;font-size:14px;min-height:30px;display:flex;align-items:center;list-style:none}
details>summary::-webkit-details-marker{display:none}details>summary:after{content:"▾";margin-left:auto;color:var(--mut)}details[open]>summary:after{content:"▴"}
.field{margin-top:8px}.field label{display:block;font-size:12px;color:var(--mut);margin-bottom:4px}
.gal{display:grid;grid-template-columns:repeat(3,1fr);gap:6px;margin-top:8px}
.gal img{width:100%;aspect-ratio:1/1;object-fit:cover;border-radius:10px;border:1px solid var(--line);cursor:pointer;display:block;background:#090b10}
.modal{position:fixed;inset:0;background:rgba(0,0,0,.88);display:none;align-items:center;justify-content:center;padding:16px;z-index:50;flex-direction:column;gap:12px}
.modal.open{display:flex}.modal img{max-width:100%;max-height:74vh;border-radius:12px;object-fit:contain}
.lora-row{display:flex;align-items:center;justify-content:space-between;gap:8px;padding:10px 0;border-bottom:1px solid var(--line)}
.lora-row:last-child{border-bottom:none}
.lora-info{min-width:0;flex:1}
.lora-name{font-size:13px;font-weight:600;word-break:break-all}
.lora-sub{display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin-top:4px;font-size:11px;color:var(--mut)}
.lora-acts{display:flex;gap:6px;flex-shrink:0}
.prog{height:7px;background:var(--card2);border-radius:99px;overflow:hidden;margin-top:6px;border:1px solid var(--line)}
.prog-bar{height:100%;background:linear-gradient(90deg,var(--acc),#a5b4fc);width:0%;transition:width .25s}
.search-row{display:flex;gap:8px;margin-top:8px}
.search-row input{flex:1}
.plaza-grid{display:grid;grid-template-columns:repeat(2,1fr);gap:9px;margin-top:10px}
.plaza-card{background:var(--card2);border:1px solid var(--line);border-radius:12px;overflow:hidden;display:flex;flex-direction:column}
.plaza-thumb{width:100%;aspect-ratio:4/3;object-fit:cover;background:#0d1018;display:block}
.plaza-body{padding:9px;display:flex;flex-direction:column;gap:6px;flex:1}
.plaza-title{font-size:12px;font-weight:700;line-height:1.3;word-break:break-word}
.plaza-foot{margin-top:auto;display:flex;align-items:center;justify-content:space-between;gap:6px}
.empty{color:var(--mut);font-size:13px;text-align:center;padding:16px 0}
.hidden{display:none!important}
@media(max-width:420px){.tabs{gap:5px}.tab{padding:9px 6px}.tab-t{font-size:12px}.plaza-grid{grid-template-columns:1fr}}
.tr-row{display:flex;gap:7px;align-items:center;margin-top:8px;flex-wrap:wrap}
.tr-row>select,.tr-row>input[type=text]{flex:1;min-width:140px}
.tr-img-card{display:flex;gap:10px;padding:10px;background:var(--card2);border:1px solid var(--line);border-radius:12px;margin-top:8px;align-items:flex-start}
.tr-thumb-wrap{width:76px;flex-shrink:0;position:relative}
.tr-thumb{width:76px;height:76px;object-fit:cover;border-radius:9px;border:1px solid var(--line);display:block;background:#090b10}
.tr-idx{position:absolute;left:4px;top:4px;font-size:10px;font-weight:700;padding:1px 6px;border-radius:99px;background:rgba(11,13,18,.82);color:#e4e8ff;border:1px solid rgba(255,255,255,.15)}
.tr-img-main{flex:1;min-width:0;display:flex;flex-direction:column;gap:6px}
.tr-img-hd{display:flex;justify-content:space-between;align-items:center;gap:4px}
.tr-fname{font-size:11px;color:var(--mut);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.tr-img-acts{display:flex;gap:4px;flex-shrink:0}
.tr-img-acts button{min-width:32px;min-height:30px;padding:0 7px;border-radius:8px;border:1px solid var(--line);background:var(--card);color:var(--txt);font-size:12px;cursor:pointer}
.tr-img-acts button.del{color:#fecaca;border-color:rgba(239,68,68,.35)}
.tr-cap{min-height:58px!important;font-size:13px;padding:7px 9px!important;line-height:1.35}
.tr-rec-bar{padding:9px 11px;border-radius:10px;background:rgba(124,140,255,.1);border:1px solid rgba(124,140,255,.3);font-size:12px;color:#d7deff;margin-top:8px;line-height:1.5}
.tr-stats{display:grid;grid-template-columns:repeat(2,1fr);gap:7px;margin-top:9px}
.tr-stat{background:var(--card2);border:1px solid var(--line);border-radius:10px;padding:7px 10px}
.tr-stat-k{font-size:11px;color:var(--mut)}
.tr-stat-v{font-size:14px;font-weight:700;font-variant-numeric:tabular-nums;margin-top:2px}
.tr-svg-wrap{margin-top:10px;background:var(--card2);border:1px solid var(--line);border-radius:10px;padding:8px}
.tr-log{background:#080a0f;border:1px solid var(--line);border-radius:10px;padding:9px;font:11px/1.45 ui-monospace,SFMono-Regular,Menlo,monospace;color:#b8c4de;max-height:210px;overflow-y:auto;white-space:pre-wrap;word-break:break-all;margin-top:8px}
.tr-done{margin-top:10px;padding:12px;border-radius:12px;background:rgba(34,197,94,.12);border:1px solid rgba(34,197,94,.42);color:#dcfce7}
.tr-btn-row{display:grid;grid-template-columns:1fr auto;gap:8px;margin-top:10px}
.tr-stop-btn{min-height:50px;padding:0 18px;border:1px solid rgba(239,68,68,.55);border-radius:var(--r);background:rgba(239,68,68,.16);color:#fecaca;font-size:15px;font-weight:700;cursor:pointer}
.tr-stop-btn:disabled{opacity:.4;cursor:not-allowed}
.chk-row{display:flex;align-items:center;gap:8px;font-size:13px;color:#cfd7ec;margin-top:8px;cursor:pointer}
.chk-row input{width:18px;height:18px;accent-color:var(--acc)}
.edit-grid{display:grid;grid-template-columns:repeat(4,1fr);gap:7px;margin-top:9px}
.edit-slot{position:relative;aspect-ratio:1/1;border-radius:11px;border:1px dashed rgba(124,140,255,.45);background:var(--card2);display:flex;flex-direction:column;align-items:center;justify-content:center;gap:3px;cursor:pointer;overflow:hidden;color:var(--mut);font-size:11px;text-align:center;padding:4px}
.edit-slot.filled{border-style:solid;border-color:rgba(124,140,255,.65);padding:0}
.edit-slot img{width:100%;height:100%;object-fit:cover;display:block}
.edit-slot input{position:absolute;inset:0;opacity:0;cursor:pointer}
.edit-tag{position:absolute;left:4px;top:4px;font-size:10px;font-weight:700;padding:1px 6px;border-radius:99px;background:rgba(11,13,18,.84);color:#e4e8ff;border:1px solid rgba(255,255,255,.16);pointer-events:none;z-index:2}
.edit-del{position:absolute;right:4px;top:4px;width:22px;height:22px;border-radius:99px;border:1px solid rgba(255,255,255,.22);background:rgba(11,13,18,.86);color:#fecaca;font-size:13px;line-height:1;display:flex;align-items:center;justify-content:center;cursor:pointer;z-index:3;padding:0}
.edit-plus{font-size:20px;line-height:1;color:#a5b4fc;font-weight:700}
@media(max-width:420px){.vbtn{font-size:12px}.tr-stats{grid-template-columns:repeat(2,1fr)}.edit-grid{grid-template-columns:repeat(2,1fr)}}
.m3d-hero{background:linear-gradient(135deg,rgba(124,140,255,.14),rgba(56,189,248,.07) 55%,rgba(19,23,34,.95));border-color:rgba(124,140,255,.32)}
.m3d-eng-grid{display:grid;grid-template-columns:repeat(2,1fr);gap:8px;margin-top:9px}
@media(min-width:580px){.m3d-eng-grid{grid-template-columns:repeat(4,1fr)}}
.m3d-eng{border:1px solid var(--line);background:var(--card2);color:var(--txt);border-radius:12px;padding:10px 9px;cursor:pointer;text-align:left;display:flex;flex-direction:column;gap:4px;min-height:74px;transition:border-color .15s,background .15s}
.m3d-eng.active{border-color:var(--acc);background:linear-gradient(180deg,rgba(124,140,255,.22),rgba(124,140,255,.07));box-shadow:0 0 0 1px rgba(124,140,255,.28) inset}
.m3d-eng-t{font-size:12.5px;font-weight:700;line-height:1.25}
.m3d-eng-s{font-size:11px;color:var(--mut);display:flex;align-items:center;gap:4px;flex-wrap:wrap}
.m3d-eng-lic{font-size:10px;padding:1px 6px;border-radius:99px;background:rgba(255,255,255,.06);color:#cbd5f5;width:fit-content}
.m3d-eng-lic.mit{background:rgba(34,197,94,.16);color:#bbf7d0}
.m3d-eng-lic.nc{background:rgba(245,158,11,.16);color:#fde68a}
.m3d-viewer-box{position:relative;width:100%;height:340px;border-radius:12px;overflow:hidden;border:1px solid var(--line);background:radial-gradient(circle at 50% 35%,#1e2638 0%,#0b0e15 72%);margin-bottom:9px}
@media(min-width:600px){.m3d-viewer-box{height:400px}}
.m3d-viewer-box model-viewer{width:100%;height:100%;display:block;background:transparent;--poster-color:transparent}
.m3d-viewer-fallback{position:absolute;inset:0;z-index:2;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:8px;padding:18px;text-align:center;color:var(--mut);font-size:13px}
.m3d-viewer-ctrl{display:flex;flex-wrap:wrap;gap:6px;margin-bottom:9px}
.m3d-tex-seg{display:grid;grid-template-columns:repeat(3,1fr);gap:7px;margin-top:8px}
.m3d-tex-seg button{min-height:42px;border-radius:10px;border:1px solid var(--line);background:var(--card2);color:var(--mut);font-weight:600;font-size:12.5px;cursor:pointer;padding:4px 6px}
.m3d-tex-seg button.active{border-color:var(--acc);background:rgba(124,140,255,.22);color:#fff}
.m3d-single-grid{display:grid;grid-template-columns:1fr;gap:8px;margin-top:9px;max-width:220px}
.m3d-single-grid .edit-slot{aspect-ratio:1/1}
.m3d-row-btn{min-height:34px;padding:0 10px;font-size:12px}
.m3d-mode-tabs{display:grid;grid-template-columns:repeat(3,1fr);gap:6px;margin-top:10px}
.m3d-mode-tabs button{min-height:42px;border-radius:11px;border:1px solid var(--line);background:rgba(15,19,30,.75);color:var(--mut);font-weight:700;font-size:12.5px;cursor:pointer;padding:4px 6px;display:flex;align-items:center;justify-content:center;gap:4px;transition:border-color .15s,background .15s,color .15s}
.m3d-mode-tabs button.active{border-color:var(--acc);background:linear-gradient(180deg,rgba(124,140,255,.28),rgba(56,189,248,.12));color:#fff}
.m3d-pro-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:7px;margin-top:8px}
@media(min-width:560px){.m3d-pro-grid{grid-template-columns:repeat(5,1fr)}}
.m3d-src-row{display:flex;flex-direction:column;gap:7px}
.m3d-src-row select{width:100%}
.m3d-src-meta{font-size:11.5px;color:#cbd5f5;word-break:break-all}
.m3d-handoff{display:grid;grid-template-columns:1fr 1fr;gap:6px;margin:0 0 8px}

</style>
</head>
<body>
<div class="wrap">
  <header class="hdr">
    <div class="brand">Latent Mini <span class="ver">v7.2</span></div>
    <div class="hdr-r">
      <button class="conn" id="connBtn" type="button"><span class="dot" id="connDot"></span><span id="connTxt">检查中...</span></button>
      <button class="btn-sm __AUTH_BTN_CLS__" id="logoutBtn" type="button" style="min-height:34px;border-radius:99px;font-size:12px">退出</button>
    </div>
  </header>
  <div class="nopass __NOPASS_CLS__" id="nopassHint">当前未设密码（启动加 MINI_PASS=你的密码）</div>

  <div class="view-switch">
    <button class="vbtn active" id="vbtn3d" type="button">🧊 3D 工坊</button>
    <button class="vbtn" id="vbtnGen" type="button">🎨 生图</button>
    <button class="vbtn" id="vbtnLora" type="button">🧩 LoRA</button>
    <button class="vbtn" id="vbtnTrain" type="button">🧪 训LoRA</button>
  </div>

  <div id="viewGen">
    <div class="tabs">
      <button class="tab active" id="tabAnima" type="button" data-model="anima"><span class="tab-t">Anima Turbo v1.2b</span><span class="tab-s"><span class="dot" id="dotAnima"></span><span id="stAnima">检测中</span></span></button>
      <button class="tab" id="tabMoss" type="button" data-model="moss"><span class="tab-t">MOSS-Image</span><span class="tab-s"><span class="dot" id="dotMoss"></span><span id="stMoss">检测中</span></span></button>
      <button class="tab" id="tabQwen" type="button" data-model="qwen21"><span class="tab-t">Qwen-Image-2.1</span><span class="tab-s"><span class="dot" id="dotQwen"></span><span id="stQwen">检测中</span></span></button>
      <button class="tab" id="tabSdxl" type="button" data-model="sdxl"><span class="tab-t">🌸 SDXL/ILL</span><span class="tab-s"><span class="dot" id="dotSdxl"></span><span id="stSdxl">检测中</span></span></button>
      <button class="tab" id="tabZimg" type="button" data-model="zimage"><span class="tab-t">⚡ Z-Image</span><span class="tab-s"><span class="dot" id="dotZimg"></span><span id="stZimg">检测中</span></span></button>
      <button class="tab" id="tabKrea2" type="button" data-model="krea2"><span class="tab-t">🎨 Krea 2</span><span class="tab-s"><span class="dot" id="dotKrea2"></span><span id="stKrea2">检测中</span></span></button>
    </div>
    <div id="sdxlCkptCard" class="card hidden">
      <div class="lbl">底模 (Checkpoint) <span class="sub" id="sdxlCkptSub">CLIP Skip -2</span></div>
      <div class="field" style="margin-top:0"><select id="sdxlCkpt"><option value="">检测中...</option></select></div>
      <div class="tip soft" id="sdxlCkptHint">把 .safetensors 放进 ComfyUI/models/checkpoints/</div>
    </div>
    <section class="card hidden" id="krea2VariantCard">
      <div class="lbl">🎨 Krea 2 版本切换 <span class="sub" id="krea2VarSub">速成版 / 精修原版</span></div>
      <div class="badges" style="margin-top:0">
        <span class="badge" id="kreaBdgTurbo"><span class="dot" id="kreaDotTurbo"></span>Turbo 速成 (8步)</span>
        <span class="badge" id="kreaBdgRaw"><span class="dot" id="kreaDotRaw"></span>RAW 精修 (52步)</span>
      </div>
      <div class="seg">
        <button type="button" id="kreaTurboBtn" class="active">⚡ Turbo 速成 (8步)</button>
        <button type="button" id="kreaRawBtn">💎 RAW 精修 (52步)</button>
      </div>
      <div class="tip soft" id="krea2VarHint">💡 RAW 为未蒸馏原版，默认 52 步 / CFG 3.5（支持反向词，适合真人摄影与精细纹理）</div>
    </section>
    <section class="card">
      <div class="lbl">提示词 <span class="sub">Prompt</span></div>
      <textarea id="prompt" placeholder="描述你想生成的画面..."></textarea>
      <div class="pills" id="presetPills">
        <button class="pill" type="button" data-p="masterpiece, best quality, anime girl in sunlit cafe, warm bokeh, soft lighting, detailed eyes">动漫咖啡厅</button><button class="pill" type="button" data-p="cinematic portrait, young woman in rainy neon Tokyo street, 35mm film grain, volumetric light">赛博街拍</button>
        <button class="pill" type="button" data-p="ethereal watercolor landscape, misty mountains at dawn, cherry blossoms, minimalist aesthetic">水彩山水</button><button class="pill" type="button" data-p="editorial studio fashion photo, clean softbox lighting, ultra sharp fabric texture">时尚棚拍</button>
      </div>
      <div class="lbl" style="margin-top:12px">反向提示词 <span class="sub" id="negSub">Negative</span></div>
      <textarea id="negPrompt" class="neg" placeholder="不希望出现的元素..."></textarea>
      <div class="tip" id="cfgTip">⚠️ CFG=1 时反向提示词不生效</div>
    </section>
    <section class="card">
      <div class="lbl">画幅尺寸 <span class="sub" id="sizeLabel">1024×1024</span></div>
      <div class="pills" id="sizePills" style="margin-top:0">
        <button class="pill active" type="button" data-w="1024" data-h="1024">1024×1024 方</button><button class="pill" type="button" data-w="832" data-h="1216">832×1216 竖</button><button class="pill" type="button" data-w="1216" data-h="832">1216×832 横</button><button class="pill" type="button" data-w="1024" data-h="1536">1024×1536 高清竖</button>
      </div>
      <div class="tip soft" id="qwenDimTip">ℹ️ Qwen-Image-2.1 尺寸自动按 32 的倍数对齐</div>
    </section>
    <section class="card" id="paramCard">
      <div class="lbl">步数与 CFG <span class="mode-pill" id="paramBadge">标准模式 · 10步 · CFG 1</span></div>
      <div class="grid2" style="margin-top:4px">
        <div class="field" style="margin-top:0"><label>Steps 步数</label><input type="number" id="steps" min="1" max="100" value="10"></div>
        <div class="field" style="margin-top:0"><label>CFG</label><input type="number" id="cfg" min="0" max="20" step="0.1" value="1.0"></div>
      </div>
      <div class="pills" id="stepPills">
        <button class="pill" type="button" data-s="4">4步</button><button class="pill" type="button" data-s="6">6步</button><button class="pill" type="button" data-s="8">8步</button><button class="pill" type="button" data-s="12">12步</button><button class="pill" type="button" data-s="20">20步</button><button class="pill" type="button" data-s="25">25步</button><button class="pill" type="button" data-s="50">50步</button>
      </div>
      <div class="tip soft" id="hrTip">💡 大于 1024² 若发雾，可手动点 6 或 8 步</div>
    </section>
    <section class="card hidden" id="accelCard">
      <div class="accel-hd">
        <div><div style="font-weight:700;font-size:14px">⚡ MOSS 加速 LoRA</div><div style="font-size:12px;color:var(--mut)" id="accelHint">（开启上方开关后生效）</div></div>
        <label class="switch"><input type="checkbox" id="accelToggle"><span class="slider"></span></label>
      </div>
      <div class="badges"><span class="badge" id="bdg8"><span class="dot" id="dot8"></span>8 步 DMD</span><span class="badge" id="bdg4"><span class="dot" id="dot4"></span>4 步 Turbo</span></div>
      <div id="accelControls" class="accel-off">
        <div class="seg"><button type="button" id="mode8Btn" class="active">8步 DMD (稳)</button><button type="button" id="mode4Btn">4步 Turbo (快)</button></div>
        <div class="lbl" style="margin-top:10px;margin-bottom:0">加速 LoRA 强度 <span class="sub" id="accelCtrlSub">未启用</span></div>
        <div class="range-row"><input type="range" id="accelStr" min="0" max="1.5" step="0.05" value="1.0"><span class="range-val" id="accelStrVal">1.00</span></div>
      </div>
    </section>
    <section class="card hidden" id="mossLoraCard">
      <div class="accel-hd">
        <div><div style="font-weight:700;font-size:14px">🧩 额外 / 自训 LoRA</div><div style="font-size:12px;color:var(--mut)">默认不挂载，支持与加速 LoRA 叠加</div></div>
      </div>
      <div class="field" style="margin-top:8px"><select id="mossCustomLora"><option value="">不挂载</option></select></div>
      <div class="range-row"><span style="font-size:12px;color:var(--mut)">LoRA 强度</span><input type="range" id="mossCustomLoraStr" min="-2" max="2" step="0.05" value="0.8"><input type="number" id="mossCustomLoraStrVal" min="-5" max="5" step="0.05" value="0.80" style="width:74px;min-height:34px;padding:4px 8px;text-align:right;font-size:13px"></div>
    </section>
    <section class="card hidden" id="qwenAccelCard">
      <div class="accel-hd">
        <div><div style="font-weight:700;font-size:14px">⚡ Qwen 加速 LoRA</div><div style="font-size:12px;color:var(--mut)" id="qwenAccelHint">（开启上方开关后生效）</div></div>
        <label class="switch"><input type="checkbox" id="qwenAccelToggle"><span class="slider"></span></label>
      </div>
      <div class="badges"><span class="badge" id="qwenBdg8"><span class="dot" id="qwenDot8"></span>8 步 Turbo</span></div>
      <div id="qwenAccelControls" class="accel-off">
        <div class="lbl" style="margin-top:10px;margin-bottom:0">加速 LoRA 强度 <span class="sub" id="qwenAccelCtrlSub">未启用</span></div>
        <div class="range-row"><input type="range" id="qwenAccelStr" min="0" max="1.5" step="0.05" value="1.0"><span class="range-val" id="qwenAccelStrVal">1.00</span></div>
      </div>
    </section>
    <section class="card hidden" id="mossEditCard">
      <div class="accel-hd">
        <div>
          <div style="font-weight:700;font-size:14px">✨ MOSS 参考图改图</div>
          <div style="font-size:12px;color:var(--mut)" id="mossEditHint">支持 1～4 张参考图 · 换装 / 改表情 / 换背景</div>
        </div>
        <label class="switch"><input type="checkbox" id="mossEditToggle"><span class="slider"></span></label>
      </div>
      <div class="badges">
        <span class="badge" id="mossEditBdgLora"><span class="dot" id="mossEditDotLora"></span><span id="mossEditTxtLora">改图插件 297MB</span></span>
        <span class="badge" id="mossEditBdgNode"><span class="dot" id="mossEditDotNode"></span><span id="mossEditTxtNode">节点检测中</span></span>
      </div>
      <div id="mossEditDlWrap" class="hidden" style="margin-top:9px">
        <button class="btn-sm pri" id="mossEditDlBtn" type="button" style="width:100%;min-height:42px">⬇️ 一键下载改图插件 (297 MB)</button>
        <div id="mossEditDlProgWrap" class="hidden" style="margin-top:7px">
          <div class="prog"><div class="prog-bar" id="mossEditDlBar"></div></div>
          <div style="font-size:11px;color:var(--mut);margin-top:4px" id="mossEditDlTxt">准备下载...</div>
        </div>
      </div>
      <div id="mossEditControls" class="accel-off" style="margin-top:10px">
        <div class="seg" style="margin-bottom:10px">
          <button type="button" id="mossEditQualityBtn" class="active">💎 30步精修 (CFG 4)</button>
          <button type="button" id="mossEditFastBtn">⚡ 8步极速草稿</button>
        </div>
        <div class="lbl" style="margin-bottom:4px">上传参考图（点格子选图）<span class="sub" id="mossEditCount">0 / 4 张</span></div>
        <div class="edit-grid" id="mossEditGrid"></div>
        <div class="lbl" style="margin-top:10px;margin-bottom:0">一句话改图模板（点一下填入提示词）</div>
        <div class="pills" id="mossEditPresets">
          <button class="pill" type="button" data-ep="Change only the outfit to a red dress. Keep the character, face, hair, pose, background and composition unchanged.">换红裙子</button>
          <button class="pill" type="button" data-ep="把图1人物的衣服换成图2里的服装，保持图1的脸、发型、姿势和背景不变">图1穿图2衣服</button>
          <button class="pill" type="button" data-ep="把图1人物的表情改成开心的微笑眨眼，保持衣服、姿势和背景不变">改微笑表情</button>
          <button class="pill" type="button" data-ep="把图1的背景换成夕阳下的海边，保持人物、脸、衣服和姿势不变">换夕阳背景</button>
        </div>
        <label class="chk-row"><input type="checkbox" id="mossEditFollowSize" checked>输出尺寸跟随图1比例（约 100 万像素，推荐）</label>
        <div class="lbl" style="margin-top:8px;margin-bottom:0">改图插件强度 <span class="sub" id="mossEditStrSub">推荐 1.00</span></div>
        <div class="range-row"><input type="range" id="mossEditStr" min="0" max="1.5" step="0.05" value="1.0"><span class="range-val" id="mossEditStrVal">1.00</span></div>
        <div class="tip soft show" id="mossEditTip" style="margin-top:8px">💡 小技巧：在提示词框里<b>只写要改什么</b>（比如“把衣服换成白色衬衫，保持脸和姿势不变”）。当前为 <b>30步精修 / CFG 4.0</b>，适合定稿和大换背景～</div>
      </div>
    </section>
    <section class="card" id="img2imgCard">
      <div class="lbl">图生图参考 <span class="sub" id="refName">未选择（文生图）</span></div>
      <div class="ref-row" style="margin-top:0">
        <label class="file-btn">选择图片<input type="file" id="refFile" accept="image/*"></label>
        <img id="refPrev" class="ref-prev" alt="参考图预览">
        <button type="button" class="btn-sm hidden" id="refClear">清除</button>
      </div>
      <div id="denoiseWrap" class="hidden">
        <div class="lbl" style="margin-top:10px;margin-bottom:0">重绘强度 Denoise <span class="sub" id="denoiseSub"></span></div>
        <div class="range-row"><input type="range" id="denoise" min="0.15" max="1.0" step="0.05" value="0.65"><span class="range-val" id="denoiseVal">0.65</span></div>
      </div>
    </section>
    <button class="gen-btn" id="genBtn" type="button">生成图像</button>
    <div class="msg" id="msgBox"></div>
    <section class="card hidden" id="resCard">
      <img id="resImg" class="res-img" alt="生成结果">
      <div class="meta" id="resMeta"></div>
      <div class="actions"><button type="button" class="btn-sm pri" id="reuseBtn">🔁 用这张图生图</button><a class="btn-sm" id="openOrig" target="_blank" rel="noopener">查看原图</a><a class="btn-sm" id="dlBtn" download>下载</a></div>
    </section>
    <section class="card">
      <details id="advDetails"><summary>高级参数</summary>
        <div class="grid2">
          <div class="field" style="margin-top:0"><label>Seed (-1 随机)</label><input type="number" id="seed" value="-1"></div>
          <div class="field" style="margin-top:0"><label>CLIP 类型</label><select id="clipType"><option value="stable_diffusion">stable_diffusion</option><option value="moss_image">moss_image</option><option value="qwen_image">qwen_image</option><option value="sdxl">sdxl</option><option value="lumina2">lumina2</option><option value="krea2">krea2</option><option value="flux">flux</option></select></div>
          <div class="field" style="margin-top:0"><label>Sampler</label><select id="sampler"><option value="euler">euler</option><option value="res_multistep">res_multistep</option><option value="euler_ancestral">euler_ancestral</option><option value="er_sde">er_sde</option><option value="dpmpp_2m">dpmpp_2m</option><option value="dpmpp_2m_sde">dpmpp_2m_sde</option><option value="uni_pc">uni_pc</option></select></div>
          <div class="field" style="margin-top:0"><label>Scheduler</label><select id="scheduler"><option value="simple">simple</option><option value="normal">normal</option><option value="karras">karras</option><option value="beta">beta</option><option value="sgm_uniform">sgm_uniform</option></select></div>
        </div>
        <div class="field" style="margin-top:10px"><label>可选叠加 LoRA</label><select id="extraLora"><option value="">不使用</option></select></div>
        <div class="range-row"><span style="font-size:12px;color:var(--mut)">LoRA 强度</span><input type="range" id="extraLoraStr" min="-2" max="2" step="0.05" value="0.8"><input type="number" id="extraLoraStrVal" min="-5" max="5" step="0.05" value="0.80" style="width:74px;min-height:34px;padding:4px 8px;text-align:right;font-size:13px"></div>
      </details>
    </section>
    <section class="card"><div class="lbl">最近生成 <span class="sub" id="galCount">0</span></div><div class="gal" id="galGrid"></div></section>
  </div>

  <div id="viewLora" class="hidden">
    <div class="msg" id="loraMsg"></div>
    <section class="card">
      <div class="lbl">磁盘与管理 <div style="display:flex;gap:6px;align-items:center"><span class="badge" id="diskBadge">可用空间 --</span><button class="btn-sm" id="loraRefreshBtn" type="button" style="min-height:30px;padding:0 10px;font-size:12px">刷新</button></div></div>
      <div style="font-size:12px;color:var(--mut)">下载的 .safetensors 自动保存到 models/loras/，无需终端。</div>
    </section>
    <section class="card hidden" id="loraTasksCard">
      <div class="lbl">下载进度 <span class="sub" id="taskCount">0</span></div>
      <div id="loraTasksList"></div>
    </section>
    <section class="card" id="loraUploadCard">
      <div class="lbl">📱 从手机上传 LoRA <span class="sub">≤ 4GB · 自动分片</span></div>
      <div style="font-size:12px;color:var(--mut);margin-bottom:8px">在手机浏览器下好 .safetensors 后点这里直接传，云端连不上外站也能轻松装 LoRA。</div>
      <div class="ref-row" style="margin-top:0">
        <label class="file-btn" style="flex:1;justify-content:center">📁 选择 .safetensors 文件<input type="file" id="loraFileInput" accept=".safetensors"></label>
      </div>
      <div id="loraUpPicked" style="font-size:12px;color:#cfd7ec;margin-top:7px;word-break:break-all" class="hidden"></div>
      <div class="field" style="margin-top:8px"><label>保存文件名（可选，建议英文如 moss_blender3d.safetensors）</label><input type="text" id="loraUpName" placeholder="留空自动使用原文件名"></div>
      <label class="chk-row"><input type="checkbox" id="loraUpPersist" checked>同时存入持久盘（重开实例不丢，空间不足自动改存临时目录）</label>
      <button class="btn-sm pri" id="loraUpBtn" type="button" style="width:100%;margin-top:10px;min-height:44px">开始上传到工作台</button>
      <div id="loraUpProgWrap" class="hidden" style="margin-top:9px">
        <div class="lbl" style="margin-bottom:2px;font-size:12px"><span id="loraUpProgTxt">准备上传...</span><span id="loraUpProgPct">0%</span></div>
        <div class="prog"><div class="prog-bar" id="loraUpProgBar"></div></div>
      </div>
    </section>
    <section class="card">
      <div class="lbl">直链下载 LoRA <span class="sub">HTTP / HTTPS（≤ 4GB）</span></div>
      <div class="field" style="margin-top:0"><label>下载链接</label><input type="url" id="dlUrl" placeholder="https://.../style.safetensors"></div>
      <div class="grid2" style="margin-top:8px">
        <div class="field" style="margin-top:0"><label>保存文件名（可选）</label><input type="text" id="dlFilename" placeholder="my_style.safetensors"></div>
        <div class="field" style="margin-top:0"><label>Token（可选，不保存）</label><input type="password" id="dlToken" placeholder="HF / Civitai Token"></div>
      </div>
      <button class="btn-sm pri" id="dlUrlBtn" type="button" style="width:100%;margin-top:10px;min-height:42px">开始直链下载</button>
    </section>
    <section class="card">
      <div class="lbl">ModelScope 仓库下载 <span class="sub">owner/repo</span></div>
      <div class="field" style="margin-top:0"><label>仓库地址</label><input type="text" id="msRepo" placeholder="owner/repo"></div>
      <div class="grid2" style="margin-top:8px">
        <div class="field" style="margin-top:0"><label>指定文件（可选）</label><input type="text" id="msFile" placeholder="xxx.safetensors"></div>
        <div class="field" style="margin-top:0"><label>保存名（可选）</label><input type="text" id="msSaveName" placeholder="留空自动命名"></div>
      </div>
      <button class="btn-sm pri" id="dlMsBtn" type="button" style="width:100%;margin-top:10px;min-height:42px">从 ModelScope 下载</button>
    </section>
    <section class="card">
      <div class="lbl">LoRA 广场搜索 <span class="sub">一键拉取</span></div>
      <div class="seg" style="margin-top:4px">
        <button type="button" id="srcCivitai" class="active">Civitai</button>
        <button type="button" id="srcMs">ModelScope</button>
      </div>
      <div class="search-row">
        <input type="text" id="searchQ" placeholder="搜索关键词，例如 anime / film / portrait">
        <button class="btn-sm pri" id="searchBtn" type="button" style="min-width:72px">搜索</button>
      </div>
      <div id="plazaResults" class="plaza-grid"></div>
      <div id="plazaEmpty" class="empty">输入关键词点击搜索探索 LoRA</div>
    </section>
    <section class="card">
      <div class="lbl">已安装 LoRA <span class="sub" id="installedCount">0</span></div>
      <div id="installedList"></div>
    </section>
  </div>

  <div id="viewTrain" class="hidden">
    <div class="msg" id="trMsg"></div>

    <section class="card">
      <div class="lbl">① 环境与任务 <button class="btn-sm" id="trRefreshBtn" type="button" style="min-height:30px;padding:0 10px;font-size:12px">刷新</button></div>
      <div class="badges" style="margin-top:2px">
        <span class="badge" id="trBdgRepo">Trainer --</span>
        <span class="badge" id="trBdgModel">模型 --</span>
        <span class="badge" id="trBdgDisk">硬盘 --</span>
        <span class="badge" id="trBdgQkv">QKV --</span>
      </div>
      <div class="tr-row">
        <select id="trJobSel"><option value="">-- 选择或新建数据集 --</option></select>
        <button class="btn-sm" id="trCleanBtn" type="button">清理缓存</button>
        <button class="btn-sm" id="trDelJobBtn" type="button">删除任务</button>
      </div>
      <div class="tr-row">
        <input type="text" id="trNewJobId" placeholder="新建任务名（字母/数字/_/-，如 my_style）" maxlength="40">
        <button class="btn-sm pri" id="trCreateJobBtn" type="button">新建</button>
      </div>
      <div class="tip soft" id="trJobInfoTip" style="margin-top:8px"></div>
    </section>

    <section class="card">
      <div class="lbl">② 传图与排序 <span class="sub" id="trImgCount">已上传 0 张</span></div>
      <div class="ref-row" style="margin-top:4px">
        <label class="file-btn">多选图片上传<input type="file" id="trImgInput" accept="image/png,image/jpeg,image/webp" multiple></label>
        <label class="file-btn">上传 .zip 压缩包<input type="file" id="trZipInput" accept=".zip,application/zip"></label>
      </div>
      <div style="font-size:12px;color:var(--mut);margin-top:6px">支持单次最多 300 张 PNG/JPG/WEBP；.zip 内同名 .txt 会自动导入标注。</div>
      <div id="trUpProgWrap" class="hidden" style="margin-top:8px">
        <div class="prog"><div class="prog-bar" id="trUpProgBar"></div></div>
        <div style="font-size:12px;color:var(--mut);margin-top:4px" id="trUpProgTxt">上传中 0%</div>
      </div>
    </section>

    <section class="card">
      <div class="lbl">③ 标注文案 <span class="sub" id="trCapCount">已标注 0/0</span></div>
      <div class="seg" style="margin-top:4px">
        <button type="button" id="trModeNl" class="active">自然语言</button>
        <button type="button" id="trModeTags">Tag 标签</button>
      </div>
      <div class="tr-row">
        <input type="text" id="trTrigger" placeholder="触发词（例如 sks_style）">
        <button class="btn-sm" id="trPrependBtn" type="button">加到开头</button>
        <button class="btn-sm" id="trFillEmptyBtn" type="button">批量填空白</button>
      </div>
      <button class="btn-sm pri" id="trSaveCapBtn" type="button" style="width:100%;margin-top:8px;min-height:40px">保存全部标注</button>
      <div id="trImgList" style="margin-top:6px"></div>
    </section>

    <section class="card">
      <div class="lbl">④ 参数与开训 <span class="mode-pill on" id="trRecPill">自动推荐</span></div>
      <div class="field" style="margin-top:4px">
        <label>输出 LoRA 名称（保存至 models/loras/）</label>
        <input type="text" id="trOutName" placeholder="例如 my_moss_style">
      </div>
      <label class="chk-row"><input type="checkbox" id="trOverwrite"> 允许覆盖同名 .safetensors 文件</label>
      <label class="chk-row"><input type="checkbox" id="trTunableOp"> ⚡ AMD 矩阵调优 (TunableOp，gfx1100 上首步可能极慢，默认关)</label>
      <div class="seg" style="margin-top:10px">
        <button type="button" id="trParamAuto" class="active">默认推荐</button>
        <button type="button" id="trParamManual">手动调参</button>
      </div>
      <div class="tr-rec-bar" id="trRecSummary">请先选择或创建数据集并上传图片</div>
      <div id="trManualWrap" class="hidden" style="margin-top:8px">
        <div class="grid2" style="margin-top:0">
          <div class="field" style="margin-top:0"><label>Steps 步数</label><input type="number" id="trSteps" min="1" max="10000" value="1200"></div>
          <div class="field" style="margin-top:0"><label>Warmup 预热</label><input type="number" id="trWarmup" min="0" max="1000" value="100"></div>
          <div class="field" style="margin-top:0"><label>Dim / Rank</label><input type="number" id="trDim" min="4" max="256" value="32"></div>
          <div class="field" style="margin-top:0"><label>Alpha</label><input type="number" id="trAlpha" min="1" max="256" value="32"></div>
          <div class="field" style="margin-top:0"><label>LR 学习率</label><input type="text" id="trLr" value="0.0001"></div>
          <div class="field" style="margin-top:0"><label>分辨率</label><select id="trRes"><option value="512">512</option><option value="768">768</option><option value="1024" selected>1024</option></select></div>
          <div class="field" style="margin-top:0"><label>Save Every</label><input type="number" id="trSaveEvery" min="1" max="10000" value="300"></div>
          <div class="field" style="margin-top:0"><label>算法</label><select id="trAlgo"><option value="lora">lora</option><option value="lokr">lokr</option><option value="loha">loha</option></select></div>
          <div class="field" style="margin-top:0"><label>SAVE_FUSED_QKV</label><select id="trFused"><option value="auto">auto（自动检测）</option><option value="true">true</option><option value="false">false</option></select></div>
          <div class="field" style="margin-top:0"><label>Caption Variants</label><input type="number" id="trCapVars" min="1" max="4" value="1"></div>
        </div>
        <label class="chk-row"><input type="checkbox" id="trFlip"> 启用水平翻转增强 (FLIP)</label>
      </div>

      <div class="tr-btn-row">
        <button class="gen-btn" id="trStartBtn" type="button" style="margin-bottom:0">🚀 开始训练</button>
        <button class="tr-stop-btn" id="trStopBtn" type="button" disabled>⏹ 停止</button>
      </div>

      <div id="trStatusWrap" style="margin-top:12px">
        <div class="lbl" style="margin-bottom:4px">训练进度 <span class="badge" id="trPhaseBdg">空闲</span></div>
        <div class="prog"><div class="prog-bar" id="trProgBar"></div></div>
        <div class="tr-stats">
          <div class="tr-stat"><div class="tr-stat-k">步数</div><div class="tr-stat-v" id="trStStep">0 / 0</div></div>
          <div class="tr-stat"><div class="tr-stat-k">Loss</div><div class="tr-stat-v" id="trStLoss">--</div></div>
          <div class="tr-stat"><div class="tr-stat-k">速度</div><div class="tr-stat-v" id="trStSpeed">--</div></div>
          <div class="tr-stat"><div class="tr-stat-k">剩余 ETA</div><div class="tr-stat-v" id="trStEta">--</div></div>
        </div>
        <div class="tr-svg-wrap">
          <div style="font-size:11px;color:var(--mut);margin-bottom:4px;display:flex;justify-content:space-between"><span>Loss 曲线</span><span id="trLossRange">暂无数据</span></div>
          <svg id="trLossSvg" viewBox="0 0 320 96" width="100%" height="96" style="display:block"></svg>
        </div>
        <div id="trDoneCard" class="tr-done hidden">
          <div style="font-weight:700;font-size:14px">✅ 训练完成并已自动导入 ComfyUI</div>
          <div id="trDoneInfo" style="font-size:12px;margin-top:4px;word-break:break-all"></div>
          <button class="btn-sm pri" id="trTryMossBtn" type="button" style="width:100%;margin-top:10px;min-height:42px;background:rgba(34,197,94,.22);border-color:rgba(34,197,94,.55);color:#ecfdf5">✨ 去 MOSS 生图试用</button>
        </div>
        <details style="margin-top:10px"><summary>查看训练日志</summary><pre class="tr-log" id="trLogBox">暂无日志</pre></details>
      </div>
    </section>
  </div>

  <div id="view3d">
    <div class="msg" id="m3dMsg"></div>
    <section class="card m3d-hero">
      <div class="lbl">🧊 3D 建模工坊 <span class="sub" id="m3dComfyVer">检测版本中...</span> <button class="btn-sm" id="m3dRefreshBtn" type="button" style="min-height:30px;padding:0 10px;font-size:12px">刷新状态</button></div>
      <div style="font-size:12px;color:#cfd7ec">48GB 满血管线：<b>Pixal3D / TRELLIS.2 建模</b> → <b>Direct3D-V3 1.1 几何精修</b> → <b>UltraTex 2K/4K 重绘贴图</b>，直出 <b>.glb</b>！</div>
      <div class="m3d-mode-tabs" id="m3dModeTabs">
        <button type="button" class="active" data-mode="gen">🏗️ 建模</button>
        <button type="button" data-mode="refine">💎 精修 · V3</button>
        <button type="button" data-mode="retex">🎨 重绘 · UltraTex</button>
      </div>
      <div class="badges" style="margin-top:8px">
        <span class="badge" id="m3dBdgD3d"><span class="dot" id="m3dDotD3d"></span><span id="m3dTxtD3d">Direct3D-V3 检测中</span></span>
        <span class="badge" id="m3dBdgUt"><span class="dot" id="m3dDotUt"></span><span id="m3dTxtUt">UltraTex 检测中</span></span>
        <span class="badge" id="m3dDiskBdg">可用 --</span>
      </div>
    </section>

    <div id="m3dPanelGen">
    <section class="card">
      <div class="lbl">选择建模引擎 <span class="sub">先出雏形或白模</span></div>
      <div class="m3d-eng-grid" id="m3dEngGrid" style="margin-top:4px">
        <button type="button" class="m3d-eng active" data-eng="pixal3d_mv">
          <span class="m3d-eng-t">👑 Pixal3D 多图</span>
          <span class="m3d-eng-s"><span class="dot" id="m3dDotP3dMv"></span><span id="m3dStP3dMv">检测中</span></span>
          <span class="m3d-eng-lic nc">非商用 · 角色首选</span>
        </button>
        <button type="button" class="m3d-eng" data-eng="pixal3d">
          <span class="m3d-eng-t">🎯 Pixal3D 单图</span>
          <span class="m3d-eng-s"><span class="dot" id="m3dDotP3d"></span><span id="m3dStP3d">检测中</span></span>
          <span class="m3d-eng-lic nc">非商用 · 像素对齐</span>
        </button>
        <button type="button" class="m3d-eng" data-eng="trellis2">
          <span class="m3d-eng-t">💎 TRELLIS.2</span>
          <span class="m3d-eng-s"><span class="dot" id="m3dDotTr2"></span><span id="m3dStTr2">检测中</span></span>
          <span class="m3d-eng-lic mit">MIT 可商用</span>
        </button>
        <button type="button" class="m3d-eng" data-eng="hy3d_mv">
          <span class="m3d-eng-t">🧩 Hy3D-2mv</span>
          <span class="m3d-eng-s"><span class="dot" id="m3dDotHy3d"></span><span id="m3dStHy3d">检测中</span></span>
          <span class="m3d-eng-lic">旧版兜底</span>
        </button>
      </div>
      <div class="badges">
        <span class="badge" id="m3dBdgShared"><span class="dot" id="m3dDotShared"></span><span id="m3dTxtShared">共享VAE/DINOv3 检测中</span></span>
        <span class="badge" id="m3dBdgBg"><span class="dot" id="m3dDotBg"></span><span id="m3dTxtBg">BiRefNet 抠图检测中</span></span>
        <span class="badge" id="m3dBdgPaint"><span class="dot" id="m3dDotPaint"></span><span id="m3dTxtPaint">Paint 重上色检测中</span></span>
      </div>
      <div class="tip soft show" id="m3dEngHint" style="margin-top:8px">👑 <b>Pixal3D 多视图</b>：上传前/侧/背/右视角或三视图长图，正背面一致性最强（学术/非商用许可，正式商用请切 <b>TRELLIS.2</b>）。</div>
      <div id="m3dDlWrap" class="hidden" style="margin-top:9px">
        <button class="btn-sm pri" id="m3dDlBtn" type="button" style="width:100%;min-height:44px">⬇️ 一键下载 Hunyuan3D-2mv 兜底模型 (4.93 GB)</button>
        <div id="m3dDlProgWrap" class="hidden" style="margin-top:7px">
          <div class="prog"><div class="prog-bar" id="m3dDlBar"></div></div>
          <div style="font-size:11px;color:var(--mut);margin-top:4px" id="m3dDlTxt">准备下载...</div>
        </div>
      </div>
    </section>

    <section class="card" id="m3dSheetCard">
      <div class="lbl">✂️ 懒人一键切图 <span class="sub">适合一整张白底三视图长图</span></div>
      <label class="file-btn" style="width:100%;justify-content:center;min-height:46px">📷 选一张三视图长图（自动切三瓣并补成白底正方形）<input type="file" id="m3dSheetInput" accept="image/*"></label>
      <div class="actions" style="margin-top:8px">
        <button class="btn-sm" id="m3dSwapLB" type="button" style="flex:1">🔄 交换 侧↔背</button>
        <button class="btn-sm" id="m3dSwapFB" type="button" style="flex:1">↔️ 交换 正↔背</button>
        <button class="btn-sm" id="m3dClearAll" type="button">清空</button>
      </div>
      <div class="tip soft show" style="margin-top:8px">💡 自动按左 / 中 / 右三等分切开并补成 <b>1024×1024</b> 正方形；顺序不对点「交换」即可～</div>
    </section>

    <section class="card">
      <div class="lbl"><span id="m3dSlotsTitle">多视角参考图</span> <span class="sub" id="m3dSlotSub">至少传「正面」</span></div>
      <div class="edit-grid" id="m3dGrid"></div>
      <label class="chk-row" id="m3dBgRow" style="margin-top:10px"><input type="checkbox" id="m3dBgRemove" checked> ✂️ 自动抠图去背景 (BiRefNet)</label>
      <div style="font-size:11px;color:var(--mut);margin:3px 0 0 26px" id="m3dBgHint">白底/杂乱背景建议开；若多视图侧面被单独放大导致比例失调，关掉它改用统一白底图即可～</div>
    </section>

    <section class="card" id="m3dQualityCard">
      <div class="lbl">建模质量 <span class="mode-pill on" id="m3dPresetBdg">精细建模 · 32³ / 1536 / 768</span></div>
      <div class="pills" id="m3dPresetPills" style="margin-top:0">
        <button class="pill" type="button" data-q="fast">⚡ 快速草稿</button>
        <button class="pill" type="button" data-q="std">💎 标准清晰</button>
        <button class="pill active" type="button" data-q="hq">🔥 精细建模</button>
        <button class="pill" type="button" data-q="ultra">👑 48GB 满血</button>
      </div>
      <div id="m3dTexModeWrap" style="margin-top:11px">
        <div class="lbl" style="margin-bottom:4px">材质与贴图模式 <span class="sub">二次元平涂推荐试 Paint</span></div>
        <div class="m3d-tex-seg" id="m3dTexSeg">
          <button type="button" class="active" data-tm="native">✨ 原生 PBR 贴图</button>
          <button type="button" data-tm="paint">🎨 Hy3D 重上色</button>
          <button type="button" data-tm="mesh">🧊 仅白模</button>
        </div>
        <div class="tip soft show" id="m3dTexHint" style="margin-top:7px">✨ <b>原生 PBR</b>：直接烘焙 Base Color / Metallic / Roughness / Normal / AO 全套贴图。</div>
        <label class="chk-row" id="m3dCleanPbrRow" style="margin-top:8px"><input type="checkbox" id="m3dCleanPbr"> ✨ 二次元净色贴图（不烘 AO 脏影、金属与法线，更快更干净）</label>
      </div>
      <div class="grid2" style="margin-top:10px" id="m3dOutCtrlRow">
        <div class="field" style="margin-top:0" id="m3dTexSizeWrap"><label>贴图分辨率</label><select id="m3dTexSize"><option value="1024">1024 (轻量)</option><option value="2048" selected>2048 (推荐·不缩放)</option><option value="4096">4096 (超清)</option></select></div>
        <div class="field" style="margin-top:0" id="m3dFacesWrap"><label>目标面数 (Decimate)</label><select id="m3dFaces"><option value="40000">40000 (游戏轻量)</option><option value="100000" selected>100000 (推荐精模)</option><option value="150000">150000 (二次元精模)</option><option value="200000">200000 (超高面)</option><option value="0">0 (不减面·较慢)</option></select></div>
      </div>
      <div id="m3dLegacyPaintWrap" class="hidden" style="margin-top:10px">
        <div class="accel-hd">
          <div>
            <div style="font-weight:700;font-size:14px">🎨 Hy3D-2.1 Paint 自动上色</div>
            <div style="font-size:12px;color:var(--mut)" id="m3dPaintHint">开启后直接输出带颜色的 .glb 模型</div>
          </div>
          <label class="switch"><input type="checkbox" id="m3dPaintToggle"><span class="slider"></span></label>
        </div>
      </div>
      <details style="margin-top:10px"><summary>高级参数</summary>
        <div id="m3dT3dAdv">
          <div class="grid2" style="margin-top:6px">
            <div class="field" style="margin-top:0"><label>结构分辨率 (Structure)</label><select id="m3dStructRes"><option value="32" selected>32 (稳妥·官方默认)</option><option value="64">64 (实验·部分版本 Upsample 有溢出风险)</option></select></div>
            <div class="field" style="margin-top:0"><label>上采样体素 (Upsample)</label><select id="m3dUpsampleRes"><option value="1024">1024 (快)</option><option value="1536" selected>1536 (官方高精)</option></select></div>
          </div>
          <div class="grid2" style="margin-top:6px">
            <div class="field" style="margin-top:0"><label>重构分辨率 (Remesh)</label><select id="m3dRemeshRes"><option value="384">384 (保留薄件快)</option><option value="512">512 (均衡)</option><option value="768" selected>768 (超精细)</option></select></div>
            <div class="field" style="margin-top:0"><label>多视图 FOV (°)</label><input type="number" id="m3dFov" min="10" max="90" step="1" value="20"></div>
          </div>
        </div>
        <div id="m3dHy3dAdv" class="hidden">
          <div class="grid2" style="margin-top:6px">
            <div class="field" style="margin-top:0"><label>采样步数 (4~60)</label><input type="number" id="m3dSteps" min="4" max="60" step="1" value="25"></div>
            <div class="field" style="margin-top:0"><label>几何精度 (Octree)</label><select id="m3dOctree"><option value="192">192 (草稿)</option><option value="256" selected>256 (标准)</option><option value="320">320 (精细)</option><option value="384">384 (稳妥高精)</option><option value="512">512 (拉满·较慢)</option></select></div>
          </div>
          <div class="field" style="margin-top:6px"><label>CFG (建议 5~7.5)</label><input type="number" id="m3dCfg" min="1" max="15" step="0.5" value="7.5"></div>
        </div>
        <div class="field" style="margin-top:6px"><label>Seed (-1 随机)</label><input type="number" id="m3dSeed" value="-1"></div>
      </details>
    </section>

    <button class="gen-btn" id="m3dGenBtn" type="button">👑 生成 Pixal3D 多视图 3D (.glb)</button>
    </div>

    <div id="m3dPanelRefine" class="hidden">
      <section class="card">
        <div class="lbl">💎 Direct3D-V3 1.1 几何精修 <span class="badge ok">MIT 可商用</span></div>
        <div class="tip soft show" id="m3dD3dHint">对已有粗模做 <b>512 → 1024 → 1536</b> 级联体素精修（雕刻脸部、刘海、裙边与衣褶）。<b>输出为无贴图白模</b>，精修后点「🎨 重绘」用 UltraTex 上色即可！</div>
        <div class="field"><label>① 选择要精修的模型（优先直接选已有 .glb，无需重新上传）</label>
          <div class="m3d-src-row">
            <select id="m3dRefSrcSel"><option value="">-- 请选择服务器已有 .glb --</option></select>
            <label class="file-btn" style="justify-content:center;min-height:40px">📂 或上传本地 .glb / .obj / .stl（≤32 MB）<input type="file" id="m3dRefFileInput" accept=".glb,.gltf,.obj,.stl"></label>
            <div class="m3d-src-meta" id="m3dRefSrcMeta">未选择本地文件（将使用上方下拉选中的模型）</div>
          </div>
        </div>
        <div class="lbl" style="margin-top:12px">② 参考图 <span class="sub">至少传「正面」· 建议用同角度白底图</span></div>
        <div class="m3d-pro-grid" id="m3dRefViewGrid"></div>
        <label class="chk-row" style="margin-top:9px"><input type="checkbox" id="m3dRefBgRemove" checked> ✂️ 自动抠图去背景 (BiRefNet v2)</label>
        <div class="grid2" style="margin-top:9px">
          <div class="field" style="margin-top:0"><label>精修最高精度</label>
            <select id="m3dRefStage">
              <option value="512">512 (快速测试)</option>
              <option value="1024">1024 (均衡清晰)</option>
              <option value="1536" selected>1536 (满血推荐·约35G显存)</option>
            </select>
          </div>
          <div class="field" style="margin-top:0"><label>目标面数 (Decimate)</label>
            <select id="m3dRefFaces">
              <option value="100000">100000 (游戏轻量)</option>
              <option value="200000" selected>200000 (二次元精模)</option>
              <option value="360000">360000 (官方高精)</option>
              <option value="0">0 (保留全部面)</option>
            </select>
          </div>
        </div>
        <details style="margin-top:9px"><summary>高级参数</summary>
          <div class="grid2" style="margin-top:6px">
            <div class="field" style="margin-top:0"><label>Remesh 分辨率</label><select id="m3dRefRemesh"><option value="256">256 (极快)</option><option value="384" selected>384 (官方默认)</option><option value="512">512 (更锐)</option><option value="768">768 (超精细·慢)</option></select></div>
            <div class="field" style="margin-top:0"><label>每阶段步数 (6~30)</label><input type="number" id="m3dRefSteps" min="6" max="30" value="15"></div>
          </div>
          <div class="grid2" style="margin-top:6px">
            <div class="field" style="margin-top:0"><label>CFG Override</label><input type="number" id="m3dRefCfg" min="1" max="10" step="0.5" value="4"></div>
            <div class="field" style="margin-top:0"><label>Seed (-1 随机)</label><input type="number" id="m3dRefSeed" value="2026"></div>
          </div>
        </details>
      </section>
      <button class="gen-btn" id="m3dRefRunBtn" type="button">💎 启动 Direct3D-V3 1.1 几何精修 (.glb)</button>
    </div>

    <div id="m3dPanelRetex" class="hidden">
      <section class="card">
        <div class="lbl">🎨 UltraTex 2K/4K 重绘贴图 <span class="badge warn">FLUX 非商用权重</span></div>
        <div class="tip soft show" id="m3dUtHint">基于 <b>FLUX.2 Klein 9B</b> 对已有模型做 6 视角世界法线重绘并烘焙 <b>2K / 4K</b> 贴图！二次元强烈推荐选<b>「纯色 Albedo」</b>（干净不脏、速度快一倍）。</div>
        <div class="field"><label>① 选择要重绘贴图的模型</label>
          <div class="m3d-src-row">
            <select id="m3dUtSrcSel"><option value="">-- 请选择服务器已有 .glb --</option></select>
            <label class="file-btn" style="justify-content:center;min-height:40px">📂 或上传本地 .glb / .obj / .stl（≤32 MB）<input type="file" id="m3dUtFileInput" accept=".glb,.gltf,.obj,.stl"></label>
            <div class="m3d-src-meta" id="m3dUtSrcMeta">未选择本地文件（将使用上方下拉选中的模型）</div>
          </div>
        </div>
        <div class="lbl" style="margin-top:12px">② 贴图参考图 <span class="sub">至少传「正面」· 补传侧/背面更准</span></div>
        <div class="m3d-pro-grid" id="m3dUtViewGrid"></div>
        <label class="chk-row" style="margin-top:9px"><input type="checkbox" id="m3dUtAutoUnwrap"> 🧵 自动重展 UV（Direct3D-V3 精修白模/无 UV 模型必勾）</label>
        <label class="chk-row" style="margin-top:5px"><input type="checkbox" id="m3dUtBgRemove" checked> ✂️ 自动抠图去背景 (BiRefNet)</label>
        <div class="grid2" style="margin-top:9px">
          <div class="field" style="margin-top:0"><label>贴图模式</label>
            <select id="m3dUtMode">
              <option value="albedo" selected>✨ 纯色 Albedo (二次元推荐)</option>
              <option value="pbr">💎 全套 PBR (Albedo + M/R)</option>
            </select>
          </div>
          <div class="field" style="margin-top:0"><label>烘焙贴图分辨率</label>
            <select id="m3dUtTexSize">
              <option value="2048">2048 (轻量快)</option>
              <option value="4096" selected>4096 (超清推荐)</option>
            </select>
          </div>
        </div>
        <div class="grid2" style="margin-top:6px">
          <div class="field" style="margin-top:0"><label>重绘视角数</label>
            <select id="m3dUtOrbit">
              <option value="6" selected>6 视角 (四面+顶底·推荐)</option>
              <option value="4">4 视角 (仅四面·更省显存)</option>
            </select>
          </div>
          <div class="field" style="margin-top:0"><label>渲染单视角分辨率</label>
            <select id="m3dUtRenderRes">
              <option value="768">768 (省显存稳妥)</option>
              <option value="1024" selected>1024 (官方默认推荐)</option>
            </select>
          </div>
        </div>
        <details style="margin-top:9px"><summary>高级参数</summary>
          <div class="grid2" style="margin-top:6px">
            <div class="field" style="margin-top:0"><label>Albedo 步数</label><input type="number" id="m3dUtStepsAlb" min="2" max="20" value="4"></div>
            <div class="field" style="margin-top:0"><label>M/R 步数</label><input type="number" id="m3dUtStepsMr" min="2" max="24" value="8"></div>
          </div>
          <div class="grid2" style="margin-top:6px">
            <div class="field" style="margin-top:0"><label>融合锐度 (blend)</label><input type="number" id="m3dUtBlend" min="0.5" max="16" step="0.5" value="4"></div>
            <div class="field" style="margin-top:0"><label>Seed (-1 随机)</label><input type="number" id="m3dUtSeed" value="1"></div>
          </div>
          <label class="chk-row" style="margin-top:7px"><input type="checkbox" id="m3dUtFillUnseen" checked> 填充视角盲区（fill_unseen）</label>
          <label class="chk-row" style="margin-top:5px"><input type="checkbox" id="m3dUtSparse"> 实验：启用 BlockSparse 加速（N卡专用，R卡慎开）</label>
        </details>
      </section>
      <button class="gen-btn" id="m3dUtRunBtn" type="button">🎨 启动 UltraTex 2K/4K 重绘贴图 (.glb)</button>
    </div>

    <section class="card hidden" id="m3dResCard">
      <div class="lbl"><span id="m3dResTitle">👁️ 3D 交互预览</span> <span class="badge ok" id="m3dResSize">--</span></div>
      <div id="m3dResName" style="font-size:13px;font-weight:600;word-break:break-all;margin-bottom:6px"></div>
      <div class="meta" id="m3dResMeta" style="margin-bottom:9px"></div>
      <div class="m3d-viewer-box" id="m3dViewerBox">
        <div class="m3d-viewer-fallback" id="m3dViewerFallback">
          <div id="m3dViewerMsg">点击任意模型的「预览」或生成完成后将在这里实时加载 3D 视图</div>
          <div class="actions" style="justify-content:center;margin-top:4px">
            <a class="btn-sm" href="https://3dviewer.net" target="_blank" rel="noopener">🌐 打开 3dviewer.net</a>
            <a class="btn-sm" href="https://modelviewer.dev/editor/" target="_blank" rel="noopener">🧰 打开 modelviewer.dev</a>
          </div>
        </div>
      </div>
      <div class="m3d-tex-seg" id="m3dViewModeSeg" style="margin:0 0 8px">
        <button type="button" class="active" data-vm="pbr">💡 PBR 光照</button>
        <button type="button" data-vm="unlit">☀️ Unlit 纯色</button>
        <button type="button" data-vm="clay">🗿 白模检视</button>
      </div>
      <div class="m3d-handoff">
        <button class="btn-sm" id="m3dSendRefineBtn" type="button">💎 拿去 V3 精修</button>
        <button class="btn-sm" id="m3dSendRetexBtn" type="button">🎨 拿去 UltraTex 重绘</button>
      </div>
      <div class="m3d-viewer-ctrl">
        <button class="btn-sm" id="m3dAutoRotBtn" type="button">🔄 自动旋转: 开</button>
        <button class="btn-sm" id="m3dResetCamBtn" type="button">↺ 重置视角</button>
        <a class="btn-sm" href="https://3dviewer.net" target="_blank" rel="noopener">🌐 3dviewer.net</a>
        <a class="btn-sm pri" id="m3dResDl" download style="flex:1;min-height:38px">⬇️ 下载 .glb</a>
      </div>
      <div class="tip soft show" style="margin-top:4px">
        👆 单指拖拽旋转，双指捏合缩放；下载的 <code>.glb</code> 可直接拖进 <b>Godot / Blender</b>（人形角色可去 <b>mixamo.com</b> 一键绑骨）。
      </div>
    </section>

    <section class="card">
      <div class="lbl">最近生成的 3D 模型 <span class="sub" id="m3dListCount">0</span></div>
      <div id="m3dListBox"><div class="empty">还没有 3D 模型，传图开始建模吧～</div></div>
    </section>
  </div>
</div>

<div class="modal" id="modal">
  <img id="modalImg" alt="放大预览">
  <div class="actions"><button type="button" class="btn-sm pri" id="modalReuse">🔁 用这张图生图</button><a class="btn-sm" id="modalOpen" target="_blank" rel="noopener">查看原图</a><button type="button" class="btn-sm" id="modalClose">关闭</button></div>
</div>

<script>
const $ = id => document.getElementById(id);
const DEFAULT_NEG_SDXL = "lowres, bad anatomy, bad hands, text, error, missing fingers, extra digit, fewer digits, cropped, worst quality, low quality, jpeg artifacts, signature, watermark, blurry";
const PROMPT_PH_DEFAULT = "描述你想生成的画面...";
const PROMPT_PH_SDXL = "masterpiece, best quality, amazing quality, very aesthetic, absurdres, 1girl, ...";
const PROMPT_PH_ZIMG = "支持中文大白话直出，例如：黄昏的海边，一个银发少女站在栈桥上回眸微笑，电影感暖光，细节丰富...";
const PROMPT_PH_KREA2 = "建议英文自然语言，画风可加 Style: 前缀，例如：Style: cinematic anime illustration. A young woman standing in a sunlit cafe...";
const NEG_PH_DEFAULT = "不希望出现的元素...";
const DEF = {
  anima: { steps: 10, cfg: 1.0, sampler: "euler", scheduler: "simple", clip_type: "stable_diffusion" },
  moss: { steps: 25, cfg: 2.5, sampler: "er_sde", scheduler: "simple", clip_type: "moss_image" },
  qwen21: { steps: 25, cfg: 1.0, sampler: "euler", scheduler: "simple", clip_type: "qwen_image" },
  sdxl: { steps: 28, cfg: 5.5, sampler: "euler_ancestral", scheduler: "karras", clip_type: "sdxl" },
  zimage: { steps: 8, cfg: 1.0, sampler: "res_multistep", scheduler: "simple", clip_type: "lumina2" },
  krea2: { steps: 8, cfg: 1.0, sampler: "euler", scheduler: "simple", clip_type: "krea2" }
};
const KREA2_PRESETS = {
  turbo: { steps: 8, cfg: 1.0, sampler: "euler", scheduler: "simple", clip_type: "krea2" },
  raw: { steps: 52, cfg: 3.5, sampler: "euler", scheduler: "simple", clip_type: "krea2" }
};
const MOSS_EDIT_PRESET = { steps: 30, cfg: 4.0, sampler: "euler", scheduler: "normal", clip_type: "moss_image" };
const MOSS_EDIT_FAST_PRESET = { steps: 8, cfg: 1.0, sampler: "euler", scheduler: "simple", clip_type: "moss_image" };
const MOSS_EDIT_LABELS = ["图1 主图", "图2 衣服/参考", "图3 参考", "图4 参考"];
const state = {
  model: "anima", width: 1024, height: 1024, models: null, accelMode: "8step", krea2Variant: "turbo",
  saved: {
    anima: { ...DEF.anima, negative: "" },
    moss: { ...DEF.moss, negative: "" },
    qwen21: { ...DEF.qwen21, negative: "" },
    sdxl: { ...DEF.sdxl, negative: DEFAULT_NEG_SDXL, checkpoint: "" },
    zimage: { ...DEF.zimage, negative: "" },
    krea2: { ...DEF.krea2, negative: "" }
  },
  savedKrea2: {
    turbo: { ...KREA2_PRESETS.turbo, negative: "" },
    raw: { ...KREA2_PRESETS.raw, negative: "" }
  },
  refB64: null, refOutput: null, mossEditRefs: [null, null, null, null], mossEditFast: false, mossEditDlTimer: null, lastFile: null, modalFile: null, timer: null,
  m3dViews: { front: null, left: null, back: null, right: null }, m3dEngine: "pixal3d_mv", m3dTexMode: "native", m3dQuality: "hq", m3dHy3dQuality: "std",
  m3dStack: null, m3dAutoRot: true, m3dViewMode: "pbr", m3dCurrentBaseUrl: "", m3dCurrentName: "", m3dViewerLocal: false, m3dViewerPromise: null, m3dPreviewSeq: 0, m3dLastGridEng: "", m3dCurrentUrl: "", m3dDlTimer: null, m3dTimer: null,
  m3dMode: "gen", m3dBusy: false, m3dFiles: [], m3dRefViews: { front: null, left: null, back: null, right: null, top: null }, m3dUtViews: { front: null, right: null, back: null, left: null, top: null }, m3dRefUpload: null, m3dUtUpload: null,
  loraSource: "civitai", loraPollTimer: null, delConfirm: null, delTimer: null,
  trJobId: "", trImages: [], trCaptionMode: "nl", trParamMode: "auto", trRecommended: null,
  trPollTimer: null, trDelJobConfirm: false, trDelJobTimer: null, trLastExported: "",
  defaultView: /*__DEFAULT_VIEW__*/"3d",
  authEnabled: /*__AUTH_ENABLED__*/false
};
const fmt = v => Number(v).toFixed(2);
const fmtSize = b => {
  const n = Number(b) || 0;
  if (n >= 1024 ** 3) return (n / 1024 ** 3).toFixed(2) + " GB";
  if (n >= 1024 ** 2) return (n / 1024 ** 2).toFixed(1) + " MB";
  if (n >= 1024) return (n / 1024).toFixed(0) + " KB";
  return n + " B";
};
const showMsg = (txt, kind = "err") => { const el = $("msgBox"); el.className = txt ? "msg " + kind : "msg"; el.textContent = txt; };
const showLoraMsg = (txt, kind = "err") => { const el = $("loraMsg"); el.className = txt ? "msg " + kind : "msg"; el.textContent = txt; };
async function apiFetch(url, opts) {
  const resp = await fetch(url, opts);
  if (resp.status === 401 && state.authEnabled) { location.replace("/"); throw new Error("请先登录"); }
  return resp;
}
const isMossEditOn = () => state.model === "moss" && $("mossEditToggle").checked;
const isMossAccelOn = () => state.model === "moss" && $("accelToggle").checked && !isMossEditOn();
const isQwenAccelOn = () => state.model === "qwen21" && $("qwenAccelToggle").checked;
const isAccelOn = () => isMossAccelOn() || isQwenAccelOn();
const accelSteps = m => m === "4step" ? 4 : 8;
function fallbackSteps() {
  if (isMossAccelOn()) return accelSteps(state.accelMode);
  if (isQwenAccelOn()) return 8;
  return state.saved[state.model].steps || DEF[state.model].steps;
}
function safeSteps(commit = false) {
  const n = parseInt($("steps").value, 10);
  const v = Number.isFinite(n) && n >= 1 ? Math.min(100, n) : fallbackSteps();
  if (commit) $("steps").value = v;
  return v;
}
function safeCfg(commit = false) {
  const c = parseFloat($("cfg").value);
  const v = Number.isFinite(c) && c >= 0 ? Math.min(20, c) : (isAccelOn() ? 1.0 : DEF[state.model].cfg);
  if (commit) $("cfg").value = v;
  return v;
}
function saveCurrentManual() {
  if (isAccelOn()) {
    if (state.saved[state.model]) state.saved[state.model].negative = $("negPrompt").value;
    return;
  }
  const next = {
    steps: safeSteps(false), cfg: safeCfg(false),
    sampler: $("sampler").value || DEF[state.model].sampler,
    scheduler: $("scheduler").value || DEF[state.model].scheduler,
    clip_type: $("clipType").value || DEF[state.model].clip_type,
    negative: $("negPrompt").value
  };
  if (state.model === "sdxl") next.checkpoint = $("sdxlCkpt").value || "";
  state.saved[state.model] = next;
  if (state.model === "krea2") state.savedKrea2[state.krea2Variant] = { ...next };
}
function setKrea2Variant(v) {
  const nextVar = v === "raw" ? "raw" : "turbo";
  if (state.model === "krea2") saveCurrentManual();
  state.krea2Variant = nextVar;
  $("kreaTurboBtn").classList.toggle("active", nextVar === "turbo");
  $("kreaRawBtn").classList.toggle("active", nextVar === "raw");
  if (state.model === "krea2") {
    const p = state.savedKrea2[nextVar] || KREA2_PRESETS[nextVar];
    $("negPrompt").value = typeof p.negative === "string" ? p.negative : "";
    applyParams(p);
  } else {
    syncUI();
  }
}
function syncUI() {
  const steps = safeSteps(false), cfg = safeCfg(false), editOn = isMossEditOn(), mossOn = isMossAccelOn(), qwenOn = isQwenAccelOn(), accelOn = mossOn || qwenOn;
  const isOne = Math.abs(cfg - 1.0) < 0.001;
  $("cfgTip").classList.toggle("show", isOne);
  $("negPrompt").classList.toggle("dimmed", isOne || accelOn);
  $("negSub").textContent = accelOn ? "加速模式 CFG=1 已弱化" : (isOne ? "CFG=1 不生效" : "Negative");
  document.querySelectorAll("#stepPills .pill").forEach(b => b.classList.toggle("active", Number(b.dataset.s) === steps));
  const badge = $("paramBadge");
  badge.classList.toggle("on", accelOn || editOn);
  const modeTxt = editOn ? (state.mossEditFast ? "改图 · 8步极速" : "改图 · 30步精修") : (mossOn ? ("加速 " + (state.accelMode === "4step" ? "4步" : "8步")) : (qwenOn ? "加速 8步 Turbo" : (state.model === "krea2" ? (state.krea2Variant === "raw" ? "RAW 精修" : "Turbo 速成") : "标准模式")));
  badge.textContent = modeTxt + " · " + steps + "步 · CFG " + cfg;
  $("kreaTurboBtn").classList.toggle("active", state.krea2Variant === "turbo");
  $("kreaRawBtn").classList.toggle("active", state.krea2Variant === "raw");
  $("krea2VarSub").textContent = state.krea2Variant === "raw" ? "当前：RAW 精修" : "当前：Turbo 速成";
  $("krea2VarHint").classList.toggle("show", state.model === "krea2");
  $("accelControls").classList.toggle("accel-off", !mossOn);
  $("accelHint").textContent = editOn ? (state.mossEditFast ? "已由改图「8步极速」自动调用 DMD" : "改图精修模式下已暂停加速 LoRA") : (mossOn ? "已启用 · 自动设 CFG=1.0 / Euler" : "（开启上方开关后生效）");
  $("accelCtrlSub").textContent = mossOn ? "已生效" : "未启用";
  $("mossEditControls").classList.toggle("accel-off", !editOn);
  $("mossEditQualityBtn").classList.toggle("active", !state.mossEditFast);
  $("mossEditFastBtn").classList.toggle("active", !!state.mossEditFast);
  const editTip = $("mossEditTip");
  if (editTip) {
    editTip.innerHTML = state.mossEditFast
      ? "⚡ 当前为 <b>8步极速草稿 / CFG 1.0</b>（叠加 DMD 0.85）：换风格/调色/小改动几秒出图！大换背景或定稿建议切回 <b>30步精修</b>～"
      : "💡 小技巧：在提示词框里<b>只写要改什么</b>（比如“把衣服换成白色衬衫，保持脸和姿势不变”）。当前为 <b>30步精修 / CFG 4.0</b>，适合定稿和大换背景～";
  }
  $("mossEditHint").textContent = editOn ? (state.mossEditFast ? "已开启 · 8步极速草稿（秒出图试效果）" : "已开启 · 30步精修（定稿更稳）") : "支持 1～4 张参考图 · 换装 / 改表情 / 换背景";
  $("img2imgCard").classList.toggle("hidden", editOn);
  $("qwenAccelControls").classList.toggle("accel-off", !qwenOn);
  $("qwenAccelHint").textContent = qwenOn ? "已启用 · 自动设 CFG=1.0 / Euler" : "（开启上方开关后生效）";
  $("qwenAccelCtrlSub").textContent = qwenOn ? "已生效" : "未启用";
  $("qwenDimTip").classList.toggle("show", state.model === "qwen21");
  $("hrTip").classList.toggle("show", mossOn && state.accelMode === "4step" && state.width * state.height > 1024 * 1024);
  const isQwenRef = state.model === "qwen21" && !!(state.refB64 || state.refOutput);
  $("denoiseSub").textContent = isQwenRef ? "Qwen 编辑自动 denoise=1.0" : "";
  $("denoise").classList.toggle("dimmed", isQwenRef);
  $("clipType").disabled = (state.model === "sdxl");
  $("prompt").placeholder = editOn ? "只写要改什么：例如「把图1衣服换成图2里的裙子，保持脸、姿势和背景不变」..." : (state.model === "sdxl" ? PROMPT_PH_SDXL : (state.model === "zimage" ? PROMPT_PH_ZIMG : (state.model === "krea2" ? PROMPT_PH_KREA2 : PROMPT_PH_DEFAULT)));
  $("negPrompt").placeholder = editOn ? "例如：模糊, 水印, 崩坏, 多余饰品, worst quality, bad anatomy" : (state.model === "sdxl" ? DEFAULT_NEG_SDXL : NEG_PH_DEFAULT);
  $("genBtn").textContent = editOn ? (state.mossEditFast ? "⚡ 8步极速改图" : "✨ 开始参考图改图") : "生成图像";
}
function applyParams(p) {
  $("steps").value = Number.isFinite(Number(p.steps)) && Number(p.steps) >= 1 ? Math.round(Number(p.steps)) : DEF[state.model].steps;
  $("cfg").value = Number.isFinite(Number(p.cfg)) && Number(p.cfg) >= 0 ? Number(p.cfg) : DEF[state.model].cfg;
  $("sampler").value = p.sampler || DEF[state.model].sampler;
  $("scheduler").value = p.scheduler || DEF[state.model].scheduler;
  if (p.clip_type) $("clipType").value = p.clip_type;
  syncUI();
}
function applyAccelToggle(on) {
  if (on) {
    if ($("mossEditToggle").checked) $("mossEditToggle").checked = false;
    state.saved.moss = { steps: safeSteps(false), cfg: safeCfg(false), sampler: $("sampler").value || DEF.moss.sampler, scheduler: $("scheduler").value || DEF.moss.scheduler, clip_type: $("clipType").value || DEF.moss.clip_type, negative: $("negPrompt").value };
    applyParams({ steps: accelSteps(state.accelMode), cfg: 1.0, sampler: "euler", scheduler: "simple", clip_type: state.saved.moss.clip_type });
  } else {
    applyParams(state.saved.moss || DEF.moss);
  }
}
function applyMossEditToggle(on) {
  if (on) {
    if ($("accelToggle").checked) $("accelToggle").checked = false;
    state.saved.moss = { steps: safeSteps(false), cfg: safeCfg(false), sampler: $("sampler").value || DEF.moss.sampler, scheduler: $("scheduler").value || DEF.moss.scheduler, clip_type: $("clipType").value || DEF.moss.clip_type, negative: $("negPrompt").value };
    applyParams(state.mossEditFast ? MOSS_EDIT_FAST_PRESET : MOSS_EDIT_PRESET);
  } else {
    applyParams(state.saved.moss || DEF.moss);
  }
}
function setMossEditFast(fast) {
  state.mossEditFast = !!fast;
  if (isMossEditOn()) {
    applyParams(state.mossEditFast ? MOSS_EDIT_FAST_PRESET : MOSS_EDIT_PRESET);
  } else {
    syncUI();
  }
}
function compressEditImage(file) {
  return new Promise((resolve, reject) => {
    const rd = new FileReader();
    rd.onerror = () => reject(new Error("读取图片失败"));
    rd.onload = () => {
      const dataUrl = rd.result;
      const img = new Image();
      img.onerror = () => resolve(dataUrl);
      img.onload = () => {
        const maxEdge = 1440;
        const w = img.naturalWidth || img.width, h = img.naturalHeight || img.height;
        if (!w || !h || (Math.max(w, h) <= maxEdge && file.size <= 1.8 * 1024 * 1024)) {
          resolve(dataUrl);
          return;
        }
        const scale = Math.min(1, maxEdge / Math.max(w, h));
        const cw = Math.max(16, Math.round(w * scale)), ch = Math.max(16, Math.round(h * scale));
        const cv = document.createElement("canvas");
        cv.width = cw; cv.height = ch;
        const ctx = cv.getContext("2d");
        ctx.drawImage(img, 0, 0, cw, ch);
        try { resolve(cv.toDataURL("image/jpeg", 0.92)); }
        catch (e) { resolve(dataUrl); }
      };
      img.src = dataUrl;
    };
    rd.readAsDataURL(file);
  });
}
function renderMossEditGrid() {
  const grid = $("mossEditGrid"); if (!grid) return;
  grid.innerHTML = "";
  let cnt = 0;
  for (let i = 0; i < 4; i++) {
    const item = state.mossEditRefs[i];
    if (item) cnt += 1;
    const slot = document.createElement("div");
    slot.className = "edit-slot" + (item ? " filled" : "");
    const tag = document.createElement("span");
    tag.className = "edit-tag";
    tag.textContent = MOSS_EDIT_LABELS[i];
    slot.appendChild(tag);
    if (item) {
      const im = document.createElement("img");
      im.src = item.previewUrl; im.alt = MOSS_EDIT_LABELS[i];
      slot.appendChild(im);
      const del = document.createElement("button");
      del.type = "button"; del.className = "edit-del"; del.textContent = "×";
      del.onclick = ev => {
        ev.preventDefault(); ev.stopPropagation();
        state.mossEditRefs[i] = null;
        renderMossEditGrid();
      };
      slot.appendChild(del);
    } else {
      const plus = document.createElement("span");
      plus.className = "edit-plus"; plus.textContent = "+";
      const hint = document.createElement("span");
      hint.textContent = i === 0 ? "点此上传" : "可选";
      hint.style.marginTop = "2px";
      slot.appendChild(plus);
      slot.appendChild(hint);
    }
    const inp = document.createElement("input");
    inp.type = "file"; inp.accept = "image/*";
    inp.onchange = async ev => {
      const f = ev.target.files && ev.target.files[0]; if (!f) return;
      try {
        const b64 = await compressEditImage(f);
        state.mossEditRefs[i] = { b64, outputFile: null, previewUrl: b64, name: f.name };
        renderMossEditGrid();
      } catch (err) {
        showMsg("图片读取失败：" + err.message, "err");
      }
    };
    slot.appendChild(inp);
    grid.appendChild(slot);
  }
  const cntEl = $("mossEditCount");
  if (cntEl) cntEl.textContent = cnt + " / 4 张";
}
function applyQwenAccelToggle(on) {
  if (on) {
    const curSteps = safeSteps(false);
    state.saved.qwen21 = { steps: curSteps, cfg: safeCfg(false), sampler: $("sampler").value || DEF.qwen21.sampler, scheduler: $("scheduler").value || DEF.qwen21.scheduler, clip_type: $("clipType").value || DEF.qwen21.clip_type, negative: $("negPrompt").value };
    const nextSteps = (curSteps >= 4 && curSteps <= 12) ? curSteps : 8;
    applyParams({ steps: nextSteps, cfg: 1.0, sampler: "euler", scheduler: "simple", clip_type: state.saved.qwen21.clip_type });
  } else {
    applyParams(state.saved.qwen21 || DEF.qwen21);
  }
}
function switchView(v) {
  const isGen = v === "gen", is3d = v === "3d", isLora = v === "lora", isTrain = v === "train";
  $("vbtnGen").classList.toggle("active", isGen);
  $("vbtn3d").classList.toggle("active", is3d);
  $("vbtnLora").classList.toggle("active", isLora);
  $("vbtnTrain").classList.toggle("active", isTrain);
  $("viewGen").classList.toggle("hidden", !isGen);
  $("view3d").classList.toggle("hidden", !is3d);
  $("viewLora").classList.toggle("hidden", !isLora);
  $("viewTrain").classList.toggle("hidden", !isTrain);
  if (is3d) load3dList(); else stop3dDlPoll();
  if (isLora) loadLoras(); else stopLoraPoll();
  if (isTrain) { loadTrainInfo(); pollTrainStatus(); } else stopTrainPoll();
}
function switchModel(m) {
  if (m === state.model) return;
  saveCurrentManual();
  state.model = m;
  $("tabAnima").classList.toggle("active", m === "anima");
  $("tabMoss").classList.toggle("active", m === "moss");
  $("tabQwen").classList.toggle("active", m === "qwen21");
  $("tabSdxl").classList.toggle("active", m === "sdxl");
  $("tabZimg").classList.toggle("active", m === "zimage");
  $("tabKrea2").classList.toggle("active", m === "krea2");
  $("accelCard").classList.toggle("hidden", m !== "moss");
  $("mossEditCard").classList.toggle("hidden", m !== "moss");
  $("mossLoraCard").classList.toggle("hidden", m !== "moss");
  $("qwenAccelCard").classList.toggle("hidden", m !== "qwen21");
  $("sdxlCkptCard").classList.toggle("hidden", m !== "sdxl");
  $("krea2VariantCard").classList.toggle("hidden", m !== "krea2");
  const savedM = m === "krea2" ? (state.savedKrea2[state.krea2Variant] || KREA2_PRESETS[state.krea2Variant]) : (state.saved[m] || {});
  $("negPrompt").value = typeof savedM.negative === "string" ? savedM.negative : (m === "sdxl" ? DEFAULT_NEG_SDXL : "");
  if (m === "sdxl" && savedM.checkpoint) {
    const sel = $("sdxlCkpt");
    if (Array.from(sel.options).some(o => o.value === savedM.checkpoint)) sel.value = savedM.checkpoint;
  }
  if (m === "moss" && $("mossEditToggle").checked) {
    applyParams(state.mossEditFast ? MOSS_EDIT_FAST_PRESET : MOSS_EDIT_PRESET);
  } else if (m === "moss" && $("accelToggle").checked) {
    applyParams({ steps: accelSteps(state.accelMode), cfg: 1.0, sampler: "euler", scheduler: "simple", clip_type: (state.saved.moss && state.saved.moss.clip_type) || DEF.moss.clip_type });
  } else if (m === "qwen21" && $("qwenAccelToggle").checked) {
    const s = (state.saved.qwen21 && state.saved.qwen21.steps) || 8;
    applyParams({ steps: (s >= 4 && s <= 12) ? s : 8, cfg: 1.0, sampler: "euler", scheduler: "simple", clip_type: (state.saved.qwen21 && state.saved.qwen21.clip_type) || DEF.qwen21.clip_type });
  } else if (m === "krea2") {
    applyParams(state.savedKrea2[state.krea2Variant] || KREA2_PRESETS[state.krea2Variant]);
  } else {
    applyParams(state.saved[m] || DEF[m]);
  }
}
function setRefOutput(filename, url) {
  if (isMossEditOn()) {
    state.mossEditRefs[0] = { b64: null, outputFile: filename, previewUrl: url, name: filename };
    renderMossEditGrid();
    syncUI();
    $("mossEditCard").scrollIntoView({ behavior: "smooth", block: "center" });
    return;
  }
  state.refB64 = null; state.refOutput = filename; $("refFile").value = ""; $("refPrev").src = url; $("refPrev").style.display = "block";
  $("refClear").classList.remove("hidden"); $("denoiseWrap").classList.remove("hidden"); $("refName").textContent = "已选：" + filename;
  syncUI();
  $("img2imgCard").scrollIntoView({ behavior: "smooth", block: "center" });
}
function clearRef() {
  state.refB64 = null; state.refOutput = null; $("refFile").value = ""; $("refPrev").style.display = "none";
  $("refClear").classList.add("hidden"); $("denoiseWrap").classList.add("hidden"); $("refName").textContent = "未选择（文生图）";
  syncUI();
}
function populateExtraLoras(list) {
  const items = list || [];
  for (const [id, emptyTxt] of [["extraLora", "不使用"], ["mossCustomLora", "不挂载"]]) {
    const sel = $(id); if (!sel) continue;
    const cur = sel.value;
    sel.innerHTML = "";
    const opt0 = document.createElement("option"); opt0.value = ""; opt0.textContent = emptyTxt; sel.appendChild(opt0);
    items.forEach(f => { const o = document.createElement("option"); o.value = f; o.textContent = f; sel.appendChild(o); });
    if (cur && items.includes(cur)) sel.value = cur;
  }
}
function populateSdxlCheckpoints(sdxlInfo) {
  const sel = $("sdxlCkpt"); if (!sel) return;
  const ckpts = (sdxlInfo && Array.isArray(sdxlInfo.checkpoints)) ? sdxlInfo.checkpoints : [];
  const prev = (state.saved.sdxl && state.saved.sdxl.checkpoint) || sel.value || "";
  sel.innerHTML = "";
  if (ckpts.length === 0) {
    const opt = document.createElement("option"); opt.value = ""; opt.textContent = "未找到底模"; sel.appendChild(opt);
    sel.disabled = true;
    $("sdxlCkptHint").classList.add("show");
    $("sdxlCkptSub").textContent = "未安装";
    return;
  }
  sel.disabled = false;
  $("sdxlCkptHint").classList.remove("show");
  $("sdxlCkptSub").textContent = "CLIP Skip -2 · " + ckpts.length + " 个";
  ckpts.forEach(c => { const o = document.createElement("option"); o.value = c; o.textContent = c; sel.appendChild(o); });
  if (prev && ckpts.includes(prev)) sel.value = prev;
  else if (sdxlInfo && sdxlInfo.checkpoint && ckpts.includes(sdxlInfo.checkpoint)) sel.value = sdxlInfo.checkpoint;
  else sel.value = ckpts[0];
  state.saved.sdxl.checkpoint = sel.value;
}
async function loadModels() {
  try {
    const d = await (await apiFetch("/models")).json();
    state.models = d;
    $("connDot").classList.toggle("ok", !!d.comfy_ok);
    $("connTxt").textContent = d.comfy_ok ? "ComfyUI 在线" : "ComfyUI 离线";
    for (const [k, dot, st] of [["anima", "dotAnima", "stAnima"], ["moss", "dotMoss", "stMoss"], ["qwen21", "dotQwen", "stQwen"], ["sdxl", "dotSdxl", "stSdxl"], ["zimage", "dotZimg", "stZimg"], ["krea2", "dotKrea2", "stKrea2"]]) {
      const ok = !!(d[k] && d[k].ready);
      $(dot).classList.toggle("ok", ok);
      $(st).textContent = ok ? "已就绪" : "未安装";
    }
    const a8 = d.moss_accel && d.moss_accel["8step"], a4 = d.moss_accel && d.moss_accel["4step"];
    $("dot8").classList.toggle("ok", !!(a8 && a8.ready)); $("bdg8").classList.toggle("ok", !!(a8 && a8.ready));
    $("dot4").classList.toggle("ok", !!(a4 && a4.ready)); $("bdg4").classList.toggle("ok", !!(a4 && a4.ready));
    $("mode8Btn").disabled = !(a8 && a8.ready); $("mode4Btn").disabled = !(a4 && a4.ready);
    if (a4 && a4.ready && !(a8 && a8.ready)) state.accelMode = "4step";
    $("mode8Btn").classList.toggle("active", state.accelMode === "8step");
    $("mode4Btn").classList.toggle("active", state.accelMode === "4step");
    const q8 = d.qwen_accel && d.qwen_accel["8step"];
    $("qwenDot8").classList.toggle("ok", !!(q8 && q8.ready));
    $("qwenBdg8").classList.toggle("ok", !!(q8 && q8.ready));
    const me = d.moss_edit || {};
    const meLoraOk = !!me.ready;
    $("mossEditDotLora").classList.toggle("ok", meLoraOk);
    $("mossEditBdgLora").classList.toggle("ok", meLoraOk);
    $("mossEditTxtLora").textContent = meLoraOk ? "改图插件已就绪" : "改图插件未下载 (297MB)";
    $("mossEditDlWrap").classList.toggle("hidden", meLoraOk);
    const meNodeOk = me.node_ok === true;
    $("mossEditDotNode").classList.toggle("ok", meNodeOk);
    $("mossEditBdgNode").classList.toggle("ok", meNodeOk);
    $("mossEditBdgNode").classList.toggle("warn", me.node_ok === false);
    $("mossEditTxtNode").textContent = meNodeOk ? "改图节点已就绪" : (me.node_ok === false ? "需更新 ComfyUI ≥0.43" : "ComfyUI 离线");
    const dmd8Ok = !!(a8 && a8.ready);
    $("mossEditFastBtn").disabled = !dmd8Ok;
    if (!dmd8Ok && state.mossEditFast) state.mossEditFast = false;
    const kv = (d.krea2 && d.krea2.variants) || {};
    const ktOk = !!kv.turbo, krOk = !!kv.raw;
    $("kreaDotTurbo").classList.toggle("ok", ktOk); $("kreaBdgTurbo").classList.toggle("ok", ktOk);
    $("kreaDotRaw").classList.toggle("ok", krOk); $("kreaBdgRaw").classList.toggle("ok", krOk);
    $("kreaTurboBtn").disabled = !ktOk;
    $("kreaRawBtn").disabled = !krOk;
    if (krOk && !ktOk) state.krea2Variant = "raw";
    else if (ktOk && !krOk) state.krea2Variant = "turbo";
    $("kreaTurboBtn").classList.toggle("active", state.krea2Variant === "turbo");
    $("kreaRawBtn").classList.toggle("active", state.krea2Variant === "raw");
    populateExtraLoras(d.loras || []);
    populateSdxlCheckpoints(d.sdxl || null);
    syncUI();
  } catch (e) {
    $("connDot").classList.remove("ok");
    $("connTxt").textContent = "服务异常";
  }
}
async function loadGallery() {
  try {
    const list = await (await apiFetch("/gallery")).json();
    $("galCount").textContent = list.length + " 张";
    const g = $("galGrid"); g.innerHTML = "";
    list.forEach(it => {
      const img = document.createElement("img"); img.src = it.url; img.loading = "lazy"; img.alt = it.filename;
      img.onclick = () => { state.modalFile = it; $("modalImg").src = it.url; $("modalOpen").href = it.url; $("modal").classList.add("open"); };
      g.appendChild(img);
    });
  } catch (e) {}
}

// --- LoRA Plaza JS ---
function stopLoraPoll() { if (state.loraPollTimer) { clearInterval(state.loraPollTimer); state.loraPollTimer = null; } }
function startLoraPoll() { if (!state.loraPollTimer) state.loraPollTimer = setInterval(() => loadLoras(true), 1500); }
function renderTasks(tasks) {
  const card = $("loraTasksCard"), box = $("loraTasksList");
  const list = tasks || [];
  $("taskCount").textContent = list.length;
  card.classList.toggle("hidden", list.length === 0);
  box.innerHTML = "";
  let anyActive = false;
  list.forEach(t => {
    if (t.status === "downloading") anyActive = true;
    const row = document.createElement("div"); row.className = "lora-row"; row.style.display = "block";
    const hd = document.createElement("div"); hd.style.cssText = "display:flex;justify-content:space-between;gap:8px;align-items:center";
    const nm = document.createElement("span"); nm.className = "lora-name"; nm.textContent = t.filename;
    const bd = document.createElement("span");
    bd.className = "badge " + (t.status === "done" ? "ok" : (t.status === "error" ? "err" : "warn"));
    bd.textContent = t.status === "done" ? "完成" : (t.status === "error" ? "失败" : "下载中");
    hd.appendChild(nm); hd.appendChild(bd); row.appendChild(hd);
    if (t.status === "downloading") {
      const pct = t.total > 0 ? Math.min(100, Math.round(t.downloaded * 100 / t.total)) : 0;
      const prog = document.createElement("div"); prog.className = "prog";
      const bar = document.createElement("div"); bar.className = "prog-bar"; bar.style.width = (t.total > 0 ? pct : 35) + "%";
      prog.appendChild(bar); row.appendChild(prog);
      const sub = document.createElement("div"); sub.className = "lora-sub";
      sub.textContent = fmtSize(t.downloaded) + (t.total > 0 ? " / " + fmtSize(t.total) + " (" + pct + "%)" : "") + (t.speed_mbps ? " · " + t.speed_mbps + " MB/s" : "");
      row.appendChild(sub);
    } else if (t.status === "done") {
      const sub = document.createElement("div"); sub.className = "lora-sub";
      sub.textContent = fmtSize(t.downloaded) + (t.speed_mbps ? " · 平均 " + t.speed_mbps + " MB/s" : "");
      row.appendChild(sub);
    } else if (t.error) {
      const sub = document.createElement("div"); sub.className = "lora-sub"; sub.style.color = "#fecaca"; sub.textContent = t.error;
      row.appendChild(sub);
    }
    box.appendChild(row);
  });
  if (anyActive && !$("viewLora").classList.contains("hidden")) startLoraPoll();
  else stopLoraPoll();
}
function renderInstalled(items) {
  $("installedCount").textContent = (items || []).length;
  const box = $("installedList"); box.innerHTML = "";
  if (!items || items.length === 0) {
    const e = document.createElement("div"); e.className = "empty"; e.textContent = "暂无已安装的 LoRA";
    box.appendChild(e); return;
  }
  items.forEach(it => {
    const row = document.createElement("div"); row.className = "lora-row";
    const info = document.createElement("div"); info.className = "lora-info";
    const nm = document.createElement("div"); nm.className = "lora-name"; nm.textContent = it.name;
    const sub = document.createElement("div"); sub.className = "lora-sub";
    const sz = document.createElement("span"); sz.textContent = fmtSize(it.size); sub.appendChild(sz);
    const bd = document.createElement("span");
    if (it.comfy_loaded === true) { bd.className = "badge ok"; bd.textContent = "已识别"; }
    else if (it.comfy_loaded === false) { bd.className = "badge warn"; bd.textContent = "待重启 ComfyUI"; }
    else { bd.className = "badge"; bd.textContent = "离线未校验"; }
    sub.appendChild(bd); info.appendChild(nm); info.appendChild(sub);
    const acts = document.createElement("div"); acts.className = "lora-acts";
    const useBtn = document.createElement("button"); useBtn.type = "button"; useBtn.className = "btn-sm pri"; useBtn.textContent = "选用";
    useBtn.onclick = () => {
      populateExtraLoras(items.map(x => x.name));
      $("extraLora").value = it.name;
      $("advDetails").open = true;
      switchView("gen");
      showMsg("已选用叠加 LoRA：" + it.name + (state.model === "sdxl" ? "（SDXL/ILL 自动同步 Text Encoder）" : ""), "ok");
      $("advDetails").scrollIntoView({ behavior: "smooth", block: "center" });
    };
    const delBtn = document.createElement("button"); delBtn.type = "button";
    const confirming = state.delConfirm === it.name;
    delBtn.className = confirming ? "btn-sm danger" : "btn-sm";
    delBtn.textContent = confirming ? "确认删除" : "删除";
    delBtn.onclick = async () => {
      if (state.delConfirm !== it.name) {
        state.delConfirm = it.name;
        if (state.delTimer) clearTimeout(state.delTimer);
        state.delTimer = setTimeout(() => { state.delConfirm = null; loadLoras(true); }, 4000);
        renderInstalled(items);
        return;
      }
      state.delConfirm = null;
      if (state.delTimer) clearTimeout(state.delTimer);
      try {
        const d = await (await apiFetch("/loras/delete", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ name: it.name }) })).json();
        if (!d.ok) { showLoraMsg(d.error || "删除失败", "err"); return; }
        showLoraMsg("已删除：" + it.name, "ok");
        renderInstalled(d.loras || []);
        populateExtraLoras((d.loras || []).map(x => x.name));
        if (typeof d.disk_free_gb === "number") $("diskBadge").textContent = "可用空间 " + d.disk_free_gb.toFixed(1) + " GB";
      } catch (e) { showLoraMsg("删除请求失败：" + e.message, "err"); }
    };
    acts.appendChild(useBtn); acts.appendChild(delBtn);
    row.appendChild(info); row.appendChild(acts); box.appendChild(row);
  });
}
async function loadLoras(silent = false) {
  try {
    const d = await (await apiFetch("/loras/list")).json();
    if (!d.ok) { if (!silent) showLoraMsg(d.error || "读取 LoRA 列表失败", "err"); return; }
    $("diskBadge").textContent = "可用空间 " + Number(d.disk_free_gb || 0).toFixed(1) + " GB";
    renderTasks(d.tasks || []);
    renderInstalled(d.loras || []);
    populateExtraLoras((d.loras || []).map(x => x.name));
  } catch (e) { if (!silent) showLoraMsg("读取失败：" + e.message, "err"); }
}
async function startDownload(payload) {
  showLoraMsg("");
  try {
    const d = await (await apiFetch("/loras/download", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) })).json();
    if (!d.ok) { showLoraMsg(d.error || "无法开始下载", "err"); return; }
    showLoraMsg("已加入后台下载：" + (d.task && d.task.filename ? d.task.filename : ""), "ok");
    loadLoras(true);
    startLoraPoll();
  } catch (e) { showLoraMsg("请求失败：" + e.message, "err"); }
}
async function doPlazaSearch() {
  const q = $("searchQ").value.trim(), tok = $("dlToken").value.trim();
  const box = $("plazaResults"), empty = $("plazaEmpty");
  box.innerHTML = ""; empty.textContent = "搜索中..."; empty.classList.remove("hidden");
  showLoraMsg("");
  try {
    const qs = new URLSearchParams({ source: state.loraSource, q });
    if (tok) qs.set("token", tok);
    const d = await (await apiFetch("/loras/search?" + qs.toString())).json();
    if (!d.ok) { empty.textContent = d.error || "搜索失败"; return; }
    const items = d.items || [];
    if (!items.length) { empty.textContent = "未找到匹配的 LoRA"; return; }
    empty.classList.add("hidden");
    items.forEach(it => {
      const card = document.createElement("div"); card.className = "plaza-card";
      if (it.thumbnail) {
        const img = document.createElement("img"); img.className = "plaza-thumb"; img.src = it.thumbnail; img.loading = "lazy"; img.alt = it.name;
        card.appendChild(img);
      }
      const body = document.createElement("div"); body.className = "plaza-body";
      const ttl = document.createElement("div"); ttl.className = "plaza-title"; ttl.textContent = it.name;
      const bdgRow = document.createElement("div"); bdgRow.style.cssText = "display:flex;flex-wrap:wrap;gap:4px";
      if (it.base_model) { const b = document.createElement("span"); b.className = "badge"; b.textContent = it.base_model; bdgRow.appendChild(b); }
      if (it.size > 0) { const s = document.createElement("span"); s.className = "badge"; s.textContent = fmtSize(it.size); bdgRow.appendChild(s); }
      const foot = document.createElement("div"); foot.className = "plaza-foot";
      const dl = document.createElement("button"); dl.type = "button"; dl.className = "btn-sm pri"; dl.style.width = "100%"; dl.textContent = "下载";
      dl.onclick = () => {
        if (it.source === "modelscope" && it.repo) {
          startDownload({ source: "modelscope", repo: it.repo, token: $("dlToken").value.trim() || undefined });
        } else if (it.url) {
          startDownload({ url: it.url, filename: it.filename || undefined, token: $("dlToken").value.trim() || undefined });
        } else {
          showLoraMsg("该条目缺少直接下载信息，请手动填写链接或 Repo", "warn");
        }
      };
      foot.appendChild(dl); body.appendChild(ttl); body.appendChild(bdgRow); body.appendChild(foot); card.appendChild(body);
      box.appendChild(card);
    });
  } catch (e) { empty.textContent = "搜索异常：" + e.message; }
}

// --- Train LoRA JS ---
const PHASE_LABELS = {
  idle: ["空闲", ""], freeing_vram: ["释放显存中", "warn"], cache_text: ["缓存文本特征", "warn"],
  cache_latents: ["缓存 Latent", "warn"], training: ["训练中", "warn"], exporting: ["导出 LoRA", "warn"],
  stopping: ["停止中", "warn"], stopped: ["已停止", "err"], done: ["已完成", "ok"], error: ["失败", "err"]
};
const showTrMsg = (txt, kind = "err") => { const el = $("trMsg"); el.className = txt ? "msg " + kind : "msg"; el.textContent = txt; };
function stopTrainPoll() { if (state.trPollTimer) { clearInterval(state.trPollTimer); state.trPollTimer = null; } }
function startTrainPoll() { if (!state.trPollTimer) state.trPollTimer = setInterval(pollTrainStatus, 2000); }
function setTrCaptionMode(m) {
  state.trCaptionMode = m === "tags" ? "tags" : "nl";
  $("trModeNl").classList.toggle("active", state.trCaptionMode === "nl");
  $("trModeTags").classList.toggle("active", state.trCaptionMode === "tags");
}
function setTrParamMode(m) {
  state.trParamMode = m === "manual" ? "manual" : "auto";
  $("trParamAuto").classList.toggle("active", state.trParamMode === "auto");
  $("trParamManual").classList.toggle("active", state.trParamMode === "manual");
  $("trManualWrap").classList.toggle("hidden", state.trParamMode !== "manual");
  $("trRecPill").textContent = state.trParamMode === "auto" ? "自动推荐" : "手动调参";
  $("trRecPill").classList.toggle("on", state.trParamMode === "auto");
}
function fillRecParams(rec) {
  if (!rec) return;
  state.trRecommended = rec;
  $("trSteps").value = rec.steps;
  $("trWarmup").value = rec.warmup;
  $("trDim").value = rec.dim;
  $("trAlpha").value = rec.alpha;
  $("trLr").value = rec.lr;
  $("trRes").value = String(rec.resolution || 1024);
  $("trSaveEvery").value = rec.save_every;
  $("trAlgo").value = rec.algo || "lora";
  $("trFlip").checked = !!rec.flip;
  $("trCapVars").value = rec.caption_variants || 1;
  $("trFused").value = rec.fused_qkv || "auto";
  const n = rec.n_images || state.trImages.length || 0;
  $("trRecSummary").textContent = n > 0
    ? ("已按 " + n + " 张图自动填好：" + rec.steps + " 步 · rank " + rec.dim + " / alpha " + rec.alpha + " · lr " + rec.lr + " · " + rec.resolution + "px · warmup " + rec.warmup + " · 每 " + rec.save_every + " 步保存 · " + (rec.algo || "lora"))
    : "请先选择或创建数据集并上传图片";
}
function collectCaptionsFromDom() {
  return state.trImages.map(it => ({ file: it.filename, caption: it.caption || "" }));
}
function renderTrainImages() {
  const imgs = state.trImages || [];
  $("trImgCount").textContent = "已上传 " + imgs.length + " 张";
  const capCnt = imgs.filter(x => (x.caption || "").trim()).length;
  $("trCapCount").textContent = "已标注 " + capCnt + "/" + imgs.length;
  const box = $("trImgList"); box.innerHTML = "";
  if (!imgs.length) {
    const e = document.createElement("div"); e.className = "empty"; e.textContent = "当前数据集暂无图片，点击上方按钮上传";
    box.appendChild(e); return;
  }
  imgs.forEach((it, idx) => {
    const card = document.createElement("div"); card.className = "tr-img-card";
    const tw = document.createElement("div"); tw.className = "tr-thumb-wrap";
    const im = document.createElement("img"); im.className = "tr-thumb"; im.loading = "lazy"; im.alt = it.filename;
    im.src = "/train/thumb?job=" + encodeURIComponent(state.trJobId) + "&file=" + encodeURIComponent(it.filename) + "&t=" + (it._t || 0);
    const ix = document.createElement("span"); ix.className = "tr-idx"; ix.textContent = "#" + String(idx + 1).padStart(2, "0");
    tw.appendChild(im); tw.appendChild(ix);
    const main = document.createElement("div"); main.className = "tr-img-main";
    const hd = document.createElement("div"); hd.className = "tr-img-hd";
    const fn = document.createElement("span"); fn.className = "tr-fname"; fn.textContent = it.filename + " · " + fmtSize(it.size_bytes);
    const acts = document.createElement("div"); acts.className = "tr-img-acts";
    const up = document.createElement("button"); up.type = "button"; up.textContent = "↑"; up.disabled = idx === 0;
    up.onclick = () => moveTrainImg(it.filename, "up");
    const dn = document.createElement("button"); dn.type = "button"; dn.textContent = "↓"; dn.disabled = idx === imgs.length - 1;
    dn.onclick = () => moveTrainImg(it.filename, "down");
    const dl = document.createElement("button"); dl.type = "button"; dl.className = "del"; dl.textContent = "✕";
    dl.onclick = () => deleteTrainImg(it.filename);
    acts.appendChild(up); acts.appendChild(dn); acts.appendChild(dl);
    hd.appendChild(fn); hd.appendChild(acts);
    const ta = document.createElement("textarea"); ta.className = "tr-cap"; ta.placeholder = "输入这张图的描述/标注...";
    ta.value = it.caption || "";
    ta.oninput = () => {
      it.caption = ta.value;
      const c2 = state.trImages.filter(x => (x.caption || "").trim()).length;
      $("trCapCount").textContent = "已标注 " + c2 + "/" + state.trImages.length;
    };
    main.appendChild(hd); main.appendChild(ta);
    card.appendChild(tw); card.appendChild(main); box.appendChild(card);
  });
}
function renderLossSvg(history) {
  const svg = $("trLossSvg"), rangeEl = $("trLossRange");
  while (svg.firstChild) svg.removeChild(svg.firstChild);
  const NS = "http://www.w3.org/2000/svg";
  const W = 320, H = 96, PL = 10, PR = 10, PT = 10, PB = 14;
  const pts = (history || []).filter(p => Number.isFinite(Number(p.loss)));
  if (!pts.length) { rangeEl.textContent = "暂无数据"; return; }
  for (const gy of [0, 0.5, 1]) {
    const ln = document.createElementNS(NS, "line");
    const y = PT + gy * (H - PT - PB);
    ln.setAttribute("x1", PL); ln.setAttribute("x2", W - PR); ln.setAttribute("y1", y); ln.setAttribute("y2", y);
    ln.setAttribute("stroke", "rgba(255,255,255,0.08)"); ln.setAttribute("stroke-width", "1");
    svg.appendChild(ln);
  }
  const losses = pts.map(p => Number(p.loss));
  const minL = Math.min(...losses), maxL = Math.max(...losses);
  const span = Math.max(1e-6, maxL - minL);
  rangeEl.textContent = "min " + minL.toFixed(4) + " / max " + maxL.toFixed(4);
  const xAt = i => pts.length === 1 ? W / 2 : PL + (i / (pts.length - 1)) * (W - PL - PR);
  const yAt = l => pts.length === 1 ? H / 2 : PT + (1 - (l - minL) / span) * (H - PT - PB);
  if (pts.length > 1) {
    const poly = document.createElementNS(NS, "polyline");
    poly.setAttribute("fill", "none"); poly.setAttribute("stroke", "#7c8cff"); poly.setAttribute("stroke-width", "2");
    poly.setAttribute("stroke-linejoin", "round"); poly.setAttribute("stroke-linecap", "round");
    poly.setAttribute("points", pts.map((p, i) => xAt(i).toFixed(1) + "," + yAt(Number(p.loss)).toFixed(1)).join(" "));
    svg.appendChild(poly);
  }
  const last = pts[pts.length - 1];
  const dot = document.createElementNS(NS, "circle");
  dot.setAttribute("cx", xAt(pts.length - 1).toFixed(1));
  dot.setAttribute("cy", yAt(Number(last.loss)).toFixed(1));
  dot.setAttribute("r", "3.5"); dot.setAttribute("fill", "#a5b4fc");
  svg.appendChild(dot);
}
async function loadTrainInfo(keepJob = true) {
  try {
    const d = await (await apiFetch("/train/info")).json();
    if (!d.ok) { showTrMsg(d.error || "读取训练环境失败", "err"); return; }
    const bRepo = $("trBdgRepo");
    const repoOk = d.km_repo_ok && d.km_kogine_ok;
    bRepo.className = "badge " + (repoOk ? "ok" : "warn");
    bRepo.textContent = repoOk ? "Trainer 就绪" : "Trainer 缺失";
    const bMod = $("trBdgModel");
    bMod.className = "badge " + (d.models_ok ? "ok" : "err");
    bMod.textContent = d.models_ok ? "MOSS 模型就绪" : "模型缺失";
    const bDisk = $("trBdgDisk");
    const df = Number(d.disk_free_gb || 0);
    bDisk.className = "badge " + (df >= 2 ? "ok" : (df >= 0.8 ? "warn" : "err"));
    bDisk.textContent = "剩余 " + df.toFixed(1) + " GB";
    const bQkv = $("trBdgQkv");
    bQkv.className = "badge";
    bQkv.textContent = d.models_ok ? ("QKV " + (d.detected_fused_qkv ? "fused" : "split")) : "QKV --";

    const sel = $("trJobSel"), prev = keepJob ? state.trJobId : "";
    sel.innerHTML = "";
    const opt0 = document.createElement("option"); opt0.value = ""; opt0.textContent = (d.jobs && d.jobs.length) ? "-- 选择数据集 --" : "-- 暂无数据集，请在下方新建 --";
    sel.appendChild(opt0);
    (d.jobs || []).forEach(j => {
      const o = document.createElement("option"); o.value = j.job_id;
      o.textContent = j.job_id + " (" + j.image_count + "图 · 缓存" + j.cache_mb + "MB)";
      sel.appendChild(o);
    });
    const wanted = prev && (d.jobs || []).some(j => j.job_id === prev) ? prev : ((d.jobs && d.jobs[0]) ? d.jobs[0].job_id : "");
    if (wanted) {
      sel.value = wanted;
      state.trJobId = wanted;
      await loadTrainJob(wanted);
    } else {
      state.trJobId = ""; state.trImages = []; renderTrainImages(); $("trJobInfoTip").classList.remove("show");
    }
    if (d.active && d.active.running) startTrainPoll();
  } catch (e) { showTrMsg("读取环境异常：" + e.message, "err"); }
}
async function loadTrainJob(jobId) {
  if (!jobId) { state.trJobId = ""; state.trImages = []; renderTrainImages(); return; }
  try {
    const d = await (await apiFetch("/train/job?job=" + encodeURIComponent(jobId))).json();
    if (!d.ok) { showTrMsg(d.error || "读取任务失败", "err"); return; }
    state.trJobId = d.job_id;
    state.trImages = (d.images || []).map(x => ({ ...x, _t: Date.now() }));
    const meta = d.meta || {};
    setTrCaptionMode(meta.caption_mode || "nl");
    $("trTrigger").value = meta.trigger_word || "";
    if (!$("trOutName").value.trim()) $("trOutName").value = d.job_id;
    renderTrainImages();
    fillRecParams(d.recommended);
    const tip = $("trJobInfoTip");
    tip.textContent = "任务 " + d.job_id + " · 缓存 " + d.cache_mb + " MB · 训练产物 " + d.runs_mb + " MB" + (meta.last_exported ? " · 上次导出：" + meta.last_exported : "");
    tip.classList.add("show");
  } catch (e) { showTrMsg("读取任务异常：" + e.message, "err"); }
}
async function createTrainJob() {
  const jid = $("trNewJobId").value.trim();
  if (!jid) { showTrMsg("请输入新建任务名", "err"); return; }
  showTrMsg("");
  try {
    const d = await (await apiFetch("/train/jobs", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ job_id: jid, mode: state.trCaptionMode }) })).json();
    if (!d.ok) { showTrMsg(d.error || "创建失败", "err"); return; }
    $("trNewJobId").value = "";
    state.trJobId = d.job_id;
    $("trOutName").value = d.job_id;
    showTrMsg("已创建数据集：" + d.job_id, "ok");
    await loadTrainInfo(true);
  } catch (e) { showTrMsg("创建异常：" + e.message, "err"); }
}
function uploadRawWithProgress(url, file) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", url, true);
    xhr.upload.onprogress = e => {
      if (e.lengthComputable) {
        const pct = Math.round((e.loaded * 100) / e.total);
        $("trUpProgBar").style.width = pct + "%";
        $("trUpProgTxt").textContent = "上传中 " + pct + "% (" + fmtSize(e.loaded) + " / " + fmtSize(e.total) + ")";
      }
    };
    xhr.onload = () => {
      if (xhr.status === 401 && state.authEnabled) { location.replace("/"); reject(new Error("请先登录")); return; }
      try { resolve({ status: xhr.status, data: JSON.parse(xhr.responseText || "{}") }); }
      catch (err) { reject(new Error("HTTP " + xhr.status + " 响应解析失败" + (xhr.status === 413 ? "（文件过大）" : (xhr.status === 502 || xhr.status === 504 ? "（网关超时）" : "")))); }
    };
    xhr.onerror = () => reject(new Error("网络中断"));
    xhr.setRequestHeader("Content-Type", "application/octet-stream");
    xhr.send(file);
  });
}
async function handleTrainZipUpload(file) {
  if (!state.trJobId) { showTrMsg("请先选择或创建数据集", "err"); return; }
  if (!file || !file.size) { showTrMsg("请选择非空 .zip 压缩包", "err"); $("trZipInput").value = ""; return; }
  const CHUNK = 4 * 1024 * 1024;
  const uid = makeUploadId();
  const total = file.size;
  const t0 = Date.now();
  showTrMsg(""); $("trUpProgWrap").classList.remove("hidden"); $("trUpProgBar").style.width = "0%";
  $("trUpProgTxt").textContent = "准备分片上传 " + fmtSize(total) + "...";
  try {
    let offset = 0, lastRes = null;
    while (offset < total) {
      const end = Math.min(total, offset + CHUNK);
      const slice = file.slice(offset, end);
      const qs = new URLSearchParams({
        job: state.trJobId,
        type: "zip",
        filename: file.name,
        upload_id: uid,
        offset: String(offset),
        total: String(total)
      });
      const url = "/train/upload?" + qs.toString();
      let tries = 0;
      while (true) {
        try {
          lastRes = await sendUploadChunk(url, slice, loaded => {
            const done = Math.min(total, offset + loaded);
            const pct = total > 0 ? Math.min(99, Math.round(done * 100 / total)) : 0;
            const sec = Math.max(0.2, (Date.now() - t0) / 1000);
            $("trUpProgBar").style.width = pct + "%";
            $("trUpProgTxt").textContent = done >= total
              ? "解压导入中..."
              : ("上传中 " + pct + "% · " + fmtSize(done) + " / " + fmtSize(total) + " · " + fmtSize(done / sec) + "/s");
          });
          break;
        } catch (err) {
          tries += 1;
          const msg = String((err && err.message) || "");
          if (tries >= 3 || msg.includes("登录") || msg.includes("过大") || msg.includes("超出") || msg.includes("过期") || msg.includes("格式") || msg.includes("无效") || msg.includes("参数")) throw err;
          $("trUpProgTxt").textContent = "网络抖动，重试中 (" + tries + "/3)...";
          await new Promise(r => setTimeout(r, 1200));
        }
      }
      offset = end;
    }
    const d = lastRes || {};
    if (!d.ok) { showTrMsg(d.error || "ZIP 上传失败", "err"); return; }
    $("trUpProgBar").style.width = "100%";
    $("trUpProgTxt").textContent = "上传完成！";
    showTrMsg("已导入 " + d.added_count + " 张图片（自动导入标注 " + (d.captioned_count || 0) + " 条" + (d.skipped_count ? "，跳过 " + d.skipped_count + " 项" : "") + "）", "ok");
    await loadTrainJob(state.trJobId);
    loadTrainInfo(true);
  } catch (e) { showTrMsg("ZIP 上传异常：" + e.message, "err"); }
  finally { setTimeout(() => $("trUpProgWrap").classList.add("hidden"), 900); $("trZipInput").value = ""; }
}
async function handleTrainImgsUpload(files) {
  if (!state.trJobId) { showTrMsg("请先选择或创建数据集", "err"); return; }
  if (!files || !files.length) return;
  showTrMsg(""); $("trUpProgWrap").classList.remove("hidden");
  let okCount = 0;
  try {
    for (let i = 0; i < files.length; i++) {
      const f = files[i];
      const pct = Math.round(((i + 0.2) * 100) / files.length);
      $("trUpProgBar").style.width = pct + "%";
      $("trUpProgTxt").textContent = "上传图片 " + (i + 1) + "/" + files.length + "：" + f.name;
      const url = "/train/upload?job=" + encodeURIComponent(state.trJobId) + "&filename=" + encodeURIComponent(f.name);
      const { data: d } = await uploadRawWithProgress(url, f);
      if (!d.ok) { showTrMsg("第 " + (i + 1) + " 张失败：" + (d.error || "上传失败"), "err"); break; }
      okCount += d.added_count || 1;
    }
    if (okCount > 0) showTrMsg("成功上传 " + okCount + " 张图片", "ok");
    await loadTrainJob(state.trJobId);
    loadTrainInfo(true);
  } catch (e) { showTrMsg("图片上传异常：" + e.message, "err"); }
  finally { setTimeout(() => $("trUpProgWrap").classList.add("hidden"), 900); $("trImgInput").value = ""; }
}
async function saveTrainCaptions() {
  if (!state.trJobId) { showTrMsg("请先选择数据集", "err"); return; }
  try {
    const d = await (await apiFetch("/train/captions", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ job_id: state.trJobId, items: collectCaptionsFromDom(), caption_mode: state.trCaptionMode, trigger_word: $("trTrigger").value.trim() })
    })).json();
    if (!d.ok) { showTrMsg(d.error || "保存失败", "err"); return; }
    showTrMsg("已保存 " + (d.saved_count || 0) + " 条标注", "ok");
  } catch (e) { showTrMsg("保存异常：" + e.message, "err"); }
}
async function moveTrainImg(filename, direction) {
  if (!state.trJobId) return;
  try {
    const d = await (await apiFetch("/train/image/move", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ job_id: state.trJobId, file: filename, direction })
    })).json();
    if (!d.ok) { showTrMsg(d.error || "排序失败", "err"); return; }
    state.trImages = (d.images || []).map(x => ({ ...x, _t: Date.now() }));
    renderTrainImages();
  } catch (e) { showTrMsg("排序异常：" + e.message, "err"); }
}
async function deleteTrainImg(filename) {
  if (!state.trJobId) return;
  try {
    const d = await (await apiFetch("/train/image/delete", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ job_id: state.trJobId, file: filename })
    })).json();
    if (!d.ok) { showTrMsg(d.error || "删除失败", "err"); return; }
    state.trImages = (d.images || []).map(x => ({ ...x, _t: Date.now() }));
    renderTrainImages();
    if (d.recommended) fillRecParams(d.recommended);
  } catch (e) { showTrMsg("删除异常：" + e.message, "err"); }
}
async function startTraining() {
  if (!state.trJobId) { showTrMsg("请先选择数据集", "err"); return; }
  const outName = $("trOutName").value.trim() || state.trJobId;
  showTrMsg("");
  // Save current captions before kicking off training
  if (state.trImages.length) {
    try {
      await apiFetch("/train/captions", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ job_id: state.trJobId, items: collectCaptionsFromDom(), caption_mode: state.trCaptionMode, trigger_word: $("trTrigger").value.trim() })
      });
    } catch (e) {}
  }
  const payload = {
    job_id: state.trJobId,
    out_name: outName,
    overwrite: $("trOverwrite").checked,
    tunable_op: $("trTunableOp").checked,
    caption_mode: state.trCaptionMode,
    param_mode: state.trParamMode,
  };
  if (state.trParamMode === "manual") {
    Object.assign(payload, {
      steps: Number($("trSteps").value),
      warmup: Number($("trWarmup").value),
      dim: Number($("trDim").value),
      alpha: Number($("trAlpha").value),
      lr: Number($("trLr").value),
      resolution: Number($("trRes").value),
      save_every: Number($("trSaveEvery").value),
      algo: $("trAlgo").value,
      fused_qkv: $("trFused").value,
      caption_variants: Number($("trCapVars").value),
      flip: $("trFlip").checked,
    });
  }
  try {
    const d = await (await apiFetch("/train/start", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) })).json();
    if (!d.ok) { showTrMsg(d.error || "启动失败", "err"); return; }
    showTrMsg(d.warning ? ("已开始训练（提示：" + d.warning + "）") : "已启动后台训练任务", d.warning ? "warn" : "ok");
    $("trDoneCard").classList.add("hidden");
    startTrainPoll();
    pollTrainStatus();
  } catch (e) { showTrMsg("启动异常：" + e.message, "err"); }
}
async function stopTraining() {
  try {
    const d = await (await apiFetch("/train/stop", { method: "POST" })).json();
    if (!d.ok) { showTrMsg(d.error || "停止失败", "err"); return; }
    showTrMsg("已发送停止信号", "warn");
    pollTrainStatus();
  } catch (e) { showTrMsg("停止异常：" + e.message, "err"); }
}
async function pollTrainStatus() {
  try {
    const s = await (await apiFetch("/train/status")).json();
    if (!s.ok) return;
    const [pTxt, pCls] = PHASE_LABELS[s.phase] || [s.phase || "空闲", ""];
    const pb = $("trPhaseBdg"); pb.className = "badge " + pCls; pb.textContent = pTxt;
    $("trStartBtn").disabled = !!s.running;
    $("trStopBtn").disabled = !s.running;
    $("trProgBar").style.width = Math.max(0, Math.min(100, Number(s.pct || 0))) + "%";
    $("trStStep").textContent = (s.step || 0) + " / " + (s.total_steps || 0);
    $("trStLoss").textContent = s.loss != null ? Number(s.loss).toFixed(4) : "--";
    $("trStSpeed").textContent = s.speed || "--";
    $("trStEta").textContent = s.eta || "--";
    renderLossSvg(s.loss_history || []);
    $("trLogBox").textContent = (s.log_tail && s.log_tail.length) ? s.log_tail.join("\n") : "暂无日志";
    const doneCard = $("trDoneCard");
    if (s.phase === "done" && s.exported_file) {
      state.trLastExported = s.exported_file;
      $("trDoneInfo").textContent = "models/loras/" + s.exported_file + " (" + fmtSize(s.exported_size || 0) + ")";
      doneCard.classList.remove("hidden");
    } else {
      doneCard.classList.add("hidden");
    }
    if (s.phase === "error" && s.error) showTrMsg("训练出错：" + s.error, "err");
    if (s.running && !$("viewTrain").classList.contains("hidden")) startTrainPoll();
    else stopTrainPoll();
  } catch (e) {}
}

// --- Event bindings ---
$("vbtnGen").onclick = () => switchView("gen");
$("vbtn3d").onclick = () => switchView("3d");
$("vbtnLora").onclick = () => switchView("lora");
$("vbtnTrain").onclick = () => switchView("train");
function bindLoraRange(rangeId, numId) {
  const r = $(rangeId), n = $(numId);
  r.oninput = () => { n.value = fmt(r.value); };
  n.oninput = () => {
    const v = parseFloat(n.value);
    if (Number.isFinite(v)) r.value = String(Math.max(-2, Math.min(2, v)));
  };
  n.onblur = () => {
    let v = parseFloat(n.value);
    if (!Number.isFinite(v)) v = 0.8;
    v = Math.max(-5, Math.min(5, v));
    n.value = fmt(v);
    r.value = String(Math.max(-2, Math.min(2, v)));
  };
}
bindLoraRange("mossCustomLoraStr", "mossCustomLoraStrVal");
$("trRefreshBtn").onclick = () => loadTrainInfo(true);
$("trJobSel").onchange = e => loadTrainJob(e.target.value);
$("trCreateJobBtn").onclick = createTrainJob;
$("trNewJobId").onkeydown = e => { if (e.key === "Enter") createTrainJob(); };
$("trModeNl").onclick = () => setTrCaptionMode("nl");
$("trModeTags").onclick = () => setTrCaptionMode("tags");
$("trParamAuto").onclick = () => setTrParamMode("auto");
$("trParamManual").onclick = () => setTrParamMode("manual");
$("trZipInput").onchange = e => { const f = e.target.files && e.target.files[0]; if (f) handleTrainZipUpload(f); };
$("trImgInput").onchange = e => { const fs = e.target.files; if (fs && fs.length) handleTrainImgsUpload(Array.from(fs)); };
$("trSaveCapBtn").onclick = saveTrainCaptions;
$("trPrependBtn").onclick = () => {
  const tw = $("trTrigger").value.trim(); if (!tw) { showTrMsg("请先填写触发词", "warn"); return; }
  const sep = state.trCaptionMode === "tags" ? ", " : " ";
  state.trImages.forEach(it => {
    const cur = (it.caption || "").trim();
    if (!cur) it.caption = tw;
    else if (!cur.startsWith(tw)) it.caption = tw + sep + cur;
  });
  renderTrainImages();
};
$("trFillEmptyBtn").onclick = () => {
  const tw = $("trTrigger").value.trim(); if (!tw) { showTrMsg("请先填写触发词", "warn"); return; }
  state.trImages.forEach(it => { if (!(it.caption || "").trim()) it.caption = tw; });
  renderTrainImages();
};
$("trCleanBtn").onclick = async () => {
  if (!state.trJobId) return;
  try {
    const d = await (await apiFetch("/train/cleanup", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ job_id: state.trJobId }) })).json();
    if (!d.ok) { showTrMsg(d.error || "清理失败", "err"); return; }
    showTrMsg("已清理缓存与产物，释放 " + d.freed_mb + " MB（剩余 " + d.disk_free_gb + " GB）", "ok");
    loadTrainInfo(true);
  } catch (e) { showTrMsg("清理异常：" + e.message, "err"); }
};
$("trDelJobBtn").onclick = async () => {
  if (!state.trJobId) return;
  if (!state.trDelJobConfirm) {
    state.trDelJobConfirm = true;
    $("trDelJobBtn").textContent = "确认删除"; $("trDelJobBtn").classList.add("danger");
    if (state.trDelJobTimer) clearTimeout(state.trDelJobTimer);
    state.trDelJobTimer = setTimeout(() => { state.trDelJobConfirm = false; $("trDelJobBtn").textContent = "删除任务"; $("trDelJobBtn").classList.remove("danger"); }, 4000);
    return;
  }
  state.trDelJobConfirm = false;
  if (state.trDelJobTimer) clearTimeout(state.trDelJobTimer);
  $("trDelJobBtn").textContent = "删除任务"; $("trDelJobBtn").classList.remove("danger");
  try {
    const d = await (await apiFetch("/train/job?job=" + encodeURIComponent(state.trJobId), { method: "DELETE" })).json();
    if (!d.ok) { showTrMsg(d.error || "删除失败", "err"); return; }
    showTrMsg("已删除任务：" + state.trJobId, "ok");
    state.trJobId = ""; $("trOutName").value = "";
    loadTrainInfo(false);
  } catch (e) { showTrMsg("删除异常：" + e.message, "err"); }
};
$("trStartBtn").onclick = startTraining;
$("trStopBtn").onclick = stopTraining;
$("trTryMossBtn").onclick = async () => {
  const f = state.trLastExported;
  await loadModels();
  switchView("gen");
  switchModel("moss");
  if (f) {
    const sel = $("mossCustomLora");
    if (!Array.from(sel.options).some(o => o.value === f)) {
      const o = document.createElement("option"); o.value = f; o.textContent = f; sel.appendChild(o);
    }
    sel.value = f;
    showMsg("已切换至 MOSS 并挂载自训 LoRA：" + f + "（若提示未识别，重启 ComfyUI 后重试）", "ok");
    $("mossLoraCard").scrollIntoView({ behavior: "smooth", block: "center" });
  }
};
$("logoutBtn").onclick = async () => { try { await fetch("/logout", { method: "POST" }); } finally { location.replace("/"); } };
$("tabAnima").onclick = () => switchModel("anima");
$("tabMoss").onclick = () => switchModel("moss");
$("tabQwen").onclick = () => switchModel("qwen21");
$("tabSdxl").onclick = () => switchModel("sdxl");
$("tabZimg").onclick = () => switchModel("zimage");
$("tabKrea2").onclick = () => switchModel("krea2");
$("kreaTurboBtn").onclick = () => setKrea2Variant("turbo");
$("kreaRawBtn").onclick = () => setKrea2Variant("raw");
$("sdxlCkpt").onchange = () => { if (state.saved.sdxl) state.saved.sdxl.checkpoint = $("sdxlCkpt").value || ""; };
$("negPrompt").addEventListener("input", () => { if (state.saved[state.model]) state.saved[state.model].negative = $("negPrompt").value; });
$("connBtn").onclick = () => { loadModels(); loadGallery(); };
$("steps").addEventListener("input", () => { saveCurrentManual(); syncUI(); });
$("steps").addEventListener("blur", () => { safeSteps(true); saveCurrentManual(); syncUI(); });
$("cfg").addEventListener("input", () => { saveCurrentManual(); syncUI(); });
$("cfg").addEventListener("blur", () => { safeCfg(true); saveCurrentManual(); syncUI(); });
$("sampler").onchange = () => { saveCurrentManual(); syncUI(); };
$("scheduler").onchange = () => { saveCurrentManual(); syncUI(); };
$("clipType").onchange = saveCurrentManual;
$("stepPills").onclick = e => { const b = e.target.closest(".pill"); if (!b) return; $("steps").value = Number(b.dataset.s); saveCurrentManual(); syncUI(); };
$("presetPills").onclick = e => { if (e.target.dataset.p) $("prompt").value = e.target.dataset.p; };
$("sizePills").onclick = e => {
  const b = e.target.closest(".pill"); if (!b) return;
  state.width = Number(b.dataset.w); state.height = Number(b.dataset.h);
  $("sizeLabel").textContent = state.width + "×" + state.height;
  document.querySelectorAll("#sizePills .pill").forEach(x => x.classList.toggle("active", x === b));
  syncUI();
};
$("accelToggle").onchange = e => applyAccelToggle(e.target.checked);
$("qwenAccelToggle").onchange = e => applyQwenAccelToggle(e.target.checked);
$("mossEditToggle").onchange = e => applyMossEditToggle(e.target.checked);
$("mossEditQualityBtn").onclick = () => setMossEditFast(false);
$("mossEditFastBtn").onclick = () => setMossEditFast(true);
$("mossEditStr").oninput = e => $("mossEditStrVal").textContent = fmt(e.target.value);
$("mossEditPresets").onclick = e => {
  const b = e.target.closest(".pill"); if (!b || !b.dataset.ep) return;
  $("prompt").value = b.dataset.ep;
  if (!$("mossEditToggle").checked) {
    $("mossEditToggle").checked = true;
    applyMossEditToggle(true);
  }
};
$("mossEditDlBtn").onclick = async () => {
  const btn = $("mossEditDlBtn"), wrap = $("mossEditDlProgWrap"), bar = $("mossEditDlBar"), txt = $("mossEditDlTxt");
  const info = (state.models && state.models.moss_edit) || {};
  const url = info.download_url || "https://hf-mirror.com/Comfy-Org/MOSS-Image/resolve/main/loras/moss_image_edit_lora_rank_64_bf16.safetensors";
  const filename = info.filename || "moss_image_edit_lora_rank_64_bf16.safetensors";
  btn.disabled = true; btn.textContent = "正在启动下载..."; wrap.classList.remove("hidden"); bar.style.width = "2%"; txt.textContent = "连接镜像站...";
  try {
    const d = await readJsonSafe(await apiFetch("/loras/download", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ url, filename }) }));
    if (!d.ok || !d.task || !d.task.id) {
      showMsg(d.error || "启动下载失败", "err");
      btn.disabled = false; btn.textContent = "⬇️ 一键下载改图插件 (297 MB)";
      return;
    }
    const tid = d.task.id;
    if (state.mossEditDlTimer) clearInterval(state.mossEditDlTimer);
    state.mossEditDlTimer = setInterval(async () => {
      try {
        const ld = await readJsonSafe(await apiFetch("/loras/list"));
        const task = (ld.tasks || []).find(t => t.id === tid);
        if (!task) return;
        const pct = task.total > 0 ? Math.min(100, Math.round((task.downloaded / task.total) * 100)) : 10;
        bar.style.width = pct + "%";
        if (task.status === "downloading") {
          txt.textContent = "下载中 " + pct + "% · " + fmtSize(task.downloaded) + (task.total > 0 ? " / " + fmtSize(task.total) : "") + (task.speed_mbps ? " · " + Number(task.speed_mbps).toFixed(1) + " MB/s" : "");
        } else if (task.status === "done") {
          clearInterval(state.mossEditDlTimer); state.mossEditDlTimer = null;
          bar.style.width = "100%"; txt.textContent = "下载完成！正在刷新状态...";
          await loadModels();
          showMsg("改图插件下载完成！现在打开上方开关、上传参考图就能玩啦～（若提示 ComfyUI 未识别，重启 ComfyUI 后刷新）", "ok");
          btn.disabled = false; btn.textContent = "⬇️ 一键下载改图插件 (297 MB)";
        } else if (task.status === "error") {
          clearInterval(state.mossEditDlTimer); state.mossEditDlTimer = null;
          txt.textContent = "下载失败：" + (task.error || "未知错误");
          showMsg("改图插件下载失败：" + (task.error || "未知错误"), "err");
          btn.disabled = false; btn.textContent = "⬇️ 重试下载改图插件 (297 MB)";
        }
      } catch (e) {}
    }, 1000);
  } catch (e) {
    showMsg("下载请求失败：" + e.message, "err");
    btn.disabled = false; btn.textContent = "⬇️ 一键下载改图插件 (297 MB)";
  }
};
function pickAccelMode(m) {
  state.accelMode = m;
  $("mode8Btn").classList.toggle("active", m === "8step");
  $("mode4Btn").classList.toggle("active", m === "4step");
  if (isMossAccelOn()) $("steps").value = accelSteps(m);
  syncUI();
}
$("mode8Btn").onclick = () => pickAccelMode("8step");
$("mode4Btn").onclick = () => pickAccelMode("4step");
$("accelStr").oninput = e => $("accelStrVal").textContent = fmt(e.target.value);
$("qwenAccelStr").oninput = e => $("qwenAccelStrVal").textContent = fmt(e.target.value);
$("denoise").oninput = e => $("denoiseVal").textContent = fmt(e.target.value);
bindLoraRange("extraLoraStr", "extraLoraStrVal");
$("refClear").onclick = clearRef;
$("refFile").onchange = e => {
  const f = e.target.files && e.target.files[0]; if (!f) return;
  const rd = new FileReader();
  rd.onload = () => { state.refB64 = rd.result; state.refOutput = null; $("refPrev").src = rd.result; $("refPrev").style.display = "block"; $("refClear").classList.remove("hidden"); $("denoiseWrap").classList.remove("hidden"); $("refName").textContent = f.name; syncUI(); };
  rd.readAsDataURL(f);
};
$("reuseBtn").onclick = () => { if (state.lastFile) setRefOutput(state.lastFile.filename, state.lastFile.image_url); };
$("modalClose").onclick = () => $("modal").classList.remove("open");
$("modal").onclick = e => { if (e.target === $("modal")) $("modal").classList.remove("open"); };
$("modalReuse").onclick = () => { if (state.modalFile) setRefOutput(state.modalFile.filename, state.modalFile.url); $("modal").classList.remove("open"); };
$("loraRefreshBtn").onclick = () => loadLoras(false);
function makeUploadId() {
  if (window.crypto && window.crypto.getRandomValues) {
    const arr = new Uint8Array(8);
    window.crypto.getRandomValues(arr);
    return Array.from(arr, b => b.toString(16).padStart(2, "0")).join("");
  }
  let s = "";
  for (let i = 0; i < 16; i++) s += Math.floor(Math.random() * 16).toString(16);
  return s;
}
function sendUploadChunk(url, blob, onProgress) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", url, true);
    xhr.setRequestHeader("Content-Type", "application/octet-stream");
    xhr.upload.onprogress = e => { if (e.lengthComputable && onProgress) onProgress(e.loaded); };
    xhr.onerror = () => reject(new Error("网络中断"));
    xhr.ontimeout = () => reject(new Error("上传超时"));
    xhr.timeout = 120000;
    xhr.onload = () => {
      if (xhr.status === 401 && state.authEnabled) { location.replace("/"); reject(new Error("请先登录")); return; }
      let d = null;
      try { d = JSON.parse(xhr.responseText || "{}"); } catch (err) {}
      if (xhr.status >= 200 && xhr.status < 300 && d && d.ok) resolve(d);
      else reject(new Error((d && d.error) ? d.error : ("HTTP " + xhr.status + " 上传失败")));
    };
    xhr.send(blob);
  });
}
$("loraFileInput").onchange = e => {
  const f = e.target.files && e.target.files[0];
  const box = $("loraUpPicked");
  if (!f) { box.classList.add("hidden"); box.textContent = ""; return; }
  box.textContent = "已选：" + f.name + "（" + fmtSize(f.size) + "）";
  box.classList.remove("hidden");
  showLoraMsg("");
};
$("loraUpBtn").onclick = async () => {
  const inp = $("loraFileInput"), f = inp.files && inp.files[0];
  if (!f) { showLoraMsg("请先点上方「选择 .safetensors 文件」", "err"); return; }
  const customName = $("loraUpName").value.trim();
  const rawName = customName || f.name;
  if (!rawName.toLowerCase().endsWith(".safetensors") && !customName) {
    showLoraMsg("仅支持 .safetensors 格式的 LoRA 文件", "err"); return;
  }
  const persist = $("loraUpPersist").checked ? "1" : "0";
  const CHUNK = 8 * 1024 * 1024;
  const uid = makeUploadId();
  const btn = $("loraUpBtn"), wrap = $("loraUpProgWrap"), bar = $("loraUpProgBar"), txt = $("loraUpProgTxt"), pctEl = $("loraUpProgPct");
  btn.disabled = true; btn.textContent = "上传中...";
  wrap.classList.remove("hidden"); bar.style.width = "0%"; pctEl.textContent = "0%";
  txt.textContent = "准备上传 " + fmtSize(f.size) + "...";
  showLoraMsg("");
  try {
    let offset = 0, lastRes = null;
    const total = f.size;
    const t0 = Date.now();
    while (offset < total) {
      const end = Math.min(total, offset + CHUNK);
      const slice = f.slice(offset, end);
      const qs = new URLSearchParams({ filename: rawName, offset: String(offset), total: String(total), upload_id: uid, persist });
      const url = "/loras/upload?" + qs.toString();
      let tries = 0;
      while (true) {
        try {
          lastRes = await sendUploadChunk(url, slice, loaded => {
            const done = Math.min(total, offset + loaded);
            const pct = total > 0 ? Math.min(99, Math.round(done * 100 / total)) : 0;
            const sec = Math.max(0.2, (Date.now() - t0) / 1000);
            bar.style.width = pct + "%"; pctEl.textContent = pct + "%";
            txt.textContent = fmtSize(done) + " / " + fmtSize(total) + " · " + fmtSize(done / sec) + "/s";
          });
          break;
        } catch (err) {
          tries += 1;
          if (tries >= 3 || String(err.message || "").includes("登录") || String(err.message || "").includes("格式") || String(err.message || "").includes("无效")) throw err;
          await new Promise(r => setTimeout(r, 1200));
        }
      }
      offset = end;
    }
    bar.style.width = "100%"; pctEl.textContent = "100%";
    const savedWhere = (lastRes && lastRes.persisted) ? "已存入持久盘并关联 ComfyUI" : "已存入 models/loras/";
    const warnTxt = (lastRes && lastRes.warning) ? ("（" + lastRes.warning + "）") : "";
    txt.textContent = "上传完成：" + ((lastRes && lastRes.filename) || rawName);
    showLoraMsg("✅ 上传成功：" + ((lastRes && lastRes.filename) || rawName) + "，" + savedWhere + warnTxt + "！", (lastRes && lastRes.warning) ? "warn" : "ok");
    inp.value = ""; $("loraUpName").value = ""; $("loraUpPicked").classList.add("hidden");
    await loadLoras(true);
    await loadModels();
  } catch (e) {
    txt.textContent = "上传失败";
    showLoraMsg("上传失败：" + e.message, "err");
  } finally {
    btn.disabled = false; btn.textContent = "开始上传到工作台";
  }
};
$("dlUrlBtn").onclick = () => {
  const url = $("dlUrl").value.trim();
  if (!url) { showLoraMsg("请输入下载链接", "err"); return; }
  startDownload({ url, filename: $("dlFilename").value.trim() || undefined, token: $("dlToken").value.trim() || undefined });
};
$("dlMsBtn").onclick = () => {
  const repo = $("msRepo").value.trim();
  if (!repo) { showLoraMsg("请输入 ModelScope 仓库（owner/repo）", "err"); return; }
  startDownload({ source: "modelscope", repo, file: $("msFile").value.trim() || undefined, filename: $("msSaveName").value.trim() || undefined, token: $("dlToken").value.trim() || undefined });
};
$("srcCivitai").onclick = () => { state.loraSource = "civitai"; $("srcCivitai").classList.add("active"); $("srcMs").classList.remove("active"); };
$("srcMs").onclick = () => { state.loraSource = "modelscope"; $("srcMs").classList.add("active"); $("srcCivitai").classList.remove("active"); };
$("searchBtn").onclick = doPlazaSearch;
$("searchQ").onkeydown = e => { if (e.key === "Enter") doPlazaSearch(); };

async function readJsonSafe(resp) {
  const txt = await resp.text();
  if (!txt || !txt.trim()) {
    throw new Error("HTTP " + resp.status + " 空响应（多为公网隧道/代理超时或网络中断，可刷新看「最近生成」确认是否已出图）");
  }
  try {
    return JSON.parse(txt);
  } catch (e) {
    throw new Error("HTTP " + resp.status + " 返回了非 JSON 内容（可能为隧道网关报错，可刷新查看「最近生成」）");
  }
}

$("genBtn").onclick = async () => {
  showMsg(""); const editOn = isMossEditOn();
  const editRefs = editOn ? state.mossEditRefs.filter(Boolean).map(r => r.b64 ? { b64: r.b64 } : { output_file: r.outputFile }) : [];
  if (editOn && editRefs.length === 0) {
    showMsg("请先在「✨ MOSS 参考图改图」里至少上传 1 张参考图（图1）。", "err");
    $("mossEditCard").scrollIntoView({ behavior: "smooth", block: "center" });
    return;
  }
  const stepsVal = safeSteps(true), cfgVal = safeCfg(true); syncUI();
  const btn = $("genBtn"), t0 = Date.now(); btn.disabled = true; btn.textContent = (editOn ? "改图中... " : "生成中... ") + "0s";
  state.timer = setInterval(() => { btn.textContent = (editOn ? "改图中... " : "生成中... ") + Math.floor((Date.now() - t0) / 1000) + "s"; }, 500);
  try {
    const accelStrengthVal = (editOn && state.mossEditFast) ? 0.85 : (state.model === "qwen21" ? Number($("qwenAccelStr").value) : Number($("accelStr").value));
    const payload = {
      model: state.model, prompt: $("prompt").value.trim(), negative_prompt: $("negPrompt").value.trim(),
      width: state.width, height: state.height, steps: stepsVal, cfg: cfgVal,
      seed: $("seed").value === "" ? -1 : Number($("seed").value),
      sampler: $("sampler").value, scheduler: $("scheduler").value, clip_type: $("clipType").value,
      denoise: Number($("denoise").value), accel_enabled: isAccelOn(), accel_mode: state.accelMode,
      accel_strength: accelStrengthVal, extra_lora: $("extraLora").value || null,
      extra_lora_strength: Number($("extraLoraStrVal").value),
      custom_lora: state.model === "moss" ? ($("mossCustomLora").value || null) : null,
      custom_lora_strength: Number($("mossCustomLoraStrVal").value),
      checkpoint: state.model === "sdxl" ? ($("sdxlCkpt").value || null) : null,
      krea2_variant: state.model === "krea2" ? state.krea2Variant : undefined,
      moss_edit_enabled: editOn,
      moss_edit_refs: editOn ? editRefs : undefined,
      moss_edit_strength: editOn ? Number($("mossEditStr").value) : undefined,
      moss_edit_follow_size: editOn ? $("mossEditFollowSize").checked : undefined,
      moss_edit_fast: editOn ? !!state.mossEditFast : undefined,
      async: true
    };
    if (!editOn) {
      if (state.refB64) payload.ref_image_b64 = state.refB64;
      else if (state.refOutput) payload.ref_output_file = state.refOutput;
    }
    let d = await readJsonSafe(await apiFetch("/generate", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) }));
    if (d.ok && d.status === "running" && d.job_id) {
      let netErrs = 0;
      while (true) {
        await new Promise(r => setTimeout(r, 1500));
        try {
          const st = await readJsonSafe(await apiFetch("/generate/status?id=" + encodeURIComponent(d.job_id)));
          netErrs = 0;
          if (st.status === "running") continue;
          d = st;
          break;
        } catch (pollErr) {
          netErrs += 1;
          if (netErrs >= 6) throw pollErr;
        }
      }
    }
    if (!d.ok) { showMsg(d.error || "生成失败", "err"); return; }
    state.lastFile = d; $("resImg").src = d.image_url; $("openOrig").href = d.image_url; $("dlBtn").href = d.image_url; $("dlBtn").download = d.filename || "output.png"; $("resCard").classList.remove("hidden");
    const sizeTxt = (d.moss_edit && d.size_follows_ref) ? "跟随图1比例" : (d.width + "×" + d.height);
    const tags = [sizeTxt, d.steps + "步", "CFG " + d.cfg, (d.sampler || payload.sampler) + "/" + (d.scheduler || payload.scheduler)];
    if (d.moss_edit) tags.push((d.moss_edit_fast ? "MOSS 8步极速改图 · " : "MOSS 改图 · ") + (d.ref_count || 1) + "张参考");
    if (d.accel_used && !d.moss_edit) tags.push("加速 " + d.accel_used);
    if (d.krea2_variant) tags.push("Krea2 " + (d.krea2_variant === "raw" ? "RAW 精修" : "Turbo 速成"));
    if (d.checkpoint) tags.push("底模 " + d.checkpoint.split("/").pop());
    tags.push("Seed " + d.seed, d.elapsed + "s");
    const meta = $("resMeta"); meta.innerHTML = ""; tags.forEach(t => { const s = document.createElement("span"); s.textContent = t; meta.appendChild(s); });
    if (d.warning) showMsg(d.warning, "warn");
    loadGallery();
  } catch (e) { showMsg("请求失败：" + e.message, "err"); }
  finally { clearInterval(state.timer); btn.disabled = false; syncUI(); }
};
// --- Multi-view 3D (Hunyuan3D-2mv) JS ---
const M3D_SLOTS = [
  { key: "front", label: "正面 *" },
  { key: "left", label: "侧面/左" },
  { key: "back", label: "背面" },
  { key: "right", label: "右侧" }
];
const M3D_PRESETS = {
  fast: { label: "快速草稿", steps: 15, octree: 192, res: 3072, cfg: 7.5 },
  std: { label: "标准清晰", steps: 25, octree: 256, res: 3072, cfg: 7.5 },
  hq: { label: "精细建模", steps: 30, octree: 320, res: 4096, cfg: 7.5 },
  ultra: { label: "超精测试", steps: 40, octree: 512, res: 4096, cfg: 5.5 }
};
const T3D_PRESETS = {
  fast: { label: "快速草稿", struct_res: "32", upsample_res: 1024, remesh_res: 384, steps_struct: 8, steps_shape: 12, steps_upsample: 8, steps_tex: 8 },
  std: { label: "标准清晰", struct_res: "32", upsample_res: 1024, remesh_res: 512, steps_struct: 12, steps_shape: 16, steps_upsample: 12, steps_tex: 12 },
  hq: { label: "精细建模", struct_res: "32", upsample_res: 1536, remesh_res: 768, steps_struct: 12, steps_shape: 20, steps_upsample: 12, steps_tex: 12 },
  ultra: { label: "48GB 满血", struct_res: "32", upsample_res: 1536, remesh_res: 768, steps_struct: 16, steps_shape: 24, steps_upsample: 16, steps_tex: 16 }
};
const M3D_ENG_META = {
  pixal3d_mv: { title: "Pixal3D 多视图", icon: "👑", multiview: true, hint: "👑 Pixal3D 多视图：上传前/侧/背/右视角或三视图长图，正背面一致性最强（学术/非商用许可，正式商用请切 TRELLIS.2）。" },
  pixal3d: { title: "Pixal3D 单图", icon: "🎯", multiview: false, hint: "🎯 Pixal3D 单图：MoGe-2 自动估计视角 + 像素对齐重建，正面还原度极高（学术/非商用许可）。" },
  trellis2: { title: "TRELLIS.2", icon: "💎", multiview: false, hint: "💎 TRELLIS.2 (MIT)：微软开源 4B 原生 3D + O-Voxel PBR 材质，MIT 可商用，游戏资产首选！" },
  hy3d_mv: { title: "Hy3D-2mv 白模", icon: "🧩", multiview: true, hint: "🧩 Hunyuan3D-2mv（旧版兜底）：独立白模管线，可配 Hy3D-2.1 Paint 重上色；复杂二次元造型建议优先用 Pixal3D / TRELLIS.2。" }
};
const show3dMsg = (txt, kind = "err") => { const el = $("m3dMsg"); if (!el) return; el.className = txt ? "msg " + kind : "msg"; el.textContent = txt; };
function stop3dDlPoll() { if (state.m3dDlTimer) { clearInterval(state.m3dDlTimer); state.m3dDlTimer = null; } }
function drawPadWhiteSquare(imgEl, sx, sy, sw, sh, outSize = 1024) {
  const cv = document.createElement("canvas");
  cv.width = outSize; cv.height = outSize;
  const ctx = cv.getContext("2d");
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, outSize, outSize);
  const pad = Math.round(outSize * 0.06);
  const avail = outSize - pad * 2;
  const scale = Math.min(avail / Math.max(1, sw), avail / Math.max(1, sh));
  const dw = Math.max(1, Math.round(sw * scale)), dh = Math.max(1, Math.round(sh * scale));
  const dx = Math.round((outSize - dw) / 2), dy = Math.round((outSize - dh) / 2);
  ctx.drawImage(imgEl, sx, sy, sw, sh, dx, dy, dw, dh);
  return cv.toDataURL("image/png");
}
function loadImageFromFile(file) {
  return new Promise((resolve, reject) => {
    const rd = new FileReader();
    rd.onerror = () => reject(new Error("读取图片失败"));
    rd.onload = () => {
      const im = new Image();
      im.onerror = () => reject(new Error("解析图片失败"));
      im.onload = () => resolve(im);
      im.src = rd.result;
    };
    rd.readAsDataURL(file);
  });
}
function loadModelViewerScript() {
  if (window.customElements && window.customElements.get("model-viewer")) return Promise.resolve(true);
  if (state.m3dViewerPromise) return state.m3dViewerPromise;
  const sources = [];
  if (state.m3dViewerLocal) sources.push("/static/model-viewer.min.js");
  sources.push("https://cdn.jsdelivr.net/npm/@google/model-viewer@4.4.0/dist/model-viewer.min.js");
  const p = (async () => {
    for (const src of sources) {
      try {
        await new Promise((resolve, reject) => {
          const s = document.createElement("script");
          s.type = "module";
          s.src = src;
          const timer = setTimeout(() => { s.remove(); reject(new Error("timeout")); }, 10000);
          s.onload = () => { clearTimeout(timer); resolve(); };
          s.onerror = () => { clearTimeout(timer); s.remove(); reject(new Error("load error")); };
          document.head.appendChild(s);
        });
        await new Promise(r => setTimeout(r, 80));
        if (window.customElements && window.customElements.get("model-viewer")) return true;
      } catch (_) {}
    }
    state.m3dViewerPromise = null;
    return false;
  })();
  state.m3dViewerPromise = p;
  return p;
}
function build3dPreviewUrl(baseUrl, vm) {
  if (!baseUrl) return "";
  let u = baseUrl + (baseUrl.includes("?") ? "&inline=1" : "?inline=1");
  if (vm === "unlit") u += "&unlit=1";
  else if (vm === "clay") u += "&clay=1";
  return u;
}
function sync3dViewModeBtns() {
  const vm = state.m3dViewMode || "pbr";
  document.querySelectorAll("#m3dViewModeSeg button").forEach(b => b.classList.toggle("active", b.dataset.vm === vm));
}
async function open3dPreview(item, keepMode = false) {
  if (!item || !item.url) return;
  if (!keepMode && !state.m3dViewMode) state.m3dViewMode = "pbr";
  const seq = (state.m3dPreviewSeq = (state.m3dPreviewSeq || 0) + 1);
  const card = $("m3dResCard");
  card.classList.remove("hidden");
  $("m3dResTitle").textContent = "👁️ 3D 交互预览";
  $("m3dResSize").textContent = fmtSize(item.size || 0);
  $("m3dResName").textContent = item.filename || item.name || "model.glb";
  $("m3dResDl").href = item.url;
  $("m3dResDl").download = item.filename || "model.glb";
  state.m3dCurrentBaseUrl = item.url;
  state.m3dCurrentName = item.name || item.filename || "";
  const vm = state.m3dViewMode || "pbr";
  state.m3dCurrentUrl = build3dPreviewUrl(item.url, vm);
  sync3dViewModeBtns();
  const meta = $("m3dResMeta");
  meta.innerHTML = "";
  const tags = item.tags || [];
  tags.forEach(t => { const s = document.createElement("span"); s.textContent = t; meta.appendChild(s); });
  const box = $("m3dViewerBox"), fb = $("m3dViewerFallback"), msg = $("m3dViewerMsg");
  box.querySelectorAll("model-viewer").forEach(el => el.remove());
  fb.classList.remove("hidden");
  msg.textContent = "正在加载内置 3D 预览引擎...";
  const ok = await loadModelViewerScript();
  if (seq !== state.m3dPreviewSeq) return;
  if (!ok) {
    msg.textContent = "当前网络无法加载内置 3D 预览引擎，可直接点下方「下载 .glb」或拖进 3dviewer.net 预览～";
    return;
  }
  box.querySelectorAll("model-viewer").forEach(el => el.remove());
  const mv = document.createElement("model-viewer");
  mv.setAttribute("src", state.m3dCurrentUrl);
  mv.setAttribute("camera-controls", "");
  mv.setAttribute("touch-action", "pan-y");
  mv.setAttribute("tone-mapping", "neutral");
  mv.setAttribute("shadow-intensity", vm === "unlit" ? "0" : (vm === "clay" ? "0.6" : "0.85"));
  mv.setAttribute("exposure", "1.0");
  mv.setAttribute("environment-image", "neutral");
  if (state.m3dAutoRot) mv.setAttribute("auto-rotate", "");
  mv.style.width = "100%";
  mv.style.height = "100%";
  mv.addEventListener("load", () => { if (seq === state.m3dPreviewSeq) fb.classList.add("hidden"); });
  mv.addEventListener("error", () => {
    if (seq !== state.m3dPreviewSeq) return;
    mv.remove();
    fb.classList.remove("hidden");
    msg.textContent = "模型在浏览器内渲染失败（可能是面数太大或 WebGL 限制），请点下方「下载 .glb」用 Blender/Godot 或 3dviewer.net 查看～";
  });
  box.appendChild(mv);
  msg.textContent = "正在拉取并解析 .glb 模型（大文件请稍候几秒）...";
  card.scrollIntoView({ behavior: "smooth", block: "nearest" });
}
$("m3dViewModeSeg").onclick = e => {
  const b = e.target.closest("button[data-vm]"); if (!b) return;
  const vm = b.dataset.vm;
  if (state.m3dViewMode === vm) return;
  state.m3dViewMode = vm;
  sync3dViewModeBtns();
  const mv = $("m3dViewerBox").querySelector("model-viewer");
  if (mv && state.m3dCurrentBaseUrl) {
    const nextUrl = build3dPreviewUrl(state.m3dCurrentBaseUrl, vm);
    state.m3dCurrentUrl = nextUrl;
    mv.setAttribute("shadow-intensity", vm === "unlit" ? "0" : (vm === "clay" ? "0.6" : "0.85"));
    mv.setAttribute("src", nextUrl);
  } else if (state.m3dCurrentBaseUrl) {
    open3dPreview({ url: state.m3dCurrentBaseUrl, name: state.m3dCurrentName, filename: $("m3dResName").textContent || "model.glb", size: 0, tags: [] }, true);
  }
};
$("m3dAutoRotBtn").onclick = () => {
  state.m3dAutoRot = !state.m3dAutoRot;
  $("m3dAutoRotBtn").textContent = "🔄 自动旋转: " + (state.m3dAutoRot ? "开" : "关");
  const mv = $("m3dViewerBox").querySelector("model-viewer");
  if (mv) { if (state.m3dAutoRot) mv.setAttribute("auto-rotate", ""); else mv.removeAttribute("auto-rotate"); }
};
$("m3dResetCamBtn").onclick = () => {
  const mv = $("m3dViewerBox").querySelector("model-viewer");
  if (mv && typeof mv.resetTurntableRotation === "function") {
    mv.cameraOrbit = "auto auto auto";
    mv.cameraTarget = "auto auto auto";
    mv.resetTurntableRotation();
  }
};
function renderM3dGrid() {
  const grid = $("m3dGrid"); if (!grid) return;
  const engMeta = M3D_ENG_META[state.m3dEngine] || M3D_ENG_META.pixal3d_mv;
  const slots = engMeta.multiview ? M3D_SLOTS : [M3D_SLOTS[0]];
  grid.className = engMeta.multiview ? "edit-grid" : "m3d-single-grid";
  grid.innerHTML = "";
  let cnt = 0;
  for (const s of slots) {
    const dataUrl = state.m3dViews[s.key];
    if (dataUrl) cnt += 1;
    const slot = document.createElement("div");
    slot.className = "edit-slot" + (dataUrl ? " filled" : "");
    const tag = document.createElement("span");
    tag.className = "edit-tag"; tag.textContent = engMeta.multiview ? s.label : "参考图";
    slot.appendChild(tag);
    if (dataUrl) {
      const im = document.createElement("img");
      im.src = dataUrl; im.alt = s.label;
      slot.appendChild(im);
      const del = document.createElement("button");
      del.type = "button"; del.className = "edit-del"; del.textContent = "×";
      del.onclick = ev => { ev.preventDefault(); ev.stopPropagation(); state.m3dViews[s.key] = null; renderM3dGrid(); };
      slot.appendChild(del);
    } else {
      const plus = document.createElement("span"); plus.className = "edit-plus"; plus.textContent = "+";
      const hint = document.createElement("span"); hint.textContent = s.key === "front" ? "必传" : "可选"; hint.style.marginTop = "2px";
      slot.appendChild(plus); slot.appendChild(hint);
    }
    const inp = document.createElement("input");
    inp.type = "file"; inp.accept = "image/*";
    inp.onchange = async ev => {
      const f = ev.target.files && ev.target.files[0]; if (!f) return;
      try {
        const im = await loadImageFromFile(f);
        state.m3dViews[s.key] = drawPadWhiteSquare(im, 0, 0, im.naturalWidth || im.width, im.naturalHeight || im.height, 1024);
        renderM3dGrid();
      } catch (err) {
        show3dMsg("图片处理失败：" + err.message, "err");
      }
    };
    slot.appendChild(inp);
    grid.appendChild(slot);
  }
  const sub = $("m3dSlotSub");
  if (sub) {
    sub.textContent = engMeta.multiview
      ? (state.m3dViews.front ? ("已传 " + cnt + " 个视角") : "至少传「正面」")
      : (state.m3dViews.front ? "已就绪" : "上传 1 张清晰主体图");
  }
}
function render3dList(files) {
  const box = $("m3dListBox"), cnt = $("m3dListCount");
  const list = files || [];
  if (cnt) cnt.textContent = list.length + " 个";
  if (!box) return;
  if (!list.length) {
    box.innerHTML = '<div class="empty">还没有 3D 模型，传图开始建模吧～</div>';
    return;
  }
  box.innerHTML = "";
  list.forEach(it => {
    const row = document.createElement("div"); row.className = "lora-row";
    const info = document.createElement("div"); info.className = "lora-info";
    const nm = document.createElement("div"); nm.className = "lora-name"; nm.textContent = it.filename;
    const sub = document.createElement("div"); sub.className = "lora-sub";
    const s1 = document.createElement("span"); s1.textContent = fmtSize(it.size);
    const s2 = document.createElement("span"); s2.textContent = new Date((it.mtime || 0) * 1000).toLocaleString();
    sub.appendChild(s1); sub.appendChild(s2);
    info.appendChild(nm); info.appendChild(sub);
    const acts = document.createElement("div"); acts.className = "lora-acts";
    const pv = document.createElement("button"); pv.type = "button"; pv.className = "btn-sm m3d-row-btn"; pv.textContent = "👁️ 预览";
    pv.onclick = () => open3dPreview({ url: it.url, name: it.name, filename: it.filename, size: it.size, tags: [fmtSize(it.size)] });
    const rf = document.createElement("button"); rf.type = "button"; rf.className = "btn-sm m3d-row-btn"; rf.textContent = "💎 精修";
    rf.onclick = () => handoff3dModel(it.name, "refine");
    const rt = document.createElement("button"); rt.type = "button"; rt.className = "btn-sm m3d-row-btn"; rt.textContent = "🎨 重绘";
    rt.onclick = () => handoff3dModel(it.name, "retex");
    const dl = document.createElement("a"); dl.className = "btn-sm pri m3d-row-btn"; dl.href = it.url; dl.download = it.filename; dl.textContent = "⬇️ 下载";
    acts.appendChild(pv); acts.appendChild(rf); acts.appendChild(rt); acts.appendChild(dl);
    row.appendChild(info); row.appendChild(acts);
    box.appendChild(row);
  });
}
function update3dTaskUI(tasks) {
  const active = (tasks || []).find(t => t.status === "downloading");
  const wrap = $("m3dDlProgWrap"), bar = $("m3dDlBar"), txt = $("m3dDlTxt"), btn = $("m3dDlBtn");
  if (!wrap || !btn) return;
  if (!active) {
    const errTask = (tasks || [])[0];
    if (errTask && errTask.status === "error" && errTask.error) {
      wrap.classList.remove("hidden");
      txt.textContent = "下载失败：" + errTask.error;
    }
    btn.disabled = false;
    btn.textContent = "⬇️ 一键下载 Hunyuan3D-2mv 兜底模型 (4.93 GB)";
    stop3dDlPoll();
    return;
  }
  wrap.classList.remove("hidden");
  btn.disabled = true; btn.textContent = "下载中...";
  const pct = active.total > 0 ? Math.min(100, Math.round((active.downloaded / active.total) * 100)) : 5;
  bar.style.width = pct + "%";
  txt.textContent = "下载中 " + pct + "% · " + fmtSize(active.downloaded) + (active.total > 0 ? " / " + fmtSize(active.total) : "") + (active.speed_mbps ? " · " + Number(active.speed_mbps).toFixed(1) + " MB/s" : "");
  if (!state.m3dDlTimer) state.m3dDlTimer = setInterval(() => load3dList(true), 1200);
}
function syncM3dEngineUI(skipGridIfSame = false) {
  const eng = state.m3dEngine;
  const meta = M3D_ENG_META[eng] || M3D_ENG_META.pixal3d_mv;
  const isLegacy = eng === "hy3d_mv";
  document.querySelectorAll("#m3dEngGrid .m3d-eng").forEach(b => b.classList.toggle("active", b.dataset.eng === eng));
  $("m3dSheetCard").classList.toggle("hidden", !meta.multiview);
  $("m3dSlotsTitle").textContent = meta.multiview ? "多视角参考图" : "单图参考";
  $("m3dBgRow").classList.toggle("hidden", isLegacy);
  if ($("m3dBgHint")) $("m3dBgHint").classList.toggle("hidden", isLegacy);
  $("m3dTexModeWrap").classList.toggle("hidden", isLegacy);
  $("m3dLegacyPaintWrap").classList.toggle("hidden", !isLegacy);
  $("m3dT3dAdv").classList.toggle("hidden", isLegacy);
  $("m3dHy3dAdv").classList.toggle("hidden", !isLegacy);
  const activeQ = isLegacy ? state.m3dHy3dQuality : state.m3dQuality;
  document.querySelectorAll("#m3dPresetPills .pill").forEach(x => x.classList.toggle("active", x.dataset.q === activeQ));
  const stackEng = (state.m3dStack && state.m3dStack.engines && state.m3dStack.engines[eng]) || null;
  const hintEl = $("m3dEngHint");
  hintEl.textContent = "";
  hintEl.appendChild(document.createTextNode(meta.hint));
  if (stackEng && stackEng.missing && stackEng.missing.length) {
    hintEl.appendChild(document.createElement("br"));
    hintEl.appendChild(document.createTextNode("⚠️ 当前缺少："));
    const b = document.createElement("b");
    b.textContent = stackEng.missing.join("、");
    hintEl.appendChild(b);
  } else if (stackEng && stackEng.precision) {
    hintEl.appendChild(document.createTextNode(" · 当前权重："));
    const b = document.createElement("b");
    b.textContent = String(stackEng.precision).toUpperCase();
    hintEl.appendChild(b);
  }
  const hyReady = !(state.m3dStack && state.m3dStack.engines && state.m3dStack.engines.hy3d_mv) ? false : !!state.m3dStack.engines.hy3d_mv.ready;
  $("m3dDlWrap").classList.toggle("hidden", !(isLegacy && !hyReady));
  if (!skipGridIfSame || state.m3dLastGridEng !== eng) {
    state.m3dLastGridEng = eng;
    renderM3dGrid();
  }
  syncM3dTexUI();
  syncM3dPresetBadge();
}
function syncM3dTexUI() {
  const eng = state.m3dEngine;
  const isLegacy = eng === "hy3d_mv";
  const btn = $("m3dGenBtn");
  const texWrap = $("m3dTexSizeWrap");
  const facesWrap = $("m3dFacesWrap");
  if (isLegacy) {
    const on = !!($("m3dPaintToggle") && $("m3dPaintToggle").checked);
    if ($("m3dCleanPbrRow")) $("m3dCleanPbrRow").classList.add("hidden");
    if (texWrap) texWrap.classList.toggle("accel-off", !on);
    if (facesWrap) facesWrap.classList.toggle("accel-off", !on);
    if ($("m3dPaintHint")) $("m3dPaintHint").textContent = on ? "已开启 · 自动刷上彩色 PBR 贴图（首次自动下 ~9GB）" : "开启后直接输出带颜色的 .glb 模型";
    if (btn && !btn.disabled) btn.textContent = on ? "🎨 生成 Hy3D 彩色 3D (.glb)" : "🧩 生成 Hy3D 白模 (.glb)";
    return;
  }
  const tm = state.m3dTexMode;
  document.querySelectorAll("#m3dTexSeg button").forEach(b => b.classList.toggle("active", b.dataset.tm === tm));
  const hints = {
    native: "✨ 原生 PBR：默认烘焙 Base Color / Metallic / Roughness / Normal / AO 全套贴图；勾选下面「二次元净色」可跳过 AO 脏影与法线。",
    paint: "🎨 Hy3D-2.1 Paint 重上色：跳过原生贴图烘焙，直接用正面白底原图重刷 PBR（二次元平涂更贴脸；首次运行自动下 ~9 GB）。",
    mesh: "🧊 仅白模：跳过贴图阶段，速度最快，适合先看比例/剪影/背面结构（目标面数仍生效）。"
  };
  $("m3dTexHint").textContent = hints[tm] || hints.native;
  if ($("m3dCleanPbrRow")) $("m3dCleanPbrRow").classList.toggle("hidden", tm !== "native");
  if (texWrap) texWrap.classList.toggle("accel-off", tm === "mesh");
  if (facesWrap) facesWrap.classList.remove("accel-off");
  const meta = M3D_ENG_META[eng] || M3D_ENG_META.pixal3d_mv;
  if (btn && !btn.disabled) btn.textContent = meta.icon + " 生成 " + meta.title + (tm === "mesh" ? " 白模 (.glb)" : " 3D (.glb)");
}
function syncM3dPresetBadge(labelOverride) {
  if (state.m3dEngine === "hy3d_mv") {
    const st = Number($("m3dSteps").value) || 25, oc = Number($("m3dOctree").value) || 256, cf = Number($("m3dCfg").value) || 7.5;
    $("m3dPresetBdg").textContent = (labelOverride || (M3D_PRESETS[state.m3dHy3dQuality] || M3D_PRESETS.std).label) + " · " + st + "步 · " + oc + " · CFG " + cf;
  } else {
    const sr = $("m3dStructRes").value || "32", ur = $("m3dUpsampleRes").value || "1536", rr = $("m3dRemeshRes").value || "768";
    $("m3dPresetBdg").textContent = (labelOverride || (T3D_PRESETS[state.m3dQuality] || T3D_PRESETS.hq).label) + " · " + sr + "³ / " + ur + " / " + rr;
  }
}
function setEngDot(dotId, stId, entry, nodesOnline) {
  const dot = $(dotId), st = $(stId);
  if (!dot || !st) return;
  if (!entry) { dot.className = "dot"; st.textContent = "检测中"; return; }
  const ok = !!entry.usable;
  dot.className = ok ? "dot ok" : (entry.ready && nodesOnline ? "dot warn" : "dot");
  if (ok) st.textContent = (entry.precision ? entry.precision.toUpperCase() + " 就绪" : "已就绪");
  else if (!entry.ready) st.textContent = "缺权重";
  else st.textContent = "缺节点";
}
async function load3dList(silent = false) {
  try {
    const d = await readJsonSafe(await apiFetch("/3d/list"));
    if (!d.ok) { if (!silent) show3dMsg(d.error || "加载 3D 状态失败", "err"); return; }
    state.m3dViewerLocal = !!d.viewer_local;
    const s3d = d.stack3d || {};
    state.m3dStack = s3d;
    const engs = s3d.engines || {};
    const nodes = s3d.nodes || null;
    const nodesOnline = !!nodes;
    const verEl = $("m3dComfyVer");
    if (verEl) verEl.textContent = nodes && nodes.comfy_version ? ("ComfyUI " + nodes.comfy_version) : (nodesOnline ? "ComfyUI 在线" : "ComfyUI 离线");
    setEngDot("m3dDotP3dMv", "m3dStP3dMv", engs.pixal3d_mv, nodesOnline);
    setEngDot("m3dDotP3d", "m3dStP3d", engs.pixal3d, nodesOnline);
    setEngDot("m3dDotTr2", "m3dStTr2", engs.trellis2, nodesOnline);
    setEngDot("m3dDotHy3d", "m3dStHy3d", engs.hy3d_mv, nodesOnline);
    const shOk = !!s3d.shared_ok;
    $("m3dDotShared").className = shOk ? "dot ok" : "dot warn";
    $("m3dBdgShared").className = "badge " + (shOk ? "ok" : "warn");
    $("m3dTxtShared").textContent = shOk ? "共享VAE/DINOv3 就绪" : "缺共享VAE/DINOv3";
    const bgFileOk = !!(s3d.helpers && s3d.helpers.birefnet && s3d.helpers.birefnet.ready);
    const bgNodeOk = nodes ? !!nodes.bg_remove : false;
    const bgOk = bgFileOk && (!nodesOnline || bgNodeOk);
    $("m3dDotBg").className = bgOk ? "dot ok" : "dot warn";
    $("m3dBdgBg").className = "badge " + (bgOk ? "ok" : "warn");
    $("m3dTxtBg").textContent = bgOk ? "BiRefNet 就绪" : (!bgFileOk ? "缺 BiRefNet" : "缺抠图节点");
    const pOk = !!(nodes && nodes.hy3d_paint);
    $("m3dDotPaint").className = pOk ? "dot ok" : (nodesOnline ? "dot warn" : "dot");
    $("m3dBdgPaint").className = "badge " + (pOk ? "ok" : (nodesOnline ? "warn" : ""));
    $("m3dTxtPaint").textContent = pOk ? "Paint 重上色就绪" : (nodesOnline ? "缺 Paint 插件" : "Paint 待检测");
    $("m3dDiskBdg").textContent = "可用 " + (Number.isFinite(Number(d.disk_free_gb)) ? Number(d.disk_free_gb).toFixed(1) + " GB" : "--");
    const pro = s3d.pro || {};
    const d3d = pro.direct3d_v3 || null;
    const ut = pro.ultratex || null;
    const d3dOk = !!(d3d && d3d.usable);
    $("m3dDotD3d").className = d3dOk ? "dot ok" : (d3d && d3d.ready && nodesOnline ? "dot warn" : "dot");
    $("m3dBdgD3d").className = "badge " + (d3dOk ? "ok" : (d3d && d3d.ready && nodesOnline ? "warn" : ""));
    $("m3dTxtD3d").textContent = d3dOk ? ("V3 " + (d3d.version || "") + " " + String(d3d.precision || "").toUpperCase()).trim() + " 就绪" : (d3d && d3d.ready ? "V3 缺节点" : "V3 未部署");
    const utOk = !!(ut && ut.usable);
    $("m3dDotUt").className = utOk ? "dot ok" : (ut && ut.ready && nodesOnline ? "dot warn" : "dot");
    $("m3dBdgUt").className = "badge " + (utOk ? "ok" : (ut && ut.ready && nodesOnline ? "warn" : ""));
    $("m3dTxtUt").textContent = utOk ? ("UltraTex " + String(ut.precision || "").toUpperCase()).trim() + " 就绪" : (ut && ut.ready ? "UltraTex 缺节点" : "UltraTex 未部署");
    if ($("m3dD3dHint")) {
      const baseD3 = "对已有粗模做 512 → 1024 → 1536 级联体素精修（雕刻脸部、刘海、裙边与衣褶）。输出为无贴图白模，精修后点「🎨 重绘」用 UltraTex 上色即可！";
      $("m3dD3dHint").textContent = (d3d && d3d.missing && d3d.missing.length) ? (baseD3 + " ⚠️ 当前缺少：" + d3d.missing.join("、") + "（运行 setup_v72_pro3d.sh 部署）") : baseD3;
    }
    if ($("m3dUtHint")) {
      const baseUt = "基于 FLUX.2 Klein 9B 对已有模型做世界法线重绘并烘焙 2K/4K 贴图！二次元推荐「纯色 Albedo」（干净不脏、速度快一倍）。";
      $("m3dUtHint").textContent = (ut && ut.missing && ut.missing.length) ? (baseUt + " ⚠️ 当前缺少：" + ut.missing.join("、") + "（运行 setup_v72_pro3d.sh 部署）") : baseUt;
    }
    state.m3dFiles = d.files || [];
    syncProSrcSelects(state.m3dFiles);
    syncM3dEngineUI(true);
    render3dList(state.m3dFiles);
    update3dTaskUI(d.tasks || []);
  } catch (e) {
    if (!silent) show3dMsg("加载 3D 状态失败：" + e.message, "err");
  }
}
$("m3dEngGrid").onclick = e => {
  const b = e.target.closest(".m3d-eng"); if (!b || !b.dataset.eng) return;
  state.m3dEngine = b.dataset.eng;
  syncM3dEngineUI();
  show3dMsg("");
};
$("m3dTexSeg").onclick = e => {
  const b = e.target.closest("button[data-tm]"); if (!b) return;
  state.m3dTexMode = b.dataset.tm;
  syncM3dTexUI();
};
$("m3dPaintToggle").onchange = syncM3dTexUI;
$("m3dRefreshBtn").onclick = () => load3dList(false);
$("m3dDlBtn").onclick = async () => {
  show3dMsg("");
  $("m3dDlBtn").disabled = true; $("m3dDlBtn").textContent = "正在启动下载...";
  $("m3dDlProgWrap").classList.remove("hidden"); $("m3dDlBar").style.width = "2%"; $("m3dDlTxt").textContent = "连接镜像站...";
  try {
    const d = await readJsonSafe(await apiFetch("/3d/download", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" }));
    if (!d.ok) { show3dMsg(d.error || "启动下载失败", "err"); $("m3dDlBtn").disabled = false; $("m3dDlBtn").textContent = "⬇️ 一键下载 Hunyuan3D-2mv 兜底模型 (4.93 GB)"; return; }
    if (!state.m3dDlTimer) state.m3dDlTimer = setInterval(() => load3dList(true), 1200);
  } catch (e) {
    show3dMsg("下载请求失败：" + e.message, "err");
    $("m3dDlBtn").disabled = false; $("m3dDlBtn").textContent = "⬇️ 一键下载 Hunyuan3D-2mv 兜底模型 (4.93 GB)";
  }
};
$("m3dSheetInput").onchange = async e => {
  const f = e.target.files && e.target.files[0]; if (!f) return;
  try {
    const im = await loadImageFromFile(f);
    const W = im.naturalWidth || im.width, H = im.naturalHeight || im.height;
    const third = Math.floor(W / 3);
    state.m3dViews.front = drawPadWhiteSquare(im, 0, 0, third, H, 1024);
    state.m3dViews.left = drawPadWhiteSquare(im, third, 0, third, H, 1024);
    state.m3dViews.back = drawPadWhiteSquare(im, third * 2, 0, W - third * 2, H, 1024);
    renderM3dGrid();
    show3dMsg("已自动切好三瓣并补成正方形！请确认 正面 / 侧面 / 背面 顺序对不对，不对就点「交换」～", "ok");
  } catch (err) {
    show3dMsg("切图失败：" + err.message, "err");
  } finally {
    e.target.value = "";
  }
};
$("m3dSwapLB").onclick = () => { const t = state.m3dViews.left; state.m3dViews.left = state.m3dViews.back; state.m3dViews.back = t; renderM3dGrid(); };
$("m3dSwapFB").onclick = () => { const t = state.m3dViews.front; state.m3dViews.front = state.m3dViews.back; state.m3dViews.back = t; renderM3dGrid(); };
$("m3dClearAll").onclick = () => { state.m3dViews = { front: null, left: null, back: null, right: null }; renderM3dGrid(); show3dMsg(""); };
$("m3dPresetPills").onclick = e => {
  const b = e.target.closest(".pill"); if (!b || !b.dataset.q) return;
  const q = b.dataset.q;
  document.querySelectorAll("#m3dPresetPills .pill").forEach(x => x.classList.toggle("active", x === b));
  if (state.m3dEngine === "hy3d_mv") {
    state.m3dHy3dQuality = q;
    const p = M3D_PRESETS[q] || M3D_PRESETS.std;
    $("m3dSteps").value = String(p.steps);
    $("m3dOctree").value = String(p.octree);
    $("m3dCfg").value = String(p.cfg);
    syncM3dPresetBadge(p.label);
  } else {
    state.m3dQuality = q;
    const p = T3D_PRESETS[q] || T3D_PRESETS.hq;
    $("m3dStructRes").value = p.struct_res;
    $("m3dUpsampleRes").value = String(p.upsample_res);
    $("m3dRemeshRes").value = String(p.remesh_res);
    syncM3dPresetBadge(p.label);
  }
};
["m3dStructRes", "m3dUpsampleRes", "m3dRemeshRes", "m3dSteps", "m3dOctree", "m3dCfg"].forEach(id => {
  const el = $(id);
  if (el) el.onchange = () => syncM3dPresetBadge("自定义");
});
function set3dBtnsDisabled(disabled) {
  ["m3dGenBtn", "m3dRefRunBtn", "m3dUtRunBtn"].forEach(id => { const el = $(id); if (el) el.disabled = !!disabled; });
}
$("m3dGenBtn").onclick = async () => {
  if (state.m3dBusy) { show3dMsg("当前已有 3D 任务在运行中，请等待完成再启动下一个～", "err"); return; }
  show3dMsg("");
  const eng = state.m3dEngine;
  const engMeta = M3D_ENG_META[eng] || M3D_ENG_META.pixal3d_mv;
  if (!state.m3dViews.front) { show3dMsg(engMeta.multiview ? "请至少上传「正面」参考图（或点上面一键切三视图长图）。" : "请先上传 1 张清晰参考图。", "err"); return; }
  const isLegacy = eng === "hy3d_mv";
  const btn = $("m3dGenBtn"), t0 = Date.now();
  const labelRun = isLegacy ? ($("m3dPaintToggle").checked ? "建模+上色中... " : "建模中... ") : (state.m3dTexMode === "mesh" ? "建模白模中... " : "3D 建模+贴图中... ");
  state.m3dBusy = true;
  set3dBtnsDisabled(true); btn.textContent = labelRun + "0s";
  if (state.m3dTimer) clearInterval(state.m3dTimer);
  state.m3dTimer = setInterval(() => { btn.textContent = labelRun + Math.floor((Date.now() - t0) / 1000) + "s"; }, 500);
  try {
    const views = {};
    const slotKeys = engMeta.multiview ? ["front", "left", "back", "right"] : ["front"];
    for (const k of slotKeys) { if (state.m3dViews[k]) views[k] = state.m3dViews[k]; }
    let payload;
    if (isLegacy) {
      const p = M3D_PRESETS[state.m3dHy3dQuality] || M3D_PRESETS.std;
      const effOctree = Number($("m3dOctree").value) || p.octree;
      payload = {
        engine: "hy3d_mv",
        views,
        steps: Number($("m3dSteps").value) || p.steps,
        octree_resolution: effOctree,
        resolution: effOctree >= 320 ? 4096 : p.res,
        cfg: Number($("m3dCfg").value) || p.cfg || 7.5,
        seed: $("m3dSeed").value === "" ? -1 : Number($("m3dSeed").value),
        paint_enabled: !!$("m3dPaintToggle").checked,
        texture_size: Number($("m3dTexSize").value) || 2048,
        target_faces: Number($("m3dFaces").value),
        async: true
      };
    } else {
      const p = T3D_PRESETS[state.m3dQuality] || T3D_PRESETS.hq;
      payload = {
        engine: eng,
        views,
        quality: state.m3dQuality,
        texture_mode: state.m3dTexMode,
        texture_size: Number($("m3dTexSize").value) || 2048,
        target_faces: Number($("m3dFaces").value),
        bg_remove: !!$("m3dBgRemove").checked,
        clean_pbr: !!($("m3dCleanPbr") && $("m3dCleanPbr").checked),
        fov: Number($("m3dFov").value) || 20,
        struct_res: $("m3dStructRes").value || p.struct_res,
        upsample_res: Number($("m3dUpsampleRes").value) || p.upsample_res,
        remesh_res: Number($("m3dRemeshRes").value) || p.remesh_res,
        steps_struct: p.steps_struct,
        steps_shape: p.steps_shape,
        steps_upsample: p.steps_upsample,
        steps_tex: p.steps_tex,
        seed: $("m3dSeed").value === "" ? -1 : Number($("m3dSeed").value),
        async: true
      };
    }
    let d = await readJsonSafe(await apiFetch("/3d/generate", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) }));
    if (d.ok && d.status === "running" && d.job_id) {
      let netErrs = 0;
      while (true) {
        await new Promise(r => setTimeout(r, 1500));
        try {
          const st = await readJsonSafe(await apiFetch("/generate/status?id=" + encodeURIComponent(d.job_id)));
          netErrs = 0;
          if (st.status === "running") continue;
          d = st;
          break;
        } catch (pollErr) {
          netErrs += 1;
          if (netErrs >= 6) throw pollErr;
        }
      }
    }
    if (!d.ok) { show3dMsg(d.error || "3D 生成失败", "err"); return; }
    const tags = [engMeta.title];
    if (d.precision) tags.push(String(d.precision).toUpperCase());
    tags.push((d.views || []).length + " 视角");
    if (isLegacy) {
      tags.push(d.steps + "步", "CFG " + d.cfg, "精度 " + d.octree_resolution);
    } else {
      tags.push(d.struct_res + "³/" + d.upsample_res + "/" + d.remesh_res);
    }
    if (d.texture_mode === "paint" || (isLegacy && d.painted)) tags.push("🎨 Paint " + (d.texture_size || 2048));
    else if (d.texture_mode === "native") tags.push((d.clean_pbr ? "✨ 净色 " : "✨ PBR ") + (d.texture_size || 2048));
    else tags.push("🧊 白模");
    if (d.target_faces > 0) tags.push(d.target_faces + " 面");
    tags.push("Seed " + d.seed, d.elapsed + "s");
    show3dMsg("3D 模型生成成功！已自动加载下方预览，也可直接下载 .glb～", "ok");
    await open3dPreview({ url: d.url, name: d.name, filename: d.filename || "model.glb", size: d.size || 0, tags });
    load3dList(true);
  } catch (e) {
    show3dMsg("请求失败：" + e.message, "err");
  } finally {
    if (state.m3dTimer) { clearInterval(state.m3dTimer); state.m3dTimer = null; }
    state.m3dBusy = false; set3dBtnsDisabled(false); syncM3dTexUI();
  }
};
const PRO_VIEW_SLOTS = [
  { key: "front", label: "正面" },
  { key: "left", label: "左侧" },
  { key: "back", label: "背面" },
  { key: "right", label: "右侧" },
  { key: "top", label: "顶视" }
];
function switch3dMode(mode) {
  const m = (mode === "refine" || mode === "retex") ? mode : "gen";
  state.m3dMode = m;
  document.querySelectorAll("#m3dModeTabs button").forEach(b => b.classList.toggle("active", b.dataset.mode === m));
  $("m3dPanelGen").classList.toggle("hidden", m !== "gen");
  $("m3dPanelRefine").classList.toggle("hidden", m !== "refine");
  $("m3dPanelRetex").classList.toggle("hidden", m !== "retex");
  if (m === "refine") {
    if (!state.m3dRefViews.front && state.m3dViews.front) state.m3dRefViews.front = state.m3dViews.front;
    renderProViewGrid("m3dRefViewGrid", state.m3dRefViews);
  } else if (m === "retex") {
    if (!state.m3dUtViews.front && state.m3dViews.front) state.m3dUtViews.front = state.m3dViews.front;
    renderProViewGrid("m3dUtViewGrid", state.m3dUtViews);
  }
  show3dMsg("");
}
function syncProSrcMeta(selId) {
  const sel = $(selId); if (!sel) return;
  const v = sel.value;
  if (selId === "m3dRefSrcSel") {
    if (!state.m3dRefUpload && $("m3dRefSrcMeta")) $("m3dRefSrcMeta").textContent = v ? ("已选服务器模型：" + v) : "未选择本地文件";
  } else {
    if (!state.m3dUtUpload && $("m3dUtSrcMeta")) $("m3dUtSrcMeta").textContent = v ? ("已选服务器模型：" + v) : "未选择本地文件";
    if (!state.m3dUtUpload && v && $("m3dUtAutoUnwrap")) {
      const low = v.toLowerCase();
      $("m3dUtAutoUnwrap").checked = low.includes("direct3d") || low.includes("_mesh");
    }
  }
}
function syncProSrcSelects(files) {
  const list = files || [];
  ["m3dRefSrcSel", "m3dUtSrcSel"].forEach(id => {
    const sel = $(id); if (!sel) return;
    const prev = sel.value;
    sel.innerHTML = "";
    const def = document.createElement("option");
    def.value = ""; def.textContent = list.length ? "-- 请选择服务器已有 .glb --" : "-- 暂无服务器 .glb（可下方上传） --";
    sel.appendChild(def);
    list.forEach(it => {
      const opt = document.createElement("option");
      opt.value = it.name;
      opt.textContent = it.filename + " (" + fmtSize(it.size) + ")";
      sel.appendChild(opt);
    });
    if (prev && list.some(x => x.name === prev)) sel.value = prev;
    else if (!prev && list.length) sel.value = list[0].name;
    syncProSrcMeta(id);
  });
}
function renderProViewGrid(gridId, viewObj) {
  const grid = $(gridId); if (!grid) return;
  grid.innerHTML = "";
  PRO_VIEW_SLOTS.forEach(s => {
    const dataUrl = viewObj[s.key];
    const slot = document.createElement("div");
    slot.className = "edit-slot" + (dataUrl ? " filled" : "");
    const tag = document.createElement("span");
    tag.className = "edit-tag"; tag.textContent = s.label;
    slot.appendChild(tag);
    if (dataUrl) {
      const im = document.createElement("img");
      im.src = dataUrl; im.alt = s.label;
      slot.appendChild(im);
      const del = document.createElement("button");
      del.type = "button"; del.className = "edit-del"; del.textContent = "×";
      del.onclick = ev => { ev.preventDefault(); ev.stopPropagation(); viewObj[s.key] = null; renderProViewGrid(gridId, viewObj); };
      slot.appendChild(del);
    } else {
      const plus = document.createElement("span"); plus.className = "edit-plus"; plus.textContent = "+";
      const hint = document.createElement("span"); hint.textContent = s.key === "front" ? "必传" : "可选"; hint.style.fontSize = "10.5px";
      slot.appendChild(plus); slot.appendChild(hint);
    }
    const inp = document.createElement("input");
    inp.type = "file"; inp.accept = "image/*";
    inp.onchange = async ev => {
      const f = ev.target.files && ev.target.files[0]; if (!f) return;
      try {
        const im = await loadImageFromFile(f);
        viewObj[s.key] = drawPadWhiteSquare(im, 0, 0, im.naturalWidth || im.width, im.naturalHeight || im.height, 1024);
        renderProViewGrid(gridId, viewObj);
      } catch (err) {
        show3dMsg("图片处理失败：" + err.message, "err");
      } finally {
        ev.target.value = "";
      }
    };
    slot.appendChild(inp);
    grid.appendChild(slot);
  });
}
function handoff3dModel(relName, targetMode) {
  if (!relName) return;
  const selId = targetMode === "refine" ? "m3dRefSrcSel" : "m3dUtSrcSel";
  const sel = $(selId);
  if (sel) {
    if (![...sel.options].some(o => o.value === relName)) {
      const opt = document.createElement("option");
      opt.value = relName; opt.textContent = relName;
      sel.appendChild(opt);
    }
    sel.value = relName;
  }
  if (targetMode === "refine") state.m3dRefUpload = null;
  else state.m3dUtUpload = null;
  syncProSrcMeta(selId);
  // Carry over any empty front/left/back/right view slots from Gen tab
  const dstViews = targetMode === "refine" ? state.m3dRefViews : state.m3dUtViews;
  ["front", "left", "back", "right"].forEach(k => { if (!dstViews[k] && state.m3dViews[k]) dstViews[k] = state.m3dViews[k]; });
  switch3dMode(targetMode);
  const el = targetMode === "refine" ? $("m3dPanelRefine") : $("m3dPanelRetex");
  if (el) el.scrollIntoView({ behavior: "smooth", block: "start" });
  show3dMsg("已将 " + relName + " 载入" + (targetMode === "refine" ? " Direct3D-V3 精修" : " UltraTex 重绘") + "！确认参考图后点击底部按钮开跑～", "ok");
}
function bindProMeshInput(inputId, metaId, storeKey) {
  const el = $(inputId); if (!el) return;
  el.onchange = async e => {
    const f = e.target.files && e.target.files[0]; if (!f) return;
    if (f.size > 32 * 1024 * 1024) {
      show3dMsg("模型文件超过 32 MB 上限，请先减面或直接选服务器已有模型。", "err");
      e.target.value = "";
      return;
    }
    try {
      const b64 = await new Promise((resolve, reject) => {
        const rd = new FileReader();
        rd.onerror = () => reject(new Error("读取模型失败"));
        rd.onload = () => resolve(String(rd.result || ""));
        rd.readAsDataURL(f);
      });
      state[storeKey] = { filename: f.name, size: f.size, data: b64 };
      if ($(metaId)) $(metaId).textContent = "已选本地文件：" + f.name + " (" + fmtSize(f.size) + ")";
      show3dMsg("已载入本地模型：" + f.name + "，记得补全「正面」参考图～", "ok");
    } catch (err) {
      show3dMsg("模型读取失败：" + err.message, "err");
    } finally {
      e.target.value = "";
    }
  };
}
async function submitPro3dJob(endpoint, btnId, runLabel, idleLabel, payload, tagBuilder) {
  if (state.m3dBusy) { show3dMsg("当前已有 3D 任务在运行中，请等待完成再启动下一个～", "err"); return; }
  show3dMsg("");
  const btn = $(btnId), t0 = Date.now();
  state.m3dBusy = true;
  set3dBtnsDisabled(true); btn.textContent = runLabel + " 0s";
  if (state.m3dTimer) clearInterval(state.m3dTimer);
  state.m3dTimer = setInterval(() => { btn.textContent = runLabel + " " + Math.floor((Date.now() - t0) / 1000) + "s"; }, 500);
  try {
    let d = await readJsonSafe(await apiFetch(endpoint, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) }));
    if (d.ok && d.status === "running" && d.job_id) {
      let netErrs = 0;
      while (true) {
        await new Promise(r => setTimeout(r, 1500));
        try {
          const st = await readJsonSafe(await apiFetch("/generate/status?id=" + encodeURIComponent(d.job_id)));
          netErrs = 0;
          if (st.status === "running") continue;
          d = st;
          break;
        } catch (pollErr) {
          netErrs += 1;
          if (netErrs >= 6) throw pollErr;
        }
      }
    }
    if (!d.ok) { show3dMsg(d.error || "任务失败", "err"); return; }
    show3dMsg("处理完成！已自动载入下方 3D 预览，可直接切「白模/纯色」检视或继续下一步～", "ok");
    await open3dPreview({ url: d.url, name: d.name, filename: d.filename || "model.glb", size: d.size || 0, tags: tagBuilder(d) });
    load3dList(true);
  } catch (e) {
    show3dMsg("请求失败：" + e.message, "err");
  } finally {
    if (state.m3dTimer) { clearInterval(state.m3dTimer); state.m3dTimer = null; }
    state.m3dBusy = false; set3dBtnsDisabled(false); btn.textContent = idleLabel;
  }
}
$("m3dModeTabs").onclick = e => { const b = e.target.closest("button[data-mode]"); if (b) switch3dMode(b.dataset.mode); };
$("m3dSendRefineBtn").onclick = () => handoff3dModel(state.m3dCurrentName, "refine");
$("m3dSendRetexBtn").onclick = () => handoff3dModel(state.m3dCurrentName, "retex");
bindProMeshInput("m3dRefFileInput", "m3dRefSrcMeta", "m3dRefUpload");
bindProMeshInput("m3dUtFileInput", "m3dUtSrcMeta", "m3dUtUpload");
$("m3dRefSrcSel").onchange = () => { state.m3dRefUpload = null; syncProSrcMeta("m3dRefSrcSel"); };
$("m3dUtSrcSel").onchange = () => { state.m3dUtUpload = null; syncProSrcMeta("m3dUtSrcSel"); };
$("m3dRefRunBtn").onclick = () => {
  const srcVal = $("m3dRefSrcSel").value;
  if (!state.m3dRefUpload && !srcVal) { show3dMsg("请先选择一个要精修的 .glb 模型，或上传本地模型。", "err"); return; }
  if (!state.m3dRefViews.front) { show3dMsg("Direct3D-V3 精修请至少上传「正面」参考图。", "err"); return; }
  const views = {};
  Object.keys(state.m3dRefViews).forEach(k => { if (state.m3dRefViews[k]) views[k] = state.m3dRefViews[k]; });
  const payload = {
    source_glb: state.m3dRefUpload ? "" : srcVal,
    source_glb_b64: state.m3dRefUpload ? state.m3dRefUpload.data : "",
    source_filename: state.m3dRefUpload ? state.m3dRefUpload.filename : "",
    views,
    stage_max: $("m3dRefStage").value || "1536",
    remesh_res: Number($("m3dRefRemesh").value) || 384,
    target_faces: Number($("m3dRefFaces").value),
    steps: Number($("m3dRefSteps").value) || 15,
    cfg_override: Number($("m3dRefCfg").value) || 4.0,
    bg_remove: !!$("m3dRefBgRemove").checked,
    seed: $("m3dRefSeed").value === "" ? 2026 : Number($("m3dRefSeed").value),
    async: true
  };
  submitPro3dJob(
    "/3d/refine", "m3dRefRunBtn", "V3 精修中...", "💎 启动 Direct3D-V3 1.1 几何精修 (.glb)", payload,
    d => ["Direct3D-V3 " + (d.version || ""), String(d.precision || "").toUpperCase(), (d.stages_run || []).join("→"), "Remesh " + d.remesh_res, d.target_faces > 0 ? (d.target_faces + " 面") : "原面数", d.elapsed + "s"].filter(Boolean)
  );
};
$("m3dUtRunBtn").onclick = () => {
  const srcVal = $("m3dUtSrcSel").value;
  if (!state.m3dUtUpload && !srcVal) { show3dMsg("请先选择一个要重绘贴图的 .glb 模型，或上传本地模型。", "err"); return; }
  if (!state.m3dUtViews.front) { show3dMsg("UltraTex 重绘贴图请至少上传「正面」参考图。", "err"); return; }
  const orbitMode = $("m3dUtOrbit").value || "6";
  const allowKeys = orbitMode === "4" ? ["front", "right", "back", "left"] : ["front", "right", "back", "left", "top"];
  const views = {};
  allowKeys.forEach(k => { if (state.m3dUtViews[k]) views[k] = state.m3dUtViews[k]; });
  const payload = {
    source_glb: state.m3dUtUpload ? "" : srcVal,
    source_glb_b64: state.m3dUtUpload ? state.m3dUtUpload.data : "",
    source_filename: state.m3dUtUpload ? state.m3dUtUpload.filename : "",
    views,
    orbit_mode: orbitMode,
    render_res: Number($("m3dUtRenderRes").value) || 1024,
    texture_size: Number($("m3dUtTexSize").value) || 4096,
    pbr_mode: $("m3dUtMode").value || "albedo",
    auto_unwrap: !!$("m3dUtAutoUnwrap").checked,
    bg_remove: !!$("m3dUtBgRemove").checked,
    fill_unseen: !!$("m3dUtFillUnseen").checked,
    blend_exponent: Number($("m3dUtBlend").value) || 4.0,
    steps_albedo: Number($("m3dUtStepsAlb").value) || 4,
    steps_mr: Number($("m3dUtStepsMr").value) || 8,
    use_sparse_attn: !!$("m3dUtSparse").checked,
    seed: $("m3dUtSeed").value === "" ? 1 : Number($("m3dUtSeed").value),
    async: true
  };
  submitPro3dJob(
    "/3d/retex", "m3dUtRunBtn", "UltraTex 重绘中...", "🎨 启动 UltraTex 2K/4K 重绘贴图 (.glb)", payload,
    d => ["UltraTex", String(d.precision || "").toUpperCase(), d.pbr_mode === "pbr" ? "全套 PBR" : "纯色 Albedo", (d.orbit_views || 6) + "视角", (d.texture_size || 4096) + "px", d.elapsed + "s"].filter(Boolean)
  );
};
renderMossEditGrid(); renderProViewGrid("m3dRefViewGrid", state.m3dRefViews); renderProViewGrid("m3dUtViewGrid", state.m3dUtViews); syncUI(); syncM3dEngineUI(); switchView(state.defaultView || "3d"); loadModels(); loadGallery();
</script>
</body>
</html>
"""


def _render_main_html() -> bytes:
    enabled = _auth_enabled()
    html = HTML_PAGE.replace("/*__AUTH_ENABLED__*/false", "true" if enabled else "false")
    html = html.replace('/*__DEFAULT_VIEW__*/"3d"', json.dumps(DEFAULT_VIEW))
    html = html.replace("__AUTH_BTN_CLS__", "" if enabled else "hidden")
    html = html.replace("__NOPASS_CLS__", "hidden" if enabled else "")
    return html.encode("utf-8")


# ---------------------------------------------------------------------------
# HTTP server handler
# ---------------------------------------------------------------------------

class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: Any) -> None:
        return

    def _send_json(self, code: int, obj: Any, extra_headers: dict[str, str] | None = None) -> None:
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def _send_bytes(self, code: int, data: bytes, ctype: str, cache: str | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        if cache:
            self.send_header("Cache-Control", cache)
        self.end_headers()
        self.wfile.write(data)

    def _read_body(self, max_bytes: int = MAX_BODY_BYTES) -> bytes:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            raise ValueError("无效的 Content-Length") from exc
        if length <= 0 or length > max_bytes:
            raise ValueError("请求体为空或超过限制")
        return self.rfile.read(length)

    def _read_body_to_file(self, dest_path: str, max_bytes: int) -> int:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            raise ValueError("无效的 Content-Length") from exc
        if length <= 0:
            raise ValueError("上传内容为空")
        if length > max_bytes:
            raise ValueError(f"上传文件超过 {max_bytes // (1024 * 1024)} MB 限制")
        remaining = length
        written = 0
        with open(dest_path, "wb") as f:
            while remaining > 0:
                chunk = self.rfile.read(min(256 * 1024, remaining))
                if not chunk:
                    break
                f.write(chunk)
                written += len(chunk)
                remaining -= len(chunk)
        if written <= 0:
            raise ValueError("上传内容为空")
        return written

    def _require_auth(self) -> bool:
        if _verify_session(self.headers.get("Cookie")):
            return True
        self._send_json(401, {"ok": False, "error": "请先登录"})
        return False

    def _handle_login(self) -> None:
        try:
            raw = self._read_body(64 * 1024)
        except ValueError as exc:
            self._send_json(400, {"ok": False, "error": str(exc)})
            return
        ctype = (self.headers.get("Content-Type") or "").lower()
        pw = ""
        if "application/json" in ctype:
            try:
                body = json.loads(raw.decode("utf-8"))
                pw = str(body.get("password", "")) if isinstance(body, dict) else ""
            except Exception:
                self._send_json(400, {"ok": False, "error": "请求 JSON 解析失败"})
                return
        else:
            qs = urllib.parse.parse_qs(raw.decode("utf-8", errors="replace"))
            pw = qs.get("password", [""])[0]

        if not _auth_enabled():
            self._send_json(200, {"ok": True})
            return
        if hmac.compare_digest(pw.encode("utf-8"), MINI_PASS.encode("utf-8")):
            tok = _create_session()
            cookie = f"{SESSION_COOKIE}={tok}; Path=/; HttpOnly; SameSite=Lax; Max-Age={SESSION_TTL_SEC}"
            self._send_json(200, {"ok": True}, {"Set-Cookie": cookie})
        else:
            self._send_json(401, {"ok": False, "error": "密码错误"})

    def _handle_logout(self) -> None:
        _revoke_session(self.headers.get("Cookie"))
        cookie = f"{SESSION_COOKIE}=; Path=/; HttpOnly; SameSite=Lax; Max-Age=0"
        self._send_json(200, {"ok": True}, {"Set-Cookie": cookie})

    def _read_json_obj(self, max_bytes: int = MAX_BODY_BYTES) -> dict[str, Any] | None:
        try:
            raw = self._read_body(max_bytes)
            obj = json.loads(raw.decode("utf-8"))
            if not isinstance(obj, dict):
                raise ValueError("JSON 必须为对象")
            return obj
        except ValueError as exc:
            self._send_json(400, {"ok": False, "error": str(exc)})
            return None
        except Exception:
            self._send_json(400, {"ok": False, "error": "请求 JSON 解析失败"})
            return None

    def do_GET(self) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path

        if path == "/":
            if _auth_enabled() and not _verify_session(self.headers.get("Cookie")):
                self._send_bytes(200, LOGIN_HTML.encode("utf-8"), "text/html; charset=utf-8", "no-store")
            else:
                self._send_bytes(200, _render_main_html(), "text/html; charset=utf-8", "no-store")
            return

        if not self._require_auth():
            return

        if path == "/models":
            self._send_json(200, discover_models())
        elif path == "/generate/status":
            qs = urllib.parse.parse_qs(parsed.query)
            job_id = qs.get("id", [""])[0].strip()
            res = _get_gen_job(job_id) if job_id else None
            if res is None:
                self._send_json(404, {"ok": False, "error": "任务不存在或已过期，请刷新查看「最近生成」"})
            else:
                self._send_json(200, res)
        elif path == "/gallery":
            self._send_json(200, _list_gallery())
        elif path == "/static/model-viewer.min.js":
            if not os.path.isfile(VIEWER_JS_PATH):
                self._send_json(404, {"ok": False, "error": "Local model-viewer bundle not cached"})
                return
            try:
                sz = os.path.getsize(VIEWER_JS_PATH)
                self.send_response(200)
                self.send_header("Content-Type", "application/javascript; charset=utf-8")
                self.send_header("Content-Length", str(sz))
                self.send_header("Cache-Control", "private, max-age=86400")
                self.end_headers()
                with open(VIEWER_JS_PATH, "rb") as f:
                    shutil.copyfileobj(f, self.wfile, length=256 * 1024)
            except Exception as exc:
                self._send_json(500, {"ok": False, "error": str(exc)})
        elif path == "/3d/list":
            models_base = os.path.join(COMFY_DIR, "models")
            info = discover_models(check_remote=True)
            tasks = [t for t in _list_tasks() if t.get("source") == "hy3d_mv"]
            self._send_json(200, {
                "ok": True,
                "files": _list_3d_outputs(),
                "tasks": tasks,
                "hy3d_mv": info.get("hy3d_mv"),
                "stack3d": info.get("stack3d"),
                "viewer_local": os.path.isfile(VIEWER_JS_PATH),
                "disk_free_gb": _disk_free_gb(models_base),
                "version": APP_VERSION,
            })
        elif path == "/3d/file":
            qs = urllib.parse.parse_qs(parsed.query)
            rel_name = qs.get("name", [""])[0]
            inline_mode = qs.get("inline", ["0"])[0] == "1"
            preview_mode = "unlit" if qs.get("unlit", ["0"])[0] == "1" else ("clay" if qs.get("clay", ["0"])[0] == "1" else "")
            full = _resolve_safe_file(os.path.join(COMFY_DIR, "output"), rel_name, GLB_EXTS)
            if not full:
                self._send_json(404, {"ok": False, "error": "3D 文件不存在或路径非法"})
                return
            try:
                dl_name = re.sub(r'["\r\n]', "_", os.path.basename(full))
                disp = "inline" if inline_mode else "attachment"
                patched = _patch_glb_preview_header(full, preview_mode) if preview_mode else None
                if patched is not None:
                    out_hdr, bin_offset, bin_size = patched
                    total_sz = len(out_hdr) + bin_size
                    self.send_response(200)
                    self.send_header("Content-Type", "model/gltf-binary")
                    self.send_header("Content-Length", str(total_sz))
                    self.send_header("Content-Disposition", f'{disp}; filename="{dl_name}"')
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(out_hdr)
                    if bin_size > 0:
                        with open(full, "rb") as f:
                            f.seek(bin_offset)
                            remaining = bin_size
                            while remaining > 0:
                                chunk = f.read(min(256 * 1024, remaining))
                                if not chunk:
                                    break
                                self.wfile.write(chunk)
                                remaining -= len(chunk)
                else:
                    sz = os.path.getsize(full)
                    self.send_response(200)
                    self.send_header("Content-Type", "model/gltf-binary")
                    self.send_header("Content-Length", str(sz))
                    self.send_header("Content-Disposition", f'{disp}; filename="{dl_name}"')
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    with open(full, "rb") as f:
                        shutil.copyfileobj(f, self.wfile, length=256 * 1024)
            except Exception as exc:
                self._send_json(500, {"ok": False, "error": str(exc)})
        elif path == "/loras/list":
            self._send_json(200, _list_loras_payload())
        elif path == "/loras/search":
            qs = urllib.parse.parse_qs(parsed.query)
            source = qs.get("source", ["civitai"])[0]
            q = qs.get("q", [""])[0]
            token = qs.get("token", [""])[0].strip() or None
            self._send_json(200, _search_loras(source, q, token))
        elif path == "/train/info":
            self._send_json(200, _train_info_payload())
        elif path == "/train/job":
            qs = urllib.parse.parse_qs(parsed.query)
            job_id = qs.get("job", [""])[0]
            try:
                self._send_json(200, _train_job_payload(job_id))
            except ValueError as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})
        elif path == "/train/thumb":
            qs = urllib.parse.parse_qs(parsed.query)
            job_id = qs.get("job", [""])[0]
            fname = qs.get("file", [""])[0]
            try:
                jdir = _train_job_dir(job_id, must_exist=True)
            except ValueError as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})
                return
            target = _resolve_safe_file(_job_paths(jdir)["images"], fname, IMAGE_EXTS)
            if not target:
                self._send_json(404, {"ok": False, "error": "图片不存在或路径非法"})
                return
            with open(target, "rb") as f:
                data = f.read()
            self._send_bytes(200, data, mimetypes.guess_type(target)[0] or "application/octet-stream", "private, max-age=60")
        elif path == "/train/status":
            snap = _train_snapshot()
            snap.pop("stop_requested", None)
            self._send_json(200, {"ok": True, **snap})
        elif path.startswith("/output/"):
            target = _resolve_safe_file(os.path.join(COMFY_DIR, "output"), path[len("/output/"):], IMAGE_EXTS)
            if not target:
                self._send_json(404, {"ok": False, "error": "文件不存在或路径非法"})
                return
            with open(target, "rb") as f:
                data = f.read()
            self._send_bytes(200, data, mimetypes.guess_type(target)[0] or "application/octet-stream", "public, max-age=300")
        elif path == "/view":
            qs = urllib.parse.parse_qs(parsed.query)
            fwd = {k: qs[k][0] for k in ("filename", "subfolder", "type") if k in qs and qs[k]}
            if "filename" not in fwd:
                self._send_json(400, {"ok": False, "error": "缺少 filename 参数"})
                return
            try:
                with urllib.request.urlopen(f"{COMFY_URL}/view?{urllib.parse.urlencode(fwd)}", timeout=15) as resp:
                    self._send_bytes(200, resp.read(), resp.headers.get("Content-Type", "application/octet-stream"))
            except Exception as exc:
                self._send_json(502, {"ok": False, "error": f"代理 ComfyUI /view 失败: {exc}"})
        else:
            self._send_json(404, {"ok": False, "error": "Not found"})

    def do_DELETE(self) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        if not self._require_auth():
            return
        if parsed.path == "/train/job":
            qs = urllib.parse.parse_qs(parsed.query)
            job_id = qs.get("job", [""])[0]
            try:
                jid = sanitize_job_id(job_id)
                if _train_is_job_active(jid):
                    self._send_json(409, {"ok": False, "error": "该任务正在训练中，请先停止训练"})
                    return
                jdir = _train_job_dir(jid, must_exist=True)
                shutil.rmtree(jdir)
                self._send_json(200, {"ok": True, "deleted": jid})
            except ValueError as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})
            except Exception as exc:
                self._send_json(500, {"ok": False, "error": f"删除失败：{exc}"})
            return
        self._send_json(404, {"ok": False, "error": "Not found"})

    def _handle_train_upload(self, query: str) -> None:
        qs = urllib.parse.parse_qs(query)
        ctype = (self.headers.get("Content-Type") or "").lower()

        if "application/json" in ctype:
            req = self._read_json_obj(MAX_UPLOAD_JSON_BYTES)
            if req is None:
                return
            try:
                jid = sanitize_job_id(str(req.get("job_id") or qs.get("job", [""])[0]))
                jdir = _train_job_dir(jid, must_exist=True)
                ds_dir = _job_paths(jdir)["images"]
                os.makedirs(ds_dir, exist_ok=True)
                raw_items = req.get("images")
                if not isinstance(raw_items, list):
                    if req.get("data"):
                        raw_items = [{"name": req.get("filename") or "image.png", "data": req.get("data"), "caption": req.get("caption", "")}]
                    else:
                        raise ValueError("缺少 images 数组")
                cur_count = len(_list_job_images(ds_dir))
                if cur_count + len(raw_items) > MAX_DATASET_IMAGES:
                    raise ValueError(f"图片总数将超过上限 {MAX_DATASET_IMAGES} 张")
                next_idx = _next_image_index(ds_dir)
                added: list[dict[str, Any]] = []
                captioned = 0
                for item in raw_items:
                    if not isinstance(item, dict) or not item.get("data"):
                        continue
                    data_str = str(item["data"]).strip()
                    raw_b64 = data_str.partition(",")[2] if (data_str.startswith("data:") and "," in data_str) else data_str
                    try:
                        raw = base64.b64decode("".join(raw_b64.split()), validate=True)
                    except (binascii.Error, ValueError) as exc:
                        raise ValueError("图片 Base64 解码失败") from exc
                    if not raw or len(raw) > MAX_SINGLE_IMG_BYTES:
                        raise ValueError("单张图片为空或超过 50 MB 限制")
                    ext = _detect_image_ext(raw)
                    if not ext:
                        raise ValueError("仅支持真实 PNG / JPG / WEBP 图片格式")
                    out_name = f"{next_idx:03d}{ext}"
                    out_path = os.path.join(ds_dir, out_name)
                    while os.path.exists(out_path):
                        next_idx += 1
                        out_name = f"{next_idx:03d}{ext}"
                        out_path = os.path.join(ds_dir, out_name)
                    next_idx += 1
                    with open(out_path, "wb") as f:
                        f.write(raw)
                    cap = str(item.get("caption") or "").replace("\x00", "").strip()
                    if cap:
                        _write_caption_text(out_path, cap)
                        captioned += 1
                    added.append({"filename": out_name, "size_bytes": len(raw), "has_caption": bool(cap)})
                self._send_json(200, {"ok": True, "added_count": len(added), "captioned_count": captioned, "added": added})
            except ValueError as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})
            except Exception as exc:
                self._send_json(500, {"ok": False, "error": f"上传失败：{exc}"})
            return

        # Raw binary upload (.zip or single image)
        job_id = qs.get("job", [""])[0]
        up_type = qs.get("type", [""])[0].strip().lower()
        orig_name = urllib.parse.unquote(qs.get("filename", [""])[0]).strip()
        is_zip = up_type == "zip" or orig_name.lower().endswith(".zip") or ("zip" in ctype)
        upload_id = (qs.get("upload_id", [""])[0] or "").strip().lower()
        if is_zip and upload_id:
            try:
                if not _UPLOAD_ID_RE.match(upload_id):
                    raise ValueError("无效的上传会话 ID")
                jid = sanitize_job_id(job_id)
                jdir = _train_job_dir(jid, must_exist=True)
                ds_dir = _job_paths(jdir)["images"]
                os.makedirs(ds_dir, exist_ok=True)
                offset = int(qs.get("offset", ["0"])[0])
                total = int(qs.get("total", ["0"])[0])
                cl_str = self.headers.get("Content-Length")
                if cl_str is None:
                    raise ValueError("缺少 Content-Length")
                content_len = int(cl_str)
                if total <= 0 or total > MAX_ZIP_BYTES or offset < 0 or offset >= total:
                    raise ValueError(f"ZIP 大小或偏移量超出限制（≤ {MAX_ZIP_BYTES // (1024 * 1024)} MB）")
                if content_len <= 0 or content_len > MAX_UPLOAD_CHUNK_BYTES or (offset + content_len) > total:
                    raise ValueError("单个分片大小非法（≤ 32MB）")
            except ValueError as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})
                return
            except Exception as exc:
                self._send_json(400, {"ok": False, "error": f"无效的分片参数：{exc}"})
                return

            part_path = ""
            try:
                with _UPLOAD_LOCK:
                    _prune_upload_sessions_locked()
                    sess = _UPLOAD_SESSIONS.get(upload_id)
                    if sess is None:
                        if offset != 0:
                            self._send_json(409, {"ok": False, "error": "上传会话已过期，请重新上传"})
                            return
                        part_path = os.path.join(jdir, f".up_zip_{upload_id}.part")
                        if os.path.exists(part_path):
                            os.remove(part_path)
                        sess = {
                            "kind": "train_zip",
                            "job_id": jid,
                            "safe_name": "",
                            "part_path": part_path,
                            "total": total,
                            "updated_at": time.monotonic(),
                        }
                        _UPLOAD_SESSIONS[upload_id] = sess
                    else:
                        if sess.get("kind") != "train_zip" or sess.get("job_id") != jid or sess.get("total") != total:
                            self._send_json(400, {"ok": False, "error": "分片参数与初始会话不一致"})
                            return
                        sess["updated_at"] = time.monotonic()
                        part_path = str(sess["part_path"])

                remaining = content_len
                chunks: list[bytes] = []
                while remaining > 0:
                    buf = self.rfile.read(min(1024 * 1024, remaining))
                    if not buf:
                        break
                    chunks.append(buf)
                    remaining -= len(buf)
                if remaining != 0:
                    self._send_json(400, {"ok": False, "error": "分片传输中断，请重试"})
                    return

                cur_size = os.path.getsize(part_path) if os.path.exists(part_path) else 0
                if cur_size == offset + content_len and (offset + content_len) < total:
                    self._send_json(200, {"ok": True, "done": False, "received": cur_size, "total": total})
                    return
                if cur_size != offset:
                    self._send_json(409, {"ok": False, "error": f"分片偏移不一致（期望 {cur_size}，收到 {offset}）"})
                    return

                mode = "wb" if offset == 0 else "ab"
                with open(part_path, mode) as f:
                    for b in chunks:
                        f.write(b)
                new_size = offset + content_len
                if new_size < total:
                    self._send_json(200, {"ok": True, "done": False, "received": new_size, "total": total})
                    return

                res = extract_zip_safely(part_path, ds_dir)
                try:
                    os.remove(part_path)
                except OSError:
                    pass
                with _UPLOAD_LOCK:
                    _UPLOAD_SESSIONS.pop(upload_id, None)
                self._send_json(200, {"ok": True, "done": True, **res})
            except ValueError as exc:
                if part_path:
                    try:
                        if os.path.exists(part_path):
                            os.remove(part_path)
                    except OSError:
                        pass
                with _UPLOAD_LOCK:
                    _UPLOAD_SESSIONS.pop(upload_id, None)
                self._send_json(400, {"ok": False, "error": str(exc)})
            except Exception as exc:
                if part_path and offset + content_len >= total:
                    try:
                        if os.path.exists(part_path):
                            os.remove(part_path)
                    except OSError:
                        pass
                    with _UPLOAD_LOCK:
                        _UPLOAD_SESSIONS.pop(upload_id, None)
                self._send_json(500, {"ok": False, "error": f"ZIP 上传解压失败：{exc}"})
            return

        tmp_path: str | None = None
        try:
            jid = sanitize_job_id(job_id)
            jdir = _train_job_dir(jid, must_exist=True)
            ds_dir = _job_paths(jdir)["images"]
            os.makedirs(ds_dir, exist_ok=True)
            fd, tmp_path = tempfile.mkstemp(prefix=".up_", dir=jdir)
            os.close(fd)
            cap = MAX_ZIP_BYTES if is_zip else MAX_SINGLE_IMG_BYTES
            self._read_body_to_file(tmp_path, cap)
            if is_zip:
                res = extract_zip_safely(tmp_path, ds_dir)
                self._send_json(200, {"ok": True, **res})
            else:
                cur_count = len(_list_job_images(ds_dir))
                if cur_count + 1 > MAX_DATASET_IMAGES:
                    raise ValueError(f"图片总数已达上限 {MAX_DATASET_IMAGES} 张")
                with open(tmp_path, "rb") as f:
                    raw = f.read(MAX_SINGLE_IMG_BYTES + 1)
                if not raw or len(raw) > MAX_SINGLE_IMG_BYTES:
                    raise ValueError("单张图片为空或超过 50 MB 限制")
                ext = _detect_image_ext(raw)
                if not ext:
                    raise ValueError("仅支持真实 PNG / JPG / WEBP 图片格式")
                next_idx = _next_image_index(ds_dir)
                out_name = f"{next_idx:03d}{ext}"
                out_path = os.path.join(ds_dir, out_name)
                while os.path.exists(out_path):
                    next_idx += 1
                    out_name = f"{next_idx:03d}{ext}"
                    out_path = os.path.join(ds_dir, out_name)
                os.replace(tmp_path, out_path)
                tmp_path = None
                self._send_json(200, {"ok": True, "added_count": 1, "captioned_count": 0, "added": [{"filename": out_name, "size_bytes": len(raw)}]})
        except ValueError as exc:
            self._send_json(400, {"ok": False, "error": str(exc)})
        except Exception as exc:
            self._send_json(500, {"ok": False, "error": f"上传失败：{exc}"})
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

    def _handle_train_start(self) -> None:
        req = self._read_json_obj()
        if req is None:
            return
        try:
            jid = sanitize_job_id(str(req.get("job_id") or ""))
            jdir = _train_job_dir(jid, must_exist=True)
            paths = _job_paths(jdir)
            images = _list_job_images(paths["images"])
            if not images:
                raise ValueError("数据集为空，请先上传至少 1 张图片")

            out_raw = str(req.get("out_name") or jid).strip()
            out_filename = _sanitize_lora_name(out_raw)
            overwrite = bool(req.get("overwrite", False))
            target_lora = os.path.join(COMFY_DIR, "models", "loras", out_filename)
            if os.path.exists(target_lora) and not overwrite:
                raise ValueError(f"同名 LoRA 已存在：{out_filename}（请更换名称或勾选「允许覆盖同名」）")

            if not os.path.isdir(KM_REPO):
                raise ValueError(f"未找到 KohakuMossTrainer 目录：{KM_REPO}")
            if not ((os.path.isfile(KM_KOGINE) and os.access(KM_KOGINE, os.X_OK)) or shutil.which(KM_KOGINE)):
                raise ValueError(f"未找到可执行 kogine：{KM_KOGINE}")

            models = discover_train_models()
            if not models["ready"]:
                raise ValueError("缺少训练模型文件：" + ", ".join(models["missing"]))

            disk_free = _disk_free_gb(jdir)
            if disk_free < MIN_TRAIN_DISK_GB:
                raise ValueError(f"磁盘剩余空间不足（{disk_free:.2f} GB < {MIN_TRAIN_DISK_GB} GB），请先清理缓存")
            warning = f"磁盘剩余空间偏低（{disk_free:.2f} GB），建议训练后及时清理缓存" if disk_free < WARN_TRAIN_DISK_GB else None

            params = normalize_train_params(req, len(images))
            run_name = _sanitize_run_slug(out_filename)
            data_py_txt, train_py_txt = generate_km_configs(
                ds_dir=paths["images"],
                cache_dir=paths["cache"],
                runs_dir=paths["runs"],
                run_name=run_name,
                weights_dir=models["weights_dir"],
                transformer=models["transformer"],
                text_encoder=models["text_encoder"],
                vae=models["vae"],
                params=params,
                detected_fused_qkv=models["detected_fused_qkv"],
            )

            with TRAIN_LOCK:
                if TRAIN_STATE.get("running"):
                    self._send_json(409, {"ok": False, "error": "已有训练任务正在运行中，请先等待完成或停止"})
                    return
                os.makedirs(paths["configs"], exist_ok=True)
                os.makedirs(paths["cache"], exist_ok=True)
                os.makedirs(paths["runs"], exist_ok=True)
                data_py_path = os.path.join(paths["configs"], "data.py")
                train_py_path = os.path.join(paths["configs"], "train.py")
                with open(data_py_path, "w", encoding="utf-8") as f:
                    f.write(data_py_txt)
                with open(train_py_path, "w", encoding="utf-8") as f:
                    f.write(train_py_txt)

                TRAIN_STATE.update({
                    "running": True,
                    "phase": "starting",
                    "job_id": jid,
                    "out_name": out_filename,
                    "step": 0,
                    "total_steps": params["steps"],
                    "pct": 0,
                    "loss": None,
                    "lr": params["lr"],
                    "grad_norm": None,
                    "speed": "",
                    "eta": "",
                    "elapsed": "",
                    "loss_history": [],
                    "log_tail": [],
                    "exported_file": None,
                    "exported_size": 0,
                    "exported_path": None,
                    "error": None,
                    "warning": warning,
                    "stop_requested": False,
                    "started_at": time.time(),
                    "finished_at": None,
                })

            t = threading.Thread(
                target=_train_worker,
                args=(
                    jid, jdir, out_filename, overwrite, run_name,
                    data_py_path, train_py_path, models["text_encoder_path"], models["vae_path"],
                    params["steps"], params,
                ),
                daemon=True,
            )
            t.start()
            self._send_json(202, {
                "ok": True,
                "job_id": jid,
                "out_name": out_filename,
                "params": params,
                "recommended": compute_recommended_params(len(images)),
                "config_data": data_py_path,
                "config_train": train_py_path,
                "warning": warning,
            })
        except ValueError as exc:
            self._send_json(400, {"ok": False, "error": str(exc)})
        except Exception as exc:
            self._send_json(500, {"ok": False, "error": f"启动失败：{exc}"})

    def _handle_lora_upload(self, parsed_req: urllib.parse.SplitResult) -> None:
        qs = urllib.parse.parse_qs(parsed_req.query)
        raw_name = (qs.get("filename", [""])[0] or "").strip()
        persist = (qs.get("persist", ["1"])[0] or "1") not in ("0", "false", "no")
        upload_id = (qs.get("upload_id", [""])[0] or "").strip().lower()
        offset_raw = qs.get("offset", [""])[0]
        total_raw = qs.get("total", [""])[0]

        try:
            safe_name = _sanitize_lora_name(raw_name)
            cl_str = self.headers.get("Content-Length")
            if cl_str is None:
                raise ValueError("缺少 Content-Length")
            content_len = int(cl_str)
            if content_len < 0:
                raise ValueError("无效的 Content-Length")
        except ValueError as exc:
            self._send_json(400, {"ok": False, "error": str(exc)})
            return

        # Single-shot raw upload mode (no chunk params)
        if not upload_id and not total_raw:
            if content_len <= 0 or content_len > MAX_LORA_BYTES:
                self._send_json(400, {"ok": False, "error": "文件大小超出限制（1B – 4GB）"})
                return
            try:
                dest_dir, loras_dir, persisted, warn = _pick_lora_upload_target(safe_name, content_len, persist)
                part_path = os.path.join(dest_dir, f".upload_{secrets.token_hex(8)}.part")
                remaining = content_len
                with open(part_path, "wb") as f:
                    while remaining > 0:
                        chunk = self.rfile.read(min(1024 * 1024, remaining))
                        if not chunk:
                            break
                        f.write(chunk)
                        remaining -= len(chunk)
                if remaining != 0:
                    try:
                        os.remove(part_path)
                    except OSError:
                        pass
                    self._send_json(400, {"ok": False, "error": "上传中断，文件未完整接收"})
                    return
                size = _finalize_lora_upload(part_path, dest_dir, loras_dir, safe_name, persisted)
                res: dict[str, Any] = {"ok": True, "done": True, "filename": safe_name, "size": size, "persisted": persisted}
                if warn:
                    res["warning"] = warn
                self._send_json(200, res)
            except ValueError as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})
            except Exception as exc:
                self._send_json(500, {"ok": False, "error": f"保存失败：{exc}"})
            return

        # Chunked upload mode
        if not _UPLOAD_ID_RE.match(upload_id):
            self._send_json(400, {"ok": False, "error": "无效的 upload_id"})
            return
        try:
            offset = int(offset_raw)
            total = int(total_raw)
        except (TypeError, ValueError):
            self._send_json(400, {"ok": False, "error": "无效的分片参数 offset/total"})
            return
        if offset < 0 or total <= 0 or total > MAX_LORA_BYTES or offset >= total:
            self._send_json(400, {"ok": False, "error": "文件大小或偏移量超出限制（≤ 4GB）"})
            return
        if content_len <= 0 or content_len > MAX_UPLOAD_CHUNK_BYTES or (offset + content_len) > total:
            self._send_json(400, {"ok": False, "error": "单个分片大小非法（≤ 32MB）"})
            return

        try:
            with _UPLOAD_LOCK:
                _prune_upload_sessions_locked()
                sess = _UPLOAD_SESSIONS.get(upload_id)
                if sess is None:
                    if offset != 0:
                        self._send_json(409, {"ok": False, "error": "上传会话已过期，请重新上传"})
                        return
                    dest_dir, loras_dir, persisted, warn = _pick_lora_upload_target(safe_name, total, persist)
                    part_path = os.path.join(dest_dir, f".upload_{upload_id}.part")
                    if os.path.exists(part_path):
                        os.remove(part_path)
                    sess = {
                        "safe_name": safe_name,
                        "dest_dir": dest_dir,
                        "loras_dir": loras_dir,
                        "persisted": persisted,
                        "warning": warn,
                        "part_path": part_path,
                        "total": total,
                        "updated_at": time.monotonic(),
                    }
                    _UPLOAD_SESSIONS[upload_id] = sess
                else:
                    if sess.get("kind", "lora") != "lora" or sess["safe_name"] != safe_name or sess["total"] != total:
                        self._send_json(400, {"ok": False, "error": "分片参数与初始会话不一致"})
                        return
                    sess["updated_at"] = time.monotonic()

            part_path = sess["part_path"]
            cur_size = os.path.getsize(part_path) if os.path.exists(part_path) else 0
            # Read full chunk payload first so keep-alive stays clean
            remaining = content_len
            chunks: list[bytes] = []
            while remaining > 0:
                buf = self.rfile.read(min(1024 * 1024, remaining))
                if not buf:
                    break
                chunks.append(buf)
                remaining -= len(buf)
            if remaining != 0:
                self._send_json(400, {"ok": False, "error": "分片传输中断，请重试"})
                return

            if cur_size == offset + content_len and (offset + content_len) < total:
                # Idempotent retry of already-written non-final chunk
                self._send_json(200, {"ok": True, "done": False, "received": cur_size, "total": total})
                return
            if cur_size != offset:
                self._send_json(409, {"ok": False, "error": f"分片偏移不一致（期望 {cur_size}，收到 {offset}）"})
                return

            mode = "wb" if offset == 0 else "ab"
            with open(part_path, mode) as f:
                for b in chunks:
                    f.write(b)
            new_size = offset + content_len
            if new_size < total:
                self._send_json(200, {"ok": True, "done": False, "received": new_size, "total": total})
                return

            final_size = _finalize_lora_upload(part_path, sess["dest_dir"], sess["loras_dir"], sess["safe_name"], sess["persisted"])
            with _UPLOAD_LOCK:
                _UPLOAD_SESSIONS.pop(upload_id, None)
            res = {"ok": True, "done": True, "filename": sess["safe_name"], "size": final_size, "persisted": sess["persisted"]}
            if sess.get("warning"):
                res["warning"] = sess["warning"]
            self._send_json(200, res)
        except ValueError as exc:
            with _UPLOAD_LOCK:
                _UPLOAD_SESSIONS.pop(upload_id, None)
            self._send_json(400, {"ok": False, "error": str(exc)})
        except Exception as exc:
            self._send_json(500, {"ok": False, "error": f"上传保存失败：{exc}"})

    def do_POST(self) -> None:
        parsed_req = urllib.parse.urlsplit(self.path)
        path = parsed_req.path
        if path == "/login":
            self._handle_login()
            return
        if path == "/logout":
            self._handle_logout()
            return

        if not self._require_auth():
            return

        if path == "/loras/upload":
            self._handle_lora_upload(parsed_req)
            return

        if path == "/loras/download":
            req = self._read_json_obj()
            if req is None:
                return
            loras_dir = os.path.join(COMFY_DIR, "models", "loras")
            token = str(req["token"]).strip() if req.get("token") else None
            source = str(req.get("source") or "").strip().lower()
            try:
                if source == "modelscope" or (req.get("repo") and not req.get("url")):
                    repo = _validate_repo(str(req.get("repo", "")))
                    ms_file = _validate_modelscope_file(str(req.get("file") or ""))
                    custom_name = _sanitize_lora_name(str(req["filename"])) if req.get("filename") else None
                    disp_name = custom_name or (os.path.basename(ms_file) if ms_file else repo.replace("/", "_") + ".safetensors")
                    tid = _create_task(disp_name, "modelscope")
                    t = threading.Thread(
                        target=_download_modelscope_worker,
                        args=(tid, repo, ms_file, custom_name, loras_dir, token),
                        daemon=True,
                    )
                    t.start()
                    self._send_json(202, {"ok": True, "task": {"id": tid, "filename": disp_name, "source": "modelscope", "status": "downloading"}})
                else:
                    url = str(req.get("url") or "").strip()
                    safe_url, _, _ = _validate_public_url(url)
                    filename = _sanitize_lora_name(str(req["filename"])) if req.get("filename") else _derive_lora_name_from_url(safe_url)
                    tid = _create_task(filename, "url")
                    t = threading.Thread(
                        target=_download_url_worker,
                        args=(tid, safe_url, filename, loras_dir, token),
                        daemon=True,
                    )
                    t.start()
                    self._send_json(202, {"ok": True, "task": {"id": tid, "filename": filename, "source": "url", "status": "downloading"}})
            except ValueError as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})
            except Exception as exc:
                self._send_json(500, {"ok": False, "error": str(exc)})
            return

        if path == "/loras/delete":
            req = self._read_json_obj()
            if req is None:
                return
            name = str(req.get("name") or "").strip()
            loras_dir = os.path.join(COMFY_DIR, "models", "loras")
            entry, target = _resolve_lora_file(loras_dir, name)
            if not entry or not target:
                self._send_json(400, {"ok": False, "error": "文件不存在或路径非法"})
                return
            try:
                os.remove(entry)
                if entry != target and os.path.isfile(target):
                    os.remove(target)
                self._send_json(200, {"deleted": name, **_list_loras_payload()})
            except Exception as exc:
                self._send_json(500, {"ok": False, "error": f"删除失败：{exc}"})
            return

        if path == "/train/jobs":
            req = self._read_json_obj()
            if req is None:
                return
            try:
                jid = sanitize_job_id(str(req.get("job_id") or ""))
                mode = str(req.get("mode") or "nl").strip().lower()
                if mode not in ("nl", "tags"):
                    mode = "nl"
                jdir = _train_job_dir(jid, must_exist=False)
                if os.path.exists(jdir):
                    raise ValueError(f"任务已存在：{jid}")
                paths = _job_paths(jdir)
                os.makedirs(paths["images"], exist_ok=True)
                _write_job_meta(jdir, {"caption_mode": mode, "trigger_word": "", "created_at": int(time.time())})
                self._send_json(201, {"ok": True, "job_id": jid, "caption_mode": mode})
            except ValueError as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})
            except Exception as exc:
                self._send_json(500, {"ok": False, "error": f"创建失败：{exc}"})
            return

        if path == "/train/upload":
            self._handle_train_upload(parsed_req.query)
            return

        if path == "/train/captions":
            req = self._read_json_obj()
            if req is None:
                return
            try:
                jid = sanitize_job_id(str(req.get("job_id") or ""))
                jdir = _train_job_dir(jid, must_exist=True)
                ds_dir = _job_paths(jdir)["images"]
                items = req.get("items") or []
                if not isinstance(items, list):
                    raise ValueError("items 须为数组")
                saved = 0
                for it in items:
                    if not isinstance(it, dict):
                        continue
                    fname = str(it.get("file") or "")
                    target = _resolve_safe_file(ds_dir, fname, IMAGE_EXTS)
                    if not target:
                        continue
                    _write_caption_text(target, str(it.get("caption") or ""))
                    saved += 1
                meta = _read_job_meta(jdir)
                cm = str(req.get("caption_mode") or meta.get("caption_mode") or "nl").strip().lower()
                if cm in ("nl", "tags"):
                    meta["caption_mode"] = cm
                if "trigger_word" in req:
                    meta["trigger_word"] = str(req.get("trigger_word") or "").replace("\x00", "").strip()[:120]
                meta["updated_at"] = int(time.time())
                _write_job_meta(jdir, meta)
                self._send_json(200, {"ok": True, "saved_count": saved})
            except ValueError as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})
            except Exception as exc:
                self._send_json(500, {"ok": False, "error": f"保存失败：{exc}"})
            return

        if path == "/train/image/delete":
            req = self._read_json_obj()
            if req is None:
                return
            try:
                jid = sanitize_job_id(str(req.get("job_id") or ""))
                if _train_is_job_active(jid):
                    self._send_json(409, {"ok": False, "error": "该任务正在训练中，无法删除图片"})
                    return
                jdir = _train_job_dir(jid, must_exist=True)
                ds_dir = _job_paths(jdir)["images"]
                target = _resolve_safe_file(ds_dir, str(req.get("file") or ""), IMAGE_EXTS)
                if not target:
                    raise ValueError("图片不存在或路径非法")
                os.remove(target)
                txt_path = os.path.splitext(target)[0] + ".txt"
                if os.path.isfile(txt_path):
                    os.remove(txt_path)
                imgs = _list_job_images(ds_dir)
                self._send_json(200, {"ok": True, "images": imgs, "recommended": compute_recommended_params(len(imgs))})
            except ValueError as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})
            except Exception as exc:
                self._send_json(500, {"ok": False, "error": f"删除失败：{exc}"})
            return

        if path == "/train/image/move":
            req = self._read_json_obj()
            if req is None:
                return
            try:
                jid = sanitize_job_id(str(req.get("job_id") or ""))
                if _train_is_job_active(jid):
                    self._send_json(409, {"ok": False, "error": "该任务正在训练中，无法调整顺序"})
                    return
                jdir = _train_job_dir(jid, must_exist=True)
                imgs = _move_dataset_image(_job_paths(jdir)["images"], str(req.get("file") or ""), str(req.get("direction") or ""))
                self._send_json(200, {"ok": True, "images": imgs})
            except ValueError as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})
            except Exception as exc:
                self._send_json(500, {"ok": False, "error": f"排序失败：{exc}"})
            return

        if path == "/train/cleanup":
            req = self._read_json_obj()
            if req is None:
                return
            try:
                jid = sanitize_job_id(str(req.get("job_id") or ""))
                if _train_is_job_active(jid):
                    self._send_json(409, {"ok": False, "error": "该任务正在训练中，无法清理缓存"})
                    return
                jdir = _train_job_dir(jid, must_exist=True)
                paths = _job_paths(jdir)
                freed = 0
                for d in (paths["cache"], paths["runs"]):
                    if os.path.isdir(d):
                        freed += _dir_size_bytes(d)
                        shutil.rmtree(d, ignore_errors=True)
                self._send_json(200, {"ok": True, "freed_mb": round(freed / (1024 * 1024), 2), "disk_free_gb": _disk_free_gb(jdir)})
            except ValueError as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})
            except Exception as exc:
                self._send_json(500, {"ok": False, "error": f"清理失败：{exc}"})
            return

        if path == "/train/start":
            self._handle_train_start()
            return

        if path == "/train/stop":
            self._send_json(200, _stop_active_train())
            return

        if path == "/3d/download":
            ckpt_dir = os.path.join(COMFY_DIR, "models", "checkpoints")
            try:
                safe_url, _, _ = _validate_public_url(HY3D_MV_URL)
                tid = _create_task(HY3D_MV_FILENAME, "hy3d_mv")
                t = threading.Thread(
                    target=_download_url_worker,
                    args=(tid, safe_url, HY3D_MV_FILENAME, ckpt_dir, None, MAX_3D_CKPT_BYTES),
                    daemon=True,
                )
                t.start()
                self._send_json(202, {"ok": True, "task": {"id": tid, "filename": HY3D_MV_FILENAME, "source": "hy3d_mv", "status": "downloading"}})
            except ValueError as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})
            except Exception as exc:
                self._send_json(500, {"ok": False, "error": str(exc)})
            return

        if path == "/3d/generate":
            req = self._read_json_obj()
            if req is None:
                return
            t0 = time.monotonic()
            t0_wall = time.time()
            saved_paths: list[str] = []
            try:
                engine = str(req.get("engine", "hy3d_mv")).strip().lower()
                if engine not in ALLOWED_3D_ENGINES:
                    raise ValueError(f"不支持的 3D 引擎：{engine}")
                raw_views = req.get("views") if isinstance(req.get("views"), dict) else {}
                if not (isinstance(raw_views.get("front"), str) and raw_views.get("front", "").strip()):
                    raise ValueError("请至少上传「正面」参考图。")
                info_local = discover_models(check_remote=False)
                if engine in ("pixal3d_mv", "pixal3d", "trellis2"):
                    eng_info = ((info_local.get("stack3d") or {}).get("engines") or {}).get(engine) or {}
                    if not eng_info.get("ready"):
                        raise ValueError(f"未找到 {eng_info.get('label', engine)} 模型权重，请先运行 start_3d.sh 部署 3D 模型栈。")
                else:
                    h_info = info_local.get("hy3d_mv") or {}
                    if not h_info.get("ready"):
                        raise ValueError(f"未找到多视图 3D 模型（{HY3D_MV_FILENAME}），请先在「🧊 3D 工坊」切到 Hy3D-2mv 一键下载。")

                in_dir = os.path.join(COMFY_DIR, "input")
                saved_views: dict[str, str] = {}
                for slot in ("front", "left", "back", "right"):
                    b64 = raw_views.get(slot)
                    if b64 and isinstance(b64, str):
                        saved_name = _save_ref_b64(b64, in_dir)
                        saved_views[slot] = saved_name
                        saved_paths.append(os.path.join(in_dir, saved_name))
                if engine in ("pixal3d_mv", "pixal3d", "trellis2"):
                    wf, meta = build_pixal_trellis_workflow(
                        engine=engine,
                        views=saved_views,
                        quality=str(req.get("quality", "hq")),
                        texture_mode=str(req.get("texture_mode", "native")),
                        texture_size=req.get("texture_size", 2048),
                        target_faces=req.get("target_faces", 100000),
                        bg_remove=bool(req.get("bg_remove", True)),
                        clean_pbr=bool(req.get("clean_pbr", False)),
                        fov=req.get("fov", 20.0),
                        seed=req.get("seed", -1),
                        struct_res=req.get("struct_res"),
                        upsample_res=req.get("upsample_res"),
                        remesh_res=req.get("remesh_res"),
                        steps_struct=req.get("steps_struct"),
                        steps_shape=req.get("steps_shape"),
                        steps_upsample=req.get("steps_upsample"),
                        steps_tex=req.get("steps_tex"),
                        models_info=info_local,
                        nodes_info=None,
                    )
                else:
                    wf, meta = build_3d_workflow(
                        views=saved_views,
                        steps=req.get("steps", 25),
                        cfg=req.get("cfg", 7.5),
                        seed=req.get("seed", -1),
                        octree_resolution=req.get("octree_resolution", 256),
                        resolution=req.get("resolution", 3072),
                        paint_enabled=bool(req.get("paint_enabled", False)),
                        texture_size=req.get("texture_size", 2048),
                        target_faces=req.get("target_faces", 40000),
                        models_info=info_local,
                    )
                if bool(req.get("async", True)):
                    job_id = _start_3d_job(wf, meta, t0, t0_wall)
                    self._send_json(200, {"ok": True, "status": "running", "job_id": job_id})
                    return
                glb = _submit_and_wait_3d(wf, t0_wall, str(meta.get("save_prefix", "")))
                fname = glb["filename"]
                sub = glb["subfolder"].strip("/")
                rel = f"{sub}/{fname}" if sub else fname
                out_path = _resolve_safe_file(os.path.join(COMFY_DIR, "output"), rel, GLB_EXTS)
                self._send_json(200, {
                    "ok": True,
                    "name": rel,
                    "filename": fname,
                    "url": "/3d/file?name=" + urllib.parse.quote(rel),
                    "size": os.path.getsize(out_path) if out_path else 0,
                    "elapsed": round(time.monotonic() - t0, 2),
                    **meta,
                })
            except ValueError as exc:
                for p in saved_paths:
                    try:
                        os.unlink(p)
                    except OSError:
                        pass
                self._send_json(400, {"ok": False, "error": str(exc)})
            except Exception as exc:
                for p in saved_paths:
                    try:
                        os.unlink(p)
                    except OSError:
                        pass
                self._send_json(500, {"ok": False, "error": _friendly_error(str(exc))})
            return

        if path in ("/3d/refine", "/3d/retex"):
            req = self._read_json_obj(max_bytes=MAX_UPLOAD_JSON_BYTES)
            if req is None:
                return
            t0 = time.monotonic()
            t0_wall = time.time()
            saved_paths: list[str] = []
            handed_off_cleanup = False
            try:
                is_refine = path == "/3d/refine"
                raw_views = req.get("views") if isinstance(req.get("views"), dict) else {}
                if not (isinstance(raw_views.get("front"), str) and raw_views.get("front", "").strip()):
                    raise ValueError("请至少上传「正面」参考图。")
                src_glb = str(req.get("source_glb") or "").strip()
                src_b64 = str(req.get("source_glb_b64") or "").strip()
                src_fname = str(req.get("source_filename") or "upload.glb").strip()
                if not src_glb and not src_b64:
                    raise ValueError("请先选择一个已有 .glb 模型，或上传本地模型文件。")

                stage_max = str(req.get("stage_max", "1536")).strip()
                if stage_max not in ("512", "1024", "1536"):
                    stage_max = "1536"
                orbit_mode = str(req.get("orbit_mode", "6")).strip()
                orbit_6 = orbit_mode != "4"
                pbr_mode = str(req.get("pbr_mode", "albedo")).strip().lower()
                if pbr_mode not in ("albedo", "pbr"):
                    pbr_mode = "albedo"
                auto_unwrap = bool(req.get("auto_unwrap", False))

                # Pre-validate weights & live ComfyUI nodes before writing temp files
                info_local = discover_models(check_remote=False)
                pro_info = ((info_local.get("stack3d") or {}).get("pro")) or {}
                if is_refine:
                    d3_info = pro_info.get("direct3d_v3") or {}
                    d3_files = d3_info.get("files") or {}
                    if not d3_info.get("ready"):
                        raise ValueError("未找到 Direct3D-V3 权重，请先运行 setup_v72_pro3d.sh 部署。")
                    if stage_max in ("1024", "1536") and not (d3_files.get("m1024") or {}).get("ready"):
                        raise ValueError("缺少 Direct3D-V3 1024 权重，请先运行 setup_v72_pro3d.sh 或切到 512 档。")
                    if stage_max == "1536" and not (d3_files.get("m1536") or {}).get("ready"):
                        raise ValueError("缺少 Direct3D-V3 1536 权重，请先运行 setup_v72_pro3d.sh 或切到 1024 档。")
                else:
                    ut_info = pro_info.get("ultratex") or {}
                    if not ut_info.get("ready"):
                        raise ValueError("未找到 UltraTex 权重，请先运行 setup_v72_pro3d.sh 部署。")
                    if pbr_mode == "pbr" and not ut_info.get("mr_ready"):
                        raise ValueError("缺少 UltraTex Metallic/Roughness LoRA，请先切到「纯色 Albedo」或运行 setup_v72_pro3d.sh。")

                if not check_comfy_ok():
                    raise ValueError("ComfyUI 当前离线或未响应 (127.0.0.1:8188)，请先启动 ComfyUI 后重试。")
                nodes_live = _check_3d_nodes()
                if is_refine and not nodes_live.get("direct3d_v3"):
                    raise ValueError("当前 ComfyUI 缺少 Direct3D-V3 原生节点（需 ComfyUI >= 0.49.0），请先运行 setup_v72_pro3d.sh 升级。")
                if not is_refine:
                    if not nodes_live.get("ultratex"):
                        raise ValueError("当前 ComfyUI 缺少 UltraTex 原生节点（需 ComfyUI >= 0.46.0），请先运行 setup_v72_pro3d.sh 升级。")
                    if auto_unwrap and not nodes_live.get("unwrap_mesh"):
                        raise ValueError("当前 ComfyUI 缺少 UnwrapMesh 自动展 UV 节点。")

                in_dir = os.path.join(COMFY_DIR, "input")
                in_3d_dir = os.path.join(in_dir, "3d")
                if src_b64:
                    mesh_rel, mesh_abs = _save_mesh_b64(src_b64, src_fname, in_3d_dir)
                else:
                    mesh_rel, mesh_abs = _stage_source_mesh(src_glb, COMFY_DIR)
                saved_paths.append(mesh_abs)

                allowed_slots = ("front", "left", "back", "right", "top", "bottom") if (is_refine or orbit_6) else ("front", "right", "back", "left")
                saved_views: dict[str, str] = {}
                for slot in allowed_slots:
                    b64 = raw_views.get(slot)
                    if isinstance(b64, str) and b64.strip():
                        saved_name = _save_ref_b64(b64, in_dir)
                        saved_views[slot] = saved_name
                        saved_paths.append(os.path.join(in_dir, saved_name))

                if is_refine:
                    wf, meta = build_direct3d_v3_workflow(
                        mesh_rel_path=mesh_rel,
                        views=saved_views,
                        stage_max=stage_max,
                        remesh_res=req.get("remesh_res", 384),
                        target_faces=req.get("target_faces", 200000),
                        steps=req.get("steps", 15),
                        cfg_override=req.get("cfg_override", 4.0),
                        bg_remove=bool(req.get("bg_remove", True)),
                        seed=req.get("seed", 2026),
                        models_info=info_local,
                        nodes_info=nodes_live,
                    )
                else:
                    wf, meta = build_ultratex_workflow(
                        mesh_rel_path=mesh_rel,
                        views=saved_views,
                        orbit_mode=orbit_mode,
                        render_res=req.get("render_res", 1024),
                        texture_size=req.get("texture_size", 4096),
                        pbr_mode=pbr_mode,
                        auto_unwrap=auto_unwrap,
                        fill_unseen=bool(req.get("fill_unseen", True)),
                        blend_exponent=req.get("blend_exponent", 4.0),
                        bg_remove=bool(req.get("bg_remove", True)),
                        steps_albedo=req.get("steps_albedo", 4),
                        steps_mr=req.get("steps_mr", 8),
                        use_sparse_attn=bool(req.get("use_sparse_attn", False)),
                        seed=req.get("seed", 1),
                        models_info=info_local,
                        nodes_info=nodes_live,
                    )

                if bool(req.get("async", True)):
                    job_id = _start_3d_job(wf, meta, t0, t0_wall, cleanup_paths=saved_paths)
                    handed_off_cleanup = True
                    self._send_json(200, {"ok": True, "status": "running", "job_id": job_id})
                    return
                glb = _submit_and_wait_3d(wf, t0_wall, str(meta.get("save_prefix", "")))
                fname = glb["filename"]
                sub = glb["subfolder"].strip("/")
                rel = f"{sub}/{fname}" if sub else fname
                out_path = _resolve_safe_file(os.path.join(COMFY_DIR, "output"), rel, GLB_EXTS)
                self._send_json(200, {
                    "ok": True,
                    "name": rel,
                    "filename": fname,
                    "url": "/3d/file?name=" + urllib.parse.quote(rel),
                    "size": os.path.getsize(out_path) if out_path else 0,
                    "elapsed": round(time.monotonic() - t0, 2),
                    **meta,
                })
            except ValueError as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})
            except Exception as exc:
                self._send_json(500, {"ok": False, "error": _friendly_error(str(exc))})
            finally:
                if not handed_off_cleanup:
                    for p in saved_paths:
                        try:
                            os.unlink(p)
                        except OSError:
                            pass
            return

        if path != "/generate":
            self._send_json(404, {"ok": False, "error": "Not found"})
            return

        req = self._read_json_obj()
        if req is None:
            return

        t0 = time.monotonic()
        try:
            ref_name: str | None = None
            if req.get("ref_image_b64"):
                ref_name = _save_ref_b64(str(req["ref_image_b64"]), os.path.join(COMFY_DIR, "input"))
            elif req.get("ref_output_file"):
                ref_name = _copy_ref_output(str(req["ref_output_file"]), COMFY_DIR)

            moss_edit_enabled = bool(req.get("moss_edit_enabled", False))
            moss_edit_ref_names: list[str] = []
            raw_edit_refs = req.get("moss_edit_refs")
            if moss_edit_enabled and isinstance(raw_edit_refs, list):
                if len(raw_edit_refs) > MAX_MOSS_EDIT_REFS:
                    raise ValueError(f"参考图改图最多支持 {MAX_MOSS_EDIT_REFS} 张参考图。")
                in_dir = os.path.join(COMFY_DIR, "input")
                for item in raw_edit_refs:
                    if not isinstance(item, dict):
                        continue
                    if item.get("b64"):
                        moss_edit_ref_names.append(_save_ref_b64(str(item["b64"]), in_dir))
                    elif item.get("output_file"):
                        moss_edit_ref_names.append(_copy_ref_output(str(item["output_file"]), COMFY_DIR))

            wf, meta = build_workflow(
                model=str(req.get("model", "anima")),
                prompt=str(req.get("prompt", "")),
                negative_prompt=str(req.get("negative_prompt", "")),
                width=req.get("width", 1024),
                height=req.get("height", 1024),
                steps=req.get("steps"),
                cfg=req.get("cfg"),
                seed=req.get("seed"),
                sampler=req.get("sampler"),
                scheduler=req.get("scheduler"),
                clip_type=req.get("clip_type"),
                ref_image_name=ref_name,
                denoise=_clamp_float(req.get("denoise"), 0.15, 1.0, 0.65),
                accel_enabled=bool(req.get("accel_enabled", False)),
                accel_mode=str(req.get("accel_mode", "8step")),
                accel_strength=_clamp_float(req.get("accel_strength"), 0.0, 1.5, 1.0),
                extra_lora=req.get("extra_lora"),
                extra_lora_strength=_clamp_float(req.get("extra_lora_strength"), -5.0, 5.0, 0.8),
                custom_lora=req.get("custom_lora"),
                custom_lora_strength=_clamp_float(req.get("custom_lora_strength"), -5.0, 5.0, 0.8),
                checkpoint=req.get("checkpoint"),
                krea2_variant=str(req.get("krea2_variant") or "turbo"),
                moss_edit_enabled=moss_edit_enabled,
                moss_edit_refs=moss_edit_ref_names,
                moss_edit_strength=_clamp_float(req.get("moss_edit_strength"), 0.0, 1.5, 1.0),
                moss_edit_follow_size=bool(req.get("moss_edit_follow_size", True)),
                moss_edit_fast=bool(req.get("moss_edit_fast", False)),
                models_info=discover_models(check_remote=False),
            )
            if bool(req.get("async", False)):
                job_id = _start_gen_job(wf, meta, t0)
                self._send_json(200, {"ok": True, "status": "running", "job_id": job_id})
                return
            img = _submit_and_wait(wf)
            self._send_json(200, _build_gen_result(img, meta, t0))
        except ValueError as exc:
            self._send_json(400, {"ok": False, "error": str(exc)})
        except Exception as exc:
            self._send_json(500, {"ok": False, "error": _friendly_error(str(exc))})


def main() -> None:
    srv = ThreadingHTTPServer((HOST, PORT), Handler)
    lock_state = "password-protected" if _auth_enabled() else "OPEN (no MINI_PASS set)"
    print(f"Latent Mini v6.4 listening on http://{HOST}:{PORT} [{lock_state}] -> ComfyUI {COMFY_URL} ({COMFY_DIR})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
