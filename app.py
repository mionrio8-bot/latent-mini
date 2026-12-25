#!/usr/bin/env python3
"""Latent Mini v4 — mobile-first dark web UI server for ComfyUI (ROCm / W7900D)."""
from __future__ import annotations

import base64
import binascii
import hmac
import ipaddress
import json
import mimetypes
import os
import random
import re
import secrets
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

HOST = os.environ.get("HOST", "127.0.0.1")
PORT = int(os.environ.get("PORT", "7860"))
COMFY_URL = os.environ.get("COMFY_URL", "http://127.0.0.1:8188").rstrip("/")
COMFY_DIR = os.environ.get("COMFY_DIR", "/workspace/ComfyUI")
GEN_TIMEOUT = float(os.environ.get("GEN_TIMEOUT", "300"))
MINI_PASS = os.environ.get("MINI_PASS", "")

MAX_BODY_BYTES = 25 * 1024 * 1024
MAX_LORA_BYTES = 4 * 1024 * 1024 * 1024  # 4 GB single LoRA cap
MAX_REDIRECTS = 5
SESSION_TTL_SEC = 7 * 24 * 3600
SESSION_COOKIE = "lm_session"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
LORA_EXTS = {".safetensors"}
MIME_TO_EXT = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp"}
REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
BAD_FILENAME_CHARS = re.compile(r'[\x00-\x1f\x7f<>:"|?*]')

SESSIONS: dict[str, float] = {}
SESSIONS_LOCK = threading.Lock()
DOWNLOAD_TASKS: dict[str, dict[str, Any]] = {}
TASKS_LOCK = threading.Lock()
MAX_TASKS_KEPT = 25

MODEL_DEFAULTS: dict[str, dict[str, Any]] = {
    "anima": {"steps": 10, "cfg": 1.0, "sampler": "euler", "scheduler": "simple", "clip_type": "stable_diffusion"},
    "moss": {"steps": 25, "cfg": 2.5, "sampler": "er_sde", "scheduler": "simple", "clip_type": "moss_image"},
    "qwen21": {"steps": 25, "cfg": 1.0, "sampler": "euler", "scheduler": "simple", "clip_type": "qwen_image"},
}
ACCEL_PRESETS: dict[str, dict[str, Any]] = {
    "8step": {"label": "8步 DMD (稳)", "steps": 8, "cfg": 1.0, "sampler": "euler", "scheduler": "simple"},
    "4step": {"label": "4步 Turbo (快)", "steps": 4, "cfg": 1.0, "sampler": "euler", "scheduler": "simple"},
}
QWEN_ACCEL_PRESETS: dict[str, dict[str, Any]] = {
    "8step": {"label": "8步 Turbo", "steps": 8, "cfg": 1.0, "sampler": "euler", "scheduler": "simple"},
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
    q_clip = _pick_first(clips, ["qwen3vl_8b", "qwen3_vl_8b", "qwen3vl", "qwen_2.5_vl"], ("06b", "qwen_3_5", "qwen3.5"))
    q_vae = _pick_first(
        vaes,
        ["qwen_image_2.1_vae", "qwen_image_2_1_vae", "texture_fix_vae_for_qwen_image_2.1"],
        ("qwen_image_vae", "flux2"),
    )

    return {
        "anima": {"ready": bool(a_unet and a_clip and a_vae), "unet": a_unet, "clip": a_clip, "vae": a_vae, "defaults": dict(MODEL_DEFAULTS["anima"])},
        "moss": {"ready": bool(m_unet and m_clip and m_vae), "unet": m_unet, "clip": m_clip, "vae": m_vae, "defaults": dict(MODEL_DEFAULTS["moss"])},
        "qwen21": {"ready": bool(q_unet and q_clip and q_vae), "unet": q_unet, "clip": q_clip, "vae": q_vae, "defaults": dict(MODEL_DEFAULTS["qwen21"])},
        "moss_accel": _match_accel(loras),
        "qwen_accel": _match_qwen_accel(loras),
        "loras": loras,
        "comfy_ok": check_comfy_ok(comfy_url) if check_remote else False,
        "auth_enabled": _auth_enabled(),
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


def _list_loras_payload(comfy_dir: str | None = None, comfy_url: str | None = None, check_remote: bool = True) -> dict[str, Any]:
    cdir = comfy_dir or COMFY_DIR
    loras_dir = os.path.join(cdir, "models", "loras")
    loaded_set = get_comfy_loaded_loras(comfy_url) if check_remote else None
    items: list[dict[str, Any]] = []
    for rel in _scan_safetensors("loras", cdir):
        full = _resolve_safe_file(loras_dir, rel, LORA_EXTS)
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


def _download_url_worker(tid: str, url: str, filename: str, loras_dir: str, token: str | None = None) -> None:
    part_path = os.path.join(loras_dir, filename + ".part")
    final_path = os.path.join(loras_dir, filename)
    t0 = time.monotonic()
    downloaded = 0
    try:
        safe_url, _, _ = _validate_public_url(url)
        os.makedirs(loras_dir, exist_ok=True)
        headers = {"User-Agent": "LatentMini/4.0"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        req = urllib.request.Request(safe_url, headers=headers)
        opener = urllib.request.build_opener(_SafeRedirectHandler())
        with opener.open(req, timeout=30) as resp:
            cl_raw = resp.headers.get("Content-Length")
            total = int(cl_raw) if (cl_raw and cl_raw.isdigit()) else 0
            if total > MAX_LORA_BYTES:
                raise ValueError("文件超过 4 GB 上限，已取消下载")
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
                    if downloaded > MAX_LORA_BYTES:
                        raise ValueError("文件超过 4 GB 上限，已中止下载")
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
    headers = {"User-Agent": "LatentMini/4.0", "Accept": "application/json"}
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
    models_info: dict[str, Any] | None = None,
    has_slg: bool | None = None,
    has_qwen_edit: bool | None = None,
    comfy_dir: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if model not in MODEL_DEFAULTS:
        raise ValueError(f"不支持的模型: {model}")
    info = models_info if models_info is not None else discover_models(comfy_dir=comfy_dir, check_remote=False)
    m_info = info[model]
    if not m_info.get("ready"):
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
    wf: dict[str, Any] = {}
    seq = 1

    def add(class_type: str, inputs: dict[str, Any]) -> str:
        nonlocal seq
        nid = str(seq)
        seq += 1
        wf[nid] = {"class_type": class_type, "inputs": inputs}
        return nid

    model_id = add("UNETLoader", {"unet_name": m_info["unet"], "weight_dtype": "default"})
    clip_id = add("CLIPLoader", {"clip_name": m_info["clip"], "type": eff_clip_type})
    vae_id = add("VAELoader", {"vae_name": m_info["vae"]})

    use_accel = False
    if model == "moss" and accel_enabled:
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

    req_extra = (extra_lora or "").strip()
    if req_extra and req_extra != accel_file:
        if req_extra in set(info.get("loras", [])):
            model_id = add(
                "LoraLoaderModelOnly",
                {"model": [model_id, 0], "lora_name": req_extra, "strength_model": _clamp_float(extra_lora_strength, 0.0, 2.0, 0.8)},
            )
        else:
            warnings.append(f"未找到叠加 LoRA：{req_extra}，已跳过加载。")

    if model == "moss" and not use_accel:
        if check_slg_available() if has_slg is None else bool(has_slg):
            model_id = add(
                "SkipLayerGuidanceDiTSimple",
                {"model": [model_id, 0], "double_layers": "", "single_layers": "22", "scale": 3.0, "start_percent": 0.01, "end_percent": 0.15, "rescaling_scale": 0.0},
            )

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

    ks_id = add(
        "KSampler",
        {
            "model": [model_id, 0],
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
    dec_id = add("VAEDecode", {"samples": [ks_id, 0], "vae": [vae_id, 0]})
    add("SaveImage", {"images": [dec_id, 0], "filename_prefix": f"latent_mini_{model}"})

    return wf, {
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


def _friendly_error(raw: str) -> str:
    low = raw.lower()
    if "not in list" in low or "value_not_in_list" in low:
        return f"ComfyUI 尚未识别该模型或 LoRA（请重启 ComfyUI 后刷新重试）。详情：{raw}"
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


# ---------------------------------------------------------------------------
# HTML pages
# ---------------------------------------------------------------------------

LOGIN_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1,viewport-fit=cover">
<title>Latent Mini v4 · 登录</title>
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
  <div class="brand">Latent Mini <span class="ver">v4</span></div>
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
<title>Latent Mini v4</title>
<style>
:root{--bg:#0b0d12;--card:#131722;--card2:#191f2e;--line:rgba(255,255,255,.09);--txt:#eef2ff;--mut:#8d99b3;--acc:#7c8cff;--acc2:#5a6dff;--ok:#22c55e;--warn:#f59e0b;--err:#ef4444;--r:14px}
*{box-sizing:border-box;-webkit-tap-highlight-color:transparent}
html,body{margin:0;padding:0;background:var(--bg);color:var(--txt);font:15px/1.45 -apple-system,BlinkMacSystemFont,"PingFang SC","Noto Sans SC",sans-serif;overflow-x:hidden}
.wrap{max-width:660px;margin:0 auto;padding:12px 12px 52px}
.hdr{display:flex;align-items:center;justify-content:space-between;gap:8px;padding:4px 2px 10px;flex-wrap:wrap}
.hdr-r{display:flex;align-items:center;gap:6px}
.brand{display:flex;align-items:center;gap:8px;font-weight:700;font-size:18px}
.ver{font-size:11px;font-weight:600;padding:2px 7px;border-radius:99px;background:rgba(124,140,255,.18);color:#c7d0ff}
.conn{font-size:12px;color:var(--mut);background:var(--card);border:1px solid var(--line);border-radius:99px;padding:6px 11px;cursor:pointer;min-height:34px;display:flex;align-items:center;gap:6px}
.dot{width:8px;height:8px;border-radius:50%;background:#525d73;display:inline-block;flex-shrink:0}
.dot.ok{background:var(--ok);box-shadow:0 0 8px rgba(34,197,94,.6)}
.dot.warn{background:var(--warn)}
.nopass{margin-bottom:10px;padding:6px 10px;border-radius:99px;font-size:11px;text-align:center;background:rgba(245,158,11,.12);border:1px solid rgba(245,158,11,.35);color:#fcd34d}
.view-switch{display:grid;grid-template-columns:1fr 1fr;gap:6px;background:var(--card);border:1px solid var(--line);border-radius:var(--r);padding:5px;margin-bottom:12px}
.vbtn{border:none;background:transparent;color:var(--mut);font-weight:700;font-size:14px;min-height:40px;border-radius:10px;cursor:pointer}
.vbtn.active{background:rgba(124,140,255,.22);color:#fff}
.tabs{display:grid;grid-template-columns:repeat(3,1fr);gap:7px;margin-bottom:12px}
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
</style>
</head>
<body>
<div class="wrap">
  <header class="hdr">
    <div class="brand">Latent Mini <span class="ver">v4</span></div>
    <div class="hdr-r">
      <button class="conn" id="connBtn" type="button"><span class="dot" id="connDot"></span><span id="connTxt">检查中...</span></button>
      <button class="btn-sm __AUTH_BTN_CLS__" id="logoutBtn" type="button" style="min-height:34px;border-radius:99px;font-size:12px">退出</button>
    </div>
  </header>
  <div class="nopass __NOPASS_CLS__" id="nopassHint">当前未设密码（启动加 MINI_PASS=你的密码）</div>

  <div class="view-switch">
    <button class="vbtn active" id="vbtnGen" type="button">🎨 生图工作台</button>
    <button class="vbtn" id="vbtnLora" type="button">🧩 LoRA 广场</button>
  </div>

  <div id="viewGen">
    <div class="tabs">
      <button class="tab active" id="tabAnima" type="button"><span class="tab-t">Anima Turbo v1.2b</span><span class="tab-s"><span class="dot" id="dotAnima"></span><span id="stAnima">检测中</span></span></button>
      <button class="tab" id="tabMoss" type="button"><span class="tab-t">MOSS-Image</span><span class="tab-s"><span class="dot" id="dotMoss"></span><span id="stMoss">检测中</span></span></button>
      <button class="tab" id="tabQwen" type="button"><span class="tab-t">Qwen-Image-2.1</span><span class="tab-s"><span class="dot" id="dotQwen"></span><span id="stQwen">检测中</span></span></button>
    </div>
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
          <div class="field" style="margin-top:0"><label>CLIP 类型</label><select id="clipType"><option value="stable_diffusion">stable_diffusion</option><option value="moss_image">moss_image</option><option value="qwen_image">qwen_image</option><option value="flux">flux</option></select></div>
          <div class="field" style="margin-top:0"><label>Sampler</label><select id="sampler"><option value="euler">euler</option><option value="euler_ancestral">euler_ancestral</option><option value="er_sde">er_sde</option><option value="dpmpp_2m">dpmpp_2m</option><option value="dpmpp_2m_sde">dpmpp_2m_sde</option><option value="uni_pc">uni_pc</option></select></div>
          <div class="field" style="margin-top:0"><label>Scheduler</label><select id="scheduler"><option value="simple">simple</option><option value="normal">normal</option><option value="karras">karras</option><option value="beta">beta</option><option value="sgm_uniform">sgm_uniform</option></select></div>
        </div>
        <div class="field" style="margin-top:10px"><label>可选叠加 LoRA</label><select id="extraLora"><option value="">不使用</option></select></div>
        <div class="range-row"><span style="font-size:12px;color:var(--mut)">LoRA 强度</span><input type="range" id="extraLoraStr" min="0" max="2" step="0.05" value="0.8"><span class="range-val" id="extraLoraStrVal">0.80</span></div>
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
</div>

<div class="modal" id="modal">
  <img id="modalImg" alt="放大预览">
  <div class="actions"><button type="button" class="btn-sm pri" id="modalReuse">🔁 用这张图生图</button><a class="btn-sm" id="modalOpen" target="_blank" rel="noopener">查看原图</a><button type="button" class="btn-sm" id="modalClose">关闭</button></div>
</div>

<script>
const $ = id => document.getElementById(id);
const DEF = {
  anima: { steps: 10, cfg: 1.0, sampler: "euler", scheduler: "simple", clip_type: "stable_diffusion" },
  moss: { steps: 25, cfg: 2.5, sampler: "er_sde", scheduler: "simple", clip_type: "moss_image" },
  qwen21: { steps: 25, cfg: 1.0, sampler: "euler", scheduler: "simple", clip_type: "qwen_image" }
};
const state = {
  model: "anima", width: 1024, height: 1024, models: null, accelMode: "8step",
  saved: { anima: { ...DEF.anima }, moss: { ...DEF.moss }, qwen21: { ...DEF.qwen21 } },
  refB64: null, refOutput: null, lastFile: null, modalFile: null, timer: null,
  loraSource: "civitai", loraPollTimer: null, delConfirm: null, delTimer: null,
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
const isMossAccelOn = () => state.model === "moss" && $("accelToggle").checked;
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
  if (isAccelOn()) return;
  state.saved[state.model] = {
    steps: safeSteps(false), cfg: safeCfg(false),
    sampler: $("sampler").value || DEF[state.model].sampler,
    scheduler: $("scheduler").value || DEF[state.model].scheduler,
    clip_type: $("clipType").value || DEF[state.model].clip_type
  };
}
function syncUI() {
  const steps = safeSteps(false), cfg = safeCfg(false), mossOn = isMossAccelOn(), qwenOn = isQwenAccelOn(), accelOn = mossOn || qwenOn;
  const isOne = Math.abs(cfg - 1.0) < 0.001;
  $("cfgTip").classList.toggle("show", isOne);
  $("negPrompt").classList.toggle("dimmed", isOne || accelOn);
  $("negSub").textContent = accelOn ? "加速模式 CFG=1 已弱化" : (isOne ? "CFG=1 不生效" : "Negative");
  document.querySelectorAll("#stepPills .pill").forEach(b => b.classList.toggle("active", Number(b.dataset.s) === steps));
  const badge = $("paramBadge");
  badge.classList.toggle("on", accelOn);
  const modeTxt = mossOn ? ("加速 " + (state.accelMode === "4step" ? "4步" : "8步")) : (qwenOn ? "加速 8步 Turbo" : "标准模式");
  badge.textContent = modeTxt + " · " + steps + "步 · CFG " + cfg;
  $("accelControls").classList.toggle("accel-off", !mossOn);
  $("accelHint").textContent = mossOn ? "已启用 · 自动设 CFG=1.0 / Euler" : "（开启上方开关后生效）";
  $("accelCtrlSub").textContent = mossOn ? "已生效" : "未启用";
  $("qwenAccelControls").classList.toggle("accel-off", !qwenOn);
  $("qwenAccelHint").textContent = qwenOn ? "已启用 · 自动设 CFG=1.0 / Euler" : "（开启上方开关后生效）";
  $("qwenAccelCtrlSub").textContent = qwenOn ? "已生效" : "未启用";
  $("qwenDimTip").classList.toggle("show", state.model === "qwen21");
  $("hrTip").classList.toggle("show", mossOn && state.accelMode === "4step" && state.width * state.height > 1024 * 1024);
  const isQwenRef = state.model === "qwen21" && !!(state.refB64 || state.refOutput);
  $("denoiseSub").textContent = isQwenRef ? "Qwen 编辑自动 denoise=1.0" : "";
  $("denoise").classList.toggle("dimmed", isQwenRef);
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
    state.saved.moss = { steps: safeSteps(false), cfg: safeCfg(false), sampler: $("sampler").value || DEF.moss.sampler, scheduler: $("scheduler").value || DEF.moss.scheduler, clip_type: $("clipType").value || DEF.moss.clip_type };
    applyParams({ steps: accelSteps(state.accelMode), cfg: 1.0, sampler: "euler", scheduler: "simple", clip_type: state.saved.moss.clip_type });
  } else {
    applyParams(state.saved.moss || DEF.moss);
  }
}
function applyQwenAccelToggle(on) {
  if (on) {
    const curSteps = safeSteps(false);
    state.saved.qwen21 = { steps: curSteps, cfg: safeCfg(false), sampler: $("sampler").value || DEF.qwen21.sampler, scheduler: $("scheduler").value || DEF.qwen21.scheduler, clip_type: $("clipType").value || DEF.qwen21.clip_type };
    const nextSteps = (curSteps >= 4 && curSteps <= 12) ? curSteps : 8;
    applyParams({ steps: nextSteps, cfg: 1.0, sampler: "euler", scheduler: "simple", clip_type: state.saved.qwen21.clip_type });
  } else {
    applyParams(state.saved.qwen21 || DEF.qwen21);
  }
}
function switchView(v) {
  const isGen = v === "gen";
  $("vbtnGen").classList.toggle("active", isGen);
  $("vbtnLora").classList.toggle("active", !isGen);
  $("viewGen").classList.toggle("hidden", !isGen);
  $("viewLora").classList.toggle("hidden", isGen);
  if (!isGen) loadLoras();
  else stopLoraPoll();
}
function switchModel(m) {
  if (m === state.model) return;
  saveCurrentManual();
  state.model = m;
  $("tabAnima").classList.toggle("active", m === "anima");
  $("tabMoss").classList.toggle("active", m === "moss");
  $("tabQwen").classList.toggle("active", m === "qwen21");
  $("accelCard").classList.toggle("hidden", m !== "moss");
  $("qwenAccelCard").classList.toggle("hidden", m !== "qwen21");
  if (m === "moss" && $("accelToggle").checked) {
    applyParams({ steps: accelSteps(state.accelMode), cfg: 1.0, sampler: "euler", scheduler: "simple", clip_type: (state.saved.moss && state.saved.moss.clip_type) || DEF.moss.clip_type });
  } else if (m === "qwen21" && $("qwenAccelToggle").checked) {
    const s = (state.saved.qwen21 && state.saved.qwen21.steps) || 8;
    applyParams({ steps: (s >= 4 && s <= 12) ? s : 8, cfg: 1.0, sampler: "euler", scheduler: "simple", clip_type: (state.saved.qwen21 && state.saved.qwen21.clip_type) || DEF.qwen21.clip_type });
  } else {
    applyParams(state.saved[m] || DEF[m]);
  }
}
function setRefOutput(filename, url) {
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
  const sel = $("extraLora"), cur = sel.value;
  sel.innerHTML = '<option value="">不使用</option>';
  (list || []).forEach(f => { const o = document.createElement("option"); o.value = f; o.textContent = f; sel.appendChild(o); });
  if (cur && (list || []).includes(cur)) sel.value = cur;
}
async function loadModels() {
  try {
    const d = await (await apiFetch("/models")).json();
    state.models = d;
    $("connDot").classList.toggle("ok", !!d.comfy_ok);
    $("connTxt").textContent = d.comfy_ok ? "ComfyUI 在线" : "ComfyUI 离线";
    for (const [k, dot, st] of [["anima", "dotAnima", "stAnima"], ["moss", "dotMoss", "stMoss"], ["qwen21", "dotQwen", "stQwen"]]) {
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
    populateExtraLoras(d.loras || []);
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
      showMsg("已选用叠加 LoRA：" + it.name, "ok");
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

// --- Event bindings ---
$("vbtnGen").onclick = () => switchView("gen");
$("vbtnLora").onclick = () => switchView("lora");
$("logoutBtn").onclick = async () => { try { await fetch("/logout", { method: "POST" }); } finally { location.replace("/"); } };
$("tabAnima").onclick = () => switchModel("anima");
$("tabMoss").onclick = () => switchModel("moss");
$("tabQwen").onclick = () => switchModel("qwen21");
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
$("extraLoraStr").oninput = e => $("extraLoraStrVal").textContent = fmt(e.target.value);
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

$("genBtn").onclick = async () => {
  showMsg(""); const stepsVal = safeSteps(true), cfgVal = safeCfg(true); syncUI();
  const btn = $("genBtn"), t0 = Date.now(); btn.disabled = true; btn.textContent = "生成中... 0s";
  state.timer = setInterval(() => { btn.textContent = "生成中... " + Math.floor((Date.now() - t0) / 1000) + "s"; }, 500);
  try {
    const accelStrengthVal = state.model === "qwen21" ? Number($("qwenAccelStr").value) : Number($("accelStr").value);
    const payload = {
      model: state.model, prompt: $("prompt").value.trim(), negative_prompt: $("negPrompt").value.trim(),
      width: state.width, height: state.height, steps: stepsVal, cfg: cfgVal,
      seed: $("seed").value === "" ? -1 : Number($("seed").value),
      sampler: $("sampler").value, scheduler: $("scheduler").value, clip_type: $("clipType").value,
      denoise: Number($("denoise").value), accel_enabled: isAccelOn(), accel_mode: state.accelMode,
      accel_strength: accelStrengthVal, extra_lora: $("extraLora").value || null,
      extra_lora_strength: Number($("extraLoraStr").value)
    };
    if (state.refB64) payload.ref_image_b64 = state.refB64;
    else if (state.refOutput) payload.ref_output_file = state.refOutput;
    const d = await (await apiFetch("/generate", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) })).json();
    if (!d.ok) { showMsg(d.error || "生成失败", "err"); return; }
    state.lastFile = d; $("resImg").src = d.image_url; $("openOrig").href = d.image_url; $("dlBtn").href = d.image_url; $("dlBtn").download = d.filename || "output.png"; $("resCard").classList.remove("hidden");
    const tags = [d.width + "×" + d.height, d.steps + "步", "CFG " + d.cfg, (d.sampler || payload.sampler) + "/" + (d.scheduler || payload.scheduler)];
    if (d.accel_used) tags.push("加速 " + d.accel_used);
    tags.push("Seed " + d.seed, d.elapsed + "s");
    const meta = $("resMeta"); meta.innerHTML = ""; tags.forEach(t => { const s = document.createElement("span"); s.textContent = t; meta.appendChild(s); });
    if (d.warning) showMsg(d.warning, "warn");
    loadGallery();
  } catch (e) { showMsg("请求失败：" + e.message, "err"); }
  finally { clearInterval(state.timer); btn.disabled = false; btn.textContent = "生成图像"; }
};
syncUI(); loadModels(); loadGallery();
</script>
</body>
</html>
"""


def _render_main_html() -> bytes:
    enabled = _auth_enabled()
    html = HTML_PAGE.replace("/*__AUTH_ENABLED__*/false", "true" if enabled else "false")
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

    def _read_json_obj(self) -> dict[str, Any] | None:
        try:
            raw = self._read_body()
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
        elif path == "/gallery":
            self._send_json(200, _list_gallery())
        elif path == "/loras/list":
            self._send_json(200, _list_loras_payload())
        elif path == "/loras/search":
            qs = urllib.parse.parse_qs(parsed.query)
            source = qs.get("source", ["civitai"])[0]
            q = qs.get("q", [""])[0]
            token = qs.get("token", [""])[0].strip() or None
            self._send_json(200, _search_loras(source, q, token))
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

    def do_POST(self) -> None:
        path = urllib.parse.urlsplit(self.path).path
        if path == "/login":
            self._handle_login()
            return
        if path == "/logout":
            self._handle_logout()
            return

        if not self._require_auth():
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
            target = _resolve_safe_file(loras_dir, name, LORA_EXTS)
            if not target:
                self._send_json(400, {"ok": False, "error": "文件不存在或路径非法"})
                return
            try:
                os.remove(target)
                self._send_json(200, {"deleted": name, **_list_loras_payload()})
            except Exception as exc:
                self._send_json(500, {"ok": False, "error": f"删除失败：{exc}"})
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
                extra_lora_strength=_clamp_float(req.get("extra_lora_strength"), 0.0, 2.0, 0.8),
                models_info=discover_models(check_remote=False),
            )
            img = _submit_and_wait(wf)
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
            if meta["warnings"]:
                res["warning"] = "；".join(meta["warnings"])
            self._send_json(200, res)
        except ValueError as exc:
            self._send_json(400, {"ok": False, "error": str(exc)})
        except Exception as exc:
            self._send_json(500, {"ok": False, "error": _friendly_error(str(exc))})


def main() -> None:
    srv = ThreadingHTTPServer((HOST, PORT), Handler)
    lock_state = "password-protected" if _auth_enabled() else "OPEN (no MINI_PASS set)"
    print(f"Latent Mini v4 listening on http://{HOST}:{PORT} [{lock_state}] -> ComfyUI {COMFY_URL} ({COMFY_DIR})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
