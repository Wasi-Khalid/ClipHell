"""Environment readiness checks and one-click model/CUDA runtime setup."""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import threading
import urllib.request
import zipfile
from pathlib import Path
from typing import Optional

import requests

from . import cancel, config

_lock = threading.Lock()
_task_state: dict = {
    "running": False,
    "step": "",
    "progress": 0,
    "message": "",
    "error": None,
}

CUDA_WHEEL_PACKAGES: tuple[str, ...] = (
    "nvidia-cublas-cu12",
    "nvidia-cuda-runtime-cu12",
)


def _update_task(**fields) -> None:
    with _lock:
        _task_state.update(fields)


def get_task_state() -> dict:
    with _lock:
        return dict(_task_state)


def check_ffmpeg() -> dict:
    ff = shutil.which("ffmpeg")
    fp = shutil.which("ffprobe")
    if not ff or not fp:
        return {"ok": False, "detail": "ffmpeg or ffprobe not found on PATH"}
    try:
        res = subprocess.run(
            [ff, "-filters"],
            capture_output=True,
            text=True,
            timeout=5,
            creationflags=cancel.popen_flags(),
        )
        has_ass = " ass " in res.stdout or " subtitles " in res.stdout
    except Exception:
        has_ass = False
    if not has_ass:
        return {"ok": False, "detail": "ffmpeg is missing libass (ass/subtitles filters)"}
    return {"ok": True, "detail": "Ready (libass enabled)"}


def check_js_runtime() -> dict:
    if shutil.which("deno"):
        return {"ok": True, "runtime": "deno", "detail": "Deno ready"}
    if shutil.which("node"):
        return {"ok": True, "runtime": "node", "detail": "Node.js ready"}
    return {"ok": False, "runtime": None, "detail": "Deno/Node not installed (optional YouTube fallback)"}


def is_whisper_cached(model_name: str) -> bool:
    try:
        from faster_whisper.utils import download_model

        download_model(
            model_name,
            local_files_only=True,
            cache_dir=str(config.MODELS_DIR / "whisper"),
        )
        return True
    except Exception:
        return False


def list_ollama_tags(ollama_url: str) -> tuple[bool, list[str]]:
    try:
        resp = requests.get(f"{ollama_url}/api/tags", timeout=1.5)
        if resp.status_code != 200:
            return False, []
        names = [str(m.get("name", "")) for m in resp.json().get("models", []) if m.get("name")]
        return True, names
    except Exception:
        return False, []


def _tag_matches(target: str, installed: list[str]) -> bool:
    t = target.strip().lower()
    if not t:
        return False
    return any(n.lower() == t or (":" not in t and n.lower() == f"{t}:latest") for n in installed)


def check_environment() -> dict:
    settings = config.load_runtime_settings()
    ff = check_ffmpeg()
    js = check_js_runtime()
    whisper_ok = is_whisper_cached(settings.whisper_model)

    provider = config.resolve_ai_provider()
    ollama_exe = settings.ollama_exe
    ollama_installed = bool(ollama_exe and os.path.exists(ollama_exe))
    ollama_running, tags = list_ollama_tags(settings.ollama_url)
    llm_ready = _tag_matches(settings.ollama_model, tags) if ollama_running else False

    if provider in ("gemini", "claude"):
        ai = {
            "provider": provider,
            "model": settings.gemini_model if provider == "gemini" else settings.claude_model,
            "ok": True,
            "ollama_installed": ollama_installed,
            "ollama_running": ollama_running,
            "model_ready": True,
            "detail": f"Configured via {provider.title()} API key",
        }
    elif provider == "ollama":
        ai = {
            "provider": "ollama",
            "model": settings.ollama_model,
            "ok": ollama_running and llm_ready,
            "ollama_installed": ollama_installed,
            "ollama_running": ollama_running,
            "model_ready": llm_ready,
            "detail": (
                "Ready"
                if (ollama_running and llm_ready)
                else ("Ollama not running" if ollama_installed else "Ollama not installed")
            ),
        }
    else:
        ai = {
            "provider": "heuristic",
            "model": "built-in",
            "ok": True,
            "ollama_installed": ollama_installed,
            "ollama_running": ollama_running,
            "model_ready": True,
            "detail": "Heuristic moment detection active",
        }

    cuda_ok = config.is_cuda_available()
    cuda_needed = config.needs_cuda_runtime()
    dev, ctype = config.resolve_whisper_runtime(settings.whisper_device)
    return {
        "app_version": config.APP_VERSION,
        "ready": bool(ff["ok"] and whisper_ok and ai["ok"]),
        "ffmpeg": ff,
        "js_runtime": js,
        "whisper": {
            "model": settings.whisper_model,
            "ok": whisper_ok,
            "runtime": f"{dev} ({ctype})",
            "detail": "Cached locally" if whisper_ok else "Model download required",
        },
        "cuda": {
            "available": cuda_ok,
            "needs_runtime": cuda_needed,
            "detail": (
                "CUDA 12 ready"
                if cuda_ok
                else ("NVIDIA GPU detected — CUDA 12 runtime install needed" if cuda_needed else "CPU mode")
            ),
        },
        "ai": ai,
        "task": get_task_state(),
    }


def download_with_progress(
    url: str,
    dest: Path,
    *,
    label: str,
    pct_start: int,
    pct_end: int,
    step_name: str = "download",
) -> Path:
    """Stream-download a file reporting live MB and percentage progress."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length") or 0)
        done = 0
        with dest.open("wb") as fh:
            for chunk in resp.iter_content(chunk_size=1024 * 256):
                if not chunk:
                    continue
                fh.write(chunk)
                done += len(chunk)
                if total > 0:
                    frac = min(1.0, done / total)
                    pct = int(pct_start + (pct_end - pct_start) * frac)
                    msg = f"{label} ({done / 1e6:.1f} / {total / 1e6:.1f} MB)"
                else:
                    pct = pct_start
                    msg = f"{label} ({done / 1e6:.1f} MB)"
                _update_task(step=step_name, progress=pct, message=msg)
    return dest


def _parse_version_key(version: str) -> tuple:
    import re

    parts = []
    for tok in re.split(r"[.\-+_]", version):
        if tok.isdigit():
            parts.append((1, int(tok)))
        else:
            parts.append((0, tok))
    return tuple(parts)


def _resolve_win_amd64_wheel_url(meta: dict) -> Optional[str]:
    """Find the newest non-yanked win_amd64 wheel URL from PyPI metadata.

    Checks the latest release (`urls`) first, then falls back to `releases`
    sorted by descending version so Linux-only patch releases (such as
    nvidia-cublas-cu12 12.9.3.13) never break Windows installs.
    """
    for file_info in meta.get("urls", []):
        if file_info.get("yanked"):
            continue
        fname = str(file_info.get("filename", ""))
        if fname.endswith(".whl") and "win_amd64" in fname:
            return str(file_info["url"])

    releases = meta.get("releases", {})
    if isinstance(releases, dict):
        for ver in sorted(releases.keys(), key=_parse_version_key, reverse=True):
            files = releases.get(ver) or []
            for file_info in files:
                if file_info.get("yanked"):
                    continue
                fname = str(file_info.get("filename", ""))
                if fname.endswith(".whl") and "win_amd64" in fname:
                    return str(file_info["url"])
    return None


def _download_cuda_runtime_windows() -> None:
    """Download official win_amd64 CUDA 12 wheels from PyPI with live progress and extract DLLs."""
    config.CUDA_BIN_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for idx, pkg in enumerate(CUDA_WHEEL_PACKAGES):
            p_start = 10 + idx * 22
            p_end = p_start + 20
            meta = requests.get(f"https://pypi.org/pypi/{pkg}/json", timeout=30).json()
            wheel_url = _resolve_win_amd64_wheel_url(meta)
            if not wheel_url:
                raise RuntimeError(f"Could not locate win_amd64 wheel for {pkg}")
            whl_path = Path(tmp) / f"{pkg}.whl"
            download_with_progress(
                wheel_url,
                whl_path,
                label=f"Downloading {pkg}",
                pct_start=p_start,
                pct_end=p_end,
                step_name="cuda",
            )
            with zipfile.ZipFile(whl_path, "r") as zf:
                for member in zf.namelist():
                    if member.lower().endswith(".dll"):
                        dest = config.CUDA_BIN_DIR / Path(member).name
                        with zf.open(member) as src, dest.open("wb") as dst:
                            shutil.copyfileobj(src, dst)
    config.register_cuda_dll_dir()


def _ensure_ollama_running(ollama_url: str, timeout: float = 15.0) -> bool:
    import time

    running, _ = list_ollama_tags(ollama_url)
    if running:
        return True
    exe = config.find_ollama_binary()
    if not exe or not os.path.exists(exe):
        return False
    try:
        subprocess.Popen(
            [exe, "serve"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=cancel.popen_flags(),
        )
    except OSError:
        return False
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        running, _ = list_ollama_tags(ollama_url)
        if running:
            return True
        time.sleep(0.5)
    return False


def start_ollama_service() -> dict:
    settings = config.load_runtime_settings()
    if not config.find_ollama_binary():
        return {"ok": False, "detail": "Ollama is not installed yet."}
    started = _ensure_ollama_running(settings.ollama_url, timeout=15.0)
    return {
        "ok": started,
        "detail": "Ollama started" if started else "Could not start Ollama server.",
    }


def _install_ollama_binary() -> None:
    if config.find_ollama_binary():
        return
    if os.name == "nt":
        winget = shutil.which("winget")
        if winget:
            res = subprocess.run(
                [winget, "install", "-e", "--id", "Ollama.Ollama",
                 "--accept-package-agreements", "--accept-source-agreements"],
                capture_output=True, text=True, timeout=600,
                creationflags=cancel.popen_flags(),
            )
            if res.returncode == 0 and config.find_ollama_binary():
                return
        raise RuntimeError("Install Ollama from https://ollama.com/download/windows and retry.")
    brew = shutil.which("brew")
    if brew:
        res = subprocess.run([brew, "install", "--cask", "ollama"], capture_output=True, text=True, timeout=600)
        if res.returncode == 0 and config.find_ollama_binary():
            return
    raise RuntimeError("Install Ollama from https://ollama.com/download and retry.")


def start_prepare(
    *,
    install_ollama: bool = False,
    pull_llm: bool = True,
    download_whisper: bool = True,
    install_cuda: bool = False,
) -> dict:
    with _lock:
        if _task_state["running"]:
            return dict(_task_state)
        _task_state.update({
            "running": True,
            "step": "starting",
            "progress": 5,
            "message": "Starting setup…",
            "error": None,
        })

    def _worker() -> None:
        settings = config.load_runtime_settings()
        try:
            if install_ollama and not config.find_ollama_binary():
                _update_task(step="ollama", progress=12, message="Installing Ollama…")
                _install_ollama_binary()

            if install_cuda and os.name == "nt":
                _download_cuda_runtime_windows()

            if download_whisper:
                _update_task(
                    step="whisper",
                    progress=55,
                    message=f"Downloading Whisper model ({settings.whisper_model})…",
                )
                from faster_whisper.utils import download_model

                cache = config.MODELS_DIR / "whisper"
                cache.mkdir(parents=True, exist_ok=True)
                download_model(settings.whisper_model, cache_dir=str(cache))

            if pull_llm and config.resolve_ai_provider() == "ollama":
                _update_task(
                    step="llm",
                    progress=75,
                    message="Starting Ollama service…",
                )
                if not _ensure_ollama_running(settings.ollama_url):
                    raise RuntimeError("Ollama server could not be started.")
                _update_task(
                    step="llm",
                    progress=82,
                    message=f"Pulling Ollama model ({settings.ollama_model})…",
                )
                resp = requests.post(
                    f"{settings.ollama_url}/api/pull",
                    json={"name": settings.ollama_model, "stream": False},
                    timeout=900,
                )
                if resp.status_code != 200:
                    raise RuntimeError(f"Ollama pull failed: HTTP {resp.status_code}")

            _update_task(running=False, step="done", progress=100, message="Setup complete", error=None)
        except Exception as exc:
            _update_task(running=False, step="error", progress=0, message="Setup failed", error=str(exc))

    threading.Thread(target=_worker, daemon=True, name="cliphell-setup").start()
    return get_task_state()
