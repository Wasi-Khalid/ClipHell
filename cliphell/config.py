"""Runtime paths, tool discovery, AI/Whisper settings, and CUDA checks."""
from __future__ import annotations

import os
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv, set_key, unset_key

IS_FROZEN: bool = bool(getattr(sys, "frozen", False))
REPO_ROOT: Path = Path(__file__).resolve().parent.parent
BUNDLE_ROOT: Path = Path(getattr(sys, "_MEIPASS", REPO_ROOT)) if IS_FROZEN else REPO_ROOT


def _resolve_app_home() -> Path:
    if not IS_FROZEN:
        return REPO_ROOT
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "ClipHell"
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "ClipHell"
    xdg = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(xdg) / "ClipHell"


def _extend_system_path() -> None:
    """Expose bundled binaries and common macOS/Windows tool install dirs."""
    candidates: list[Path] = [
        BUNDLE_ROOT / "bin",
        BUNDLE_ROOT.parent / "Resources" / "bin",
    ]
    if sys.platform == "darwin":
        candidates.extend([
            Path("/opt/homebrew/opt/ffmpeg-full/bin"),
            Path("/opt/homebrew/bin"),
            Path("/usr/local/opt/ffmpeg-full/bin"),
            Path("/usr/local/bin"),
        ])
    elif os.name == "nt":
        local = Path(os.environ.get("LOCALAPPDATA", ""))
        home = Path.home()
        candidates.extend([
            local / "Microsoft" / "WinGet" / "Links",
            local / "Programs" / "Ollama",
            home / ".deno" / "bin",
        ])

    existing = [p for p in os.environ.get("PATH", "").split(os.pathsep) if p]
    front = [str(d) for d in candidates if d.is_dir()]
    front_set = set(front)
    rest = [p for p in existing if p not in front_set]
    if front:
        os.environ["PATH"] = os.pathsep.join(front + rest)


APP_HOME: Path = _resolve_app_home()
APP_HOME.mkdir(parents=True, exist_ok=True)
ENV_PATH: Path = APP_HOME / ".env"

if IS_FROZEN and (BUNDLE_ROOT / ".env").is_file() and not ENV_PATH.is_file():
    load_dotenv(BUNDLE_ROOT / ".env", override=False)
load_dotenv(ENV_PATH, override=True)
_extend_system_path()

DATA_DIR: Path = Path(os.environ.get("CLIPHELL_DATA_DIR") or (APP_HOME / "data"))
JOBS_DIR: Path = DATA_DIR / "jobs"
MODELS_DIR: Path = DATA_DIR / "models"
CUDA_BIN_DIR: Path = DATA_DIR / "cuda_bin"
COOKIES_PATH: Path = DATA_DIR / "youtube_cookies.txt"
STATIC_DIR: Path = BUNDLE_ROOT / "static"
FONTS_DIR: Path = BUNDLE_ROOT / "fonts"

for _folder in (JOBS_DIR, MODELS_DIR):
    _folder.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("HF_HOME", str(MODELS_DIR / "hf"))

WHISPER_MODELS: tuple[str, ...] = (
    "tiny.en",
    "base.en",
    "distil-small.en",
    "small.en",
    "distil-medium.en",
    "medium.en",
    "large-v3-turbo",
    "tiny",
    "base",
    "small",
    "medium",
)
WHISPER_DEVICES: tuple[str, ...] = ("auto", "cpu", "cuda")
MAX_VIDEO_HOURS: int = 4
DEFAULT_OLLAMA_URL: str = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_MODEL: str = "qwen3.5:4b"
DEFAULT_WHISPER_MODEL: str = "distil-small.en"
DEFAULT_GEMINI_MODEL: str = "gemini-2.5-flash"
DEFAULT_CLAUDE_MODEL: str = "claude-sonnet-4-20250514"


def register_cuda_dll_dir() -> None:
    """Make downloaded CUDA 12 runtime DLLs discoverable by the loader."""
    if not CUDA_BIN_DIR.is_dir():
        return
    folder = str(CUDA_BIN_DIR)
    parts = [p for p in os.environ.get("PATH", "").split(os.pathsep) if p]
    if folder not in parts:
        os.environ["PATH"] = os.pathsep.join([folder] + parts)
    if os.name == "nt" and hasattr(os, "add_dll_directory"):
        try:
            os.add_dll_directory(folder)
        except OSError:
            pass


register_cuda_dll_dir()


def find_ollama_binary() -> str:
    explicit = os.environ.get("OLLAMA_EXE", "").strip().strip('"')
    if explicit:
        return explicit
    found = shutil.which("ollama")
    if found:
        return found
    if os.name == "nt":
        cand = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe"
        if cand.is_file():
            return str(cand)
    elif sys.platform == "darwin":
        for root in (Path("/Applications"), Path.home() / "Applications"):
            cand = root / "Ollama.app" / "Contents" / "Resources" / "ollama"
            if cand.is_file():
                return str(cand)
    return ""


def _cublas_ready() -> bool:
    if os.name != "nt":
        return True
    register_cuda_dll_dir()
    try:
        import ctypes

        ctypes.WinDLL("cublas64_12.dll")
        return True
    except OSError:
        return False


def _cuda_device_count() -> int:
    try:
        import ctranslate2

        return int(ctranslate2.get_cuda_device_count())
    except Exception:
        return 0


def is_cuda_available() -> bool:
    return _cuda_device_count() > 0 and _cublas_ready()


def needs_cuda_runtime() -> bool:
    return os.name == "nt" and _cuda_device_count() > 0 and not _cublas_ready()


def missing_required_tools() -> list[str]:
    return [tool for tool in ("ffmpeg", "ffprobe") if not shutil.which(tool)]


def read_version() -> str:
    env_ver = (os.environ.get("CLIPHELL_VERSION") or "").strip().lstrip("v")
    if env_ver:
        return env_ver
    pyproject = BUNDLE_ROOT / "pyproject.toml"
    if pyproject.is_file():
        text = pyproject.read_text(encoding="utf-8", errors="replace")
        match = re.search(r'^version\s*=\s*"([^"]+)"', text, re.MULTILINE)
        if match:
            return match.group(1)
    return "2.0.0"


APP_VERSION: str = read_version()


@dataclass
class RuntimeSettings:
    ai_provider_override: str
    ollama_url: str
    ollama_model: str
    ollama_ctx: int
    whisper_model: str
    whisper_device: str
    whisper_beam_size: int
    gemini_model: str
    claude_model: str

    @property
    def ollama_exe(self) -> str:
        return find_ollama_binary()


def _parse_beam(raw: Optional[str]) -> int:
    try:
        return max(1, min(5, int(raw or "1")))
    except ValueError:
        return 1


def _parse_ctx(raw: Optional[str]) -> int:
    try:
        return max(2048, int(raw or "8192"))
    except ValueError:
        return 8192


def load_runtime_settings() -> RuntimeSettings:
    model = os.environ.get("WHISPER_MODEL", DEFAULT_WHISPER_MODEL).strip()
    if model not in WHISPER_MODELS:
        model = DEFAULT_WHISPER_MODEL
    device = os.environ.get("WHISPER_DEVICE", "auto").strip().lower()
    if device not in WHISPER_DEVICES:
        device = "auto"
    return RuntimeSettings(
        ai_provider_override=os.environ.get("AI_PROVIDER", "").strip().lower(),
        ollama_url=os.environ.get("OLLAMA_URL", DEFAULT_OLLAMA_URL).rstrip("/"),
        ollama_model=os.environ.get("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL).strip() or DEFAULT_OLLAMA_MODEL,
        ollama_ctx=_parse_ctx(os.environ.get("OLLAMA_CTX")),
        whisper_model=model,
        whisper_device=device,
        whisper_beam_size=_parse_beam(os.environ.get("WHISPER_BEAM_SIZE")),
        gemini_model=os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL,
        claude_model=os.environ.get("CLAUDE_MODEL", DEFAULT_CLAUDE_MODEL).strip() or DEFAULT_CLAUDE_MODEL,
    )


def resolve_ai_provider() -> Optional[str]:
    forced = os.environ.get("AI_PROVIDER", "").strip().lower()
    if forced in ("ollama", "gemini", "claude"):
        return forced
    if forced in ("none", "basic"):
        return None
    if os.environ.get("GEMINI_API_KEY", "").strip() or os.environ.get("GOOGLE_API_KEY", "").strip():
        return "gemini"
    if os.environ.get("ANTHROPIC_API_KEY", "").strip() or os.environ.get("ANTHROPIC_AUTH_TOKEN", "").strip():
        return "claude"
    exe = find_ollama_binary()
    if exe and os.path.exists(exe):
        return "ollama"
    return None


def resolve_whisper_runtime(device_pref: Optional[str] = None) -> tuple[str, str]:
    pref = (device_pref or os.environ.get("WHISPER_DEVICE", "auto")).strip().lower()
    if pref == "cuda" or (pref == "auto" and is_cuda_available()):
        return "cuda", "int8_float16"
    return "cpu", "int8"


def public_settings() -> dict:
    s = load_runtime_settings()
    gem = (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
    cla = (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN") or "").strip()
    dev, ctype = resolve_whisper_runtime(s.whisper_device)
    ollama_exe = s.ollama_exe
    return {
        "app_version": APP_VERSION,
        "ai_provider": s.ai_provider_override,
        "active_provider": resolve_ai_provider(),
        "ollama_model": s.ollama_model,
        "ollama_installed": bool(ollama_exe and os.path.exists(ollama_exe)),
        "whisper_model": s.whisper_model,
        "whisper_device": s.whisper_device,
        "whisper_beam_size": s.whisper_beam_size,
        "whisper_models": list(WHISPER_MODELS),
        "cuda_available": is_cuda_available(),
        "cuda_needs_runtime": needs_cuda_runtime(),
        "whisper_runtime": f"{dev} ({ctype})",
        "gemini_set": bool(gem),
        "claude_set": bool(cla),
        "data_dir": str(DATA_DIR),
        "frozen": IS_FROZEN,
    }


def update_settings(
    *,
    ai_provider: Optional[str] = None,
    ollama_model: Optional[str] = None,
    whisper_model: Optional[str] = None,
    whisper_device: Optional[str] = None,
    whisper_beam_size: Optional[int] = None,
    gemini_api_key: Optional[str] = None,
    anthropic_api_key: Optional[str] = None,
    clear_gemini: bool = False,
    clear_claude: bool = False,
) -> dict:
    ENV_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not ENV_PATH.exists():
        ENV_PATH.write_text("", encoding="utf-8")
    try:
        os.chmod(ENV_PATH, 0o600)
    except OSError:
        pass

    def _write(key: str, value: Optional[str], remove: bool = False) -> None:
        if remove or value is None or not value.strip():
            os.environ.pop(key, None)
            unset_key(str(ENV_PATH), key)
        else:
            clean = value.strip()
            os.environ[key] = clean
            set_key(str(ENV_PATH), key, clean, quote_mode="never")

    if ai_provider is not None:
        val = ai_provider.strip().lower()
        if val in ("", "auto"):
            _write("AI_PROVIDER", None, remove=True)
        elif val in ("ollama", "gemini", "claude", "none", "basic"):
            _write("AI_PROVIDER", val)

    if ollama_model is not None and ollama_model.strip():
        _write("OLLAMA_MODEL", ollama_model)

    if whisper_model is not None and whisper_model.strip() in WHISPER_MODELS:
        _write("WHISPER_MODEL", whisper_model)

    if whisper_device is not None and whisper_device.strip().lower() in WHISPER_DEVICES:
        _write("WHISPER_DEVICE", whisper_device.strip().lower())

    if whisper_beam_size is not None and 1 <= int(whisper_beam_size) <= 5:
        _write("WHISPER_BEAM_SIZE", str(int(whisper_beam_size)))

    if clear_gemini:
        _write("GEMINI_API_KEY", None, remove=True)
        _write("GOOGLE_API_KEY", None, remove=True)
    elif gemini_api_key is not None and gemini_api_key.strip():
        _write("GEMINI_API_KEY", gemini_api_key)

    if clear_claude:
        _write("ANTHROPIC_API_KEY", None, remove=True)
        _write("ANTHROPIC_AUTH_TOKEN", None, remove=True)
    elif anthropic_api_key is not None and anthropic_api_key.strip():
        _write("ANTHROPIC_API_KEY", anthropic_api_key)

    return public_settings()
