"""Video acquisition (YouTube & local), cookie validation, and English transcription."""
from __future__ import annotations

import html
import json
import os
import re
import shutil
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Optional

import numpy as np

from . import cancel, config
from .trim import TimedWord

MAX_COOKIES_BYTES: int = 1024 * 1024  # 1 MB
ENGLISH_LANG_PRIORITY: tuple[str, ...] = ("en", "en-us", "en-gb", "en-orig")
REQUIRED_YT_LOGIN_COOKIES: frozenset[str] = frozenset({
    "SID", "HSID", "SSID", "APISID", "SAPISID",
    "LOGIN_INFO", "__Secure-1PSID", "__Secure-3PSID",
})

_BOT_PATTERNS = (
    "confirm you’re not a bot",
    "confirm you're not a bot",
    "sign in to confirm",
    "cookies are no longer valid",
    "login required",
)


class SourceError(RuntimeError):
    """Error raised during download, probing, cookie validation, or transcription."""


class YouTubeAuthRequiredError(SourceError):
    """Raised when YouTube demands authenticated cookies."""


@dataclass
class MediaSource:
    video_path: Path
    title: str
    duration: float
    language: str
    words: list[TimedWord]
    transcript_origin: str  # "youtube" | "whisper" | "none"


def is_bot_check_error(message: str) -> bool:
    low = (message or "").lower()
    return any(p in low for p in _BOT_PATTERNS)


def _strip_httponly(line: str) -> tuple[str, str] | None:
    s = line.strip()
    if s.startswith("#HttpOnly_"):
        return "#HttpOnly_", s[len("#HttpOnly_"):]
    if not s or s.startswith("#"):
        return None
    return "", s


def filter_youtube_netscape(raw_text: str) -> str:
    """Keep only Netscape header lines plus youtube.com/google.com entries."""
    out = ["# Netscape HTTP Cookie File"]
    for line in raw_text.splitlines():
        parsed = _strip_httponly(line)
        if not parsed:
            continue
        prefix, body = parsed
        cols = body.split("\t")
        if len(cols) < 7:
            continue
        if _is_yt_or_google_domain(cols[0]):
            out.append(prefix + "\t".join(cols[:7]))
    return "\n".join(out) + "\n"


def validate_cookies_text(raw_text: str) -> tuple[bool, str]:
    """Validate Netscape format and ensure a signed-in .youtube.com cookie exists."""
    data = raw_text.encode("utf-8", errors="ignore")
    if len(data) > MAX_COOKIES_BYTES:
        return False, "Cookies file exceeds the 1 MB limit. Filter it to youtube.com/google.com entries first."

    entries = [p for ln in raw_text.splitlines() if (p := _strip_httponly(ln)) is not None]
    if not entries:
        return False, "Cookies file is empty or missing Netscape cookie entries."

    valid_rows = 0
    yt_login_found = False
    for _prefix, body in entries:
        cols = body.split("\t")
        if len(cols) < 7:
            continue
        valid_rows += 1
        domain = cols[0].strip().lstrip(".").lower()
        name = cols[5].strip()
        value = cols[6].strip()
        if (domain == "youtube.com" or domain.endswith(".youtube.com")) and name in REQUIRED_YT_LOGIN_COOKIES and value:
            yt_login_found = True

    if valid_rows == 0:
        return False, "Cookies file is not valid Netscape cookies.txt format."
    if not yt_login_found:
        return (
            False,
            "No signed-in YouTube session cookie found. Sign in to youtube.com and re-export cookies.",
        )
    return True, "Valid YouTube cookies"


def cookies_status() -> dict:
    path = config.COOKIES_PATH
    if not path.is_file():
        return {"configured": False, "valid": False, "size_bytes": 0, "message": "No cookies uploaded"}
    raw = path.read_text(encoding="utf-8", errors="replace")
    ok, msg = validate_cookies_text(raw)
    return {"configured": True, "valid": ok, "size_bytes": path.stat().st_size, "message": msg}


def save_cookies_text(raw_text: str) -> tuple[bool, str]:
    if len(raw_text.encode("utf-8", errors="ignore")) > MAX_COOKIES_BYTES:
        raw_text = filter_youtube_netscape(raw_text)
    ok, msg = validate_cookies_text(raw_text)
    if not ok:
        return False, msg
    config.COOKIES_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = config.COOKIES_PATH.with_suffix(".tmp")
    tmp.write_text(raw_text, encoding="utf-8")
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    os.replace(tmp, config.COOKIES_PATH)
    return True, msg


def _cookie_epoch(expires) -> int:
    import time
    from datetime import datetime
    from email.utils import parsedate_to_datetime

    fallback = int(time.time()) + 86400 * 30
    if not expires:
        return fallback
    if isinstance(expires, (int, float)):
        return int(expires) if expires > 0 else fallback
    if isinstance(expires, datetime):
        return int(expires.timestamp())
    s = str(expires).strip()
    if s.isdigit():
        return int(s) if int(s) > 0 else fallback
    try:
        return int(parsedate_to_datetime(s).timestamp())
    except Exception:
        try:
            # Cocoa NSDate string, e.g. "2027-01-01 00:00:00 +0000"
            return int(datetime.strptime(s[:19], "%Y-%m-%d %H:%M:%S").timestamp())
        except Exception:
            return fallback


def _is_yt_or_google_domain(domain: str) -> bool:
    clean = domain.lstrip(".").lower()
    return any(clean == d or clean.endswith("." + d) for d in ("youtube.com", "google.com"))


def save_webview_cookies(cookie_rows: Iterable[dict]) -> tuple[bool, str]:
    """Serialize cookies captured from an embedded browser into Netscape format."""
    lines = ["# Netscape HTTP Cookie File"]
    for row in cookie_rows:
        domain = str(row.get("domain", "")).strip()
        name = str(row.get("name", "")).strip()
        value = str(row.get("value", "")).strip()
        if not domain or not name:
            continue
        if not _is_yt_or_google_domain(domain):
            continue
        flag = "TRUE" if domain.startswith(".") else "FALSE"
        path = str(row.get("path", "/") or "/")
        secure = "TRUE" if row.get("secure", False) else "FALSE"
        expires = str(_cookie_epoch(row.get("expires", 0)))
        prefix = "#HttpOnly_" if row.get("httponly") else ""
        lines.append("\t".join((f"{prefix}{domain}", flag, path, secure, expires, name, value)))
    return save_cookies_text("\n".join(lines) + "\n")


def import_browser_cookies(browser: str) -> tuple[bool, str]:
    import http.cookiejar

    allowed = {"chrome", "chromium", "edge", "firefox", "brave", "safari", "opera", "vivaldi"}
    key = browser.strip().lower()
    if key not in allowed:
        return False, f"Unsupported browser: {browser}"
    try:
        from yt_dlp.cookies import extract_cookies_from_browser

        jar = extract_cookies_from_browser(key)
    except Exception as exc:
        return False, f"Could not import cookies from {key}: {exc}"

    config.COOKIES_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = config.COOKIES_PATH.with_suffix(".tmp")
    out_jar = http.cookiejar.MozillaCookieJar(str(tmp))
    yt_auth = False
    for c in jar:
        dom = (c.domain or "").lstrip(".").lower()
        if _is_yt_or_google_domain(dom):
            out_jar.set_cookie(c)
            if (dom == "youtube.com" or dom.endswith(".youtube.com")) and c.name in REQUIRED_YT_LOGIN_COOKIES and c.value:
                yt_auth = True
    if not yt_auth:
        tmp.unlink(missing_ok=True)
        return False, f"No signed-in youtube.com session found in {key.title()}. Sign in there first."
    out_jar.save(ignore_discard=True, ignore_expires=True)
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    os.replace(tmp, config.COOKIES_PATH)
    return True, f"Imported YouTube cookies from {key.title()}"


def probe_media(video_path: Path) -> tuple[float, int, int]:
    """Return (duration_sec, width, height) using ffprobe."""
    proc = cancel.run_managed([
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration:stream=width,height,codec_type",
        "-of", "json",
        str(video_path),
    ])
    if proc.returncode != 0:
        raise SourceError(f"ffprobe failed: {(proc.stderr or '').strip()}")
    payload = json.loads(proc.stdout or "{}")
    duration = float(payload.get("format", {}).get("duration") or 0.0)
    width, height = 0, 0
    for st in payload.get("streams", []):
        if st.get("codec_type") == "video":
            width = int(st.get("width") or 0)
            height = int(st.get("height") or 0)
            break
    return duration, width, height


def pick_english_caption_track(tracks: dict[str, list[dict]]) -> Optional[tuple[str, str]]:
    """Select preferred English json3 track from a yt-dlp subtitle mapping."""
    if not tracks:
        return None
    lowered = {k.lower(): k for k in tracks.keys()}
    ordered: list[str] = []
    for pref in ENGLISH_LANG_PRIORITY:
        if pref in lowered and lowered[pref] not in ordered:
            ordered.append(lowered[pref])
    for key in tracks.keys():
        if key.lower().startswith("en") and key not in ordered:
            ordered.append(key)
    for lang in ordered:
        for fmt in tracks.get(lang, []):
            if fmt.get("ext") == "json3" and fmt.get("url"):
                return lang, str(fmt["url"])
    return None


_TAG_BRACKET_RE = re.compile(r"\[[^\]]*\]|\([^)]*\)")
_NOISE_TOKEN_RE = re.compile(r"^(?:>>+|<<+|[♪♫]+|[-–—]+)$")


def clean_caption_text(raw: str) -> str:
    """Strip YouTube caption markers like >>, <<, [music], [singing], (laughter), and ♪."""
    cleaned = html.unescape(raw or "")
    cleaned = _TAG_BRACKET_RE.sub(" ", cleaned)
    cleaned = cleaned.replace(">>", " ").replace("<<", " ").replace("♪", " ").replace("♫", " ")
    tokens = [t.strip() for t in cleaned.split() if t.strip() and not _NOISE_TOKEN_RE.match(t.strip())]
    return " ".join(tokens)


def parse_json3_words(payload: dict) -> list[TimedWord]:
    """Parse YouTube json3 caption events into clean word-level TimedWord items."""
    words: list[TimedWord] = []
    for ev in payload.get("events", []):
        segs = ev.get("segs")
        if not segs:
            continue
        t_start = float(ev.get("tStartMs", 0)) / 1000.0
        d_dur = float(ev.get("dDurationMs", 0)) / 1000.0
        has_offsets = any("tOffsetMs" in s for s in segs[1:])

        if has_offsets:
            for idx, seg in enumerate(segs):
                txt = clean_caption_text(str(seg.get("utf8", "")).replace("\n", " "))
                if not txt:
                    continue
                ws = t_start + float(seg.get("tOffsetMs", 0)) / 1000.0
                if idx + 1 < len(segs) and "tOffsetMs" in segs[idx + 1]:
                    we = t_start + float(segs[idx + 1]["tOffsetMs"]) / 1000.0
                else:
                    we = t_start + max(d_dur, 0.25)
                tokens = txt.split()
                span = max(0.05, (we - ws) / max(1, len(tokens)))
                for ti, tok in enumerate(tokens):
                    words.append(TimedWord(tok, round(ws + ti * span, 3), round(ws + (ti + 1) * span, 3)))
        else:
            joined = " ".join(clean_caption_text(str(s.get("utf8", "")).replace("\n", " ")) for s in segs)
            # Clean again after joining in case a tag spanned multiple segments
            tokens = clean_caption_text(joined).split()
            if not tokens:
                continue
            span = max(0.05, d_dur / len(tokens)) if d_dur > 0 else 0.25
            for ti, tok in enumerate(tokens):
                ws = t_start + ti * span
                words.append(TimedWord(tok, round(ws, 3), round(ws + span, 3)))
    return words


_whisper_cache_lock = threading.Lock()
_whisper_model_cache: dict[tuple[str, str, str], object] = {}


def _get_whisper_model(model_name: str, device: str, compute_type: str, cpu_threads: int, cache_dir: str):
    from faster_whisper import WhisperModel

    key = (model_name, device, compute_type)
    with _whisper_cache_lock:
        cached = _whisper_model_cache.get(key)
        if cached is not None:
            return cached
        model = WhisperModel(
            model_name,
            device=device,
            compute_type=compute_type,
            cpu_threads=cpu_threads,
            download_root=cache_dir,
        )
        _whisper_model_cache[key] = model
        return model


def _extract_wav_16k(
    video_path: Path,
    wav_path: Path,
    start_time: Optional[float] = None,
    end_time: Optional[float] = None,
) -> float:
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
    offset = 0.0
    if start_time is not None and start_time > 0:
        offset = float(start_time)
        cmd += ["-ss", f"{offset:.3f}"]
    cmd += ["-i", str(video_path)]
    if end_time is not None and end_time > offset:
        cmd += ["-t", f"{float(end_time) - offset:.3f}"]
    cmd += ["-vn", "-ac", "1", "-ar", "16000", "-f", "wav", str(wav_path)]
    proc = cancel.run_managed(cmd)
    if proc.returncode != 0:
        raise SourceError(f"Audio extraction failed: {(proc.stderr or '').strip()}")
    return offset


def _load_wav_samples(wav_path: Path) -> np.ndarray:
    import wave

    with wave.open(str(wav_path), "rb") as wf:
        frames = wf.readframes(wf.getnframes())
    pcm = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    return pcm


def transcribe_english_whisper(
    video_path: Path,
    workdir: Path,
    progress_cb: Optional[Callable[[float, str], None]] = None,
    *,
    start_time: Optional[float] = None,
    end_time: Optional[float] = None,
) -> list[TimedWord]:
    """Transcribe audio locally using cached faster-whisper with live progress & CUDA fallback."""
    settings = config.load_runtime_settings()
    wav_path = workdir / "audio_16k.wav"
    if progress_cb:
        progress_cb(0.25, "Extracting 16 kHz audio for transcription")
    offset = _extract_wav_16k(video_path, wav_path, start_time=start_time, end_time=end_time)
    try:
        audio = _load_wav_samples(wav_path)
    finally:
        try:
            wav_path.unlink(missing_ok=True)
        except OSError:
            pass
    audio_dur = max(1.0, len(audio) / 16000.0)

    device, compute_type = config.resolve_whisper_runtime(settings.whisper_device)
    cpu_threads = min(8, os.cpu_count() or 4)
    cache_dir = str(config.MODELS_DIR / "whisper")
    Path(cache_dir).mkdir(parents=True, exist_ok=True)

    def _run_pass(dev: str, ctype: str) -> list[TimedWord]:
        if progress_cb:
            progress_cb(0.32, f"Transcribing with {settings.whisper_model} ({dev}/{ctype})")
        model = _get_whisper_model(settings.whisper_model, dev, ctype, cpu_threads, cache_dir)
        segments, _info = model.transcribe(
            audio,
            language="en",
            beam_size=settings.whisper_beam_size,
            word_timestamps=True,
            vad_filter=True,
            condition_on_previous_text=False,
        )
        collected: list[TimedWord] = []
        last_pct = 0.32
        for seg in segments:
            cancel.raise_if_cancelled()
            if progress_cb:
                frac = min(1.0, max(0.0, float(seg.end) / audio_dur))
                pct = 0.32 + 0.16 * frac
                if pct - last_pct >= 0.01:
                    last_pct = pct
                    progress_cb(pct, f"Transcribing audio ({int(frac * 100)}%)")
            seg_words = getattr(seg, "words", None) or []
            if seg_words:
                for w in seg_words:
                    txt = str(w.word).strip()
                    if txt:
                        collected.append(
                            TimedWord(txt, round(offset + float(w.start), 3), round(offset + float(w.end), 3))
                        )
            else:
                tokens = str(seg.text).strip().split()
                if tokens:
                    span = max(0.05, (float(seg.end) - float(seg.start)) / len(tokens))
                    for i, tok in enumerate(tokens):
                        ws = offset + float(seg.start) + i * span
                        collected.append(TimedWord(tok, round(ws, 3), round(ws + span, 3)))
        return collected

    try:
        return _run_pass(device, compute_type)
    except Exception as exc:
        if device == "cuda":
            if progress_cb:
                progress_cb(0.35, f"CUDA failed ({exc}); falling back to CPU int8")
            return _run_pass("cpu", "int8")
        raise


def load_local_source(
    video_path: Path,
    workdir: Path,
    title: Optional[str] = None,
    progress_cb: Optional[Callable[[float, str], None]] = None,
    *,
    start_time: Optional[float] = None,
    end_time: Optional[float] = None,
) -> MediaSource:
    duration, _w, _h = probe_media(video_path)
    if duration > config.MAX_VIDEO_HOURS * 3600:
        raise SourceError(f"Video exceeds maximum duration of {config.MAX_VIDEO_HOURS} hours.")
    words = transcribe_english_whisper(
        video_path,
        workdir,
        progress_cb,
        start_time=start_time,
        end_time=end_time,
    )
    return MediaSource(
        video_path=video_path,
        title=title or video_path.stem,
        duration=duration,
        language="en",
        words=words,
        transcript_origin="whisper" if words else "none",
    )


def _fetch_json(url: str) -> dict:
    import requests

    resp = requests.get(url, timeout=20)
    resp.raise_for_status()
    return resp.json()


def _fetch_captions_via_ytdlp(url: str, workdir: Path, track: str) -> list[TimedWord]:
    """Fetch a single English json3 caption track using yt-dlp (with cookies & JS runtime)."""
    import yt_dlp

    opts: dict = {
        "skip_download": True,
        "writesubtitles": True,
        "writeautomaticsub": True,
        "subtitleslangs": [track],
        "subtitlesformat": "json3",
        "outtmpl": str(workdir / "source.%(ext)s"),
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "retries": 3,
    }
    if config.COOKIES_PATH.is_file():
        opts["cookiefile"] = str(config.COOKIES_PATH)
    if shutil.which("deno"):
        opts["js_runtimes"] = {"deno": {}}
    elif shutil.which("node"):
        opts["js_runtimes"] = {"node": {}}
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            ydl.download([url])
    except Exception:
        return []
    sub = workdir / f"source.{track}.json3"
    if not sub.is_file():
        return []
    try:
        return parse_json3_words(json.loads(sub.read_text(encoding="utf-8")))
    except Exception:
        return []


def download_youtube_source(
    url: str,
    workdir: Path,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> MediaSource:
    """Download a YouTube video (max 4h) and fetch/transcribe English captions."""
    import yt_dlp

    workdir.mkdir(parents=True, exist_ok=True)
    try:
        free_mb = shutil.disk_usage(workdir).free / (1024 * 1024)
        if free_mb < 500:
            raise SourceError(f"Not enough free disk space ({free_mb:.0f} MB left; need at least 500 MB).")
    except SourceError:
        raise
    except OSError:
        pass
    out_tmpl = str(workdir / "source.%(ext)s")

    def _hook(d: dict) -> None:
        cancel.raise_if_cancelled()
        if progress_cb and d.get("status") == "downloading":
            total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
            done = d.get("downloaded_bytes") or 0
            if total > 0:
                pct = min(1.0, done / total)
                progress_cb(0.05 + 0.25 * pct, f"Downloading video ({int(pct * 100)}%)")

    ydl_opts: dict = {
        "outtmpl": out_tmpl,
        "format": "bestvideo[ext=mp4][height<=1080]+bestaudio[ext=m4a]/best[ext=mp4]/best",
        "merge_output_format": "mp4",
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "retries": 5,
        "progress_hooks": [_hook],
    }
    if config.COOKIES_PATH.is_file():
        ydl_opts["cookiefile"] = str(config.COOKIES_PATH)
    if shutil.which("deno"):
        ydl_opts["js_runtimes"] = {"deno": {}}
    elif shutil.which("node"):
        ydl_opts["js_runtimes"] = {"node": {}}

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)
            cancel.raise_if_cancelled()
            if info.get("is_live"):
                raise SourceError("Live streams cannot be clipped until the stream ends.")
            duration = float(info.get("duration") or 0.0)
            if duration > config.MAX_VIDEO_HOURS * 3600:
                raise SourceError(f"Video exceeds maximum duration of {config.MAX_VIDEO_HOURS} hours.")
            ydl.download([url])
            cancel.raise_if_cancelled()
    except cancel.JobCancelledError:
        raise
    except Exception as exc:
        cancel.raise_if_cancelled()
        msg = str(exc)
        if is_bot_check_error(msg):
            raise YouTubeAuthRequiredError(
                "YouTube wants to confirm you are not a bot. Sign in to YouTube or add cookies and retry."
            ) from exc
        raise SourceError(f"YouTube download failed: {msg}") from exc

    mp4_candidates = sorted(workdir.glob("source.*"))
    video_path = next((p for p in mp4_candidates if p.suffix.lower() == ".mp4"), None)
    if not video_path:
        video_path = next((p for p in mp4_candidates if p.suffix.lower() in (".mkv", ".webm", ".mp4")), None)
    if not video_path:
        raise SourceError("Downloaded video file was not found.")

    duration, _w, _h = probe_media(video_path)
    title = str(info.get("title") or video_path.stem)

    # Prefer manual English captions, then automatic English captions.
    # Use yt-dlp first (inherits cookies & JS runtime); fall back to direct URL fetch.
    words: list[TimedWord] = []
    origin = "none"
    sub_pick = pick_english_caption_track(info.get("subtitles") or {}) or pick_english_caption_track(
        info.get("automatic_captions") or {}
    )
    if sub_pick:
        lang_code, cap_url = sub_pick
        if progress_cb:
            progress_cb(0.32, "Getting YouTube captions")
        words = _fetch_captions_via_ytdlp(url, workdir, lang_code)
        if not words and cap_url:
            try:
                words = parse_json3_words(_fetch_json(cap_url))
            except Exception:
                words = []
        if words:
            origin = "youtube"

    if not words:
        if progress_cb:
            progress_cb(0.32, "No captions from YouTube, transcribing audio")
        words = transcribe_english_whisper(video_path, workdir, progress_cb)
        origin = "whisper" if words else "none"

    return MediaSource(
        video_path=video_path,
        title=title,
        duration=duration,
        language="en",
        words=words,
        transcript_origin=origin,
    )
