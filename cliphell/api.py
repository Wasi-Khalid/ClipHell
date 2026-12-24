"""FastAPI HTTP server and background job orchestrator for ClipHell."""
from __future__ import annotations

import io
import json
import logging
import os
import re
import shutil
import threading
import time
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, model_validator

from . import audio_peaks, cancel, config, reframing, selector, setup_check, source, thumbnails, youtube
from .trim import TimedWord

logger = logging.getLogger("cliphell")


def _configure_file_logging() -> None:
    if any(isinstance(h, RotatingFileHandler) for h in logger.handlers):
        return
    try:
        config.DATA_DIR.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(
            config.DATA_DIR / "cliphell.log",
            maxBytes=2 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
        handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
        logger.setLevel(logging.INFO)
        logger.addHandler(handler)
    except OSError:
        pass


def _cleanup_stale_temp_files() -> None:
    if not config.JOBS_DIR.is_dir():
        return
    for pattern in ("*.tmp", "*.part", "audio_16k.wav", "*.ass"):
        for path in config.JOBS_DIR.glob(f"*/{pattern}"):
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass


def _check_free_disk_mb(target: Path, min_mb: int = 500) -> None:
    try:
        usage = shutil.disk_usage(target if target.exists() else target.parent)
        free_mb = usage.free / (1024 * 1024)
        if free_mb < min_mb:
            raise HTTPException(
                status_code=507,
                detail=f"Not enough free disk space ({free_mb:.0f} MB left; need at least {min_mb} MB).",
            )
    except HTTPException:
        raise
    except OSError:
        pass


_configure_file_logging()
_cleanup_stale_temp_files()

app = FastAPI(title="ClipHell", version=config.APP_VERSION)
_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="cliphell-job")
_jobs_lock = threading.Lock()
_jobs_cache: dict[str, dict] = {}
_deleted_jobs: set[str] = set()
_active_edits: set[str] = set()
_JOB_ID_RE = re.compile(r"^[a-f0-9]{10}$")


def _is_loopback_host(host: str) -> bool:
    return host in ("127.0.0.1", "localhost", "::1", "[::1]", "testserver")


def _parse_host_header(raw_host: str) -> str:
    h = (raw_host or "").strip().lower()
    if h.startswith("["):
        end = h.find("]")
        return h[: end + 1] if end != -1 else h
    return h.rsplit(":", 1)[0] if h.count(":") == 1 else h


@app.middleware("http")
async def enforce_same_origin(request: Request, call_next):
    host = _parse_host_header(request.headers.get("host", ""))
    if host and not _is_loopback_host(host):
        return JSONResponse({"detail": "Invalid Host header"}, status_code=403)
    if request.url.path.startswith("/api/"):
        origin = request.headers.get("origin")
        if origin:
            parsed_origin = urlparse(origin)
            req_host = (request.url.hostname or "").lower()
            orig_host = (parsed_origin.hostname or "").lower()
            if orig_host and orig_host != req_host:
                return JSONResponse({"detail": "Cross-origin request blocked"}, status_code=403)
    resp = await call_next(request)
    if request.url.path.startswith("/static/") and request.url.path.endswith((".js", ".css")):
        resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return resp


def _job_dir(job_id: str) -> Path:
    if not _JOB_ID_RE.match(job_id):
        raise HTTPException(status_code=400, detail="Invalid job ID")
    root = os.path.realpath(config.JOBS_DIR)
    resolved = os.path.realpath(os.path.join(root, job_id))
    if not resolved.startswith(root + os.sep):
        raise HTTPException(status_code=400, detail="Invalid job ID")
    return Path(resolved)


def _save_job(job: dict) -> bool:
    jid = job["id"]
    with _jobs_lock:
        if jid in _deleted_jobs:
            return False
        _jobs_cache[jid] = dict(job)
        snapshot = json.dumps(job, indent=2)
    jdir = config.JOBS_DIR / jid
    jdir.mkdir(parents=True, exist_ok=True)
    with _jobs_lock:
        if jid in _deleted_jobs:
            return False
        tmp = jdir / "job.json.tmp"
        tmp.write_text(snapshot, encoding="utf-8")
        os.replace(tmp, jdir / "job.json")
    return True


def _find_cached_source(job: dict, jdir: Path) -> Optional[Path]:
    raw = str(job.get("source_path") or "").strip()
    if raw:
        p = Path(raw)
        if p.is_file():
            return p
    for cand in jdir.glob("source.*"):
        if cand.is_file() and cand.suffix.lower() in (".mp4", ".mkv", ".webm", ".mov", ".m4v"):
            return cand
    return None


def _decorate_job(job: dict) -> dict:
    out = dict(job)
    jid = str(out.get("id") or "")
    jdir = config.JOBS_DIR / jid
    out["can_rerun"] = bool(jid and _find_cached_source(out, jdir) is not None)
    out["has_transcript"] = bool(jid and (jdir / "transcript.json").is_file())
    return out


def _load_all_jobs() -> list[dict]:
    with _jobs_lock:
        for meta in config.JOBS_DIR.glob("*/job.json"):
            jid = meta.parent.name
            if jid in _deleted_jobs:
                continue
            if jid not in _jobs_cache and _JOB_ID_RE.match(jid):
                try:
                    _jobs_cache[jid] = json.loads(meta.read_text(encoding="utf-8"))
                except Exception:
                    continue
        items = [_decorate_job(j) for jid, j in _jobs_cache.items() if jid not in _deleted_jobs]
    return sorted(items, key=lambda j: j.get("created_at", 0), reverse=True)


def _get_job_or_404(job_id: str) -> dict:
    if not _JOB_ID_RE.match(job_id):
        raise HTTPException(status_code=400, detail="Invalid job ID")
    with _jobs_lock:
        if job_id in _deleted_jobs:
            raise HTTPException(status_code=404, detail="Job not found")
        if job_id in _jobs_cache:
            return _decorate_job(_jobs_cache[job_id])
    meta = config.JOBS_DIR / job_id / "job.json"
    if not meta.is_file():
        raise HTTPException(status_code=404, detail="Job not found")
    data = json.loads(meta.read_text(encoding="utf-8"))
    with _jobs_lock:
        if job_id in _deleted_jobs:
            raise HTTPException(status_code=404, detail="Job not found")
        _jobs_cache[job_id] = data
    return _decorate_job(data)


def _clean_cached_words(words: list[TimedWord]) -> list[TimedWord]:
    cleaned: list[TimedWord] = []
    for w in words:
        tok = source.clean_caption_text(w.text)
        if not tok:
            continue
        parts = tok.split()
        span = max(0.04, (w.end - w.start) / len(parts))
        for i, part in enumerate(parts):
            cleaned.append(TimedWord(part, round(w.start + i * span, 3), round(w.start + (i + 1) * span, 3)))
    return cleaned


def _load_words(job_id: str) -> list[TimedWord]:
    tpath = config.JOBS_DIR / job_id / "transcript.json"
    if not tpath.is_file():
        return []
    raw = json.loads(tpath.read_text(encoding="utf-8"))
    return [TimedWord(w["text"], float(w["start"]), float(w["end"])) for w in raw]


def _save_words(job_id: str, words: list[TimedWord]) -> None:
    tpath = config.JOBS_DIR / job_id / "transcript.json"
    payload = [{"text": w.text, "start": w.start, "end": w.end} for w in words]
    tpath.write_text(json.dumps(payload), encoding="utf-8")


# ---------- Pydantic Models ----------

def _normalize_folder(raw: Optional[str]) -> str:
    return " ".join(str(raw or "").split())[:40]


class JobCreateRequest(BaseModel):
    url: str
    clip_count: int = Field(default=3, ge=1, le=12)
    min_len: float = Field(default=30.0, ge=5.0, le=180.0)
    max_len: float = Field(default=60.0, ge=10.0, le=240.0)
    style: str = "yellow"
    layout: str = "auto"
    hook: bool = True
    prompt: str = ""
    folder: str = ""
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    aspect: str = "9:16"
    trim_pauses: bool = False
    highlight_keywords: bool = True
    emoji: bool = False
    thumbnail: bool = True

    @model_validator(mode="after")
    def validate_ranges(self):
        if self.max_len < self.min_len:
            raise ValueError("max_len must be greater than or equal to min_len")
        if self.start_time is not None and self.start_time < 0:
            raise ValueError("start_time must be at or after 0")
        if self.end_time is not None and self.end_time <= 0:
            raise ValueError("end_time must be greater than 0")
        if self.start_time is not None and self.end_time is not None and self.end_time <= self.start_time:
            raise ValueError("end_time must be greater than start_time")
        return self


class JobUpdateRequest(BaseModel):
    folder: Optional[str] = None


class JobRerunRequest(BaseModel):
    options: dict = Field(default_factory=dict)
    folder: Optional[str] = None
    fresh_transcript: bool = False
    keep_old_clips: bool = False


class ClipEditRequest(BaseModel):
    start: float = Field(ge=0.0)
    end: float = Field(gt=0.0)
    title: Optional[str] = None
    text: Optional[str] = None


class ThumbnailRequest(BaseModel):
    headline: str = ""
    style: str = "bold_yellow"
    position: str = "bottom"
    at_time: Optional[float] = None


class BrowserCookieRequest(BaseModel):
    browser: str


class SettingsUpdateRequest(BaseModel):
    ai_provider: Optional[str] = None
    ollama_model: Optional[str] = None
    whisper_model: Optional[str] = None
    whisper_device: Optional[str] = None
    whisper_beam_size: Optional[int] = Field(default=None, ge=1, le=5)
    gemini_api_key: Optional[str] = None
    anthropic_api_key: Optional[str] = None
    clear_gemini: bool = False
    clear_claude: bool = False


class SetupPrepareRequest(BaseModel):
    install_ollama: bool = False
    pull_llm: bool = True
    download_whisper: bool = True
    install_cuda: bool = False


class PublishClipRequest(BaseModel):
    title: str
    description: str = ""
    hashtags: list[str] = Field(default_factory=list)
    privacy: str = "private"
    publish_at: Optional[str] = None
    made_for_kids: bool = False
    notify_subscribers: bool = False
    add_source_link: bool = False
    clip_video: Optional[str] = None


def classify_error(exc: BaseException) -> tuple[str, str]:
    """Return (error_code, friendly_user_message) for pipeline failures."""
    if isinstance(exc, cancel.JobCancelledError):
        return "cancelled", "Job cancelled by user."
    if isinstance(exc, source.YouTubeAuthRequiredError):
        return (
            "youtube_auth",
            "YouTube wants to confirm you're not a bot. Sign in to YouTube or add cookies and retry.",
        )
    raw = str(exc or "").strip()
    low = raw.lower()
    if "cublas64_12.dll" in low or "cudnn" in low:
        return (
            "cuda_missing",
            "NVIDIA CUDA 12 runtime is missing. Open System Setup and click Install CUDA 12, then retry.",
        )
    if "libass" in low or "no option name near" in low:
        return (
            "ffmpeg_missing",
            "ffmpeg is missing libass caption support. Re-install ffmpeg-full or restart ClipHell.",
        )
    if "ffmpeg" in low and "no such file" in low:
        return "ffmpeg_missing", "ffmpeg was not found. Open System Setup to check required tools."
    if "timed out" in low or "connectionerror" in low or "name or service not known" in low:
        return "network", "Network connection failed while fetching video or AI model. Check internet and retry."
    if "private video" in low or "video unavailable" in low:
        return "unavailable", "This YouTube video is private, removed, or unavailable."
    if "exceeds maximum duration" in low:
        return "too_long", raw
    return "error", (raw[:420] or "Something went wrong while processing this video.")


def pad_clip_bounds(
    clip_start: float,
    clip_end: float,
    words: list[TimedWord],
    duration: float,
    range_start: Optional[float] = None,
    range_end: Optional[float] = None,
    min_len: Optional[float] = None,
    max_len: Optional[float] = None,
) -> tuple[float, float]:
    """Pad clip start/end subtly so opening words and trailing reactions land naturally,
    and enforce [min_len, max_len] when enough video duration is available."""
    lo_bound = max(0.0, float(range_start)) if range_start is not None else 0.0
    hi_bound = float(duration) if duration > 0 else max(clip_end, 0.0)
    if range_end is not None:
        hi_bound = min(hi_bound, float(range_end)) if hi_bound > 0 else float(range_end)

    start = max(lo_bound, clip_start - 0.15)
    nxt = next((w.start for w in words if w.start >= clip_end - 0.05), None)
    tail = 1.5 if nxt is None else max(0.3, min(1.5, nxt - clip_end - 0.1))
    end = min(hi_bound, clip_end + tail) if hi_bound > 0 else (clip_end + tail)

    if min_len is not None and (end - start) < float(min_len):
        need = float(min_len) - (end - start)
        if hi_bound > end:
            add_end = min(need, hi_bound - end)
            end += add_end
            need -= add_end
        if need > 0 and start > lo_bound:
            start = max(lo_bound, start - need)

    if max_len is not None and (end - start) > float(max_len):
        end = start + float(max_len)
        if hi_bound > 0 and end > hi_bound:
            end = hi_bound

    if end <= start:
        return round(clip_start, 3), round(clip_end, 3)
    return round(start, 3), round(end, 3)


def retime_edited_caption_words(
    spoken: list[TimedWord],
    start: float,
    end: float,
    edited_text: str,
) -> list[TimedWord]:
    """Re-sync edited caption words to the spoken span (exact timestamps when count matches)."""
    tokens = [t for t in edited_text.split() if t]
    if not tokens:
        return []
    in_span = [w for w in spoken if w.end > start and w.start < end]
    if len(tokens) == len(in_span):
        return [TimedWord(t, w.start, w.end) for t, w in zip(tokens, in_span)]
    span_a = max(start, in_span[0].start) if in_span else start
    span_b = min(end, in_span[-1].end) if in_span else end
    if span_b <= span_a:
        span_a, span_b = start, max(start + 0.5, end)
    weights = [len(t) + 1 for t in tokens]
    total_w = sum(weights)
    cursor = span_a
    out: list[TimedWord] = []
    for tok, wt in zip(tokens, weights):
        nxt = cursor + (span_b - span_a) * wt / total_w
        out.append(TimedWord(tok, round(cursor, 3), round(max(cursor + 0.05, nxt), 3)))
        cursor = nxt
    return out


# ---------- Pipeline Worker ----------

def _execute_job(
    job_id: str,
    opts: dict,
    local_path: Optional[Path] = None,
    *,
    rerun_source: Optional[Path] = None,
    fresh_transcript: bool = False,
) -> None:
    token = cancel.bind_job(job_id)
    jdir = config.JOBS_DIR / job_id
    with _jobs_lock:
        if job_id in _deleted_jobs:
            cancel.unbind_job(token, job_id)
            return
    try:
        job = _get_job_or_404(job_id)
    except HTTPException:
        cancel.unbind_job(token, job_id)
        return

    def _is_stopped() -> bool:
        if cancel.is_cancelled(job_id):
            return True
        with _jobs_lock:
            return job_id in _deleted_jobs

    def _prog(pct: float, msg: str, step: Optional[int] = None, detail: Optional[str] = None) -> None:
        if _is_stopped():
            raise cancel.JobCancelledError(f"Job {job_id} was cancelled")
        job["progress"] = int(max(0, min(100, pct * 100)))
        job["message"] = msg
        if detail is not None:
            job["detail"] = detail
        if step is not None:
            job["step"] = step
        elif job["progress"] < 50:
            job["step"] = 1
        elif job["progress"] < 55:
            job["step"] = 2
        else:
            job["step"] = 3
        job["updated_at"] = time.time()
        _save_job(job)

    try:
        job["status"] = "running"
        if rerun_source is not None:
            _prog(0.18, "Using cached video", step=1, detail="Skipped download")
            duration, _w, _h = source.probe_media(rerun_source)
            cached_words = [] if fresh_transcript else _clean_cached_words(_load_words(job_id))
            if cached_words:
                words = cached_words
                origin = str(job.get("transcript_origin") or "cached")
                _prog(0.45, "Loaded clean transcript", step=1, detail=f"{len(words)} words ready")
            else:
                _prog(0.24, "Re-transcribing audio with Whisper", step=1, detail="Running English Whisper")
                words = source.transcribe_english_whisper(rerun_source, jdir, _prog)
                origin = "whisper" if words else "none"
            media = source.MediaSource(
                video_path=rerun_source,
                title=str(job.get("title") or rerun_source.stem),
                duration=duration or float(job.get("duration") or 0.0),
                language="en",
                words=words,
                transcript_origin=origin,
            )
        elif local_path is not None:
            _prog(0.03, "Preparing your video", step=1, detail="Loading local file")
            media = source.load_local_source(
                local_path,
                jdir,
                title=opts.get("title"),
                progress_cb=_prog,
                start_time=opts.get("start_time"),
                end_time=opts.get("end_time"),
            )
        else:
            _prog(0.03, "Reading video details", step=1, detail="Fetching video")
            media = source.download_youtube_source(opts["url"], jdir, progress_cb=_prog)

        job["title"] = media.title
        job["duration"] = round(media.duration, 2)
        job["source_path"] = str(media.video_path)
        job["transcript_origin"] = media.transcript_origin
        job["selection"] = config.resolve_ai_provider() or "heuristic"
        _save_words(job_id, media.words)
        _prog(0.49, "Scanning audio excitement peaks", step=2, detail="Detecting loud reactions & hype moments")
        try:
            peaks = audio_peaks.analyze_audio_peaks(media.video_path)
        except Exception:
            peaks = []
        job["audio_peaks"] = len(peaks)
        _prog(0.51, "Finding the best moments", step=2, detail="Analyzing transcript & audio peaks")

        picks, actual_method, pick_warning = selector.select_clips_with_meta(
            media.words,
            clip_count=opts["clip_count"],
            min_len=opts["min_len"],
            max_len=opts["max_len"],
            prompt=opts.get("prompt", ""),
            start_time=opts.get("start_time"),
            end_time=opts.get("end_time"),
            title=media.title,
            audio_peaks=peaks,
        )
        job["selection"] = actual_method
        job["warning"] = pick_warning
        _save_job(job)
        if not picks:
            end_t = min(media.duration, opts["max_len"])
            picks = [selector.ClipCandidate(
                start=0.0,
                end=round(max(1.0, end_t), 2),
                title=media.title[:60] or "Clip 1",
                hook=media.title[:60] or "Watch this",
                score=50,
                reason="Default clip window",
                description="",
                hashtags=["shorts"],
            )]

        rendered_clips: list[dict] = []
        total = len(picks)
        req_layout = (opts.get("layout") or "auto").strip().lower()
        is_split_req = req_layout in (
            "auto", "split", "split_50_50", "split_70_30", "split_30_70", "split_40_60",
            "streamer_50_50", "streamer_70_30", "streamer_30_70", "streamer_40_60",
            "cam_top_30_70", "cam_top_50_50",
        )
        consensus_cam: Optional[reframing.PixelRect] = None
        if is_split_req and picks:
            probe_windows = [
                pad_clip_bounds(p.start, p.end, media.words, media.duration, opts.get("start_time"), opts.get("end_time"))
                for p in picks[:5]
            ]
            try:
                consensus_cam = reframing.detect_video_webcam_rect(media.video_path, media.duration, probe_windows)
            except Exception:
                consensus_cam = None

        for idx, pick in enumerate(picks):
            cancel.raise_if_cancelled()
            _prog(
                0.55 + 0.40 * (idx / max(1, total)),
                f"Creating clip {idx + 1} of {total}",
                step=3,
                detail="Reframing, captions & thumbnail",
            )
            clip_start, clip_end = pad_clip_bounds(
                pick.start,
                pick.end,
                media.words,
                media.duration,
                opts.get("start_time"),
                opts.get("end_time"),
                min_len=opts.get("min_len"),
                max_len=opts.get("max_len"),
            )
            clip_file = jdir / f"clip_{idx + 1:02d}.mp4"
            info = reframing.render_clip(
                media.video_path,
                clip_file,
                clip_start,
                clip_end,
                media.words,
                aspect=opts.get("aspect", "9:16"),
                layout=opts.get("layout", "auto"),
                style=opts.get("style", "yellow"),
                hook_text=(pick.hook if opts.get("hook", True) else ""),
                trim_pauses=bool(opts.get("trim_pauses", False)),
                highlight_keywords=bool(opts.get("highlight_keywords", True)),
                use_emoji=bool(opts.get("emoji", False)),
                cam_rect_override=consensus_cam,
            )
            # If we hadn't locked consensus yet and this clip locked a strong PiP box, reuse it
            if consensus_cam is None and info.get("pip_locked") and info.get("cam_rect"):
                c = info["cam_rect"]
                consensus_cam = reframing.PixelRect(c["x"], c["y"], c["w"], c["h"])

            thumb_url = None
            if opts.get("thumbnail", True):
                thumb_file = jdir / f"clip_{idx + 1:02d}_thumb.jpg"
                cam = None
                if info.get("cam_rect"):
                    c = info["cam_rect"]
                    cam = reframing.PixelRect(c["x"], c["y"], c["w"], c["h"])
                try:
                    thumbnails.render_thumbnail(
                        media.video_path,
                        thumb_file,
                        clip_start,
                        clip_end,
                        headline=pick.title,
                        cam_rect=cam,
                        size=(info["width"], info["height"]),
                    )
                    thumb_url = f"/media/{job_id}/{thumb_file.name}"
                except Exception:
                    thumb_url = None

            rendered_clips.append({
                "index": idx,
                "title": pick.title,
                "hook": pick.hook,
                "score": pick.score,
                "reason": pick.reason,
                "description": pick.description,
                "hashtags": pick.hashtags,
                "start": round(clip_start, 2),
                "end": round(clip_end, 2),
                "length": info.get("length", round(max(0.1, clip_end - clip_start), 1)),
                "layout_used": info["layout_used"],
                "width": info["width"],
                "height": info["height"],
                "trimmed": info["trimmed"],
                "cam_rect": info.get("cam_rect"),
                "video_url": f"/media/{job_id}/{clip_file.name}",
                "filename": clip_file.name,
                "thumbnail_url": thumb_url,
            })
            # Show each clip immediately as soon as it finishes rendering
            job["clips"] = list(rendered_clips)
            job["updated_at"] = time.time()
            _save_job(job)

        job["clips"] = rendered_clips
        job["status"] = "ready"
        job["step"] = 3
        job["error"] = None
        job["error_code"] = None
        _prog(
            1.0,
            f"Done: {len(rendered_clips)} clip{'s' if len(rendered_clips) != 1 else ''} ready",
            step=3,
            detail="Ready to download or edit",
        )
    except cancel.JobCancelledError:
        with _jobs_lock:
            deleted = job_id in _deleted_jobs
        if not deleted:
            job["status"] = "failed"
            job["error_code"] = "cancelled"
            job["error"] = "Job cancelled by user."
            job["message"] = "Cancelled"
            job["updated_at"] = time.time()
            _save_job(job)
    except Exception as exc:
        if not _is_stopped():
            code, friendly = classify_error(exc)
            job["status"] = "failed"
            job["error_code"] = code
            job["error"] = friendly
            job["message"] = "Cancelled" if code == "cancelled" else "Failed"
            job["detail"] = "Stopped by user" if code == "cancelled" else friendly[:120]
            job["updated_at"] = time.time()
            _save_job(job)
    finally:
        cancel.unbind_job(token, job_id)
        with _jobs_lock:
            was_deleted = job_id in _deleted_jobs
        if was_deleted and jdir.is_dir():
            shutil.rmtree(jdir, ignore_errors=True)


def _new_job_record(url: str, title: str, opts: dict, folder: str = "") -> dict:
    job_id = uuid.uuid4().hex[:10]
    now = time.time()
    job = {
        "id": job_id,
        "url": url,
        "title": title,
        "folder": _normalize_folder(folder),
        "status": "queued",
        "progress": 0,
        "message": "Queued",
        "error": None,
        "error_code": None,
        "created_at": now,
        "updated_at": now,
        "duration": 0.0,
        "options": opts,
        "clips": [],
    }
    _save_job(job)
    return job


# ---------- Routes ----------

@app.get("/api/status")
def api_status():
    return {
        "ok": True,
        "app_version": config.APP_VERSION,
        "missing_tools": config.missing_required_tools(),
        "ai_provider": config.resolve_ai_provider(),
    }


@app.get("/api/setup/status")
def api_setup_status():
    return setup_check.check_environment()


@app.post("/api/setup/prepare")
def api_setup_prepare(req: SetupPrepareRequest):
    return setup_check.start_prepare(
        install_ollama=req.install_ollama,
        pull_llm=req.pull_llm,
        download_whisper=req.download_whisper,
        install_cuda=req.install_cuda,
    )


@app.post("/api/setup/start-ollama")
def api_setup_start_ollama():
    return setup_check.start_ollama_service()


@app.post("/api/jobs")
def create_job(req: JobCreateRequest):
    opts = req.model_dump()
    folder = _normalize_folder(opts.pop("folder", ""))
    job = _new_job_record(req.url.strip(), req.url.strip(), opts, folder=folder)
    _executor.submit(_execute_job, job["id"], opts, None)
    return _decorate_job(job)


_ALLOWED_VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}
_MAX_UPLOAD_BYTES = 8 * 1024**3


@app.post("/api/jobs/upload")
def upload_job(
    file: UploadFile = File(...),
    clip_count: int = Form(3),
    min_len: float = Form(30.0),
    max_len: float = Form(60.0),
    style: str = Form("yellow"),
    layout: str = Form("auto"),
    hook: bool = Form(True),
    prompt: str = Form(""),
    folder: str = Form(""),
    start_time: Optional[float] = Form(None),
    end_time: Optional[float] = Form(None),
    aspect: str = Form("9:16"),
    trim_pauses: bool = Form(False),
    highlight_keywords: bool = Form(True),
    emoji: bool = Form(False),
    thumbnail: bool = Form(True),
):
    safe_name = Path(file.filename or "upload.mp4").name
    ext = Path(safe_name).suffix.lower() or ".mp4"
    if ext not in _ALLOWED_VIDEO_EXTS:
        raise HTTPException(status_code=400, detail="Unsupported video format. Use mp4, mov, mkv, webm, avi, or m4v.")
    clip_count = max(1, min(12, clip_count))
    if min_len < 5.0 or min_len > 180.0:
        raise HTTPException(status_code=400, detail="Minimum clip length must be between 5 and 180 seconds.")
    if max_len < 10.0 or max_len > 240.0:
        raise HTTPException(status_code=400, detail="Maximum clip length must be between 10 and 240 seconds.")
    if max_len < min_len:
        raise HTTPException(status_code=400, detail="Maximum clip length must be greater than or equal to minimum clip length.")
    if start_time is not None and start_time < 0:
        raise HTTPException(status_code=400, detail="Start time must be at or after 0.")
    if end_time is not None and end_time <= 0:
        raise HTTPException(status_code=400, detail="End time must be greater than 0.")
    if start_time is not None and end_time is not None and end_time <= start_time:
        raise HTTPException(status_code=400, detail="End time must be greater than start time.")
    _check_free_disk_mb(config.JOBS_DIR, min_mb=500)
    clean_folder = _normalize_folder(folder)
    opts = {
        "url": "",
        "title": Path(safe_name).stem,
        "clip_count": max(1, min(12, clip_count)),
        "min_len": min_len,
        "max_len": max_len,
        "style": style,
        "layout": layout,
        "hook": hook,
        "prompt": prompt,
        "start_time": start_time,
        "end_time": end_time,
        "aspect": aspect,
        "trim_pauses": trim_pauses,
        "highlight_keywords": highlight_keywords,
        "emoji": emoji,
        "thumbnail": thumbnail,
    }
    job = _new_job_record("local", opts["title"], opts, folder=clean_folder)
    jdir = config.JOBS_DIR / job["id"]
    dest = jdir / f"source{ext}"
    written = 0
    try:
        with dest.open("wb") as fh:
            while True:
                chunk = file.file.read(4 * 1024 * 1024)
                if not chunk:
                    break
                written += len(chunk)
                if written > _MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="File exceeds the 8 GB upload limit.")
                fh.write(chunk)
    except BaseException:
        with _jobs_lock:
            _deleted_jobs.add(job["id"])
            _jobs_cache.pop(job["id"], None)
        shutil.rmtree(jdir, ignore_errors=True)
        raise
    _executor.submit(_execute_job, job["id"], opts, dest)
    return _decorate_job(job)


@app.patch("/api/jobs/{job_id}")
def update_job_route(job_id: str, req: JobUpdateRequest):
    job = _get_job_or_404(job_id)
    job.pop("can_rerun", None)
    job.pop("has_transcript", None)
    if req.folder is not None:
        job["folder"] = _normalize_folder(req.folder)
    job["updated_at"] = time.time()
    _save_job(job)
    return _decorate_job(job)


@app.get("/api/jobs")
def list_jobs():
    return _load_all_jobs()


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    return _get_job_or_404(job_id)


@app.post("/api/jobs/{job_id}/rerun")
def rerun_job_route(job_id: str, req: JobRerunRequest):
    orig = _get_job_or_404(job_id)
    if orig.get("status") in ("queued", "running"):
        raise HTTPException(status_code=409, detail="Stop the active job before re-running it.")

    orig_dir = _job_dir(job_id)
    src_path = _find_cached_source(orig, orig_dir)
    if src_path is None or not src_path.is_file():
        raise HTTPException(status_code=400, detail="Cached source video not found on disk; submit a new job instead.")

    merged = dict(orig.get("options") or {})
    merged["url"] = orig.get("url", merged.get("url", "local"))
    allowed_keys = {
        "clip_count", "min_len", "max_len", "style", "layout", "hook", "prompt",
        "start_time", "end_time", "aspect", "trim_pauses", "highlight_keywords",
        "emoji", "thumbnail",
    }
    for k, v in (req.options or {}).items():
        if k in allowed_keys:
            merged[k] = v

    # Clamp numeric bounds cleanly
    merged["clip_count"] = max(1, min(12, int(merged.get("clip_count", 3))))
    merged["min_len"] = max(5.0, min(180.0, float(merged.get("min_len", 30.0))))
    merged["max_len"] = max(merged["min_len"], min(240.0, float(merged.get("max_len", 60.0))))
    if merged.get("start_time") in ("", None):
        merged["start_time"] = None
    else:
        merged["start_time"] = max(0.0, float(merged["start_time"]))
    if merged.get("end_time") in ("", None):
        merged["end_time"] = None
    else:
        merged["end_time"] = max(0.0, float(merged["end_time"]))

    target_folder = _normalize_folder(req.folder if req.folder is not None else orig.get("folder", ""))
    if req.keep_old_clips:
        target_job = _new_job_record(orig.get("url", "local"), orig.get("title", "Untitled"), merged, folder=target_folder)
        target_id = target_job["id"]
        target_dir = config.JOBS_DIR / target_id
        target_dir.mkdir(parents=True, exist_ok=True)
        dest_src = target_dir / src_path.name
        try:
            os.link(src_path, dest_src)
        except OSError:
            shutil.copy2(src_path, dest_src)
        orig_tx = orig_dir / "transcript.json"
        if orig_tx.is_file() and not req.fresh_transcript:
            shutil.copy2(orig_tx, target_dir / "transcript.json")
        target_job["duration"] = orig.get("duration", 0.0)
        target_job["source_path"] = str(dest_src)
        target_job["transcript_origin"] = orig.get("transcript_origin", "cached")
        target_job["rerun_of"] = job_id
        _save_job(target_job)
        run_src = dest_src
    else:
        # Remove old rendered clip/thumbnail/ass artifacts while preserving source video & transcript
        for pattern in ("clip_*.mp4", "clip_*.jpg", "clip_*.ass", "clip_*.thumb.ass"):
            for old_f in orig_dir.glob(pattern):
                old_f.unlink(missing_ok=True)
        target_id = job_id
        target_job = dict(orig)
        target_job.pop("can_rerun", None)
        target_job.pop("has_transcript", None)
        target_job["options"] = merged
        target_job["folder"] = target_folder
        target_job["status"] = "queued"
        target_job["progress"] = 0
        target_job["step"] = 1
        target_job["message"] = "Queued for re-run"
        target_job["detail"] = "Reusing cached video"
        target_job["error"] = None
        target_job["error_code"] = None
        target_job["warning"] = None
        target_job["clips"] = []
        target_job["updated_at"] = time.time()
        _save_job(target_job)
        run_src = src_path

    _executor.submit(
        _execute_job,
        target_id,
        merged,
        None,
        rerun_source=run_src,
        fresh_transcript=bool(req.fresh_transcript),
    )
    return _decorate_job(target_job)


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job_route(job_id: str):
    job = _get_job_or_404(job_id)
    killed = cancel.cancel_job(job_id)
    if job.get("status") in ("queued", "running"):
        job["status"] = "failed"
        job["error_code"] = "cancelled"
        job["error"] = "Job cancelled by user."
        job["message"] = "Cancelled"
        job["detail"] = "Stopped by user"
        job["updated_at"] = time.time()
        _save_job(job)
    return {"ok": True, "killed": killed}


@app.delete("/api/jobs/{job_id}")
def delete_job(job_id: str):
    jdir = _job_dir(job_id)
    with _jobs_lock:
        if job_id in _active_edits:
            raise HTTPException(status_code=409, detail="A clip in this job is currently re-rendering.")
        existing = _jobs_cache.get(job_id)
        if existing and any((c.get("youtube") or {}).get("status") in ("queued", "uploading") for c in existing.get("clips", [])):
            raise HTTPException(status_code=409, detail="Wait for the active YouTube upload to finish before deleting.")
        _deleted_jobs.add(job_id)
        _jobs_cache.pop(job_id, None)
    cancel.cancel_job(job_id)
    if jdir.is_dir():
        shutil.rmtree(jdir, ignore_errors=True)
    return {"ok": True}


@app.delete("/api/jobs/{job_id}/clips/{index}")
def delete_clip(job_id: str, index: int):
    with _jobs_lock:
        if job_id in _active_edits:
            raise HTTPException(status_code=409, detail="A clip in this job is currently re-rendering.")
    job = _get_job_or_404(job_id)
    clips = job.get("clips", [])
    if any((c.get("youtube") or {}).get("status") in ("queued", "uploading") for c in clips):
        raise HTTPException(status_code=409, detail="Wait for the active YouTube upload to finish before deleting.")
    remaining = [c for c in clips if c.get("index") != index]
    if len(remaining) == len(clips):
        raise HTTPException(status_code=404, detail="Clip not found")
    target = next(c for c in clips if c.get("index") == index)
    jdir = config.JOBS_DIR / job_id
    if target.get("filename"):
        (jdir / target["filename"]).unlink(missing_ok=True)
    (jdir / f"clip_{index + 1:02d}_thumb.jpg").unlink(missing_ok=True)
    job["clips"] = remaining
    _save_job(job)
    return {"ok": True}


@app.get("/api/jobs/{job_id}/transcript")
def get_transcript(job_id: str, start: Optional[float] = None, end: Optional[float] = None):
    _get_job_or_404(job_id)
    words = _load_words(job_id)
    out = [
        {"text": w.text, "start": w.start, "end": w.end}
        for w in words
        if (start is None or w.end >= start) and (end is None or w.start <= end)
    ]
    return {"words": out}


@app.post("/api/jobs/{job_id}/clips/{index}/edit")
def edit_clip(job_id: str, index: int, req: ClipEditRequest):
    if req.end <= req.start:
        raise HTTPException(status_code=400, detail="End time must be greater than start time")
    job = _get_job_or_404(job_id)
    clip = next((c for c in job.get("clips", []) if c.get("index") == index), None)
    if not clip:
        raise HTTPException(status_code=404, detail="Clip not found")
    src_path = Path(job.get("source_path", ""))
    if not src_path.is_file():
        raise HTTPException(status_code=400, detail="Source video missing")
    try:
        source_duration, _src_w, _src_h = source.probe_media(src_path)
    except source.SourceError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if req.start >= source_duration:
        raise HTTPException(status_code=400, detail="Start time is beyond the source duration.")
    if req.end > source_duration + 0.001:
        raise HTTPException(status_code=400, detail="End time is beyond the source duration.")
    with _jobs_lock:
        if job_id in _active_edits:
            raise HTTPException(status_code=409, detail="A clip in this job is already being re-rendered.")
        _active_edits.add(job_id)
    try:
        words = _load_words(job_id)
        edited_text = (req.text or "").strip() if req.text is not None else None
        render_words = (
            retime_edited_caption_words(words, req.start, req.end, edited_text)
            if edited_text
            else words
        )
        opts = job.get("options", {})
        out_file = config.JOBS_DIR / job_id / clip["filename"]
        temp_file = out_file.with_name(f".{out_file.stem}.tmp{out_file.suffix}")
        temp_file.unlink(missing_ok=True)
        try:
            info = reframing.render_clip(
                src_path,
                temp_file,
                req.start,
                req.end,
                render_words,
                aspect=opts.get("aspect", "9:16"),
                layout=opts.get("layout", "auto"),
                style=opts.get("style", "yellow"),
                hook_text=(edited_text if edited_text is not None and len(edited_text.split()) <= 8 else clip.get("hook", "")),
                trim_pauses=bool(opts.get("trim_pauses", False)),
                highlight_keywords=bool(opts.get("highlight_keywords", True)),
                use_emoji=bool(opts.get("emoji", False)),
            )
            os.replace(temp_file, out_file)
        finally:
            temp_file.unlink(missing_ok=True)
        clip["start"] = round(req.start, 2)
        clip["end"] = round(req.end, 2)
        clip["length"] = round(max(0.1, req.end - req.start), 1)
        if req.title is not None:
            clip["title"] = req.title.strip() or clip["title"]
        if edited_text is not None:
            if len(edited_text.split()) <= 8:
                clip["hook"] = edited_text
            clip["text"] = edited_text
        clip["layout_used"] = info["layout_used"]
        clip["video_url"] = f"/media/{job_id}/{clip['filename']}?t={int(time.time())}"
        _save_job(job)
    finally:
        with _jobs_lock:
            _active_edits.discard(job_id)
    return clip


@app.post("/api/jobs/{job_id}/clips/{index}/thumbnail")
def regenerate_thumbnail(job_id: str, index: int, req: ThumbnailRequest):
    job = _get_job_or_404(job_id)
    clip = next((c for c in job.get("clips", []) if c.get("index") == index), None)
    if not clip:
        raise HTTPException(status_code=404, detail="Clip not found")
    src_path = Path(job.get("source_path", ""))
    if not src_path.is_file():
        raise HTTPException(status_code=400, detail="Source video missing")
    cam = None
    if clip.get("cam_rect"):
        c = clip["cam_rect"]
        cam = reframing.PixelRect(c["x"], c["y"], c["w"], c["h"])
    thumb_name = f"clip_{index + 1:02d}_thumb.jpg"
    thumb_path = config.JOBS_DIR / job_id / thumb_name
    aspect_size = reframing.ASPECT_SIZES.get(
        (job.get("options") or {}).get("aspect", "9:16"),
        (thumbnails.THUMB_W, thumbnails.THUMB_H),
    )
    thumbnails.render_thumbnail(
        src_path,
        thumb_path,
        clip["start"],
        clip["end"],
        headline=req.headline or clip.get("title", ""),
        style=req.style,
        position=req.position,
        at_time=req.at_time,
        cam_rect=cam,
        size=aspect_size,
    )
    clip["thumbnail_url"] = f"/media/{job_id}/{thumb_name}?t={int(time.time())}"
    _save_job(job)
    return {"thumbnail_url": clip["thumbnail_url"]}


@app.get("/api/jobs/{job_id}/zip")
def download_job_zip(job_id: str):
    job = _get_job_or_404(job_id)
    jdir = config.JOBS_DIR / job_id
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for clip in job.get("clips", []):
            fname = clip.get("filename")
            if fname and (jdir / fname).is_file():
                zf.write(jdir / fname, arcname=fname)
            thumb_name = f"clip_{clip['index'] + 1:02d}_thumb.jpg"
            if (jdir / thumb_name).is_file():
                zf.write(jdir / thumb_name, arcname=thumb_name)
    buf.seek(0)
    return StreamingResponse(
        buf,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="cliphell-{job_id}.zip"'},
    )


@app.get("/api/settings")
def read_settings():
    return config.public_settings()


@app.post("/api/settings")
def write_settings(req: SettingsUpdateRequest):
    return config.update_settings(
        ai_provider=req.ai_provider,
        ollama_model=req.ollama_model,
        whisper_model=req.whisper_model,
        whisper_device=req.whisper_device,
        whisper_beam_size=req.whisper_beam_size,
        gemini_api_key=req.gemini_api_key,
        anthropic_api_key=req.anthropic_api_key,
        clear_gemini=req.clear_gemini,
        clear_claude=req.clear_claude,
    )


@app.get("/api/cookies")
def get_cookies_status():
    return source.cookies_status()


@app.post("/api/cookies")
async def upload_cookies(file: UploadFile = File(...)):
    data = await file.read(source.MAX_COOKIES_BYTES + 1)
    if len(data) > source.MAX_COOKIES_BYTES:
        raise HTTPException(status_code=413, detail="Cookies file is too large (limit 1 MB).")
    raw = data.decode("utf-8", errors="replace")
    ok, msg = source.save_cookies_text(raw)
    if not ok:
        raise HTTPException(status_code=400, detail=msg)
    return source.cookies_status()


@app.delete("/api/cookies")
def remove_cookies():
    config.COOKIES_PATH.unlink(missing_ok=True)
    return source.cookies_status()


@app.post("/api/cookies/browser")
def import_browser_cookies(req: BrowserCookieRequest):
    ok, msg = source.import_browser_cookies(req.browser)
    if not ok:
        raise HTTPException(status_code=400, detail=msg)
    return source.cookies_status()


@app.get("/api/youtube")
def get_youtube_status():
    return youtube.youtube_status()


@app.get("/api/youtube/connect")
def connect_youtube(request: Request):
    try:
        url = youtube.start_oauth(str(request.url_for("index")))
    except youtube.YouTubeNotConfiguredError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return RedirectResponse(url)


@app.post("/api/youtube/disconnect")
def disconnect_youtube():
    return youtube.disconnect()


@app.post("/api/jobs/{job_id}/clips/{index}/youtube")
def publish_youtube_clip(job_id: str, index: int, req: PublishClipRequest):
    jdir = _job_dir(job_id)
    job = _get_job_or_404(job_id)
    clip = next((c for c in job.get("clips", []) if c.get("index") == index), None)
    if not clip:
        raise HTTPException(status_code=404, detail="Clip not found")
    safe_name = Path(req.clip_video or clip["filename"]).name
    video_path = jdir / safe_name
    if not video_path.is_file():
        raise HTTPException(status_code=404, detail="Clip file missing")
    meta = youtube.build_metadata(
        req.title,
        req.description,
        req.hashtags,
        privacy=req.privacy,
        publish_at=req.publish_at,
        made_for_kids=req.made_for_kids,
        source_url=job.get("url", ""),
        add_source_link=req.add_source_link,
    )
    try:
        return youtube.upload_clip(video_path, meta)
    except youtube.YouTubeNotConfiguredError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/media/{job_id}/{filename}")
def serve_media(job_id: str, filename: str):
    jdir = _job_dir(job_id)
    safe = Path(filename).name
    target = jdir / safe
    if not target.is_file():
        raise HTTPException(status_code=404, detail="Media not found")
    return FileResponse(target)


if config.STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(config.STATIC_DIR)), name="static")
if config.FONTS_DIR.is_dir():
    app.mount("/fonts", StaticFiles(directory=str(config.FONTS_DIR)), name="fonts")


@app.get("/", name="index")
def index(code: Optional[str] = None, state: Optional[str] = None, error: Optional[str] = None):
    if code and state:
        try:
            youtube.finish_oauth(code, state)
            return RedirectResponse("/?yt=connected")
        except Exception as exc:
            from urllib.parse import quote

            return RedirectResponse(f"/?yt_error={quote(str(exc)[:180])}")
    if error:
        from urllib.parse import quote

        return RedirectResponse(f"/?yt_error={quote(error[:180])}")
    index_path = config.STATIC_DIR / "index.html"
    if not index_path.is_file():
        return Response("ClipHell UI missing", status_code=404)
    return FileResponse(
        index_path,
        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
    )
