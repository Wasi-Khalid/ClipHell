"""FastAPI HTTP server and background job orchestrator for Vancroft."""
from __future__ import annotations

import io
import json
import re
import shutil
import threading
import time
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import cancel, config, reframing, selector, setup_check, source, thumbnails, youtube
from .trim import TimedWord

app = FastAPI(title="Vancroft", version=config.APP_VERSION)
_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="vancroft-job")
_jobs_lock = threading.Lock()
_jobs_cache: dict[str, dict] = {}
_JOB_ID_RE = re.compile(r"^[a-f0-9]{10}$")


def _is_loopback_host(host: str) -> bool:
    return host in ("127.0.0.1", "localhost", "::1", "[::1]", "testserver")


@app.middleware("http")
async def enforce_same_origin(request: Request, call_next):
    if request.url.path.startswith("/api/"):
        origin = request.headers.get("origin")
        if origin:
            parsed_origin = urlparse(origin)
            req_host = (request.url.hostname or "").lower()
            orig_host = (parsed_origin.hostname or "").lower()
            if orig_host and orig_host != req_host:
                return JSONResponse({"detail": "Cross-origin request blocked"}, status_code=403)
    return await call_next(request)


def _job_dir(job_id: str) -> Path:
    if not _JOB_ID_RE.match(job_id):
        raise HTTPException(status_code=400, detail="Invalid job ID")
    return config.JOBS_DIR / job_id


def _save_job(job: dict) -> None:
    jid = job["id"]
    jdir = config.JOBS_DIR / jid
    jdir.mkdir(parents=True, exist_ok=True)
    with _jobs_lock:
        _jobs_cache[jid] = dict(job)
    (jdir / "job.json").write_text(json.dumps(job, indent=2), encoding="utf-8")


def _load_all_jobs() -> list[dict]:
    with _jobs_lock:
        for meta in config.JOBS_DIR.glob("*/job.json"):
            jid = meta.parent.name
            if jid not in _jobs_cache and _JOB_ID_RE.match(jid):
                try:
                    _jobs_cache[jid] = json.loads(meta.read_text(encoding="utf-8"))
                except Exception:
                    continue
        items = list(_jobs_cache.values())
    return sorted(items, key=lambda j: j.get("created_at", 0), reverse=True)


def _get_job_or_404(job_id: str) -> dict:
    if not _JOB_ID_RE.match(job_id):
        raise HTTPException(status_code=400, detail="Invalid job ID")
    with _jobs_lock:
        if job_id in _jobs_cache:
            return dict(_jobs_cache[job_id])
    meta = config.JOBS_DIR / job_id / "job.json"
    if not meta.is_file():
        raise HTTPException(status_code=404, detail="Job not found")
    data = json.loads(meta.read_text(encoding="utf-8"))
    with _jobs_lock:
        _jobs_cache[job_id] = data
    return dict(data)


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

class JobCreateRequest(BaseModel):
    url: str
    clip_count: int = Field(default=3, ge=1, le=12)
    min_len: float = Field(default=30.0, ge=5.0, le=180.0)
    max_len: float = Field(default=60.0, ge=10.0, le=240.0)
    style: str = "yellow"
    layout: str = "auto"
    hook: bool = True
    prompt: str = ""
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    aspect: str = "9:16"
    trim_pauses: bool = False
    highlight_keywords: bool = True
    emoji: bool = False
    thumbnail: bool = True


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


# ---------- Pipeline Worker ----------

def _execute_job(job_id: str, opts: dict, local_path: Optional[Path] = None) -> None:
    token = cancel.bind_job(job_id)
    jdir = config.JOBS_DIR / job_id
    job = _get_job_or_404(job_id)

    def _prog(pct: float, msg: str) -> None:
        job["progress"] = int(max(0, min(100, pct * 100)))
        job["message"] = msg
        job["updated_at"] = time.time()
        _save_job(job)

    try:
        job["status"] = "running"
        _prog(0.05, "Preparing media source…")

        if local_path is not None:
            media = source.load_local_source(local_path, jdir, title=opts.get("title"), progress_cb=_prog)
        else:
            media = source.download_youtube_source(opts["url"], jdir, progress_cb=_prog)

        job["title"] = media.title
        job["duration"] = round(media.duration, 2)
        job["source_path"] = str(media.video_path)
        job["transcript_origin"] = media.transcript_origin
        _save_words(job_id, media.words)
        _prog(0.50, "Selecting best moments…")

        picks = selector.select_clips(
            media.words,
            clip_count=opts["clip_count"],
            min_len=opts["min_len"],
            max_len=opts["max_len"],
            prompt=opts.get("prompt", ""),
            start_time=opts.get("start_time"),
            end_time=opts.get("end_time"),
        )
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
        for idx, pick in enumerate(picks):
            cancel.raise_if_cancelled()
            _prog(0.55 + 0.40 * (idx / max(1, total)), f"Rendering clip {idx + 1} of {total}…")
            clip_file = jdir / f"clip_{idx + 1:02d}.mp4"
            info = reframing.render_clip(
                media.video_path,
                clip_file,
                pick.start,
                pick.end,
                media.words,
                aspect=opts.get("aspect", "9:16"),
                layout=opts.get("layout", "auto"),
                style=opts.get("style", "yellow"),
                hook_text=(pick.hook if opts.get("hook", True) else ""),
                trim_pauses=bool(opts.get("trim_pauses", False)),
                highlight_keywords=bool(opts.get("highlight_keywords", True)),
                use_emoji=bool(opts.get("emoji", False)),
            )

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
                        pick.start,
                        pick.end,
                        headline=pick.title,
                        cam_rect=cam,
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
                "start": pick.start,
                "end": pick.end,
                "layout_used": info["layout_used"],
                "width": info["width"],
                "height": info["height"],
                "trimmed": info["trimmed"],
                "cam_rect": info.get("cam_rect"),
                "video_url": f"/media/{job_id}/{clip_file.name}",
                "filename": clip_file.name,
                "thumbnail_url": thumb_url,
            })

        job["clips"] = rendered_clips
        job["status"] = "ready"
        job["error"] = None
        job["error_code"] = None
        _prog(1.0, f"Ready ({len(rendered_clips)} clips)")
    except cancel.JobCancelledError:
        job["status"] = "failed"
        job["error_code"] = "cancelled"
        job["error"] = "Job cancelled by user."
        job["message"] = "Cancelled"
        job["updated_at"] = time.time()
        _save_job(job)
    except source.YouTubeAuthRequiredError as exc:
        job["status"] = "failed"
        job["error_code"] = "youtube_auth"
        job["error"] = str(exc)
        job["message"] = "YouTube sign-in required"
        job["updated_at"] = time.time()
        _save_job(job)
    except Exception as exc:
        job["status"] = "failed"
        job["error_code"] = "error"
        job["error"] = str(exc)
        job["message"] = "Failed"
        job["updated_at"] = time.time()
        _save_job(job)
    finally:
        cancel.unbind_job(token, job_id)


def _new_job_record(url: str, title: str, opts: dict) -> dict:
    job_id = uuid.uuid4().hex[:10]
    now = time.time()
    job = {
        "id": job_id,
        "url": url,
        "title": title,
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


@app.post("/api/jobs")
def create_job(req: JobCreateRequest):
    opts = req.model_dump()
    job = _new_job_record(req.url.strip(), req.url.strip(), opts)
    _executor.submit(_execute_job, job["id"], opts, None)
    return job


@app.post("/api/jobs/upload")
async def upload_job(
    file: UploadFile = File(...),
    clip_count: int = Form(3),
    min_len: float = Form(30.0),
    max_len: float = Form(60.0),
    style: str = Form("yellow"),
    layout: str = Form("auto"),
    hook: bool = Form(True),
    prompt: str = Form(""),
    start_time: Optional[float] = Form(None),
    end_time: Optional[float] = Form(None),
    aspect: str = Form("9:16"),
    trim_pauses: bool = Form(False),
    highlight_keywords: bool = Form(True),
    emoji: bool = Form(False),
    thumbnail: bool = Form(True),
):
    safe_name = Path(file.filename or "upload.mp4").name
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
    job = _new_job_record("local", opts["title"], opts)
    jdir = config.JOBS_DIR / job["id"]
    dest = jdir / f"source{Path(safe_name).suffix or '.mp4'}"
    with dest.open("wb") as fh:
        shutil.copyfileobj(file.file, fh)
    _executor.submit(_execute_job, job["id"], opts, dest)
    return job


@app.get("/api/jobs")
def list_jobs():
    return _load_all_jobs()


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    return _get_job_or_404(job_id)


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job_route(job_id: str):
    job = _get_job_or_404(job_id)
    killed = cancel.cancel_job(job_id)
    if job.get("status") in ("queued", "running"):
        job["status"] = "failed"
        job["error_code"] = "cancelled"
        job["error"] = "Job cancelled by user."
        job["message"] = "Cancelled"
        _save_job(job)
    return {"ok": True, "killed": killed}


@app.delete("/api/jobs/{job_id}")
def delete_job(job_id: str):
    jdir = _job_dir(job_id)
    cancel.cancel_job(job_id)
    with _jobs_lock:
        _jobs_cache.pop(job_id, None)
    if jdir.is_dir():
        shutil.rmtree(jdir, ignore_errors=True)
    return {"ok": True}


@app.delete("/api/jobs/{job_id}/clips/{index}")
def delete_clip(job_id: str, index: int):
    job = _get_job_or_404(job_id)
    clips = job.get("clips", [])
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
    words = _load_words(job_id)
    opts = job.get("options", {})
    out_file = config.JOBS_DIR / job_id / clip["filename"]
    info = reframing.render_clip(
        src_path,
        out_file,
        req.start,
        req.end,
        words,
        aspect=opts.get("aspect", "9:16"),
        layout=opts.get("layout", "auto"),
        style=opts.get("style", "yellow"),
        hook_text=(req.text if req.text is not None else clip.get("hook", "")),
        trim_pauses=bool(opts.get("trim_pauses", False)),
        highlight_keywords=bool(opts.get("highlight_keywords", True)),
        use_emoji=bool(opts.get("emoji", False)),
    )
    clip["start"] = round(req.start, 2)
    clip["end"] = round(req.end, 2)
    if req.title is not None:
        clip["title"] = req.title.strip() or clip["title"]
    if req.text is not None:
        clip["hook"] = req.text.strip()
    clip["layout_used"] = info["layout_used"]
    clip["video_url"] = f"/media/{job_id}/{clip['filename']}?t={int(time.time())}"
    _save_job(job)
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
        headers={"Content-Disposition": f'attachment; filename="vancroft-{job_id}.zip"'},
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
    raw = (await file.read()).decode("utf-8", errors="replace")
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
    job = _get_job_or_404(job_id)
    clip = next((c for c in job.get("clips", []) if c.get("index") == index), None)
    if not clip:
        raise HTTPException(status_code=404, detail="Clip not found")
    video_path = config.JOBS_DIR / job_id / (req.clip_video or clip["filename"])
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


@app.get("/", name="index")
def index():
    index_path = config.STATIC_DIR / "index.html"
    if not index_path.is_file():
        return Response("Vancroft UI missing", status_code=404)
    return FileResponse(
        index_path,
        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
    )
