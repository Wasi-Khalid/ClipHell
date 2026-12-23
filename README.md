# Vancroft (v2 — Clean-Room Greenfield)

Local-first, cross-platform AI video clipper for macOS (Apple Silicon) and Windows (x64).

## Architecture
- `vancroft/config.py` — paths, tool discovery, settings persistence, Whisper lineup, CUDA checks
- `vancroft/cancel.py` — per-job cancellation registry and managed subprocess runner
- `vancroft/source.py` — YouTube download, cookie validation/filtering, English `json3` & `faster-whisper` transcription
- `vancroft/trim.py` — audio silence detection, standalone filler trimming, timeline remapping
- `vancroft/captions.py` — 7 offline ASS caption styles, keyword highlighting, emoji hints
- `vancroft/reframing.py` — OpenCV Haar face tracking, streamer split layouts (50/50, 70/30, 30/70, cam top/bottom), ffmpeg rendering
- `vancroft/thumbnails.py` — gameplay-only 1080×1920 JPEG thumbnails with feathered gradient scrim
- `vancroft/selector.py` — heuristic and AI (Ollama, Gemini, Claude) moment selection
- `vancroft/setup_check.py` — environment readiness checks and Windows CUDA 12 runtime wheel installer
- `vancroft/youtube.py` — optional YouTube OAuth & Shorts uploader
- `vancroft/api.py` — FastAPI loopback server with same-origin protection
- `vancroft/desktop.py` — `pywebview` native frameless desktop shell
- `static/` — modular HTML/CSS/JS workspace

## Running
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
uvicorn vancroft.api:app --host 127.0.0.1 --port 8765
```

## Desktop
```bash
pip install -e ".[desktop]"
python3 vancroft_app.py
```

## Tests
```bash
pytest
```
