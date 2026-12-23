# ClipHell

Local-first, cross-platform AI video clipper for **macOS (Apple Silicon)** and **Windows (x64)**. Turn long-form YouTube videos or local recordings into vertical `9:16` (or `1:1` / `16:9`) clips with streamer webcam splitting, animated captions, optional pause trimming, and gameplay-only thumbnails.

## Features
- **Local-first AI & transcription:** Fast English transcription via `faster-whisper` (`distil-small.en` default, up to `large-v3-turbo`), with automatic GPU CUDA 12 detection and runtime DLL auto-install on Windows (plus automatic CPU fallback). Moment selection supports local **Ollama** (`qwen3.5:4b`), **Gemini**, **Claude**, or built-in heuristic scoring.
- **Streamer & speaker reframing:** Automatic corner facecam detection (multi-person group webcam friendly) with `Split 50/50`, `Split 70/30`, `Cam Top 30/70`, `Fill Speaker`, `Fit`, and `Podcast` sticky tracking.
- **Offline animated captions:** 7 bundled SIL OFL styles (`Bold Yellow`, `Green Pop`, `Comic`, `Impact`, `Tall`, `Clean White`, `Build-up`) with keyword highlights, emoji hints, and intro hook banners.
- **Gameplay-only thumbnails:** `1080×1920` JPEG thumbnails cropped to exclude corner webcams, with automatic frame scoring and a smooth feathered gradient scrim.
- **Pause & filler trimming:** Removes silence gaps and isolated filler words (`uh`, `um`, `erm`, `er`) while remapping caption timings cleanly.
- **Native desktop app:** Frameless `pywebview` shell for macOS & Windows with native Save dialogs, active job cancellation (**Stop**), and in-app YouTube sign-in / Netscape cookie filtering (`>1 MB` browser exports filtered automatically).
- **Clip editing & export:** Edit/trim modal with transcript preview, thumbnail regeneration modal, per-job ZIP export, and optional YouTube Shorts upload.

## Download Desktop App
Grab the latest installer from the [Releases](https://github.com/Wasi-Khalid/ClipHell/releases) page:
- **macOS (Apple Silicon):** `ClipHell-v<version>-macOS-arm64.dmg`
- **Windows (x64):** `ClipHell-v<version>-Windows-x64-Setup.exe`

> **First run:** Open **Settings → System setup** to verify `ffmpeg` (`libass`), download the selected Whisper model, install the NVIDIA CUDA 12 runtime on Windows GPUs (if detected), and pull your local Ollama model.

## Run from Source
**Prerequisites:** Python `3.10+`, `ffmpeg` & `ffprobe` (compiled with `libass` / `ffmpeg-full` on macOS). Optional: `deno` or `node`, `ollama`.

```bash
git clone https://github.com/Wasi-Khalid/ClipHell.git
cd ClipHell
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

Launch web server:
```bash
uvicorn cliphell.api:app --host 127.0.0.1 --port 8765
```

Launch native desktop app:
```bash
pip install -e ".[desktop]"
python3 cliphell_app.py
```

## Build Installers
- **macOS `.dmg`:** `python scripts/build_mac_dmg.py`
- **Windows `.exe`:** `.\scripts\build_win.ps1` (requires Inno Setup 6)

Tagging `v*` triggers GitHub Actions to build and publish both installers plus `version.txt`.

## Data Directory
- **macOS (packaged):** `~/Library/Application Support/ClipHell/data`
- **Windows (packaged):** `%LOCALAPPDATA%\ClipHell\data`
- **Override:** set `CLIPHELL_DATA_DIR`

## Tests
```bash
pytest -v
```

## License
Copyright (c) 2026 Wasi Khalid / Vancroft. All rights reserved. See [LICENSE](LICENSE) for proprietary terms and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for bundled open-source components.
