# Third-Party Open-Source Notices

ClipHell itself is proprietary software (see [LICENSE](LICENSE)). Desktop installers and runtime environments include or invoke the following third-party open-source components, each remaining under its own respective license.

## Bundled Fonts (`fonts/`)
These font files are licensed under the **SIL Open Font License, Version 1.1** (OFL-1.1), which permits commercial bundling provided copyright notices are retained and the fonts are not sold standalone.

| Font | File | License | Upstream |
|---|---|---|---|
| Anton | `Anton-Regular.ttf` | SIL OFL 1.1 | https://github.com/googlefonts/AntonFont |
| Bangers | `Bangers-Regular.ttf` | SIL OFL 1.1 | https://github.com/googlefonts/bangers |
| Bebas Neue | `BebasNeue-Regular.ttf` | SIL OFL 1.1 | https://github.com/dharmatype/Bebas-Neue |
| Poppins ExtraBold | `Poppins-ExtraBold.ttf` | SIL OFL 1.1 | https://github.com/itfoundry/Poppins |

Full text of the SIL Open Font License 1.1: https://scripts.sil.org/OFL

## External / Bundled CLI Tools
ClipHell invokes these tools as separate subprocess executables:

| Tool | License | Notes & Source |
|---|---|---|
| FFmpeg / ffprobe (with `libass` & `libx264`) | GPL-2.0+ / GPL-3.0 (depending on build flags) | Distributed as a separate CLI executable. Source: https://ffmpeg.org/download.html — macOS builds via Homebrew `ffmpeg-full`, Windows builds via https://www.gyan.dev/ffmpeg/builds/ |
| Deno | MIT | JavaScript runtime for `yt-dlp`. Source: https://github.com/denoland/deno |
| Ollama (optional, downloaded by user) | MIT | Local LLM server. Source: https://github.com/ollama/ollama |

## Python Dependencies
| Package | License | Upstream |
|---|---|---|
| `fastapi` | MIT | https://github.com/fastapi/fastapi |
| `uvicorn` | BSD-3-Clause | https://github.com/encode/uvicorn |
| `pydantic` | MIT | https://github.com/pydantic/pydantic |
| `python-dotenv` | BSD-3-Clause | https://github.com/theskumar/python-dotenv |
| `python-multipart` | Apache-2.0 | https://github.com/Kludex/python-multipart |
| `requests` | Apache-2.0 | https://github.com/psf/requests |
| `numpy` | BSD-3-Clause | https://github.com/numpy/numpy |
| `opencv-python-headless` | Apache-2.0 | https://github.com/opencv/opencv-python |
| `faster-whisper` | MIT | https://github.com/SYSTRAN/faster-whisper |
| `ctranslate2` | MIT | https://github.com/OpenNMT/CTranslate2 |
| `yt-dlp` | Unlicense | https://github.com/yt-dlp/yt-dlp |
| `pywebview` | BSD-3-Clause | https://github.com/r0x0r/pywebview |
| `Pillow` | MIT-CMU | https://github.com/python-pillow/Pillow |
| `pyinstaller` | GPL-2.0+ (with Bootloader Exception) | https://github.com/pyinstaller/pyinstaller |

## Optional NVIDIA CUDA Runtime (downloaded by user on Windows)
- `nvidia-cublas-cu12`, `nvidia-cuda-runtime-cu12` — governed by the **NVIDIA Software License Agreement / EULA**: https://docs.nvidia.com/cuda/eula/index.html
