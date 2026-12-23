"""Generate macOS (.icns) and Windows (.ico) app icons from static/vancroft-logo.png."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "static" / "vancroft-logo.png"
OUT_DIR = ROOT / "build" / "icons"


def _square_canvas(logo: Image.Image, size: int = 1024) -> Image.Image:
    canvas = Image.new("RGBA", (size, size), (12, 12, 14, 255))
    inner = int(size * 0.78)
    ratio = min(inner / logo.width, inner / logo.height)
    resized = logo.resize((max(1, int(logo.width * ratio)), max(1, int(logo.height * ratio))), Image.LANCZOS)
    x = (size - resized.width) // 2
    y = (size - resized.height) // 2
    canvas.alpha_composite(resized, (x, y))
    return canvas


def main() -> None:
    if not SRC.is_file():
        raise SystemExit(f"Logo not found: {SRC}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    base = _square_canvas(Image.open(SRC).convert("RGBA"), 1024)

    ico_path = OUT_DIR / "vancroft.ico"
    base.save(ico_path, format="ICO", sizes=[(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    print(f"Wrote {ico_path}")

    if sys.platform == "darwin" and shutil.which("iconutil"):
        iconset = OUT_DIR / "vancroft.iconset"
        if iconset.exists():
            shutil.rmtree(iconset)
        iconset.mkdir(parents=True)
        for sz in (16, 32, 128, 256, 512):
            base.resize((sz, sz), Image.LANCZOS).save(iconset / f"icon_{sz}x{sz}.png")
            base.resize((sz * 2, sz * 2), Image.LANCZOS).save(iconset / f"icon_{sz}x{sz}@2x.png")
        icns_path = OUT_DIR / "vancroft.icns"
        subprocess.run(["iconutil", "-c", "icns", str(iconset), "-o", str(icns_path)], check=True)
        shutil.rmtree(iconset, ignore_errors=True)
        print(f"Wrote {icns_path}")


if __name__ == "__main__":
    main()
