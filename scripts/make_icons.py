"""Generate macOS (.icns) and Windows (.ico) app icons for ClipHell."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "build" / "icons"
FONT_PATH = ROOT / "fonts" / "Anton-Regular.ttf"


def _render_cliphell_icon(size: int = 1024) -> Image.Image:
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Rounded dark neutral squircle with crisp border
    pad = int(size * 0.04)
    radius = int(size * 0.22)
    draw.rounded_rectangle(
        (pad, pad, size - pad, size - pad),
        radius=radius,
        fill=(14, 14, 17, 255),
        outline=(52, 52, 60, 255),
        width=max(4, size // 64),
    )

    # Subtle crimson accent bar at bottom inside the badge
    bar_w = int(size * 0.44)
    bar_h = int(size * 0.048)
    bx = (size - bar_w) // 2
    by = int(size * 0.78)
    draw.rounded_rectangle((bx, by, bx + bar_w, by + bar_h), radius=bar_h // 2, fill=(239, 68, 68, 255))

    # Crisp "CH" monogram using bundled Anton font
    try:
        font = ImageFont.truetype(str(FONT_PATH), int(size * 0.44))
    except OSError:
        font = ImageFont.load_default()
    text = "CH"
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    tx = (size - tw) // 2 - bbox[0]
    ty = int(size * 0.44) - th // 2 - bbox[1]
    draw.text((tx, ty), text, fill=(245, 245, 247, 255), font=font)
    return img


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    base = _render_cliphell_icon(1024)

    ico_path = OUT_DIR / "cliphell.ico"
    base.save(ico_path, format="ICO", sizes=[(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    print(f"Wrote {ico_path}")

    if sys.platform == "darwin" and shutil.which("iconutil"):
        iconset = OUT_DIR / "cliphell.iconset"
        if iconset.exists():
            shutil.rmtree(iconset)
        iconset.mkdir(parents=True)
        for sz in (16, 32, 128, 256, 512):
            base.resize((sz, sz), Image.LANCZOS).save(iconset / f"icon_{sz}x{sz}.png")
            base.resize((sz * 2, sz * 2), Image.LANCZOS).save(iconset / f"icon_{sz}x{sz}@2x.png")
        icns_path = OUT_DIR / "cliphell.icns"
        subprocess.run(["iconutil", "-c", "icns", str(iconset), "-o", str(icns_path)], check=True)
        shutil.rmtree(iconset, ignore_errors=True)
        print(f"Wrote {icns_path}")


if __name__ == "__main__":
    main()
