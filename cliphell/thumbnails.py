"""Gameplay-only 1080x1920 thumbnail generation with feathered gradient scrim."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from . import cancel, captions, reframing
from .reframing import PixelRect
from .source import probe_media

THUMB_W, THUMB_H = 1080, 1920

THUMB_STYLES: dict[str, dict] = {
    "bold_yellow": {"font": "Anton", "color": "&H0000F6FF&", "size": 116},
    "clean_white": {"font": "Poppins ExtraBold", "color": "&H00FFFFFF&", "size": 102},
    "impact_red": {"font": "Bangers", "color": "&H003B3BFF&", "size": 130},
}


def _score_frame(bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    mean_luma = float(gray.mean())
    if mean_luma < 14 or mean_luma > 245:
        return -1.0
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    saturation = float(hsv[:, :, 1].mean())
    return sharpness * 0.7 + saturation * 1.8 + min(mean_luma, 160.0) * 0.3


def pick_best_frame_time(
    video_path: Path,
    start: float,
    end: float,
    *,
    crop_rect: Optional[PixelRect] = None,
    candidates: int = 8,
) -> float:
    """Sample evenly spaced frames and pick the sharpest, most vivid non-black timestamp."""
    duration = max(0.5, end - start)
    cap = cv2.VideoCapture(str(video_path.resolve()))
    best_t = start + duration * 0.35
    best_score = -1.0
    try:
        for i in range(candidates):
            frac = (i + 0.5) / candidates
            ts = start + duration * frac
            cap.set(cv2.CAP_PROP_POS_MSEC, ts * 1000.0)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            if crop_rect is not None:
                frame = frame[
                    crop_rect.y : crop_rect.y + crop_rect.h,
                    crop_rect.x : crop_rect.x + crop_rect.w,
                ]
            if frame.size == 0:
                continue
            score = _score_frame(frame)
            if score > best_score:
                best_score = score
                best_t = ts
    finally:
        cap.release()
    return round(best_t, 3)


def _feathered_scrim_filter(position: str) -> str:
    """Generate a smooth 16-band feathered gradient scrim with no visible seam."""
    pos = position.strip().lower()
    steps = 16
    max_frac = 0.42
    per_band_alpha = 0.045
    draws: list[str] = []
    if pos == "top":
        for i in range(steps):
            frac = max_frac * (1.0 - i / steps)
            bh = max(2, int(round(THUMB_H * frac)))
            draws.append(f"drawbox=x=0:y=0:w={THUMB_W}:h={bh}:color=black@{per_band_alpha:.3f}:t=fill")
    elif pos == "middle":
        for i in range(steps):
            frac = 0.30 * (1.0 - i / steps)
            bh = max(2, int(round(THUMB_H * frac)))
            by = (THUMB_H - bh) // 2
            draws.append(f"drawbox=x=0:y={by}:w={THUMB_W}:h={bh}:color=black@{per_band_alpha:.3f}:t=fill")
    else:
        for i in range(steps):
            frac = max_frac * (1.0 - i / steps)
            bh = max(2, int(round(THUMB_H * frac)))
            by = THUMB_H - bh
            draws.append(f"drawbox=x=0:y={by}:w={THUMB_W}:h={bh}:color=black@{per_band_alpha:.3f}:t=fill")
    return ",".join(draws)


def build_thumbnail_ass(headline: str, style_id: str = "bold_yellow", position: str = "bottom") -> str:
    st = THUMB_STYLES.get(style_id, THUMB_STYLES["bold_yellow"])
    pos = position.strip().lower()
    if pos == "top":
        an, y_px = 8, 170
    elif pos == "middle":
        an, y_px = 5, THUMB_H // 2
    else:
        an, y_px = 2, THUMB_H - 180
    clean = headline.strip().upper().replace("{", "(").replace("}", ")").replace("\\", "")
    return "\n".join([
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {THUMB_W}",
        f"PlayResY: {THUMB_H}",
        "WrapStyle: 0",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, "
        "Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: Thumb,{st['font']},{st['size']},{st['color']},&H000000FF&,&H00000000&,&H80000000&,"
        "-1,0,0,0,100,100,0,0,1,8,4,2,64,64,40,1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        f"Dialogue: 1,0:00:00.00,0:00:10.00,Thumb,,0,0,0,,{{\\an{an}\\pos({THUMB_W // 2},{y_px})}}{clean}",
        "",
    ])


def render_thumbnail(
    video_path: Path,
    out_path: Path,
    start: float,
    end: float,
    *,
    headline: str = "",
    style: str = "bold_yellow",
    position: str = "bottom",
    at_time: Optional[float] = None,
    cam_rect: Optional[PixelRect] = None,
) -> Path:
    """Render a gameplay-only 1080x1920 JPEG thumbnail excluding the webcam box."""
    video_path = video_path.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _dur, src_w, src_h = probe_media(video_path)
    game_rect = reframing.gameplay_crop_rect(src_w, src_h, cam_rect)
    chosen_t = at_time if at_time is not None else pick_best_frame_time(
        video_path, start, end, crop_rect=game_rect
    )

    filters = [
        f"crop={game_rect.w}:{game_rect.h}:{game_rect.x}:{game_rect.y}",
        f"scale={THUMB_W}:{THUMB_H}:force_original_aspect_ratio=increase:flags=lanczos",
        f"crop={THUMB_W}:{THUMB_H}",
    ]
    if headline.strip():
        filters.append(_feathered_scrim_filter(position))
        ass_path = out_path.with_suffix(".thumb.ass")
        captions.write_ass_file(build_thumbnail_ass(headline, style, position), ass_path)
        esc_ass = str(ass_path.resolve()).replace("\\", "/").replace(":", "\\:")
        esc_fonts = captions.fonts_dir_escaped()
        filters.append(f"ass='{esc_ass}':fontsdir='{esc_fonts}'")

    proc = cancel.run_managed([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-ss", f"{chosen_t:.3f}",
        "-i", str(video_path),
        "-frames:v", "1",
        "-vf", ",".join(filters),
        "-q:v", "2",
        str(out_path),
    ])
    if proc.returncode != 0:
        raise RuntimeError(f"Thumbnail render failed: {(proc.stderr or '').strip()}")
    return out_path
