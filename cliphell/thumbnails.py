"""Gameplay-only cover thumbnail generation with adaptive grade and stacked cover typography."""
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
    "bold_yellow": {"font": "Anton", "accent": "&H0000F6FF&", "size": 124, "outline": 11},
    "clean_white": {"font": "Poppins ExtraBold", "accent": "&H00FFE600&", "size": 106, "outline": 9},
    "impact_red": {"font": "Bangers", "accent": "&H003B3BFF&", "size": 144, "outline": 12},
}


def _score_frame(bgr: np.ndarray) -> tuple[float, float]:
    """Return (score, mean_luma) rewarding sharp, vivid, well-exposed action frames."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    mean_luma = float(gray.mean())
    if mean_luma < 14.0 or mean_luma > 245.0:
        return -1.0, mean_luma
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    contrast = float(gray.std())
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    saturation = float(hsv[:, :, 1].mean())
    exposure_boost = 0.25 + min(1.0, mean_luma / 82.0)
    dark_penalty = 0.35 if mean_luma < 30.0 else 1.0
    score = ((sharpness ** 0.5) * max(1.0, contrast) * exposure_boost + saturation * 2.2) * dark_penalty
    return score, mean_luma


def _sample_frame_metrics(
    video_path: Path,
    ts: float,
    crop_rect: Optional[PixelRect],
) -> tuple[float, float]:
    cap = cv2.VideoCapture(str(video_path.resolve()))
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC, ts * 1000.0)
        ok, frame = cap.read()
        if not ok or frame is None:
            return -1.0, 60.0
        if crop_rect is not None:
            frame = frame[
                crop_rect.y : crop_rect.y + crop_rect.h,
                crop_rect.x : crop_rect.x + crop_rect.w,
            ]
        if frame.size == 0:
            return -1.0, 60.0
        return _score_frame(frame)
    finally:
        cap.release()


def pick_best_frame_time(
    video_path: Path,
    start: float,
    end: float,
    *,
    crop_rect: Optional[PixelRect] = None,
    candidates: int = 12,
) -> float:
    """Sample evenly spaced frames and pick the sharpest, best-exposed non-black timestamp."""
    duration = max(0.5, end - start)
    s0 = start + min(0.35, duration * 0.08)
    s1 = max(s0 + 0.2, end - min(0.35, duration * 0.08))
    span = max(0.2, s1 - s0)

    cap = cv2.VideoCapture(str(video_path.resolve()))
    best_t = start + duration * 0.35
    best_score = -1.0
    try:
        for i in range(candidates):
            frac = (i + 0.5) / candidates
            ts = s0 + span * frac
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
            score, _luma = _score_frame(frame)
            if score > best_score:
                best_score = score
                best_t = ts
    finally:
        cap.release()
    return round(best_t, 3)


def _feathered_scrim_filter(position: str, out_w: int = THUMB_W, out_h: int = THUMB_H) -> str:
    """Generate a smooth 16-band feathered gradient scrim with no visible seam."""
    pos = position.strip().lower()
    steps = 16
    max_frac = 0.48
    per_band_alpha = 0.052
    draws: list[str] = []
    if pos == "top":
        for i in range(steps):
            frac = max_frac * (1.0 - i / steps)
            bh = max(2, int(round(out_h * frac)))
            draws.append(f"drawbox=x=0:y=0:w={out_w}:h={bh}:color=black@{per_band_alpha:.3f}:t=fill")
    elif pos == "middle":
        for i in range(steps):
            frac = 0.34 * (1.0 - i / steps)
            bh = max(2, int(round(out_h * frac)))
            by = (out_h - bh) // 2
            draws.append(f"drawbox=x=0:y={by}:w={out_w}:h={bh}:color=black@{per_band_alpha:.3f}:t=fill")
    else:
        for i in range(steps):
            frac = max_frac * (1.0 - i / steps)
            bh = max(2, int(round(out_h * frac)))
            by = out_h - bh
            draws.append(f"drawbox=x=0:y={by}:w={out_w}:h={bh}:color=black@{per_band_alpha:.3f}:t=fill")
    return ",".join(draws)


def _wrap_headline_lines(text: str, max_chars: int = 13, max_lines: int = 3) -> list[list[str]]:
    words = [w for w in text.strip().replace(":", "").split() if w]
    if not words:
        return []
    lines: list[list[str]] = []
    cur: list[str] = []
    for w in words:
        nxt_len = sum(len(x) for x in cur) + len(cur) + len(w)
        if cur and nxt_len > max_chars and len(lines) + 1 < max_lines:
            lines.append(cur)
            cur = [w]
        else:
            cur.append(w)
    if cur:
        lines.append(cur)
    return lines[:max_lines]


def _safe_gameplay_rect(
    video_path: Path,
    start: float,
    end: float,
    src_w: int,
    src_h: int,
    cam_rect: Optional[PixelRect],
    out_w: int = THUMB_W,
    out_h: int = THUMB_H,
) -> PixelRect:
    """Keep the thumbnail centered on the FULL game frame while strictly excluding any corner webcam."""
    cam = cam_rect
    if cam is None:
        try:
            samples = reframing.detect_faces_in_clip(video_path, start, min(end, start + 12.0), fps=2.0)
            cam = reframing.estimate_corner_webcam(samples, src_w, src_h)
            cam = reframing.detect_pip_rectangle(video_path, start, end, src_w, src_h, cam_hint=cam)
        except Exception:
            cam = None
    return reframing.centered_gameplay_crop(src_w, src_h, out_w, out_h, cam, pad=10)


def build_thumbnail_ass(
    headline: str,
    style_id: str = "bold_yellow",
    position: str = "bottom",
    size: tuple[int, int] = (THUMB_W, THUMB_H),
) -> str:
    """Bold stacked cover typography: crisp white words + one highlighted accent keyword."""
    out_w, out_h = size
    st = THUMB_STYLES.get(style_id, THUMB_STYLES["bold_yellow"])
    scale = min(out_w, out_h) / 1080.0 * (1.0 if out_h > out_w else 0.90)
    font_size = max(56, int(round(st["size"] * scale)))
    outline = max(6, int(round(st["outline"] * scale)))
    pos = position.strip().lower()
    if pos == "top":
        an, y_px = 8, int(round(out_h * 0.11))
    elif pos == "middle":
        an, y_px = 5, out_h // 2
    else:
        an, y_px = 2, out_h - int(round(out_h * 0.13))

    wrapped = _wrap_headline_lines(headline)
    flat = [w for ln in wrapped for w in ln]
    kw_set = set(captions.select_keyword_indices(flat, max_items=1, min_score=2))
    if not kw_set and flat:
        kw_set = {max(range(len(flat)), key=lambda idx: len(flat[idx]))}

    rendered_lines: list[str] = []
    idx = 0
    for ln in wrapped:
        parts: list[str] = []
        for tok in ln:
            clean = tok.upper().replace("{", "(").replace("}", ")").replace("\\", "")
            if idx in kw_set:
                parts.append(f"{{\\c{st['accent']}}}{clean}{{\\c&H00FFFFFF&}}")
            else:
                parts.append(clean)
            idx += 1
        rendered_lines.append(" ".join(parts))
    body = r"\N".join(rendered_lines)

    return "\n".join([
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {out_w}",
        f"PlayResY: {out_h}",
        "WrapStyle: 2",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, "
        "Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: Thumb,{st['font']},{font_size},&H00FFFFFF&,&H000000FF&,&H00000000&,&HB4000000&,"
        f"-1,0,0,0,100,100,1,0,1,{outline},5,2,64,64,40,1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        f"Dialogue: 1,0:00:00.00,0:00:10.00,Thumb,,0,0,0,,{{\\an{an}\\pos({out_w // 2},{y_px})}}{body}",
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
    size: tuple[int, int] = (THUMB_W, THUMB_H),
) -> Path:
    """Render a crisp, graded, gameplay-only JPEG thumbnail strictly excluding any webcam box."""
    video_path = video_path.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_w, out_h = size
    _dur, src_w, src_h = probe_media(video_path)
    game_rect = _safe_gameplay_rect(video_path, start, end, src_w, src_h, cam_rect, out_w=out_w, out_h=out_h)
    chosen_t = at_time if at_time is not None else pick_best_frame_time(
        video_path, start, end, crop_rect=game_rect
    )
    _score, mean_luma = _sample_frame_metrics(video_path, chosen_t, game_rect)
    # Adaptive brightness lift for dark horror/dungeon gameplay frames
    if mean_luma < 45.0:
        gamma, brightness = 1.32, 0.05
    elif mean_luma < 72.0:
        gamma, brightness = 1.16, 0.03
    else:
        gamma, brightness = 1.04, 0.01

    filters = [
        f"crop={game_rect.w}:{game_rect.h}:{game_rect.x}:{game_rect.y}",
        f"scale={out_w}:{out_h}:force_original_aspect_ratio=increase:flags=lanczos",
        f"crop={out_w}:{out_h}",
        f"eq=gamma={gamma:.2f}:contrast=1.12:brightness={brightness:.2f}:saturation=1.24",
        "unsharp=5:5:0.55",
        "vignette=angle=PI/5",
    ]
    ass_path: Optional[Path] = None
    local_fonts_dir: Optional[Path] = None
    created_fonts_dir = False
    if headline.strip():
        import shutil
        from . import config

        filters.append(_feathered_scrim_filter(position, out_w, out_h))
        ass_path = out_path.with_suffix(".thumb.ass")
        captions.write_ass_file(build_thumbnail_ass(headline, style, position, size=(out_w, out_h)), ass_path)

        local_fonts_dir = out_path.parent / "fonts"
        if not local_fonts_dir.exists():
            local_fonts_dir.mkdir(parents=True, exist_ok=True)
            created_fonts_dir = True
        st = THUMB_STYLES.get(style, THUMB_STYLES["bold_yellow"])
        font_file = st.get("font_file")
        if font_file:
            src_font = config.FONTS_DIR / str(font_file)
            if src_font.is_file():
                dst_font = local_fonts_dir / str(font_file)
                if not dst_font.exists():
                    shutil.copyfile(src_font, dst_font)
        filters.append(f"ass={ass_path.name}:fontsdir=fonts")

    try:
        proc = cancel.run_managed(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-ss", f"{chosen_t:.3f}",
                "-i", str(video_path),
                "-frames:v", "1",
                "-vf", ",".join(filters),
                "-q:v", "2",
                out_path.name,
            ],
            cwd=str(out_path.parent),
        )
    finally:
        if ass_path is not None:
            ass_path.unlink(missing_ok=True)
        if created_fonts_dir and local_fonts_dir is not None:
            import shutil

            shutil.rmtree(local_fonts_dir, ignore_errors=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Thumbnail render failed: {(proc.stderr or '').strip()}")
    return out_path
