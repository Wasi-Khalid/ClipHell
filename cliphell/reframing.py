"""Face-aware reframing, streamer split layouts, and ffmpeg clip rendering."""
from __future__ import annotations

import statistics
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np

from . import cancel, captions, trim
from .source import probe_media
from .trim import TimedWord

ASPECT_SIZES: dict[str, tuple[int, int]] = {
    "9:16": (1080, 1920),
    "1:1": (1080, 1080),
    "16:9": (1920, 1080),
}

# Normalized box: (center_x, center_y, width, height) in [0, 1]
NormBox = tuple[float, float, float, float]

SUPPORTED_LAYOUTS: tuple[str, ...] = (
    "auto",
    "fill",
    "fit",
    "podcast",
    "split_50_50",
    "split_70_30",
    "split_30_70",
    "cam_top_30_70",
    "cam_top_50_50",
)


@dataclass(frozen=True)
class PixelRect:
    x: int
    y: int
    w: int
    h: int

    def clamped(self, frame_w: int, frame_h: int) -> "PixelRect":
        w = max(2, min(frame_w, self.w))
        h = max(2, min(frame_h, self.h))
        w -= w % 2
        h -= h % 2
        x = max(0, min(frame_w - w, self.x))
        y = max(0, min(frame_h - h, self.y))
        x -= x % 2
        y -= y % 2
        return PixelRect(x, y, max(2, w), max(2, h))


def _load_haar_cascade() -> cv2.CascadeClassifier:
    if not hasattr(cv2, "CascadeClassifier"):
        raise RuntimeError("Installed OpenCV build lacks CascadeClassifier (install opencv-python-headless<5).")
    cascade_path = str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml")
    cascade = cv2.CascadeClassifier(cascade_path)
    if cascade.empty():
        raise RuntimeError(f"OpenCV Haar cascade failed to load: {cascade_path}")
    return cascade


def detect_faces_in_clip(
    video_path: Path,
    start: float,
    end: float,
    fps: float = 3.0,
) -> list[tuple[float, list[NormBox]]]:
    """Pipe grayscale frames from ffmpeg (up to 960 px wide) and detect faces."""
    cascade = _load_haar_cascade()
    _dur, src_w, src_h = probe_media(video_path)
    if src_w <= 0 or src_h <= 0:
        return []
    fw = (min(960, src_w) // 2) * 2
    fh = max(2, (int(src_h * fw / src_w) // 2) * 2)
    duration = max(0.5, end - start)

    proc = cancel.track_popen(
        [
            "ffmpeg", "-loglevel", "error",
            "-ss", f"{start:.3f}",
            "-t", f"{duration:.3f}",
            "-i", str(video_path),
            "-an", "-vf", f"fps={fps},scale={fw}:{fh}",
            "-f", "rawvideo", "-pix_fmt", "gray", "-",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    frame_size = fw * fh
    results: list[tuple[float, list[NormBox]]] = []
    idx = 0
    try:
        assert proc.stdout is not None
        while True:
            cancel.raise_if_cancelled()
            raw = proc.stdout.read(frame_size)
            if len(raw) < frame_size:
                break
            gray = np.frombuffer(raw, dtype=np.uint8).reshape(fh, fw)
            hits = cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=4, minSize=(20, 20))
            boxes: list[NormBox] = [
                ((x + w / 2) / fw, (y + h / 2) / fh, w / fw, h / fh)
                for (x, y, w, h) in hits
            ]
            results.append((idx / fps, boxes))
            idx += 1
    finally:
        cancel.untrack_popen(proc)
        if proc.stdout:
            proc.stdout.close()
        proc.wait()
    cancel.raise_if_cancelled()
    return results


def estimate_corner_webcam(
    samples: Sequence[tuple[float, Sequence[NormBox]]],
    src_w: int,
    src_h: int,
) -> Optional[PixelRect]:
    """Identify a persistent corner streamer webcam box from detected faces."""
    corner_faces: list[NormBox] = []
    for _t, boxes in samples:
        for bx in boxes:
            cx, cy, bw, _bh = bx
            in_edge_x = cx < 0.36 or cx > 0.64
            in_edge_y = cy < 0.38 or cy > 0.62
            if in_edge_x and in_edge_y and bw <= 0.22:
                corner_faces.append(bx)

    if len(corner_faces) < max(2, int(len(samples) * 0.2)):
        return None

    # Group all detected corner faces in the dominant quadrant so multi-person webcams aren't cropped
    med_x = statistics.median(b[0] for b in corner_faces)
    med_y = statistics.median(b[1] for b in corner_faces)
    on_right = med_x >= 0.5
    on_bottom = med_y >= 0.5
    quad_faces = [
        b for b in corner_faces
        if (b[0] >= 0.5) == on_right and (b[1] >= 0.5) == on_bottom
    ]
    med_w = statistics.median(b[2] for b in quad_faces)
    min_cx = min(b[0] - b[2] for b in quad_faces)
    max_cx = max(b[0] + b[2] for b in quad_faces)
    span_w = max(0.24, min(0.42, max((max_cx - min_cx) + med_w * 1.4, med_w * 3.1)))

    cam_w = int(round(span_w * src_w))
    cam_h = int(round(cam_w * 9 / 16))
    cam_x = src_w - cam_w if on_right else 0
    if on_bottom:
        cam_y = min(src_h - cam_h, max(0, src_h - cam_h))
    else:
        cam_y = max(0, int(round(med_y * src_h - cam_h * 0.42)))
    return PixelRect(cam_x, cam_y, cam_w, cam_h).clamped(src_w, src_h)


def gameplay_crop_rect(src_w: int, src_h: int, cam_rect: Optional[PixelRect]) -> PixelRect:
    """Return a clean gameplay-only rectangle excluding the corner webcam box."""
    if cam_rect is None:
        return PixelRect(0, 0, src_w, src_h).clamped(src_w, src_h)
    # Trim the horizontal band containing the webcam if it leaves >= 58% width
    if cam_rect.x + cam_rect.w / 2 > src_w / 2:
        cand_w = cam_rect.x
        if cand_w >= src_w * 0.58:
            return PixelRect(0, 0, cand_w, src_h).clamped(src_w, src_h)
    else:
        cand_x = cam_rect.x + cam_rect.w
        cand_w = src_w - cand_x
        if cand_w >= src_w * 0.58:
            return PixelRect(cand_x, 0, cand_w, src_h).clamped(src_w, src_h)
    # Otherwise trim vertical band containing the webcam
    if cam_rect.y + cam_rect.h / 2 > src_h / 2:
        cand_h = cam_rect.y
        return PixelRect(0, 0, src_w, cand_h).clamped(src_w, src_h)
    cand_y = cam_rect.y + cam_rect.h
    return PixelRect(0, cand_y, src_w, src_h - cand_y).clamped(src_w, src_h)


def track_speaker_center_x(
    samples: Sequence[tuple[float, Sequence[NormBox]]],
    sticky: bool = False,
) -> float:
    """Compute smoothed horizontal speaker anchor (0..1), ignoring wide-shot faces (<7%)."""
    anchors: list[float] = []
    prev_x: Optional[float] = None
    prev_w: float = 0.0
    for _t, boxes in samples:
        close = [b for b in boxes if b[2] >= 0.07]
        if not close:
            continue
        if sticky and prev_x is not None:
            same = min(close, key=lambda b: abs(b[0] - prev_x))
            biggest = max(close, key=lambda b: b[2])
            chosen = biggest if biggest[2] > max(same[2], prev_w) * 1.25 else same
        else:
            chosen = max(close, key=lambda b: b[2])
        prev_x, prev_w = chosen[0], chosen[2]
        anchors.append(chosen[0])
    if not anchors:
        return 0.5
    return max(0.0, min(1.0, float(statistics.median(anchors))))


def _crop_to_aspect_rect(
    src_w: int,
    src_h: int,
    target_w: int,
    target_h: int,
    center_x: float = 0.5,
) -> PixelRect:
    target_ratio = target_w / max(1, target_h)
    src_ratio = src_w / max(1, src_h)
    if src_ratio > target_ratio:
        crop_h = src_h
        crop_w = int(round(src_h * target_ratio))
    else:
        crop_w = src_w
        crop_h = int(round(src_w / target_ratio))
    x = int(round(center_x * src_w - crop_w / 2))
    y = (src_h - crop_h) // 2
    return PixelRect(x, y, crop_w, crop_h).clamped(src_w, src_h)


def resolve_layout(
    requested: str,
    samples: Sequence[tuple[float, Sequence[NormBox]]],
    src_w: int,
    src_h: int,
    out_w: int,
    out_h: int,
) -> tuple[str, Optional[PixelRect]]:
    """Normalize layout alias and auto-select layout when requested='auto'."""
    key = (requested or "auto").strip().lower()
    aliases = {
        "streamer_50_50": "split_50_50",
        "streamer_70_30": "split_70_30",
        "streamer_30_70": "split_30_70",
        "fill_speaker": "fill",
        "split": "split_50_50",
    }
    key = aliases.get(key, key)
    cam = estimate_corner_webcam(samples, src_w, src_h)

    if out_w >= out_h and key in ("split_50_50", "split_70_30", "split_30_70", "cam_top_30_70", "cam_top_50_50"):
        return "fill", cam

    if key == "auto":
        if cam is not None and out_h > out_w:
            return "split_70_30", cam
        has_speaker = any(b[2] >= 0.07 for _t, boxes in samples for b in boxes)
        return ("fill" if has_speaker else "fit"), cam

    if key not in SUPPORTED_LAYOUTS:
        return "fit", cam
    return key, cam


def _has_audio_stream(video_path: Path) -> bool:
    proc = cancel.run_managed([
        "ffprobe", "-v", "error",
        "-select_streams", "a:0",
        "-show_entries", "stream=codec_type",
        "-of", "csv=p=0",
        str(video_path),
    ])
    return bool((proc.stdout or "").strip())


def _escape_filter_path(path: Path) -> str:
    return (
        str(path.resolve())
        .replace("\\", "/")
        .replace(":", "\\:")
        .replace("'", "\\'")
    )


def build_filter_graph(
    layout: str,
    src_w: int,
    src_h: int,
    out_w: int,
    out_h: int,
    *,
    cam_rect: Optional[PixelRect],
    speaker_x: float,
    ass_path: Optional[Path] = None,
    keep_ranges: Optional[Sequence[tuple[float, float]]] = None,
    has_audio: bool = True,
) -> tuple[str, bool]:
    """Build ffmpeg filter_complex string. Returns (filter_graph, uses_audio_trim)."""
    uses_trim = bool(keep_ranges) and has_audio
    in_v = "[vtrim]"
    in_a = "[atrim]"
    stages: list[str] = []

    if keep_ranges:
        expr = trim.ffmpeg_select_expression(keep_ranges)
        stages.append(f"[0:v]select='{expr}',setpts=N/FRAME_RATE/TB{in_v}")
        if has_audio:
            stages.append(f"[0:a]aselect='{expr}',asetpts=N/SR/TB{in_a}")
    else:
        in_v = "[0:v]"

    split_specs = {
        "split_50_50": (0.50, False),
        "split_70_30": (0.70, False),
        "split_30_70": (0.70, True),
        "cam_top_30_70": (0.70, True),
        "cam_top_50_50": (0.50, True),
    }

    if layout in split_specs:
        game_frac, cam_on_top = split_specs[layout]
        game_h = (int(round(out_h * game_frac)) // 2) * 2
        cam_h = out_h - game_h
        if cam_rect is None:
            cam_w = int(round(src_w * 0.28))
            ch = int(round(cam_w * 9 / 16))
            cam_rect = PixelRect(src_w - cam_w, src_h - ch, cam_w, ch).clamped(src_w, src_h)
        game_rect = gameplay_crop_rect(src_w, src_h, cam_rect)
        # Aspect-match inside gameplay and webcam boxes to avoid distortion
        g_fit = _crop_to_aspect_rect(game_rect.w, game_rect.h, out_w, game_h, center_x=0.5)
        g_crop = PixelRect(game_rect.x + g_fit.x, game_rect.y + g_fit.y, g_fit.w, g_fit.h).clamped(src_w, src_h)
        c_fit = _crop_to_aspect_rect(cam_rect.w, cam_rect.h, out_w, cam_h, center_x=0.5)
        c_crop = PixelRect(cam_rect.x + c_fit.x, cam_rect.y + c_fit.y, c_fit.w, c_fit.h).clamped(src_w, src_h)

        stages.append(f"{in_v}split=2[gvsrc][cvsrc]")
        stages.append(
            f"[gvsrc]crop={g_crop.w}:{g_crop.h}:{g_crop.x}:{g_crop.y},"
            f"scale={out_w}:{game_h}:flags=lanczos[gpanel]"
        )
        stages.append(
            f"[cvsrc]crop={c_crop.w}:{c_crop.h}:{c_crop.x}:{c_crop.y},"
            f"scale={out_w}:{cam_h}:flags=lanczos[cpanel]"
        )
        if cam_on_top:
            stages.append("[cpanel][gpanel]vstack=inputs=2[vcomp]")
        else:
            stages.append("[gpanel][cpanel]vstack=inputs=2[vcomp]")
    elif layout == "fit":
        stages.append(f"{in_v}split=2[bgsrc][fgsrc]")
        stages.append(
            f"[bgsrc]scale={out_w}:{out_h}:force_original_aspect_ratio=increase,"
            f"crop={out_w}:{out_h},boxblur=24:2,eq=brightness=-0.12[bg]"
        )
        stages.append(
            f"[fgsrc]scale={out_w}:{out_h}:force_original_aspect_ratio=decrease:flags=lanczos[fg]"
        )
        stages.append("[bg][fg]overlay=(W-w)/2:(H-h)/2[vcomp]")
    else:
        # "fill" or "podcast"
        crop = _crop_to_aspect_rect(src_w, src_h, out_w, out_h, center_x=speaker_x)
        stages.append(
            f"{in_v}crop={crop.w}:{crop.h}:{crop.x}:{crop.y},"
            f"scale={out_w}:{out_h}:flags=lanczos[vcomp]"
        )

    if ass_path is not None:
        esc_ass = _escape_filter_path(ass_path)
        esc_fonts = captions.fonts_dir_escaped()
        stages.append(f"[vcomp]ass='{esc_ass}':fontsdir='{esc_fonts}'[vout]")
    else:
        stages.append("[vcomp]null[vout]")

    return ";".join(stages), uses_trim


def render_clip(
    video_path: Path,
    out_path: Path,
    start: float,
    end: float,
    words: Sequence[TimedWord],
    *,
    aspect: str = "9:16",
    layout: str = "auto",
    style: str = "yellow",
    hook_text: str = "",
    trim_pauses: bool = False,
    highlight_keywords: bool = True,
    use_emoji: bool = False,
) -> dict:
    """Render a vertical/square/landscape clip with reframing and burned-in captions."""
    video_path = video_path.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_w, out_h = ASPECT_SIZES.get(aspect, ASPECT_SIZES["9:16"])
    _dur, src_w, src_h = probe_media(video_path)
    has_audio = _has_audio_stream(video_path)

    samples = detect_faces_in_clip(video_path, start, end)
    resolved_layout, cam_rect = resolve_layout(layout, samples, src_w, src_h, out_w, out_h)
    speaker_x = track_speaker_center_x(samples, sticky=(resolved_layout == "podcast"))

    keep_ranges = trim.plan_trim(video_path, words, start, end) if (trim_pauses and has_audio) else None
    clip_words = [w for w in words if w.end > start and w.start < end]
    if keep_ranges:
        caption_words = trim.remap_transcript(clip_words, start, keep_ranges)
    else:
        caption_words = [
            TimedWord(w.text, round(max(0.0, w.start - start), 3), round(max(0.05, w.end - start), 3))
            for w in clip_words
        ]

    y_override = 0.50 if resolved_layout in ("split_50_50", "cam_top_50_50") else (
        0.70 if resolved_layout == "split_70_30" else (
            0.30 if resolved_layout in ("split_30_70", "cam_top_30_70") else None
        )
    )

    ass_path: Optional[Path] = None
    if caption_words or hook_text.strip():
        ass_path = out_path.with_suffix(".ass")
        script = captions.build_ass_script(
            caption_words,
            out_w,
            out_h,
            style_id=style,
            highlight_keywords=highlight_keywords,
            use_emoji=use_emoji,
            hook_text=hook_text,
            y_override=y_override,
        )
        captions.write_ass_file(script, ass_path)

    fg, uses_trim = build_filter_graph(
        resolved_layout,
        src_w,
        src_h,
        out_w,
        out_h,
        cam_rect=cam_rect,
        speaker_x=speaker_x,
        ass_path=ass_path,
        keep_ranges=keep_ranges,
        has_audio=has_audio,
    )

    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-ss", f"{start:.3f}",
        "-t", f"{max(0.5, end - start):.3f}",
        "-i", str(video_path),
        "-filter_complex", fg,
        "-map", "[vout]",
        "-map", "[atrim]" if uses_trim else "0:a?",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k",
        "-movflags", "+faststart",
        str(out_path),
    ]
    proc = cancel.run_managed(cmd)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg render failed: {(proc.stderr or '').strip()}")

    return {
        "layout_used": resolved_layout,
        "width": out_w,
        "height": out_h,
        "trimmed": bool(keep_ranges),
        "cam_rect": (
            {"x": cam_rect.x, "y": cam_rect.y, "w": cam_rect.w, "h": cam_rect.h}
            if cam_rect else None
        ),
    }
