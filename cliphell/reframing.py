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
    "split_40_60",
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


def estimate_corner_face_box(
    samples: Sequence[tuple[float, Sequence[NormBox]]],
) -> Optional[NormBox]:
    """Find a stationary small face belonging to a webcam overlay at ANY edge or corner.

    Supports all 8 placements (top-left, top-right, bottom-left, bottom-right, mid-left,
    mid-right, top-center, bottom-center). Rejects only true center-screen faces where
    gameplay characters or talking heads sit, and enforces strict stationarity.
    """
    cands: list[tuple[int, NormBox]] = [
        (i, b)
        for i, (_t, boxes) in enumerate(samples)
        for b in boxes
        if b[2] <= 0.22 and not (0.30 <= b[0] <= 0.70 and 0.28 <= b[1] <= 0.72)
    ]
    if not cands:
        return None

    def _near(a: NormBox, b: NormBox, r: float) -> bool:
        return abs(a[0] - b[0]) <= r and abs(a[1] - b[1]) <= r

    def _is_true_corner(b: NormBox) -> bool:
        return (b[0] < 0.36 or b[0] > 0.64) and (b[1] < 0.34 or b[1] > 0.64)

    def _score_anchor(a: NormBox) -> float:
        hits = len({i for i, b in cands if _near(a, b, 0.06)})
        edge_dist_x = min(a[0], 1.0 - a[0])
        edge_dist_y = min(a[1], 1.0 - a[1])
        if _is_true_corner(a):
            pos_bonus = 1.45
        elif a[1] < 0.28 or a[1] > 0.72:
            pos_bonus = 1.15  # top-center / bottom-center webcam
        else:
            pos_bonus = 0.90  # mid-left / mid-right webcam
        proximity = max(0.2, 1.0 - 0.5 * (edge_dist_x + edge_dist_y))
        return hits * pos_bonus * proximity

    # Evaluate true corner candidates first whenever enough exist
    true_corner_cands = [item for item in cands if _is_true_corner(item[1])]
    pool = true_corner_cands if len({i for i, _b in true_corner_cands}) >= max(3, int(len(samples) * 0.25)) else cands

    anchor = max((b for _i, b in pool), key=_score_anchor)
    spot: dict[int, NormBox] = {}
    for i, b in cands:
        if _near(anchor, b, 0.08) and i not in spot:
            spot[i] = b
    seen = list(spot.values())
    if len(seen) < max(3, int(len(samples) * 0.25)):
        return None
    if statistics.pstdev([b[0] for b in seen]) > 0.06 or statistics.pstdev([b[1] for b in seen]) > 0.06:
        return None
    return (
        float(statistics.median(b[0] for b in seen)),
        float(statistics.median(b[1] for b in seen)),
        float(statistics.median(b[2] for b in seen)),
        float(statistics.median(b[3] for b in seen)),
    )


def estimate_corner_webcam(
    samples: Sequence[tuple[float, Sequence[NormBox]]],
    src_w: int,
    src_h: int,
) -> Optional[PixelRect]:
    """Identify a persistent corner streamer webcam box strictly from a stationary off-center face.

    Fails closed (returns None) whenever no stationary face passes stability checks,
    preventing false-positive splits on talking-head or moving gameplay scenes.
    """
    stable_face = estimate_corner_face_box(samples)
    if stable_face is None:
        return None

    anchor = stable_face
    on_left = anchor[0] <= 0.30
    on_right = anchor[0] >= 0.70
    on_bottom = anchor[1] >= 0.72
    on_top = anchor[1] <= 0.28
    near_faces = [
        bx
        for _t, boxes in samples
        for bx in boxes
        if bx[2] <= 0.22
        and abs(bx[0] - anchor[0]) <= 0.14
        and abs(bx[1] - anchor[1]) <= 0.14
    ] or [anchor]

    med_w = statistics.median(b[2] for b in near_faces)
    med_x = anchor[0]
    med_y = anchor[1]
    min_cx = min(b[0] - b[2] for b in near_faces)
    max_cx = max(b[0] + b[2] for b in near_faces)
    span_w = max(0.24, min(0.42, max((max_cx - min_cx) + med_w * 1.4, med_w * 3.1)))

    cam_w = int(round(span_w * src_w))
    cam_h = int(round(cam_w * 9 / 16))
    if on_left:
        cam_x = 0
    elif on_right:
        cam_x = src_w - cam_w
    else:
        # Top-center / bottom-center webcam: center horizontally on the face
        cam_x = max(0, min(src_w - cam_w, int(round(med_x * src_w - cam_w / 2.0))))
    if on_bottom:
        cam_y = max(0, src_h - cam_h)
    elif on_top:
        cam_y = max(0, int(round(med_y * src_h - cam_h * 0.42)))
    else:
        # Mid-edge webcam (e.g. left-middle / right-middle PiP overlay): center vertically on the face
        cam_y = max(0, min(src_h - cam_h, int(round(med_y * src_h - cam_h * 0.45))))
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


def centered_gameplay_crop(
    src_w: int,
    src_h: int,
    out_w: int,
    out_h: int,
    cam_rect: Optional[PixelRect],
    *,
    pad: int = 6,
) -> PixelRect:
    """Keep the gameplay crop centered on the FULL source frame (hero in center!),
    nudging strictly clear of the webcam box only when they actually overlap."""
    fit = _crop_to_aspect_rect(src_w, src_h, out_w, out_h, center_x=0.5, center_y=0.5, y_bias=0.5)
    gx, gy, gw, gh = fit.x, fit.y, fit.w, fit.h
    if cam_rect is not None and src_w / max(1, src_h) >= out_w / max(1, out_h):
        cam_cx = cam_rect.x + cam_rect.w / 2.0
        cam_cy = cam_rect.y + cam_rect.h / 2.0
        is_center_h = (0.35 * src_w) <= cam_cx <= (0.65 * src_w)
        if is_center_h:
            # Top-center / bottom-center webcam: trim vertically so gameplay stays centered horizontally
            if cam_cy < src_h / 2.0:
                safe_top = min(src_h - 2, cam_rect.y + cam_rect.h + pad)
                avail_h = src_h - safe_top
                if avail_h >= src_h * 0.50:
                    sub = _crop_to_aspect_rect(src_w, avail_h, out_w, out_h, center_x=0.5, center_y=0.5, y_bias=0.5)
                    return PixelRect(sub.x, safe_top + sub.y, sub.w, sub.h).clamped(src_w, src_h)
            else:
                safe_bot = max(2, cam_rect.y - pad)
                if safe_bot >= src_h * 0.50:
                    sub = _crop_to_aspect_rect(src_w, safe_bot, out_w, out_h, center_x=0.5, center_y=0.5, y_bias=0.5)
                    return PixelRect(sub.x, sub.y, sub.w, sub.h).clamped(src_w, src_h)
        else:
            cam_left = max(0, cam_rect.x - pad)
            cam_right = min(src_w, cam_rect.x + cam_rect.w + pad)
            cam_on_right = cam_cx >= (src_w / 2.0)
            if cam_on_right and (gx + gw) > cam_left:
                gx = max(0, cam_left - gw)
            elif (not cam_on_right) and gx < cam_right:
                gx = min(src_w - gw, cam_right)
    return PixelRect(gx, gy, gw, gh).clamped(src_w, src_h)


def track_speaker_center_x(
    samples: Sequence[tuple[float, Sequence[NormBox]]],
    sticky: bool = False,
) -> float:
    """Compute smoothed horizontal speaker anchor (0..1), ignoring wide-shot faces (<7%).

    Conservative sticky logic matches Vancroft: only switches away from the tracked
    face when another face is >= 1.5x larger in area.
    """
    anchors: list[float] = []
    prev_x: Optional[float] = None
    prev_area: float = 0.0
    for _t, boxes in samples:
        close = [b for b in boxes if b[2] >= 0.07]
        if not close:
            continue
        biggest = max(close, key=lambda b: b[2] * b[3])
        chosen = biggest
        if sticky and prev_x is not None:
            same = [b for b in close if abs(b[0] - prev_x) <= 0.10]
            if same:
                cur = max(same, key=lambda b: b[2] * b[3])
                if (biggest[2] * biggest[3]) < 1.5 * (cur[2] * cur[3]):
                    chosen = cur
        prev_x = chosen[0]
        prev_area = chosen[2] * chosen[3]
        anchors.append(chosen[0])
    if not anchors:
        return 0.5
    return max(0.0, min(1.0, float(statistics.median(anchors))))


def build_camera_path(
    samples: Sequence[tuple[float, Sequence[NormBox]]],
    *,
    deadzone: float = 0.09,
    sticky: bool = False,
    max_keyframes: int = 12,
) -> Optional[list[tuple[float, float]]]:
    """Produce smoothed (time_sec, center_x) panning keyframes, or None if faces are rare/steady."""
    raw: list[tuple[float, float]] = []
    prev_x: Optional[float] = None
    for t, boxes in samples:
        close = [b for b in boxes if b[2] >= 0.07]
        if not close:
            continue
        biggest = max(close, key=lambda b: b[2] * b[3])
        chosen = biggest
        if sticky and prev_x is not None:
            same = [b for b in close if abs(b[0] - prev_x) <= 0.10]
            if same:
                cur = max(same, key=lambda b: b[2] * b[3])
                if (biggest[2] * biggest[3]) < 1.5 * (cur[2] * cur[3]):
                    chosen = cur
        prev_x = chosen[0]
        raw.append((round(float(t), 3), max(0.0, min(1.0, float(chosen[0])))))

    if len(raw) < 2:
        return None

    # Only move when the face has clearly left the deadzone for 3 consecutive samples (~1s)
    cam = statistics.median(x for _t, x in raw[: max(2, len(raw) // 10)])
    keys: list[tuple[float, float]] = [(0.0, float(cam))]
    pending: list[float] = []
    for t, x in raw:
        if abs(x - cam) > deadzone:
            pending.append(x)
            if len(pending) >= 3:
                cam = statistics.median(pending)
                keys.append((max(0.0, round(t - 0.6, 3)), float(cam)))
                pending = []
        else:
            pending = []

    if len(keys) < 2:
        return None

    if len(keys) > max_keyframes:
        step = (len(keys) - 1) / (max_keyframes - 1)
        keys = [keys[round(i * step)] for i in range(max_keyframes)]

    fxs = [x for _t, x in keys]
    if (max(fxs) - min(fxs)) < deadzone:
        return None
    return keys


def crop_x_expression(
    path: Sequence[tuple[float, float]],
    src_w: int,
    crop_w: int,
) -> str:
    """Build a piecewise-linear ffmpeg crop x-expression clamped to [0, src_w - crop_w]."""
    max_x = max(0, src_w - crop_w)

    def _px(cx: float) -> float:
        return max(0.0, min(float(max_x), cx * src_w - crop_w / 2.0))

    if len(path) < 2 or max_x == 0:
        return str(int(round(_px(path[0][1] if path else 0.5))))

    expr = f"{_px(path[-1][1]):.1f}"
    for i in range(len(path) - 2, -1, -1):
        t0, cx0 = path[i]
        t1, cx1 = path[i + 1]
        x0, x1 = _px(cx0), _px(cx1)
        dt = max(0.001, t1 - t0)
        slope = (x1 - x0) / dt
        seg = f"({x0:.1f}+({slope:.2f})*(t-{t0:.3f}))" if abs(x1 - x0) >= 0.5 else f"{x0:.1f}"
        expr = f"if(lt(t,{t1:.3f}),{seg},{expr})"
    return f"clip({expr},0,{max_x})"


def _crop_to_aspect_rect(
    src_w: int,
    src_h: int,
    target_w: int,
    target_h: int,
    center_x: float = 0.5,
    center_y: float = 0.5,
    y_bias: float = 0.5,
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
    y = int(round(center_y * src_h - crop_h * y_bias))
    return PixelRect(x, y, crop_w, crop_h).clamped(src_w, src_h)


def _face_zoom_crop(
    face: NormBox,
    src_w: int,
    src_h: int,
    out_w: int,
    out_h: int,
    *,
    height_mult: float = 2.6,
    y_bias: float = 0.40,
    bounds: Optional[PixelRect] = None,
) -> PixelRect:
    """Close-up panel crop framed around a detected face (eyes on upper third)."""
    bx0, by0, bw, bh = (bounds.x, bounds.y, bounds.w, bounds.h) if bounds else (0, 0, src_w, src_h)
    cx, cy, _fw, fh = face
    ch = min(float(bh), max(float(fh * src_h * height_mult), bh * 0.45))
    cw = ch * out_w / max(1, out_h)
    if cw > bw:
        cw = float(bw)
        ch = cw * out_h / max(1, out_w)
    if bounds is not None:
        # Inside a known PiP box, keep horizontal center balanced on the whole PiP overlay
        x = bx0 + max(0.0, (bw - cw) / 2.0)
    else:
        x = cx * src_w - cw / 2.0
    y = cy * src_h - ch * y_bias
    x = max(float(bx0), min(float(bx0 + bw) - cw, x))
    y = max(float(by0), min(float(by0 + bh) - ch, y))
    return PixelRect(int(round(x)), int(round(y)), int(round(cw)), int(round(ch))).clamped(src_w, src_h)


def detect_pip_rectangle(
    video_path: Path,
    start: float,
    end: float,
    src_w: int,
    src_h: int,
    cam_hint: Optional[PixelRect] = None,
    face_box: Optional[NormBox] = None,
) -> Optional[PixelRect]:
    """Detect the persistent rectangular corner PiP overlay around a known face using edge-jump analysis.

    Replaces noisy Canny edge accumulation with a median temporal frame via a single ffmpeg pipe
    and sharp horizontal/vertical step-edge coverage checks (>4.0 luma jump, >=55% border coverage).
    """
    if not video_path.is_file():
        return cam_hint
    if face_box is not None:
        fx, fy, _fw, _fh = face_box
    elif cam_hint is not None:
        fx = (cam_hint.x + cam_hint.w / 2.0) / max(1, src_w)
        fy = (cam_hint.y + cam_hint.h / 2.0) / max(1, src_h)
    else:
        return cam_hint

    w_px, h_px = 480, 270
    span = max(2.0, min(15.0, end - start))
    proc = cancel.track_popen(
        [
            "ffmpeg", "-loglevel", "error",
            "-ss", f"{start:.3f}",
            "-t", f"{span:.3f}",
            "-i", str(video_path.resolve()),
            "-an", "-vf", f"fps=1,scale={w_px}:{h_px}",
            "-f", "rawvideo", "-pix_fmt", "gray", "-",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    frames: list[np.ndarray] = []
    fb = w_px * h_px
    try:
        assert proc.stdout is not None
        while len(frames) < 15:
            cancel.raise_if_cancelled()
            buf = proc.stdout.read(fb)
            if len(buf) < fb:
                break
            frames.append(np.frombuffer(buf, dtype=np.uint8).reshape(h_px, w_px))
    finally:
        cancel.untrack_popen(proc)
        if proc.stdout:
            proc.stdout.close()
        proc.wait()
    cancel.raise_if_cancelled()
    if len(frames) < 3:
        return cam_hint

    med = np.median(np.stack(frames, axis=0), axis=0)
    fx_px = min(max(4, int(fx * w_px)), w_px - 5)
    fy_px = min(max(4, int(fy * h_px)), h_px - 5)

    # Search all 4 directions around (fx_px, fy_px) so ANY webcam placement works:
    # corner (flush or inset), mid-left/mid-right (flush or inset), top-center/bottom-center.
    top_lo = max(2, fy_px - int(0.45 * h_px))
    top_hi = max(top_lo + 1, fy_px - 4)
    bot_lo = min(h_px - 3, fy_px + 4)
    bot_hi = min(h_px - 2, fy_px + int(0.45 * h_px))
    left_lo = max(2, fx_px - int(0.45 * w_px))
    left_hi = max(left_lo + 1, fx_px - 4)
    right_lo = min(w_px - 3, fx_px + 4)
    right_hi = min(w_px - 2, fx_px + int(0.45 * w_px))

    def _strongest_h_edge(y0: int, y1: int, ca: int, cb: int) -> tuple[int, float]:
        if y1 - y0 < 4 or cb - ca < 10:
            return y0, 0.0
        diff = (np.abs(med[y0:y1, ca:cb] - med[y0 - 1 : y1 - 1, ca:cb]) > 4.0).mean(axis=1)
        idx = int(np.argmax(diff))
        return idx + y0, float(diff[idx])

    def _strongest_v_edge(x0: int, x1: int, ra: int, rb: int) -> tuple[int, float]:
        if x1 - x0 < 4 or rb - ra < 10:
            return x0, 0.0
        diff = (np.abs(med[ra:rb, x0:x1] - med[ra:rb, x0 - 1 : x1 - 1]) > 4.0).mean(axis=0)
        idx = int(np.argmax(diff))
        return idx + x0, float(diff[idx])

    # Initial horizontal span around face for finding top/bottom edges
    col_a = max(2, fx_px - int(0.14 * w_px)) if fx >= 0.30 else 2
    col_b = min(w_px - 2, fx_px + int(0.14 * w_px)) if fx <= 0.70 else w_px - 2
    if fx > 0.70:
        col_a = fx_px
    elif fx < 0.30:
        col_b = fx_px

    cand_top, top_cov = _strongest_h_edge(top_lo, top_hi, col_a, col_b)
    cand_bot, bot_cov = _strongest_h_edge(bot_lo, bot_hi, col_a, col_b)

    if top_cov >= 0.55 and bot_cov >= 0.55:
        ry0_px, ry1_px = cand_top, cand_bot
    elif fy >= 0.5 and top_cov >= 0.55:
        ry0_px, ry1_px = cand_top, h_px
    elif fy < 0.5 and bot_cov >= 0.55:
        ry0_px, ry1_px = 0, cand_bot
    else:
        return cam_hint

    if (ry1_px - ry0_px) < int(0.14 * h_px):
        return cam_hint

    row_a = max(2, ry0_px + 2)
    row_b = min(h_px - 2, ry1_px - 2)
    cand_left, left_cov = _strongest_v_edge(left_lo, left_hi, row_a, row_b)
    cand_right, right_cov = _strongest_v_edge(right_lo, right_hi, row_a, row_b)

    if left_cov >= 0.55 and right_cov >= 0.55:
        rx0_px, rx1_px = cand_left, cand_right
    elif fx >= 0.5 and left_cov >= 0.55:
        rx0_px, rx1_px = cand_left, w_px
    elif fx < 0.5 and right_cov >= 0.55:
        rx0_px, rx1_px = 0, cand_right
    else:
        return cam_hint

    if (rx1_px - rx0_px) < int(0.12 * w_px):
        return cam_hint

    # Re-verify inner horizontal edges around the detected border (never jump into the streamer's face)
    col_a2 = max(2, rx0_px + 2)
    col_b2 = min(w_px - 2, rx1_px - 2)
    if ry0_px > 0:
        t_lo, t_hi = max(top_lo, ry0_px - 2), min(top_hi, ry0_px + 3)
        if t_hi > t_lo:
            ry0_px, t_cov2 = _strongest_h_edge(t_lo, t_hi, col_a2, col_b2)
        else:
            t_cov2 = top_cov
        if t_cov2 < 0.38:
            return cam_hint
    if ry1_px < h_px:
        b_lo, b_hi = max(bot_lo, ry1_px - 2), min(bot_hi, ry1_px + 3)
        if b_hi > b_lo:
            ry1_px, b_cov2 = _strongest_h_edge(b_lo, b_hi, col_a2, col_b2)
        else:
            b_cov2 = bot_cov
        if b_cov2 < 0.38:
            return cam_hint

    rx0, rx1 = rx0_px / w_px, rx1_px / w_px
    ry0, ry1 = ry0_px / h_px, ry1_px / h_px
    if not (
        0.12 <= (rx1 - rx0) <= 0.50
        and 0.14 <= (ry1 - ry0) <= 0.55
        and rx0 <= fx <= rx1
        and ry0 <= fy <= ry1
    ):
        return cam_hint

    x_px = int(round(rx0 * src_w))
    y_px = int(round(ry0 * src_h))
    w_out = int(round((rx1 - rx0) * src_w))
    h_out = int(round((ry1 - ry0) * src_h))
    return PixelRect(x_px, y_px, w_out, h_out).clamped(src_w, src_h)


def split_would_overlap_cam(
    src_w: int,
    src_h: int,
    out_w: int,
    game_h: int,
    cam_rect: PixelRect,
    cam_face: Optional[NormBox] = None,
) -> bool:
    """True when the gameplay crop cannot exclude the detected webcam/face (2D overlap check)."""
    g_crop = centered_gameplay_crop(src_w, src_h, out_w, game_h, cam_rect, pad=4)

    def _overlaps(ax0: float, ay0: float, ax1: float, ay1: float) -> bool:
        return (
            g_crop.x < ax1
            and (g_crop.x + g_crop.w) > ax0
            and g_crop.y < ay1
            and (g_crop.y + g_crop.h) > ay0
        )

    if cam_face is not None:
        fx0 = (cam_face[0] - cam_face[2] / 2.0) * src_w
        fx1 = (cam_face[0] + cam_face[2] / 2.0) * src_w
        fy0 = (cam_face[1] - cam_face[3] / 2.0) * src_h
        fy1 = (cam_face[1] + cam_face[3] / 2.0) * src_h
        if _overlaps(fx0, fy0, fx1, fy1):
            return True
    return _overlaps(cam_rect.x, cam_rect.y, cam_rect.x + cam_rect.w, cam_rect.y + cam_rect.h)


def detect_podcast_boxes(
    samples: Sequence[tuple[float, Sequence[NormBox]]],
) -> Optional[tuple[NormBox, NormBox]]:
    """Return steady median (left_box, right_box) for two seated side-by-side speakers."""
    left_b: list[NormBox] = []
    right_b: list[NormBox] = []
    for _t, boxes in samples:
        big = [b for b in boxes if b[2] >= 0.06]
        lb = [b for b in big if b[0] < 0.5]
        rb = [b for b in big if b[0] >= 0.5]
        if lb and rb:
            left_b.append(max(lb, key=lambda b: b[2] * b[3]))
            right_b.append(max(rb, key=lambda b: b[2] * b[3]))
    if len(left_b) < max(2, int(len(samples) * 0.25)):
        return None
    for side in (left_b, right_b):
        if len(side) >= 3 and statistics.pstdev([b[0] for b in side]) > 0.08:
            return None
    a: NormBox = tuple(float(statistics.median(b[k] for b in left_b)) for k in range(4))  # type: ignore[assignment]
    b: NormBox = tuple(float(statistics.median(b[k] for b in right_b)) for k in range(4))  # type: ignore[assignment]
    if b[0] - a[0] < 0.24:
        return None
    return a, b


def detect_podcast_speakers(
    samples: Sequence[tuple[float, Sequence[NormBox]]],
) -> Optional[tuple[float, float]]:
    """Return (left_center_x, right_center_x) when two distinct speakers coexist."""
    boxes = detect_podcast_boxes(samples)
    if boxes is not None:
        return (max(0.10, min(0.45, boxes[0][0])), max(0.55, min(0.90, boxes[1][0])))
    left_xs: list[float] = []
    right_xs: list[float] = []
    for _t, s_boxes in samples:
        close = sorted([b for b in s_boxes if b[2] >= 0.06], key=lambda b: b[0])
        if len(close) >= 2:
            a, b = close[0], close[-1]
            if (b[0] - a[0]) >= 0.24:
                left_xs.append(a[0])
                right_xs.append(b[0])
    if len(left_xs) < max(2, int(len(samples) * 0.15)):
        return None
    return (
        max(0.10, min(0.45, float(statistics.median(left_xs)))),
        max(0.55, min(0.90, float(statistics.median(right_xs)))),
    )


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
        "streamer_40_60": "split_40_60",
        "fill_speaker": "fill",
        "split": "split_50_50",
    }
    key = aliases.get(key, key)
    cam = estimate_corner_webcam(samples, src_w, src_h)

    if out_w >= out_h and key in (
        "split_50_50", "split_70_30", "split_30_70", "split_40_60",
        "cam_top_30_70", "cam_top_50_50",
    ):
        return "fill", cam

    if key == "auto":
        if cam is not None and out_h > out_w:
            game_h = (int(round(out_h * 0.70)) // 2) * 2
            if not split_would_overlap_cam(src_w, src_h, out_w, game_h, cam, estimate_corner_face_box(samples)):
                return "split_70_30", cam
        if detect_podcast_speakers(samples) is not None and out_h > out_w:
            return "podcast", cam
        close_frames = sum(1 for _t, boxes in samples if any(b[2] >= 0.07 for b in boxes))
        min_needed = max(3, int(len(samples) * 0.5)) if len(samples) >= 3 else max(1, len(samples))
        has_steady_speaker = bool(samples) and close_frames >= min_needed
        return ("fill" if has_steady_speaker else "fit"), cam

    if key not in SUPPORTED_LAYOUTS:
        return "fit", cam
    return key, cam


def _count_audio_streams(video_path: Path) -> int:
    proc = cancel.run_managed([
        "ffprobe", "-v", "error",
        "-select_streams", "a",
        "-show_entries", "stream=index",
        "-of", "csv=p=0",
        str(video_path),
    ])
    lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
    return len(lines)


def _has_audio_stream(video_path: Path) -> bool:
    return _count_audio_streams(video_path) > 0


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
    cam_face: Optional[NormBox] = None,
    speaker_x: float,
    camera_path: Optional[Sequence[tuple[float, float]]] = None,
    podcast_pair: Optional[tuple[float, float]] = None,
    podcast_boxes: Optional[tuple[NormBox, NormBox]] = None,
    ass_path: Optional[Path] = None,
    keep_ranges: Optional[Sequence[tuple[float, float]]] = None,
    has_audio: bool = True,
    audio_streams: Optional[int] = None,
) -> tuple[str, bool]:
    """Build ffmpeg filter_complex string. Returns (filter_graph, uses_audio_trim)."""
    n_audio = max(0, int(audio_streams)) if audio_streams is not None else (1 if has_audio else 0)
    uses_trim = bool(keep_ranges) and n_audio > 0
    in_v = "[vtrim]"
    stages: list[str] = []

    if keep_ranges:
        expr = trim.ffmpeg_select_expression(keep_ranges)
        stages.append(f"[0:v]fps=30,select='{expr}',setpts=N/30/TB{in_v}")
        if n_audio == 1:
            stages.append(f"[0:a:0]aselect='{expr}',asetpts=N/SR/TB[atrim]")
        else:
            for ai in range(n_audio):
                stages.append(f"[0:a:{ai}]aselect='{expr}',asetpts=N/SR/TB[atrim{ai}]")
    else:
        in_v = "[0:v]"

    split_specs = {
        "split_50_50": (0.50, False),
        "split_70_30": (0.70, False),
        "split_30_70": (0.70, True),
        "split_40_60": (0.60, True),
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
        # Center gameplay on the FULL source frame (hero dead-center!), nudging only to clear the webcam
        g_crop = centered_gameplay_crop(src_w, src_h, out_w, game_h, cam_rect, pad=4)
        # Face-centered webcam crop (upper-third eyes + shoulders inside detected webcam box)
        if cam_face is not None:
            c_crop = _face_zoom_crop(cam_face, src_w, src_h, out_w, cam_h, height_mult=2.2, y_bias=0.45, bounds=cam_rect)
        elif cam_rect.y + cam_rect.h >= src_h - 4:
            # Bottom-edge webcam with no face hit: trim empty ceiling above, keep faces & chins inside
            c_fit = _crop_to_aspect_rect(cam_rect.w, cam_rect.h, out_w, cam_h, center_x=0.5, center_y=1.0, y_bias=1.0)
            c_crop = PixelRect(cam_rect.x + c_fit.x, cam_rect.y + c_fit.y, c_fit.w, c_fit.h).clamped(src_w, src_h)
        else:
            c_fit = _crop_to_aspect_rect(cam_rect.w, cam_rect.h, out_w, cam_h, center_x=0.5, center_y=0.5, y_bias=0.5)
            c_crop = PixelRect(cam_rect.x + c_fit.x, cam_rect.y + c_fit.y, c_fit.w, c_fit.h).clamped(src_w, src_h)

        stages.append(f"{in_v}split=2[gvsrc][cvsrc]")
        stages.append(
            f"[gvsrc]crop={g_crop.w}:{g_crop.h}:{g_crop.x}:{g_crop.y},"
            f"scale={out_w}:{game_h}:flags=lanczos,setsar=1[gpanel]"
        )
        stages.append(
            f"[cvsrc]crop={c_crop.w}:{c_crop.h}:{c_crop.x}:{c_crop.y},"
            f"scale={out_w}:{cam_h}:flags=lanczos,setsar=1[cpanel]"
        )
        if cam_on_top:
            stages.append("[cpanel][gpanel]vstack=inputs=2[vcomp]")
        else:
            stages.append("[gpanel][cpanel]vstack=inputs=2[vcomp]")
    elif layout == "podcast" and (podcast_boxes is not None or podcast_pair is not None) and out_h > out_w:
        half_h = (out_h // 2) // 2 * 2
        bot_h = out_h - half_h
        if podcast_boxes is not None:
            l_crop = _face_zoom_crop(podcast_boxes[0], src_w, src_h, out_w, half_h, height_mult=2.6, y_bias=0.40)
            r_crop = _face_zoom_crop(podcast_boxes[1], src_w, src_h, out_w, bot_h, height_mult=2.6, y_bias=0.40)
        else:
            assert podcast_pair is not None
            left_x, right_x = podcast_pair
            l_crop = _crop_to_aspect_rect(src_w, src_h, out_w, half_h, center_x=left_x)
            r_crop = _crop_to_aspect_rect(src_w, src_h, out_w, bot_h, center_x=right_x)
        stages.append(f"{in_v}split=2[psrc1][psrc2]")
        stages.append(
            f"[psrc1]crop={l_crop.w}:{l_crop.h}:{l_crop.x}:{l_crop.y},"
            f"scale={out_w}:{half_h}:flags=lanczos,setsar=1[ppanel1]"
        )
        stages.append(
            f"[psrc2]crop={r_crop.w}:{r_crop.h}:{r_crop.x}:{r_crop.y},"
            f"scale={out_w}:{bot_h}:flags=lanczos,setsar=1[ppanel2]"
        )
        stages.append("[ppanel1][ppanel2]vstack=inputs=2[vcomp]")
    elif layout == "source":
        stages.append(
            f"{in_v}scale={out_w}:{out_h}:force_original_aspect_ratio=increase:flags=lanczos,"
            f"crop={out_w}:{out_h},setsar=1[vcomp]"
        )
    elif layout == "fit":
        stages.append(f"{in_v}split=2[bgsrc][fgsrc]")
        stages.append(
            f"[bgsrc]scale={out_w}:{out_h}:force_original_aspect_ratio=increase,"
            f"crop={out_w}:{out_h},boxblur=24:4,eq=brightness=-0.12[bg]"
        )
        stages.append(
            f"[fgsrc]scale={out_w}:{out_h}:force_original_aspect_ratio=decrease:flags=lanczos[fg]"
        )
        stages.append("[bg][fg]overlay=(W-w)/2:(H-h)/2,setsar=1[vcomp]")
    else:
        # "fill" or single-speaker "podcast" (with dynamic panning when camera_path is present)
        crop = _crop_to_aspect_rect(src_w, src_h, out_w, out_h, center_x=speaker_x)
        if camera_path and src_w > crop.w:
            x_expr = crop_x_expression(camera_path, src_w, crop.w)
            stages.append(
                f"{in_v}crop={crop.w}:{crop.h}:x='{x_expr}':y={crop.y},"
                f"scale={out_w}:{out_h}:flags=lanczos,setsar=1[vcomp]"
            )
        else:
            stages.append(
                f"{in_v}crop={crop.w}:{crop.h}:{crop.x}:{crop.y},"
                f"scale={out_w}:{out_h}:flags=lanczos,setsar=1[vcomp]"
            )

    if ass_path is not None:
        if ass_path.is_absolute() or len(ass_path.parts) != 1:
            raise ValueError(f"ASS subtitle path must be a bare filename relative to cwd, got: {ass_path}")
        stages.append(f"[vcomp]ass={ass_path.name}:fontsdir=fonts[vout]")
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
    normalize_audio: bool = True,
) -> dict:
    """Render a vertical/square/landscape clip with reframing and burned-in captions."""
    video_path = video_path.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_w, out_h = ASPECT_SIZES.get(aspect, ASPECT_SIZES["9:16"])
    _dur, src_w, src_h = probe_media(video_path)
    audio_streams = _count_audio_streams(video_path)
    has_audio = audio_streams > 0

    src_r = src_w / max(1, src_h)
    out_r = out_w / max(1, out_h)
    already_matches = (src_r <= 0.6) if out_r < 0.6 else (abs(src_r / out_r - 1.0) <= 0.07)

    if already_matches:
        samples = []
        resolved_layout, cam_rect, cam_face = "source", None, None
    elif src_r < out_r:
        samples = []
        resolved_layout, cam_rect, cam_face = "fit", None, None
    else:
        samples = detect_faces_in_clip(video_path, start, end)
        resolved_layout, cam_rect = resolve_layout(layout, samples, src_w, src_h, out_w, out_h)
        cam_face = estimate_corner_face_box(samples)

    is_split = resolved_layout in ("split_50_50", "split_70_30", "split_30_70", "split_40_60", "cam_top_30_70", "cam_top_50_50")
    if is_split:
        if cam_rect is not None:
            refined = detect_pip_rectangle(
                video_path, start, end, src_w, src_h, cam_hint=cam_rect, face_box=cam_face
            )
            if refined is not None:
                cam_rect = refined
            game_frac = {
                "split_50_50": 0.50,
                "split_70_30": 0.70,
                "split_30_70": 0.70,
                "split_40_60": 0.60,
                "cam_top_30_70": 0.70,
                "cam_top_50_50": 0.50,
            }[resolved_layout]
            game_h = (int(round(out_h * game_frac)) // 2) * 2
            if split_would_overlap_cam(src_w, src_h, out_w, game_h, cam_rect, cam_face):
                # Fail closed instead of rendering double faces or overlapping panels
                close_frames = sum(1 for _t, boxes in samples if any(b[2] >= 0.07 for b in boxes))
                resolved_layout = "fill" if close_frames >= max(3, int(len(samples) * 0.5)) else "fit"
                cam_rect, cam_face, is_split = None, None, False
        else:
            # Fail closed when no stationary corner webcam was found
            close_frames = sum(1 for _t, boxes in samples if any(b[2] >= 0.07 for b in boxes))
            resolved_layout = "fill" if close_frames >= max(3, int(len(samples) * 0.5)) else "fit"
            cam_face, is_split = None, False

        # If two streamers sit side-by-side inside the webcam box, keep the full box instead of zooming onto one face
        if is_split and cam_rect is not None and cam_face is not None:
            dual_frames = 0
            for _t, boxes in samples:
                in_cam = [
                    b for b in boxes
                    if cam_rect.x <= b[0] * src_w <= cam_rect.x + cam_rect.w
                    and cam_rect.y <= b[1] * src_h <= cam_rect.y + cam_rect.h
                    and b[2] <= 0.22
                ]
                if len(in_cam) >= 2:
                    xs = [b[0] for b in in_cam]
                    if max(xs) - min(xs) >= 0.05:
                        dual_frames += 1
            if dual_frames >= max(2, int(len(samples) * 0.2)):
                cam_face = None
    podcast_boxes = detect_podcast_boxes(samples) if resolved_layout == "podcast" else None
    podcast_pair = (
        (podcast_boxes[0][0], podcast_boxes[1][0])
        if podcast_boxes is not None
        else (detect_podcast_speakers(samples) if resolved_layout == "podcast" else None)
    )
    speaker_x = track_speaker_center_x(samples, sticky=(resolved_layout == "podcast"))
    pan_path = (
        build_camera_path(samples, sticky=(resolved_layout == "podcast"))
        if resolved_layout in ("fill", "podcast") and podcast_pair is None
        else None
    )

    keep_ranges = trim.plan_trim(video_path, words, start, end) if (trim_pauses and has_audio) else None
    clip_words = [w for w in words if w.end > start and w.start < end]
    if keep_ranges:
        caption_words = trim.remap_transcript(clip_words, start, keep_ranges)
    else:
        caption_words = [
            TimedWord(w.text, round(max(0.0, w.start - start), 3), round(max(0.05, w.end - start), 3))
            for w in clip_words
        ]

    # Position hook on the top-cam seam and captions cleanly away so they never overlap
    hook_top: Optional[int] = None
    if resolved_layout == "split_40_60":
        hook_top = int(round(out_h * 0.40))
    elif resolved_layout in ("split_30_70", "cam_top_30_70"):
        hook_top = int(round(out_h * 0.30))
    elif resolved_layout == "cam_top_50_50" or (resolved_layout == "podcast" and podcast_pair is not None):
        hook_top = out_h // 2

    y_override = (
        0.50 if resolved_layout == "split_50_50"
        else 0.70 if resolved_layout == "split_70_30"
        else 0.76 if hook_top is not None  # keep captions clear of the seam hook pill
        else None
    )

    ass_path: Optional[Path] = None
    local_fonts_dir: Optional[Path] = None
    created_fonts_dir = False
    if caption_words or hook_text.strip():
        import shutil
        from . import config, setup_check

        ff_status = setup_check.check_ffmpeg()
        if not ff_status.get("ok"):
            raise RuntimeError(ff_status.get("detail") or "ffmpeg lacks libass support for burned-in captions.")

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
            hook_top=hook_top,
        )
        captions.write_ass_file(script, ass_path)

        # Stage bundled fonts next to the .ass file so ffmpeg uses bare `fontsdir=fonts`
        # (never breaks on Windows drive colons or apostrophes in usernames).
        local_fonts_dir = out_path.parent / "fonts"
        if not local_fonts_dir.exists():
            local_fonts_dir.mkdir(parents=True, exist_ok=True)
            created_fonts_dir = True
        style_meta = captions.CAPTION_STYLES.get(style, captions.CAPTION_STYLES["yellow"])
        font_file = style_meta.get("font_file")
        if font_file:
            src_font = config.FONTS_DIR / str(font_file)
            if src_font.is_file():
                dst_font = local_fonts_dir / str(font_file)
                if not dst_font.exists():
                    shutil.copyfile(src_font, dst_font)

    fg, uses_trim = build_filter_graph(
        resolved_layout,
        src_w,
        src_h,
        out_w,
        out_h,
        cam_rect=cam_rect,
        cam_face=cam_face,
        speaker_x=speaker_x,
        camera_path=pan_path,
        podcast_pair=podcast_pair,
        podcast_boxes=podcast_boxes,
        ass_path=Path(ass_path.name) if ass_path is not None else None,
        keep_ranges=keep_ranges,
        has_audio=has_audio,
        audio_streams=audio_streams,
    )

    map_args: list[str] = ["-map", "[vout]"]
    if uses_trim:
        if audio_streams == 1:
            if normalize_audio:
                fg = fg.replace("[atrim]", "[atrimraw]") + ";[atrimraw]loudnorm=I=-14:TP=-1.5:LRA=11[atrim]"
            map_args.extend(["-map", "[atrim]"])
        else:
            for ai in range(audio_streams):
                lbl = f"[atrim{ai}]"
                if normalize_audio:
                    raw_lbl = f"[atrimraw{ai}]"
                    fg = fg.replace(lbl, raw_lbl) + f";{raw_lbl}loudnorm=I=-14:TP=-1.5:LRA=11{lbl}"
                map_args.extend(["-map", lbl])
    elif audio_streams > 0:
        for ai in range(audio_streams):
            if normalize_audio:
                lbl = f"[anorm{ai}]"
                fg = fg + f";[0:a:{ai}]loudnorm=I=-14:TP=-1.5:LRA=11{lbl}"
                map_args.extend(["-map", lbl])
            else:
                map_args.extend(["-map", f"0:a:{ai}"])

    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-ss", f"{start:.3f}",
        "-t", f"{max(0.5, end - start):.3f}",
        "-i", str(video_path),
        "-filter_complex", fg,
        *map_args,
        "-r", "30", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k",
        "-movflags", "+faststart",
        out_path.name,
    ]
    try:
        proc = cancel.run_managed(cmd, cwd=str(out_path.parent))
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg render failed: {(proc.stderr or '').strip()}")
    finally:
        if ass_path is not None:
            try:
                ass_path.unlink(missing_ok=True)
            except OSError:
                pass
        if created_fonts_dir and local_fonts_dir is not None:
            import shutil

            shutil.rmtree(local_fonts_dir, ignore_errors=True)

    actual_len = sum(e - s for s, e in keep_ranges) if keep_ranges else max(0.0, end - start)
    return {
        "layout_used": resolved_layout,
        "width": out_w,
        "height": out_h,
        "length": round(max(0.1, actual_len), 1),
        "trimmed": bool(keep_ranges),
        "cam_rect": (
            {"x": cam_rect.x, "y": cam_rect.y, "w": cam_rect.w, "h": cam_rect.h}
            if cam_rect else None
        ),
    }
