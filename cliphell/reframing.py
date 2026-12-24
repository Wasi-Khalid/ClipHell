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
    """Find a stationary small face belonging to a corner webcam overlay.

    Strongly prefers true vertical+horizontal corners over mid-height faces
    (such as game characters standing on the left/right side of a cutscene).
    """
    cands: list[tuple[int, NormBox]] = [
        (i, b)
        for i, (_t, boxes) in enumerate(samples)
        for b in boxes
        if b[2] <= 0.22 and not (0.30 <= b[0] <= 0.70)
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
        corner_bonus = 1.45 if _is_true_corner(a) else 0.75
        proximity = max(0.2, 1.0 - 0.5 * (edge_dist_x + edge_dist_y))
        return hits * corner_bonus * proximity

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
    """Identify a persistent corner streamer webcam box from stationary corner faces."""
    stable_face = estimate_corner_face_box(samples)
    corner_faces: list[NormBox] = []
    for _t, boxes in samples:
        for bx in boxes:
            cx, cy, bw, _bh = bx
            in_edge_x = cx < 0.36 or cx > 0.64
            in_edge_y = cy < 0.38 or cy > 0.62
            if in_edge_x and in_edge_y and bw <= 0.22:
                corner_faces.append(bx)

    if stable_face is None and len(corner_faces) < max(2, int(len(samples) * 0.2)):
        return None

    anchor = stable_face or (
        float(statistics.median(b[0] for b in corner_faces)),
        float(statistics.median(b[1] for b in corner_faces)),
        float(statistics.median(b[2] for b in corner_faces)),
        float(statistics.median(b[3] for b in corner_faces)),
    )
    on_right = anchor[0] >= 0.5
    on_bottom = anchor[1] >= 0.5
    quad_faces = [
        b for b in corner_faces
        if (b[0] >= 0.5) == on_right and (b[1] >= 0.5) == on_bottom
    ] or [anchor]

    # When a stationary face anchor is found, reject wildly moving corner outliers (>0.16 away)
    if stable_face is not None:
        near_faces = [b for b in quad_faces if abs(b[0] - stable_face[0]) <= 0.22 and abs(b[1] - stable_face[1]) <= 0.16]
        if near_faces:
            quad_faces = near_faces

    med_w = statistics.median(b[2] for b in quad_faces)
    med_y = anchor[1]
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
        cam_left = max(0, cam_rect.x - pad)
        cam_right = min(src_w, cam_rect.x + cam_rect.w + pad)
        cam_on_right = (cam_rect.x + cam_rect.w / 2.0) >= (src_w / 2.0)
        if cam_on_right and (gx + gw) > cam_left:
            gx = max(0, cam_left - gw)
        elif (not cam_on_right) and gx < cam_right:
            gx = min(src_w - gw, cam_right)
    return PixelRect(gx, gy, gw, gh).clamped(src_w, src_h)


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


def build_camera_path(
    samples: Sequence[tuple[float, Sequence[NormBox]]],
    *,
    deadzone: float = 0.09,
    sticky: bool = False,
    max_keyframes: int = 12,
) -> Optional[list[tuple[float, float]]]:
    """Produce smoothed (time_sec, center_x) panning keyframes, or None if speaker is steady."""
    raw: list[tuple[float, float]] = []
    prev_x: Optional[float] = None
    prev_w: float = 0.0
    for t, boxes in samples:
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
        raw.append((round(float(t), 3), max(0.0, min(1.0, float(chosen[0])))))

    if len(raw) < 2:
        return None

    xs = [x for _t, x in raw]
    if (max(xs) - min(xs)) < deadzone:
        return None

    # Deadzone filter so small head bobbing stays rock steady
    filtered: list[tuple[float, float]] = [raw[0]]
    for t, x in raw[1:]:
        last_t, last_x = filtered[-1]
        if abs(x - last_x) >= deadzone and (t - last_t) >= 0.35:
            filtered.append((t, x))
    if filtered[-1][0] != raw[-1][0]:
        filtered.append(raw[-1])

    if len(filtered) < 2:
        return None

    # Cap keyframe count to keep ffmpeg crop expressions concise and fast
    if len(filtered) > max_keyframes:
        step = (len(filtered) - 1) / (max_keyframes - 1)
        filtered = [filtered[round(i * step)] for i in range(max_keyframes)]

    # Verify net pan still exceeds deadzone after stabilization
    fxs = [x for _t, x in filtered]
    if (max(fxs) - min(fxs)) < deadzone:
        return None
    return filtered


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
) -> Optional[PixelRect]:
    """Refine or detect a rectangular corner PiP webcam overlay via persistent Canny edges."""
    duration = max(0.5, end - start)
    cap = cv2.VideoCapture(str(video_path.resolve()))
    fw, fh = 640, max(2, int(round(640 * src_h / max(1, src_w))))
    edge_acc = np.zeros((fh, fw), dtype=np.float32)
    frames_used = 0
    try:
        for i in range(6):
            ts = start + duration * (i + 0.5) / 6.0
            cap.set(cv2.CAP_PROP_POS_MSEC, ts * 1000.0)
            ok, bgr = cap.read()
            if not ok or bgr is None:
                continue
            small = cv2.resize(bgr, (fw, fh), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 55, 150)
            edge_acc += (edges > 0).astype(np.float32)
            frames_used += 1
    finally:
        cap.release()

    if frames_used < 3:
        return cam_hint

    # Pixels that remain edges across >= 60% of sampled frames belong to static UI/PiP borders
    persist = (edge_acc / frames_used) >= 0.60
    row_score = persist.mean(axis=1)
    col_score = persist.mean(axis=0)

    def _find_edge(arr: np.ndarray, lo: int, hi: int, thresh: float = 0.22) -> Optional[int]:
        lo = max(0, lo)
        hi = min(len(arr), hi)
        if hi <= lo:
            return None
        seg = arr[lo:hi]
        best = int(np.argmax(seg))
        return lo + best if float(seg[best]) >= thresh else None

    if cam_hint is not None:
        on_right = (cam_hint.x + cam_hint.w / 2) >= (src_w / 2)
        on_bottom = (cam_hint.y + cam_hint.h / 2) >= (src_h / 2)
    else:
        # Check bottom-right vs bottom-left quadrants for a crisp PiP corner box
        br = float(persist[int(fh * 0.52) :, int(fw * 0.52) :].mean())
        bl = float(persist[int(fh * 0.52) :, : int(fw * 0.48)].mean())
        if max(br, bl) < 0.008:
            return None
        on_right = br >= bl
        on_bottom = True

    sx, sy = src_w / fw, src_h / fh
    if on_right:
        vx = _find_edge(col_score, int(fw * 0.52), int(fw * 0.85))
        x_px = int(round(vx * sx)) if vx is not None else (cam_hint.x if cam_hint else int(src_w * 0.72))
        w_px = src_w - x_px
    else:
        vx = _find_edge(col_score, int(fw * 0.15), int(fw * 0.48))
        x_px = 0
        w_px = int(round(vx * sx)) if vx is not None else (cam_hint.w if cam_hint else int(src_w * 0.28))

    if on_bottom:
        hy = _find_edge(row_score, int(fh * 0.48), int(fh * 0.85))
        y_px = int(round(hy * sy)) if hy is not None else (cam_hint.y if cam_hint else int(src_h * 0.68))
        h_px = src_h - y_px
    else:
        hy = _find_edge(row_score, int(fh * 0.15), int(fh * 0.52))
        y_px = 0
        h_px = int(round(hy * sy)) if hy is not None else (cam_hint.h if cam_hint else int(src_h * 0.32))

    # Reject implausible overlays
    if not (0.16 * src_w <= w_px <= 0.46 * src_w) or not (0.16 * src_h <= h_px <= 0.48 * src_h):
        return cam_hint
    # Require persistent edge coverage on both the vertical and horizontal borders.
    # This prevents animated scenes or ordinary hard cuts from being mistaken
    # for a real, stationary corner webcam overlay.
    edge_x = max(0, min(fw - 1, int(round(x_px / sx)))) if on_right else max(0, min(fw - 1, int(round((x_px + w_px) / sx))))
    edge_y = max(0, min(fh - 1, int(round(y_px / sy)))) if on_bottom else max(0, min(fh - 1, int(round((y_px + h_px) / sy))))
    y_lo, y_hi = (edge_y, fh) if on_bottom else (0, edge_y)
    x_lo, x_hi = (edge_x, fw) if on_right else (0, edge_x)
    y_lo = max(0, min(fh - 1, y_lo))
    y_hi = max(y_lo + 1, min(fh, y_hi))
    x_lo = max(0, min(fw - 1, x_lo))
    x_hi = max(x_lo + 1, min(fw, x_hi))
    vertical_coverage = float(persist[y_lo:y_hi, edge_x].mean())
    horizontal_coverage = float(persist[edge_y, x_lo:x_hi].mean())
    if vertical_coverage < 0.22 or horizontal_coverage < 0.22:
        return cam_hint
    return PixelRect(x_px, y_px, w_px, h_px).clamped(src_w, src_h)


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
            return "split_70_30", cam
        if detect_podcast_speakers(samples) is not None and out_h > out_w:
            return "podcast", cam
        has_speaker = any(b[2] >= 0.07 for _t, boxes in samples for b in boxes)
        return ("fill" if has_speaker else "fit"), cam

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
        if not ass_path.is_absolute() and len(ass_path.parts) == 1:
            esc_ass = ass_path.name
        else:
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
        refined = detect_pip_rectangle(video_path, start, end, src_w, src_h, cam_hint=cam_rect)
        if refined is not None:
            cam_rect = refined
        # If two streamers sit side-by-side inside the webcam box, keep the full box instead of zooming onto one face
        if cam_rect is not None and cam_face is not None:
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
            hook_top=hook_top,
        )
        captions.write_ass_file(script, ass_path)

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
        str(out_path),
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
