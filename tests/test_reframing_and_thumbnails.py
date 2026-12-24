import shutil
import subprocess
from pathlib import Path

import pytest

from cliphell import reframing, thumbnails
from cliphell.reframing import PixelRect
from cliphell.trim import TimedWord


def test_gameplay_crop_excludes_corner_webcam():
    cam = PixelRect(x=1400, y=760, w=520, h=320)
    game = reframing.gameplay_crop_rect(1920, 1080, cam)
    assert game.x + game.w <= cam.x
    assert game.w >= 1100

    # Centered gameplay crop keeps hero DEAD CENTER on full frame when webcam doesn't overlap
    thumb_crop = reframing.centered_gameplay_crop(1920, 1080, 1080, 1920, PixelRect(1302, 820, 618, 260), pad=10)
    assert abs((thumb_crop.x + thumb_crop.w / 2) - 960) <= 2
    assert thumb_crop.x + thumb_crop.w <= 1292

    # When webcam slightly overlaps (split 30/70 gameplay panel 1080x1344), nudges minimally — never shifts to 651px
    panel_crop = reframing.centered_gameplay_crop(1920, 1080, 1080, 1344, PixelRect(1302, 820, 618, 260), pad=4)
    assert panel_crop.x + panel_crop.w <= 1298
    assert panel_crop.x + panel_crop.w / 2 >= 840


def test_resolve_layout_supports_all_split_and_cam_top_modes():
    for mode in ("split_50_50", "split_70_30", "split_30_70", "cam_top_30_70", "cam_top_50_50", "fit", "fill", "podcast"):
        resolved, _cam = reframing.resolve_layout(mode, [], 1920, 1080, 1080, 1920)
        assert resolved == mode

    # Landscape output falls back cleanly from vertical split to fill
    resolved_land, _ = reframing.resolve_layout("split_70_30", [], 1920, 1080, 1920, 1080)
    assert resolved_land == "fill"


def test_filter_graph_uses_vstack_for_streamer_splits():
    cam = PixelRect(1400, 760, 500, 280)
    fg_bot, _ = reframing.build_filter_graph(
        "split_70_30", 1920, 1080, 1080, 1920, cam_rect=cam, speaker_x=0.5
    )
    assert "[gpanel][cpanel]vstack=inputs=2" in fg_bot

    fg_top, _ = reframing.build_filter_graph(
        "cam_top_30_70", 1920, 1080, 1080, 1920, cam_rect=cam, speaker_x=0.5
    )
    assert "[cpanel][gpanel]vstack=inputs=2" in fg_top


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")
def test_end_to_end_render_and_thumbnail(tmp_path: Path):
    from cliphell import setup_check

    if not setup_check.check_ffmpeg()["ok"]:
        pytest.skip("ffmpeg lacks libass filter")
    src = tmp_path / "sample.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", "testsrc=duration=3:size=1280x720:rate=30",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=3",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(src),
    ], check=True)

    words = [TimedWord("Clutch", 0.2, 0.7), TimedWord("play!", 0.8, 1.4)]
    out_clip = tmp_path / "clip.mp4"
    info = reframing.render_clip(
        src, out_clip, 0.0, 2.5, words, aspect="9:16", layout="split_70_30", style="reveal", hook_text="WATCH"
    )
    assert out_clip.is_file() and out_clip.stat().st_size > 1000
    assert info["width"] == 1080 and info["height"] == 1920

    out_thumb = tmp_path / "thumb.jpg"
    cam = PixelRect(900, 480, 360, 220)
    thumbnails.render_thumbnail(src, out_thumb, 0.0, 2.5, headline="INSANE WIN", cam_rect=cam)
    assert out_thumb.is_file() and out_thumb.stat().st_size > 1000
    import cv2

    img = cv2.imread(str(out_thumb))
    assert img is not None
    assert img.shape[1] == 1080 and img.shape[0] == 1920


def test_corner_webcam_beats_mid_height_game_character():
    # Cutscene character sits at mid-right (0.78, 0.40) in EVERY frame;
    # real streamer webcam sits in the bottom-right corner (0.80, 0.84).
    samples = [
        (t * 0.33, [(0.78, 0.40, 0.11, 0.18), (0.80, 0.84, 0.08, 0.12)])
        for t in range(12)
    ]
    cam = reframing.estimate_corner_webcam(samples, 1920, 1080)
    assert cam is not None
    assert cam.x + cam.w / 2 > 960
    assert cam.y + cam.h / 2 > 540  # MUST select bottom-right webcam, NOT mid-height character


def test_corner_webcam_fails_closed_on_moving_faces():
    # Randomly moving faces near the corner must NOT trigger a fake webcam box
    moving = [
        (0.0, [(0.12, 0.18, 0.10, 0.16)]),
        (0.33, [(0.25, 0.30, 0.10, 0.16)]),
        (0.66, [(0.15, 0.78, 0.10, 0.16)]),
        (1.0, [(0.82, 0.22, 0.10, 0.16)]),
        (1.33, [(0.78, 0.80, 0.10, 0.16)]),
    ]
    assert reframing.estimate_corner_webcam(moving, 1920, 1080) is None
    # Auto layout must NOT force a split when webcam detection fails closed
    resolved, cam = reframing.resolve_layout("auto", moving, 1920, 1080, 1080, 1920)
    assert cam is None
    assert resolved == "fill"


def test_split_overlap_detection_and_bare_ass_filter():
    # Huge webcam box covering right >58% overlaps a 1080x1344 crop (868px wide) on a 1920x1080 source
    huge_cam = PixelRect(x=750, y=540, w=1170, h=540)
    assert reframing.split_would_overlap_cam(1920, 1080, 1080, 1344, huge_cam) is True

    # Small corner webcam does not overlap centered gameplay
    small_cam = PixelRect(x=1420, y=780, w=500, h=300)
    assert reframing.split_would_overlap_cam(1920, 1080, 1080, 1344, small_cam) is False

    # Bare ASS filename uses relative fontsdir=fonts (Windows-safe)
    fg, _ = reframing.build_filter_graph(
        "fit", 1920, 1080, 1080, 1920, cam_rect=None, speaker_x=0.5, ass_path=Path("clip_01.ass")
    )
    assert "ass=clip_01.ass:fontsdir=fonts" in fg


def test_mid_edge_webcam_centers_on_face_and_detects_pip_box(tmp_path: Path):
    # Mid-left streamer webcam (y ≈ 0.52..0.57): estimate_corner_webcam must center around it,
    # NOT snap down to the bottom edge (y = 1080 - cam_h).
    samples = [
        (t * 0.33, [(0.06, 0.54, 0.05, 0.09), (0.12, 0.53, 0.055, 0.10)])
        for t in range(12)
    ]
    cam = reframing.estimate_corner_webcam(samples, 1920, 1080)
    assert cam is not None
    assert cam.x == 0
    assert cam.y < 520 < cam.y + cam.h  # face center y≈583 must sit squarely inside cam_rect
    assert cam.y + cam.h < 950  # must NOT snap to bottom edge (1080)

    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not installed")
    # Synthetic 1280x720 video with a bright mid-left PiP rectangle (x=0..280, y=260..460)
    src = tmp_path / "midedge.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", "color=c=#182018:s=1280x720:d=4:r=10",
        "-vf", "drawbox=x=0:y=260:w=280:h=200:color=#dce8f0:t=fill",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", str(src),
    ], check=True)
    pip = reframing.detect_pip_rectangle(
        src, 0.0, 4.0, 1280, 720, face_box=(0.10, 0.50, 0.05, 0.09)
    )
    assert pip is not None
    assert pip.x == 0
    assert abs(pip.w - 280) <= 20
    assert abs(pip.y - 260) <= 20
    assert abs((pip.y + pip.h) - 460) <= 20


def test_consensus_webcam_keeps_gameplay_dead_center(tmp_path: Path):
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not installed")
    src = tmp_path / "stream.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", "color=c=#182018:s=1920x1080:d=4:r=10",
        "-vf", "drawbox=x=0:y=412:w=408:h=308:color=#dce8f0:t=fill",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", str(src),
    ], check=True)
    # Cluster protection: two side-by-side faces inside the PiP box must stay inside the detected rect
    pip = reframing.detect_pip_rectangle(
        src, 0.0, 4.0, 1920, 1080,
        face_box=(0.12, 0.52, 0.05, 0.09),
        face_bounds=(0.02, 0.16, 0.45, 0.62),
    )
    assert pip is not None
    assert pip.x == 0 and abs(pip.w - 408) <= 20
    g_crop = reframing.centered_gameplay_crop(1920, 1080, 1080, 1344, pip, pad=4)
    assert abs((g_crop.x + g_crop.w / 2.0) - 960.0) <= 2.0


def test_cluster_stationary_faces_ignores_oversized_haar_outlier():
    anchor = (0.15, 0.51, 0.055, 0.096)
    samples = [
        (t * 0.33, [(0.045, 0.512, 0.044, 0.078), (0.151, 0.512, 0.059, 0.106)])
        for t in range(18)
    ]
    # Inject a single giant false-positive Haar detection extending past the real PiP bottom border (0.667)
    samples.append((6.0, [(0.135, 0.578, 0.104, 0.185)]))
    _x0, _x1, _y0, y1 = reframing._cluster_stationary_faces(samples, anchor)
    assert y1 < 0.62, f"Outlier stretched cluster bottom edge past PiP border: y1={y1}"




@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")
@pytest.mark.parametrize(
    "label,bx,by,bw,bh,fx,fy",
    [
        ("top_left", 0, 0, 300, 200, 0.12, 0.14),
        ("top_right", 980, 0, 300, 200, 0.88, 0.14),
        ("bottom_left", 0, 520, 300, 200, 0.12, 0.86),
        ("bottom_right", 980, 520, 300, 200, 0.88, 0.86),
        ("mid_left", 0, 260, 280, 200, 0.11, 0.50),
        ("mid_right", 1000, 260, 280, 200, 0.89, 0.50),
        ("top_center", 490, 0, 300, 190, 0.50, 0.13),
        ("bottom_center", 490, 530, 300, 190, 0.50, 0.87),
        ("inset_left", 60, 250, 280, 200, 0.16, 0.49),
    ],
)
def test_all_webcam_positions_and_presets(tmp_path: Path, label: str, bx: int, by: int, bw: int, bh: int, fx: float, fy: float):
    # 1. Stationary face estimation must lock onto the face at ANY of the 8+ positions
    samples = [(t * 0.33, [(fx, fy, 0.055, 0.095)]) for t in range(12)]
    cam_est = reframing.estimate_corner_webcam(samples, 1280, 720)
    assert cam_est is not None, f"{label}: estimate_corner_webcam returned None"
    assert cam_est.x <= fx * 1280 <= cam_est.x + cam_est.w, f"{label}: face x outside cam_est"
    assert cam_est.y <= fy * 720 <= cam_est.y + cam_est.h, f"{label}: face y outside cam_est"

    # 2. PiP rectangle detection must lock onto the exact box (flush or floating/inset)
    src = tmp_path / f"{label}.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", "color=c=#182018:s=1280x720:d=4:r=10",
        "-vf", f"drawbox=x={bx}:y={by}:w={bw}:h={bh}:color=#dce8f0:t=fill",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", str(src),
    ], check=True)
    pip = reframing.detect_pip_rectangle(src, 0.0, 4.0, 1280, 720, face_box=(fx, fy, 0.055, 0.095))
    assert pip is not None, f"{label}: detect_pip_rectangle returned None"
    assert abs(pip.x - bx) <= 20, f"{label}: x {pip.x} vs {bx}"
    assert abs(pip.y - by) <= 20, f"{label}: y {pip.y} vs {by}"
    assert abs(pip.w - bw) <= 24, f"{label}: w {pip.w} vs {bw}"
    assert abs(pip.h - bh) <= 24, f"{label}: h {pip.h} vs {bh}"

    # 3. Every split preset must avoid overlapping the detected webcam box
    for preset, game_frac in (
        ("split_50_50", 0.50),
        ("split_70_30", 0.70),
        ("split_30_70", 0.70),
        ("split_40_60", 0.60),
        ("cam_top_30_70", 0.70),
        ("cam_top_50_50", 0.50),
    ):
        game_h = (int(round(1920 * game_frac)) // 2) * 2
        assert not reframing.split_would_overlap_cam(1280, 720, 1080, game_h, pip), (
            f"{label} / {preset}: gameplay crop overlaps cam {pip}"
        )
        fg, _ = reframing.build_filter_graph(
            preset, 1280, 720, 1080, 1920, cam_rect=pip, speaker_x=0.5
        )
        assert "vstack=inputs=2" in fg


