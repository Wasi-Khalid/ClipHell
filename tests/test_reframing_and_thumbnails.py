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
