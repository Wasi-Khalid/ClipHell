"""Comprehensive edge-case test suite covering audio, reframing, captions,
thumbnails, selector, trim, source, YouTube, cancel, and API safety."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from cliphell import api, audio_peaks, cancel, captions, config, reframing, selector, source, thumbnails, trim, youtube
from cliphell.reframing import PixelRect
from cliphell.selector import ClipCandidate, SentenceSpan
from cliphell.trim import TimedWord


# ---------- Multi-track OBS audio trimming ----------

def test_build_filter_graph_multitrack_audio_trim():
    fg, uses_trim = reframing.build_filter_graph(
        "fit", 1920, 1080, 1080, 1920,
        cam_rect=None, speaker_x=0.5,
        keep_ranges=[(0.0, 2.0), (4.0, 6.0)],
        audio_streams=3,
    )
    assert uses_trim is True
    assert "[0:a:0]aselect=" in fg and "[atrim0]" in fg
    assert "[0:a:1]aselect=" in fg and "[atrim1]" in fg
    assert "[0:a:2]aselect=" in fg and "[atrim2]" in fg

    fg_no_audio, uses_trim_none = reframing.build_filter_graph(
        "fit", 1920, 1080, 1080, 1920,
        cam_rect=None, speaker_x=0.5,
        keep_ranges=[(0.0, 2.0)],
        audio_streams=0,
    )
    assert uses_trim_none is False
    assert "aselect=" not in fg_no_audio


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")
def test_render_clip_preserves_and_trims_multiple_obs_audio_tracks(tmp_path: Path):
    src = tmp_path / "obs_multitrack.mp4"
    # Create a 5s video with 2 distinct audio tracks (mic + game audio) and a silence gap
    subprocess.run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", "testsrc=duration=5:size=640x360:rate=30",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
        "-f", "lavfi", "-i", "anullsrc=r=48000:cl=mono:d=1.5",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=1.5",
        "-f", "lavfi", "-i", "sine=frequency=880:duration=5",
        "-filter_complex", "[1:a][2:a][3:a]concat=n=3:v=0:a=1[a0];[4:a]anull[a1]",
        "-map", "0:v", "-map", "[a0]", "-map", "[a1]",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(src),
    ], check=True)
    assert reframing._count_audio_streams(src) == 2

    out_trimmed = tmp_path / "obs_trimmed.mp4"
    words = [TimedWord("Hello", 0.2, 0.8), TimedWord("clutch", 3.7, 4.4)]
    reframing.render_clip(
        src, out_trimmed, 0.0, 5.0, words,
        aspect="9:16", layout="fit", trim_pauses=True, normalize_audio=True,
    )
    assert out_trimmed.is_file()
    assert reframing._count_audio_streams(out_trimmed) == 2

    # Untrimmed multi-track also preserves both tracks with loudnorm
    out_raw = tmp_path / "obs_raw.mp4"
    reframing.render_clip(
        src, out_raw, 0.0, 3.0, words,
        aspect="9:16", layout="fit", trim_pauses=False, normalize_audio=True,
    )
    assert reframing._count_audio_streams(out_raw) == 2


# ---------- Audio peak detection edge cases ----------

def test_audio_peaks_edge_cases():
    assert audio_peaks.detect_loudness_peaks_from_pcm(np.array([], dtype=np.float32)) == []
    assert audio_peaks.detect_loudness_peaks_from_pcm(np.zeros(8000 * 2, dtype=np.float32)) == []
    assert audio_peaks.detect_loudness_peaks_from_pcm(np.zeros(8000 * 20, dtype=np.float32)) == []

    sr = 8000
    rng = np.random.default_rng(1)
    pcm = rng.normal(0.0, 0.015, size=sr * 40).astype(np.float32)
    # Two adjacent spikes inside min_gap_sec should collapse to the louder one
    pcm[sr * 5 : sr * 6] = 0.35 * np.sin(2 * np.pi * 440 * np.arange(sr) / sr)
    pcm[sr * 7 : sr * 8] = 0.65 * np.sin(2 * np.pi * 440 * np.arange(sr) / sr)
    pcm[sr * 25 : sr * 26] = 0.55 * np.sin(2 * np.pi * 520 * np.arange(sr) / sr)
    peaks = audio_peaks.detect_loudness_peaks_from_pcm(pcm, sr, min_gap_sec=6.0)
    assert len(peaks) == 2
    assert 6.5 <= peaks[0][0] <= 8.5
    assert audio_peaks.peaks_in_range(peaks, 20.0, 30.0) == [peaks[1]]


def test_audio_peaks_max_cap():
    sr = 8000
    rng = np.random.default_rng(9)
    pcm = rng.normal(0.0, 0.01, size=sr * 120).astype(np.float32)
    for sec in range(4, 115, 10):
        pcm[sr * sec : sr * (sec + 1)] = 0.5 * np.sin(2 * np.pi * 440 * np.arange(sr) / sr)
    assert len(audio_peaks.detect_loudness_peaks_from_pcm(pcm, sr, max_peaks=3)) == 3


# ---------- Reframing & camera geometry edge cases ----------

@pytest.mark.parametrize("cam_rect,expected_side", [
    (PixelRect(1302, 820, 618, 260), "right"),
    (PixelRect(0, 820, 540, 260), "left"),
    (None, "center"),
])
def test_centered_gameplay_crop_variants(cam_rect, expected_side):
    crop = reframing.centered_gameplay_crop(1920, 1080, 1080, 1344, cam_rect, pad=6)
    assert crop.w % 2 == 0 and crop.h % 2 == 0
    assert 0 <= crop.x and crop.x + crop.w <= 1920
    if expected_side == "right":
        assert crop.x + crop.w <= cam_rect.x - 6
    elif expected_side == "left":
        assert crop.x >= cam_rect.x + cam_rect.w + 6
    else:
        assert abs((crop.x + crop.w / 2) - 960) <= 2


def test_pixel_rect_clamp_and_face_zoom_bounds():
    r = PixelRect(-15, 9999, 5001, 3001).clamped(1920, 1080)
    assert r.x % 2 == 0 and r.y % 2 == 0 and r.w % 2 == 0 and r.h % 2 == 0
    assert r.x >= 0 and r.y >= 0 and r.x + r.w <= 1920 and r.y + r.h <= 1080

    bounds = PixelRect(1300, 720, 620, 360)
    z = reframing._face_zoom_crop((0.84, 0.80, 0.08, 0.14), 1920, 1080, 1080, 576, bounds=bounds)
    assert z.x >= bounds.x and z.y >= bounds.y
    assert z.x + z.w <= bounds.x + bounds.w and z.y + z.h <= bounds.y + bounds.h


def test_podcast_boxes_rejects_moving_and_close_speakers():
    moving = [
        (0.0, [(0.20, 0.4, 0.12, 0.2), (0.80, 0.4, 0.12, 0.2)]),
        (0.3, [(0.45, 0.4, 0.12, 0.2), (0.80, 0.4, 0.12, 0.2)]),
        (0.6, [(0.15, 0.4, 0.12, 0.2), (0.80, 0.4, 0.12, 0.2)]),
    ]
    assert reframing.detect_podcast_boxes(moving) is None
    too_close = [
        (i * 0.3, [(0.44, 0.4, 0.12, 0.2), (0.56, 0.4, 0.12, 0.2)]) for i in range(4)
    ]
    assert reframing.detect_podcast_boxes(too_close) is None


def test_resolve_layout_aliases_and_fallbacks():
    assert reframing.resolve_layout("streamer_50_50", [], 1920, 1080, 1080, 1920)[0] == "split_50_50"
    assert reframing.resolve_layout("streamer_40_60", [], 1920, 1080, 1080, 1920)[0] == "split_40_60"
    assert reframing.resolve_layout("fill_speaker", [], 1920, 1080, 1080, 1920)[0] == "fill"
    assert reframing.resolve_layout("bogus_mode", [], 1920, 1080, 1080, 1920)[0] == "fit"
    assert reframing.resolve_layout("split_30_70", [], 1920, 1080, 1920, 1080)[0] == "fill"
    # Auto with center speaker picks fill; with no faces picks fit
    has_sp = [(0.0, [(0.5, 0.4, 0.14, 0.22)])]
    assert reframing.resolve_layout("auto", has_sp, 1920, 1080, 1080, 1920)[0] == "fill"
    assert reframing.resolve_layout("auto", [], 1920, 1080, 1080, 1920)[0] == "fit"


@pytest.mark.parametrize("layout", [
    "source", "fit", "fill", "split_30_70", "split_40_60", "split_50_50",
    "split_70_30", "cam_top_30_70", "cam_top_50_50",
])
def test_build_filter_graph_all_layouts_produce_vout(layout):
    cam = PixelRect(1400, 760, 500, 280)
    fg, _ = reframing.build_filter_graph(layout, 1920, 1080, 1080, 1920, cam_rect=cam, speaker_x=0.5)
    assert "[vout]" in fg


# ---------- Thumbnails edge cases ----------

def test_thumbnail_wrapping_scoring_and_styles():
    lines = thumbnails._wrap_headline_lines("Minos's Trial: The Ultimate Final Test Ever", max_chars=13, max_lines=3)
    assert len(lines) == 3
    assert all(":" not in tok for ln in lines for tok in ln)

    black = np.zeros((100, 100, 3), dtype=np.uint8)
    white = np.full((100, 100, 3), 255, dtype=np.uint8)
    assert thumbnails._score_frame(black)[0] == -1.0
    assert thumbnails._score_frame(white)[0] == -1.0

    # Checkerboard sharp bright image beats dark flat image
    bright = np.indices((100, 100)).sum(axis=0) % 2 * 120 + 60
    bright_bgr = np.stack([bright, bright, bright], axis=-1).astype(np.uint8)
    dark_bgr = np.full((100, 100, 3), 22, dtype=np.uint8)
    assert thumbnails._score_frame(bright_bgr)[0] > thumbnails._score_frame(dark_bgr)[0]

    for style_id in thumbnails.THUMB_STYLES:
        for pos in ("top", "middle", "bottom"):
            ass = thumbnails.build_thumbnail_ass("Epic Boss Win", style_id, pos, size=(1080, 1080))
            assert "PlayResX: 1080" in ass and "PlayResY: 1080" in ass
            assert "EPIC" in ass and "WIN" in ass


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")
@pytest.mark.parametrize("size", [(1080, 1920), (1080, 1080), (1920, 1080)])
def test_render_thumbnail_all_aspects_and_cleans_ass(tmp_path: Path, size):
    src = tmp_path / "src.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", "testsrc=duration=2:size=1280x720:rate=30",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", str(src),
    ], check=True)
    out = tmp_path / f"thumb_{size[0]}x{size[1]}.jpg"
    thumbnails.render_thumbnail(
        src, out, 0.0, 2.0, headline="CLUTCH WIN", cam_rect=PixelRect(900, 480, 360, 220), size=size
    )
    img = cv2.imread(str(out))
    assert img is not None and img.shape[1] == size[0] and img.shape[0] == size[1]
    assert not out.with_suffix(".thumb.ass").exists()


# ---------- Captions, selector, trim, source edge cases ----------

def test_captions_punctuation_chunking_empty_and_hook_top():
    assert "Dialogue:" not in captions.build_ass_script([], 1080, 1920)
    words = [
        TimedWord("Wait!", 0.0, 0.4),
        TimedWord("We", 0.5, 0.7),
        TimedWord("won", 0.7, 1.0),
        TimedWord("big.", 1.0, 1.4),
    ]
    ass = captions.build_ass_script(words, 1080, 1920, style_id="yellow", hook_text="HOLD ON", hook_top=576)
    assert r"\pos(540,538)" in ass
    assert "HOLD ON" in ass
    assert r"\fscx84\fscy84\t(0,85,\fscx100\fscy100)" in ass


def test_selector_sentence_hooks_cleaning_and_malformed_json():
    assert selector._make_short_hook("Three pipes remain. It will explode.") == "Three pipes remain."
    long_hook = selector._make_short_hook("One two three four five six seven eight nine ten.")
    assert not long_hook.endswith("...") and len(long_hook.split()) <= 6
    assert selector._clean_text("&gt;&gt; &lt;&lt; [Music] (cheers) Hey ♪") == "Hey"
    assert selector._trim_words("alpha beta gamma delta", 12) == "alpha beta…"

    # Malformed candidate item is skipped without crashing
    sents = [SentenceSpan(i * 10.0, (i + 1) * 10.0, f"Line {i}.") for i in range(6)]
    out = selector._picks_to_candidates({"clips": [{"bad": "entry"}, {
        "start_line": 1, "end_line": 4, "title": "Good", "hook": "Watch!", "score": 88,
        "reason": "Clear payoff", "description": "Full desc", "hashtags": ["#shorts", "gaming"],
    }]}, sents, clip_count=3)
    assert len(out) == 1 and out[0].hashtags == ["shorts", "gaming"]

    # Heuristic audio peak bonus lifts peak window above quiet window
    quiet = [SentenceSpan(0.0, 10.0, "hello there"), SentenceSpan(10.0, 20.0, "nice weather")]
    loud = [SentenceSpan(20.0, 30.0, "hello there"), SentenceSpan(30.0, 40.0, "nice weather")]
    picked = selector.select_heuristic(quiet + loud, clip_count=1, min_len=15, max_len=25, audio_peaks=[(25.0, 1.0)])
    assert picked[0].start <= 25.0 <= picked[0].end


def test_trim_safety_bailout_and_scrap_dropping(monkeypatch, tmp_path: Path):
    # >50% silence bails out and returns None so quiet/music clips aren't destroyed
    monkeypatch.setattr(trim, "detect_audio_silences", lambda *a, **k: [(0.0, 8.0)])
    assert trim.plan_trim(tmp_path / "x.mp4", [], 0.0, 10.0) is None

    # Negative/weird silence timestamps clamped safely
    assert trim.parse_silencedetect("silence_start: -1.5\nsilence_end: 2.0", 5.0) == [(0.0, 2.0)]
    expr = trim.ffmpeg_select_expression([(0.0, 1.5), (3.0, 5.0)])
    assert expr == "between(t,0.000,1.500)+between(t,3.000,5.000)"


def test_source_cookies_httponly_bom_and_manual_json3():
    bom_cookie = "\ufeff#HttpOnly_.youtube.com\tTRUE\t/\tTRUE\t9999999999\t__Secure-1PSID\ttok\n"
    ok, _ = source.validate_cookies_text(bom_cookie)
    assert ok is True

    # Manual captions (no tOffsetMs) spread evenly and strip multi-word noise tags
    payload = {"events": [{"tStartMs": 1000, "dDurationMs": 2000, "segs": [
        {"utf8": "[Music playing] "},
        {"utf8": "Hello >> world"},
    ]}]}
    words = source.parse_json3_words(payload)
    assert [w.text for w in words] == ["Hello", "world"]
    assert words[0].start == 1.0 and words[1].start == 2.0


# ---------- YouTube retry & metadata edge cases ----------

def test_youtube_metadata_limits_and_upload_503_retry(monkeypatch, tmp_path: Path):
    meta = youtube.build_metadata(
        "A" * 150, "Caption", ["#shorts", "gaming", ""],
        privacy="public", source_url="https://youtu.be/abc", add_source_link=True,
    )
    assert len(meta["snippet"]["title"]) == 100
    assert "Source: https://youtu.be/abc" in meta["snippet"]["description"]
    assert meta["snippet"]["tags"] == ["shorts", "gaming"]

    # Retry on 503 then succeed
    monkeypatch.setenv("YOUTUBE_CLIENT_ID", "cid")
    monkeypatch.setenv("YOUTUBE_CLIENT_SECRET", "sec")
    tok_file = tmp_path / "oauth.json"
    tok_file.write_text(json.dumps({
        "access_token": "ok", "refresh_token": "rt",
        "expires_at": (datetime.now(timezone.utc) + timedelta(hours=1)).timestamp(),
    }), encoding="utf-8")
    monkeypatch.setattr(youtube, "TOKEN_PATH", tok_file)
    monkeypatch.setattr(youtube.time, "sleep", lambda _s: None)

    video = tmp_path / "v.mp4"
    video.write_bytes(b"mp4bytes")
    attempts = {"put": 0}

    class _Resp:
        def __init__(self, code, headers=None, body=None):
            self.status_code = code
            self.headers = headers or {}
            self._body = body or {}
        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")
        def json(self):
            return self._body

    import requests
    monkeypatch.setattr(requests, "post", lambda *a, **k: _Resp(200, {"Location": "https://upload.example/s"}))

    def _fake_put(*a, **k):
        attempts["put"] += 1
        return _Resp(503) if attempts["put"] == 1 else _Resp(200, body={"id": "vid99"})

    monkeypatch.setattr(requests, "put", _fake_put)
    assert youtube.upload_clip(video, meta) == {"id": "vid99"}
    assert attempts["put"] == 2


# ---------- API safety, locks, traversal, and cancel edge cases ----------

def test_api_traversal_folder_normalization_and_upload_delete_lock(monkeypatch, tmp_path: Path):
    from fastapi import HTTPException

    monkeypatch.setattr(api.config, "JOBS_DIR", tmp_path)
    api._jobs_cache.clear()
    api._deleted_jobs.clear()

    with pytest.raises(HTTPException) as exc_info:
        api._job_dir("../../etc")
    assert exc_info.value.status_code == 400

    assert api._normalize_folder("   God   of   War   ") == "God of War"
    assert len(api._normalize_folder("X" * 80)) == 40

    # Active YouTube upload prevents deleting job or clip (409)
    jid = "c1c2c3c4c5"
    api._jobs_cache[jid] = {
        "id": jid, "status": "ready",
        "clips": [{"index": 0, "filename": "clip_01.mp4", "youtube": {"status": "uploading"}}],
    }
    client = TestClient(api.app)
    assert client.delete(f"/api/jobs/{jid}").status_code == 409
    assert client.delete(f"/api/jobs/{jid}/clips/0").status_code == 409
    # Rerun rejected on running job (409) and missing source (400)
    api._jobs_cache[jid]["status"] = "running"
    assert client.post(f"/api/jobs/{jid}/rerun", json={}).status_code == 409
    api._jobs_cache[jid]["status"] = "ready"
    assert client.post(f"/api/jobs/{jid}/rerun", json={}).status_code == 400

    # Cancel registry cleanup leaves no stale state
    tok = cancel.bind_job(jid)
    cancel.cancel_job(jid)
    assert cancel.is_cancelled(jid) is True
    cancel.unbind_job(tok, jid)
    assert cancel.is_cancelled(jid) is False
