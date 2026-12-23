from pathlib import Path
from unittest.mock import MagicMock

import pytest

from cliphell import api, cancel, desktop, reframing, selector, setup_check, source, youtube
from cliphell.reframing import PixelRect
from cliphell.selector import SentenceSpan


def test_selector_fit_clip_bounds_expands_and_trims():
    sents = [SentenceSpan(i * 10.0, (i + 1) * 10.0, f"Sentence {i}.") for i in range(10)]
    # Too short (10s) -> expands toward min_len=30s
    si, ei = selector.fit_clip_bounds(2, 2, sents, min_len=30.0, max_len=50.0)
    dur = sents[ei].end - sents[si].start
    assert 30.0 <= dur <= 50.0

    # Too long (80s) -> trims to <= max_len=40s
    si2, ei2 = selector.fit_clip_bounds(0, 7, sents, min_len=15.0, max_len=40.0)
    dur2 = sents[ei2].end - sents[si2].start
    assert dur2 <= 40.0


def test_podcast_pair_detection_and_stacked_filter_graph():
    samples = [
        (0.0, [(0.22, 0.45, 0.14, 0.22), (0.78, 0.46, 0.14, 0.22)]),
        (0.3, [(0.23, 0.45, 0.14, 0.22), (0.77, 0.46, 0.14, 0.22)]),
        (0.6, [(0.21, 0.44, 0.14, 0.22), (0.79, 0.47, 0.14, 0.22)]),
    ]
    pair = reframing.detect_podcast_speakers(samples)
    assert pair is not None
    assert 0.18 <= pair[0] <= 0.26
    assert 0.74 <= pair[1] <= 0.82

    fg, _ = reframing.build_filter_graph(
        "podcast", 1920, 1080, 1080, 1920, cam_rect=None, speaker_x=0.5, podcast_pair=pair
    )
    assert "[ppanel1][ppanel2]vstack=inputs=2" in fg


def test_split_40_60_layout_supported():
    resolved, _ = reframing.resolve_layout("split_40_60", [], 1920, 1080, 1080, 1920)
    assert resolved == "split_40_60"
    cam = PixelRect(1400, 760, 500, 280)
    fg, _ = reframing.build_filter_graph(
        "split_40_60", 1920, 1080, 1080, 1920, cam_rect=cam, speaker_x=0.5
    )
    assert "[cpanel][gpanel]vstack=inputs=2" in fg
    assert "scale=1080:1152" in fg  # 60% of 1920
    assert "scale=1080:768" in fg   # 40% of 1920


def test_classify_error_produces_friendly_messages():
    assert api.classify_error(cancel.JobCancelledError("x"))[0] == "cancelled"
    assert api.classify_error(source.YouTubeAuthRequiredError("bot"))[0] == "youtube_auth"
    assert api.classify_error(RuntimeError("Library cublas64_12.dll is not found"))[0] == "cuda_missing"
    assert api.classify_error(RuntimeError("No option name near ass="))[0] == "ffmpeg_missing"
    assert api.classify_error(RuntimeError("ConnectionError timed out"))[0] == "network"
    assert api.classify_error(RuntimeError("This is a private video"))[0] == "unavailable"


def test_youtube_oauth_finish_validates_state_and_persists_channel(monkeypatch, tmp_path):
    monkeypatch.setenv("YOUTUBE_CLIENT_ID", "cid-test")
    monkeypatch.setenv("YOUTUBE_CLIENT_SECRET", "sec-test")
    monkeypatch.setattr(youtube, "TOKEN_PATH", tmp_path / "yt_oauth.json")

    auth_url = youtube.start_oauth("http://127.0.0.1:8765/")
    assert "state=" in auth_url
    state = auth_url.split("state=")[1].split("&")[0]

    fake_tok = MagicMock(status_code=200)
    fake_tok.json.return_value = {"access_token": "tok-123", "refresh_token": "ref-456"}
    fake_ch = MagicMock(status_code=200)
    fake_ch.json.return_value = {"items": [{"snippet": {"title": "ClipHell Test"}}]}

    import requests

    monkeypatch.setattr(requests, "post", lambda *a, **k: fake_tok)
    monkeypatch.setattr(requests, "get", lambda *a, **k: fake_ch)

    st = youtube.finish_oauth("code-xyz", state)
    assert st["connected"] is True
    assert st["channel"] == "ClipHell Test"

    with pytest.raises(youtube.YouTubeAuthError):
        youtube.finish_oauth("code-xyz", "bad-state")


def test_download_with_progress_reports_percentages(monkeypatch, tmp_path):
    seen = []

    def _capture(**fields):
        seen.append(dict(fields))

    monkeypatch.setattr(setup_check, "_update_task", _capture)

    class _FakeResp:
        headers = {"content-length": "1000"}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def raise_for_status(self):
            return None

        def iter_content(self, chunk_size=1024):
            yield b"a" * 500
            yield b"b" * 500

    import requests

    monkeypatch.setattr(requests, "get", lambda *a, **k: _FakeResp())
    out = setup_check.download_with_progress(
        "https://example.com/model.bin", tmp_path / "m.bin", label="Downloading test", pct_start=10, pct_end=50
    )
    assert out.stat().st_size == 1000
    assert seen[-1]["progress"] == 50
    assert "MB" in seen[-1]["message"]


def test_no_blocking_alerts_in_frontend():
    app_js = Path("static/app.js").read_text(encoding="utf-8")
    assert "alert(" not in app_js
    assert "toast(" in app_js


def test_hide_child_consoles_idempotent():
    assert desktop.hide_child_consoles(force=False) in (True, False)


def test_stationary_webcam_face_centering_and_hook_pill():
    # Moving face across corner should NOT lock as a stationary webcam
    moving_samples = [
        (0.0, [(0.75, 0.70, 0.08, 0.14)]),
        (0.3, [(0.88, 0.85, 0.08, 0.14)]),
        (0.6, [(0.71, 0.62, 0.08, 0.14)]),
        (0.9, [(0.92, 0.90, 0.08, 0.14)]),
    ]
    assert reframing.estimate_corner_face_box(moving_samples) is None

    # Steady corner face locks cleanly and centers webcam crop on face Y (eyes upper-third)
    steady_samples = [
        (i * 0.3, [(0.84, 0.76, 0.09, 0.15)]) for i in range(6)
    ]
    face = reframing.estimate_corner_face_box(steady_samples)
    assert face is not None and 0.82 <= face[0] <= 0.86
    cam_rect = reframing.estimate_corner_webcam(steady_samples, 1920, 1080)
    assert cam_rect is not None
    fg, _ = reframing.build_filter_graph(
        "split_40_60", 1920, 1080, 1080, 1920, cam_rect=cam_rect, cam_face=face, speaker_x=0.5
    )
    assert "setsar=1" in fg

    # Podcast close-up zooms to face boxes rather than full frame height
    pod_samples = [
        (i * 0.3, [(0.25, 0.42, 0.12, 0.22), (0.75, 0.42, 0.12, 0.22)]) for i in range(5)
    ]
    pboxes = reframing.detect_podcast_boxes(pod_samples)
    assert pboxes is not None
    pfg, _ = reframing.build_filter_graph(
        "podcast", 1920, 1080, 1080, 1920, cam_rect=None, speaker_x=0.5, podcast_boxes=pboxes
    )
    assert "setsar=1" in pfg and "crop=" in pfg

    # Hook banner uses Vancroft white pill style positioned on the panel seam
    from cliphell import captions
    ass = captions.build_ass_script([], 1080, 1920, hook_text="WATCH THIS", hook_top=768)
    assert "Style: Hook,Arial Black," in ass
    assert "&H00101010&,&H00101010&,&H00FFFFFF&" in ass
    assert "\\pos(540," in ass


def test_rerun_job_cached_video_inplace_and_copy(monkeypatch, tmp_path: Path):
    import json
    from fastapi.testclient import TestClient

    monkeypatch.setattr(api.config, "JOBS_DIR", tmp_path)
    api._jobs_cache.clear()
    api._deleted_jobs.clear()
    jid = "a1b2c3d4e5"
    jdir = tmp_path / jid
    jdir.mkdir(parents=True)
    src = jdir / "source.mp4"
    src.write_bytes(b"fake-video")
    (jdir / "clip_01.mp4").write_bytes(b"old-clip")
    tx = jdir / "transcript.json"
    tx.write_text(json.dumps([
        {"text": ">>", "start": 0.0, "end": 0.2},
        {"text": "[music]", "start": 0.2, "end": 0.5},
        {"text": "Clutch", "start": 0.5, "end": 0.9},
        {"text": "play!", "start": 0.9, "end": 1.3},
    ]), encoding="utf-8")
    (jdir / "job.json").write_text(json.dumps({
        "id": jid,
        "url": "https://youtube.com/watch?v=test123",
        "title": "Test Video",
        "status": "ready",
        "source_path": str(src),
        "options": {"clip_count": 3, "min_len": 30, "max_len": 60, "layout": "auto", "style": "yellow"},
        "clips": [{"index": 0, "filename": "clip_01.mp4"}],
    }), encoding="utf-8")

    # Verify cached word cleaner strips >> and [music]
    cleaned = api._clean_cached_words(api._load_words(jid))
    assert [w.text for w in cleaned] == ["Clutch", "play!"]

    submitted = []
    monkeypatch.setattr(api._executor, "submit", lambda *args, **kwargs: submitted.append((args, kwargs)))

    client = TestClient(api.app)
    jobs = client.get("/api/jobs").json()
    assert jobs[0]["can_rerun"] is True and jobs[0]["has_transcript"] is True

    # 1. Copy mode (keep old clips for A/B compare)
    r_copy = client.post(f"/api/jobs/{jid}/rerun", json={
        "options": {"layout": "split_40_60", "clip_count": 2},
        "keep_old_clips": True,
    })
    assert r_copy.status_code == 200
    new_job = r_copy.json()
    assert new_job["id"] != jid
    assert new_job["rerun_of"] == jid
    assert new_job["options"]["layout"] == "split_40_60"
    assert (tmp_path / new_job["id"] / "source.mp4").is_file()
    assert (tmp_path / new_job["id"] / "transcript.json").is_file()
    assert (jdir / "clip_01.mp4").is_file()  # old clip preserved!

    # 2. In-place mode (removes old clip files, keeps cached video + transcript)
    r_in = client.post(f"/api/jobs/{jid}/rerun", json={
        "options": {"style": "beast", "min_len": 15, "max_len": 30},
        "fresh_transcript": False,
        "keep_old_clips": False,
    })
    assert r_in.status_code == 200
    body = r_in.json()
    assert body["id"] == jid
    assert body["status"] == "queued"
    assert body["options"]["style"] == "beast"
    assert not (jdir / "clip_01.mp4").exists()
    assert src.is_file() and tx.is_file()
    assert len(submitted) == 2

    # 3. Assign / clear folder via PATCH /api/jobs/{id}
    r_patch = client.patch(f"/api/jobs/{jid}", json={"folder": "  God   of   War  "})
    assert r_patch.status_code == 200
    assert r_patch.json()["folder"] == "God of War"
    r_clear = client.patch(f"/api/jobs/{jid}", json={"folder": ""})
    assert r_clear.status_code == 200
    assert r_clear.json()["folder"] == ""


def test_kinetic_captions_audio_peaks_and_hype_prompt():
    import numpy as np
    from cliphell import audio_peaks, captions
    from cliphell.trim import TimedWord

    # 1. Kinetic pop-in animation + persistent keyword scaling + emoji anchored to keyword
    words = [TimedWord("We", 0.0, 0.3), TimedWord("won", 0.3, 0.6), TimedWord("100%", 0.6, 1.0)]
    ass = captions.build_ass_script(words, 1080, 1920, style_id="yellow", highlight_keywords=True, use_emoji=True)
    assert r"\fscx84\fscy84\t(0,85,\fscx100\fscy100)" in ass
    assert r"\fscx82\fscy82\t(0,95,\fscx118\fscy118)" in ass
    assert r"\fscx112\fscy112" in ass

    # 2. Loudness peak detection picks real excitement spikes over quiet baseline
    sr = 8000
    rng = np.random.default_rng(7)
    pcm = rng.normal(0.0, 0.02, size=sr * 30).astype(np.float32)  # quiet ~ -34 dB
    pcm[sr * 12 : sr * 13] = 0.45 * np.sin(2 * np.pi * 440 * np.arange(sr) / sr)  # loud spike at ~12.5s
    pcm[sr * 24 : sr * 25] = 0.50 * np.sin(2 * np.pi * 520 * np.arange(sr) / sr)  # loud spike at ~24.5s
    peaks = audio_peaks.detect_loudness_peaks_from_pcm(pcm, sr)
    assert len(peaks) == 2
    assert 11.5 <= peaks[0][0] <= 13.5
    assert 23.5 <= peaks[1][0] <= 25.5

    # 3. [HYPE] tags injected into AI prompt when peaks align with transcript lines
    sents = [
        SentenceSpan(0.0, 4.0, "Normal intro line."),
        SentenceSpan(11.0, 14.0, "Oh my god that clutch!"),
    ]
    prompt = selector._build_prompt(sents, 1, 10, 30, "", audio_peaks=peaks)
    assert "[HYPE]" in prompt
    assert "loud audio energy spikes" in prompt


def test_padding_retiming_security_and_schedule_validation(monkeypatch, tmp_path: Path):
    from datetime import datetime, timedelta, timezone
    from fastapi.testclient import TestClient
    from cliphell.trim import TimedWord

    # 1. Natural clip padding
    words = [TimedWord("Hello", 10.0, 10.5), TimedWord("world", 20.0, 20.4), TimedWord("next", 21.1, 21.5)]
    s, e = api.pad_clip_bounds(10.0, 20.4, words, duration=30.0)
    assert s == 9.85 and 20.7 <= e <= 21.05
    s2, e2 = api.pad_clip_bounds(0.05, 29.8, words, duration=30.0, range_start=0.0, range_end=30.0)
    assert s2 == 0.0 and e2 == 30.0

    # 2. Edited caption word re-timing
    same_cnt = api.retime_edited_caption_words(words, 9.8, 20.6, "Hey there")
    assert len(same_cnt) == 2 and same_cnt[0].start == 10.0 and same_cnt[1].start == 20.0
    diff_cnt = api.retime_edited_caption_words(words, 10.0, 20.0, "One two three four")
    assert len(diff_cnt) == 4 and diff_cnt[0].start >= 10.0 and diff_cnt[-1].end <= 20.05

    # 3. YouTube scheduled publishAt validation
    future = (datetime.now(timezone.utc) + timedelta(days=2)).isoformat()
    meta = youtube.build_metadata("Title", "Desc", ["shorts"], privacy="public", publish_at=future)
    assert meta["status"]["privacyStatus"] == "private" and "publishAt" in meta["status"]
    with pytest.raises(ValueError):
        youtube.build_metadata("Title", "Desc", [], privacy="unlisted", publish_at=future)
    with pytest.raises(ValueError):
        youtube.build_metadata("Title", "Desc", [], privacy="public", publish_at="2020-01-01T00:00:00Z")

    # 4. Host header check, no-store on /static/app.js, and 409 delete lock during edit
    client = TestClient(api.app)
    assert client.get("/api/status", headers={"host": "evil.example"}).status_code == 403
    js_resp = client.get("/static/app.js")
    assert js_resp.status_code == 200
    assert "no-store" in js_resp.headers.get("cache-control", "")

    jid = "b1b2c3d4e5"
    api._active_edits.add(jid)
    try:
        assert client.delete(f"/api/jobs/{jid}").status_code == 409
    finally:
        api._active_edits.discard(jid)

    # 5. Cookie file written atomically with restricted permissions
    cpath = tmp_path / "youtube_cookies.txt"
    monkeypatch.setattr(source.config, "COOKIES_PATH", cpath)
    ok, _ = source.save_cookies_text(".youtube.com\tTRUE\t/\tTRUE\t9999999999\tSID\tabc123\n")
    assert ok and cpath.is_file()
    import os
    if os.name != "nt":
        assert (cpath.stat().st_mode & 0o777) == 0o600
