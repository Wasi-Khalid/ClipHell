import io
import json
import shutil
import subprocess
import time
import zipfile
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from cliphell import api, captions, config, reframing, selector, source, trim, youtube
from cliphell.reframing import PixelRect
from cliphell.trim import TimedWord


# ---------- YouTube refresh_token auto-refresh ----------

def test_youtube_auto_refreshes_expired_token(monkeypatch, tmp_path):
    monkeypatch.setenv("YOUTUBE_CLIENT_ID", "cid")
    monkeypatch.setenv("YOUTUBE_CLIENT_SECRET", "sec")
    tok_file = tmp_path / "oauth.json"
    tok_file.write_text(json.dumps({
        "access_token": "old-tok",
        "refresh_token": "ref-tok",
        "expires_at": time.time() - 120,
        "channel_title": "TestChan",
    }), encoding="utf-8")
    monkeypatch.setattr(youtube, "TOKEN_PATH", tok_file)

    fake_resp = MagicMock(status_code=200)
    fake_resp.json.return_value = {"access_token": "new-tok", "expires_in": 3600}
    import requests
    monkeypatch.setattr(requests, "post", lambda *a, **k: fake_resp)

    token = youtube.ensure_valid_access_token()
    assert token == "new-tok"
    saved = json.loads(tok_file.read_text(encoding="utf-8"))
    assert saved["access_token"] == "new-tok"
    assert saved["refresh_token"] == "ref-tok"
    assert saved["expires_at"] > time.time() + 3000


def test_youtube_refresh_retries_on_401_during_upload(monkeypatch, tmp_path):
    monkeypatch.setenv("YOUTUBE_CLIENT_ID", "cid")
    monkeypatch.setenv("YOUTUBE_CLIENT_SECRET", "sec")
    tok_file = tmp_path / "oauth.json"
    tok_file.write_text(json.dumps({
        "access_token": "stale-tok",
        "refresh_token": "ref-tok",
        "expires_at": time.time() + 3600,
    }), encoding="utf-8")
    monkeypatch.setattr(youtube, "TOKEN_PATH", tok_file)
    vid = tmp_path / "c.mp4"
    vid.write_bytes(b"mp4data")

    calls = {"init": 0}
    def fake_post(url, **kwargs):
        if "oauth2.googleapis.com" in url:
            r = MagicMock(status_code=200)
            r.json.return_value = {"access_token": "fresh-tok", "expires_in": 3600}
            return r
        calls["init"] += 1
        if calls["init"] == 1:
            return MagicMock(status_code=401)
        r = MagicMock(status_code=200, headers={"Location": "https://upload.example/resumable"})
        r.raise_for_status = lambda: None
        return r

    fake_put = MagicMock(status_code=200)
    fake_put.raise_for_status = lambda: None
    fake_put.json.return_value = {"id": "yt123"}

    import requests
    monkeypatch.setattr(requests, "post", fake_post)
    monkeypatch.setattr(requests, "put", lambda *a, **k: fake_put)

    res = youtube.upload_clip(vid, {"snippet": {"title": "Hi"}})
    assert res == {"id": "yt123"}
    assert calls["init"] == 2


def test_youtube_refresh_missing_refresh_token_raises(monkeypatch, tmp_path):
    monkeypatch.setenv("YOUTUBE_CLIENT_ID", "cid")
    monkeypatch.setenv("YOUTUBE_CLIENT_SECRET", "sec")
    tok_file = tmp_path / "oauth.json"
    tok_file.write_text(json.dumps({"access_token": "old", "expires_at": 1}), encoding="utf-8")
    monkeypatch.setattr(youtube, "TOKEN_PATH", tok_file)
    with pytest.raises(youtube.YouTubeAuthError):
        youtube.ensure_valid_access_token()


# ---------- Dynamic camera_path() panning ----------

def test_camera_path_ignores_small_jitter_and_tracks_real_movement():
    steady = [
        (0.0, [(0.50, 0.4, 0.16, 0.25)]),
        (0.5, [(0.52, 0.4, 0.16, 0.25)]),
        (1.0, [(0.49, 0.4, 0.16, 0.25)]),
    ]
    assert reframing.build_camera_path(steady, deadzone=0.09) is None

    moving = [
        (0.0, [(0.25, 0.4, 0.16, 0.25)]),
        (0.5, [(0.27, 0.4, 0.16, 0.25)]),
        (1.0, [(0.45, 0.4, 0.16, 0.25)]),
        (1.5, [(0.70, 0.4, 0.16, 0.25)]),
        (2.0, [(0.75, 0.4, 0.16, 0.25)]),
    ]
    path = reframing.build_camera_path(moving, deadzone=0.09)
    assert path is not None and len(path) >= 2
    assert path[0][1] < path[-1][1]

    expr = reframing.crop_x_expression(path, 1920, 608)
    assert expr.startswith("clip(")
    assert "if(lt(t," in expr

    fg, _ = reframing.build_filter_graph(
        "fill", 1920, 1080, 1080, 1920, cam_rect=None, speaker_x=0.5, camera_path=path
    )
    assert "x='clip(" in fg


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")
def test_dynamic_pan_ffmpeg_render(tmp_path: Path):
    src = tmp_path / "pan_src.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", "testsrc=duration=2.5:size=1280x720:rate=30",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=2.5",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(src),
    ], check=True)
    path = [(0.0, 0.25), (1.2, 0.55), (2.5, 0.78)]
    fg, _ = reframing.build_filter_graph(
        "fill", 1280, 720, 1080, 1920, cam_rect=None, speaker_x=0.5, camera_path=path
    )
    out = tmp_path / "pan_out.mp4"
    proc = subprocess.run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(src), "-filter_complex", fg, "-map", "[vout]", "-map", "0:a?",
        "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-c:a", "aac", str(out),
    ], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert out.is_file() and out.stat().st_size > 1000


# ---------- Edge cases across trim, captions, selector, source, config, api ----------

def test_trim_edge_cases():
    # Trailing unclosed silence runs to clip end
    log = "[silencedetect] silence_start: 7.5\n"
    assert trim.parse_silencedetect(log, 10.0) == [(7.5, 10.0)]

    # Overlapping cuts merge cleanly
    keep = trim.compute_keep_ranges(10.0, [(1.0, 3.0), (2.5, 5.0)], padding=0.1)
    assert keep == [(0.0, 1.1), (4.9, 10.0)]

    # Word partially overlapping a cut keeps visible piece
    w = TimedWord("hello", 0.8, 1.4)
    out = trim.remap_transcript([w], 0.0, [(0.0, 1.1), (4.9, 10.0)])
    assert len(out) == 1 and out[0].start == 0.8

    # Completely cut word is dropped
    assert trim.remap_transcript([TimedWord("gone", 2.0, 3.0)], 0.0, [(0.0, 1.0), (4.0, 8.0)]) == []


def test_captions_escaping_and_reveal_and_colors():
    for style_id, spec in captions.CAPTION_STYLES.items():
        assert captions.pick_keyword_color(spec["active_ass"]) != spec["active_ass"]

    words = [TimedWord("{a}\\b", 0.0, 0.3), TimedWord("two", 0.3, 0.6), TimedWord("three", 0.6, 0.9)]
    ass = captions.build_ass_script(words, 1080, 1920, style_id="reveal", hook_text="HI")
    assert "{a}\\b" not in ass
    assert "(a)b" in ass
    # First event shows only 1 word, last shows all 3
    lines = [ln for ln in ass.splitlines() if ln.startswith("Dialogue: 1,")]
    assert len(lines) == 3
    assert "three" not in lines[0]
    assert "three" in lines[-1]


def test_selector_json_fences_and_empty_fallbacks(monkeypatch):
    parsed = selector._extract_json_obj("Here you go:\n```json\n{\"clips\": []}\n```")
    assert parsed == {"clips": []}

    assert selector.select_clips([], clip_count=3) == []

    # AI error falls back gracefully to heuristic
    monkeypatch.setattr(config, "resolve_ai_provider", lambda: "ollama")
    monkeypatch.setattr(selector, "_call_ollama", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("down")))
    words = [TimedWord(f"w{i}", i * 0.5, (i + 1) * 0.5) for i in range(40)]
    picks = selector.select_clips(words, clip_count=1, min_len=8, max_len=16)
    assert len(picks) == 1


def test_source_json3_offsets_and_non_english():
    assert source.pick_english_caption_track({"fr": [{"ext": "json3", "url": "http://x"}]}) is None
    assert source.pick_english_caption_track({"en-orig": [{"ext": "json3", "url": "http://en"}]}) == ("en-orig", "http://en")
    payload = {"events": [{"tStartMs": 2000, "dDurationMs": 2000, "segs": [
        {"utf8": "&gt;&gt; &lt;&lt; [music] hey", "tOffsetMs": 0},
        {"utf8": "[singing] you ♪", "tOffsetMs": 500},
    ]}]}
    words = source.parse_json3_words(payload)
    assert [w.text for w in words] == ["hey", "you"]
    assert words[0].start == 2.0 and words[1].start == 2.5

    # Multi-word bracket tag and >>/<< stripped from heuristic titles/descriptions; hook stays empty in basic mode
    dirty = [TimedWord("[music]", 0.0, 0.5), TimedWord(">>", 0.5, 0.7), TimedWord("<<", 0.7, 0.8),
             TimedWord("We", 0.8, 1.0), TimedWord("won", 1.0, 1.3), TimedWord("the", 1.3, 1.6),
             TimedWord("boss", 1.6, 2.0), TimedWord("fight!", 2.0, 2.5)]
    pick = selector.select_heuristic(selector.group_sentences(dirty), clip_count=1, min_len=1, max_len=10)[0]
    assert ">>" not in pick.title and "<<" not in pick.title and "[music]" not in pick.title
    assert pick.hook != "" and ">>" not in pick.hook and "[music]" not in pick.hook
    assert ">>" not in pick.description and "<<" not in pick.description and "[music]" not in pick.description
    assert selector._trim_words("one two three four five six", 15).endswith("…")
    assert "fou" not in selector._trim_words("one two three four five six", 15)


def test_ollama_chunking_and_fallback_warning(monkeypatch):
    long_sents = [selector.SentenceSpan(i * 2.0, i * 2.0 + 1.8, " ".join(["word"] * 20)) for i in range(200)]
    chunks = selector._chunk_sentence_ranges(long_sents, max_len=45.0)
    assert len(chunks) == 2 and chunks[0][0] == 0 and chunks[-1][1] == len(long_sents)

    monkeypatch.setattr(config, "resolve_ai_provider", lambda: "ollama")
    monkeypatch.setattr(selector, "_call_ollama", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    words = [TimedWord(f"w{i}", i * 0.5, (i + 1) * 0.5) for i in range(40)]
    picks, method, warning = selector.select_clips_with_meta(words, clip_count=1, min_len=8, max_len=16)
    assert len(picks) == 1
    assert method == "heuristic"
    assert warning and "boom" in warning


def test_single_chunk_ollama_dedupes_overlapping_picks_and_sorts_best_first(monkeypatch):
    monkeypatch.setattr(config, "resolve_ai_provider", lambda: "ollama")
    words = [TimedWord(f"line{i}.", i * 5.0, i * 5.0 + 4.5) for i in range(40)]  # 200s total, 1 chunk

    # Simulate Ollama returning two overlapping late clips + two distinct earlier clips
    def _fake_ollama(prompt, settings, **kwargs):
        assert "Video title: Boss Fight" in prompt
        assert "Clips must not overlap" in prompt
        assert "00:00-" in prompt
        return {"clips": [
            {"start_line": 34, "end_line": 39, "title": "Late A", "hook": "No way", "score": 88, "reason": "r", "description": "d", "hashtags": ["shorts"]},
            {"start_line": 35, "end_line": 39, "title": "Late B (dup)", "hook": "I failed", "score": 82, "reason": "r", "description": "d", "hashtags": ["shorts"]},
            {"start_line": 4, "end_line": 10, "title": "Early setup", "hook": "Watch", "score": 91, "reason": "r", "description": "d", "hashtags": ["shorts"]},
            {"start_line": 18, "end_line": 24, "title": "Mid climax", "hook": "Run!", "score": 85, "reason": "r", "description": "d", "hashtags": ["shorts"]},
        ]}

    monkeypatch.setattr(selector, "_call_ollama", _fake_ollama)
    picks, method, warning = selector.select_clips_with_meta(
        words, clip_count=3, min_len=30, max_len=60, title="Boss Fight"
    )
    assert method == "ollama" and warning is None
    assert len(picks) == 3
    # Best score first, zero duplicates / overlaps
    assert [p.score for p in picks] == [91, 88, 85]
    assert [p.title for p in picks] == ["Early setup", "Late A", "Mid climax"]
    for i in range(len(picks)):
        for j in range(i + 1, len(picks)):
            assert picks[i].end <= picks[j].start or picks[i].start >= picks[j].end


def test_ollama_request_disables_thinking_and_uses_schema(monkeypatch):
    captured = {}

    class _Resp:
        status_code = 200
        def raise_for_status(self): pass
        def json(self): return {"message": {"content": '{"clips": []}'}}

    def _fake_post(url, json=None, **kwargs):
        if "/api/chat" in url:
            captured["payload"] = json
        return _Resp()

    import requests
    monkeypatch.setattr(requests, "post", _fake_post)
    monkeypatch.setattr("cliphell.setup_check._ensure_ollama_running", lambda *a, **k: True)
    selector._call_ollama("test prompt", config.load_runtime_settings())
    assert captured["payload"]["think"] is False
    assert isinstance(captured["payload"]["format"], dict)
    assert captured["payload"]["format"]["type"] == "object"


def test_config_invalid_values_and_precedence(monkeypatch):
    monkeypatch.setenv("WHISPER_MODEL", "not-a-model")
    monkeypatch.setenv("WHISPER_DEVICE", "tpu")
    monkeypatch.setenv("WHISPER_BEAM_SIZE", "99")
    monkeypatch.setenv("OLLAMA_CTX", "bad")
    s = config.load_runtime_settings()
    assert s.whisper_model == config.DEFAULT_WHISPER_MODEL
    assert s.whisper_device == "auto"
    assert s.whisper_beam_size == 5
    assert s.ollama_ctx == 8192

    for k in ("AI_PROVIDER", "GEMINI_API_KEY", "GOOGLE_API_KEY", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "cl-test")
    assert config.resolve_ai_provider() == "claude"
    monkeypatch.setenv("GEMINI_API_KEY", "gm-test")
    assert config.resolve_ai_provider() == "gemini"


def test_api_validation_and_zip_includes_thumbnails(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "JOBS_DIR", tmp_path / "jobs")
    config.JOBS_DIR.mkdir(parents=True, exist_ok=True)
    client = TestClient(api.app)

    assert client.get("/api/jobs/bad-id").status_code == 400
    assert client.get("/api/jobs/deadbeef99").status_code == 404

    job = api._new_job_record("https://youtube.com/watch?v=1", "Vid", {"url": "x"})
    jid = job["id"]
    jdir = config.JOBS_DIR / jid
    (jdir / "clip_01.mp4").write_bytes(b"video-bytes")
    (jdir / "clip_01_thumb.jpg").write_bytes(b"jpg-bytes")
    job["clips"] = [{"index": 0, "filename": "clip_01.mp4", "title": "T", "start": 0, "end": 5}]
    job["status"] = "ready"
    api._save_job(job)

    assert client.post(f"/api/jobs/{jid}/clips/0/edit", json={"start": 10, "end": 5}).status_code == 400

    rz = client.get(f"/api/jobs/{jid}/zip")
    assert rz.status_code == 200
    with zipfile.ZipFile(io.BytesIO(rz.content)) as zf:
        assert set(zf.namelist()) == {"clip_01.mp4", "clip_01_thumb.jpg"}

    assert client.delete(f"/api/jobs/{jid}/clips/0").status_code == 200
    assert not (jdir / "clip_01.mp4").exists()
    assert not (jdir / "clip_01_thumb.jpg").exists()


def test_reframing_odd_dimensions_and_aspects():
    rect = PixelRect(3, 5, 1001, 701).clamped(1920, 1080)
    assert rect.x % 2 == 0 and rect.y % 2 == 0
    assert rect.w % 2 == 0 and rect.h % 2 == 0

    for aspect, (ew, eh) in reframing.ASPECT_SIZES.items():
        fg, _ = reframing.build_filter_graph("fit", 1920, 1080, ew, eh, cam_rect=None, speaker_x=0.5)
        assert f"scale={ew}:{eh}" in fg

    # Unknown layout falls back cleanly to fit
    assert reframing.resolve_layout("bogus_layout", [], 1920, 1080, 1080, 1920)[0] == "fit"
    # Silent trim_pauses=True omits [atrim]
    fg_no_a, uses_trim = reframing.build_filter_graph(
        "fill", 1920, 1080, 1080, 1920, cam_rect=None, speaker_x=0.5,
        keep_ranges=[(0.0, 2.0)], has_audio=False,
    )
    assert uses_trim is False
    assert "[atrim]" not in fg_no_a
