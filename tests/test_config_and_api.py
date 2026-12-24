import os

from fastapi.testclient import TestClient

from cliphell import config, setup_check
from cliphell.api import app
from cliphell.desktop import DesktopApi


def test_same_origin_middleware_blocks_cross_origin():
    client = TestClient(app)
    resp = client.get("/api/status", headers={"Origin": "https://evil.example"})
    assert resp.status_code == 403


def test_same_origin_allows_matching_origin():
    client = TestClient(app)
    resp = client.get("/api/status", headers={"Origin": "http://testserver"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["ok"] is True
    assert "app_version" in body


def test_index_disables_caching():
    client = TestClient(app)
    resp = client.get("/")
    assert resp.status_code == 200
    cc = resp.headers.get("cache-control", "")
    assert "no-store" in cc
    assert "max-age=0" in cc


def test_config_whisper_lineup_and_provider_precedence(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "ENV_PATH", tmp_path / ".env")
    for k in ("AI_PROVIDER", "GEMINI_API_KEY", "GOOGLE_API_KEY", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        monkeypatch.delenv(k, raising=False)

    assert "distil-small.en" in config.WHISPER_MODELS
    assert "large-v3-turbo" in config.WHISPER_MODELS

    monkeypatch.setenv("GEMINI_API_KEY", "g-test")
    assert config.resolve_ai_provider() == "gemini"

    monkeypatch.setenv("AI_PROVIDER", "none")
    assert config.resolve_ai_provider() is None

    updated = config.update_settings(whisper_model="small.en", whisper_beam_size=3, ai_provider="auto")
    assert updated["whisper_model"] == "small.en"
    assert updated["whisper_beam_size"] == 3
    assert updated["active_provider"] == "gemini"


def test_desktop_suggested_filename_preserves_extensions():
    assert DesktopApi._suggested_filename("/media/abc/clip_01.mp4", "download") == "clip_01.mp4"
    assert DesktopApi._suggested_filename("/media/abc/clip_01_thumb.jpg", "") == "clip_01_thumb.jpg"
    assert DesktopApi._suggested_filename("/api/jobs/abc/zip", "download") == "cliphell-clips.zip"
    assert DesktopApi._suggested_filename("/media/abc/out", "my_clip") == "my_clip.mp4"


def test_setup_check_structure():
    env = setup_check.check_environment()
    for key in ("ready", "ffmpeg", "js_runtime", "whisper", "cuda", "ai", "task"):
        assert key in env


def test_cancel_and_delete_job_does_not_resurrect(monkeypatch, tmp_path):
    from cliphell import api

    monkeypatch.setattr(config, "JOBS_DIR", tmp_path / "jobs")
    config.JOBS_DIR.mkdir(parents=True, exist_ok=True)
    job = api._new_job_record("https://youtube.com/watch?v=test", "Test Video", {"url": "x"})
    jid = job["id"]

    client = TestClient(app)
    r_cancel = client.post(f"/api/jobs/{jid}/cancel")
    assert r_cancel.status_code == 200
    r_del = client.delete(f"/api/jobs/{jid}")
    assert r_del.status_code == 200

    # Simulate late worker write after delete — must NOT resurrect the job
    job["status"] = "failed"
    job["message"] = "Late write"
    assert api._save_job(job) is False
    assert all(j["id"] != jid for j in client.get("/api/jobs").json())
    assert not (config.JOBS_DIR / jid / "job.json").exists()
    assert client.get(f"/api/jobs/{jid}").status_code == 404


def test_resolve_win_amd64_wheel_falls_back_when_latest_is_linux_only():
    meta = {
        "urls": [
            {"filename": "nvidia_cublas_cu12-12.9.3.13-py3-none-manylinux_2_27_x86_64.whl", "url": "https://example.com/linux.whl"},
        ],
        "releases": {
            "12.9.0.13": [
                {"filename": "nvidia_cublas_cu12-12.9.0.13-py3-none-win_amd64.whl", "url": "https://example.com/old.whl"},
            ],
            "12.9.2.10": [
                {"filename": "nvidia_cublas_cu12-12.9.2.10-py3-none-win_amd64.whl", "url": "https://example.com/good.whl"},
            ],
            "12.9.10.1": [
                {"filename": "nvidia_cublas_cu12-12.9.10.1-py3-none-win_amd64.whl", "url": "https://example.com/yanked.whl", "yanked": True},
            ],
            "12.9.3.13": [
                {"filename": "nvidia_cublas_cu12-12.9.3.13-py3-none-manylinux_2_27_x86_64.whl", "url": "https://example.com/linux.whl"},
            ],
        },
    }
    assert setup_check._resolve_win_amd64_wheel_url(meta) == "https://example.com/good.whl"


def test_save_webview_cookies_handles_httponly_nsdate_and_rejects_spoof_domain(monkeypatch, tmp_path):
    from cliphell import source

    cookie_path = tmp_path / "youtube_cookies.txt"
    monkeypatch.setattr(config, "COOKIES_PATH", cookie_path)
    rows = [
        {"name": "SID", "value": "abc123", "domain": ".youtube.com", "path": "/", "secure": True, "httponly": True, "expires": "2028-01-01 00:00:00 +0000"},
        {"name": "BAD", "value": "evil", "domain": "evilyoutube.com", "path": "/", "secure": True, "httponly": False, "expires": 0},
        {"name": "PREF", "value": "ok", "domain": ".youtube.com", "path": "/", "secure": False, "httponly": False, "expires": ""},
    ]
    ok, _msg = source.save_webview_cookies(rows)
    assert ok is True
    saved = cookie_path.read_text(encoding="utf-8")
    assert "#HttpOnly_.youtube.com" in saved
    assert "evilyoutube.com" not in saved
    assert "\t0\tPREF\t" not in saved


def test_upload_job_rejects_non_video_extension():
    client = TestClient(app)
    r = client.post(
        "/api/jobs/upload",
        files={"file": ("notes.txt", b"not a video", "text/plain")},
    )
    assert r.status_code == 400


def test_json_job_rejects_inverted_or_negative_ranges():
    client = TestClient(app)
    assert client.post("/api/jobs", json={
        "url": "https://youtube.com/watch?v=test",
        "min_len": 60,
        "max_len": 30,
    }).status_code == 422
    assert client.post("/api/jobs", json={
        "url": "https://youtube.com/watch?v=test",
        "start_time": 20,
        "end_time": 10,
    }).status_code == 422


def test_clear_api_key_aliases(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "ENV_PATH", tmp_path / ".env")
    monkeypatch.setenv("GEMINI_API_KEY", "gemini")
    monkeypatch.setenv("GOOGLE_API_KEY", "google")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "anthropic")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "anthropic-token")

    config.update_settings(clear_gemini=True, clear_claude=True)

    assert "GEMINI_API_KEY" not in os.environ
    assert "GOOGLE_API_KEY" not in os.environ
    assert "ANTHROPIC_API_KEY" not in os.environ
    assert "ANTHROPIC_AUTH_TOKEN" not in os.environ


def test_pad_clip_bounds_enforces_min_and_max_len():
    from cliphell.api import pad_clip_bounds

    # Short 24s pick with 45-60s range extends cleanly to >=45s
    s, e = pad_clip_bounds(100.0, 124.0, [], 500.0, min_len=45.0, max_len=60.0)
    assert 45.0 <= (e - s) <= 60.0

    # Near end of video extends backward so duration still reaches 45s
    s2, e2 = pad_clip_bounds(170.0, 195.0, [], 200.0, min_len=45.0, max_len=60.0)
    assert e2 <= 200.0 and (e2 - s2) >= 45.0

    # Over-long pick is capped at max_len
    s3, e3 = pad_clip_bounds(10.0, 80.0, [], 500.0, min_len=45.0, max_len=60.0)
    assert (e3 - s3) <= 60.0

