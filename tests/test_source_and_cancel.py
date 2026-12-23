import subprocess
import sys
import threading
import time

import pytest

from cliphell import cancel, source


VALID_COOKIES = "\n".join([
    "# Netscape HTTP Cookie File",
    ".youtube.com\tTRUE\t/\tTRUE\t2147483647\tSID\tsecret-sid-value",
    ".youtube.com\tTRUE\t/\tTRUE\t2147483647\tLOGIN_INFO\tlogin-info-value",
]) + "\n"


def test_cookie_validation_accepts_valid_session():
    ok, _msg = source.validate_cookies_text(VALID_COOKIES)
    assert ok is True


def test_cookie_validation_rejects_oversize_google_only_and_garbage():
    big = "x" * (source.MAX_COOKIES_BYTES + 10)
    assert source.validate_cookies_text(big)[0] is False

    google_only = "# Netscape HTTP Cookie File\n.google.com\tTRUE\t/\tTRUE\t2147483647\tSID\tabc\n"
    assert source.validate_cookies_text(google_only)[0] is False

    assert source.validate_cookies_text("not a cookie file")[0] is False


def test_filter_youtube_netscape_strips_unrelated_domains():
    mixed = "\n".join([
        "# Netscape HTTP Cookie File",
        ".example.com\tTRUE\t/\tFALSE\t2147483647\tfoo\tbar",
        ".youtube.com\tTRUE\t/\tTRUE\t2147483647\tSID\tvalue123",
    ])
    filtered = source.filter_youtube_netscape(mixed)
    assert "example.com" not in filtered
    assert "youtube.com" in filtered
    assert source.validate_cookies_text(filtered)[0] is True


def test_pick_english_caption_track_and_parse_json3():
    tracks = {
        "es": [{"ext": "json3", "url": "https://example.com/es"}],
        "en-US": [{"ext": "json3", "url": "https://example.com/en-us"}],
    }
    picked = source.pick_english_caption_track(tracks)
    assert picked == ("en-US", "https://example.com/en-us")

    payload = {
        "events": [
            {"tStartMs": 1000, "dDurationMs": 2000, "segs": [{"utf8": "hello world"}]},
        ]
    }
    words = source.parse_json3_words(payload)
    assert [w.text for w in words] == ["hello", "world"]
    assert words[0].start == 1.0
    assert words[-1].end == pytest.approx(3.0, abs=0.01)


def test_cancel_terminates_running_subprocess():
    job_id = "deadbeef01"
    errors: list[Exception] = []

    def _runner():
        tok = cancel.bind_job(job_id)
        try:
            cancel.run_managed([sys.executable, "-c", "import time; time.sleep(15)"])
        except Exception as exc:
            errors.append(exc)
        finally:
            cancel.unbind_job(tok, job_id)

    t = threading.Thread(target=_runner)
    t.start()
    time.sleep(0.25)
    killed = cancel.cancel_job(job_id)
    t.join(timeout=5)
    assert killed >= 1
    assert any(isinstance(e, cancel.JobCancelledError) for e in errors)
