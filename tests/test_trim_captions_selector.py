from cliphell import captions, selector, trim
from cliphell.trim import TimedWord


def test_parse_silencedetect_and_keep_ranges():
    log = (
        "[silencedetect @ 0x0] silence_start: 2.0\n"
        "[silencedetect @ 0x0] silence_end: 4.0 | silence_duration: 2.0\n"
    )
    silences = trim.parse_silencedetect(log, clip_duration=10.0)
    assert silences == [(2.0, 4.0)]
    keep = trim.compute_keep_ranges(10.0, silences, padding=0.15)
    assert keep == [(0.0, 2.15), (3.85, 10.0)]


def test_standalone_fillers_ignore_overlapping_speech_and_like():
    words = [
        TimedWord("hello", 0.0, 0.5),
        TimedWord("uh", 0.7, 1.0),
        TimedWord("like", 1.2, 1.5),
        TimedWord("um", 1.4, 1.8),  # overlaps "like"
        TimedWord("world", 2.0, 2.5),
    ]
    spans = trim.find_standalone_fillers(words, clip_start=0.0)
    assert spans == [(0.7, 1.0)]


def test_remap_transcript_shifts_words_after_cut():
    words = [TimedWord("hi", 0.2, 0.6), TimedWord("there", 4.2, 4.8)]
    keep = [(0.0, 2.0), (4.0, 8.0)]
    remapped = trim.remap_transcript(words, clip_start=0.0, keep_ranges=keep)
    assert len(remapped) == 2
    assert remapped[0].start == 0.2
    assert remapped[1].start == 2.2


def test_all_seven_caption_styles_and_keywords():
    expected = {"yellow", "green", "beast", "anton", "bebas", "clean", "reveal"}
    assert set(captions.CAPTION_STYLES.keys()) == expected
    assert captions.score_keyword("the") == 0
    assert captions.score_keyword("100") == 5
    assert captions.lookup_emoji("money") is not None

    words = [TimedWord("We", 0.0, 0.3), TimedWord("won", 0.3, 0.6), TimedWord("100%", 0.6, 1.0)]
    for style_id in expected:
        ass = captions.build_ass_script(words, 1080, 1920, style_id=style_id, use_emoji=True, hook_text="WAIT")
        assert "[Events]" in ass
        assert "Dialogue:" in ass
        assert "WAIT" in ass


def test_heuristic_selector_respects_bounds_and_timeframe(monkeypatch):
    monkeypatch.setattr(selector.config, "resolve_ai_provider", lambda: None)
    words = []
    t = 0.0
    for i in range(120):
        words.append(TimedWord(f"word{i}" if i % 10 else "insane!", t, t + 0.5))
        t += 0.5
    picks = selector.select_clips(words, clip_count=2, min_len=15.0, max_len=25.0, start_time=5.0, end_time=55.0)
    assert 1 <= len(picks) <= 2
    for p in picks:
        assert p.start >= 5.0
        assert p.end <= 55.0
        assert 15.0 <= (p.end - p.start) <= 25.5


def test_ai_partial_picks_backfill_to_requested_count(monkeypatch):
    from cliphell import config

    words = []
    t = 0.0
    for i in range(45):
        words.append(TimedWord(f"Word{i}.", t, t + 2.5))
        t += 3.0

    monkeypatch.setattr(config, "resolve_ai_provider", lambda: "ollama")
    monkeypatch.setattr(
        selector,
        "_call_ollama_chunked",
        lambda sentences, *a, **kw: [
            selector.ClipCandidate(start=0.0, end=20.0, title="Pick 1", hook="Watch", score=92, reason="r", description="d", hashtags=["shorts"]),
            selector.ClipCandidate(start=35.0, end=55.0, title="Pick 2", hook="Boom", score=88, reason="r", description="d", hashtags=["shorts"]),
        ],
    )
    picks, method, _warn = selector.select_clips_with_meta(words, clip_count=3, min_len=15.0, max_len=25.0)
    assert method == "ollama"
    assert len(picks) == 3
    ordered = sorted(picks, key=lambda c: c.start)
    for a, b in zip(ordered, ordered[1:]):
        assert a.end <= b.start


def test_gemini_and_claude_api_requests_include_system_prompt_and_schema(monkeypatch):
    from cliphell import config

    captured = []

    class _FakeResp:
        def __init__(self, payload):
            self._payload = payload

        def raise_for_status(self):
            return None

        def json(self):
            return self._payload

    def _fake_post(url, headers=None, json=None, timeout=None, **kw):
        captured.append((url, headers or {}, json or {}))
        if "generativelanguage.googleapis.com" in url:
            return _FakeResp({"candidates": [{"content": {"parts": [{"text": '{"clips":[{"start_line":0,"end_line":2,"title":"T","hook":"H","score":85,"reason":"R","description":"D","hashtags":["shorts"]}]}'}]}}]})
        return _FakeResp({"stop_reason": "end_turn", "content": [{"type": "text", "text": '{"clips":[{"start_line":0,"end_line":2,"title":"T","hook":"H","score":85,"reason":"R","description":"D","hashtags":["shorts"]}]}'}]})

    monkeypatch.setattr(selector.requests, "post", _fake_post)
    monkeypatch.setenv("GEMINI_API_KEY", "test-gem-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-claude-key")
    settings = config.load_runtime_settings()

    g = selector._call_gemini("pick clips", settings)
    c = selector._call_claude("pick clips", settings)
    assert len(g["clips"]) == 1 and len(c["clips"]) == 1

    g_url, g_hdr, g_body = captured[0]
    assert g_hdr["x-goog-api-key"] == "test-gem-key"
    assert "systemInstruction" in g_body
    assert g_body["generationConfig"]["responseSchema"] == selector._PICKS_SCHEMA

    c_url, c_hdr, c_body = captured[1]
    assert c_hdr["x-api-key"] == "test-claude-key"
    assert c_body["system"] == selector._EDITOR_SYSTEM
    assert c_body["max_tokens"] == 4096


def test_hook_cleaner_strips_filler_stutters_and_dangling_pronouns():
    assert selector._make_short_hook("Gosh, you know, she") == ""
    assert selector._make_short_hook("I mean, I mean, I mean") == ""
    assert selector._make_short_hook("Yeah, well, run now!") == "run now!"
    assert selector._make_short_hook("pawning, pawning guy") == "pawning, guy"
    assert selector._make_short_hook("A mysterious phone call between") == "A mysterious phone call"
    assert selector._make_short_hook("Someone claims to have") == "Someone claims"
    assert selector._pick_best_hook(["What's that?", "He missed the final shot!"]) == "He missed the final shot!"


def test_ass_events_never_overlap_even_with_bad_transcript_timestamps():
    bad_words = [
        TimedWord("cruises.", 1.13, 1.45),
        TimedWord("to", 1.09, 1.34),
        TimedWord(".", 2.09, 3.09),
        TimedWord("for", 1.45, 1.61),
        TimedWord("now!", 1.55, 2.10),
    ]
    script = captions.build_ass_script(bad_words, 1080, 1920, style_id="clean")

    def _sec(ts: str) -> float:
        h, m, s = ts.split(":")
        return int(h) * 3600 + int(m) * 60 + float(s)

    spans = []
    for line in script.splitlines():
        if line.startswith("Dialogue: 1,"):
            parts = line.split(",", 3)
            spans.append((_sec(parts[1]), _sec(parts[2])))
    assert len(spans) >= 2
    for (s1, e1), (s2, e2) in zip(spans, spans[1:]):
        assert e1 <= s2 + 1e-6, f"Overlapping ASS caption events: {(s1, e1)} vs {(s2, e2)}"


