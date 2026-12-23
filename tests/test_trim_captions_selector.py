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
