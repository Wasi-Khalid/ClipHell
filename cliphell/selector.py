"""Moment selection using local Ollama, Gemini, Claude, or heuristic fallback."""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Optional, Sequence

import requests

from . import config
from .trim import TimedWord


@dataclass(frozen=True)
class SentenceSpan:
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class ClipCandidate:
    start: float
    end: float
    title: str
    hook: str
    score: int
    reason: str
    description: str
    hashtags: list[str]


def group_sentences(words: Sequence[TimedWord], max_words: int = 24, max_gap: float = 1.1) -> list[SentenceSpan]:
    """Group word-level timings into readable sentence spans."""
    sentences: list[SentenceSpan] = []
    buf: list[TimedWord] = []
    for w in words:
        if buf and (w.start - buf[-1].end > max_gap or len(buf) >= max_words):
            sentences.append(SentenceSpan(buf[0].start, buf[-1].end, " ".join(x.text for x in buf)))
            buf = []
        buf.append(w)
        if buf and buf[-1].text.endswith((".", "!", "?")):
            sentences.append(SentenceSpan(buf[0].start, buf[-1].end, " ".join(x.text for x in buf)))
            buf = []
    if buf:
        sentences.append(SentenceSpan(buf[0].start, buf[-1].end, " ".join(x.text for x in buf)))
    return sentences


def filter_timeframe(
    sentences: Sequence[SentenceSpan],
    start_time: Optional[float],
    end_time: Optional[float],
) -> list[SentenceSpan]:
    out: list[SentenceSpan] = []
    for s in sentences:
        if start_time is not None and s.end <= start_time:
            continue
        if end_time is not None and s.start >= end_time:
            continue
        out.append(s)
    return out


_ENERGY_WORDS = frozenset({
    "insane", "crazy", "never", "always", "secret", "biggest", "worst", "best",
    "shocking", "money", "win", "clutch", "dead", "omg", "wait", "no", "way",
    "unbelievable", "stop", "listen", "truth", "hack", "mistake",
})


def _score_window_text(text: str, duration: float, min_len: float, max_len: float) -> int:
    tokens = re.findall(r"[A-Za-z0-9']+", text.lower())
    if not tokens:
        return 0
    word_rate = len(tokens) / max(1.0, duration)
    energy_hits = sum(1 for t in tokens if t in _ENERGY_WORDS)
    digits = sum(1 for ch in text if ch.isdigit())
    punct = text.count("!") + text.count("?")
    target_mid = (min_len + max_len) / 2.0
    len_penalty = abs(duration - target_mid) / max(1.0, target_mid)
    raw = 50 + min(20, energy_hits * 5) + min(12, punct * 4) + min(8, digits * 2) + min(10, int(word_rate * 2.5))
    return max(10, min(99, int(round(raw - len_penalty * 15))))


def select_heuristic(
    sentences: Sequence[SentenceSpan],
    clip_count: int = 3,
    min_len: float = 30.0,
    max_len: float = 60.0,
) -> list[ClipCandidate]:
    if not sentences:
        return []
    candidates: list[ClipCandidate] = []
    n = len(sentences)
    for i in range(n):
        start_t = sentences[i].start
        text_parts: list[str] = []
        for j in range(i, n):
            text_parts.append(sentences[j].text)
            dur = sentences[j].end - start_t
            if dur > max_len:
                break
            if dur >= min_len or (j == n - 1 and dur >= min(10.0, min_len)):
                joined = " ".join(text_parts)
                score = _score_window_text(joined, dur, min_len, max_len)
                headline = " ".join(sentences[i].text.split()[:7]).strip(" ,.;:") or "Highlight"
                candidates.append(ClipCandidate(
                    start=round(start_t, 2),
                    end=round(sentences[j].end, 2),
                    title=headline,
                    hook=headline,
                    score=score,
                    reason="Strong pacing and engagement cues",
                    description=joined[:200],
                    hashtags=["shorts", "clips", "gaming"],
                ))
    # Fallback if transcript is shorter than min_len
    if not candidates:
        s0, s_last = sentences[0], sentences[-1]
        headline = " ".join(s0.text.split()[:7]).strip(" ,.;:") or "Highlight"
        return [ClipCandidate(
            start=round(s0.start, 2),
            end=round(s_last.end, 2),
            title=headline,
            hook=headline,
            score=60,
            reason="Full available segment",
            description=" ".join(s.text for s in sentences)[:200],
            hashtags=["shorts", "clips"],
        )]

    candidates.sort(key=lambda c: c.score, reverse=True)
    chosen: list[ClipCandidate] = []
    for cand in candidates:
        if len(chosen) >= clip_count:
            break
        overlaps = any(not (cand.end <= ex.start or cand.start >= ex.end) for ex in chosen)
        if not overlaps:
            chosen.append(cand)
    return sorted(chosen, key=lambda c: c.start)


def _build_prompt(
    sentences: Sequence[SentenceSpan],
    clip_count: int,
    min_len: float,
    max_len: float,
    user_prompt: str,
) -> str:
    numbered = "\n".join(
        f"[{i}] ({s.start:.1f}s-{s.end:.1f}s) {s.text}" for i, s in enumerate(sentences)
    )
    focus = f"\nUser focus: {user_prompt.strip()}" if user_prompt.strip() else ""
    return (
        f"You are an expert short-form video editor. Select up to {clip_count} self-contained, "
        f"high-retention moments between {min_len:.0f}s and {max_len:.0f}s long.{focus}\n"
        "Respond strictly with JSON matching:\n"
        '{"clips":[{"start_line":0,"end_line":5,"title":"...","hook":"...","score":88,'
        '"reason":"...","description":"...","hashtags":["shorts"]}]}\n\n'
        f"Transcript:\n{numbered}"
    )


def _extract_json_obj(raw: str) -> dict:
    raw = raw.strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise


def _picks_to_candidates(data: dict, sentences: Sequence[SentenceSpan], clip_count: int) -> list[ClipCandidate]:
    raw_clips = data.get("clips") or []
    out: list[ClipCandidate] = []
    max_idx = len(sentences) - 1
    for item in raw_clips[:clip_count]:
        try:
            si = max(0, min(max_idx, int(item["start_line"])))
            ei = max(si, min(max_idx, int(item["end_line"])))
            score = max(0, min(100, int(item.get("score", 75))))
            tags = [str(t).lstrip("#").strip() for t in (item.get("hashtags") or []) if str(t).strip()]
            out.append(ClipCandidate(
                start=round(sentences[si].start, 2),
                end=round(sentences[ei].end, 2),
                title=str(item.get("title") or "Highlight").strip()[:80],
                hook=str(item.get("hook") or item.get("title") or "").strip()[:100],
                score=score,
                reason=str(item.get("reason") or "").strip()[:200],
                description=str(item.get("description") or "").strip()[:400],
                hashtags=tags[:8],
            ))
        except Exception:
            continue
    return out


def _call_ollama(prompt: str, settings: config.RuntimeSettings) -> dict:
    resp = requests.post(
        f"{settings.ollama_url}/api/chat",
        json={
            "model": settings.ollama_model,
            "messages": [{"role": "user", "content": prompt}],
            "format": "json",
            "stream": False,
            "options": {"num_ctx": settings.ollama_ctx, "temperature": 0.2},
            "keep_alive": 0,
        },
        timeout=180,
    )
    resp.raise_for_status()
    content = resp.json().get("message", {}).get("content", "{}")
    return _extract_json_obj(content)


def _call_gemini(prompt: str, settings: config.RuntimeSettings) -> dict:
    api_key = (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{settings.gemini_model}:generateContent"
    resp = requests.post(
        url,
        params={"key": api_key},
        json={
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 0.2},
        },
        timeout=90,
    )
    resp.raise_for_status()
    text = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
    return _extract_json_obj(text)


def _call_claude(prompt: str, settings: config.RuntimeSettings) -> dict:
    api_key = (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN") or "").strip()
    resp = requests.post(
        "https://api.anthropic.com/v1/messages",
        headers={
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
        json={
            "model": settings.claude_model,
            "max_tokens": 2048,
            "messages": [{"role": "user", "content": prompt}],
        },
        timeout=90,
    )
    resp.raise_for_status()
    text = resp.json()["content"][0]["text"]
    return _extract_json_obj(text)


def select_clips(
    words: Sequence[TimedWord],
    *,
    clip_count: int = 3,
    min_len: float = 30.0,
    max_len: float = 60.0,
    prompt: str = "",
    start_time: Optional[float] = None,
    end_time: Optional[float] = None,
) -> list[ClipCandidate]:
    if start_time is not None or end_time is not None:
        words = [
            w for w in words
            if (start_time is None or w.start >= start_time)
            and (end_time is None or w.end <= end_time)
        ]
    sentences = group_sentences(words)
    if not sentences:
        return []

    provider = config.resolve_ai_provider()
    settings = config.load_runtime_settings()
    if provider in ("ollama", "gemini", "claude"):
        ai_prompt = _build_prompt(sentences, clip_count, min_len, max_len, prompt)
        try:
            if provider == "ollama":
                data = _call_ollama(ai_prompt, settings)
            elif provider == "gemini":
                data = _call_gemini(ai_prompt, settings)
            else:
                data = _call_claude(ai_prompt, settings)
            picks = _picks_to_candidates(data, sentences, clip_count)
            if picks:
                return picks
        except Exception:
            pass

    return select_heuristic(sentences, clip_count=clip_count, min_len=min_len, max_len=max_len)
