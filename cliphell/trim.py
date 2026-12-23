"""Pause and standalone filler-word trimming with clean timeline remapping."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Sequence

from . import cancel

FILLER_TOKENS: frozenset[str] = frozenset({"uh", "um", "uhm", "umm", "erm", "er"})
SILENCE_DB: int = -35
MIN_SILENCE_SEC: float = 0.6
EDGE_PADDING_SEC: float = 0.15
MIN_FILLER_SEC: float = 0.1
MIN_SCRAP_SEC: float = 0.5
MAX_REMOVAL_RATIO: float = 0.5

_RE_START = re.compile(r"silence_start:\s*(-?[\d.]+)")
_RE_END = re.compile(r"silence_end:\s*(-?[\d.]+)")


@dataclass(frozen=True)
class TimedWord:
    text: str
    start: float
    end: float


def parse_silencedetect(log_text: str, clip_duration: float) -> list[tuple[float, float]]:
    """Extract (start, end) silence intervals clamped to [0, clip_duration]."""
    intervals: list[tuple[float, float]] = []
    open_start: Optional[float] = None
    for line in log_text.splitlines():
        m_start = _RE_START.search(line)
        if m_start:
            try:
                open_start = max(0.0, float(m_start.group(1)))
            except ValueError:
                open_start = None
            continue
        m_end = _RE_END.search(line)
        if m_end and open_start is not None:
            try:
                end_t = min(clip_duration, float(m_end.group(1)))
                if end_t > open_start:
                    intervals.append((round(open_start, 3), round(end_t, 3)))
            except ValueError:
                pass
            open_start = None
    if open_start is not None and open_start < clip_duration:
        intervals.append((round(open_start, 3), round(clip_duration, 3)))
    return intervals


def detect_audio_silences(video_path: Path, start: float, end: float) -> list[tuple[float, float]]:
    duration = max(0.0, end - start)
    proc = cancel.run_managed([
        "ffmpeg", "-hide_banner", "-nostats",
        "-ss", f"{start:.3f}",
        "-t", f"{duration:.3f}",
        "-i", str(video_path),
        "-vn",
        "-af", f"silencedetect=n={SILENCE_DB}dB:d={MIN_SILENCE_SEC}",
        "-f", "null", "-",
    ])
    return parse_silencedetect(proc.stderr or "", duration)


def find_standalone_fillers(
    words: Sequence[TimedWord], clip_start: float
) -> list[tuple[float, float]]:
    """Return clip-relative ranges for clearly isolated filler words."""
    spans: list[tuple[float, float]] = []
    for idx, word in enumerate(words):
        cleaned = word.text.lower().strip(".,!?;:\"'()")
        if cleaned not in FILLER_TOKENS:
            continue
        if (word.end - word.start) < MIN_FILLER_SEC:
            continue
        prev_end = words[idx - 1].end if idx > 0 else float("-inf")
        next_start = words[idx + 1].start if idx + 1 < len(words) else float("inf")
        if prev_end > word.start or next_start < word.end:
            continue
        spans.append((round(word.start - clip_start, 3), round(word.end - clip_start, 3)))
    return spans


def compute_keep_ranges(
    clip_duration: float,
    cuts: Iterable[tuple[float, float]],
    padding: float = EDGE_PADDING_SEC,
) -> list[tuple[float, float]]:
    """Invert padded/merged cut intervals into sorted keep intervals."""
    padded: list[list[float]] = []
    for raw_s, raw_e in sorted(cuts):
        s = max(0.0, raw_s)
        e = min(clip_duration, raw_e)
        if e <= s:
            continue
        s_adj = s if s <= 0.0 else s + padding
        e_adj = e if e >= clip_duration else e - padding
        if e_adj > s_adj:
            padded.append([s_adj, e_adj])

    merged: list[list[float]] = []
    for s, e in padded:
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])

    keep: list[tuple[float, float]] = []
    cursor = 0.0
    for s, e in merged:
        if s > cursor:
            keep.append((round(cursor, 3), round(s, 3)))
        cursor = max(cursor, e)
    if cursor < clip_duration:
        keep.append((round(cursor, 3), round(clip_duration, 3)))
    return keep


def map_time(t: float, keep_ranges: Sequence[tuple[float, float]]) -> Optional[float]:
    """Map clip-relative timestamp onto the shortened timeline."""
    dropped = 0.0
    last_end = 0.0
    for s, e in keep_ranges:
        dropped += s - last_end
        if s <= t <= e:
            return round(t - dropped, 3)
        last_end = e
    return None


def remap_transcript(
    words: Sequence[TimedWord],
    clip_start: float,
    keep_ranges: Sequence[tuple[float, float]],
) -> list[TimedWord]:
    remapped: list[TimedWord] = []
    for w in words:
        ws = w.start - clip_start
        we = w.end - clip_start
        overlaps = [(max(ws, s), min(we, e)) for s, e in keep_ranges if ws < e and we > s]
        if not overlaps:
            continue
        new_start = map_time(overlaps[0][0], keep_ranges)
        new_end = map_time(overlaps[-1][1], keep_ranges)
        if new_start is None or new_end is None:
            continue
        remapped.append(TimedWord(w.text, new_start, max(new_end, new_start + 0.05)))
    return remapped


def ffmpeg_select_expression(keep_ranges: Sequence[tuple[float, float]]) -> str:
    return "+".join(f"between(t,{s:.3f},{e:.3f})" for s, e in keep_ranges)


def plan_trim(
    video_path: Path,
    words: Sequence[TimedWord],
    start: float,
    end: float,
) -> Optional[list[tuple[float, float]]]:
    """Build keep ranges for a clip, or return None if trimming should be skipped."""
    duration = round(max(0.0, end - start), 3)
    if duration <= 0:
        return None
    clip_words = [w for w in words if w.end > start and w.start < end]
    cuts = detect_audio_silences(video_path, start, end) + find_standalone_fillers(clip_words, start)
    keep = compute_keep_ranges(duration, cuts)

    rel_spans = [(w.start - start, w.end - start) for w in clip_words]
    filtered: list[tuple[float, float]] = []
    for s, e in keep:
        has_speech = any(ws < e and we > s for ws, we in rel_spans)
        if (e - s) >= MIN_SCRAP_SEC or s == 0.0 or e >= duration or has_speech:
            filtered.append((s, e))

    kept_total = sum(e - s for s, e in filtered)
    if not filtered or filtered == [(0.0, duration)]:
        return None
    if kept_total < (1.0 - MAX_REMOVAL_RATIO) * duration:
        return None
    return filtered
