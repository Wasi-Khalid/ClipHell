"""Lightweight single-pass audio excitement / loudness peak detector."""
from __future__ import annotations

import math
import subprocess
from pathlib import Path
from typing import Sequence

import numpy as np

from . import cancel

_SAMPLE_RATE = 8000


def detect_loudness_peaks_from_pcm(
    samples: np.ndarray,
    sample_rate: int = _SAMPLE_RATE,
    *,
    window_sec: float = 1.0,
    min_db: float = -28.0,
    std_mult: float = 1.25,
    min_gap_sec: float = 6.0,
    max_peaks: int = 24,
) -> list[tuple[float, float]]:
    """Compute (time_sec, intensity_0_to_1) for local RMS loudness spikes."""
    if samples.size == 0 or sample_rate <= 0:
        return []
    win = max(1, int(round(sample_rate * window_sec)))
    n_wins = samples.size // win
    if n_wins < 3:
        return []
    trimmed = samples[: n_wins * win].reshape(n_wins, win).astype(np.float32)
    rms = np.sqrt(np.mean(trimmed * trimmed, axis=1) + 1e-12)
    db = 20.0 * np.log10(np.maximum(rms, 1e-6))

    med = float(np.median(db))
    std = float(np.std(db))
    thresh = max(min_db, med + std_mult * max(std, 2.0))
    span = max(3.0, float(np.max(db)) - thresh + 3.0)

    raw: list[tuple[float, float, float]] = []
    for i in range(n_wins):
        val = float(db[i])
        if val < thresh:
            continue
        is_local = (i == 0 or val >= float(db[i - 1])) and (i == n_wins - 1 or val >= float(db[i + 1]))
        if not is_local:
            continue
        intensity = max(0.1, min(1.0, (val - thresh) / span + 0.25))
        t_sec = round((i + 0.5) * window_sec, 1)
        raw.append((val, t_sec, round(intensity, 2)))

    # Keep strongest peaks by actual dB level separated by at least min_gap_sec
    raw.sort(key=lambda item: item[0], reverse=True)
    kept: list[tuple[float, float]] = []
    for _val, t_sec, intensity in raw:
        if all(abs(t_sec - kt) >= min_gap_sec for kt, _ki in kept):
            kept.append((t_sec, intensity))
            if len(kept) >= max_peaks:
                break
    return sorted(kept, key=lambda item: item[0])


def analyze_audio_peaks(
    video_path: Path,
    *,
    max_duration_sec: float = 4 * 3600.0,
) -> list[tuple[float, float]]:
    """Decode audio as mono 8 kHz PCM via ffmpeg pipe and locate excitement spikes."""
    if not video_path.is_file():
        return []
    cmd = [
        "ffmpeg", "-v", "error",
        "-t", f"{max_duration_sec:.1f}",
        "-i", str(video_path),
        "-vn", "-ac", "1", "-ar", str(_SAMPLE_RATE),
        "-f", "s16le", "-",
    ]
    proc = cancel.run_managed_bytes(cmd) if hasattr(cancel, "run_managed_bytes") else None
    if proc is None:
        raw_proc = cancel.track_popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        chunks: list[bytes] = []
        try:
            assert raw_proc.stdout is not None
            while True:
                cancel.raise_if_cancelled()
                buf = raw_proc.stdout.read(65536)
                if not buf:
                    break
                chunks.append(buf)
        finally:
            cancel.untrack_popen(raw_proc)
            if raw_proc.stdout:
                raw_proc.stdout.close()
            raw_proc.wait()
        if raw_proc.returncode != 0:
            return []
        payload = b"".join(chunks)
    else:
        payload = proc
    if len(payload) < _SAMPLE_RATE * 2:
        return []
    pcm = np.frombuffer(payload, dtype="<i2").astype(np.float32) / 32768.0
    if not math.isfinite(float(np.mean(np.abs(pcm)))):
        return []
    return detect_loudness_peaks_from_pcm(pcm, _SAMPLE_RATE)


def peaks_in_range(
    peaks: Sequence[tuple[float, float]],
    start: float,
    end: float,
) -> list[tuple[float, float]]:
    """Return all loudness peaks falling inside [start, end]."""
    return [(t, v) for t, v in peaks if start <= t <= end]
