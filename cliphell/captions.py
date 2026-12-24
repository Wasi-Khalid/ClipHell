"""Offline caption styling, keyword highlighting, emoji hints, and ASS generation."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Optional, Sequence

from . import config
from .trim import TimedWord

CAPTION_STYLES: dict[str, dict] = {
    "yellow": {
        "label": "Bold Yellow",
        "font": "Arial Black",
        "font_file": None,
        "size": 92,
        "active_ass": "&H00F6FF&",
        "css": "#FFF600",
        "upper": True,
        "outline": 7,
        "reveal": False,
        "v_pos": 0.78,
    },
    "green": {
        "label": "Green Pop",
        "font": "Arial Black",
        "font_file": None,
        "size": 92,
        "active_ass": "&H5CFF4D&",
        "css": "#4DFF5C",
        "upper": True,
        "outline": 7,
        "reveal": False,
        "v_pos": 0.78,
    },
    "beast": {
        "label": "Comic",
        "font": "Bangers",
        "font_file": "Bangers-Regular.ttf",
        "size": 150,
        "active_ass": "&H00F6FF&",
        "css": "#FFF600",
        "upper": True,
        "outline": 9,
        "reveal": False,
        "v_pos": 0.78,
    },
    "anton": {
        "label": "Impact",
        "font": "Anton",
        "font_file": "Anton-Regular.ttf",
        "size": 140,
        "active_ass": "&H3B3BFF&",
        "css": "#FF3B3B",
        "upper": True,
        "outline": 7,
        "reveal": False,
        "v_pos": 0.78,
    },
    "bebas": {
        "label": "Tall",
        "font": "Bebas Neue",
        "font_file": "BebasNeue-Regular.ttf",
        "size": 148,
        "active_ass": "&HFFE600&",
        "css": "#00E6FF",
        "upper": True,
        "outline": 6,
        "reveal": False,
        "v_pos": 0.78,
    },
    "clean": {
        "label": "Clean White",
        "font": "Arial",
        "font_file": None,
        "size": 84,
        "active_ass": "&HFFD27A&",
        "css": "#7AD2FF",
        "upper": False,
        "outline": 7,
        "reveal": False,
        "v_pos": 0.78,
    },
    "reveal": {
        "label": "Build-up",
        "font": "Poppins ExtraBold",
        "font_file": "Poppins-ExtraBold.ttf",
        "size": 112,
        "active_ass": "&H00E1FF&",
        "css": "#FFE100",
        "upper": False,
        "outline": 4,
        "reveal": True,
        "v_pos": 0.40,
    },
}

_STOPWORDS: frozenset[str] = frozenset({
    "a", "an", "the", "and", "or", "but", "so", "if", "then", "than", "that", "this",
    "these", "those", "there", "their", "they", "them", "is", "am", "are", "was", "were",
    "be", "been", "being", "have", "has", "had", "do", "does", "did", "will", "would",
    "can", "could", "should", "shall", "may", "might", "must", "i", "me", "my", "we",
    "us", "our", "you", "your", "he", "him", "his", "she", "her", "it", "its", "of", "in",
    "on", "at", "to", "for", "from", "by", "with", "about", "into", "over", "under", "up",
    "down", "out", "off", "as", "just", "like", "really", "very", "also", "because", "yeah",
    "okay", "ok", "um", "uh", "what", "when", "where", "which", "who", "why", "how", "not",
    "no", "yes", "all", "any", "some", "more", "most", "much", "many",
})

_EMPHASIS_WORDS: frozenset[str] = frozenset({
    "never", "always", "best", "worst", "secret", "huge", "insane", "crazy", "free",
    "money", "biggest", "massive", "impossible", "shocking", "dangerous", "instantly",
    "million", "billion", "thousand", "percent", "mistake", "wrong", "truth", "hack",
    "dead", "clutch", "unbelievable", "win", "boss",
})

_EMOJI_MAP: dict[str, str] = {
    "money": "\U0001F4B0", "cash": "\U0001F4B5", "rich": "\U0001F4B0",
    "fire": "\U0001F525", "insane": "\U0001F92F", "crazy": "\U0001F92F",
    "shocking": "\U0001F631", "love": "\u2764\uFE0F", "laugh": "\U0001F602",
    "funny": "\U0001F602", "idea": "\U0001F4A1", "secret": "\U0001F92B",
    "win": "\U0001F3C6", "best": "\U0001F3C6", "goal": "\U0001F3AF",
    "fast": "\u26A1", "warning": "\u26A0\uFE0F", "mistake": "\u274C",
    "wrong": "\u274C", "right": "\u2705", "dead": "\U0001F480",
    "strong": "\U0001F4AA", "rocket": "\U0001F680", "time": "\u23F0",
}

_ALT_KEYWORD_COLORS: tuple[str, ...] = ("&H5CFF4D&", "&H00F6FF&")
_CLEAN_RE = re.compile(r"[^\w$%']+")
_DIGIT_RE = re.compile(r"\d")


def _norm(word: str) -> str:
    return _CLEAN_RE.sub("", word).strip("'")


def score_keyword(word: str) -> int:
    raw = _norm(word)
    low = raw.lower()
    if not low or low in _STOPWORDS:
        return 0
    if _DIGIT_RE.search(low):
        return 5
    if low in _EMPHASIS_WORDS:
        return 4
    pts = min(max(len(low) - 4, 0), 3)
    if len(raw) > 1 and raw.isupper():
        pts += 2
    return pts


def select_keyword_indices(words: Sequence[str], max_items: int = 1, min_score: int = 3) -> list[int]:
    ranked = sorted(
        ((score_keyword(w), i) for i, w in enumerate(words) if score_keyword(w) >= min_score),
        key=lambda pair: (-pair[0], pair[1]),
    )
    return sorted(i for _s, i in ranked[:max_items])


def lookup_emoji(word: str) -> Optional[str]:
    return _EMOJI_MAP.get(_norm(word).lower())


def pick_keyword_color(active_ass: str) -> str:
    return next(c for c in _ALT_KEYWORD_COLORS if c != active_ass)


def format_ass_time(seconds: float) -> str:
    clamped = max(0.0, seconds)
    hrs = int(clamped // 3600)
    mins = int((clamped % 3600) // 60)
    secs = clamped % 60
    return f"{hrs}:{mins:02d}:{secs:05.2f}"


def _escape_ass(text: str) -> str:
    return text.replace("{", "(").replace("}", ")").replace("\\", "")


def _chunk_words(
    words: Sequence[TimedWord],
    group_size: int = 3,
    max_chars: int = 18,
    max_gap: float = 0.6,
) -> list[list[TimedWord]]:
    groups: list[list[TimedWord]] = []
    current: list[TimedWord] = []
    for w in words:
        chars = sum(len(x.text) for x in current) + len(current)
        if current and (
            len(current) >= group_size
            or chars + len(w.text) > max_chars
            or (w.start - current[-1].end) > max_gap
        ):
            groups.append(current)
            current = []
        current.append(w)
        if w.text.endswith((".", "?", "!", ",")):
            groups.append(current)
            current = []
    if current:
        groups.append(current)
    return groups


def build_ass_script(
    words: Sequence[TimedWord],
    out_w: int,
    out_h: int,
    *,
    style_id: str = "yellow",
    highlight_keywords: bool = True,
    use_emoji: bool = False,
    hook_text: str = "",
    y_override: Optional[float] = None,
    hook_top: Optional[int] = None,
) -> str:
    """Create a complete ASS subtitle document for burned-in animated captions."""
    style = CAPTION_STYLES.get(style_id, CAPTION_STYLES["yellow"])
    scale = min(out_w, out_h) / 1080.0 * (1.0 if out_h > out_w else 0.85)
    font_size = max(28, int(round(style["size"] * scale)))
    hook_size = max(34, int(round(64 * scale)))
    outline = max(2, int(round(style["outline"] * scale)))
    active_c = style["active_ass"]
    kw_c = pick_keyword_color(active_c)
    v_pos = y_override if y_override is not None else float(style["v_pos"])
    y_px = int(round(out_h * v_pos))
    x_px = out_w // 2
    margin_lr = max(40, int(round(out_w * 0.065)))
    hook_y = max(40, hook_top - int(round(hook_size * 0.6))) if hook_top is not None else int(round(out_h * 0.12))

    header = "\n".join([
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {out_w}",
        f"PlayResY: {out_h}",
        "WrapStyle: 0",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, "
        "Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: Caption,{style['font']},{font_size},&H00FFFFFF&,&H000000FF&,&H00000000&,&H96000000&,"
        f"-1,0,0,0,100,100,0,0,1,{outline},3,5,{margin_lr},{margin_lr},20,1",
        f"Style: Hook,Arial Black,{hook_size},&H00101010&,&H00101010&,&H00FFFFFF&,&H00FFFFFF&,"
        f"-1,0,0,0,100,100,0,0,3,16,0,8,{margin_lr},{margin_lr},48,1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ])

    events: list[str] = []
    if hook_text.strip():
        raw_hook = hook_text.strip()
        if hook_top is not None:
            hook_words = raw_hook.split()
            if len(hook_words) > 4:
                raw_hook = " ".join(hook_words[:4]).rstrip(",;:-–—")
        clean_hook = _escape_ass(raw_hook.upper())
        events.append(
            f"Dialogue: 2,0:00:00.00,0:00:03.50,Hook,,0,0,0,,"
            f"{{\\an8\\pos({x_px},{hook_y})\\fad(120,250)}}{clean_hook}"
        )

    # Sanitize words: drop pure punctuation tokens and guarantee monotonic non-overlapping times
    clean_words: list[TimedWord] = []
    for w in sorted(words, key=lambda item: (float(item.start), float(item.end))):
        tok = (w.text or "").strip()
        if not tok or not any(ch.isalnum() for ch in tok):
            continue
        ws = max(0.0, float(w.start))
        we = max(ws + 0.04, float(w.end))
        if clean_words and ws < clean_words[-1].start:
            ws = clean_words[-1].start
        if clean_words and we <= ws:
            we = ws + 0.04
        clean_words.append(TimedWord(tok, ws, we))

    # Build raw caption intervals first, then clamp every event strictly so zero overlaps occur
    raw_events: list[tuple[float, float, str]] = []
    for group in _chunk_words(clean_words):
        texts = [_escape_ass(w.text.upper() if style["upper"] else w.text) for w in group]
        kw_set = set(select_keyword_indices([w.text for w in group], max_items=1)) if highlight_keywords else set()
        emo_at: Optional[int] = None
        emo_str: Optional[str] = None
        if use_emoji:
            # Prefer attaching the emoji to the highlighted keyword, falling back to any matching word
            order = sorted(range(len(group)), key=lambda idx: (idx not in kw_set, idx))
            for idx in order:
                em = lookup_emoji(group[idx].text)
                if em:
                    emo_at, emo_str = idx, em
                    break

        for active_idx, word in enumerate(group):
            s_t = max(0.0, float(word.start))
            e_t = (
                max(s_t, float(group[active_idx + 1].start))
                if active_idx + 1 < len(group)
                else max(float(word.end), s_t + 0.18)
            )
            rendered_tokens: list[str] = []
            for j, tok in enumerate(texts):
                if style["reveal"] and j > active_idx:
                    continue
                is_active = j == active_idx
                is_kw = j in kw_set
                if is_active:
                    col = kw_c if is_kw else active_c
                    peak_scale = 118 if is_kw else 110
                    styled = (
                        f"{{\\c{col}\\fscx82\\fscy82\\t(0,95,\\fscx{peak_scale}\\fscy{peak_scale})}}"
                        f"{tok}{{\\c&HFFFFFF&\\fscx100\\fscy100}}"
                    )
                elif is_kw:
                    styled = f"{{\\c{kw_c}\\fscx112\\fscy112}}{tok}{{\\c&HFFFFFF&\\fscx100\\fscy100}}"
                else:
                    styled = tok
                if emo_str and j == emo_at:
                    styled = f"{styled} {emo_str}"
                rendered_tokens.append(styled)
            pop_in = r"{\fscx84\fscy84\t(0,85,\fscx100\fscy100)}" if active_idx == 0 else ""
            raw_events.append((s_t, e_t, f"{{\\an5\\pos({x_px},{y_px})}}{pop_in}{' '.join(rendered_tokens)}"))

    prev_end = 0.0
    for i, (s_t, e_t, payload) in enumerate(raw_events):
        next_start = raw_events[i + 1][0] if i + 1 < len(raw_events) else e_t
        cs = max(s_t, prev_end)
        ce = min(e_t, next_start) if i + 1 < len(raw_events) else e_t
        if ce <= cs + 0.01:
            continue
        prev_end = ce
        events.append(f"Dialogue: 1,{format_ass_time(cs)},{format_ass_time(ce)},Caption,,0,0,0,,{payload}")

    return header + "\n" + "\n".join(events) + "\n"


def write_ass_file(content: str, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def fonts_dir_escaped() -> str:
    return str(config.FONTS_DIR).replace("\\", "/").replace(":", "\\:")
