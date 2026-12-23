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


def _chunk_words(words: Sequence[TimedWord], group_size: int = 4) -> list[list[TimedWord]]:
    groups: list[list[TimedWord]] = []
    current: list[TimedWord] = []
    for w in words:
        if current and (len(current) >= group_size or (w.start - current[-1].end) > 0.7):
            groups.append(current)
            current = []
        current.append(w)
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
) -> str:
    """Create a complete ASS subtitle document for burned-in animated captions."""
    style = CAPTION_STYLES.get(style_id, CAPTION_STYLES["yellow"])
    scale = min(out_w, out_h) / 1080.0
    font_size = max(28, int(round(style["size"] * scale)))
    outline = max(2, int(round(style["outline"] * scale)))
    active_c = style["active_ass"]
    kw_c = pick_keyword_color(active_c)
    v_pos = y_override if y_override is not None else float(style["v_pos"])
    y_px = int(round(out_h * v_pos))
    x_px = out_w // 2
    margin_lr = max(40, int(out_w * 0.06))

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
        f"Style: Caption,{style['font']},{font_size},&H00FFFFFF&,&H000000FF&,&H00000000&,&H80000000&,"
        f"-1,0,0,0,100,100,0,0,1,{outline},2,5,{margin_lr},{margin_lr},20,1",
        f"Style: Hook,{style['font']},{max(36, int(font_size * 0.72))},&H00FFFFFF&,&H000000FF&,"
        f"&H00000000&,&HA0000000&,-1,0,0,0,100,100,0,0,3,2,0,8,{margin_lr},{margin_lr},48,1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ])

    events: list[str] = []
    if hook_text.strip():
        clean_hook = _escape_ass(hook_text.strip())
        if style["upper"]:
            clean_hook = clean_hook.upper()
        events.append(
            f"Dialogue: 2,0:00:00.00,0:00:03.20,Hook,,0,0,0,,"
            f"{{\\an8\\pos({x_px},{int(out_h * 0.11)})\\fad(120,250)}}{clean_hook}"
        )

    for group in _chunk_words(words, group_size=4):
        texts = [_escape_ass(w.text.upper() if style["upper"] else w.text) for w in group]
        kw_set = set(select_keyword_indices([w.text for w in group], max_items=1)) if highlight_keywords else set()
        emoji_suffix = ""
        if use_emoji:
            for w in group:
                em = lookup_emoji(w.text)
                if em:
                    emoji_suffix = f" {em}"
                    break

        for active_idx, word in enumerate(group):
            ev_start = format_ass_time(word.start)
            ev_end = format_ass_time(
                group[active_idx + 1].start if active_idx + 1 < len(group) else max(word.end, word.start + 0.18)
            )
            rendered_tokens: list[str] = []
            for j, tok in enumerate(texts):
                if style["reveal"] and j > active_idx:
                    continue
                if j == active_idx:
                    rendered_tokens.append(f"{{\\c{active_c}\\fscx108\\fscy108}}{tok}{{\\c&HFFFFFF&\\fscx100\\fscy100}}")
                elif j in kw_set:
                    rendered_tokens.append(f"{{\\c{kw_c}}}{tok}{{\\c&HFFFFFF&}}")
                else:
                    rendered_tokens.append(tok)
            line_body = " ".join(rendered_tokens) + (emoji_suffix if active_idx == len(group) - 1 else "")
            events.append(
                f"Dialogue: 1,{ev_start},{ev_end},Caption,,0,0,0,,"
                f"{{\\an5\\pos({x_px},{y_px})}}{line_body}"
            )

    return header + "\n" + "\n".join(events) + "\n"


def write_ass_file(content: str, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def fonts_dir_escaped() -> str:
    return str(config.FONTS_DIR).replace("\\", "/").replace(":", "\\:")
