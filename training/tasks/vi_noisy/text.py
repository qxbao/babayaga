"""Vietnamese diacritics."""

from __future__ import annotations

import re
import unicodedata

# Combining marks for the five tones (huyền, sắc, hỏi, ngã, nặng). Vowel marks (circumflex,
# breve, horn) are the other combining marks and are kept by strip_tones.
TONE_MARKS = {"̀", "́", "̃", "̉", "̣"}

_WORDS_RE = re.compile(r"[^\W\d_]+")


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def strip_all(s: str) -> str:
    """Every diacritic removed, đ -> d."""
    d = unicodedata.normalize("NFD", s.replace("đ", "d").replace("Đ", "D"))
    return nfc("".join(c for c in d if unicodedata.category(c) != "Mn"))


def strip_tones(s: str) -> str:
    """Tone marks removed, vowel marks (ê, ơ, ă, ...) kept."""
    d = unicodedata.normalize("NFD", s)
    return nfc("".join(c for c in d if c not in TONE_MARKS))


def group_key(s: str) -> str:
    """Equal for texts that differ only in diacritics, case or punctuation."""
    return " ".join(re.findall(r"\w+", strip_all(s).lower()))


def diacritic_rate(text: str) -> float:
    """Share of words that carry a diacritic: about 0.7 for ordinary Vietnamese, 0 for
    unaccented Vietnamese or English."""
    words = _WORDS_RE.findall(text)
    if not words:
        return 0.0
    return sum(1 for w in words if strip_all(w) != w) / len(words)
