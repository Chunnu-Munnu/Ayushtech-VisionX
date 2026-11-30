"""Script helpers: IAST <-> Devanagari and accent-free normalisation for lexical search."""
from __future__ import annotations

import re
import unicodedata

try:
    from indic_transliteration import sanscript
except ImportError:  # pragma: no cover - optional at runtime
    sanscript = None


def iast_to_devanagari(text: str) -> str:
    if not text:
        return ""
    if sanscript is None:
        return ""
    t = text.replace(" / ", " । ").replace("'", "'")
    return sanscript.transliterate(t, sanscript.IAST, sanscript.DEVANAGARI)


def devanagari_to_iast(text: str) -> str:
    if sanscript is None or not text:
        return text
    return sanscript.transliterate(text, sanscript.DEVANAGARI, sanscript.IAST)


_DEVANAGARI = re.compile(r"[ऀ-ॿ]")


def has_devanagari(text: str) -> bool:
    return bool(_DEVANAGARI.search(text or ""))


def fold(text: str) -> str:
    """Lower-case, strip diacritics and hyphens: 'Kṣīra-pāka' -> 'ksirapaka'.

    Used for BM25 tokens and lexicon matching so that 'ksira', 'kṣīra' and 'Kshira'
    (after the 'sh'->'s' rule below) meet in the same form.
    """
    t = unicodedata.normalize("NFD", text.lower())
    t = "".join(c for c in t if unicodedata.category(c) != "Mn")
    t = t.replace("-", "").replace("'", "").replace("’", "")
    return t


def fold_variant(text: str) -> str:
    """Further fold popular English spellings of Sanskrit words onto IAST-folded forms."""
    t = fold(text)
    t = t.replace("ksh", "ks").replace("sh", "s").replace("ch", "c").replace("aa", "a")
    t = t.replace("ee", "i").replace("oo", "u").replace("w", "v")
    return t


TOKEN = re.compile(r"[a-z0-9ऀ-ॿ]+")


def tokens(text: str) -> list[str]:
    return TOKEN.findall(fold_variant(text))
