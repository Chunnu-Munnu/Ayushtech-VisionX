"""Trilingual term lexicon: detection of Ayurvedic concepts in English, Hindi and IAST text."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import yaml

from .translit import devanagari_to_iast, fold_variant, has_devanagari

LEXICON_PATH = Path(__file__).resolve().parents[1] / "data" / "lexicon" / "terms.yaml"


@dataclass
class Term:
    id: str
    cat: str
    en: list[str] = field(default_factory=list)
    hi: list[str] = field(default_factory=list)
    iast: list[str] = field(default_factory=list)


class Lexicon:
    def __init__(self, terms: list[Term]):
        self.terms = {t.id: t for t in terms}
        # phrase index: folded phrase -> term id (multi-word phrases matched on token windows)
        # a surface form may name several concepts (e.g. Sanskrit 'guru' = the quality 'heavy'
        # and, in diet rules, 'heavy food'), so every index maps to a list of term ids
        self.phrases: dict[tuple[str, ...], list[str]] = {}
        self.stems: dict[str, list[str]] = {}    # folded single-token IAST stems (prefix match)
        self.hi_phrases: list[tuple[str, str]] = []
        for t in terms:
            for p in t.en:
                self.phrases.setdefault(tuple(fold_variant(p).split()), []).append(t.id)
            for p in t.iast:
                f = fold_variant(p)
                self.phrases.setdefault(tuple(f.split()), []).append(t.id)
                if " " not in f and len(f) >= 4:
                    self.stems.setdefault(f, []).append(t.id)
            for p in t.hi:
                self.hi_phrases.append((p, t.id))
        self.hi_phrases.sort(key=lambda x: -len(x[0]))
        self.max_len = max(len(k) for k in self.phrases)
        self._stem_list = sorted(self.stems, key=len, reverse=True)
        # a-stem roots for Sanskrit inflection: ruksa -> ruks matches rukso, ruksena, ruksam
        self._roots: dict[str, list[str]] = {}
        for stem, tids in self.stems.items():
            if stem.endswith("a") and len(stem) >= 5:
                self._roots.setdefault(stem[:-1], []).extend(tids)
        self._root_list = sorted(self._roots, key=len, reverse=True)

    def detect(self, text: str) -> dict[str, list[str]]:
        """Return {term_id: [matched surface strings]} found in text (any script)."""
        found: dict[str, list[str]] = {}
        if not text:
            return found
        if has_devanagari(text):
            for phrase, tid in self.hi_phrases:
                if phrase in text:
                    found.setdefault(tid, []).append(phrase)
            # Sanskrit typed in Devanagari: also match the IAST forms after transliteration
            text = devanagari_to_iast(text)
        toks = re.findall(r"[a-z0-9]+", fold_variant(text))
        i = 0
        while i < len(toks):
            matched = False
            for n in range(min(self.max_len, len(toks) - i), 0, -1):
                key = tuple(toks[i:i + n])
                if key in self.phrases:
                    for tid in self.phrases[key]:
                        found.setdefault(tid, []).append(" ".join(key))
                    i += n
                    matched = True
                    break
            if not matched:
                tok = toks[i]
                # longest IAST stem that prefixes the token (handles Sanskrit inflection and
                # compounds such as ksirena, madhusarpisi). Longest-first avoids madhu<madhura.
                if len(tok) >= 4:
                    first = None
                    for stem in self._stem_list:
                        if tok.startswith(stem) and (len(stem) >= 5 or len(tok) - len(stem) <= 3):
                            for tid in self.stems[stem]:
                                found.setdefault(tid, []).append(tok)
                            first = stem
                            break
                    if first is None:
                        for root in self._root_list:
                            if (tok.startswith(root) and len(tok) > len(root)
                                    and tok[len(root)] in "aeiou" and len(tok) - len(root) <= 4):
                                for tid in self._roots[root]:
                                    found.setdefault(tid, []).append(tok)
                                first = root
                                break
                    # members inside a Sanskrit compound (madhusarpisi -> honey + ghee);
                    # only long stems, to limit accidental substring hits
                    if len(tok) >= 8:
                        rest = tok[len(first):] if first else tok
                        for stem in self._stem_list:
                            if (len(stem) >= 5 or (len(stem) == 4 and len(tok) >= 8)) and stem in rest:
                                for tid in self.stems[stem]:
                                    if tid not in found:
                                        found.setdefault(tid, []).append(tok)
                i += 1
        return found

    def ids(self, text: str, cats: set[str] | None = None) -> set[str]:
        d = self.detect(text)
        if cats is None:
            return set(d)
        return {k for k in d if self.terms[k].cat in cats}

    def expand_query(self, text: str) -> list[str]:
        """English + IAST surface forms for every concept found in the query (for BM25)."""
        out = []
        for tid in self.detect(text):
            t = self.terms[tid]
            out.extend(t.en)
            out.extend(t.iast)
        return out

    def label(self, tid: str, lang: str = "en") -> str:
        t = self.terms.get(tid)
        if not t:
            return tid
        if lang == "hi" and t.hi:
            return t.hi[0]
        if lang == "sa" and t.iast:
            return t.iast[0]
        return t.en[0] if t.en else tid


@lru_cache(maxsize=1)
def load_lexicon(path: str | None = None) -> Lexicon:
    data = yaml.safe_load(Path(path or LEXICON_PATH).read_text(encoding="utf-8"))
    return Lexicon([Term(**{k: v for k, v in d.items() if k in Term.__dataclass_fields__})
                    for d in data])
