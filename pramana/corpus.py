"""Verse-addressed passage store."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

CORPUS_DIR = Path(__file__).resolve().parents[1] / "data" / "corpus"
CORPUS_FILES = ("caraka.jsonl", "ashtanga_hridaya.jsonl", "sushruta.jsonl")


@dataclass
class Passage:
    id: str
    text: str            # work title, e.g. "Caraka Saṃhitā"
    sthana: str
    chapter: str
    address: str         # canonical citation, e.g. "Ca.Sū. 26.82"
    lang: str            # "sa" (Sanskrit verse) or "en" (English translation)
    iast: str | None = None
    devanagari: str | None = None
    english: str | None = None
    edition: str = ""
    licence: str = ""
    source_url: str = ""
    page_note: str | None = None
    extra: dict = field(default_factory=dict)

    @property
    def body(self) -> str:
        return self.english if self.lang == "en" else (self.iast or "")

    def citation(self) -> str:
        if self.lang == "en" and self.page_note:
            return f"{self.address} ({self.page_note})"
        return self.address


def _row_to_passage(r: dict) -> Passage:
    known = {"id", "text", "sthana", "chapter", "address", "lang", "iast", "devanagari",
             "english", "edition", "licence", "source_url", "page_note"}
    return Passage(**{k: r.get(k) for k in known if k in r},
                   extra={k: v for k, v in r.items() if k not in known})


@lru_cache(maxsize=2)
def load_corpus(corpus_dir: str | None = None) -> list[Passage]:
    d = Path(corpus_dir) if corpus_dir else CORPUS_DIR
    out: list[Passage] = []
    for name in CORPUS_FILES:
        p = d / name
        if not p.exists():
            continue
        with open(p, encoding="utf-8") as fh:
            out.extend(_row_to_passage(json.loads(line)) for line in fh if line.strip())
    return out


def by_id(passages: list[Passage]) -> dict[str, Passage]:
    return {p.id: p for p in passages}
