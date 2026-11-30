"""Search the built corpus: python scripts/grep_corpus.py <regex> [--text AH|CA|SU] [--chapter Sū.3] [--n 20]

A curator's tool for finding the exact passage before adding a knowledge-graph edge or an
evaluation question. Matching is diacritic-insensitive (folded IAST / English).
"""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pramana.corpus import load_corpus  # noqa: E402
from pramana.translit import fold  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("pattern")
ap.add_argument("--text", default="")
ap.add_argument("--chapter", default="")
ap.add_argument("--n", type=int, default=25)
ap.add_argument("--width", type=int, default=300)
a = ap.parse_args()
rx = re.compile(a.pattern, re.I)
hits = 0
for p in load_corpus():
    if a.text and not p.id.startswith(a.text):
        continue
    if a.chapter and a.chapter not in p.address:
        continue
    body = p.body or ""
    if rx.search(fold(body)) or rx.search(body):
        print(f"{p.id} | {p.citation()} | {body[:a.width]}")
        hits += 1
        if hits >= a.n:
            break
