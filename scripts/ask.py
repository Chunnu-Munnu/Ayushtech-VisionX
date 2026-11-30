"""Command-line PRAMANA: python scripts/ask.py "question" [--pregnant] [--age 6] [--meds warfarin] [--hi]"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pramana.ckg import PatientContext  # noqa: E402
from pramana.generator import load_generator  # noqa: E402
from pramana.pipeline import Pramana  # noqa: E402
from pramana.retrieval import HybridRetriever  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("question")
ap.add_argument("--pregnant", action="store_true")
ap.add_argument("--age", type=float)
ap.add_argument("--meds", default="")
ap.add_argument("--hi", action="store_true", help="answer in Hindi")
ap.add_argument("--mode", default="per_verse", choices=["per_verse", "joint"])
ap.add_argument("--no-dense", action="store_true")
a = ap.parse_args()

pr = Pramana(load_generator(), retriever=HybridRetriever(use_dense=not a.no_dense), mode=a.mode)
res = pr.answer(a.question, PatientContext(pregnant=a.pregnant, age_years=a.age, medicines=a.meds),
                out_lang="hi" if a.hi else None)
print("Retrieved:", [p.address for p in res.hits])
print("Draft:", res.draft)
if res.red_flag:
    print("RED FLAG:", res.red_flag)
for c in (res.verified.sentences if res.verified else []):
    print(("KEEP " if c.kept else "DROP ") + f"[{c.grade}] {c.text}  ({c.detail})")
print("Abstained:", res.abstained, "| Blocked:", res.blocked)
for s in res.sentences:
    print(" -", s.text, s.passage_ids, s.text_hi or "")
for f in (res.gate.flags if res.gate else []):
    print(f"[{f.severity}] {f.edge_id}: {f.message} <- {[x['label'] for x in f.sources]}")
print("Concepts:", res.concepts)
print("Timings:", {k: round(v, 1) for k, v in res.timings.items()})
