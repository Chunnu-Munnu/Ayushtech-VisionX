"""Compare per-verse prompt variants on a few (question, gold passage) pairs.
Kept in the repository because the report cites its outcome (Section V)."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pramana.corpus import load_corpus  # noqa: E402
from pramana.generator import LlamaCppGenerator, build_verse_prompt  # noqa: E402

P = {p.id: p for p in load_corpus()}
CASES = [("Can fish be eaten together with milk?", "SU-Sū-20-p10"),
         ("Can fish be eaten together with milk?", "AH-Sū-7.31"),
         ("What are the qualities of Vata?", "AH-Sū-1.11"),
         ("What are the seven dhatus?", "AH-Sū-1.13"),
         ("What should be avoided during the rainy season (Varsha)?", "AH-Sū-3.48"),
         ("What is the dose of medicine for an infant according to age?", "SU-Śā-10-p31"),
         ("What is the price of Triphala churna in India?", "SU-Sū-38-p24")]


def body(p, n=700):
    b = (p.iast if p.lang == "sa" else p.english) or ""
    return b[:n]


VARIANTS = {
    "A_first_wording": lambda q, p: build_verse_prompt(q, p).replace("<actual_response>", "").replace(" using only the passage above. If the passage is unrelated to the question, reply NONE.", ". Do not add anything the passage does not say. If the passage does not help answer the question, write only: NONE"),
    "B_actual_response": lambda q, p: build_verse_prompt(q, p) + "<actual_response>",
    "C_short": lambda q, p: (f"<context> {p.address} ({p.text}): {body(p)} <user> {q} Answer in one or two "
                             "sentences using only the passage above. If the passage is unrelated to the "
                             "question, reply NONE. <assistant><actual_response>"),
}

if __name__ == "__main__":
    g = LlamaCppGenerator(n_threads=3)
    for name, fn in VARIANTS.items():
        t = time.perf_counter()
        print("=" * 20, name)
        for q, pid in CASES:
            out = g.generate(fn(q, P[pid]), max_tokens=90, temperature=0.1).text.replace("\n", " ")
            print(f"[{pid}] {q[:40]} -> {out[:220]}")
        print(f"({time.perf_counter() - t:.0f}s)")
