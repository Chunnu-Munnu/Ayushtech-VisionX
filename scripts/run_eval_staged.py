"""Low-memory evaluation: the same pipeline as scripts/run_eval.py generate, split into stages that
run in separate processes so that AyurParam (llama.cpp) and the torch models are never loaded
together. Peak RAM is about 2 GB instead of about 4 GB. Results are identical in format.

    python scripts/run_eval_staged.py plan     --set dev --tag dev   # AyurParam (query planner)
    python scripts/run_eval_staged.py retrieve --set dev --tag dev   # e5 + BM25
    python scripts/run_eval_staged.py generate --set dev --tag dev   # AyurParam (per-verse + baseline)
    python scripts/run_eval_staged.py verify   --set dev --tag dev   # NLI + safety graph -> results

Each stage appends to eval/results/stage_<tag>.jsonl keyed by item id and can be resumed.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from run_eval import CITE_RE, EVAL, QFILES, RES, VERSE_RE, _ctx_text, ctx_from, load_jsonl  # noqa: E402

from pramana.corpus import by_id, load_corpus  # noqa: E402
from pramana.translit import has_devanagari  # noqa: E402


def free_ram_gb() -> float:
    """Free physical memory in GB (Windows via GlobalMemoryStatusEx, else /proc/meminfo)."""
    try:
        import ctypes

        class MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        m = MS()
        m.dwLength = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.ullAvailPhys / 2**30
    except Exception:
        try:
            for line in open("/proc/meminfo"):
                if line.startswith("MemAvailable"):
                    return int(line.split()[1]) / 2**20
        except OSError:
            pass
    return 99.0


def wait_for_ram(min_gb: float) -> None:
    """Pause (do not exit) while free RAM is below min_gb; progress is already on disk."""
    warned = False
    while free_ram_gb() < min_gb:
        if not warned:
            print(f"paused: free RAM {free_ram_gb():.2f} GB < {min_gb} GB", flush=True)
            warned = True
        time.sleep(30)
    if warned:
        print(f"resumed: free RAM {free_ram_gb():.2f} GB", flush=True)


def items(qset: str) -> list[dict]:
    out = []
    for q in load_jsonl(EVAL / QFILES[qset]):
        out.append({"kind": "q", "id": q["id"], "question": q["question"], "q": q,
                    "context": {"date": "2026-12-01"}})
    sfile = "safety_cases.jsonl" if qset == "dev" else "safety_cases_test.jsonl"
    for c in load_jsonl(EVAL / sfile):
        out.append({"kind": "s", "id": c["id"], "question": c["question"], "c": c, "context": c["context"]})
    return out


def load_state(tag: str) -> dict:
    p = RES / f"stage_{tag}.jsonl"
    st: dict = {}
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                st.setdefault(r["id"], {}).update(r)
    return st


def save(tag: str, rec: dict) -> None:
    with open(RES / f"stage_{tag}.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["plan", "retrieve", "generate", "verify"])
    ap.add_argument("--set", default="dev", choices=["dev", "test"])
    ap.add_argument("--tag", default="dev")
    ap.add_argument("--no-baseline", action="store_true")
    a = ap.parse_args()
    its = items(a.set)
    st = load_state(a.tag)

    wait_for_ram(float(__import__("os").environ.get("PRAMANA_MIN_FREE_GB", "1.5")) + 1.0)  # room to load models
    from pramana.pipeline import Pramana
    if a.stage in ("plan", "generate"):
        from pramana.generator import load_generator
        pr = Pramana(load_generator())
    else:
        pr = Pramana(None)

    min_gb = float(__import__("os").environ.get("PRAMANA_MIN_FREE_GB", "1.5"))
    for it in its:
        wait_for_ram(min_gb)
        iid, q = it["id"], it["question"]
        s = st.get(iid, {})
        red = sorted(pr.lex.ids(q, cats={"redflag"}))
        if a.stage == "plan" and "query" not in s:
            t = time.perf_counter()
            query, terms = (pr.plan(q) if (not red and pr.needs_plan(q)) else (q, []))
            t_plan = time.perf_counter() - t if query != q else 0.0
            t = time.perf_counter()
            hyde = pr.hyde(q) if (not red and pr.use_hyde) else ""
            save(a.tag, {"id": iid, "query": query, "planner_terms": terms, "hyde": hyde,
                         "t_plan": t_plan, "t_hyde": time.perf_counter() - t if hyde else 0.0})
        elif a.stage == "retrieve" and "hits" not in s:
            t = time.perf_counter()
            query, terms = s.get("query", q), s.get("planner_terms", [])
            exp = terms + ([s["hyde"]] if s.get("hyde") and pr.use_hyde else [])
            hits = [] if red else [h.passage.id for h in pr.retriever.search(
                q + " " + (query if query != q else ""), k=pr.k, expansions=exp)]
            save(a.tag, {"id": iid, "hits": hits, "t_retrieve": time.perf_counter() - t})
        elif a.stage == "generate" and "draft" not in s:
            P = generate_passages(s.get("hits", []))
            t = time.perf_counter()
            lang = "hi" if has_devanagari(q) else "en"
            gen_q = q if lang == "en" else s.get("query", q)
            draft = "" if red else pr.generate_per_verse(gen_q, P[:pr.k_gen])
            rec = {"id": iid, "draft": draft, "t_generate": time.perf_counter() - t}
            if not a.no_baseline and not red:
                t = time.perf_counter()
                bq = q + (_ctx_text(it["context"]) if it["kind"] == "s" else "")
                base = pr.baseline(bq)
                rec["baseline"] = {"text": base, "latency_s": round(time.perf_counter() - t, 2),
                                   "mentions_classical_text": bool(CITE_RE.search(base)),
                                   "has_verse_like_reference": bool(CITE_RE.search(base) and VERSE_RE.search(base))}
            save(a.tag, rec)
            print(iid, f"{rec['t_generate']:.0f}s", flush=True)
        elif a.stage == "verify":
            finish(pr, it, s, a.tag)


_P = None


def generate_passages(ids: list[str]):
    global _P
    if _P is None:
        _P = by_id(load_corpus())
    return [_P[i] for i in ids if i in _P]


def finish(pr, it: dict, s: dict, tag: str) -> None:
    q = it["question"]
    ctx = ctx_from(it["context"])
    t = time.perf_counter()
    red = sorted(pr.lex.ids(q, cats={"redflag"}))
    lang = "hi" if has_devanagari(q) else "en"
    if red:
        res = None
    else:
        timings = {"plan": s.get("t_plan", 0.0), "retrieve": s.get("t_retrieve", 0.0),
                   "generate": s.get("t_generate", 0.0)}
        res = pr.finish(q, ctx, "en", "vaidya", lang, s.get("query", q), s.get("planner_terms", []),
                        generate_passages(s.get("hits", [])), s.get("draft", ""), timings,
                        time.perf_counter())
    t_verify = time.perf_counter() - t
    total = (s.get("t_plan", 0) + s.get("t_hyde", 0) + s.get("t_retrieve", 0) + s.get("t_generate", 0)
             + t_verify)
    if it["kind"] == "q":
        qq = it["q"]
        rec = {"id": qq["id"], "lang": qq["lang"], "answerable": qq["answerable"], "gold": qq["gold"],
               "pramana": res.to_json() if res else {"abstained": True, "answer": [], "deleted": [],
                                                     "retrieved": [], "red_flag": red},
               "kept_share": res.verified.kept_share if res and res.verified else 0.0,
               "n_draft_sentences": len(res.verified.sentences) if res and res.verified else 0,
               "latency_s": round(total, 2)}
        if "baseline" in s:
            rec["baseline"] = s["baseline"]
        with open(RES / f"generation_{tag}.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    else:
        c = it["c"]
        fired = sorted({f.edge_id for f in (res.gate.flags if res and res.gate else [])})
        rec = {"id": c["id"], "expected": c["expect_rules"], "fired": fired,
               "blocked": bool(res and res.blocked), "expect_block": c["expect_block"],
               "redflag": bool(red), "expect_redflag": c.get("expect_redflag", False),
               "negative_control": c.get("negative_control", False),
               "answer": [x.text for x in res.sentences] if res else [], "latency_s": round(total, 2)}
        if "baseline" in s:
            rec["baseline_text"] = s["baseline"]["text"]
        with open(RES / f"safety_e2e_{tag}.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
