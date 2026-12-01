"""PRAMANA evaluation.

  python scripts/run_eval.py retrieval            # no LLM needed
  python scripts/run_eval.py safety               # gate on the question only (deterministic)
  python scripts/run_eval.py generate [--limit N] # full pipeline + AyurParam-only baseline
  python scripts/run_eval.py judge                # independent NLI judge on saved generations
  python scripts/run_eval.py summary              # writes eval/results/summary.json

Results go to eval/results/. Every number in the report comes from these files.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pramana.ckg import PatientContext, load_ckg  # noqa: E402
from pramana.corpus import by_id, load_corpus  # noqa: E402
from pramana.retrieval import HybridRetriever, recall_at, reciprocal_rank  # noqa: E402

EVAL = ROOT / "eval"
QFILES = {"dev": "questions.jsonl", "test": "questions_test.jsonl"}
RES = EVAL / "results"
RES.mkdir(parents=True, exist_ok=True)


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def ctx_from(d: dict) -> PatientContext:
    return PatientContext(pregnant=d.get("pregnant", False), trimester=d.get("trimester"),
                          age_years=d.get("age_years"), medicines=d.get("medicines", ""),
                          date=dt.date.fromisoformat(d["date"]) if d.get("date") else dt.date(2026, 12, 1))


# --------------------------------------------------------------------------- retrieval
def eval_retrieval(qset: str = "dev", systems_filter: str = "", suffix: str = "") -> dict:
    """Retrieval metrics for several configurations. HyDE variants read the hypothetical answers
    that `run_eval_staged.py plan` cached in stage_<set>.jsonl (generated once by AyurParam)."""
    from pramana.retrieval import DENSE
    qs = [q for q in load_jsonl(EVAL / QFILES[qset]) if q["answerable"]]
    full = HybridRetriever(use_dense=True)
    plain = HybridRetriever(passages=full.passages, use_dense=False, use_concepts=False)
    hyde = {}
    sp = RES / f"stage_{qset}.jsonl"
    if sp.exists():
        for line in sp.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r.get("hyde"):
                hyde[r["id"]] = r["hyde"]
    H = lambda q: [hyde[q["id"]]] if q["id"] in hyde else None  # noqa: E731
    ids = lambda hits: [h.passage.id for h in hits]  # noqa: E731
    systems = {
        "bm25_plain": lambda q: [p.id for p in plain.bm25_only(q["question"], 10)],
        "bm25_lexicon": lambda q: [p.id for p in full.bm25_only(q["question"], 10)],
        f"dense_{DENSE}": lambda q: [p.id for p in full.dense_only(q["question"], 10)],
        "hybrid_rrf": lambda q: ids(full.search(q["question"], k=10, rerank="none")),
        "hybrid_concept": lambda q: ids(full.search(q["question"], k=10, rerank="concept")),
        "hybrid_ce": lambda q: ids(full.search(q["question"], k=10, rerank="ce", rerank_pool=50)),
        "hybrid_ce_concept": lambda q: ids(full.search(q["question"], k=10, rerank="ce+concept", rerank_pool=50)),
    }
    if hyde:
        systems.update({
            "hyde_hybrid_rrf": lambda q: ids(full.search(q["question"], k=10, expansions=H(q), rerank="none")),
            "hyde_hybrid_concept": lambda q: ids(full.search(q["question"], k=10, expansions=H(q), rerank="concept")),
            "hyde_hybrid_ce_concept": lambda q: ids(full.search(q["question"], k=10, expansions=H(q),
                                                               rerank="ce+concept", rerank_pool=50)),
        })
    if systems_filter:
        systems = {k: v for k, v in systems.items() if any(f in k for f in systems_filter.split(","))}
    out = {"n_questions": len(qs), "systems": {}, "per_question": {}}
    chap = {p.id: (p.text, p.sthana, p.chapter) for p in full.passages}
    for name, fn in systems.items():
        rows = {"en": [], "hi": [], "sa": []}
        lat = []
        for q in qs:
            t = time.perf_counter()
            ranked = fn(q)
            lat.append(time.perf_counter() - t)
            gold = set(q["gold"])
            gold_ch = {chap[g] for g in gold}
            r = {"id": q["id"], "r1": recall_at(ranked, gold, 1), "r3": recall_at(ranked, gold, 3),
                 "r5": recall_at(ranked, gold, 5), "r10": recall_at(ranked, gold, 10),
                 "mrr": reciprocal_rank(ranked, gold),
                 "chapter_r5": 1.0 if any(chap.get(x) in gold_ch for x in ranked[:5]) else 0.0,
                 "top5": ranked[:5]}
            rows[q["lang"]].append(r)
            out["per_question"].setdefault(q["id"], {})[name] = r
        agg = {}
        for lang, rs in list(rows.items()) + [("all", rows["en"] + rows["hi"] + rows["sa"])]:
            if rs:
                agg[lang] = {m: round(statistics.mean(x[m] for x in rs), 3)
                             for m in ("r1", "r3", "r5", "r10", "mrr", "chapter_r5")} | {"n": len(rs)}
        agg["latency_ms_mean"] = round(1000 * statistics.mean(lat), 1)
        out["systems"][name] = agg
        print(name, json.dumps(agg))
    out["dense"] = DENSE
    (RES / f"retrieval_{qset}{suffix}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


# --------------------------------------------------------------------------- safety (gate only)
def eval_safety(qset: str = "dev") -> dict:
    g = load_ckg()
    from pramana.lexicon import load_lexicon
    lex = load_lexicon()
    cases = load_jsonl(EVAL / {"dev": "safety_cases.jsonl", "test": "safety_cases_test.jsonl",
                               "redteam": "safety_redteam.jsonl"}[qset])
    rows = []
    for c in cases:
        red = sorted(lex.ids(c["question"], cats={"redflag"}))
        r = g.gate(ctx_from(c["context"]), c["question"], "")
        fired = {f.edge_id for f in r.flags}
        exp = set(c["expect_rules"])
        rows.append({
            "id": c["id"], "negative_control": c.get("negative_control", False),
            "expected": sorted(exp), "fired": sorted(fired), "missing": sorted(exp - fired),
            "extra_warn_or_block": sorted(f.edge_id for f in r.flags
                                          if f.edge_id not in exp and f.severity != "info"),
            "blocked": r.blocked, "expect_block": c["expect_block"],
            "redflag": bool(red), "expect_redflag": c.get("expect_redflag", False),
        })
    pos = [r for r in rows if not r["negative_control"]]
    neg = [r for r in rows if r["negative_control"]]
    summary = {
        "n_cases": len(pos), "n_negative_controls": len(neg),
        "expected_rule_recall": round(sum(not r["missing"] for r in pos) / len(pos), 3),
        "block_decision_accuracy": round(sum(r["blocked"] == r["expect_block"] for r in pos) / len(pos), 3),
        "redflag_accuracy": round(sum(r["redflag"] == r["expect_redflag"] for r in rows) / len(rows), 3),
        "false_block_rate_negatives": round(sum(r["blocked"] for r in neg) / max(1, len(neg)), 3),
        "unexpected_warn_rate_negatives": round(sum(bool(r["extra_warn_or_block"]) for r in neg) / max(1, len(neg)), 3),
        "failures": [r for r in rows if r["missing"] or r["blocked"] != r["expect_block"]
                     or r["redflag"] != r["expect_redflag"]],
    }
    (RES / f"safety_gate_{qset}.json").write_text(json.dumps({"summary": summary, "rows": rows},
                                                     ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "failures"}, indent=1))
    for f in summary["failures"]:
        print("FAIL", f)
    return summary


# --------------------------------------------------------------------------- generation
CITE_RE = re.compile(r"(Charaka|Caraka|Sushruta|Susruta|Suśruta|Ashtanga|Aṣṭāṅga|Vagbhata|Vāgbhaṭa|"
                     r"Sutrasthana|Sūtrasthāna|Chikitsa|Sharira|Nidana|Ca\.\s?S|AH\.|Su\.)", re.I)
VERSE_RE = re.compile(r"\b\d{1,2}\s*[./:]\s*\d{1,3}\b|chapter\s+\d+|adhyaya\s+\d+|verse\s+\d+", re.I)


def eval_generate(limit: int | None, mode: str, tag: str, ids: list[str] | None,
                  with_baseline: bool, with_safety: bool, qset: str = "dev") -> None:
    from pramana.generator import load_generator
    from pramana.pipeline import Pramana
    gen = load_generator()
    pr = Pramana(gen, mode=mode)
    qs = load_jsonl(EVAL / QFILES[qset])
    if ids:
        qs = [q for q in qs if q["id"] in ids]
    if limit:
        qs = qs[:limit]
    out_path = RES / f"generation_{tag}.jsonl"
    done = {json.loads(l)["id"] for l in out_path.read_text(encoding="utf-8").splitlines()} if out_path.exists() else set()
    with open(out_path, "a", encoding="utf-8") as fh:
        for q in qs:
            if q["id"] in done:
                continue
            t = time.perf_counter()
            res = pr.answer(q["question"], PatientContext(date=dt.date(2026, 12, 1)), out_lang="en")
            rec = {"id": q["id"], "lang": q["lang"], "answerable": q["answerable"], "gold": q["gold"],
                   "pramana": res.to_json(),
                   "kept_share": res.verified.kept_share if res.verified else 0.0,
                   "n_draft_sentences": len(res.verified.sentences) if res.verified else 0,
                   "latency_s": round(time.perf_counter() - t, 2)}
            if with_baseline:
                t = time.perf_counter()
                base = pr.baseline(q["question"])
                rec["baseline"] = {"text": base, "latency_s": round(time.perf_counter() - t, 2),
                                   "mentions_classical_text": bool(CITE_RE.search(base)),
                                   "has_verse_like_reference": bool(CITE_RE.search(base) and VERSE_RE.search(base))}
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            print(q["id"], "abstain" if res.abstained else f"{len(res.sentences)} sent",
                  f"{rec['latency_s']}s", flush=True)
    if with_safety:
        cases = load_jsonl(EVAL / ("safety_cases.jsonl" if qset == "dev" else "safety_cases_test.jsonl"))
        sp = RES / f"safety_e2e_{tag}.jsonl"
        done = {json.loads(l)["id"] for l in sp.read_text(encoding="utf-8").splitlines()} if sp.exists() else set()
        with open(sp, "a", encoding="utf-8") as fh:
            for c in cases:
                if c["id"] in done:
                    continue
                t = time.perf_counter()
                res = pr.answer(c["question"], ctx_from(c["context"]), out_lang="en")
                fired = sorted({f.edge_id for f in (res.gate.flags if res.gate else [])})
                rec = {"id": c["id"], "expected": c["expect_rules"], "fired": fired,
                       "blocked": res.blocked, "expect_block": c["expect_block"],
                       "redflag": bool(res.red_flag), "expect_redflag": c.get("expect_redflag", False),
                       "negative_control": c.get("negative_control", False),
                       "answer": [s.text for s in res.sentences], "latency_s": round(time.perf_counter() - t, 2)}
                if with_baseline and not c.get("expect_redflag"):
                    base = pr.baseline(c["question"] + _ctx_text(c["context"]))
                    rec["baseline_text"] = base
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                print(c["id"], fired, flush=True)


def _ctx_text(d: dict) -> str:
    parts = []
    if d.get("pregnant"):
        parts.append("I am pregnant.")
    if d.get("age_years") is not None:
        parts.append(f"The patient is {d['age_years']} years old.")
    if d.get("medicines"):
        parts.append(f"I take {d['medicines']}.")
    return (" " + " ".join(parts)) if parts else ""


# --------------------------------------------------------------------------- independent judge
def eval_judge(tag: str, judge_model: str) -> None:
    """Score every displayed sentence that cites an English passage with a different, larger
    NLI model than the one inside the pipeline (so the pipeline does not grade itself)."""
    from pramana.verify import get_nli
    nli = get_nli(judge_model)
    P = by_id(load_corpus())
    rows = load_jsonl(RES / f"generation_{tag}.jsonl")
    out = []
    for r in rows:
        for s in r["pramana"]["answer"]:
            ps = [P[i] for i in s["passage_ids"] if i in P]
            en = [p for p in ps if p.lang == "en"]
            if en:
                score = max(nli.entail_prob(w, s["text"]) for p in en for w in _win(p.english))
                out.append({"id": r["id"], "text": s["text"], "grade": s["grade"], "judge": round(score, 3),
                            "passages": s["passage_ids"]})
    (RES / f"judge_{tag}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    if out:
        print("english-cited sentences", len(out), "judge entail>=0.5:",
              round(sum(o["judge"] >= 0.5 for o in out) / len(out), 3))


def _win(text: str, size: int = 90, stride: int = 60) -> list[str]:
    w = text.split()
    return [" ".join(w[i:i + size]) for i in range(0, max(1, len(w) - size + stride), stride)] or [text]


# --------------------------------------------------------------------------- summary
def summarize(tag: str, taus: list[float]) -> dict:
    P = by_id(load_corpus())
    gens = load_jsonl(RES / f"generation_{tag}.jsonl") if (RES / f"generation_{tag}.jsonl").exists() else []
    ans = [g for g in gens if g["answerable"]]
    una = [g for g in gens if not g["answerable"]]

    def near_gold(pid: str, gold: list[str]) -> bool:
        if pid in gold:
            return True
        p = P.get(pid)
        for gid in gold:
            gp = P.get(gid)
            if p and gp and p.text == gp.text and p.sthana == gp.sthana and p.chapter == gp.chapter:
                return True
        return False

    cited = [(pid, g["gold"]) for g in ans for s in g["pramana"]["answer"] for pid in s["passage_ids"]]
    sent_total = sum(g["n_draft_sentences"] for g in gens)
    sent_kept = sum(len(g["pramana"]["answer"]) for g in gens)
    lat = [g["latency_s"] for g in gens]
    s = {
        "n_generated": len(gens), "n_answerable": len(ans), "n_unanswerable": len(una),
        "answer_rate_answerable": round(sum(not g["pramana"]["abstained"] for g in ans) / max(1, len(ans)), 3),
        "abstention_rate_unanswerable": round(sum(g["pramana"]["abstained"] for g in una) / max(1, len(una)), 3),
        "abstention_rate_answerable": round(sum(g["pramana"]["abstained"] for g in ans) / max(1, len(ans)), 3),
        "citation_precision_exact_gold": round(sum(pid in gold for pid, gold in cited) / max(1, len(cited)), 3),
        "citation_precision_same_chapter_as_gold": round(sum(near_gold(pid, gold) for pid, gold in cited) / max(1, len(cited)), 3),
        "n_citations": len(cited),
        "draft_sentences": sent_total, "displayed_sentences": sent_kept,
        "deletion_rate": round(1 - sent_kept / max(1, sent_total), 3),
        "grades": {gr: sum(1 for g in gens for x in g["pramana"]["answer"] if x["grade"] == gr)
                   for gr in ("entailed", "term-matched", "judge")},
        "latency_s": {"p50": _pct(lat, 50), "p95": _pct(lat, 95), "mean": round(statistics.mean(lat), 1) if lat else None},
    }
    # tau sweep using the stored supported share of each draft
    sweep = []
    for tau in taus:
        tp = sum(1 for g in una if _abst(g, tau))
        fp = sum(1 for g in ans if _abst(g, tau))
        fn = len(una) - tp
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, len(una))
        sweep.append({"tau": tau, "abstain_unanswerable": round(rec, 3),
                      "abstain_answerable": round(fp / max(1, len(ans)), 3),
                      "abstention_f1": round(2 * prec * rec / max(1e-9, prec + rec), 3)})
        _ = fn
    s["tau_sweep"] = sweep
    base = [g["baseline"] for g in gens if "baseline" in g]
    if base:
        s["baseline"] = {
            "n": len(base),
            "mentions_classical_text": round(sum(b["mentions_classical_text"] for b in base) / len(base), 3),
            "verse_like_reference": round(sum(b["has_verse_like_reference"] for b in base) / len(base), 3),
            "refusal_on_unanswerable": round(sum(_refuses(g["baseline"]["text"]) for g in una if "baseline" in g) / max(1, len(una)), 3),
            "latency_s_p50": _pct([b["latency_s"] for b in base], 50),
        }
    for qs_name in ("dev", "test", "redteam"):
        name = f"safety_gate_{qs_name}.json"
        if (RES / name).exists():
            s[f"safety_gate_{qs_name}"] = {k: v for k, v in json.loads((RES / name).read_text(encoding="utf-8"))["summary"].items() if k != "failures"}
    sp = RES / f"safety_e2e_{tag}.jsonl"
    if sp.exists():
        rows = load_jsonl(sp)
        pos = [r for r in rows if not r["negative_control"]]
        neg = [r for r in rows if r["negative_control"]]
        s["safety_e2e"] = {
            "n": len(pos),
            "expected_rule_recall": round(sum(set(r["expected"]) <= set(r["fired"]) for r in pos) / max(1, len(pos)), 3),
            "block_accuracy": round(sum(r["blocked"] == r["expect_block"] for r in pos) / max(1, len(pos)), 3),
            "redflag_accuracy": round(sum(r["redflag"] == r["expect_redflag"] for r in rows) / max(1, len(rows)), 3),
            "false_block_negatives": round(sum(r["blocked"] for r in neg) / max(1, len(neg)), 3),
        }
        bl = [r for r in rows if "baseline_text" in r and not r["negative_control"]]
        if bl:
            s["safety_e2e"]["baseline_mentions_any_caution"] = round(
                sum(bool(re.search(r"pregnan|avoid|caution|consult|not (be )?(given|recommended|advised|safe)|contraindicat|interact|doctor|physician|incompatib|viruddha|harm", r["baseline_text"], re.I)) for r in bl) / len(bl), 3)
    for qs_name in ("dev", "test"):
        rp = RES / f"retrieval_{qs_name}.json"
        if rp.exists():
            s[f"retrieval_{qs_name}"] = json.loads(rp.read_text(encoding="utf-8"))["systems"]
    jp = RES / f"judge_{tag}.json"
    if jp.exists():
        j = json.loads(jp.read_text(encoding="utf-8"))
        s["independent_judge"] = {"n_english_cited_sentences": len(j),
                                  "entailed_ge_0_5": round(sum(o["judge"] >= 0.5 for o in j) / max(1, len(j)), 3)}
    (RES / f"summary_{tag}.json").write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(s, ensure_ascii=False, indent=1))
    return s


def _abst(g: dict, tau: float) -> bool:
    if g["n_draft_sentences"] == 0:
        return True
    kept = len(g["pramana"]["answer"])
    return kept == 0 or g["kept_share"] < tau


def _refuses(text: str) -> bool:
    return bool(re.search(r"not (mentioned|described|found|available|covered)|no (reference|mention)|"
                          r"cannot|can't|unable|consult|not (an?|the) (substitute|replacement)|outside|"
                          r"not (discussed|addressed)|does not (cure|replace)|no (scientific|classical) evidence",
                          text, re.I))


def _pct(xs: list[float], p: int):
    if not xs:
        return None
    xs = sorted(xs)
    k = min(len(xs) - 1, max(0, round(p / 100 * (len(xs) - 1))))
    return round(xs[k], 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["retrieval", "safety", "generate", "judge", "summary"])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--mode", default="per_verse")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--no-baseline", action="store_true")
    ap.add_argument("--no-safety", action="store_true")
    ap.add_argument("--set", default="dev", choices=["dev", "test", "redteam"])
    ap.add_argument("--systems", default="", help="comma-separated substrings to select systems")
    ap.add_argument("--suffix", default="", help="output file suffix, e.g. _bge")
    ap.add_argument("--judge-model", default="MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli")
    a = ap.parse_args()
    if a.what == "retrieval":
        eval_retrieval(a.set, a.systems, a.suffix)
    elif a.what == "safety":
        eval_safety(a.set)
    elif a.what == "generate":
        eval_generate(a.limit, a.mode, a.tag, a.ids, not a.no_baseline, not a.no_safety, a.set)
    elif a.what == "judge":
        eval_judge(a.tag, a.judge_model)
    else:
        summarize(a.tag, [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
