"""Clinician audit trail: a downloadable record of how one answer was produced, plus a feedback log.

The trace holds the question (the patient context is summarised, never names), the query rewrite
and HyDE text, every retrieved passage with its address and fusion score, every draft sentence with
its verification grade and evidence, the safety rules that fired with their sources, the mode,
timings, and the versions and hashes of the models and data used.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import html
import json
import os
import subprocess
from functools import lru_cache
from pathlib import Path

from .corpus import CORPUS_DIR

ROOT = Path(__file__).resolve().parents[1]
TRACE_DIR = Path(os.environ.get("PRAMANA_TRACE_DIR", ROOT / "logs" / "traces"))
FEEDBACK = Path(os.environ.get("PRAMANA_FEEDBACK", ROOT / "logs" / "feedback.jsonl"))


@lru_cache(maxsize=4)
def file_sha256(path: str) -> str:
    side = Path(path + ".sha256")
    if side.exists():
        return side.read_text().split()[0]
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


@lru_cache(maxsize=1)
def versions() -> dict:
    from . import retrieval, verify
    v = {"embedding_model": retrieval.EMBED_MODEL, "reranker": retrieval.RERANKER,
         "cross_encoder": retrieval.CE_MODEL if "ce" in retrieval.RERANKER else None,
         "nli_model": verify.NLI_MODEL}
    try:
        v["code_commit"] = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                                          capture_output=True, text=True, timeout=5).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        v["code_commit"] = None
    manifest = CORPUS_DIR / "build_manifest.json"
    if manifest.exists():
        v["corpus_sources_sha256"] = {f["file"]: f["sha256"][:16] for f in
                                      json.loads(manifest.read_text(encoding="utf-8"))["files"]}
    edges = ROOT / "data" / "ckg" / "edges.yaml"
    if edges.exists():
        v["ckg_edges_sha256"] = hashlib.sha256(edges.read_bytes()).hexdigest()[:16]
    return v


def build_trace(res, generator=None, ctx=None) -> dict:
    model = {"name": "AyurParam (bharatgenai/AyurParam), 4-bit GGUF"}
    path = getattr(generator, "model_path", None)
    if path and os.path.exists(path):
        model["file"] = os.path.basename(path)
        model["sha256"] = file_sha256(path)
        model["gpu_offload"] = bool(getattr(generator, "on_gpu", False))
    ver = res.verified
    return {
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "question": res.question,
        "language": res.lang,
        "mode": res.mode,
        "patient_context": None if ctx is None else {
            "pregnant": ctx.pregnant, "trimester": ctx.trimester, "age_years": ctx.age_years,
            "medicines": ctx.medicines, "ritu": res.gate.ritu if res.gate else None},
        "query_rewrite": res.query_used if res.query_used != res.question else None,
        "planner_terms": res.planner_terms,
        "hyde_text_used_for_retrieval_only": res.hyde or None,
        "retrieved": [{"rank": i + 1, "id": p.id, "address": p.citation(), "work": p.text,
                       "fusion_score": (res.hit_scores[i] if i < len(res.hit_scores) else None),
                       "licence": p.licence, "source_url": p.source_url}
                      for i, p in enumerate(res.hits)],
        "draft": res.draft,
        "sentences": [{"text": c.text, "kept": c.kept, "grade": c.grade, "score": round(c.score, 3),
                       "cited": c.passages, "evidence": c.detail}
                      for c in (ver.sentences if ver else [])],
        "supported_share": round(ver.kept_share, 3) if ver else None,
        "abstained": res.abstained, "abstain_reason": ver.reason if ver else None,
        "red_flags": res.red_flag,
        "safety_rules": [{"id": f.edge_id, "severity": f.severity, "type": f.type, "message": f.message,
                          "triggers": f.triggers, "sources": [s["label"] for s in f.sources],
                          "status": f.status, "reviewed_by": f.reviewed_by}
                         for f in (res.gate.flags if res.gate else [])],
        "blocked": res.blocked,
        "answer_shown": [s.text for s in res.sentences],
        "timings_s": {k: round(v, 2) for k, v in res.timings.items()},
        "model": model,
        "versions": versions(),
        "disclaimer": "Reference aid for qualified practitioners; not a diagnosis or prescription.",
    }


def save_trace(trace: dict) -> tuple[Path, Path]:
    TRACE_DIR.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha1((trace["question"] + trace["generated_at"]).encode()).hexdigest()[:10]
    jp = TRACE_DIR / f"pramana_trace_{key}.json"
    jp.write_text(json.dumps(trace, ensure_ascii=False, indent=1), encoding="utf-8")
    hp = TRACE_DIR / f"pramana_trace_{key}.html"
    hp.write_text(trace_html(trace), encoding="utf-8")
    return jp, hp


def trace_html(t: dict) -> str:
    e = lambda x: html.escape(str(x if x is not None else ""))  # noqa: E731
    rows = "".join(f"<tr><td>{r['rank']}</td><td>{e(r['address'])}</td><td>{e(r['fusion_score'])}</td></tr>"
                   for r in t["retrieved"])
    sents = "".join(f"<tr><td>{'kept' if s['kept'] else 'deleted'}</td><td>{e(s['grade'])}</td>"
                    f"<td>{e(s['text'])}</td><td>{e(s['evidence'])}</td></tr>" for s in t["sentences"])
    rules = "".join(f"<li><b>{e(r['severity'])}</b> {e(r['id'])}: {e(r['message'])} "
                    f"<i>({e('; '.join(r['sources']))})</i></li>" for r in t["safety_rules"]) or "<li>none</li>"
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>PRAMANA trace</title>
<style>body{{font-family:Georgia,serif;margin:24px;color:#000}}table{{border-collapse:collapse;width:100%}}
td,th{{border:1px solid #999;padding:3px 6px;font-size:12px;vertical-align:top;text-align:left}}
h1{{font-size:18px}}h2{{font-size:14px;margin-top:16px}}</style></head><body>
<h1>PRAMANA answer trace</h1>
<p>Generated {e(t['generated_at'])} · mode {e(t['mode'])} · model {e(t['model'].get('file'))}
sha256 {e(str(t['model'].get('sha256', ''))[:16])}… · code {e(t['versions'].get('code_commit'))}</p>
<h2>Question</h2><p>{e(t['question'])}</p>
<p>Query rewrite: {e(t['query_rewrite'])}<br>Patient context: {e(t['patient_context'])}</p>
<h2>Answer shown</h2><p>{e(' '.join(t['answer_shown'])) or ('(abstained: ' + e(t['abstain_reason']) + ')')}</p>
<h2>Retrieved passages</h2><table><tr><th>#</th><th>address</th><th>fusion score</th></tr>{rows}</table>
<h2>Verification</h2><table><tr><th>status</th><th>grade</th><th>sentence</th><th>evidence</th></tr>{sents}</table>
<h2>Safety rules fired</h2><ul>{rules}</ul>
<p style="font-size:11px">{e(t['disclaimer'])}</p></body></html>"""


def log_feedback(trace: dict | None, verdict: str, comment: str = "") -> None:
    FEEDBACK.parent.mkdir(parents=True, exist_ok=True)
    rec = {"ts": dt.datetime.now().isoformat(timespec="seconds"), "verdict": verdict,
           "comment": comment[:2000]}
    if trace:
        rec.update({"question_sha1": hashlib.sha1(trace["question"].encode()).hexdigest()[:16],
                    "mode": trace["mode"], "answer": trace["answer_shown"],
                    "cited": sorted({c for s in trace["sentences"] if s["kept"] for c in s["cited"]}),
                    "rules": [r["id"] for r in trace["safety_rules"]],
                    "code_commit": trace["versions"].get("code_commit")})
    with open(FEEDBACK, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
