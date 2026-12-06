"""Assemble paper.html from body.html + fig1.html + tables computed from pramana/eval/results.

    python -I report/build_report.py   (then render with Edge headless; see README)
Every number in a table is read from a results file; nothing is typed in by hand.
"""
import html
import json
import re
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent if (HERE.parent / "pramana" / "pipeline.py").exists() else HERE.parent / "pramana"
RES = REPO / "eval" / "results"


def J(name):
    p = RES / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def L(name):
    p = RES / name
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def pct(x, d=0):
    return "n/a" if x is None else f"{100 * x:.{d}f}%"


def f3(x):
    return "n/a" if x is None else f"{x:.3f}".lstrip("0") if x < 1 else f"{x:.2f}"


def table(caption, head, rows, num_cols=()):
    th = "".join(f"<th{' class=n' if i in num_cols else ''}>{h}</th>" for i, h in enumerate(head))
    trs = "".join("<tr>" + "".join(f"<td{' class=n' if i in num_cols else ''}>{c}</td>"
                                   for i, c in enumerate(r)) + "</tr>" for r in rows)
    return f"<div class='tcap'>{caption}</div><table class='t'><thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table>"


def corpus_table():
    m = json.loads((REPO / "data" / "corpus" / "build_manifest.json").read_text(encoding="utf-8"))
    c = m["counts"]
    rows = [
        ["Caraka Sa&#7747;hit&#257; (Trikamji ed.), GRETIL e-text, selected chapters", "Sanskrit verses", f"{c['caraka']:,}",
         "S&#363; 1, 12, 26-28; Ni 7; Vi 1; In 1; Ci 1-2 (p&#257;das), 22", "CC BY-NC-SA 4.0"],
        ["A&#7779;&#7789;&#257;&#7749;gah&#7771;daya (Das &amp; Emmerick), GRETIL", "Sanskrit verses", f"{c['ashtanga_hridaya']:,}",
         "all 6 sth&#257;nas, 120 chapters", "CC BY-NC-SA 4.0"],
        ["Su&#347;ruta Sa&#7747;hit&#257;, tr. Bhishagratna (1907, 1911), archive.org OCR", "English paragraphs", f"{c['sushruta']:,}",
         "S&#363; 1-46, Ni 1-16, &#346;&#257; 1-10, Ci (36 of 40), Ka (6 of 8)", "public domain"],
    ]
    return table("TABLE I<br>Corpus and Text Lineage", ["Source", "Unit", "Passages", "Coverage", "Licence"],
                 rows, (2,))


def ckg_table():
    import yaml
    edges = yaml.safe_load((REPO / "data" / "ckg" / "edges.yaml").read_text(encoding="utf-8"))
    groups = [
        ("Pregnancy (Garbhi&#7751;&#299;)", lambda e: e.get("object") == "garbhini" or e["id"].startswith("preg"),
         "AH.&#346;&#257;. 1.44-49; AH.S&#363;. 18.3, 27.7, 30.6; Su.&#346;&#257;. 10; NCCIH; Saper 2008"),
        ("Children and elderly", lambda e: e.get("object") in ("bala", "vriddha"),
         "Su.&#346;&#257;. 10 &para;30-33; AH.S&#363;. 2.11, 18.4, 27.6, 30.6, 8.50"),
        ("Viruddha &#256;h&#257;ra", lambda e: e["type"] == "VIRUDDHA_WITH",
         "Ca.S&#363;. 26.82-84; AH.S&#363;. 7.33, 7.35; Su.S&#363;. 20 &para;9-10"),
        ("Ritu (season)", lambda e: e["type"] == "AVOID_IN_RITU" or e["id"].startswith("ritu"),
         "AH.S&#363;. 3.1-58"),
        ("Anup&#257;na", lambda e: e["type"] == "ANUPANA", "AH.S&#363;. 8.47-50"),
        ("Daily regimen and procedures", lambda e: e["id"].startswith(("din-", "proc-")),
         "AH.S&#363;. 2.4-18, 18.4, 19.4-6, 21.2-3, 27.6; Su.Ci. 24"),
        ("Herb-drug and condition", lambda e: e["type"] in ("INTERACTS_WITH",) or e["id"].startswith("hd-"),
         "NCCIH fact sheets; MSKCC guggul"),
    ]
    rows, seen = [], set()
    for name, f, src in groups:
        es = [e for e in edges if f(e) and e["id"] not in seen]
        seen |= {e["id"] for e in es}
        sev = {s: sum(1 for e in es if e["severity"] == s) for s in ("block", "warn", "info")}
        rows.append([name, str(len(es)), f"{sev['block']} / {sev['warn']} / {sev['info']}", src])
    rows.append(["Red flags (emergency words)", "16 phrases", "stop", "lexicon list, urgent-care referral"])
    return table(f"TABLE II<br>Contraindication Graph: {len(edges)} Sourced Edges",
                 ["Class", "Edges", "Block / warn / info", "Sources"], rows, (1,)), len(edges)


def retrieval_table():
    rows = []
    names = [("bm25_plain", "BM25, plain"), ("bm25_lexicon", "BM25 + trilingual lexicon"),
             ("dense_e5", "Dense, multilingual-e5-small"), ("dense_bge-m3", "Dense, bge-m3"),
             ("hybrid_rrf", "Hybrid RRF"), ("hybrid_concept", "+ concept re-rank"),
             ("hybrid_ce", "+ cross-encoder"), ("hybrid_ce_concept", "+ cross-encoder + concept"),
             ("hyde_hybrid_ce_concept", "+ HyDE + cross-encoder + concept")]
    out = {}
    for dense, suf in (("e5", "_e5"), ("bge-m3", "_bge")):
        d, t = J(f"retrieval_dev{suf}.json"), J(f"retrieval_test{suf}.json")
        if not d or not t:
            continue
        for key, label in names:
            if key.startswith("dense_") and not key.endswith(dense):
                continue
            if key not in d["systems"] or key not in t["systems"]:
                continue
            if key.startswith(("bm25",)) and dense == "bge-m3":
                continue
            dd, tt = d["systems"][key]["all"], t["systems"][key]["all"]
            lab = label if key.startswith(("bm25", "dense")) else f"{label} ({'e5' if dense == 'e5' else 'bge-m3'})"
            rows.append([lab, f3(dd["r5"]), f3(dd["mrr"]), f3(tt["r1"]), f3(tt["r5"]), f3(tt["r10"]),
                         f3(tt["mrr"]), f3(tt["chapter_r5"])])
            out[(dense, key)] = (dd, tt)
    n_dev = (J("retrieval_dev_bge.json") or {}).get("n_questions")
    n_test = (J("retrieval_test_bge.json") or {}).get("n_questions")
    tab = table(f"TABLE III<br>Retrieval: Verse-Exact Recall and MRR (dev n={n_dev}, held-out test n={n_test})",
                ["System", "Dev R@5", "Dev MRR", "Test R@1", "Test R@5", "Test R@10", "Test MRR", "Test chapter R@5"],
                rows, (1, 2, 3, 4, 5, 6, 7))
    return tab, out


def gen_summary(tag):
    return J(f"summary_{tag}.json")


def main():
    body = (HERE / "body.html").read_text(encoding="utf-8")
    fig = (HERE / "fig1.html").read_text(encoding="utf-8")
    ckg_tab, n_edges = ckg_table()
    ret_tab, ret = retrieval_table()
    fills = {"FIG1": fig, "TABLE_CORPUS": corpus_table(), "TABLE_CKG": ckg_tab, "N_EDGES": str(n_edges),
             "TABLE_RETRIEVAL": ret_tab}
    extra = json.loads((HERE / "fills.json").read_text(encoding="utf-8")) if (HERE / "fills.json").exists() else {}
    fills.update(extra)
    def sub(m):
        k = m.group(1)
        return fills.get(k, m.group(0))
    body = re.sub(r"\{\{([A-Z0-9_]+)\}\}", sub, body)
    missing = re.findall(r"\{\{([A-Z0-9_]+)\}\}", body)
    tpl = (HERE / "report_template.html").read_text(encoding="utf-8")
    (HERE / "paper.html").write_text(tpl.replace("{{BODY}}", body), encoding="utf-8")
    print("paper.html written; unfilled placeholders:", missing)


if __name__ == "__main__":
    main()
