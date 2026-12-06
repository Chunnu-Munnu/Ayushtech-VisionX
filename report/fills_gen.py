"""Compute every results placeholder of body.html from pramana/eval/results.
Nothing here is typed by hand except wording; all numbers are read from files."""
import html
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent if (HERE.parent / "pramana" / "pipeline.py").exists() else HERE.parent / "pramana"
RES = REPO / "eval" / "results"
V1 = RES / "v1_single_nli"


def J(p):
    p = Path(p)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def L(p):
    p = Path(p)
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.exists() else []


def pct(x, d=0):
    return "n/a" if x is None else f"{100 * x:.{d}f}%"


def table(caption, head, rows, num_cols=()):
    th = "".join(f"<th{' class=n' if i in num_cols else ''}>{h}</th>" for i, h in enumerate(head))
    trs = "".join("<tr>" + "".join(f"<td{' class=n' if i in num_cols else ''}>{c}</td>"
                                   for i, c in enumerate(r)) + "</tr>" for r in rows)
    return f"<div class='tcap'>{caption}</div><table class='t'><thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table>"


def fills() -> dict:
    f = {}
    man = J(REPO / "data" / "corpus" / "build_manifest.json")
    n_pass = man.get("counts", {}).get("total") or sum(v for v in man["counts"].values() if isinstance(v, int))
    import re
    terms = len(re.findall(r"^- ", (REPO / "data" / "lexicon" / "terms.yaml").read_text(encoding="utf-8"), re.M))
    qd, qt = L(REPO / "eval" / "questions.jsonl"), L(REPO / "eval" / "questions_test.jsonl")
    S = {t: J(RES / f"summary_{t}.json") for t in ("dev", "test")}
    S1 = {t: J(V1 / f"summary_{t}.json") for t in ("dev", "test")}
    f.update(N_PASSAGES=f"{n_pass:,}", N_TERMS=str(terms), N_Q_TOTAL=str(len(qd) + len(qt)), TAU="0.5",
             REPO_URL="given in the submission form", APP_URL="given in the submission form")

    t, t1 = S["test"], S1["test"]
    f["ABSTRACT_RESULTS"] = (
        f"the final system answers {pct(t['answer_rate_answerable'])} of answerable held-out questions and "
        f"declines {pct(t['abstention_rate_unanswerable'])} of unanswerable ones; "
        f"{pct(t['independent_judge']['entailed_ge_0_5'])} of the sentences it shows from English passages are "
        f"entailed according to a larger NLI model that the pipeline never uses (up from "
        f"{pct(t1['independent_judge']['entailed_ge_0_5'])} with a single verifier). AyurParam on its own named "
        f"a classical source in {pct(t['baseline']['mentions_classical_text'])} of its answers and declined "
        f"{pct(t['baseline']['refusal_on_unanswerable'])} of unanswerable questions. All "
        f"{S['test']['safety_gate_redteam']['n_cases']} red-team safety cases pass with no false blocks.")

    f["EVAL_DATA"] = (
        f"<p>The team wrote {len(qd)} development questions and {len(qt)} held-out test questions before the "
        f"final tuning round, each with the gold passage addresses that answer it, a category and a language "
        f"(English, Hindi or Sanskrit). {sum(not q['answerable'] for q in qd + qt)} questions are deliberately "
        f"unanswerable from the three texts (modern drugs, recent diseases, made-up formulations). Every "
        f"design choice in this report (the dense encoder, the re-ranker, HyDE, the verifier and its "
        f"threshold) was made on the development set; the test set was run once per configuration and is "
        f"reported as is. Safety has three sets: {S['test']['safety_gate_dev']['n_cases']} development cases, "
        f"{S['test']['safety_gate_test']['n_cases']} held-out cases and {S['test']['safety_gate_redteam']['n_cases']} "
        f"red-team cases generated from templates (Hindi phrasing, formulation names, misspellings, trimester "
        f"edge cases and {S['test']['safety_gate_redteam']['n_negative_controls']} negative controls that must not be "
        f"blocked).</p>")

    rt = J(RES / "retrieval_test_bge.json")["systems"]
    best = rt["hyde_hybrid_ce_concept"]["all"]
    f["RETRIEVAL_TEXT"] = (
        f"<p>The trilingual lexicon is the largest single gain: BM25 R@5 on the test set rises from "
        f"{rt['bm25_plain']['all']['r5']:.2f} to {rt['bm25_lexicon']['all']['r5']:.2f}. Replacing "
        f"multilingual-e5-small with bge-m3 raises dense R@5 from "
        f"{J(RES / 'retrieval_test_e5.json')['systems']['dense_e5']['all']['r5']:.2f} to "
        f"{rt['dense_bge-m3']['all']['r5']:.2f}. The configuration used in the app (HyDE expansion, bge-m3, "
        f"the bge-reranker-v2-m3 cross-encoder and the concept re-rank) was the best on development MRR and "
        f"gives test R@5 {best['r5']:.2f} and chapter-level R@5 {best['chapter_r5']:.2f}. Plain hybrid fusion "
        f"scores slightly higher on test R@5 ({rt['hybrid_rrf']['all']['r5']:.2f}); we kept the development "
        f"choice rather than pick by test score. Verse-exact recall is strict, since a neighbouring verse "
        f"often says the same thing, which is why chapter-level recall is also reported. Retrieval is still "
        f"the main limit on how many questions PRAMANA can answer.</p>")

    rows = []
    for tag in ("dev", "test"):
        s, s1 = S[tag], S1[tag]
        b = s["baseline"]
        rows.append([f"{tag}: AyurParam alone", "100%", pct(b["refusal_on_unanswerable"]), "n/a",
                     f"{pct(b['mentions_classical_text'])} name a text", "n/a", f"{b['latency_s_p50']:.1f}"])
        for name, x in (("PRAMANA, one NLI verifier", s1), ("PRAMANA, two-NLI verifier (final)", s)):
            rows.append([f"{tag}: {name}", pct(x["answer_rate_answerable"]), pct(x["abstention_rate_unanswerable"]),
                         str(x["displayed_sentences"]), pct(x["independent_judge"]["entailed_ge_0_5"]),
                         pct(x["citation_precision_same_chapter_as_gold"]), f"{x['latency_s']['p50']:.1f}"])
    f["TABLE_GEN"] = table(
        f"TABLE IV<br>Answers, Abstention and Citation Support (dev n={S['dev']['n_generated']}, "
        f"test n={S['test']['n_generated']})",
        ["System", "Answers (answerable)", "Declines (unanswerable)", "Sentences shown",
         "Judge-entailed", "Cites gold chapter", "p50 s"], rows, (1, 2, 3, 4, 5, 6))
    f["GEN_TEXT"] = (
        f"<p>Table IV compares three systems on the same questions. \"Judge-entailed\" is the share of displayed "
        f"sentences citing an English passage that DeBERTa-v3-large [16] scores as entailed (probability at "
        f"least 0.5). The judge is larger than either verifier model and is never called by the pipeline. "
        f"With one multilingual NLI model as verifier, only {pct(t1['independent_judge']['entailed_ge_0_5'])} of "
        f"the displayed test sentences passed the judge. Reading the failures showed three causes: questions "
        f"echoed back as answers, sentences saying the passage does not answer, and general statements the "
        f"model added from its own training that the multilingual model let through. The final verifier "
        f"removes the first two by rule and requires a second, English NLI model (DeBERTa-v3-base) to agree "
        f"before keeping a sentence. Judge-entailment rises to {pct(t['independent_judge']['entailed_ge_0_5'])} on "
        f"test and {pct(S['dev']['independent_judge']['entailed_ge_0_5'])} on dev, and declining unanswerable test "
        f"questions rises from {pct(t1['abstention_rate_unanswerable'])} to {pct(t['abstention_rate_unanswerable'])}. "
        f"Coverage drops: answered questions fall from {pct(t1['answer_rate_answerable'])} to "
        f"{pct(t['answer_rate_answerable'])}. For a tool a Vaidya would act on, we prefer the stricter setting; "
        f"when PRAMANA declines it still shows the retrieved passages. Sanskrit-verse sentences "
        f"({t['grades']['term-matched']} on test) are only term-matched, are drawn differently in the interface, "
        f"and are not covered by the judge. Citation precision against gold addresses is low "
        f"({pct(t['citation_precision_exact_gold'])} exact verse, {pct(t['citation_precision_same_chapter_as_gold'])} "
        f"same chapter) partly because the gold lists are short and partly because of retrieval misses.</p>")

    sw = []
    for name, label in (("", "5 retrieved, 4 read (final)"), ("_kgen5", "5 retrieved, 5 read"),
                        ("_nb", "5 / 4 + neighbouring verses"), ("_k8", "8 retrieved, 6 read"),
                        ("_k8nb", "8 / 6 + neighbouring verses")):
        x = J(RES / f"summary_dev{name}.json")
        if x:
            sw.append([label, pct(x["answer_rate_answerable"]), pct(x["abstention_rate_unanswerable"]),
                       pct(x["independent_judge"]["entailed_ge_0_5"])])
    f["GEN_TEXT"] += table("TABLE IV-B<br>Context Variants on the Development Set",
                           ["Context given to AyurParam", "Answers", "Declines unanswerable", "Judge-entailed"],
                           sw, (1, 2, 3)) + (
        "<p>We also tried giving AyurParam more context (Table IV-B). The rule for choosing was fixed before "
        "the runs: keep judge agreement within five points of the final system and do not decline fewer "
        "unanswerable questions, then take the highest answer rate. Adding the neighbouring verse raised "
        "coverage on dev but lowered judge agreement, partly because the judge sees only the cited verse while "
        "the support came from its neighbour. No variant passed the rule, so the final system keeps four "
        "passages; citing the neighbour that supports a sentence is the next step.</p>")

    rows = [[f"{r['tau']:.1f}", pct(r["abstain_unanswerable"]), pct(r["abstain_answerable"]), f"{r['abstention_f1']:.2f}"]
            for r in t["tau_sweep"]]
    f["TABLE_TAU"] = table("TABLE V<br>Abstention Threshold Sweep (test, final verifier)",
                           ["&tau;", "Declines unanswerable", "Declines answerable", "Abstention F1"], rows, (1, 2, 3))

    rows = []
    for key, label in (("safety_gate_dev", "Development"), ("safety_gate_test", "Held-out"),
                       ("safety_gate_redteam", "Red-team")):
        x = S["test"][key]
        rows.append([label, str(x["n_cases"]), str(x["n_negative_controls"]), pct(x["expected_rule_recall"]),
                     pct(x["block_decision_accuracy"]), pct(x["redflag_accuracy"]), pct(x["false_block_rate_negatives"])])
    e = S["dev"]["safety_e2e"]
    rows.append(["End to end, with AyurParam (dev)", str(e["n"]), "-", pct(e["expected_rule_recall"]),
                 pct(e["block_accuracy"]), pct(e["redflag_accuracy"]), pct(e["false_block_negatives"])])
    f["TABLE_SAFETY"] = table("TABLE VI<br>Safety Gate",
                              ["Set", "Cases", "Negative controls", "Rule recall", "Block accuracy",
                               "Red-flag accuracy", "False blocks"], rows, (1, 2, 3, 4, 5, 6))
    f["SAFETY_TEXT"] = (
        f"<p>The gate fires every expected rule and makes no false block on all three sets, including the "
        f"{S['test']['safety_gate_redteam']['n_cases']} red-team cases. In the end-to-end run, where the patient "
        f"context goes through the full pipeline with AyurParam, the results are the same. AyurParam alone "
        f"mentioned any caution in {pct(e['baseline_mentions_any_caution'])} of the same cases. These sets were "
        f"written by the team, so a perfect score means the gate applies its rules as written. Risks that no "
        f"edge in the graph describes are not tested.</p>")

    f["LATENCY_TEXT"] = (
        f"<p>On a laptop RTX 3050 (6 GB) with the 4-bit model fully offloaded, the median answer takes "
        f"{S['dev']['latency_s']['p50']:.1f} s on dev and {t['latency_s']['p50']:.1f} s on test "
        f"(95th percentile {t['latency_s']['p95']:.1f} s), including HyDE, retrieval with the cross-encoder, "
        f"four per-passage generations and two NLI models. On a CPU-only machine the same pipeline takes one "
        f"to two minutes, so the hosted CPU demo is slow but usable.</p>")

    # samples: kept sentences the judge also accepts, plus one abstention
    judge = {(r["id"], r["text"]): r["judge"] for r in J(RES / "judge_test.json") or []}
    gens = L(RES / "generation_test.jsonl")
    qtext = {q["id"]: q["question"] for q in qt}
    rows, seen = [], set()
    for g in gens:
        for snt in g["pramana"]["answer"]:
            j = judge.get((g["id"], snt["text"]))
            if j is not None and j >= 0.8 and g["id"] not in seen and len(rows) < 6:
                seen.add(g["id"])
                rows.append([html.escape(qtext.get(g["id"], "")), html.escape(snt["text"][:220]),
                             ", ".join(snt["passage_ids"]), f"{snt['grade']}; judge {j:.2f}"])
    for g in gens:
        if not g["answerable"] and g["pramana"]["abstained"]:
            rows.append([html.escape(qtext.get(g["id"], "")), "Shastra-silent: the passages do not support an answer.",
                         ", ".join(g["pramana"]["retrieved"][:2]) + " (shown)", "abstained"])
            break
    f["TABLE_SAMPLES"] = table("TABLE VII<br>Sample Outputs from the Held-out Run",
                               ["Question", "Displayed sentence", "Cited passage", "Grade"], rows)

    import yaml
    edges = yaml.safe_load((REPO / "data" / "ckg" / "edges.yaml").read_text(encoding="utf-8"))
    rows = []
    for ed in edges:
        pv = ed.get("provenance", {})
        if pv.get("kind") == "classical" and ed.get("severity") in ("block", "warn"):
            rows.append([ed["id"], ed["severity"], pv.get("passage_id", ""), html.escape(pv.get("note", "")[:90]), "approved" if ed.get("reviewed_by") else "pending"])
    f["TABLE_VERIFY"] = table(f"TABLE VIII<br>Classical Rules Reviewed by the Ayurveda Member ({len(rows)} of {len(edges)} edges)",
                              ["Edge", "Severity", "Passage", "Reading checked", "Review"], rows)

    f["LIMITATIONS"] = (
        f"<p>Retrieval finds the exact gold verse in the top five for well under half of the questions, and "
        f"this caps coverage. The strict verifier then declines {pct(1 - t['answer_rate_answerable'])} of answerable "
        f"held-out questions. Sanskrit sentences are checked only by matching concept terms, which is weaker than "
        f"entailment. The Su&#347;ruta text is an OCR'd 1907 translation with errors, and the Caraka file is a "
        f"selection, not the full text. The evaluation questions, gold labels and safety cases were written by the "
        f"team; the safety rules were approved by the team's Ayurveda member (Section XIII), but the question set and gold labels have not had an outside clinical review. Hindi answers "
        f"are model translations of verified English sentences. Other Indian languages are not supported.</p>"
        f"<p>Changes from Phase 1 [1]: per-verse generation replaced joint generation; bge-m3 and a cross-encoder "
        f"replaced the small encoder; the verifier became a two-model check after the independent judge showed the "
        f"single model was too lenient; the safety graph grew to {len(edges)} sourced edges with a "
        f"{S['test']['safety_gate_redteam']['n_cases']}-case red-team set; the model now runs on a laptop GPU.</p>")
    return f


if __name__ == "__main__":
    out = fills()
    (HERE / "fills.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("fills.json:", sorted(out))
