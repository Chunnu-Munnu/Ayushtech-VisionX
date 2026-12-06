"""HTML rendering for the web UI (kept separate from Gradio so it can be unit-tested)."""
from __future__ import annotations

import html

from .corpus import Passage
from .i18n import t
from .lexicon import load_lexicon
from .pipeline import PramanaResult
from .ritu import RITU_NAMES

SEV_LABEL = {"block": {"en": "BLOCKED", "hi": "रोका गया"}, "warn": {"en": "CAUTION", "hi": "सावधानी"},
             "info": {"en": "NOTE", "hi": "सूचना"}}

CSS = """
:root{--pr-ink:#1d232a;--pr-muted:#5b6670;--pr-line:#d5dbe1;--pr-bg:#f6f7f9;--pr-accent:#1f5f4a}
.gradio-container, .gradio-container *{border-radius:0 !important}
.gradio-container{max-width:1320px !important}
.pr-top{display:flex;justify-content:space-between;align-items:flex-end;border-bottom:3px solid var(--pr-accent);padding:6px 0 10px 0}
.pr-top h1{font-size:1.45rem;margin:0;letter-spacing:.02em}
.pr-top .sub{color:var(--pr-muted);font-size:.86rem}
.pr-top .team{font-size:.78rem;color:var(--pr-muted);text-align:right}
.pr-card{border:1px solid var(--pr-line);background:#fff;padding:12px 14px;margin:0 0 10px 0}
.pr-card h3{font-size:.78rem;text-transform:uppercase;letter-spacing:.08em;color:var(--pr-muted);margin:0 0 8px 0}
.pr-status{display:flex;gap:0;border:1px solid var(--pr-line);margin-bottom:10px}
.pr-status div{flex:1;padding:6px 10px;border-right:1px solid var(--pr-line);font-size:.8rem}
.pr-status div:last-child{border-right:none}
.pr-status b{display:block;font-size:.95rem}
.pr-answer{font-size:1.02rem;line-height:1.6}
.pr-sent{margin:0 0 .5rem 0}
.pr-chip{display:inline-block;font-size:.72rem;padding:0 6px;margin-left:5px;border:1px solid var(--pr-accent);color:var(--pr-accent);white-space:nowrap;vertical-align:1px}
.pr-chip.term{border-style:dashed}
.pr-silent{padding:.7rem;border:1px dashed var(--pr-muted)}
.pr-flag{border-left:5px solid #888;padding:.45rem .7rem;margin:.35rem 0;background:var(--pr-bg)}
.pr-flag.block{border-left-color:#a1001c;background:#fbeef0}
.pr-flag.warn{border-left-color:#a35c00;background:#fdf4e7}
.pr-flag.info{border-left-color:#245e8f;background:#eef4fa}
.pr-flag .src{font-size:.78rem;color:var(--pr-muted);margin-top:.2rem}
.pr-verse{border-top:1px solid var(--pr-line);padding:.6rem 0}
.pr-verse:first-child{border-top:none}
.pr-verse .addr{font-weight:600}
.pr-verse .deva{font-size:1.1rem;margin:.3rem 0}
.pr-verse .iast{font-style:italic;font-size:.9rem;color:#2c3640}
.pr-verse .meta{font-size:.74rem;color:var(--pr-muted);margin-top:.3rem}
.pr-conc{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}
.pr-conc .grp{border:1px solid var(--pr-line);padding:8px 10px;background:#fff}
.pr-conc .grp b{display:block;font-size:.78rem;text-transform:uppercase;letter-spacing:.08em;color:var(--pr-muted);margin-bottom:4px}
.pr-conc .pill{display:inline-block;padding:1px 8px;margin:2px;border:1px solid var(--pr-line);background:var(--pr-bg)}
.pr-disc{font-size:.82rem;padding:.55rem .8rem;border:1px solid var(--pr-line);border-left:5px solid #a35c00;background:#fff}
.pr-trace{border-collapse:collapse;width:100%}
.pr-trace td,.pr-trace th{padding:3px 6px;font-size:.8rem;vertical-align:top;border-bottom:1px solid var(--pr-line);text-align:left}
@media (prefers-color-scheme: dark){
 :root{--pr-ink:#e6e9ec;--pr-muted:#a3adb7;--pr-line:#3a434c;--pr-bg:#20262c;--pr-accent:#58b08f}
 .pr-card,.pr-conc .grp,.pr-disc{background:#161b20}
 .pr-flag.block{background:#3a1d22}.pr-flag.warn{background:#3a2c18}.pr-flag.info{background:#1b2a38}
 .pr-verse .iast{color:#cfd6dc}
}
"""


def esc(s: str | None) -> str:
    return html.escape(s or "")


def render_answer(res: PramanaResult, lang: str) -> str:
    if res.red_flag:
        return f"<div class='pr-flag block'><b>{esc(t('redflag', lang))}</b></div>"
    if res.blocked:
        blocks = [f for f in res.gate.flags if f.severity == "block"]
        msg = "<br>".join(esc(f.message) for f in blocks)
        head = {"en": "Answer withheld by the safety gate for this patient.",
                "hi": "इस रोगी के लिए सुरक्षा जांच ने उत्तर रोक दिया है।"}[lang]
        return (f"<div class='pr-flag block'><b>{head}</b><br>{msg}<br>"
                f"<i>{esc({'en': 'Refer to a qualified Vaidya.', 'hi': 'योग्य वैद्य से परामर्श करें।'}[lang])}</i></div>")
    if res.abstained:
        return f"<div class='pr-silent'>{esc(t('silent', lang))}</div>"
    idx = {p.id: i + 1 for i, p in enumerate(res.hits)}
    out = ["<div class='pr-answer'>"]
    for s in res.sentences:
        chips = "".join(
            f"<span class='pr-chip{' term' if s.grade == 'term-matched' else ''}' "
            f"title='{esc(t('grade_term' if s.grade == 'term-matched' else 'grade_entailed', lang))}'>"
            f"[{idx.get(pid, '?')}] {esc(_addr(res, pid))}</span>" for pid in s.passage_ids)
        text = s.text_hi if (lang == "hi" and s.text_hi) else s.text
        out.append(f"<p class='pr-sent'>{esc(text)}{chips}</p>")
    if res.removed_for_child:
        msg = {"en": f"{res.removed_for_child} sentence(s) with doses hidden in this mode or for this patient.",
               "hi": f"इस मोड या रोगी के लिए मात्रा वाले {res.removed_for_child} वाक्य छिपाए गए।"}[lang]
        out.append(f"<p><i>{msg}</i></p>")
    if "procedure" in res.mode_notes:
        out.append("<div class='pr-flag warn'>" + esc({"en": "Procedures such as Panchakarma must only be done "
                   "by a qualified Vaidya after examination.", "hi": "पंचकर्म जैसी प्रक्रियाएं केवल योग्य वैद्य "
                   "द्वारा जांच के बाद ही कराएं।"}[lang]) + "</div>")
    if "consult" in res.mode_notes:
        out.append("<p style='font-size:.85rem'><i>" + esc({"en": "This is information from classical texts, not "
                   "a prescription. Please consult a registered Vaidya.", "hi": "यह शास्त्रीय ग्रंथों की जानकारी है, "
                   "औषधि-पर्चा नहीं। कृपया पंजीकृत वैद्य से परामर्श करें।"}[lang]) + "</i></p>")
    if lang == "hi" and any(s.text_hi for s in res.sentences):
        out.append(f"<p style='font-size:.8rem;opacity:.8'>{esc(t('translated_note', 'hi'))}</p>")
    out.append("</div>")
    return "".join(out)


def _addr(res: PramanaResult, pid: str) -> str:
    for p in res.hits:
        if p.id == pid:
            return p.address
    return pid


def render_flags(res: PramanaResult, lang: str) -> str:
    if res.red_flag or res.gate is None:
        return ""
    ritu = RITU_NAMES.get(res.gate.ritu, {})
    head = (f"<div style='font-size:.85rem;margin-bottom:.3rem'>{esc(t('ritu', lang))}: "
            f"<b>{esc(ritu.get(lang if lang == 'hi' else 'en', res.gate.ritu))}</b> ({esc(ritu.get('sa', ''))})</div>")
    if not res.gate.flags:
        return head + f"<div class='pr-flag info'>{esc(t('no_flags', lang))}</div>"
    out = [head]
    for f in res.gate.flags:
        srcs = []
        for s in f.sources:
            if s["kind"] == "classical":
                srcs.append(f"{esc(s['label'])}" + (f" — <i>{esc(s['note'])}</i>" if s.get("note") else ""))
            else:
                srcs.append(f"<a href='{esc(s['url'])}' target='_blank' rel='noopener'>{esc(s['label'])}</a>")
        who = (f.reviewed_by or "").split(",")[0].split("(")[0].strip()
        review = ({"en": f" · reviewed by {esc(who)}", "hi": f" · समीक्षक: {esc(who)}"}[lang] if f.reviewed_by else
                  {"en": " · seed rule, pending clinical review", "hi": " · प्रारंभिक नियम, वैद्य समीक्षा शेष"}[lang])
        out.append(f"<div class='pr-flag {f.severity}'><b>{SEV_LABEL[f.severity][lang]}</b> {esc(f.message)}"
                   f"<div class='src'>{' | '.join(srcs)}<span>{review}</span></div></div>")
    return "".join(out)


def render_passages(res: PramanaResult, lang: str) -> str:
    if not res.hits:
        return ""
    cited = {pid for s in res.sentences for pid in s.passage_ids}
    out = []
    for i, p in enumerate(res.hits, 1):
        mark = " ✓" if p.id in cited else ""
        out.append(_passage_card(i, p, mark))
    return "".join(out)


def _passage_card(i: int, p: Passage, mark: str = "") -> str:
    body = ""
    if p.lang == "sa":
        body = f"<div class='deva' lang='sa'>{esc(p.devanagari)}</div><div class='iast'>{esc(p.iast)}</div>"
    else:
        body = f"<div class='eng'>{esc(p.english)}</div>"
    meta = f"{esc(p.edition)} · {esc(p.licence)}"
    if p.page_note:
        meta = f"{esc(p.page_note)} · " + meta
    return (f"<div class='pr-verse'><div class='addr'>[{i}] {esc(p.address)} — {esc(p.text)}, "
            f"{esc(p.sthana)}{mark}</div>{body}<div class='meta'>{meta}</div></div>")


def render_concepts(res: PramanaResult, lang: str) -> str:
    """Dosha / Dhatu / Agni cards: which of them the passages behind the answer name."""
    if not res.concepts:
        return ""
    lex = load_lexicon()
    names = {"dosha": {"en": "Dosha", "hi": "दोष"}, "dhatu": {"en": "Dhatu", "hi": "धातु"},
             "agni": {"en": "Agni", "hi": "अग्नि"}}
    groups = []
    for cat in ("dosha", "dhatu", "agni"):
        ids = res.concepts.get(cat) or []
        pills = "".join(f"<span class='pill'>{esc(lex.label(i, 'hi' if lang == 'hi' else 'en'))}"
                        f" · <span lang='sa'>{esc(_deva(lex.label(i, 'sa')))}</span></span>" for i in ids)             or "<span style='opacity:.6'>—</span>"
        groups.append(f"<div class='grp'><b>{names[cat][lang]}</b>{pills}</div>")
    return (f"<div style='font-size:.78rem;opacity:.8;margin-bottom:4px'>{esc(t('concepts', lang))}</div>"
            f"<div class='pr-conc'>{''.join(groups)}</div>")


def _deva(iast: str) -> str:
    from .translit import iast_to_devanagari
    return iast_to_devanagari(iast) if iast else ""


def render_status(res: PramanaResult, lang: str) -> str:
    ritu = RITU_NAMES.get(res.gate.ritu, {}) if res.gate else {}
    mode = {"vaidya": ("Vaidya", "वैद्य"), "student": ("Student", "छात्र"),
            "patient": ("Patient", "रोगी")}[res.mode][1 if lang == "hi" else 0]
    n_cited = len({pid for s in res.sentences for pid in s.passage_ids})
    kept = sum(1 for c in (res.verified.sentences if res.verified else []) if c.kept)
    total = len(res.verified.sentences) if res.verified else 0
    status = ("Shastra-silent" if res.abstained and not res.blocked else
              "Blocked" if res.blocked else "Answered")
    cells = [("Mode" if lang == "en" else "मोड", mode),
             ("Status" if lang == "en" else "स्थिति", status),
             ("Sentences kept" if lang == "en" else "स्वीकृत वाक्य", f"{kept}/{total}"),
             ("Passages cited" if lang == "en" else "उद्धृत अंश", str(n_cited)),
             (t("ritu", lang), ritu.get("hi" if lang == "hi" else "en", "-")),
             (t("latency", lang), f"{res.timings.get('total', 0):.0f} s")]
    return "<div class='pr-status'>" + "".join(f"<div>{esc(a)}<b>{esc(b)}</b></div>" for a, b in cells) + "</div>"


def render_trace(res: PramanaResult) -> str:
    if not res.verified:
        return ""
    rows = []
    for c in res.verified.sentences:
        rows.append(f"<tr><td>{'kept' if c.kept else 'deleted'}</td><td>{esc(c.grade)}</td>"
                    f"<td>{esc(c.text)}</td><td>{esc(c.detail)}</td></tr>")
    tm = " · ".join(f"{k} {v:.1f}s" for k, v in res.timings.items())
    q = f"<p style='font-size:.8rem'>Query used: {esc(res.query_used)}</p>" if res.query_used != res.question else ""
    return (f"{q}<table class='pr-trace'><tr><th>status</th><th>grade</th><th>sentence</th><th>evidence</th></tr>"
            f"{''.join(rows)}</table><p style='font-size:.8rem'>Supported share: "
            f"{res.verified.kept_share:.0%}{(' · ' + esc(res.verified.reason)) if res.verified.reason else ''}"
            f"<br>{tm}</p>")


def render_prakriti(answers: list) -> str:
    """Result card for the educational Prakriti self-assessment, with the verse behind each answer."""
    from .corpus import by_id, load_corpus
    from .prakriti import DISCLAIMER, score
    r = score(answers)
    if not r["answered"]:
        return "<div class='pr-card'><i>Choose at least one answer. · कम से कम एक उत्तर चुनें।</i></div>"
    P = by_id(load_corpus())
    names = {"vata": "Vāta · वात", "pitta": "Pitta · पित्त", "kapha": "Kapha · कफ"}
    bars = "".join(
        f"<div style='margin:4px 0'><b style='display:inline-block;width:9rem'>{names[k]}</b>"
        f"<span style='display:inline-block;height:12px;width:{int(240 * v)}px;background:var(--pr-accent)'></span>"
        f" {v:.0%}</div>" for k, v in r["share"].items())
    label = " + ".join(names[x].split(" ·")[0] for x in r["label"].split("-"))
    rows = "".join(f"<tr><td>{esc(c['item'])}</td><td>{esc(names[c['dosha']])}</td>"
                   f"<td>{esc(P[c['verse']].address)}</td><td class='sa'><i>{esc(c['quote'])}</i></td></tr>"
                   for c in r["cited"])
    return (f"<div class='pr-card'><h3>Your answers match the classical description of · आपके उत्तर इससे मिलते हैं</h3>"
            f"<p style='font-size:1.2rem'><b>{esc(label)}</b> ({r['answered']} answers)</p>{bars}"
            f"<table class='pr-trace' style='margin-top:8px'><tr><th>item</th><th>dosha</th><th>verse</th>"
            f"<th>words in the verse</th></tr>{rows}</table>"
            f"<p style='font-size:.8rem;margin-top:6px'>{esc(DISCLAIMER['en'])}<br>{esc(DISCLAIMER['hi'])}</p></div>")
