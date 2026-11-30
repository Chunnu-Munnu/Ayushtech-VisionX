"""PRAMANA web UI (Gradio). Runs locally and as a Hugging Face Space.

    python app.py                      # http://127.0.0.1:7860

Environment (all optional):
    PRAMANA_BACKEND=llamacpp|transformers   generator backend (default llamacpp, 4-bit GGUF)
    PRAMANA_GGUF_PATH=/path/model.gguf      local GGUF; otherwise downloaded from PRAMANA_GGUF_REPO
    PRAMANA_GPU_LAYERS=99                   offload layers to a CUDA GPU (llama.cpp CUDA build)
    PRAMANA_THREADS=2                       CPU threads
    PRAMANA_SHARE=1                         also open a temporary public gradio.live link
"""
from __future__ import annotations

import datetime as dt
import html
import os
import queue
import threading

import gradio as gr

from pramana.ckg import PatientContext
from pramana.generator import load_generator
from pramana.i18n import t
from pramana.pipeline import Pramana
from pramana.render import (CSS, render_answer, render_concepts, render_flags, render_passages,
                            render_status, render_trace)
from pramana.ritu import RITU_NAMES, ritu_for_date

EXAMPLES = [
    ["Can fish be eaten together with milk?"],
    ["What should be avoided during the rainy season (Varsha)?"],
    ["What are the qualities of Kapha?"],
    ["What should a pregnant woman avoid?"],
    ["What is the dose of medicine for an infant according to age?"],
    ["क्या दूध के साथ मछली खा सकते हैं?"],
    ["वात के गुण क्या हैं?"],
    ["सप्त धातवः के?"],
    ["Does Ayurveda cure COVID-19?"],
]
MODES = [("Vaidya · वैद्य", "vaidya"), ("Student · छात्र", "student"), ("Patient · रोगी", "patient")]

_PIPELINE: Pramana | None = None
_LOCK = threading.Lock()


def pipeline() -> Pramana:
    global _PIPELINE
    with _LOCK:
        if _PIPELINE is None:
            _PIPELINE = Pramana(load_generator(), audit=os.environ.get("PRAMANA_AUDIT_ON") == "1")
        return _PIPELINE


EMPTY = ("", "", "", "", "", "")


def run(question, mode, ui_lang, answer_lang, pregnant, trimester, age, meds, ritu_choice):
    lang = "hi" if ui_lang == "हिन्दी" else "en"
    question = (question or "").strip()
    if not question:
        yield (f"<i>{t('question', lang)}</i>",) + EMPTY[1:]
        return
    ritu = None if ritu_choice in (None, "", "auto") else ritu_choice
    try:
        age_val = float(age) if age not in (None, "") else None
    except (TypeError, ValueError):
        age_val = None
    ctx = PatientContext(pregnant=bool(pregnant),
                         trimester=int(trimester) if pregnant and trimester else None,
                         age_years=age_val, medicines=meds or "", date=dt.date.today(), ritu=ritu)
    out_lang = {"English": "en", "हिन्दी": "hi"}.get(answer_lang)
    progress: queue.Queue = queue.Queue()
    box: dict = {}

    def work():
        try:
            box["res"] = pipeline().answer(question, ctx, out_lang=out_lang, mode=mode or "vaidya",
                                           stream_cb=lambda s: progress.put(s))
        except Exception as e:  # shown to the user, never swallowed
            box["err"] = e
        progress.put(None)

    threading.Thread(target=work, daemon=True).start()
    wait = {"en": "Retrieving passages and asking AyurParam about each one (about 30-120 s on a free CPU)…",
            "hi": "अंश खोजे जा रहे हैं और AyurParam से हर अंश पर पूछा जा रहा है (CPU पर लगभग 30-120 सेकंड)…"}[lang]
    yield (f"<div class='pr-card'><i>{wait}</i></div>",) + EMPTY[1:]
    while True:
        item = progress.get()
        if item is None:
            break
        yield (f"<div class='pr-card'><i>{wait}</i><br><span style='opacity:.7'>"
               f"draft, not yet verified: {html.escape(item)}</span></div>",) + EMPTY[1:]
    if "err" in box:
        yield (f"<div class='pr-flag block'>Error: {html.escape(str(box['err']))}</div>",) + EMPTY[1:]
        return
    res = box["res"]
    rl = "hi" if (out_lang == "hi" or (out_lang is None and res.lang == "hi")) else lang
    card = lambda title, body: f"<div class='pr-card'><h3>{title}</h3>{body}</div>" if body else ""
    yield (card(t("answer", lang), render_answer(res, rl)),
           render_status(res, lang),
           card(t("safety", lang), render_flags(res, lang)),
           render_concepts(res, lang),
           card(t("verses", lang), render_passages(res, lang)),
           render_trace(res))


def build() -> gr.Blocks:
    today = ritu_for_date()
    ritu_choices = [("auto (" + RITU_NAMES[today]["en"] + ")", "auto")] + \
                   [(v["en"] + " / " + v["hi"], k) for k, v in RITU_NAMES.items()]
    with gr.Blocks(title="PRAMANA · AyurParam") as demo:
        gr.HTML("<div class='pr-top'><div><h1>PRAMANA</h1>"
                f"<div class='sub'>{t('title', 'en').split(': ', 1)[1]} · {t('title', 'hi')}</div></div>"
                "<div class='team'>AyurParam 2.9B · RAG over Caraka, Suśruta, Aṣṭāṅgahṛdaya<br>"
                "Team VISION-X · Techfest IIT Bombay · AyushTech Innovate 2026-27</div></div>")
        gr.HTML(f"<div class='pr-disc'>{t('disclaimer', 'en')}<br>{t('disclaimer', 'hi')}</div>")
        with gr.Row(equal_height=False):
            with gr.Column(scale=4, min_width=320):
                q = gr.Textbox(label=f"{t('question', 'en')} · {t('question', 'hi')} · संस्कृत", lines=3,
                               placeholder="e.g. Can honey be taken with hot water?  /  क्या शहद गर्म पानी के साथ ले सकते हैं?")
                mode = gr.Radio(MODES, value="vaidya", label="Mode · मोड")
                with gr.Row():
                    ui_lang = gr.Radio(["English", "हिन्दी"], value="English", label="Interface · इंटरफ़ेस")
                    ans_lang = gr.Radio(["Same as question", "English", "हिन्दी"], value="Same as question",
                                        label="Answer language · उत्तर की भाषा")
                with gr.Accordion(f"{t('patient', 'en')} · {t('patient', 'hi')}", open=False):
                    with gr.Row():
                        preg = gr.Checkbox(label=f"{t('pregnant', 'en')} · {t('pregnant', 'hi')}")
                        tri = gr.Dropdown([1, 2, 3], label=f"{t('trimester', 'en')} · {t('trimester', 'hi')}")
                    age = gr.Number(label=f"{t('age', 'en')} · {t('age', 'hi')}", precision=1)
                    meds = gr.Textbox(label=f"{t('meds', 'en')} · {t('meds', 'hi')}",
                                      placeholder="warfarin, metformin, levothyroxine …")
                    ritu = gr.Dropdown(ritu_choices, value="auto", label=f"{t('ritu', 'en')} · {t('ritu', 'hi')}")
                btn = gr.Button(f"{t('ask', 'en')} · {t('ask', 'hi')}", variant="primary")
                gr.Examples(EXAMPLES, inputs=[q], label="Examples · उदाहरण")
            with gr.Column(scale=8):
                status = gr.HTML()
                ans = gr.HTML()
                flags = gr.HTML()
                conc = gr.HTML()
                verses = gr.HTML()
                with gr.Accordion(f"{t('trace', 'en')} · {t('trace', 'hi')}", open=False):
                    trace = gr.HTML()
        gr.HTML("<p style='font-size:.74rem;opacity:.75;margin-top:10px'>Generator: AyurParam (BharatGen, "
                "Apache-2.0), 4-bit GGUF via llama.cpp. Corpus: Caraka Saṃhitā (selected chapters) and "
                "Aṣṭāṅgahṛdaya from GRETIL (CC BY-NC-SA 4.0); Suśruta Saṃhitā tr. K. L. Bhishagratna "
                "(1907-1911, public domain). Safety rules are seed rules pending clinical review. "
                "Code: Apache-2.0.</p>")
        inputs = [q, mode, ui_lang, ans_lang, preg, tri, age, meds, ritu]
        outputs = [ans, status, flags, conc, verses, trace]
        btn.click(run, inputs, outputs)
        q.submit(run, inputs, outputs)
    return demo


if __name__ == "__main__":
    demo = build()
    demo.queue(default_concurrency_limit=1, max_size=16)
    theme = gr.themes.Base(radius_size=gr.themes.sizes.radius_none, primary_hue="emerald",
                           neutral_hue="slate", font=[gr.themes.GoogleFont("Inter"), "sans-serif"])
    demo.launch(server_name=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"),
                server_port=int(os.environ.get("PORT", os.environ.get("GRADIO_SERVER_PORT", 7860))),
                css=CSS, theme=theme, show_error=True, share=os.environ.get("PRAMANA_SHARE") == "1")
