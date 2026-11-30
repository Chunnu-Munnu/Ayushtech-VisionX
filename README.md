# PRAMANA: a citation-locked Ayurveda assistant on AyurParam

Team VISION-X · Techfest IIT Bombay **AyushTech Innovate 2026-27** · Team ID TM-0A3B123C717 ·
Competition ID AYT-8B656E28441B · Licence: Apache-2.0 (code)

PRAMANA answers questions on Ayurveda from three classical texts (Caraka Saṃhitā, Suśruta
Saṃhitā, Aṣṭāṅgahṛdaya) using **AyurParam** (BharatGen's open 2.9B Ayurveda model) as the
generator. Its contract with the user is simple: a sentence is shown only if the passage it cites
supports it. Everything else is deleted, and when too little survives the system says the texts
are silent ("Shastra-silent") and shows the closest passages instead. A sourced contraindication
graph then checks the answer against the patient (pregnancy, child, current Ritu, medicines,
incompatible foods) before anything is displayed.

```
question (EN / HI / Sanskrit)
  -> red-flag triage (emergency words stop here)
  -> query planning (AyurParam rewrites Hindi/colloquial questions into Ayurvedic terms)
  -> hybrid retrieval: BM25 + trilingual concept lexicon + multilingual-e5-small, RRF fusion,
     concept-coverage re-ranking                                   (pramana/retrieval.py)
  -> per-verse generation: AyurParam reads ONE passage at a time and says what it says
     about the question, or NONE                                     (pramana/pipeline.py)
  -> citation lock: NLI entailment for English passages, term matching for Sanskrit verses,
     numbers must appear verbatim, unsupported sentences deleted, abstain below tau
                                                                     (pramana/verify.py)
  -> contraindication graph gate: block / warn / info, every rule with its source
                                                                     (pramana/ckg.py)
  -> answer with verse chips, Sanskrit (Devanagari + IAST), safety panel, Dosha/Dhatu/Agni cards
```

Three modes: **Vaidya** (full detail), **Student** (study view, doses hidden), **Patient**
(simple wording, doses hidden, procedures referred to a Vaidya). Interface in English and Hindi;
questions in English, Hindi or Sanskrit (Devanagari or IAST).

## Quick start (CPU, about 4 GB RAM)

```bash
python -m venv .venv && . .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
python app.py                                        # http://127.0.0.1:7860
```

The first run downloads the 4-bit AyurParam GGUF (1.8 GB, `arunmcops/AyurParam-GGUF`), the
embedding model and the NLI model from Hugging Face. To use a local file:
`PRAMANA_GGUF_PATH=/path/AyurParam-Q4_K_M.gguf python app.py`. With a CUDA build of
llama-cpp-python, `PRAMANA_GPU_LAYERS=99` offloads the model to the GPU.

Command line: `python scripts/ask.py "Can fish be eaten with milk?" --pregnant --meds warfarin`

Official weights instead of the GGUF: accept the licence at
https://huggingface.co/bharatgenai/AyurParam, set `HF_TOKEN`, then
`PRAMANA_BACKEND=transformers python app.py` (add `PRAMANA_4BIT=1` for bitsandbytes 4-bit on a GPU).

## Reproduce everything

```bash
python -I scripts/build_corpus.py      # needs ../downloads/ (see data/corpus/SOURCES.md for the 4 curl URLs)
python scripts/build_index.py          # dense index (about 15-30 min on CPU)
pytest -q                              # unit tests (no LLM needed)
python scripts/run_eval.py retrieval --set dev
python scripts/run_eval.py retrieval --set test
python scripts/run_eval.py safety --set dev
python scripts/run_eval.py safety --set test
python scripts/run_eval.py generate --set dev --tag dev      # PRAMANA + AyurParam-only baseline + safety end to end
python scripts/run_eval.py generate --set test --tag test --no-safety
python scripts/run_eval.py judge --tag dev                   # independent NLI judge (DeBERTa-v3-base)
python scripts/run_eval.py summary --tag dev
```

Results are written to `eval/results/`. The numbers in the report come from those files.

## Repository map

| Path | What it is |
|---|---|
| `app.py` | Gradio web app (also the Hugging Face Space entry point) |
| `pramana/` | Library: corpus, lexicon, retrieval, generator backends, verifier, safety graph, pipeline, rendering, i18n, Ritu |
| `data/corpus/` | Verse-addressed corpus (10,721 passages) with `SOURCES.md` (sources, hashes, licences) |
| `data/lexicon/terms.yaml` | Trilingual term lexicon (English / Hindi / IAST) |
| `data/ckg/edges.yaml` | Contraindication graph: 34 seed edges, each with a classical passage id or a modern citation |
| `data/index/` | Precomputed multilingual-e5-small embeddings |
| `eval/` | Gold questions (dev and held-out test), safety cases, results |
| `scripts/` | Corpus build, index build, evaluation, CLI, corpus search tool |
| `deploy/` | Hugging Face Space metadata, requirements and `make_space.py` |
| `tests/` | pytest suite |

## Licences

* Code: Apache-2.0 (`LICENSE`, `NOTICE`).
* AyurParam: Apache-2.0 (BharatGen); weights are downloaded at run time, not stored here.
* Corpus: the Caraka and Aṣṭāṅgahṛdaya files are derived from GRETIL e-texts licensed
  **CC BY-NC-SA 4.0** (non-commercial); the Suśruta translation is public domain. See
  `data/corpus/SOURCES.md`. A commercial deployment must swap the GRETIL-derived files for
  licensed editions.

## Safety statement

PRAMANA is a reference aid for qualified practitioners and students. It does not diagnose or
prescribe. All safety rules are seed rules drafted by the engineering team from the cited
passages and monographs and are pending review by the team's Ayurveda member.
