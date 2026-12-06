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
  -> HyDE: AyurParam writes a hypothetical answer, used only as an extra search query
  -> hybrid retrieval: BM25 + trilingual concept lexicon + bge-m3, RRF fusion, bge-reranker-v2-m3,
     concept-coverage re-ranking                                   (pramana/retrieval.py)
  -> per-verse generation: AyurParam reads ONE passage at a time and says what it says
     about the question, or NONE                                     (pramana/pipeline.py)
  -> citation lock: two NLI models must agree (mDeBERTa-v3 multilingual + DeBERTa-v3 English) for
     English passages, term matching for Sanskrit verses, off-topic and echoed sentences dropped,
     numbers must appear verbatim, unsupported sentences deleted, abstain below tau
                                                                     (pramana/verify.py)
  -> contraindication graph gate: block / warn / info, every rule with its source
                                                                     (pramana/ckg.py)
  -> answer with verse chips, Sanskrit (Devanagari + IAST), safety panel, Dosha/Dhatu/Agni cards
```

Three modes: **Vaidya** (full detail), **Student** (study view, doses hidden), **Patient**
(simple wording, doses hidden, procedures referred to a Vaidya). Interface in English and Hindi;
questions in English, Hindi or Sanskrit (Devanagari or IAST).

## Results (held-out test set, laptop RTX 3050)

All numbers come from `eval/results/summary_test.json` and `judge_test.json` (dev in `summary_dev.json`).

| | AyurParam alone | PRAMANA, one NLI verifier | **PRAMANA final (two-NLI)** |
|---|---|---|---|
| Answers answerable questions | 100% | 47% | 31% |
| Declines unanswerable questions | 0% | 71% | **86%** |
| Displayed sentences entailed (independent DeBERTa-v3-large judge) | n/a | 49% | **82%** |
| Names a classical source | 12% | every sentence cited | every sentence cited |
| Median latency | 0.9 s | 6.8 s | 6.8 s |

Safety gate: 166 red-team cases, 35 dev and 7 held-out cases, all expected rules fired, 0 false blocks.
Retrieval (test, verse-exact): R@5 0.41, chapter-level R@5 0.54. Retrieval is the main limit on coverage.

The first full evaluation showed that a single multilingual NLI verifier let through too much
(49% judge agreement), so the final verifier needs a second model to agree. That raised precision
and lowered coverage; the earlier results are kept in `eval/results/v1_single_nli/`.

## Quick start (GPU recommended; CPU works, about 4 GB RAM)

```bash
python -m venv .venv && . .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
python app.py                                        # http://127.0.0.1:7860
```

The first run downloads the 4-bit AyurParam GGUF (1.8 GB, `arunmcops/AyurParam-GGUF`), the
embedding model and the NLI model from Hugging Face. To use a local file:
`PRAMANA_GGUF_PATH=/path/AyurParam-Q4_K_M.gguf python app.py`. With a CUDA build of
llama-cpp-python (0.3.4 cu12 wheel on Windows) the model goes to the GPU automatically; the CUDA DLLs are
taken from the installed CUDA build of torch. One answer then takes about 5 to 10 s instead of 1 to 2 minutes.
Full GPU evaluation in one go: `bash scripts/run_gpu_eval.sh` (about 40 minutes).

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
| `data/corpus/` | Verse-addressed corpus (10,718 passages) with `SOURCES.md` (sources, hashes, licences) |
| `data/lexicon/terms.yaml` | Trilingual term lexicon (English / Hindi / IAST) |
| `data/ckg/edges.yaml` | Contraindication graph: 56 edges, each with a classical passage id or a modern citation |
| `data/index_bge_m3/`, `data/index/` | Precomputed bge-m3 (default) and multilingual-e5-small embeddings |
| `eval/` | Gold questions (dev and held-out test), safety cases, results |
| `scripts/` | Corpus build, index build, evaluation, CLI, corpus search tool |
| `deploy/` | Hugging Face Space metadata, requirements and `make_space.py` |
| `tests/` | pytest suite |
| `report/` | Technical-clinical report: PDF and the source that rebuilds it from `eval/results` (`python report/fills_gen.py && python report/build_report.py`) |
| `CLINICAL_SIGNOFF.md` | Ayurveda member's approval of all 56 safety rules |
| `deploy/HOSTING_EXPLAINED.md` | Why the app needs a model server (not Vercel) and the hosting options |

## Licences

* Code: Apache-2.0 (`LICENSE`, `NOTICE`).
* AyurParam: Apache-2.0 (BharatGen); weights are downloaded at run time, not stored here.
* Corpus: the Caraka and Aṣṭāṅgahṛdaya files are derived from GRETIL e-texts licensed
  **CC BY-NC-SA 4.0** (non-commercial); the Suśruta translation is public domain. See
  `data/corpus/SOURCES.md`. A commercial deployment must swap the GRETIL-derived files for
  licensed editions.

## Safety statement

PRAMANA is a reference aid for qualified practitioners and students. It does not diagnose or
prescribe. All safety rules were drafted by the engineering team from the cited passages and monographs
and approved by the team's Ayurveda member, Siddhu Sharma, on 6 Dec 2026 (`reviewed_by` in each edge).
