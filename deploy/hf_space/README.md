---
title: PRAMANA AyurParam
colorFrom: green
colorTo: gray
sdk: gradio
sdk_version: 6.32.0
python_version: "3.11"
app_file: app.py
pinned: false
license: apache-2.0
short_description: Citation-locked Ayurveda assistant built on AyurParam
models:
  - bharatgenai/AyurParam
  - arunmcops/AyurParam-GGUF
  - BAAI/bge-m3
  - MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7
  - MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli
preload_from_hub:
  - arunmcops/AyurParam-GGUF AyurParam-Q4_K_M.gguf
  - BAAI/bge-m3
  - MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7
  - MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli
startup_duration_timeout: 1h
---

# PRAMANA: citation-locked Vaidya assistant on AyurParam

Team VISION-X, Techfest IIT Bombay AyushTech Innovate 2026-27 (Team ID TM-0A3B123C717).

Every sentence of an answer is tied to a classical passage (Caraka Saṃhitā, Suśruta Saṃhitā,
Aṣṭāṅgahṛdaya). Sentences that two NLI models do not both find supported by the passage are deleted; if too little survives,
PRAMANA says the texts are silent ("Shastra-silent"). A sourced contraindication graph checks
pregnancy, children, Ritu (season), incompatible food (Viruddha Ahara), Anupana and herb-drug
interactions before anything is shown.

Generator: AyurParam (BharatGen, Apache-2.0), 4-bit GGUF, running on this Space's free CPU, so one
answer takes about one to two minutes. Source code, evaluation and report: see the GitHub
repository linked in the Space header.

Not a medical device. For qualified practitioners and students; it does not diagnose or prescribe.
