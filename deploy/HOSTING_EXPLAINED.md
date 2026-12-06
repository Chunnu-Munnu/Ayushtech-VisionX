# Why PRAMANA can't go on Vercel, and where it can go

## What the app needs while running

PRAMANA is not a website that calls an API. It is a Python process that keeps about 5 GB of models in memory and runs them for every question:

| Model | Size | Job |
|---|---|---|
| AyurParam 2.9B (4-bit GGUF) | 1.8 GB | Writes the answer (the competition requires AyurParam) |
| bge-m3 | about 2.2 GB | Embeds the question for search |
| bge-reranker-v2-m3 | about 2.2 GB | Re-ranks passages (GPU only) |
| mDeBERTa-v3 NLI + DeBERTa-v3 NLI | about 1.1 GB | The two-model citation check |
| Corpus index | about 45 MB | 10,718 verse-addressed passages |

One answer runs 6 to 10 model calls in sequence: about 7 s on a GPU and 1 to 2 minutes on a CPU. The page talks to the server over a live connection while the answer streams in.

## Why Vercel (and Netlify, Cloudflare Pages) don't fit

These platforms are built for front-ends plus short "serverless functions":

- **No GPU, and a few GB of memory at most per function.** Our models alone are about 5 GB.
- **A small size limit for the deployed function** (hundreds of MB). One model file is 1.8 GB.
- **Short time limits and cold starts.** A function is killed after its time limit, and every cold start would reload GBs of models before answering.
- **Stateless.** Nothing stays loaded between requests, but loading the models is the slow part.

We could put the web page on Vercel, but the models would still need a real server somewhere, so this adds a hop and fixes nothing. A hosted LLM API is not an option either: no provider serves AyurParam, and the problem statement requires it.

## Options that fit

| Option | Cost | Speed per answer | Link | Notes |
|---|---|---|---|---|
| **Laptop + Cloudflare quick tunnel** (or Gradio share link) | Free | about 7 s (RTX 3050) | Temporary, changes on restart | Best for the finale demo. The laptop must stay on and awake |
| **Hugging Face Space, CPU Basic** | US$9/month (PRO; needed to create a Gradio Space) | 1 to 2 min | Permanent | Built for ML demos: native Gradio, 16 GB RAM, models preloaded. Bundle ready in `deploy/hf_space/build` and tested CPU-only |
| **Modal, T4 GPU** | Pay per second; monthly free credit on the starter plan | about 5 to 10 s after a cold start of about 1 to 2 min | Permanent | `deploy/modal_app.py`, needs an account (not yet tested on Modal) |
| Google Cloud Run with GPU, AWS, Azure | Pay per use, card needed | Fast | Permanent | More setup; overkill for a demo |

## Recommendation

- **Judges' link:** a Hugging Face Space. It is the standard home for model demos, it stays up without the laptop, and the bundle is ready. It is slow on CPU, so the Space README says so.
- **Finale (live):** run on the laptop GPU (`python app.py`) for about 7 s answers. Keep the Space as a backup.
