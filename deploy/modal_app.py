"""Optional: serve PRAMANA on Modal (https://modal.com) with a T4 GPU.

NOT TESTED by the team (it needs a Modal account). Modal's Starter plan includes US$30 of compute
per month. Steps: `pip install modal`, `modal token new` (opens a login), then from the repository
root: `modal deploy deploy/modal_app.py`. Modal prints a public https URL.

The container scales to zero when idle; the first request after a pause waits for a cold start
(about one to two minutes while the models load from the cached volume).
"""
import modal

app = modal.App("pramana-ayurparam")

image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-runtime-ubuntu22.04", add_python="3.11")
    .pip_install("torch==2.5.1", index_url="https://download.pytorch.org/whl/cu124")
    .pip_install("llama-cpp-python==0.3.4",
                 extra_index_url="https://abetlen.github.io/llama-cpp-python/whl/cu124")
    .pip_install("sentence-transformers>=3.0", "transformers>=4.44", "rank-bm25==0.2.2",
                 "pyyaml>=6.0", "indic-transliteration>=2.3", "huggingface_hub>=0.24", "gradio>=5.0",
                 "fastapi")
    .add_local_dir(".", remote_path="/app", ignore=[".git", ".venv", "logs", "deploy/hf_space/build"])
)
cache = modal.Volume.from_name("pramana-hf-cache", create_if_missing=True)


@app.function(image=image, gpu="T4", volumes={"/root/.cache/huggingface": cache},
              timeout=900, scaledown_window=600, max_containers=1)
@modal.concurrent(max_inputs=4)
@modal.asgi_app()
def web():
    import os
    import sys
    os.chdir("/app")
    sys.path.insert(0, "/app")
    os.environ.setdefault("PRAMANA_GPU_LAYERS", "99")
    from fastapi import FastAPI
    import gradio as gr
    import app as pramana_app
    demo = pramana_app.build()
    demo.queue(default_concurrency_limit=1)
    return gr.mount_gradio_app(FastAPI(), demo, path="/", css=pramana_app.CSS)
