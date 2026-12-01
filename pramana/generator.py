"""AyurParam generator backends.

AyurParam (bharatgenai/AyurParam, Apache-2.0, 2.9B, fine-tuned from Param-1-2.9B-Instruct) uses
the prompt styles given on its model card:
    generic QA:        <user> ... <assistant>
    context-based QA:  <context> ... <user> ... <assistant>
Special tokens: <user>, <assistant>, <context>, <system_prompt>, <actual_response>,
</actual_response> (the tokenizer's EOS). Max positions: 2048 tokens.

Backends
  llamacpp      4-bit GGUF through llama-cpp-python (CPU or CUDA). Default.
  transformers  official safetensors (gated: accept the licence on Hugging Face, set HF_TOKEN);
                optional 4-bit bitsandbytes on a GPU.
  echo          test double that returns a fixed string (unit tests only).
"""
from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass

from .corpus import Passage

GGUF_REPO = os.environ.get("PRAMANA_GGUF_REPO", "arunmcops/AyurParam-GGUF")
GGUF_FILE = os.environ.get("PRAMANA_GGUF_FILE", "AyurParam-Q4_K_M.gguf")
GGUF_PATH = os.environ.get("PRAMANA_GGUF_PATH", "")
HF_MODEL = os.environ.get("PRAMANA_HF_MODEL", "bharatgenai/AyurParam")
N_CTX = 2048
STOPS = ["</actual_response>", "<user>", "<context>", "</s>"]

INSTRUCTION_EN = (
    "Answer the question using only the numbered passages in the context. "
    "After every sentence write the tag of the passage it comes from, for example [S1]. "
    "Do not add anything the passages do not say. Do not give doses that are not in the passages. "
    "If the passages do not answer the question, reply only: SHASTRA-SILENT."
)


@dataclass
class Generation:
    text: str
    prompt_tokens: int
    completion_tokens: int
    seconds: float


def clean_output(text: str) -> str:
    text = text.replace("<actual_response>", "").replace("</actual_response>", "")
    text = re.sub(r"<\/?(assistant|user|context|system_prompt)>", "", text)
    return text.strip()


def format_passage(i: int, p: Passage, max_chars: int) -> str:
    if p.lang == "sa":
        body = p.iast or ""
        kind = "Sanskrit verse"
    else:
        body = p.english or ""
        kind = "English translation"
    if len(body) > max_chars:
        body = body[:max_chars].rsplit(" ", 1)[0] + " ..."
    return f"[S{i}] {p.address} ({p.text}, {kind}): {body}"


def build_rag_prompt(question: str, passages: list[Passage], max_chars: int = 420) -> str:
    ctx = "\n".join(format_passage(i + 1, p, max_chars) for i, p in enumerate(passages))
    return f"<context> {ctx} <user> {INSTRUCTION_EN}\nQuestion: {question} <assistant>"


STYLE = {
    "vaidya": "Answer in one or two sentences",
    "student": "Answer in one or two sentences, naming the Sanskrit terms",
    "patient": "Answer in one or two short, simple sentences a patient can follow",
}


def build_verse_prompt(question: str, p: Passage, max_chars: int = 700, style: str = "vaidya") -> str:
    """One passage, one question: AyurParam states what this passage says (or NONE).
    Used by the default per-verse mode, where each sentence is tied to its passage by construction.
    The trailing <actual_response> follows the model's own chat template; scripts/prompt_probe.py
    compares this wording with two alternatives (fewer empty or evasive replies)."""
    body = (p.iast if p.lang == "sa" else p.english) or ""
    if len(body) > max_chars:
        body = body[:max_chars].rsplit(" ", 1)[0] + " ..."
    return (f"<context> {p.address} ({p.text}): {body} <user> {question} "
            f"{STYLE.get(style, STYLE['vaidya'])} using only the passage above. "
            "If the passage is unrelated to the question, reply NONE. <assistant><actual_response>")


def build_plain_prompt(question: str) -> str:
    return f"<user> {question} <assistant>"


def _cuda_dlls() -> None:
    """On Windows the CUDA build of llama-cpp-python needs the CUDA 12 runtime DLLs; the CUDA
    build of torch ships them, so register torch's lib folder when it is present."""
    if os.name != "nt":
        return
    try:
        import importlib.util
        spec = importlib.util.find_spec("torch")
        if spec and spec.origin:
            lib = os.path.join(os.path.dirname(spec.origin), "lib")
            if os.path.isdir(lib):
                os.add_dll_directory(lib)
                import torch  # noqa: F401  (loads cudart/cublas into the process)
    except (OSError, ImportError):
        pass


class LlamaCppGenerator:
    name = "llamacpp"

    def __init__(self, model_path: str | None = None, n_gpu_layers: int | None = None,
                 n_threads: int | None = None):
        _cuda_dlls()
        from llama_cpp import Llama, llama_supports_gpu_offload
        path = model_path or GGUF_PATH
        if not path:
            from huggingface_hub import hf_hub_download
            path = hf_hub_download(GGUF_REPO, GGUF_FILE)
        if n_gpu_layers is None:
            env = os.environ.get("PRAMANA_GPU_LAYERS", "auto")
            n_gpu_layers = (99 if llama_supports_gpu_offload() else 0) if env == "auto" else int(env)
        self.on_gpu = n_gpu_layers > 0
        self.model_path = path
        # n_batch 128: AyurParam's 256k vocabulary makes the logits buffer large (about 0.75 GB
        # less RAM than the default 512 for a small loss in prompt speed)
        self.llm = Llama(model_path=path, n_ctx=N_CTX, n_gpu_layers=n_gpu_layers,
                         n_batch=int(os.environ.get("PRAMANA_NBATCH", "128")),
                         n_threads=n_threads or int(os.environ.get("PRAMANA_THREADS", "0")) or None,
                         flash_attn=self.on_gpu, verbose=False, seed=7)

    def count_tokens(self, text: str) -> int:
        return len(self.llm.tokenize(text.encode("utf-8"), add_bos=True, special=True))

    def generate(self, prompt: str, max_tokens: int = 220, temperature: float = 0.1,
                 stream_cb=None) -> Generation:
        t0 = time.perf_counter()
        n_prompt = self.count_tokens(prompt)
        max_tokens = max(32, min(max_tokens, N_CTX - n_prompt - 8))
        out, n_out = [], 0
        for chunk in self.llm(prompt, max_tokens=max_tokens, temperature=temperature,
                              top_p=0.9, top_k=40, repeat_penalty=1.1, stop=STOPS, stream=True):
            piece = chunk["choices"][0]["text"]
            out.append(piece)
            n_out += 1
            if stream_cb:
                stream_cb(clean_output("".join(out)))
        return Generation(clean_output("".join(out)), n_prompt, n_out, time.perf_counter() - t0)


class TransformersGenerator:
    name = "transformers"

    def __init__(self, model_id: str = HF_MODEL, load_in_4bit: bool = False):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
        kw = {"trust_remote_code": True}
        if load_in_4bit:
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True,
                                                           bnb_4bit_compute_dtype=torch.float16)
            kw["device_map"] = "auto"
        else:
            kw["torch_dtype"] = torch.bfloat16 if torch.cuda.is_available() else torch.float32
            kw["device_map"] = "auto" if torch.cuda.is_available() else None
        self.model = AutoModelForCausalLM.from_pretrained(model_id, **kw).eval()

    def count_tokens(self, text: str) -> int:
        return len(self.tok(text).input_ids)

    def generate(self, prompt: str, max_tokens: int = 220, temperature: float = 0.1,
                 stream_cb=None) -> Generation:
        t0 = time.perf_counter()
        enc = self.tok(prompt, return_tensors="pt").to(self.model.device)
        with self.torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=max_tokens, do_sample=temperature > 0,
                                      temperature=max(temperature, 1e-3), top_p=0.9,
                                      eos_token_id=self.tok.eos_token_id)
        new = out[0][enc.input_ids.shape[1]:]
        text = self.tok.decode(new, skip_special_tokens=False)
        for s in STOPS:
            text = text.split(s)[0]
        return Generation(clean_output(text), enc.input_ids.shape[1], len(new),
                          time.perf_counter() - t0)


class EchoGenerator:
    """Deterministic stand-in used by unit tests."""
    name = "echo"

    def __init__(self, reply: str = "SHASTRA-SILENT"):
        self.reply = reply

    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def generate(self, prompt: str, max_tokens: int = 220, temperature: float = 0.1,
                 stream_cb=None) -> Generation:
        r = self.reply(prompt) if callable(self.reply) else self.reply
        return Generation(r, len(prompt.split()), len(r.split()), 0.0)


def load_generator(backend: str | None = None):
    backend = backend or os.environ.get("PRAMANA_BACKEND", "llamacpp")
    if backend == "llamacpp":
        return LlamaCppGenerator()
    if backend == "transformers":
        return TransformersGenerator(load_in_4bit=os.environ.get("PRAMANA_4BIT") == "1")
    if backend == "echo":
        return EchoGenerator()
    raise ValueError(f"unknown backend {backend}")
