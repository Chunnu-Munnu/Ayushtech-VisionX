"""PRAMANA: citation-locked Ayurveda assistant on AyurParam."""
import os

# PRAMANA_THREADS caps every numeric library (llama.cpp, torch, OpenMP, MKL) to share a small CPU
_t = os.environ.get("PRAMANA_THREADS")
if _t:
    os.environ.setdefault("OMP_NUM_THREADS", _t)
    os.environ.setdefault("MKL_NUM_THREADS", _t)


def set_torch_threads() -> None:
    if _t:
        import torch
        torch.set_num_threads(int(_t))
