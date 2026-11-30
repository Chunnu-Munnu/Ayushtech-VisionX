"""Assemble the Hugging Face Space folder: python deploy/make_space.py  ->  deploy/hf_space/build/

Copies the app, the package and the data the app needs, plus the Space README (with metadata)
and requirements. Model weights are NOT copied; the Space downloads them (preload_from_hub).
"""
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "deploy" / "hf_space"
OUT = SRC / "build"

if OUT.exists():
    shutil.rmtree(OUT)
OUT.mkdir(parents=True)
shutil.copy(ROOT / "app.py", OUT / "app.py")
shutil.copy(ROOT / "LICENSE", OUT / "LICENSE")
shutil.copy(ROOT / "NOTICE", OUT / "NOTICE")
shutil.copy(SRC / "README.md", OUT / "README.md")
shutil.copy(SRC / "requirements.txt", OUT / "requirements.txt")
shutil.copytree(ROOT / "pramana", OUT / "pramana", ignore=shutil.ignore_patterns("__pycache__"))
for sub in ("corpus", "index", "lexicon", "ckg"):
    shutil.copytree(ROOT / "data" / sub, OUT / "data" / sub)
total = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file())
big = [f for f in OUT.rglob("*") if f.is_file() and f.stat().st_size > 10_000_000]
print(f"Space folder ready: {OUT}  ({total / 1e6:.1f} MB)")
if big:
    print("Files over 10 MB need Git LFS on the Space:", [str(b) for b in big])
