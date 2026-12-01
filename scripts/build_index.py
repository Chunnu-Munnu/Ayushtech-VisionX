"""Encode every passage with multilingual-e5-small and save data/index/embeddings.npy.

    python scripts/build_index.py                 # full rebuild
    python scripts/build_index.py --incremental   # re-encode only passages whose index text changed

The index stores a SHA-1 of each passage's index text (text_hashes.json) so that an incremental
run knows what changed.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pramana import set_torch_threads  # noqa: E402
from pramana.corpus import load_corpus  # noqa: E402
from pramana.lexicon import load_lexicon  # noqa: E402
from pramana.retrieval import DENSE_MODELS, EMBED_MODEL, INDEX_DIR, build_dense_index, passage_index_text  # noqa: E402


def text_hash(t: str) -> str:
    return hashlib.sha1(t.encode("utf-8")).hexdigest()


def write_hashes(passages, lex):
    h = {p.id: text_hash(passage_index_text(lex, p)[:1200]) for p in passages}
    (INDEX_DIR / "text_hashes.json").write_text(json.dumps(h), encoding="utf-8")


def incremental(passages, lex, extra_changed: set[str]):
    from sentence_transformers import SentenceTransformer
    set_torch_threads()
    old_ids = json.loads((INDEX_DIR / "ids.json").read_text(encoding="utf-8"))
    old_emb = np.load(INDEX_DIR / "embeddings.npy")
    hp = INDEX_DIR / "text_hashes.json"
    old_h = json.loads(hp.read_text(encoding="utf-8")) if hp.exists() else {}
    pos = {pid: i for i, pid in enumerate(old_ids)}
    texts = {p.id: "passage: " + passage_index_text(lex, p)[:1200] for p in passages}
    todo = [p.id for p in passages if p.id not in pos or p.id in extra_changed
            or (old_h and old_h.get(p.id) != text_hash(texts[p.id][9:]))]
    enc = SentenceTransformer(EMBED_MODEL, device="cpu")
    enc.max_seq_length = 256
    new_vecs = dict(zip(todo, enc.encode([texts[i] for i in todo], batch_size=16,
                                         normalize_embeddings=True))) if todo else {}
    emb = np.stack([new_vecs[p.id] if p.id in new_vecs else old_emb[pos[p.id]].astype(np.float32)
                    for p in passages]).astype(np.float16)
    np.save(INDEX_DIR / "embeddings.npy", emb)
    (INDEX_DIR / "ids.json").write_text(json.dumps([p.id for p in passages]), encoding="utf-8")
    print(f"re-encoded {len(todo)} of {len(passages)} passages")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--incremental", action="store_true")
    ap.add_argument("--dense", default=None, choices=list(DENSE_MODELS), help="e5 (default) or bge-m3")
    ap.add_argument("--changed", default="", help="JSON file with ids to re-encode in any case")
    a = ap.parse_args()
    t0 = time.time()
    passages = load_corpus()
    lex = load_lexicon()
    if a.incremental:
        extra = set(json.loads(Path(a.changed).read_text())) if a.changed else set()
        incremental(passages, lex, extra)
    else:
        build_dense_index(passages, lex, a.dense)
    if not a.dense or a.dense == "e5":
        write_hashes(passages, lex)
    print(f"indexed {len(passages)} passages in {time.time() - t0:.0f}s")
