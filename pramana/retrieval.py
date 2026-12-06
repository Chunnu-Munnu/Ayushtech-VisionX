"""Hybrid retrieval: BM25 over folded tokens + lexicon concept tokens, a dense multilingual encoder,
reciprocal rank fusion, then re-ranking (cross-encoder and/or concept coverage).

Cross-lingual bridge: every passage and every query is annotated with lexicon concept tokens
(e.g. "@milk" for milk / dūdh / kṣīra / payas), so an English or Hindi query can reach a
Sanskrit verse through BM25 even though they share no surface words.

Configuration (environment):
  PRAMANA_DENSE     e5 | bge-m3          dense encoder (index under data/index or data/index_bge_m3)
  PRAMANA_RERANKER  none | concept | ce | ce+concept
  PRAMANA_DEVICE    cuda | cpu           default: cuda when available
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from .corpus import Passage, load_corpus
from .lexicon import Lexicon, load_lexicon
from .translit import devanagari_to_iast, has_devanagari, tokens

DATA = Path(__file__).resolve().parents[1] / "data"
DENSE_MODELS = {
    # key: (hub id, query prefix, passage prefix, index folder, max tokens)
    "e5": ("intfloat/multilingual-e5-small", "query: ", "passage: ", DATA / "index", 256),
    "bge-m3": ("BAAI/bge-m3", "", "", DATA / "index_bge_m3", 512),
}
def _has_cuda() -> bool:
    try:
        import torch
        return torch.cuda.is_available() and os.environ.get("PRAMANA_DEVICE", "cuda") == "cuda"
    except ImportError:
        return False


# Defaults chosen on the dev set (eval/results/retrieval_dev_bge.json): bge-m3 dense + BM25 +
# lexicon, RRF, then cross-encoder + concept re-ranking. The cross-encoder needs a GPU to be fast,
# so on a CPU-only host (e.g. the free Hugging Face Space) the concept re-ranker is used alone.
DENSE = os.environ.get("PRAMANA_DENSE", "bge-m3")
RERANKER = os.environ.get("PRAMANA_RERANKER", "ce+concept" if _has_cuda() else "concept")
CE_MODEL = os.environ.get("PRAMANA_CE_MODEL", "BAAI/bge-reranker-v2-m3")
INDEX_DIR = DENSE_MODELS[DENSE][3]
EMBED_MODEL = DENSE_MODELS[DENSE][0]
# bfloat16 weights for CPU-side torch models (about 450 MB less RAM for e5 + NLI)
LOW_MEM = os.environ.get("PRAMANA_LOWMEM", "1") == "1"

STOP = set("""the a an and or of to in on for with by is are was were be been it its this that these
those as at from which who whom what when where how why should can could would will shall may might
not no do does did into than then there their them they he she his her him we our you your i me my
also such any all each other some more most very upto up out about over under after before between
same only own so too just one two three upon thus""".split())


def device() -> str:
    want = os.environ.get("PRAMANA_DEVICE")
    if want:
        return want
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def concept_tokens(lex: Lexicon, text: str) -> list[str]:
    return ["@" + t for t in lex.detect(text)]


def passage_index_text(lex: Lexicon, p: Passage) -> str:
    """Text fed to the dense encoder and the cross-encoder for a passage: chapter topic +
    passage + concept labels. Sanskrit verses are given in Devanagari (multilingual encoders have
    seen Hindi, which shares much Ayurvedic vocabulary with Sanskrit) with English labels of the
    lexicon concepts they name."""
    title = p.extra.get("chapter_title", "")
    head = f"{p.text}, {p.sthana} {p.chapter}: {title}"
    if p.lang == "sa":
        labels = sorted({lex.label(t) for t in lex.detect(p.body)})
        return f"{head}. {p.devanagari or p.iast} | concepts: {', '.join(labels)}"
    return f"{head}. {p.english}"


@dataclass
class Hit:
    passage: Passage
    score: float
    bm25_rank: int | None
    dense_rank: int | None


class HybridRetriever:
    def __init__(self, passages: list[Passage] | None = None, lex: Lexicon | None = None,
                 use_dense: bool = True, dense: str | None = None, use_concepts: bool = True,
                 reranker: str | None = None):
        self.passages = passages if passages is not None else load_corpus()
        self.lex = lex or load_lexicon()
        self.use_concepts = use_concepts      # False = plain BM25 (ablation)
        self.dense_key = dense or DENSE
        self.reranker = reranker or RERANKER
        self.rerank_weight = float(os.environ.get("PRAMANA_RERANK_WEIGHT", "1.0"))
        self._concept_cache: dict[int, set[str]] = {}
        self._ce = None
        docs = []
        for p in self.passages:
            toks = [t for t in tokens(p.body) if t not in STOP]
            if use_concepts:
                title = p.extra.get("chapter_title", "")
                toks += [t for t in tokens(title) if t not in STOP]
                toks += concept_tokens(self.lex, p.body) * 2 + concept_tokens(self.lex, title)
            docs.append(toks)
        self.bm25 = BM25Okapi(docs)
        self.encoder = None
        self.emb = None
        if use_dense:
            self._load_dense()

    # ------------------------------------------------------------------ dense
    def _load_dense(self) -> None:
        model_id, self.q_prefix, _, index_dir, max_len = DENSE_MODELS[self.dense_key]
        emb_path, ids_path = index_dir / "embeddings.npy", index_dir / "ids.json"
        parts = sorted(index_dir.glob("embeddings.part*.npy"))   # split to stay under 10 MB per file
        if not emb_path.exists() and not parts:
            return
        ids = json.loads(ids_path.read_text(encoding="utf-8"))
        if ids != [p.id for p in self.passages]:
            raise RuntimeError(f"Dense index {index_dir} is stale: rebuild with scripts/build_index.py")
        import torch
        from sentence_transformers import SentenceTransformer
        from . import set_torch_threads
        set_torch_threads()
        dev = device()
        self.encoder = SentenceTransformer(model_id, device=dev)
        self.encoder.max_seq_length = max_len
        if dev == "cuda":
            self.encoder = self.encoder.half()
        elif LOW_MEM:
            self.encoder = self.encoder.to(torch.bfloat16)
        self.emb = (np.load(emb_path) if emb_path.exists()
                    else np.concatenate([np.load(x) for x in parts])).astype(np.float32)

    def _dense_scores(self, query: str) -> np.ndarray | None:
        if self.encoder is None:
            return None
        q = self.encoder.encode([self.q_prefix + query], normalize_embeddings=True,
                                convert_to_tensor=True)[0].float().cpu().numpy()
        return self.emb @ q.astype(np.float32)

    # ------------------------------------------------------------------ search
    def query_tokens(self, query: str, expansions: list[str] | None = None) -> list[str]:
        q = devanagari_to_iast(query) if has_devanagari(query) else query
        toks = [t for t in tokens(q) if t not in STOP]
        if not self.use_concepts:
            for e in expansions or []:
                toks.extend(tokens(e))
            return toks
        for e in (expansions or []) + self.lex.expand_query(query):
            toks.extend(tokens(e))
        return toks + concept_tokens(self.lex, query + " " + " ".join(expansions or [])) * 2

    def search(self, query: str, k: int = 5, expansions: list[str] | None = None,
               texts: set[str] | None = None, rrf_k: int = 60, pool: int = 50,
               dense_weight: float = 1.0, rerank: bool | str = True, rerank_pool: int = 30) -> list[Hit]:
        qt = self.query_tokens(query, expansions)
        bm = self.bm25.get_scores(qt) if qt else np.zeros(len(self.passages))
        allowed = np.ones(len(self.passages), dtype=bool)
        if texts:
            allowed = np.array([p.text in texts for p in self.passages])
        bm = np.where(allowed, bm, -1e9)
        bm_order = [i for i in np.argsort(-bm)[:pool] if bm[i] > 0]
        fused: dict[int, float] = {}
        ranks_bm = {i: r for r, i in enumerate(bm_order)}
        for r, i in enumerate(bm_order):
            fused[i] = fused.get(i, 0.0) + 1.0 / (rrf_k + r + 1)
        ranks_dn: dict[int, int] = {}
        dn = self._dense_scores(" ".join([query] + (expansions or [])))
        if dn is not None:
            dn = np.where(allowed, dn, -1e9)
            dn_order = list(np.argsort(-dn)[:pool])
            ranks_dn = {i: r for r, i in enumerate(dn_order)}
            for r, i in enumerate(dn_order):
                fused[i] = fused.get(i, 0.0) + dense_weight / (rrf_k + r + 1)
        cand = sorted(fused, key=lambda i: -fused[i])[:max(k, rerank_pool)]
        mode = self.reranker if rerank is True else (rerank or "none")
        if cand and mode != "none":
            cand = self.rerank(query, cand, fused, mode)
        order = cand[:k]
        return [Hit(self.passages[i], fused[i], ranks_bm.get(i), ranks_dn.get(i)) for i in order]

    # ------------------------------------------------------------------ re-ranking
    def rerank(self, query: str, cand: list[int], fused: dict[int, float], mode: str) -> list[int]:
        """concept: fused score plus the share of the query's Ayurvedic concepts (lexicon ids, any
        language) that the passage or its chapter topic names.
        ce: multilingual cross-encoder (bge-reranker-v2-m3) score on (question, passage text).
        ce+concept: the two normalised scores added."""
        top = max(fused[i] for i in cand)
        score = {i: fused[i] / top for i in cand}
        if "ce" in mode:
            ce = self._ce_scores(query, cand)
            lo, hi = min(ce.values()), max(ce.values())
            score = {i: (ce[i] - lo) / (hi - lo + 1e-9) + (0.25 * score[i] if mode == "ce" else 0.0)
                     for i in cand}
        if "concept" in mode:
            qc = {t for t in self.lex.ids(query) if self.lex.terms[t].cat != "concept"}
            if qc:
                for i in cand:
                    score[i] += self.rerank_weight * len(qc & self._concepts(i)) / len(qc)
        return sorted(cand, key=lambda i: -score[i])

    def _ce_scores(self, query: str, cand: list[int]) -> dict[int, float]:
        if self._ce is None:
            from sentence_transformers import CrossEncoder
            dev = device()
            self._ce = CrossEncoder(CE_MODEL, device=dev, max_length=384)
            if dev == "cuda":
                self._ce.model.half()
        pairs = [(query, passage_index_text(self.lex, self.passages[i])[:1200]) for i in cand]
        s = self._ce.predict(pairs, batch_size=16, show_progress_bar=False)
        return {i: float(v) for i, v in zip(cand, s)}

    def _concepts(self, i: int) -> set[str]:
        if i not in self._concept_cache:
            p = self.passages[i]
            self._concept_cache[i] = self.lex.ids(p.body) | self.lex.ids(p.extra.get("chapter_title", ""))
        return self._concept_cache[i]

    def bm25_only(self, query: str, k: int = 10) -> list[Passage]:
        qt = self.query_tokens(query)
        s = self.bm25.get_scores(qt)
        return [self.passages[i] for i in np.argsort(-s)[:k] if s[i] > 0]

    def dense_only(self, query: str, k: int = 10) -> list[Passage]:
        s = self._dense_scores(query)
        if s is None:
            return []
        return [self.passages[i] for i in np.argsort(-s)[:k]]


def build_dense_index(passages: list[Passage], lex: Lexicon, key: str | None = None,
                      batch_size: int = 32) -> None:
    import torch
    from sentence_transformers import SentenceTransformer
    key = key or DENSE
    model_id, _, p_prefix, out_dir, max_len = DENSE_MODELS[key]
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(int(os.environ.get("PRAMANA_THREADS", "4")))
    dev = device()
    enc = SentenceTransformer(model_id, device=dev)
    enc.max_seq_length = max_len
    if dev == "cuda":
        enc = enc.half()
    texts = [p_prefix + passage_index_text(lex, p)[:1200] for p in passages]
    emb = enc.encode(texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=True)
    np.save(out_dir / "embeddings.npy", np.asarray(emb, dtype=np.float16))
    (out_dir / "ids.json").write_text(json.dumps([p.id for p in passages]), encoding="utf-8")
    (out_dir / "index_meta.json").write_text(json.dumps(
        {"model": model_id, "n": len(passages), "dim": int(emb.shape[1])}), encoding="utf-8")


def reciprocal_rank(ranked_ids: list[str], gold: set[str]) -> float:
    for r, pid in enumerate(ranked_ids, 1):
        if pid in gold:
            return 1.0 / r
    return 0.0


def recall_at(ranked_ids: list[str], gold: set[str], k: int) -> float:
    return 1.0 if any(pid in gold for pid in ranked_ids[:k]) else 0.0
