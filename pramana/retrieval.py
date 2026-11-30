"""Hybrid retrieval: BM25 over folded tokens + concept tokens, dense multilingual-e5-small, RRF fusion.

Cross-lingual bridge: every passage and every query is annotated with lexicon concept tokens
(e.g. "@milk" for milk / dūdh / kṣīra / payas), so an English or Hindi query can reach a
Sanskrit verse through BM25 even though they share no surface words.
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

INDEX_DIR = Path(__file__).resolve().parents[1] / "data" / "index"
EMBED_MODEL = os.environ.get("PRAMANA_EMBED_MODEL", "intfloat/multilingual-e5-small")
# bfloat16 weights for the query encoder and the NLI model (about 450 MB less RAM)
LOW_MEM = os.environ.get("PRAMANA_LOWMEM", "1") == "1"

STOP = set("""the a an and or of to in on for with by is are was were be been it its this that these
those as at from which who whom what when where how why should can could would will shall may might
not no do does did into than then there their them they he she his her him we our you your i me my
also such any all each other some more most very upto up out about over under after before between
same only own so too just one two three upon thus""".split())


def concept_tokens(lex: Lexicon, text: str) -> list[str]:
    return ["@" + t for t in lex.detect(text)]


def passage_index_text(lex: Lexicon, p: Passage) -> str:
    """Text fed to the dense encoder for a passage: chapter topic + passage + concept labels.
    Sanskrit verses are encoded in Devanagari (the multilingual encoder has seen Hindi, which
    shares much Ayurvedic vocabulary with Sanskrit) and carry English labels of the lexicon
    concepts they name."""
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
                 use_dense: bool = True, index_dir: Path = INDEX_DIR, use_concepts: bool = True):
        self.passages = passages if passages is not None else load_corpus()
        self.lex = lex or load_lexicon()
        self.use_concepts = use_concepts      # False = plain BM25 (ablation)
        self.rerank_weight = float(os.environ.get("PRAMANA_RERANK_WEIGHT", "1.0"))
        self._concept_cache: dict[int, set[str]] = {}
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
            self._load_dense(index_dir)

    # ------------------------------------------------------------------ dense
    def _load_dense(self, index_dir: Path) -> None:
        emb_path, ids_path = index_dir / "embeddings.npy", index_dir / "ids.json"
        if not emb_path.exists():
            return
        ids = json.loads(ids_path.read_text(encoding="utf-8"))
        if ids != [p.id for p in self.passages]:
            raise RuntimeError("Dense index is stale: rebuild with scripts/build_index.py")
        from sentence_transformers import SentenceTransformer
        from . import set_torch_threads
        set_torch_threads()
        self.encoder = SentenceTransformer(EMBED_MODEL, device="cpu")
        if LOW_MEM:
            import torch
            self.encoder = self.encoder.to(torch.bfloat16)   # halves RAM; query-side only
        self.emb = np.load(emb_path).astype(np.float32)

    def _dense_scores(self, query: str) -> np.ndarray | None:
        if self.encoder is None:
            return None
        q = self.encoder.encode(["query: " + query], normalize_embeddings=True,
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
        return toks + concept_tokens(self.lex, query) * 2

    def search(self, query: str, k: int = 5, expansions: list[str] | None = None,
               texts: set[str] | None = None, rrf_k: int = 60, pool: int = 50,
               dense_weight: float = 1.0, rerank: bool = True, rerank_pool: int = 30) -> list[Hit]:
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
        if rerank and cand:
            cand = self.rerank(query, cand, fused)
        order = cand[:k]
        return [Hit(self.passages[i], fused[i], ranks_bm.get(i), ranks_dn.get(i)) for i in order]

    def rerank(self, query: str, cand: list[int], fused: dict[int, float]) -> list[int]:
        """Concept-coverage re-ranker: fused score plus the share of the query's Ayurvedic
        concepts (lexicon ids, any language) that the passage or its chapter topic names.
        Works across English, Hindi and Sanskrit, unlike an English-only cross-encoder."""
        qc = {t for t in self.lex.ids(query) if self.lex.terms[t].cat not in ("concept",)}
        if not qc:
            return cand
        top = max(fused[i] for i in cand)
        scored = []
        for i in cand:
            p = self.passages[i]
            pc = self._concepts(i)
            cov = len(qc & pc) / len(qc)
            scored.append((fused[i] / top + self.rerank_weight * cov, i))
        scored.sort(key=lambda x: -x[0])
        return [i for _, i in scored]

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


def build_dense_index(passages: list[Passage], lex: Lexicon, out_dir: Path = INDEX_DIR,
                      batch_size: int = 32) -> None:
    from sentence_transformers import SentenceTransformer
    out_dir.mkdir(parents=True, exist_ok=True)
    import torch
    torch.set_num_threads(int(os.environ.get("PRAMANA_THREADS", "4")))
    enc = SentenceTransformer(EMBED_MODEL, device="cpu")
    enc.max_seq_length = 256          # passages are short verses or ~70-word paragraphs
    texts = ["passage: " + passage_index_text(lex, p)[:1200] for p in passages]
    emb = enc.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                     show_progress_bar=True)
    np.save(out_dir / "embeddings.npy", emb.astype(np.float16))
    (out_dir / "ids.json").write_text(json.dumps([p.id for p in passages]), encoding="utf-8")
    (out_dir / "index_meta.json").write_text(json.dumps(
        {"model": EMBED_MODEL, "n": len(passages), "dim": int(emb.shape[1])}), encoding="utf-8")


def reciprocal_rank(ranked_ids: list[str], gold: set[str]) -> float:
    for r, pid in enumerate(ranked_ids, 1):
        if pid in gold:
            return 1.0 / r
    return 0.0


def recall_at(ranked_ids: list[str], gold: set[str], k: int) -> float:
    return 1.0 if any(pid in gold for pid in ranked_ids[:k]) else 0.0


