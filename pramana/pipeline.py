"""PRAMANA request path: red-flag triage -> query planning (AyurParam) -> hybrid retrieval ->
cited generation (AyurParam) -> citation lock / abstention -> contraindication gate ->
optional Hindi rendering (AyurParam) -> audit record."""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .ckg import ContraindicationGraph, GateResult, PatientContext, load_ckg
from .corpus import Passage
from .generator import build_plain_prompt, build_rag_prompt, build_verse_prompt
from .lexicon import load_lexicon
from .retrieval import HybridRetriever
from .translit import has_devanagari
from .verify import CitationVerifier, VerifiedAnswer

AUDIT_PATH = Path(os.environ.get("PRAMANA_AUDIT", Path(__file__).resolve().parents[1] / "logs" / "audit.jsonl"))
NOT_RELEVANT = re.compile(
    r"\b(passage|text|verse|context)s?\b.{0,40}\b(does not|doesn't|do not|did not|is not|isn't)\b.{0,30}"
    r"\b(help|answer|mention|say|provide|contain|address|discuss|describe|relevant|related)"
    r"|\b(not|no)\b.{0,15}\b(provided|mentioned|stated|given|found|information)\b.{0,30}\b(passage|text|verse|context)\b"
    r"|^(the )?answer is not\b", re.I)
DOSE_RE = re.compile(r"\b(\d+(\.\d+)?\s*(mg|g|gm|grams?|ml|tola|masha|māṣa|rati|ratti|karsha|pala|tablets?|"
                     r"capsules?|teaspoons?|tsp|spoons?|drops?)|dose|dosage)\b", re.I)


@dataclass
class FinalSentence:
    text: str
    text_hi: str | None
    passage_ids: list[str]
    grade: str
    score: float = 0.0


@dataclass
class PramanaResult:
    question: str
    lang: str
    query_used: str
    planner_terms: list[str]
    hits: list[Passage]
    draft: str
    verified: VerifiedAnswer | None
    abstained: bool
    gate: GateResult | None
    sentences: list[FinalSentence]
    concepts: dict[str, list[str]]
    timings: dict[str, float]
    red_flag: list[str] = field(default_factory=list)
    blocked: bool = False
    removed_for_child: int = 0
    mode: str = "vaidya"
    mode_notes: list[str] = field(default_factory=list)
    hyde: str = ""
    hit_scores: list[float] = field(default_factory=list)

    def to_json(self) -> dict:
        return {
            "question": self.question, "lang": self.lang, "query_used": self.query_used,
            "planner_terms": self.planner_terms,
            "retrieved": [p.id for p in self.hits], "draft": self.draft,
            "abstained": self.abstained, "blocked": self.blocked, "red_flag": self.red_flag,
            "answer": [asdict(s) for s in self.sentences],
            "deleted": [asdict(c) for c in (self.verified.sentences if self.verified else []) if not c.kept],
            "rules": [f.edge_id for f in (self.gate.flags if self.gate else [])],
            "timings": self.timings,
            "mode": self.mode,
            "hyde": self.hyde,
        }


class Pramana:
    def __init__(self, generator, retriever: HybridRetriever | None = None,
                 verifier: CitationVerifier | None = None, ckg: ContraindicationGraph | None = None,
                 k: int = 5, use_planner: bool = True, audit: bool = False,
                 mode: str = "per_verse", k_gen: int = 4):
        self.gen = generator
        self.lex = load_lexicon()
        self._retriever = retriever          # loaded on first use (keeps staged runs small)
        self._verifier = verifier
        self.ckg = ckg or load_ckg()
        self.k = int(os.environ.get("PRAMANA_K", k))
        self.use_planner = use_planner
        self.neighbors = os.environ.get("PRAMANA_NEIGHBORS", "0") == "1"
        self._pos = None
        self.audit = audit
        self.mode = mode            # "per_verse" (default) or "joint"
        self.use_hyde = os.environ.get("PRAMANA_HYDE", "1") == "1"
        self.k_gen = int(os.environ.get("PRAMANA_KGEN", k_gen))   # passages sent to the generator

    def expand_context(self, passages: list[Passage]) -> list[Passage]:
        """Add the previous and next passage of the same chapter to what AyurParam reads and what
        the verifier checks against (a statement often runs across two verses). The id and address
        stay those of the retrieved passage."""
        if not self.neighbors or not passages:
            return passages
        import dataclasses
        from .corpus import load_corpus
        C = load_corpus()
        if self._pos is None:
            self._pos = {p.id: i for i, p in enumerate(C)}
        out = []
        for p in passages:
            i = self._pos.get(p.id)
            if i is None:
                out.append(p)
                continue
            same = lambda q: q.text == p.text and q.sthana == p.sthana and q.chapter == p.chapter
            prev = C[i - 1] if i > 0 and same(C[i - 1]) else None
            nxt = C[i + 1] if i + 1 < len(C) and same(C[i + 1]) else None
            field = "english" if p.lang == "en" else "iast"
            parts = [getattr(x, field) or "" for x in (prev, p, nxt) if x is not None]
            out.append(dataclasses.replace(p, **{field: " / ".join(parts) if p.lang != "en" else " ".join(parts)}))
        return out

    @property
    def retriever(self) -> HybridRetriever:
        if self._retriever is None:
            self._retriever = HybridRetriever(lex=self.lex)
        return self._retriever

    @property
    def verifier(self) -> CitationVerifier:
        if self._verifier is None:
            self._verifier = CitationVerifier(lex=self.lex)
        return self._verifier

    # ------------------------------------------------------------------ AyurParam helper calls
    def plan(self, question: str) -> tuple[str, list[str]]:
        """AyurParam rewrites a colloquial or Hindi question into English Ayurvedic search terms."""
        prompt = build_plain_prompt(
            "Rewrite the following question as one short English search query that uses the "
            "Ayurvedic Sanskrit terms a Vaidya would use. Reply with the query only.\n"
            f"Question: {question}")
        out = self.gen.generate(prompt, max_tokens=40, temperature=0.0).text
        out = out.strip().split("\n")[0][:200]
        terms = [t for t in re.findall(r"[A-Za-zĀ-ɏḀ-ỿ]+", out) if len(t) > 3]
        return out, terms

    def generate_per_verse(self, question: str, passages: list[Passage], stream_cb=None,
                           style: str = "vaidya") -> str:
        """Ask AyurParam about each passage separately; tag each reply with its passage."""
        passages = self.expand_context(passages)
        merged: dict[str, tuple[str, list[int]]] = {}     # normalised sentence -> (text, tags)
        for i, p in enumerate(passages, 1):
            out = self.gen.generate(build_verse_prompt(question, p, style=style,
                                                       max_chars=1400 if self.neighbors else 700), max_tokens=110,
                                    temperature=0.1).text.strip()
            if not out or out.upper().startswith("NONE") or "SHASTRA-SILENT" in out.upper():
                continue
            first = re.split(r"(?<=[.!?।])\s+", out)[0]
            if NOT_RELEVANT.search(first):
                # the model says this passage does not answer; anything after that is its own knowledge
                continue
            for sent in re.split(r"(?<=[.!?।])\s+", out):
                sent = re.sub(r"\[\s*S?\s*\d+\s*\]", "", sent).strip()
                # a bare "Yes,"/"No," opener carries no content and confuses entailment
                sent = re.sub(r"^(yes|no)\s*[,.:-]\s*", "", sent, flags=re.I).strip()
                if len(sent.split()) < 3 or sent.upper().startswith("NONE") or NOT_RELEVANT.search(sent):
                    continue
                sent = sent[0].upper() + sent[1:]
                key = re.sub(r"\W+", " ", sent.lower()).strip()
                if key in merged:
                    merged[key][1].append(i)              # same claim from several passages
                else:
                    merged[key] = (sent.rstrip("."), [i])
            if stream_cb:
                stream_cb(" ".join(t for t, _ in merged.values()))
        if not merged:
            return "SHASTRA-SILENT"
        return " ".join(f"{t} {''.join(f'[S{i}]' for i in tags)}." for t, tags in merged.values())

    def hyde(self, question: str) -> str:
        """HyDE: AyurParam writes a short hypothetical English answer in Ayurvedic terms. It is used
        only as a retrieval query (embedded and added to BM25), never shown or cited."""
        prompt = build_plain_prompt(
            f"{question}\nAnswer in two short English sentences using the Ayurvedic Sanskrit terms "
            "a classical text would use.")
        return self.gen.generate(prompt, max_tokens=70, temperature=0.0).text.strip().replace("\n", " ")[:400]

    def translate_hi(self, sentence: str) -> str:
        prompt = build_plain_prompt(
            "Translate the following sentence into simple Hindi. Keep Sanskrit and Ayurvedic terms "
            f"as they are. Reply with the translation only.\nSentence: {sentence}")
        return self.gen.generate(prompt, max_tokens=120, temperature=0.0).text.strip().split("\n")[0]

    # ------------------------------------------------------------------ main entry
    def answer(self, question: str, ctx: PatientContext | None = None, out_lang: str | None = None,
               stream_cb=None, mode: str = "vaidya") -> PramanaResult:
        """mode: 'vaidya' (full detail), 'student' (study view, no doses),
        'patient' (simple language, no doses, procedures referred to a Vaidya)."""
        ctx = ctx or PatientContext()
        t0 = time.perf_counter()
        timings: dict[str, float] = {}
        lang = "hi" if has_devanagari(question) else "en"
        out_lang = out_lang or lang

        red = sorted(self.lex.ids(question, cats={"redflag"}))
        if red:
            return PramanaResult(question, lang, question, [], [], "", None, True, None, [], {},
                                 {"total": time.perf_counter() - t0}, red_flag=red)

        query, planner_terms = question, []
        if self.use_planner and (lang == "hi" or len(self.lex.detect(question)) == 0):
            t = time.perf_counter()
            query, planner_terms = self.plan(question)
            timings["plan"] = time.perf_counter() - t

        hyde_text = ""
        if self.use_hyde:
            t = time.perf_counter()
            hyde_text = self.hyde(question)
            timings["hyde"] = time.perf_counter() - t

        t = time.perf_counter()
        raw_hits = self.retriever.search(
            question + " " + (query if query != question else ""), k=self.k,
            expansions=planner_terms + ([hyde_text] if hyde_text else []))
        hits = [h.passage for h in raw_hits]
        self._last_hit_scores = [round(float(h.score), 5) for h in raw_hits]
        self._last_hyde = hyde_text
        timings["retrieve"] = time.perf_counter() - t

        t = time.perf_counter()
        gen_q = question if lang == "en" else query
        if self.mode == "joint":
            draft = self.gen.generate(build_rag_prompt(gen_q, hits), max_tokens=220, temperature=0.1,
                                      stream_cb=stream_cb).text
        else:
            draft = self.generate_per_verse(gen_q, hits[:self.k_gen], stream_cb, style=mode)
        timings["generate"] = time.perf_counter() - t

        return self.finish(question, ctx, out_lang, mode, lang, query, planner_terms, hits, draft,
                           timings, t0)

    def needs_plan(self, question: str) -> bool:
        lang = "hi" if has_devanagari(question) else "en"
        return self.use_planner and (lang == "hi" or len(self.lex.detect(question)) == 0)

    def finish(self, question: str, ctx: PatientContext, out_lang: str, mode: str, lang: str,
               query: str, planner_terms: list[str], hits: list[Passage], draft: str,
               timings: dict[str, float], t0: float) -> PramanaResult:
        """Citation lock, safety gate, mode rules and optional Hindi rendering.
        Split from answer() so that a staged evaluation can run generation and verification
        in separate processes (smaller peak RAM) with exactly the same logic."""
        t = time.perf_counter()
        if "SHASTRA-SILENT" in draft.upper().replace(" ", "-") and len(draft) < 40:
            verified = VerifiedAnswer([], 0.0, True, "model reported the passages are silent", [])
        else:
            try:
                verified = self.verifier.verify(
                    draft, self.expand_context(hits), question=question + (" " + query if query != question else ""))
            except TypeError:                     # verifier without the relevance filter
                verified = self.verifier.verify(draft, hits)
        timings["verify"] = time.perf_counter() - t

        kept = [c for c in verified.sentences if c.kept] if not verified.abstained else []
        gate = self.ckg.gate(ctx, question, " ".join(c.text for c in kept), lang=out_lang)
        removed = 0
        if mode in ("student", "patient") or any(f.suppress_doses for f in gate.flags):
            before = len(kept)
            kept = [c for c in kept if not DOSE_RE.search(c.text)]
            removed = before - len(kept)

        sentences = []
        t = time.perf_counter()
        for c in kept:
            hi = self.translate_hi(c.text) if out_lang == "hi" and not gate.blocked else None
            sentences.append(FinalSentence(c.text, hi, c.passages, c.grade, round(c.score, 3)))
        if out_lang == "hi":
            timings["translate"] = time.perf_counter() - t

        cited = [p for p in hits if p.id in {pid for s in sentences for pid in s.passage_ids}] or hits[:3]
        concepts = self.concepts(cited)
        timings["total"] = time.perf_counter() - t0
        notes = []
        if mode == "patient":
            procs = self.lex.ids(question + " " + " ".join(s.text for s in sentences), cats={"therapy"})
            if procs:
                notes.append("procedure")      # rendered as: only under a qualified Vaidya
            notes.append("consult")
        res = PramanaResult(question, lang, query, planner_terms, hits, draft, verified,
                            verified.abstained or not sentences, gate, sentences, concepts, timings,
                            blocked=gate.blocked, removed_for_child=removed, mode=mode,
                            mode_notes=notes)
        res.hyde = getattr(self, "_last_hyde", "")
        res.hit_scores = getattr(self, "_last_hit_scores", [])
        self._last_hyde, self._last_hit_scores = "", []
        if self.audit:
            self._audit(res)
        return res

    def concepts(self, passages: list[Passage]) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {"dosha": [], "dhatu": [], "agni": []}
        for p in passages:
            for tid in self.lex.detect(p.body):
                cat = self.lex.terms[tid].cat
                if cat in out and tid not in out[cat]:
                    out[cat].append(tid)
        return out

    def baseline(self, question: str, max_tokens: int = 220) -> str:
        """AyurParam alone, no retrieval and no gate (the comparison baseline)."""
        return self.gen.generate(build_plain_prompt(question), max_tokens=max_tokens,
                                 temperature=0.1).text

    def _audit(self, res: PramanaResult) -> None:
        AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
        rec = res.to_json()
        rec["question"] = hashlib.sha256(res.question.encode()).hexdigest()[:16]   # no raw text
        rec.pop("draft", None)
        rec["model"] = getattr(self.gen, "model_path", getattr(self.gen, "name", "?"))
        rec["ts"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        with open(AUDIT_PATH, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
