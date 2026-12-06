"""Citation lock: split the draft into sentences, check each against the passage it cites,
delete what is not supported, and abstain ("Shastra-silent") when too little survives.

Checks per sentence (all must pass):
  1. it carries at least one tag [S#] (untagged sentences are deleted);
  2. every tag points at a passage that was actually retrieved and shown to the model
     (otherwise the citation is treated as fabricated);
  3. any number in the sentence appears in a cited passage verbatim;
  4. support:
       English passage  -> NLI entailment probability >= nli_threshold
                           (multilingual MiniLM NLI), or AyurParam judge says "yes" on
                           borderline cases if the judge is enabled;
       Sanskrit passage -> term-level support: the Ayurvedic concepts named in the sentence
                           (found with the trilingual lexicon) must be named in the verse.
                           Marked "term-matched", a weaker grade shown as such in the UI.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from functools import lru_cache

from .corpus import Passage
from .lexicon import Lexicon, load_lexicon

NLI_MODEL = os.environ.get("PRAMANA_NLI_MODEL", "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7")
NLI2_MODEL = os.environ.get("PRAMANA_NLI2_MODEL", "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli")
TAG = re.compile(r"\[\s*S\s*(\d+)\s*\]")
NUM = re.compile(r"(?<![A-Za-z])\d+(?:\.\d+)?")
ENUM = re.compile(r"(?:(?<=\s)|^|(?<=[:;,]))\(?\d{1,2}[).]\s")
GENERIC_CATS = {"concept"}
# phrases that refer to the source rather than state content; removed before entailment
META = re.compile(r"\b(as per|according to|as stated in|as mentioned in|as described in|based on|in)\s+"
                  r"(the\s+|this\s+)?(passage|text|verse|context|(Su|Ca|AH)\.[^\s,]*(\s+[\d.\u00b6p]+)*|"
                  r"Sushruta|Su\u015bruta|Charaka|Caraka|Ashtanga Hridaya|A\u1e63\u1e6d\u0101\u1e45gah\u1e5bdaya)"
                  r"(\s+Sa[m\u1e43]hit[a\u0101])?\b\.?,?|\b(the|this)\s+(passage|text|verse)\s+"
                  r"(states|says|mentions|describes|explains)\s+(that\s+)?", re.I)       # too generic to count as evidence on their own


@dataclass
class SentenceCheck:
    text: str                     # sentence without tags
    tags: list[int]
    passages: list[str]           # passage ids cited
    kept: bool
    grade: str                    # "entailed" | "term-matched" | "judge" | reason for deletion
    score: float = 0.0
    detail: str = ""


@dataclass
class VerifiedAnswer:
    sentences: list[SentenceCheck]
    kept_share: float
    abstained: bool
    reason: str = ""
    cited_ids: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return " ".join(s.text for s in self.sentences if s.kept)


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text.strip())
    # keep tags attached to the sentence they close: "... milk [S1]. Next"
    parts = re.split(r"(?<=[.!?।])\s+(?=[A-Zऀ-ॿ(\"'])", text)
    out = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        # a leading orphan tag belongs to the previous sentence
        m = re.match(r"^((?:\[\s*S\s*\d+\s*\]\s*)+)(.*)$", p)
        if m and out:
            out[-1] = out[-1] + " " + m.group(1).strip()
            p = m.group(2).strip()
            if not p:
                continue
        out.append(p)
    return out


class _NLI:
    def __init__(self, model_name: str = NLI_MODEL):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        import torch
        from . import set_torch_threads
        set_torch_threads()
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).eval()
        self.device = "cuda" if torch.cuda.is_available() and os.environ.get("PRAMANA_DEVICE", "cuda") == "cuda" else "cpu"
        if self.device == "cuda":
            self.model = self.model.half().to("cuda")
        elif os.environ.get("PRAMANA_LOWMEM", "1") == "1":
            self.model = self.model.to(torch.bfloat16)
        labels = {v.lower(): int(k) for k, v in self.model.config.id2label.items()}
        self.entail_idx = labels.get("entailment", 0)

    def entail_prob(self, premise: str, hypothesis: str) -> float:
        with self.torch.no_grad():
            enc = self.tok(premise, hypothesis, truncation="only_first", max_length=512,
                           return_tensors="pt").to(self.device)
            logits = self.model(**enc).logits[0]
            return float(self.torch.softmax(logits.float(), -1)[self.entail_idx])


@lru_cache(maxsize=2)
def get_nli(model_name: str = NLI_MODEL) -> _NLI:
    return _NLI(model_name)


def _windows(text: str, size: int = 90, stride: int = 60) -> list[str]:
    w = text.split()
    if len(w) <= size:
        return [text]
    return [" ".join(w[i:i + size]) for i in range(0, max(1, len(w) - size + stride), stride)]


# words too generic to show that a sentence is about the question
GENERIC_WORDS = set("""can could should would will shall must may might does did done have has had been being
eaten eat eating take taken taking taker used use using given give good bad also which what when where
whom whose that this these those there their they them then than with without from into onto about
other such some more most very much many like person people body thing things time times ayurveda
ayurvedic according classical texts text verse passage says said state states stated describe described
should combination together along while after before during""".split())
DANGLING = re.compile(r"\b(with|and|or|of|the|a|an|to|in|by|for|from|as|nor|is|are|be)\s*[.,;:]?\s*$", re.I)


NOT_A_CLAIM = re.compile(r"\b(passage|text|verse|context)s?\b.{0,30}\b(does not|doesn't|do not|is not)\b"
                         r"|\bnot (mentioned|stated|explained|described) (in|by)\b", re.I)


def _content(text: str) -> set[str]:
    from .translit import tokens
    generic = _generic_folded()
    return {t[:5] for t in tokens(text) if len(t) >= 3 and t not in generic}


@lru_cache(maxsize=1)
def _generic_folded() -> frozenset:
    from .translit import tokens
    return frozenset(t for w in GENERIC_WORDS for t in tokens(w)) | frozenset(
        tokens('not the and for are was were its his her him our you your who how why all any'))


class CitationVerifier:
    def __init__(self, lex: Lexicon | None = None, nli_threshold: float = 0.5,
                 term_coverage: float = 0.6, tau: float = 0.5, use_nli: bool = True,
                 judge=None, judge_band: tuple[float, float] = (0.25, 0.5)):
        self.lex = lex or load_lexicon()
        self.nli_threshold = nli_threshold
        self.term_coverage = term_coverage
        self.tau = tau
        self.use_nli = use_nli
        self.judge = judge                  # callable(passage_text, claim) -> bool (AyurParam)
        self.judge_band = judge_band

    # ------------------------------------------------------------------ support tests
    def english_support(self, sentence: str, p: Passage) -> tuple[float, str]:
        if not self.use_nli:
            return self._lexical_overlap(sentence, p.body), "lexical"
        nli = get_nli()
        hyp = META.sub(" ", re.sub(r"^(yes|no)\s*[,.:-]\s*", "", sentence, flags=re.I)).strip()
        best = max(nli.entail_prob(w, hyp) for w in _windows(p.body))
        if NLI2_MODEL and best >= self.nli_threshold:
            # second, English-only NLI model must agree (two-model agreement cuts false keeps)
            nli2 = get_nli(NLI2_MODEL)
            best = min(best, max(nli2.entail_prob(w, hyp) for w in _windows(p.body)))
            return best, "nli x2"
        return best, "nli"

    def _lexical_overlap(self, sentence: str, body: str) -> float:
        from .translit import tokens
        s = {t for t in tokens(sentence) if len(t) > 3}
        b = set(tokens(body))
        return len(s & b) / max(1, len(s))

    def sanskrit_support(self, sentence: str, p: Passage) -> tuple[float, str]:
        claim_terms = {t for t in self.lex.ids(sentence)
                       if self.lex.terms[t].cat not in GENERIC_CATS}
        verse_terms = self.lex.ids(p.body)
        if not claim_terms:
            return 0.0, "no Ayurvedic terms in sentence to match"
        cov = len(claim_terms & verse_terms) / len(claim_terms)
        missing = sorted(claim_terms - verse_terms)
        return cov, ("missing: " + ", ".join(missing)) if missing else "all terms found"

    # ------------------------------------------------------------------ main
    def on_topic(self, sentence: str, question: str) -> bool:
        """A sentence is on topic if it shares an Ayurvedic concept or a content word with the
        question. Sentences copied from a passage that is about something else are dropped."""
        q_ids = {t for t in self.lex.ids(question) if self.lex.terms[t].cat not in GENERIC_CATS}
        q_words = _content(question)
        if not q_ids and not q_words:
            return True
        s_words = _content(sentence)
        if q_words and s_words and not any("ऀ" <= ch <= "ॿ" for ch in question + sentence):
            return bool(q_words & s_words)        # same-language: exact content-word overlap
        return bool(q_ids & self.lex.ids(sentence)) or bool(q_words & s_words)

    def verify(self, draft: str, context: list[Passage], question: str | None = None) -> VerifiedAnswer:
        tagmap = {i + 1: p for i, p in enumerate(context)}
        checks: list[SentenceCheck] = []
        self.off_topic: list[str] = []
        for raw in split_sentences(draft):
            tags = [int(t) for t in TAG.findall(raw)]
            text = TAG.sub("", raw).strip()
            text = re.sub(r"\s+([.,;:!?।])", r"\1", text).strip()
            if not text or len(text.split()) < 3:
                continue
            text = META.sub(" ", text)
            text = re.sub(r"\s+([.,;:!?।])", r"\1", re.sub(r"\s{2,}", " ", text)).strip(" ,")
            if text.rstrip(". ").endswith("?") or NOT_A_CLAIM.search(text):
                self.off_topic.append(text)           # a question echoed back, or "the passage does not say"
                continue
            if DANGLING.search(text):
                # a sentence cut off mid-list ("should not be eaten in combination with.")
                self.off_topic.append(text)
                continue
            if question and not self.on_topic(text, question):
                self.off_topic.append(text)
                continue
            if not tags:
                checks.append(SentenceCheck(text, [], [], False, "deleted: no citation"))
                continue
            bad = [t for t in tags if t not in tagmap]
            if bad:
                checks.append(SentenceCheck(text, tags, [], False,
                                            f"deleted: cites passage S{bad[0]} that was not retrieved"))
                continue
            cited = [tagmap[t] for t in dict.fromkeys(tags)]
            nums = NUM.findall(ENUM.sub(" ", text))      # list markers "1)" are not claims
            if nums:
                bodies = " ".join(p.body for p in cited)
                missing = [n for n in nums if n not in bodies]
                if missing:
                    checks.append(SentenceCheck(text, tags, [p.id for p in cited], False,
                                                f"deleted: number {missing[0]} not in cited passage"))
                    continue
            best, grade, detail = 0.0, "deleted: not supported by cited passage", ""
            supporting: list[str] = []
            for p in cited:
                if p.lang == "en":
                    s, how = self.english_support(text, p)
                    if s >= self.nli_threshold:
                        supporting.append(p.id)
                        if s > best or not grade.startswith(("entailed", "term")):
                            best, grade, detail = s, "entailed", f"{how} {s:.2f} vs {p.address}"
                    elif (self.judge is not None and self.judge_band[0] <= s < self.judge_band[1]
                          and self.judge(p.body, text)):
                        supporting.append(p.id)
                        best, grade, detail = s, "judge", f"AyurParam judge yes; nli {s:.2f}"
                    elif s > best and not grade.startswith(("entailed", "term", "judge")):
                        best, detail = s, f"{how} {s:.2f} < {self.nli_threshold}"
                else:
                    s, why = self.sanskrit_support(text, p)
                    if s >= self.term_coverage:
                        supporting.append(p.id)
                    if s >= self.term_coverage and not grade.startswith("entailed"):
                        if s > best or not grade.startswith("term"):
                            best, grade, detail = s, "term-matched", f"{why} ({p.address})"
                    elif s > best and not grade.startswith(("entailed", "term", "judge")):
                        best, detail = s, why
            kept = grade in ("entailed", "term-matched", "judge")
            # a kept sentence keeps only the passages that individually support it
            shown = supporting if kept else [p.id for p in cited]
            checks.append(SentenceCheck(text, tags, shown, kept, grade, best, detail))
        n = len(checks)
        kept_n = sum(c.kept for c in checks)
        share = kept_n / n if n else 0.0
        abstain = kept_n == 0 or share < self.tau
        reason = ""
        if n == 0:
            reason = "model produced no usable sentences"
        elif kept_n == 0:
            reason = "no sentence was supported by its cited passage"
        elif share < self.tau:
            reason = f"only {kept_n}/{n} sentences supported (threshold {self.tau:.0%})"
        cited_ids = list(dict.fromkeys(pid for c in checks if c.kept for pid in c.passages))
        return VerifiedAnswer(checks, share, abstain, reason, cited_ids)
