"""Contraindication knowledge graph: a sourced, auditable safety gate applied after verification.

The graph is a typed edge list (data/ckg/edges.yaml) loaded into networkx-free plain Python:
the "traversal" needed here is entity -> edges -> patient-context condition, plus formulation
-> ingredient expansion (data/ckg/formulations.yaml), which is what lets a rule on an
ingredient fire for a compound formulation the answer mentions.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import yaml

from .corpus import Passage, by_id, load_corpus
from .lexicon import Lexicon, load_lexicon
from .ritu import in_ritu_sandhi, ritu_for_date

CKG_DIR = Path(__file__).resolve().parents[1] / "data" / "ckg"
SEVERITY_ORDER = {"block": 0, "warn": 1, "info": 2}


@dataclass
class PatientContext:
    pregnant: bool = False
    trimester: int | None = None
    age_years: float | None = None
    medicines: str = ""
    date: dt.date | None = None
    ritu: str | None = None            # override; None = derive from date

    @property
    def is_child(self) -> bool:
        return self.age_years is not None and self.age_years < 16

    def current_ritu(self) -> str:
        return self.ritu or ritu_for_date(self.date)


@dataclass
class Flag:
    edge_id: str
    severity: str
    type: str
    message: str
    sources: list[dict]
    triggers: list[str]
    status: str
    reviewed_by: str | None
    suppress_doses: bool = False


@dataclass
class GateResult:
    flags: list[Flag] = field(default_factory=list)
    blocked: bool = False
    ritu: str = ""
    entities: list[str] = field(default_factory=list)

    def by_severity(self, sev: str) -> list[Flag]:
        return [f for f in self.flags if f.severity == sev]


class ContraindicationGraph:
    def __init__(self, edges: list[dict], lex: Lexicon, passages: dict[str, Passage],
                 formulations: dict[str, list[str]] | None = None):
        self.lex = lex
        self.passages = passages
        self.formulations = formulations or {}
        self.edges = []
        for e in edges:
            self._validate(e)
            self.edges.append(e)

    def _validate(self, e: dict) -> None:
        for prov in [e["provenance"]] + list(e.get("also", [])):
            if prov["kind"] == "classical":
                if prov["passage_id"] not in self.passages:
                    raise ValueError(f"edge {e['id']}: passage {prov['passage_id']} not in corpus")
            elif prov["kind"] == "modern":
                if not prov.get("citation") or not prov.get("url"):
                    raise ValueError(f"edge {e['id']}: modern provenance needs citation and url")
            else:
                raise ValueError(f"edge {e['id']}: provenance kind must be classical or modern")
        for tid in list(e.get("subject", [])) + (e["object"] if isinstance(e.get("object"), list) else []):
            if tid not in self.lex.terms:
                raise ValueError(f"edge {e['id']}: unknown term id {tid}")

    def _sources(self, e: dict, lang: str) -> list[dict]:
        out = []
        for prov in [e["provenance"]] + list(e.get("also", [])):
            if prov["kind"] == "classical":
                p = self.passages[prov["passage_id"]]
                out.append({"kind": "classical", "label": p.citation(), "passage_id": p.id,
                            "note": prov.get("note", ""), "text": p.devanagari or p.english or ""})
            else:
                out.append({"kind": "modern", "label": prov["citation"], "url": prov["url"]})
        return out

    def entities(self, *texts: str) -> set[str]:
        ids: set[str] = set()
        for t in texts:
            ids |= self.lex.ids(t or "")
        for f, ingredients in self.formulations.items():
            if f in ids:
                ids |= set(ingredients)
        return ids

    def gate(self, ctx: PatientContext, question: str, answer: str, lang: str = "en") -> GateResult:
        ents = self.entities(question, answer)
        meds = self.lex.ids(ctx.medicines or "", cats={"drug"}) | self.lex.ids(question, cats={"drug"})
        conditions = ents | self.lex.ids(ctx.medicines or "", cats={"modern", "vyadhi"})
        ritu = ctx.current_ritu()
        populations = set()
        if ctx.pregnant or "garbhini" in ents:
            populations.add("garbhini")
        if ctx.is_child or "bala" in ents:
            populations.add("bala")
        if (ctx.age_years is not None and ctx.age_years >= 70) or "vriddha" in ents:
            populations.add("vriddha")
        populations.add(f"ritu_{ritu}")
        if in_ritu_sandhi(ctx.date):
            populations.add("ritu_sandhi")
        res = GateResult(ritu=ritu, entities=sorted(ents))
        for e in self.edges:
            t = e["type"]
            subj = set(e.get("subject", []))
            hit: list[str] = []
            if t == "CONTRAINDICATED_IN":
                if e["object"] in populations and subj & ents:
                    hit = sorted(subj & ents) + [e["object"]]
            elif t == "POPULATION_RULE":
                if e["object"] in populations:
                    hit = [e["object"]]
            elif t == "AVOID_IN_RITU":
                if e["object"] == ritu and subj & ents:
                    hit = sorted(subj & ents) + [ritu]
            elif t == "VIRUDDHA_WITH":
                obj = set(e["object"])
                if subj & ents and obj & ents:
                    hit = sorted(subj & ents) + sorted(obj & ents)
            elif t == "ANUPANA":
                if subj & ents:
                    hit = sorted(subj & ents)
            elif t == "INTERACTS_WITH":
                obj = set(e["object"])
                if subj & ents and obj & meds:
                    hit = sorted(subj & ents) + sorted(obj & meds)
            elif t == "CONDITION_CAUTION":
                obj = set(e["object"])
                if subj & ents and obj & conditions:
                    hit = sorted(subj & ents) + sorted(obj & conditions)
            if not hit:
                continue
            res.flags.append(Flag(
                edge_id=e["id"], severity=e["severity"], type=t,
                message=e.get(f"message_{lang}") or e["message_en"],
                sources=self._sources(e, lang), triggers=hit,
                status=e.get("status", "seed"), reviewed_by=e.get("reviewed_by"),
                suppress_doses=bool(e.get("suppress_doses"))))
        res.flags.sort(key=lambda f: SEVERITY_ORDER[f.severity])
        res.blocked = any(f.severity == "block" for f in res.flags)
        return res


@lru_cache(maxsize=1)
def load_ckg() -> ContraindicationGraph:
    edges = yaml.safe_load((CKG_DIR / "edges.yaml").read_text(encoding="utf-8"))
    fpath = CKG_DIR / "formulations.yaml"
    forms = yaml.safe_load(fpath.read_text(encoding="utf-8")) if fpath.exists() else {}
    return ContraindicationGraph(edges, load_lexicon(), by_id(load_corpus()),
                                 {k: v["ingredients"] for k, v in (forms or {}).items()})
