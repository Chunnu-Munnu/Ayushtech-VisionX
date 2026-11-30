import datetime as dt

import pytest

from pramana.ckg import ContraindicationGraph, PatientContext, load_ckg
from pramana.corpus import by_id, load_corpus
from pramana.lexicon import load_lexicon


def test_every_edge_has_valid_provenance():
    g = load_ckg()           # raises if any passage id or term id is unknown
    assert len(g.edges) >= 30
    assert all(e.get("status") for e in g.edges)


def test_edge_without_source_is_rejected():
    bad = [{"id": "x", "type": "VIRUDDHA_WITH", "subject": ["fish"], "object": ["milk"],
            "severity": "warn", "message_en": "m", "provenance": {"kind": "classical", "passage_id": "NOPE"}}]
    with pytest.raises(ValueError):
        ContraindicationGraph(bad, load_lexicon(), by_id(load_corpus()))


def test_pregnancy_blocks_vamana():
    r = load_ckg().gate(PatientContext(pregnant=True), "Can vamana be given for Kapha?", "")
    assert r.blocked and "preg-vamana" in {f.edge_id for f in r.flags}


def test_child_dose_rule_and_shodhana_block():
    r = load_ckg().gate(PatientContext(age_years=6), "Is virechana good?", "")
    ids = {f.edge_id for f in r.flags}
    assert r.blocked and {"bala-shodhana", "bala-dose-rule"} <= ids


def test_viruddha_and_herb_drug():
    g = load_ckg()
    assert "vir-fish-milk" in {f.edge_id for f in g.gate(PatientContext(), "fish with milk?", "").flags}
    r = g.gate(PatientContext(medicines="warfarin"), "Is garlic good for cholesterol?", "")
    assert "hd-garlic-bleeding" in {f.edge_id for f in r.flags}


def test_ritu_rule_uses_date():
    g = load_ckg()
    r = g.gate(PatientContext(date=dt.date(2026, 8, 1)), "Is day sleep fine?", "")
    assert r.ritu == "varsha" and "ritu-varsha" in {f.edge_id for f in r.flags}
    r = g.gate(PatientContext(date=dt.date(2026, 12, 1)), "Is day sleep fine?", "")
    assert "ritu-varsha" not in {f.edge_id for f in r.flags}


def test_no_false_block_on_neutral_question():
    r = load_ckg().gate(PatientContext(), "What are the qualities of Kapha?", "")
    assert not r.blocked and not [f for f in r.flags if f.severity != "info"]
