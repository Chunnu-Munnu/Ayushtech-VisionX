from pramana.ckg import PatientContext
from pramana.corpus import load_corpus
from pramana.generator import EchoGenerator
from pramana.pipeline import Pramana
from pramana.retrieval import HybridRetriever
from pramana.verify import CitationVerifier, split_sentences

P = {p.id: p for p in load_corpus()}


def verifier():
    return CitationVerifier(use_nli=False, nli_threshold=0.5, tau=0.5)


def test_split_keeps_tags():
    s = split_sentences("Fish is not taken with milk [S1]. Honey is cold [S2].")
    assert s == ["Fish is not taken with milk [S1].", "Honey is cold [S2]."]


def test_untagged_and_fabricated_citations_are_deleted():
    ctx = [P["SU-Sū-20-p10"]]
    v = verifier().verify("All fish should not be taken with milk [S1]. Fish is healthy. "
                          "Milk cures everything [S7].", ctx)
    grades = [c.grade for c in v.sentences]
    assert grades[0] == "entailed"
    assert grades[1].startswith("deleted: no citation")
    assert "not retrieved" in grades[2]


def test_number_must_appear_in_passage():
    v = verifier().verify("Take 40 grams of fish with milk daily [S1].", [P["SU-Sū-20-p10"]])
    assert not v.sentences[0].kept and "number" in v.sentences[0].grade


def test_sanskrit_term_match():
    v = verifier().verify("Fish should not be eaten with milk [S1].", [P["CA-Sū-26.82"]])
    assert v.sentences[0].kept and v.sentences[0].grade == "term-matched"
    v = verifier().verify("Ghee improves memory [S1].", [P["CA-Sū-26.82"]])
    assert not v.sentences[0].kept and v.abstained


def make(reply):
    return Pramana(EchoGenerator(reply), retriever=HybridRetriever(use_dense=False),
                   verifier=verifier(), use_planner=False)


def test_pipeline_answers_with_citations():
    res = make("All fish should not be taken with milk.").answer("Can fish be eaten with milk?",
                                                                    PatientContext())
    assert not res.abstained and res.sentences
    assert all(s.passage_ids for s in res.sentences)
    assert "vir-fish-milk" in {f.edge_id for f in res.gate.flags}


def test_pipeline_abstains_when_model_says_none():
    res = make("NONE").answer("What is the price of triphala?", PatientContext())
    assert res.abstained and not res.sentences


def test_red_flag_short_circuits():
    res = make("anything").answer("I have crushing chest pain, which herb?", PatientContext())
    assert res.red_flag and not res.sentences


def test_child_hides_dose_sentences():
    res = make("Give 2 grams with honey.").answer("dose of triphala for a child", PatientContext(age_years=4))
    assert all("gram" not in s.text for s in res.sentences)
