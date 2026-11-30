from pramana.retrieval import HybridRetriever


def test_bm25_crosses_language_via_lexicon():
    r = HybridRetriever(use_dense=False)
    ids = [h.passage.id for h in r.search("दूध और मछली साथ खा सकते हैं?", k=10)]
    assert any(i in ids for i in ["CA-Sū-26.82", "CA-Sū-26.84", "AH-Sū-7.31", "SU-Sū-20-p10"])


def test_bm25_english_to_sanskrit():
    r = HybridRetriever(use_dense=False)
    ids = [h.passage.id for h in r.search("What are the seven dhatus?", k=10)]
    assert "AH-Sū-1.13" in ids
