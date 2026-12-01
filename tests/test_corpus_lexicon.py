import datetime as dt

from pramana.corpus import load_corpus
from pramana.lexicon import load_lexicon
from pramana.ritu import in_ritu_sandhi, ritu_for_date


def test_corpus_ids_unique_and_licensed():
    ps = load_corpus()
    assert len(ps) > 10000
    ids = [p.id for p in ps]
    assert len(ids) == len(set(ids))
    for p in ps:
        assert p.licence and p.source_url and p.address
        assert (p.iast if p.lang == "sa" else p.english)


def test_known_verse_text():
    P = {p.id: p for p in load_corpus()}
    assert "matsyān payasā" in P["CA-Sū-26.82"].iast
    assert "māghādyaiḥ" in P["AH-Sū-3.1"].iast
    assert P["AH-Sū-3.1"].devanagari.startswith("मास")
    assert "Triphal" in P["SU-Sū-38-p24"].english


def test_lexicon_three_scripts():
    lex = load_lexicon()
    assert {"fish", "milk"} <= lex.ids("Can fish be eaten with milk?")
    assert {"fish", "milk"} <= lex.ids("दूध और मछली साथ खा सकते हैं?")
    assert {"fish", "milk"} <= lex.ids("na matsyān payasā sahābhyavaharet")
    assert {"honey", "ghee"} <= lex.ids("madhusarpiṣī samadhṛte")
    assert "sweet" in lex.ids("madhura rasa") and "honey" not in lex.ids("madhura rasa")


def test_ritu_boundaries():
    assert ritu_for_date(dt.date(2026, 1, 1)) == "hemanta"
    assert ritu_for_date(dt.date(2026, 2, 1)) == "shishira"
    assert ritu_for_date(dt.date(2026, 8, 1)) == "varsha"
    assert ritu_for_date(dt.date(2026, 12, 1)) == "hemanta"
    assert in_ritu_sandhi(dt.date(2026, 7, 12)) and not in_ritu_sandhi(dt.date(2026, 8, 15))


def test_prakriti_quotes_are_in_their_verses():
    from pramana.prakriti import ITEMS, score
    P = {p.id: p for p in load_corpus()}
    for _, _, opts in ITEMS:
        for o in opts:
            for part in o.quote.split("..."):
                assert part.strip("-").strip() in P[o.verse].iast, (o.verse, part)
    r = score([0] * len(ITEMS))
    assert r["label"] == "vata" and r["answered"] == len(ITEMS)
