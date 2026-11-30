"""Build the verse-addressed PRAMANA corpus from downloaded open sources.

Inputs (downloaded with curl, never edited by hand) live OUTSIDE the repo in
../downloads/ and are treated as untrusted data. Run with:  python -I scripts/build_corpus.py

Sources
  1. GRETIL  sa_agniveza-carakasaMhitA-parts-comm.xml   (Caraka Samhita, selected parts, Trikamji ed.)
  2. GRETIL  sa_vAgbhaTa-aSTAGgahRdayasUtra.xml         (Ashtanga Hridaya, Das & Emmerick transcription)
     Both: Creative Commons BY-NC-SA 4.0 (stated in each TEI header).
  3. archive.org englishtranslati01susruoft / englishtranslati00susruoft
     K. L. Bhishagratna, "An English Translation of the Sushruta Samhita", Calcutta 1907 / 1911.
     Public domain (published before 1929; archive.org status NOT_IN_COPYRIGHT).

Output: data/corpus/{caraka,ashtanga_hridaya,sushruta}.jsonl and data/corpus/build_manifest.json
Nothing is invented: every passage is copied from the source file, and every address is
read from the source markup (GRETIL verse markers) or from the printed chapter heading and
running page header (Bhishagratna).
"""
from __future__ import annotations

import hashlib
import html
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DOWNLOADS = REPO.parent / "downloads"
OUT = REPO / "data" / "corpus"

sys.path.insert(0, str(REPO))
from pramana.translit import iast_to_devanagari  # noqa: E402

CARAKA_STHANA = {1: ("Sūtrasthāna", "Sū"), 2: ("Nidānasthāna", "Ni"), 3: ("Vimānasthāna", "Vi"),
                 4: ("Śārīrasthāna", "Śā"), 5: ("Indriyasthāna", "In"), 6: ("Cikitsāsthāna", "Ci"),
                 7: ("Kalpasthāna", "Ka"), 8: ("Siddhisthāna", "Si")}
AH_STHANA = {"Sūtrasthāna": "Sū", "Śārīrasthāna": "Śā", "Nidānasthāna": "Ni",
             "Cikitsāsthāna": "Ci", "Kalpasthāna": "Ka", "Uttarasthāna": "U"}

GRETIL_LICENCE = "CC BY-NC-SA 4.0"
GRETIL_URL = "https://gretil.sub.uni-goettingen.de/gretil/corpustei/{}"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def strip_tags(line: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", line))


# --------------------------------------------------------------------------- Caraka
def build_caraka(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8")
    body = text[text.find("<body>"):]
    lines = [strip_tags(l).rstrip() for l in body.splitlines()]
    out, buf, in_comm = [], [], False
    marker = re.compile(r"//\s*Car_(\d+),([\d.]+)\s*$")
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        if line.startswith("[{"):           # start of Ayurvedadipika commentary block
            in_comm = True
        if in_comm:
            if line.endswith("]"):
                in_comm = False
            continue
        m = marker.search(line)
        buf.append(marker.sub("", line).strip(" /"))
        if not m:
            continue
        sthana_no, rest = int(m.group(1)), m.group(2)
        parts = rest.split(".")
        verse_lines = [b for b in buf if b]
        buf = []
        if sthana_no == 6 and len(parts) == 2 and parts[0] in ("1", "2"):
            # Cikitsasthana 1-2 have four padas; two-level markers here are ambiguous
            # (pada or verse?), so they are left out rather than guessed.
            continue
        sth_name, sth_abbr = CARAKA_STHANA[sthana_no]
        if len(parts) == 3:
            chapter, pada, verse = parts
            addr = f"Ca.{sth_abbr}. {chapter}.{pada}.{verse}"
            chap_label = f"{chapter} (pāda {pada})"
        else:
            chapter, verse = parts
            addr = f"Ca.{sth_abbr}. {chapter}.{verse}"
            chap_label = chapter
        iast = " / ".join(verse_lines)
        out.append({
            "id": "CA-" + addr.split(" ", 1)[0].split(".")[1] + "-" + ".".join(parts),
            "text": "Caraka Saṃhitā",
            "sthana": sth_name,
            "chapter": chap_label,
            "verse": verse,
            "address": addr,
            "source_marker": f"Car_{sthana_no},{rest}",
            "lang": "sa",
            "iast": iast,
            "devanagari": iast_to_devanagari(iast),
            "english": None,
            "edition": "Caraka Saṃhitā, ed. J. Trikamji, Chaukhambha Sanskrit Sansthan, Varanasi 1994 "
                       "(Kashi Sanskrit Series 228); e-text by O. Hellwig via GRETIL",
            "source_file": path.name,
            "source_url": GRETIL_URL.format(path.name),
            "licence": GRETIL_LICENCE,
            "commentary_removed": True,
        })
    return out


# --------------------------------------------------------------------------- Ashtanga Hridaya
def build_ah(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8")
    body = text[text.find("<body>"):]
    out = []
    chapter_counter: dict[str, int] = {}
    sthana = None
    buf: list[str] = []
    variants: dict[str, list[str]] = {}
    verse_re = re.compile(r"\|\|\s*([0-9][0-9.+ū̆()]*)\s*\|\|\s*$")
    variant_re = re.compile(r"^(\d+)\.(\d+[0-9.+()]*)[a-f]*v\b")
    for raw in body.splitlines():
        line = strip_tags(raw).strip()
        if not line:
            continue
        norm = line.replace("”", "Ś")
        if norm in AH_STHANA:
            sthana = norm
            chapter_counter[sthana] = chapter_counter.get(sthana, 0) + 1
            buf = []
            continue
        if sthana is None:
            continue
        vm = variant_re.match(line)
        if vm:
            # variant reading from the Das-Emmerick apparatus, e.g. "2.3cv bhakṣayed ..."
            key = f"{vm.group(1)}.{vm.group(2)}"
            variants.setdefault(f"{sthana}|{key}", []).append(line)
            chap_from_variant = int(vm.group(1))
            if chap_from_variant != chapter_counter[sthana]:
                raise SystemExit(f"Chapter count mismatch in {sthana}: counted "
                                 f"{chapter_counter[sthana]}, variant says {line}")
            continue
        m = verse_re.search(line)
        buf.append(verse_re.sub("", line).strip(" |"))
        if not m:
            continue
        vno = m.group(1).replace("ū̆", "").strip()
        chapter = chapter_counter[sthana]
        abbr = AH_STHANA[sthana]
        iast = " / ".join(b for b in buf if b)
        buf = []
        addr = f"AH.{abbr}. {chapter}.{vno}"
        out.append({
            "id": f"AH-{abbr}-{chapter}.{vno}",
            "text": "Aṣṭāṅgahṛdaya",
            "sthana": sthana,
            "chapter": str(chapter),
            "verse": vno,
            "address": addr,
            "source_marker": f"{sthana} ch.{chapter} || {vno} ||",
            "lang": "sa",
            "iast": iast,
            "devanagari": iast_to_devanagari(iast.replace("-", "")),
            "english": None,
            "interpolated": "+" in vno,
            "edition": "Aṣṭāṅgahṛdaya of Vāgbhaṭa, machine-readable transcription by R. P. Das and "
                       "R. E. Emmerick (1997), via GRETIL",
            "source_file": path.name,
            "source_url": GRETIL_URL.format(path.name),
            "licence": GRETIL_LICENCE,
        })
    for p in out:
        key = f"{p['sthana']}|{p['chapter']}.{p['verse']}"
        if key in variants:
            p["variants"] = variants[key]
    return out


# --------------------------------------------------------------------------- Sushruta (English)
ORDINALS = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth",
            "tenth", "eleventh", "twelfth", "thirteenth", "fourteenth", "fifteenth", "sixteenth",
            "seventeenth", "eighteenth", "nineteenth", "twentieth"]
_TENS = {20: "twenty", 30: "thirty", 40: "forty", 50: "fifty", 60: "sixty"}
for _n in range(21, 67):
    _t, _u = (_n // 10) * 10, _n % 10
    ORDINALS.append(_TENS[_t][:-1] + "ieth" if _u == 0 else f"{_TENS[_t]}-{ORDINALS[_u - 1]}")

SU_ABBR = {"Sūtrasthāna": "Sū", "Nidānasthāna": "Ni", "Śārīrasthāna": "Śā",
           "Cikitsāsthāna": "Ci", "Kalpasthāna": "Ka"}
SU_EXPECTED = {"Sūtrasthāna": 46, "Nidānasthāna": 16, "Śārīrasthāna": 10, "Cikitsāsthāna": 40,
               "Kalpasthāna": 8}
COLOPHON = re.compile(r"^\s*Thus\s+ends\s+(?:the\s+|ihe\s+|tlie\s+|llie\s+)+(.+?)\s+C[hl]\w*", re.I)
CH1_HEAD = re.compile(r"^\s*C\s*H\s*A\s*P\s*T\s*E\s*R\.?\s+I\s*\.?\s*$")
OPENING = re.compile(r"^\s*(Now|Well,?)\s+w\S*\s+(shall|sliall)\s+(now\s+)?"
                     r"(discuss|discourse|describe|deal)", re.I)
PAGE_HDR = re.compile(r"(?:^\s*(\d[\d ]{0,4})\s+(?:THE\s+)?S\S{3,10}\s+SA\S{3,8}\.?(?:\s|$))|"
                      r"(?:^\s*Chap\.?.{0,12}\]\s*[A-Za-z'^ .]{6,40}?\s+(\d[\d ]{0,4})\s*$)")


HEADER_LEAK = re.compile(r"\b\d[\d ]{0,4}\s+[I'.]*(?:THE|HE)\s+S\S{3,10}\s+SA\S{3,8}\.?\s*"
                         r"(?:\[\s*Chap[^\]]{0,16}\]?\s*J?;?)?")


def _sthana_of(colophon_tail: str, default: str) -> str:
    t = colophon_tail.lower().replace("'", "")
    if "nida" in t:
        return "Nidānasthāna"
    if "sarira" in t or "s arira" in t:
        return "Śārīrasthāna"
    if "chiki" in t:
        return "Cikitsāsthāna"
    if "kalpa" in t:
        return "Kalpasthāna"
    return default


def _ordinal(word: str, candidates: list[int]) -> int | None:
    import difflib
    w = re.sub(r"[^a-z-]", "", word.lower().replace("\\v", "w"))
    best, score = None, 0.0
    for n in candidates:
        if 1 <= n <= len(ORDINALS):
            r = difflib.SequenceMatcher(None, w, ORDINALS[n - 1]).ratio()
            if r > score:
                best, score = n, r
    return best if score >= 0.5 else None


def _page_of(line: str) -> int | None:
    m = PAGE_HDR.search(line)
    if not m:
        return None
    try:
        return int((m.group(1) or m.group(2)).replace(" ", ""))
    except (ValueError, AttributeError):
        return None


def _segments(lines: list[str], first_sthana: str, log: list[str]):
    """Yield (sthana, chapter_no, start, end) using the translator's chapter colophons
    ("Thus ends the ninth Chapter of the Sutrasthanam ...").

    Readable colophons fix chapter numbers. Between two readable colophons p and q the text holds
    chapters p+1..q; the q-p-1 inner boundaries must come from garbled colophons and, if needed,
    from chapter-opening formulas ("Now we shall discuss the Chapter ..."). If the count of
    candidate boundaries does not match exactly, the whole span is skipped (never guessed).
    """
    cols = []
    for i, l in enumerate(lines):
        m = COLOPHON.match(l)
        if m:
            tail = l + " " + (lines[i + 1] if i + 1 < len(lines) else "")
            cols.append([i, m.group(1), tail])
    first_col = cols[0][0]
    start = max(i for i in range(first_col) if CH1_HEAD.match(lines[i]))
    # pass 1: read numbers (None = garbled), track sthana changes
    seq, sthana, prev = [], first_sthana, 0
    for i, word, tail in cols:
        st = _sthana_of(tail, sthana)
        if st != sthana:
            sthana, prev = st, 0
            seq.append(("SthanaStart", None, i))
        n = _ordinal(word, [prev + 1, prev + 2, prev + 3, prev + 4])
        seq.append((sthana, n, i))
        if n is not None:
            prev = n
    # pass 2: walk spans between readable colophons
    sthana, prev, seg_start, pending = first_sthana, 0, start, []
    for sth, n, i in seq:
        if sth == "SthanaStart":
            continue
        if sth != sthana:
            if pending:
                log.append(f"{sthana}: trailing garbled colophons after ch. {prev}; skipped")
            sthana, prev, pending = sth, 0, []
        if n is None:
            pending.append(i)
            continue
        need = n - prev - 1
        bounds = list(pending)
        if len(bounds) < need:
            opens = [j for j in range(seg_start + 15, i) if OPENING.match(lines[j]) and
                     "chapter" in (lines[j] + " " + lines[j + 1]).lower() and
                     all(abs(j - b) > 15 for b in bounds)]
            if len(bounds) + len(opens) == need:
                bounds = sorted(bounds + opens)
                log.append(f"{sthana} {prev + 1}-{n}: missing colophon(s), split on chapter opening")
        if len(bounds) == need:
            edges = [seg_start] + bounds + [i]
            for k in range(need + 1):
                yield sthana, prev + 1 + k, edges[k] + (2 if k else 0), edges[k + 1]
            if pending:
                log.append(f"{sthana} {prev + 1}-{n}: garbled colophon(s) resolved by sequence")
        else:
            log.append(f"{sthana} {prev + 1}-{n}: chapter boundaries ambiguous; span skipped")
        prev, pending, seg_start = n, [], i + 2


def build_sushruta(path: Path, first_sthana: str, volume: str, year: str, archive_id: str,
                   log: list[str]):
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    out = []
    page = None
    for sth, n, s, e in _segments(lines, first_sthana, log):
        for back in range(s, max(0, s - 80), -1):
            pg = _page_of(lines[back])
            if pg:
                page = pg
                break
        paras, cur, cur_page = [], [], page
        last_cand = None
        for j in range(s, e):
            l = lines[j]
            pg = _page_of(l)
            if pg is not None:
                # accept a header if it follows the current page closely, or if two consecutive
                # headers agree with each other (recovers after a run of unreadable headers)
                if page is None or 0 < pg - page <= 8 or (last_cand and 0 < pg - last_cand <= 2):
                    page = pg
                last_cand = pg
                continue
            if re.match(r"^\s*\d{1,3}\s*$", l) or re.match(r"^\s*Chap\.", l):
                continue
            if not l.strip():
                if cur:
                    paras.append((cur_page, " ".join(cur)))
                    cur = []
                continue
            if not cur:
                cur_page = page
            cur.append(l.strip())
        if cur:
            paras.append((cur_page, " ".join(cur)))
        chunks, acc, acc_page = [], [], None
        for pg, p in paras:
            p = re.sub(r"\s+", " ", p)
            p = re.sub(r"(\w)- (\w)", r"\1\2", p)
            p = HEADER_LEAK.sub(" ", p).strip()            # running headers caught mid-paragraph
            if p.startswith(("*", "†", "t ")) or len(p) < 3:
                continue                                   # translator footnotes
            if acc_page is None:
                acc_page = pg
            acc.append(p)
            if sum(len(a.split()) for a in acc) >= 70:
                chunks.append((acc_page, " ".join(acc)))
                acc, acc_page = [], None
        if acc:
            chunks.append((acc_page, " ".join(acc)))
        abbr = SU_ABBR[sth]
        for pi, (pg, ch_text) in enumerate(chunks, 1):
            out.append({
                "id": f"SU-{abbr}-{n}-p{pi}",
                "text": "Suśruta Saṃhitā",
                "sthana": sth,
                "chapter": str(n),
                "verse": None,
                "paragraph": pi,
                "address": f"Su.{abbr}. {n} ¶{pi}",
                "page": pg,
                "page_note": (f"Bhishagratna tr. vol. {volume} ({year}), p. {pg}" if pg else
                              f"Bhishagratna tr. vol. {volume} ({year})"),
                "lang": "en",
                "iast": None,
                "devanagari": None,
                "english": ch_text,
                "edition": f"K. L. Bhishagratna, An English Translation of the Sushruta Samhita, "
                           f"vol. {volume}, Calcutta {year} (OCR text, archive.org item {archive_id})",
                "source_file": path.name,
                "source_url": f"https://archive.org/details/{archive_id}",
                "licence": "Public domain (published before 1929)",
                "address_note": "English translation; addressed by Sthana, chapter (from the translator's "
                                "chapter colophon), paragraph within the chapter, and printed page. "
                                "Paragraph numbers are not Sanskrit verse numbers.",
            })
    found: dict[str, set] = {}
    for p in out:
        found.setdefault(p["sthana"], set()).add(int(p["chapter"]))
    return out, {k: sorted(v) for k, v in found.items()}


def add_chapter_titles(caraka: list[dict], ah: list[dict], sushruta: list[dict]) -> None:
    """Attach a chapter-topic field used as retrieval metadata (never shown as a citation)."""
    import yaml
    titles = yaml.safe_load((OUT / "ah_chapter_titles.yaml").read_text(encoding="utf-8"))
    for r in ah:
        r["chapter_title"] = (titles.get(r["sthana"]) or {}).get(int(r["chapter"]), "")
    for r in caraka:
        key = f"{r['sthana']} {r['chapter'].split(' ')[0]}"
        r["chapter_title"] = titles["Caraka"].get(key, "")
    first: dict[tuple, str] = {}
    for r in sushruta:
        k = (r["sthana"], r["chapter"])
        if k not in first:
            m = re.search(r"(?:treats? of|deals? with|discourse on|discuss|describe)\s+(?:the\s+)?(.{8,160}?)\(",
                          r["english"], re.I)
            if not m:
                m = re.search(r"(?:treats? of|deals? with|discourse on)\s+(?:the\s+)?(.{8,120}?)[.(]",
                              r["english"], re.I)
            title = re.sub(r"\s+", " ", m.group(1)).strip(" ,.") if m else ""
            title = re.sub(r"^\S*\s*which\s+(treats?\s+of|deals?\s+with)\s+(the\s+)?", "", title, flags=re.I)
            first[k] = title
        r["chapter_title"] = first[k]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    g = DOWNLOADS / "gretil"
    a = DOWNLOADS / "archive_org"
    manifest = {"files": [], "counts": {}}

    ca_path = g / "sa_agniveza-carakasaMhitA-parts-comm.xml"
    ah_path = g / "sa_vAgbhaTa-aSTAGgahRdayasUtra.xml"
    su1 = a / "englishtranslati01susruoft_djvu.txt"
    su2 = a / "englishtranslati00susruoft_djvu.txt"

    caraka = build_caraka(ca_path)
    ah = build_ah(ah_path)
    log: list[str] = []
    sush1, f1 = build_sushruta(su1, "Sūtrasthāna", "I", "1907", "englishtranslati01susruoft", log)
    sush2, f2 = build_sushruta(su2, "Nidānasthāna", "II", "1911", "englishtranslati00susruoft", log)
    sushruta = sush1 + sush2

    add_chapter_titles(caraka, ah, sushruta)
    for name, rows in [("caraka", caraka), ("ashtanga_hridaya", ah), ("sushruta", sushruta)]:
        ids = [r["id"] for r in rows]
        from collections import Counter
        dup = {i for i, c in Counter(ids).items() if c > 1}
        manifest.setdefault("duplicate_ids", {})[name] = sorted(dup)
        if dup:
            # disambiguate duplicates deterministically (e.g. OCR repeated chapter numbers)
            seen = {}
            for r in rows:
                if r["id"] in dup:
                    seen[r["id"]] = seen.get(r["id"], 0) + 1
                    if seen[r["id"]] > 1:          # first keeps the plain id
                        r["id"] = f"{r['id']}#{seen[r['id']]}"
                        r["address"] = f"{r['address']} (second occurrence)"
        with open(OUT / f"{name}.jsonl", "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        manifest["counts"][name] = len(rows)

    for p, lic, url in [
        (ca_path, GRETIL_LICENCE, GRETIL_URL.format(ca_path.name)),
        (ah_path, GRETIL_LICENCE, GRETIL_URL.format(ah_path.name)),
        (su1, "Public domain", "https://archive.org/download/englishtranslati01susruoft/englishtranslati01susruoft_djvu.txt"),
        (su2, "Public domain", "https://archive.org/download/englishtranslati00susruoft/englishtranslati00susruoft_djvu.txt"),
    ]:
        manifest["files"].append({"file": p.name, "sha256": sha256(p), "licence": lic, "url": url})
    manifest["sushruta_chapters_found"] = {**f1, **f2}
    manifest["sushruta_segmentation_log"] = log
    manifest["sushruta_chapters_expected"] = SU_EXPECTED
    manifest["caraka_chapters"] = sorted({f"{r['sthana']} {r['chapter']}" for r in caraka})
    manifest["ah_chapters_per_sthana"] = {s: len({r["chapter"] for r in ah if r["sthana"] == s})
                                          for s in AH_STHANA}
    (OUT / "build_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                             encoding="utf-8")
    print(json.dumps(manifest["counts"], indent=2))
    print("Sushruta chapters found:", {k: len(v) for k, v in manifest["sushruta_chapters_found"].items()})
    print("AH chapters:", manifest["ah_chapters_per_sthana"])


if __name__ == "__main__":
    main()
