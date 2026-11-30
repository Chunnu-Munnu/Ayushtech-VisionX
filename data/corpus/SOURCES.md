# Corpus sources, licences and lineage

Every passage in `caraka.jsonl`, `ashtanga_hridaya.jsonl` and `sushruta.jsonl` was produced by
`scripts/build_corpus.py` from the four files below, downloaded with `curl` on 30 Nov 2026.
No passage was typed or edited by hand, and no verse number was assigned by hand. Each JSON row
repeats its own `source_url`, `edition` and `licence`.

| Output file | Passages | Source file (SHA-256) | Licence |
|---|---|---|---|
| `caraka.jsonl` | 796 verses | [`sa_agniveza-carakasaMhitA-parts-comm.xml`](https://gretil.sub.uni-goettingen.de/gretil/corpustei/sa_agniveza-carakasaMhitA-parts-comm.xml) (`8172c658…771b0`) | CC BY-NC-SA 4.0 (GRETIL TEI header) |
| `ashtanga_hridaya.jsonl` | 7,562 verses | [`sa_vAgbhaTa-aSTAGgahRdayasUtra.xml`](https://gretil.sub.uni-goettingen.de/gretil/corpustei/sa_vAgbhaTa-aSTAGgahRdayasUtra.xml) (`770bcf52…feab60`) | CC BY-NC-SA 4.0 (GRETIL TEI header) |
| `sushruta.jsonl` | 2,363 paragraphs | [`englishtranslati01susruoft_djvu.txt`](https://archive.org/details/englishtranslati01susruoft) vol. I, 1907 (`73655aa1…a16f17`) and [`englishtranslati00susruoft_djvu.txt`](https://archive.org/details/englishtranslati00susruoft) vol. II, 1911 (`8a597a0e…30dd5a`) | Public domain (published before 1929; archive.org status NOT_IN_COPYRIGHT) |

Full hashes: `build_manifest.json`.

## What each source contains

**Caraka Saṃhitā** (GRETIL, e-text by Oliver Hellwig, based on the edition of J. Trikamji,
Chaukhambha Sanskrit Sansthan, Varanasi 1994, Kashi Sanskrit Series 228). This is a *selection*,
not the whole Saṃhitā: Sūtrasthāna 1, 12, 26, 27, 28; Nidāna 7; Vimāna 1; Indriya 1;
Cikitsā 1 (pādas 3-4), 2 (pādas 1-4) and 22. The source interleaves Cakrapāṇi's Āyurvedadīpikā
commentary; the build script removes the commentary blocks and keeps the root text. Verse
addresses come from the source's own markers (`// Car_1,26.82` becomes `Ca.Sū. 26.82`). The
two-level markers of Cikitsā 1 and 2 (106 verses) are ambiguous between pāda and verse numbers,
so they were left out rather than guessed.

**Aṣṭāṅgahṛdaya** (GRETIL, machine-readable transcription by R. P. Das and R. E. Emmerick, 1997).
All six sthānas, 120 chapters. Verse numbers come from the `|| n ||` markers; chapter numbers are
counted from the sthāna headings and cross-checked against the chapter numbers in the variant
apparatus (`1.5bv ...`); the build stops if they disagree. Verses marked as additions in the
transcription (`5.1+1`) keep that address and the flag `interpolated: true`. Variant readings are
kept in the `variants` field. Five verse numbers occur twice in the transcription; the second
occurrence is addressed "(second occurrence)".

**Suśruta Saṃhitā**, English translation by Kaviraj Kunja Lal Bhishagratna, vol. I
(Sūtrasthāna, Calcutta 1907) and vol. II (Nidāna, Śārīra, Cikitsā, Kalpa; Calcutta 1911), from the
University of Toronto scans on archive.org (OCR text). Chapters are cut at the translator's
colophons ("Thus ends the ninth chapter of the Sutrasthanam ..."). Where a colophon was garbled
or missing, the chapter was kept only if its boundaries could be fixed by sequence; otherwise the
span was skipped (Cikitsā 9-10 and 39-40, Kalpa 5-6 are missing for this reason; see
`sushruta_segmentation_log` in `build_manifest.json`). Passages are addressed by sthāna, chapter,
paragraph within the chapter and printed page (parsed from running headers; may be off by a page).
**These are not Sanskrit verse numbers.** OCR errors remain in the text.

## Licence consequences

* The code in this repository is Apache-2.0. The corpus files in this folder are *not*: the
  Caraka and Aṣṭāṅgahṛdaya files are derived from GRETIL texts and are redistributed under
  **CC BY-NC-SA 4.0** with attribution to GRETIL and the contributors named above. They may not be
  used commercially; a commercial deployment must replace them with licensed editions.
* The Suśruta file is public domain.
* Retrieval metadata added by the team (`chapter_title`, from `ah_chapter_titles.yaml`) is
  released under CC BY-SA 4.0 so that it can be combined with the GRETIL-derived files.

## For the Ayurveda team member

Please check, for every passage cited in the report and in `data/ckg/edges.yaml`, that the
address matches the printed edition you use (Trikamji for Caraka; any standard edition of the
Aṣṭāṅgahṛdaya; Bhishagratna's translation for Suśruta), and correct `ah_chapter_titles.yaml`
if a title rendering is wrong.
