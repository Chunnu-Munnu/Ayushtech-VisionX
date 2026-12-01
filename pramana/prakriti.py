"""Prakriti self-assessment (educational, not diagnostic).

Our own short questionnaire. Every option restates one trait that the Aṣṭāṅgahṛdaya attributes
to a Vāta, Pitta or Kapha constitution (Śārīrasthāna 3.84-103) and cites that verse. It is not
a validated instrument and is not CCRAS-PAS. A Vaidya assesses Prakṛti by examination; this only
shows a user which classical descriptions they recognise in themselves.
"""
from __future__ import annotations

from dataclasses import dataclass

DISCLAIMER = {
    "en": "Educational self-assessment from classical descriptions; not a diagnosis and not a validated "
          "questionnaire. A Vaidya assesses Prakriti by examination.",
    "hi": "शास्त्रीय वर्णनों पर आधारित शैक्षिक स्व-मूल्यांकन; यह निदान या मान्य प्रश्नावली नहीं है। प्रकृति का "
          "निर्धारण वैद्य परीक्षा द्वारा करते हैं।",
}


@dataclass
class Option:
    dosha: str          # "vata" | "pitta" | "kapha"
    en: str
    hi: str
    verse: str          # passage id
    quote: str          # IAST words from the verse that state the trait


ITEMS: list[tuple[str, str, list[Option]]] = [
    ("Body build", "शरीर की बनावट", [
        Option("vata", "Thin and tall", "दुबला और लंबा", "AH-Śā-3.87", "kṛśa-dīrghākṛtayaḥ"),
        Option("pitta", "Loose joints and soft flesh", "ढीले जोड़ और कोमल मांस", "AH-Śā-3.92", "pra-śithila-saṃdhi-bandha-māṃso"),
        Option("kapha", "Broad chest, long arms, well-knit joints", "चौड़ी छाती, लंबी भुजाएं, सुगठित जोड़", "AH-Śā-3.97", "pralamba-bāhuḥ pṛthu-pīna-vakṣā"),
    ]),
    ("Hair", "बाल", [
        Option("vata", "Rough, split, dusky hair", "रूखे, फटे, धूसर बाल", "AH-Śā-3.85", "sphuṭita-dhūsara-keśa"),
        Option("pitta", "Tawny hair, little body hair, early greying", "भूरे बाल, कम रोम, जल्दी सफेदी", "AH-Śā-3.90", "piṅga-keśo 'lpa-romā"),
        Option("kapha", "Thick, dark hair", "घने, काले बाल", "AH-Śā-3.97", "ghana-nīla-keśaḥ"),
    ]),
    ("Weather", "मौसम", [
        Option("vata", "I dislike cold", "ठंड अच्छी नहीं लगती", "AH-Śā-3.85", "śīta-dviṣaś"),
        Option("pitta", "I dislike heat and sweat a lot", "गर्मी अच्छी नहीं लगती, पसीना बहुत आता है", "AH-Śā-3.93", "gharma-dveṣī svedanaḥ"),
        Option("kapha", "Hunger, thirst and heat hardly trouble me", "भूख, प्यास, गर्मी से कम परेशानी", "AH-Śā-3.96", "kṣut-tṛḍ-duḥkha-kleśa-gharmair a-tapto"),
    ]),
    ("Appetite", "भूख", [
        Option("vata", "I eat a lot", "मैं बहुत खाता/खाती हूं", "AH-Śā-3.86", "bahu-bhujaḥ"),
        Option("pitta", "Sharp hunger and thirst", "तेज भूख और प्यास", "AH-Śā-3.90", "tīkṣṇa-tṛṣṇā-bubhukṣaḥ"),
        Option("kapha", "I eat little yet stay strong", "कम खाकर भी बलवान", "AH-Śā-3.100", "alpaṃ sa bhuṅkte bala-vāṃs tathāpi"),
    ]),
    ("Speech", "बोलचाल", [
        Option("vata", "I talk a lot", "मैं बहुत बोलता/बोलती हूं", "AH-Śā-3.85", "'ti-bahu-pralāpāḥ"),
        Option("kapha", "I speak little, in a deep voice", "कम और गहरी आवाज़ में बोलता/बोलती हूं", "AH-Śā-3.102", "alpa-vyāhāra"),
    ]),
    ("Sleep", "नींद", [
        Option("vata", "Little sleep", "कम नींद", "AH-Śā-3.86", "alpa-...-nidrāḥ"),
        Option("kapha", "I sleep a lot", "बहुत नींद", "AH-Śā-3.102", "nidrālur"),
    ]),
    ("Mind", "मन", [
        Option("vata", "Memory and resolve change quickly", "स्मृति और धैर्य जल्दी बदलते हैं", "AH-Śā-3.85", "cala-dhṛti-smṛti-buddhi"),
        Option("pitta", "Sharp intelligence", "तीव्र बुद्धि", "AH-Śā-3.92", "medhāvī"),
        Option("kapha", "Good memory, steady friendships", "अच्छी स्मृति, स्थिर मित्रता", "AH-Śā-3.102", "sthira-sauhṛdaś"),
    ]),
    ("Taste", "स्वाद", [
        Option("vata", "I crave sweet, sour, salty and hot food", "मधुर, अम्ल, लवण, उष्ण की इच्छा", "AH-Śā-3.87", "madhurāmla-paṭūṣṇa-sātmya-kāṅkṣāḥ"),
        Option("pitta", "I prefer sweet, astringent, bitter, cool food", "मधुर, कषाय, तिक्त, शीतल भोजन पसंद", "AH-Śā-3.92", "madhura-kaṣāya-tikta-śītam"),
        Option("kapha", "I eat bitter, astringent, pungent, dry food in small amounts", "तिक्त, कषाय, कटु, रूक्ष थोड़ा खाता/खाती हूं", "AH-Śā-3.100", "tiktaṃ kaṣāyaṃ kaṭukoṣṇa-rūkṣam alpaṃ"),
    ]),
    ("Eyes", "आंखें", [
        Option("vata", "Rough, dusky eyes", "रूखी, धूसर आंखें", "AH-Śā-3.88", "khara-dhūsarāṇi"),
        Option("pitta", "Eyes redden quickly with anger, alcohol or sun", "क्रोध, मद्य या धूप से आंखें जल्दी लाल", "AH-Śā-3.94", "rāgaṃ vrajanty āśu vilocanāni"),
        Option("kapha", "Large, long eyes with clear white and black", "बड़ी, लंबी, स्पष्ट सफेद-काली आंखें", "AH-Śā-3.100", "viśāla-dīrgha- su-vyakta-śuklāsita"),
    ]),
    ("Temper", "स्वभाव", [
        Option("pitta", "I anger easily", "जल्दी क्रोध", "AH-Śā-3.93", "bhūry-...-krodha"),
        Option("kapha", "I am slow to anger", "क्रोध कम", "AH-Śā-3.102", "alpa-...-krodha"),
    ]),
    ("Strength and stamina", "बल", [
        Option("vata", "Low strength and stamina", "कम बल", "AH-Śā-3.86", "alpa-vitta-bala-jīvita"),
        Option("pitta", "Medium strength", "मध्यम बल", "AH-Śā-3.95", "madhya-balāḥ"),
        Option("kapha", "Strong, with long stamina", "बलवान", "AH-Śā-3.100", "bala-vāṃs"),
    ]),
    ("Sweat and odour", "पसीना", [
        Option("pitta", "I sweat a lot, with strong body odour", "बहुत पसीना, तेज गंध", "AH-Śā-3.93", "svedanaḥ pūti-gandhir"),
        Option("kapha", "Little sweat, smooth skin", "कम पसीना, चिकनी त्वचा", "AH-Śā-3.99", "mṛdv-aṅgaḥ"),
    ]),
]


def score(answers: list[int | None]) -> dict:
    """answers[i] = chosen option index for item i (None = skipped)."""
    tally = {"vata": 0, "pitta": 0, "kapha": 0}
    cited = []
    for (title, _, opts), a in zip(ITEMS, answers):
        if a is None or a < 0 or a >= len(opts):
            continue
        o = opts[a]
        tally[o.dosha] += 1
        cited.append({"item": title, "dosha": o.dosha, "verse": o.verse, "quote": o.quote})
    n = sum(tally.values())
    share = {k: (v / n if n else 0.0) for k, v in tally.items()}
    ranked = sorted(share, key=lambda k: -share[k])
    if n == 0:
        label = None
    elif share[ranked[0]] - share[ranked[1]] < 0.15:
        label = f"{ranked[0]}-{ranked[1]}"
    else:
        label = ranked[0]
    return {"answered": n, "share": share, "label": label, "cited": cited}
