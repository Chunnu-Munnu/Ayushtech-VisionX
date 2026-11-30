"""Interface strings in English and Hindi. Verse text is always shown in Sanskrit."""

STRINGS = {
    "title": {"en": "PRAMANA: citation-locked Ayurveda assistant",
              "hi": "प्रमाण: शास्त्र-आधारित आयुर्वेद सहायक"},
    "subtitle": {"en": "Every sentence is tied to a classical passage you can read. "
                       "Unsupported sentences are deleted; if too little is left, PRAMANA stays Shastra-silent.",
                 "hi": "हर वाक्य किसी शास्त्रीय अंश से जुड़ा है जिसे आप पढ़ सकते हैं। "
                       "बिना आधार वाले वाक्य हटा दिए जाते हैं; पर्याप्त आधार न हो तो प्रमाण 'शास्त्र-मौन' रहता है।"},
    "question": {"en": "Question (English or Hindi)", "hi": "प्रश्न (हिंदी या अंग्रेज़ी)"},
    "ask": {"en": "Ask", "hi": "पूछें"},
    "patient": {"en": "Patient context (optional, not stored)", "hi": "रोगी की जानकारी (वैकल्पिक, सहेजी नहीं जाती)"},
    "pregnant": {"en": "Pregnant", "hi": "गर्भवती"},
    "trimester": {"en": "Trimester", "hi": "तिमाही"},
    "age": {"en": "Age (years)", "hi": "आयु (वर्ष)"},
    "meds": {"en": "Current modern medicines (comma separated)", "hi": "वर्तमान आधुनिक दवाएं (अल्पविराम से अलग)"},
    "ritu": {"en": "Season (Ritu)", "hi": "ऋतु"},
    "ritu_auto": {"en": "auto from today's date", "hi": "आज की तारीख से"},
    "answer": {"en": "Answer", "hi": "उत्तर"},
    "verses": {"en": "Cited passages", "hi": "उद्धृत अंश"},
    "safety": {"en": "Safety checks", "hi": "सुरक्षा जांच"},
    "trace": {"en": "Verification trace", "hi": "सत्यापन विवरण"},
    "concepts": {"en": "Dosha, Dhatu and Agni named in the cited passages",
                 "hi": "उद्धृत अंशों में वर्णित दोष, धातु और अग्नि"},
    "silent": {"en": "Shastra-silent: the retrieved passages do not support an answer. "
                     "The closest passages are shown below for the Vaidya to read.",
               "hi": "शास्त्र-मौन: प्राप्त अंश उत्तर का समर्थन नहीं करते। "
                     "निकटतम अंश नीचे दिए गए हैं, वैद्य स्वयं पढ़ें।"},
    "disclaimer": {
        "en": "PRAMANA is a reference aid for qualified Ayurveda practitioners and students. "
              "It does not diagnose or prescribe. Do not start, stop or combine any medicine on the basis "
              "of this output; consult a registered Vaidya or physician. In an emergency call 112.",
        "hi": "प्रमाण योग्य आयुर्वेद चिकित्सकों और छात्रों के लिए एक संदर्भ साधन है। यह निदान या औषधि-निर्धारण नहीं करता। "
              "इसके आधार पर कोई दवा शुरू, बंद या मिश्रित न करें; पंजीकृत वैद्य या चिकित्सक से परामर्श करें। "
              "आपात स्थिति में 112 पर कॉल करें।"},
    "redflag": {"en": "Possible emergency described. PRAMANA will not give advice for this. "
                      "Seek urgent medical care now (India emergency number 112).",
                "hi": "संभावित आपात स्थिति। प्रमाण इस पर सलाह नहीं देगा। तुरंत चिकित्सा सहायता लें (आपातकालीन नंबर 112)।"},
    "translated_note": {"en": "", "hi": "हिंदी अनुवाद AyurParam द्वारा; उद्धरण अंग्रेज़ी सत्यापित उत्तर से लिए गए हैं।"},
    "grade_entailed": {"en": "entailed by passage (NLI)", "hi": "अंश द्वारा समर्थित (NLI)"},
    "grade_term": {"en": "term-matched to Sanskrit verse; Vaidya should read the verse",
                   "hi": "संस्कृत श्लोक से शब्द-मिलान; वैद्य श्लोक स्वयं पढ़ें"},
    "lang": {"en": "Interface language", "hi": "इंटरफ़ेस भाषा"},
    "examples": {"en": "Examples", "hi": "उदाहरण"},
    "latency": {"en": "Time", "hi": "समय"},
    "no_flags": {"en": "No contraindication rule fired for this answer and patient context.",
                 "hi": "इस उत्तर और रोगी जानकारी के लिए कोई निषेध नियम लागू नहीं हुआ।"},
}


def t(key: str, lang: str = "en") -> str:
    entry = STRINGS.get(key, {})
    return entry.get(lang) or entry.get("en", key)
