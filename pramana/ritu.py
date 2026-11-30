"""Derive the current Ritu (season) from the calendar date.

The classical year has six Ritus of two lunar months each (Aṣṭāṅgahṛdaya Sūtrasthāna 3):
Śiśira (Māgha-Phālguna), Vasanta (Caitra-Vaiśākha), Grīṣma (Jyeṣṭha-Āṣāḍha),
Varṣā (Śrāvaṇa-Bhādrapada), Śarad (Āśvina-Kārttika), Hemanta (Mārgaśīrṣa-Pauṣa).
Lunar months drift against the Gregorian calendar, so this module uses the common fixed
approximation below (mid-month boundaries). It is an approximation for northern and central
India; the UI lets the Vaidya override it, and regional climate may differ (e.g. Kerala monsoon).
"""
from __future__ import annotations

import datetime as dt

# (start month, start day, ritu id)
_BOUNDS = [
    (1, 15, "shishira"),
    (3, 15, "vasanta"),
    (5, 15, "grishma"),
    (7, 15, "varsha"),
    (9, 15, "sharad"),
    (11, 15, "hemanta"),
]

RITU_NAMES = {
    "shishira": {"en": "Shishira (late winter)", "hi": "शिशिर", "sa": "शिशिर", "iast": "śiśira"},
    "vasanta": {"en": "Vasanta (spring)", "hi": "वसंत", "sa": "वसन्त", "iast": "vasanta"},
    "grishma": {"en": "Grishma (summer)", "hi": "ग्रीष्म", "sa": "ग्रीष्म", "iast": "grīṣma"},
    "varsha": {"en": "Varsha (monsoon)", "hi": "वर्षा", "sa": "वर्षा", "iast": "varṣā"},
    "sharad": {"en": "Sharad (autumn)", "hi": "शरद", "sa": "शरद्", "iast": "śarad"},
    "hemanta": {"en": "Hemanta (early winter)", "hi": "हेमंत", "sa": "हेमन्त", "iast": "hemanta"},
}


def ritu_for_date(d: dt.date | None = None) -> str:
    d = d or dt.date.today()
    current = "hemanta"                      # 1-14 January falls in Hemanta
    for m, day, rid in _BOUNDS:
        if (d.month, d.day) >= (m, day):
            current = rid
    return current


def days_to_next_ritu(d: dt.date | None = None) -> int:
    d = d or dt.date.today()
    candidates = []
    for m, day, _ in _BOUNDS:
        for y in (d.year, d.year + 1):
            b = dt.date(y, m, day)
            if b > d:
                candidates.append((b - d).days)
    return min(candidates)


def in_ritu_sandhi(d: dt.date | None = None, window: int = 7) -> bool:
    """True in the junction period (7 days either side of a boundary)."""
    d = d or dt.date.today()
    for m, day, _ in _BOUNDS:
        for y in (d.year - 1, d.year, d.year + 1):
            if abs((dt.date(y, m, day) - d).days) <= window:
                return True
    return False
