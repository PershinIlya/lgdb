"""Approximate numeric year (midpoint) from the corpus date strings, e.g. '4th-3rd c. BCE' -> -350."""
from __future__ import annotations

import re

TOKEN = re.compile(r"(\d{1,4})(st|nd|rd|th|s)?")


def _part(p: str, era: str | None):
    m = TOKEN.search(p)
    if not m:
        return None
    n, suf = int(m.group(1)), m.group(2)
    if suf in ("st", "nd", "rd", "th"):  # century
        v = (n - 1) * 100 + 50
    elif suf == "s":  # decade or century: 1840s -> 1845, 1500s -> 1550
        v = n + (50 if n % 100 == 0 else 5)
    else:
        v = n
    return -v if era == "BCE" else v


def year(s: str) -> float | None:
    s = str(s).replace("–", "-")
    parts = [p for p in s.split("-")]
    eras = []
    for p in parts:
        eras.append("BCE" if "BCE" in p else "CE" if re.search(r"\bCE\b", p) else None)
    # a part without its own era takes the next explicit one ("340-322 BCE"), else CE
    vals = []
    for i, p in enumerate(parts):
        era = eras[i] or next((e for e in eras[i + 1:] if e), None)
        v = _part(p, era)
        if v is not None:
            vals.append(v)
    return sum(vals) / len(vals) if vals else None
