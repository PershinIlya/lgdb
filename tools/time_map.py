"""Build the time view page (human/time_map.html) from the same data as the 3D map.

  python tools/time_map.py
Two views: a 3D flight along the time axis (2 chosen questions as the slice plane) and a flat
timeline (1 question against time). Trend lines are kernel-smoothed means by region.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import axes_map  # noqa: E402
from lgdb import axes as ax  # noqa: E402
from lgdb import stance_full as sf  # noqa: E402
from lgdb.years import year  # noqa: E402


def main():
    d = axes_map.factor_data()
    meta = {b["id"]: b for b in sf.books()}
    meta.update({b["id"]: b for b in ax.extra_books(ROOT / "work_axes")})
    for b in d["books"]:
        b["ty"] = year(meta[b["id"]]["year"])
    d["books"] = [b for b in d["books"] if b["ty"] is not None]

    have = {b["id"] for b in d["books"]}
    tr = json.loads((ROOT / "work_axes" / "traditions.json").read_text())
    d["traditions"] = [{"k": k, "ru": t["ru"], "ids": [i for i in t["ids"] if i in have]} for k, t in tr.items()]
    html = (ROOT / "tools" / "time_map_template.html").read_text().replace("__DATA__", json.dumps(d, ensure_ascii=False))
    (ROOT / "human" / "time_map.html").write_text(html)
    print({"books": len(d["books"]), "axes": len(d["axes"])})


if __name__ == "__main__":
    main()
