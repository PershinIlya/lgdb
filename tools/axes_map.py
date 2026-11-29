"""Build the 3D map page from work_axes/analysis.json.

  python tools/axes_map.py     # writes human/stance_map.html
Books: memory rows of the mechanical sample plus the extra well-known titles (marked).
Each point sits at the consensus of 2 raters; its cloud shows how much the raters disagreed.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lgdb import axes as ax  # noqa: E402
from lgdb import stance_full as sf  # noqa: E402
from lgdb.pipeline import load_jsonl  # noqa: E402
from lgdb.years import year  # noqa: E402


def era(y):
    """Display eras for the filters (the tests keep the 3 sampling periods)."""
    if y is None:
        return "?"
    return "ancient" if y < 500 else "medieval" if y < 1500 else "early" if y < 1900 else "c20" if y < 2000 else "c21"

W = ROOT / "work_axes"


def data() -> dict:
    an = json.loads((W / "analysis.json").read_text())
    disp = json.loads((W / "display.json").read_text())
    ru = json.loads((W / "axes_ru.json").read_text())
    meta = {b["id"]: b for b in sf.books()}
    meta.update({b["id"]: b for b in ax.extra_books(W)})
    axes = []
    for a in an["axes"]:
        axes.append({"k": a["kid"], "q": ru[a["kid"]]["q"], "x": ru[a["kid"]]["x"], "y": ru[a["kid"]]["y"],
                     "placed": a["placed"], "keep": a["keep"], "r": a["rater_r"], "sx": a["side_x"], "sy": a["side_y"]})
    books = []
    for row, b in an["books"].items():
        if b["source"] != "memory":
            continue
        m = meta[b["book"]]
        pos = {k: [round(c["v"], 2), None if c["spread"] is None else c["spread"], int(c["weak"])] for k, c in b["pos"].items()}
        books.append({"id": b["book"], "ru": disp[b["book"]]["ru"], "t": m["title"], "a": m["author"],
                      "y": str(m.get("year", "")).split(",")[0], "p": m["period"], "r": m["region"],
                      "tier": disp[b["book"]]["tier"], "extra": int(b["group"] == "extra"), "pos": pos,
                      "era": era(year(m.get("year", "")))})
    # default view: the 3 kept axes on which the most well-known books can be drawn (placed on 2 of 3)
    import itertools
    kept = [a["k"] for a in axes if a["keep"]]
    def shown(t, keep):
        return sum(1 for b in books if keep(b) and sum(k in b["pos"] for k in t) >= 2)
    # display choice: the view that shows the most books after 1945, then the most well-known ones
    default = max(itertools.combinations(kept, 3), key=lambda t: (shown(t, lambda b: b["p"] == "after 1945"),
                                                                    shown(t, lambda b: b["tier"] == 1),
                                                                    shown(t, lambda b: True)))
    raw = {b["id"]: {k: v[0] for k, v in b["pos"].items()} for b in books}
    return {"axes": axes, "books": books, "default": list(default), "raw": raw}


FACTORS = [  # x = the pole of positive scores (see work_axes/factors.json signs)
    {"k": "F1", "q": "Действовать или принять?", "x": "Принять и созерцать", "y": "Действовать и меняться"},
    {"k": "F2", "q": "Отрешиться или жить в миру?", "x": "Отрешённость и всепрощение", "y": "Жизнь в миру и твёрдость"},
    {"k": "F3", "q": "Традиция или своё суждение?", "x": "Своё суждение", "y": "Традиция и авторитет"},
]


def factor_data() -> dict:
    """Same books, placed on the 3 broad factors instead of the single questions."""
    d = data()
    fz = json.loads((W / "factors.json").read_text())
    ru = json.loads((W / "axes_ru.json").read_text())
    af = fz["axis_factor"]
    axes = [dict(f, keep=True) for f in FACTORS]
    for i, a in enumerate(axes):
        sc = [v["s"][i] for v in fz["book_scores"].values() if v["s"][i] is not None]
        a.update(placed=len(sc), sx=sum(x > 0 for x in sc), sy=sum(x < 0 for x in sc),
                 alpha=fz["factors"][i]["alpha"], r=fz["factors"][i]["rater_r"])
    books = []
    for b in d["books"]:
        v = fz["book_scores"].get(b["id"])
        if not v:
            continue
        b["pos"], b["why"] = {f"F{i + 1}": [v["s"][i], v["d"][i], int(v["n"][i] < 2)] for i in range(3) if v["s"][i] is not None}, []
        for k, c in sorted(d["raw"][b["id"]].items()):
            if k in af and abs(c) >= 0.5:  # which answer of which question put the book there
                b["why"].append([af[k][0], ru[k]["q"], ru[k]["x"] if c > 0 else ru[k]["y"]])
        books.append(b)
    return {"axes": axes, "books": books, "default": ["F1", "F2", "F3"]}


PAGE = (ROOT / "tools" / "axes_map_template.html")


def main():
    d = factor_data()
    html = PAGE.read_text().replace("__DATA__", json.dumps(d, ensure_ascii=False))
    (ROOT / "human" / "stance_map.html").write_text(html)
    print({"books": len(d["books"]), "axes": len(d["axes"]), "kept": sum(a["keep"] for a in d["axes"])})


if __name__ == "__main__":
    main()
