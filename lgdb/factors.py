"""Few broad factors from the kept dilemma axes (work_axes, amendment 3, exploratory).

Axis-by-axis correlations are pairwise (books placed on both axes, n >= 12), factored by eigen-
decomposition with varimax. Each axis goes to the factor where its loading is largest (|loading| >= 0.4).
A book's factor score is the mean of its sign-aligned positions on that factor's axes (-2..+2).
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

K = 3
MIN_N, MIN_LOAD = 12, 0.4
SEED = 20261129


def _matrix(an, rater="v", group=("real",)):
    keep = [a["kid"] for a in an["axes"] if a["keep"]]
    rows = [r for r, b in an["books"].items() if b["source"] == "memory" and b["group"] in group]
    M = np.full((len(rows), len(keep)), np.nan)
    for i, r in enumerate(rows):
        for j, k in enumerate(keep):
            c = an["books"][r]["pos"].get(k)
            if c is not None and c.get(rater) is not None:
                M[i, j] = c[rater]
    return rows, keep, M


def corr(M):
    n = M.shape[1]
    C = np.zeros((n, n))
    for a in range(n):
        for b in range(n):
            m = ~np.isnan(M[:, a]) & ~np.isnan(M[:, b])
            if a == b:
                C[a, b] = 1
            elif m.sum() >= MIN_N and M[m, a].std() > 0 and M[m, b].std() > 0:
                C[a, b] = np.corrcoef(M[m, a], M[m, b])[0, 1]
    return C


def varimax(L, it=200):
    p, k = L.shape
    R = np.eye(k)
    for _ in range(it):
        Lr = L @ R
        u, _, vt = np.linalg.svd(L.T @ (Lr ** 3 - Lr @ np.diag((Lr ** 2).sum(0)) / p))
        R = u @ vt
    return L @ R


def loadings(M, k=K):
    w, V = np.linalg.eigh(corr(M))
    o = np.argsort(w)[::-1]
    return varimax(V[:, o[:k]] * np.sqrt(np.clip(w[o[:k]], 0, None))), w[o]


def assign(L):
    """axis index -> (factor, sign) for axes whose largest |loading| >= MIN_LOAD."""
    out = {}
    for i in range(L.shape[0]):
        f = int(np.argmax(abs(L[i])))
        if abs(L[i, f]) >= MIN_LOAD:
            out[i] = (f, float(np.sign(L[i, f])))
    return out


def scores(M, asg, k=K):
    S = np.full((M.shape[0], k), np.nan)
    N = np.zeros((M.shape[0], k), int)
    for f in range(k):
        cols = [(i, s) for i, (ff, s) in asg.items() if ff == f]
        for r in range(M.shape[0]):
            vals = [M[r, i] * s for i, s in cols if not np.isnan(M[r, i])]
            if vals:
                S[r, f], N[r, f] = np.mean(vals), len(vals)
    return S, N


def _congruence(a, b):
    return float(abs(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def _eta2(x, lab, n=1000, seed=SEED):
    x, lab = np.asarray(x, float), np.asarray(lab)
    def e(l):
        tot = ((x - x.mean()) ** 2).sum()
        return sum((l == g).sum() * (x[l == g].mean() - x.mean()) ** 2 for g in np.unique(l)) / tot if tot else 0.0
    obs = e(lab)
    rng = np.random.default_rng(seed)
    null = [e(rng.permutation(lab)) for _ in range(n)]
    return round(float(obs), 3), round(float((np.sum(np.array(null) >= obs) + 1) / (n + 1)), 4)


def analyze(work: Path, key: dict) -> dict:
    an = json.loads((work / "analysis.json").read_text())
    rows, keep, M = _matrix(an)
    L, eig = loadings(M)
    asg = assign(L)
    # split-half stability: factor each half of the books, match factors by congruence
    rng = np.random.default_rng(SEED)
    cong = []
    for _ in range(50):
        idx = rng.permutation(len(rows))
        La, _ = loadings(M[idx[: len(rows) // 2]])
        Lb, _ = loadings(M[idx[len(rows) // 2:]])
        cong.append([max(_congruence(L[:, f], Lx[:, g]) for g in range(K)) for Lx in (La, Lb) for f in range(K)])
    cong = np.array(cong).reshape(50, 2, K).mean(1)
    S, N = scores(M, asg)
    _, _, M1 = _matrix(an, "r1")
    _, _, M2 = _matrix(an, "r2")
    S1, _ = scores(M1, asg)
    S2, _ = scores(M2, asg)
    C = corr(M)
    facs = []
    for f in range(K):
        cols = [i for i, (ff, _) in asg.items() if ff == f]
        sg = {i: s for i, (ff, s) in asg.items() if ff == f}
        rs = [C[a, b] * sg[a] * sg[b] for a in cols for b in cols if a < b and C[a, b] != 0]
        rbar = float(np.mean(rs)) if rs else 0.0
        alpha = len(cols) * rbar / (1 + (len(cols) - 1) * rbar) if cols else 0.0
        ok = ~np.isnan(S[:, f])
        both = ~np.isnan(S1[:, f]) & ~np.isnan(S2[:, f])
        lab = lambda fld: [key[rows[i]][fld] for i in np.flatnonzero(ok)]  # noqa: E731
        facs.append({
            "factor": f + 1, "axes": [(keep[i], round(float(L[i, f]), 2), int(sg[i])) for i in sorted(cols, key=lambda i: -abs(L[i, f]))],
            "books_scored": int(ok.sum()), "books_scored_2plus": int((N[:, f] >= 2).sum()),
            "sd": round(float(np.nanstd(S[:, f])), 3), "mean_inter_item_r": round(rbar, 3), "alpha": round(alpha, 3),
            "split_half_congruence": round(float(cong[:, f].mean()), 3),
            "rater_r": round(float(np.corrcoef(S1[both, f], S2[both, f])[0, 1]), 3),
            "eta2_period": _eta2(S[ok, f], lab("period")), "eta2_region": _eta2(S[ok, f], lab("region")),
            "mean_by_period": {p: round(float(np.mean([S[i, f] for i in np.flatnonzero(ok) if key[rows[i]]["period"] == p])), 2)
                               for p in ("before 1500", "1500 to 1945", "after 1945")},
            "mean_by_region": {g: round(float(np.mean([S[i, f] for i in np.flatnonzero(ok) if key[rows[i]]["region"] == g])), 2)
                               for g in sorted({key[r]["region"] for r in rows})},
        })
    # scores for every memory row incl. extra titles
    rows_all, _, Mall = _matrix(an, group=("real", "extra"))
    Sall, Nall = scores(Mall, asg)
    A1, A2 = scores(_matrix(an, "r1", ("real", "extra"))[2], asg)[0], scores(_matrix(an, "r2", ("real", "extra"))[2], asg)[0]
    f = lambda x: None if np.isnan(x) else round(float(x), 2)  # noqa: E731
    book_scores = {an["books"][r]["book"]: {"s": [f(x) for x in Sall[i]], "n": [int(x) for x in Nall[i]],
                                            "d": [f(abs(A1[i, j] - A2[i, j])) for j in range(K)]} for i, r in enumerate(rows_all)}
    res = {"axis_factor": {keep[i]: [f + 1, s] for i, (f, s) in asg.items()}, "eigenvalues": [round(float(x), 2) for x in eig[:8]], "factors": facs, "book_scores": book_scores,
           "unassigned_axes": [k for i, k in enumerate(keep) if i not in asg]}
    (work / "factors.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    return {k: v for k, v in res.items() if k != "book_scores"}
