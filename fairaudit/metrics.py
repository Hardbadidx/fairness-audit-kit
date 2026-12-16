"""Group metrics. Everything takes plain numpy arrays:

y        true outcome (1 = repaid)
score    model's predicted probability of repaying
decision 1 = approved
is_b     True for members of group B (the group being checked)
"""
from __future__ import annotations

import numpy as np


def _rate(num, den):
    return float(num) / float(den) if den else float("nan")


def group_table(y, score, decision, is_b) -> dict:
    out = {}
    for name, m in (("A", ~is_b), ("B", is_b)):
        yy, ss, dd = y[m], score[m], decision[m]
        pos, neg = yy == 1, yy == 0
        out[name] = {
            "n": int(m.sum()),
            "base_rate": _rate(yy.sum(), len(yy)),
            "mean_score": float(ss.mean()) if len(ss) else float("nan"),
            "selection_rate": _rate(dd.sum(), len(dd)),
            "tpr": _rate((dd[pos] == 1).sum(), pos.sum()),
            "fpr": _rate((dd[neg] == 1).sum(), neg.sum()),
            "precision": _rate((yy[dd == 1] == 1).sum(), (dd == 1).sum()),
            "ece": ece(yy, ss),
            "auc": auc(yy, ss),
        }
    return out


def ece(y, score, bins: int = 10) -> float:
    """Expected calibration error: average |predicted - observed| over 10 equal-width bins."""
    if len(y) == 0:
        return float("nan")
    idx = np.minimum((score * bins).astype(int), bins - 1)
    tot = 0.0
    for k in range(bins):
        m = idx == k
        if m.any():
            tot += m.sum() * abs(score[m].mean() - y[m].mean())
    return tot / len(y)


def auc(y, score) -> float:
    pos, neg = score[y == 1], score[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order))
    allv = np.concatenate([pos, neg])[order]
    # average ranks for ties
    i = 0
    r = np.arange(1, len(allv) + 1, dtype=float)
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1] == allv[i]:
            j += 1
        r[i:j + 1] = (i + j + 2) / 2.0
        i = j + 1
    ranks[order] = r
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def score_bins(score, bins: int = 10) -> np.ndarray:
    """Interior edges of pooled score deciles."""
    return np.unique(np.quantile(score, np.linspace(0, 1, bins + 1)[1:-1]))


def calibration_gap(y, score, is_b, edges, min_per_cell: int = 5) -> float:
    """Same score, same outcome? Within each score bin compare (observed - predicted)
    for B with the same for A, then average the differences weighted by
    nA*nB/(nA+nB). Positive = group B repays MORE than the model predicts compared
    with group A, i.e. the model under-scores B."""
    idx = np.searchsorted(edges, score, side="right")
    resid = y - score
    k = len(edges) + 1
    nA = np.bincount(idx[~is_b], minlength=k).astype(float)
    nB = np.bincount(idx[is_b], minlength=k).astype(float)
    rA = np.bincount(idx[~is_b], weights=resid[~is_b], minlength=k)
    rB = np.bincount(idx[is_b], weights=resid[is_b], minlength=k)
    ok = (nA >= min_per_cell) & (nB >= min_per_cell)
    if not ok.any():
        return float("nan")
    w = nA[ok] * nB[ok] / (nA[ok] + nB[ok])
    d = rB[ok] / nB[ok] - rA[ok] / nA[ok]
    return float((w * d).sum() / w.sum())


def effective_threshold(score, decision) -> float:
    """The single score cut-off that best reproduces these decisions
    (approve if score >= t). Ties are resolved to the middle of the best range."""
    if len(score) == 0:
        return float("nan")
    o = np.argsort(score, kind="mergesort")
    s, d = score[o], decision[o]
    n = len(s)
    # cut at position i means: s[:i] rejected, s[i:] approved
    approved_below = np.concatenate([[0], np.cumsum(d)])
    rejected_above = (n - np.arange(n + 1)) - (d.sum() - approved_below)
    errors = approved_below + rejected_above
    best = np.flatnonzero(errors == errors.min())
    i = best[len(best) // 2]
    if i == 0:
        return float(s[0])
    if i == n:
        return float(s[-1])
    return float((s[i - 1] + s[i]) / 2)


def threshold_gap(score, decision, is_b) -> float:
    """Effective cut-off for B minus effective cut-off for A. Positive = B must
    score higher to be approved."""
    return effective_threshold(score[is_b], decision[is_b]) - effective_threshold(score[~is_b], decision[~is_b])


def disparity_stats(y, score, decision, is_b) -> dict:
    t = group_table(y, score, decision, is_b)
    a, b = t["A"], t["B"]
    lo, hi = sorted([a["selection_rate"], b["selection_rate"]])
    return {
        "selection_rate_ratio": lo / hi if hi else float("nan"),
        "selection_rate_diff": b["selection_rate"] - a["selection_rate"],
        "tpr_gap": b["tpr"] - a["tpr"],
        "fpr_gap": b["fpr"] - a["fpr"],
    }
