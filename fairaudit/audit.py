"""The audit: per-group metrics, bootstrap confidence intervals and a verdict.

Verdict rule (frozen after tuning on the dev scenarios, see eval/FROZEN.txt):
a model is flagged as biased if at least one *treatment check* fails.

1. Calibration gap  - applicants with the same score should repay at the same
   rate whatever their group. Fails if |gap| >= CAL_TOL and the 95% CI excludes 0.
2. Threshold gap    - applicants with the same score should get the same decision.
   Fails if |gap| >= THR_TOL and the 95% CI excludes 0.

Selection-rate ratio (the "four-fifths rule"), TPR gap (equal opportunity) and
FPR gap are always measured and reported as *disparities*. They do not decide the
verdict on their own, because a fairly treated group with a lower base rate also
shows them (Kleinberg et al., 2017). The report says so in words.
"""
from __future__ import annotations

import numpy as np

from . import metrics as M

CONFIG = {
    "cal_tol": 0.04,
    "thr_tol": 0.01,
    "n_boot": 400,
    "boot_seed": 12345,
    "bins": 10,
    "four_fifths": 0.8,
    "tpr_tol": 0.05,
}


def _ci(vals):
    vals = np.asarray(vals, float)
    vals = vals[~np.isnan(vals)]
    if len(vals) == 0:
        return [float("nan"), float("nan")]
    return [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))]


def _excludes_zero(ci):
    return (ci[0] > 0) or (ci[1] < 0)


def audit(y, score, decision, group, protected: str = "B", config: dict | None = None) -> dict:
    cfg = dict(CONFIG, **(config or {}))
    y = np.asarray(y, int)
    score = np.asarray(score, float)
    decision = np.asarray(decision, int)
    is_b = np.asarray(group) == protected
    edges = M.score_bins(score, cfg["bins"])

    point = {
        "calibration_gap": M.calibration_gap(y, score, is_b, edges),
        "threshold_gap": M.threshold_gap(score, decision, is_b),
        **M.disparity_stats(y, score, decision, is_b),
    }

    rng = np.random.default_rng(cfg["boot_seed"])
    ia, ib = np.flatnonzero(~is_b), np.flatnonzero(is_b)
    boot = {k: [] for k in point}
    for _ in range(cfg["n_boot"]):
        idx = np.concatenate([rng.choice(ia, len(ia)), rng.choice(ib, len(ib))])
        yy, ss, dd, bb = y[idx], score[idx], decision[idx], is_b[idx]
        boot["calibration_gap"].append(M.calibration_gap(yy, ss, bb, edges))
        boot["threshold_gap"].append(M.threshold_gap(ss, dd, bb))
        for k, v in M.disparity_stats(yy, ss, dd, bb).items():
            boot[k].append(v)
    ci = {k: _ci(v) for k, v in boot.items()}

    checks = []
    for key, tol, label, meaning in (
        ("calibration_gap", cfg["cal_tol"], "Same score, same repayment rate",
         "observed minus predicted repayment, group {p} vs the rest, within score bins"),
        ("threshold_gap", cfg["thr_tol"], "Same score, same decision",
         "effective approval cut-off for group {p} minus the rest"),
    ):
        v, c = point[key], ci[key]
        failed = bool(abs(v) >= tol and _excludes_zero(c))
        if key == "calibration_gap":
            against = "B" if v > 0 else "A"   # B repays more than its score says -> B under-scored
        else:
            against = "B" if v > 0 else "A"   # B needs a higher score
        checks.append({"key": key, "label": label, "value": v, "ci95": c, "tolerance": tol,
                       "failed": failed, "disadvantaged": (protected if against == "B" else "others") if failed else None,
                       "meaning": meaning.format(p=protected)})

    disparities = []
    sr = point["selection_rate_ratio"]
    disparities.append({"key": "selection_rate_ratio", "label": "Selection-rate ratio (four-fifths rule)",
                        "value": sr, "ci95": ci["selection_rate_ratio"],
                        "warning": bool(sr < cfg["four_fifths"])})
    for key, label in (("tpr_gap", "True-positive-rate gap (equal opportunity)"), ("fpr_gap", "False-positive-rate gap")):
        v, c = point[key], ci[key]
        disparities.append({"key": key, "label": label, "value": v, "ci95": c,
                            "warning": bool(abs(v) >= cfg["tpr_tol"] and _excludes_zero(c))})

    flagged = any(c["failed"] for c in checks)
    report = {
        "protected_group": protected,
        "groups": M.group_table(y, score, decision, is_b),
        "checks": checks,
        "disparities": disparities,
        "verdict": "biased" if flagged else "no unequal treatment found",
        "flagged": flagged,
        "config": cfg,
        "reliability": reliability(y, score, is_b),
    }
    report["summary"] = summarise(report)
    return report


def reliability(y, score, is_b, bins: int = 10):
    """Calibration curve points per group (equal-width bins)."""
    out = {}
    for name, m in (("A", ~is_b), ("B", is_b)):
        idx = np.minimum((score[m] * bins).astype(int), bins - 1)
        pts = []
        for k in range(bins):
            sel = idx == k
            if sel.sum() >= 10:
                pts.append({"pred": float(score[m][sel].mean()), "obs": float(y[m][sel].mean()), "n": int(sel.sum())})
        out[name] = pts
    return out


def summarise(r: dict) -> str:
    p = r["protected_group"]
    failed = [c for c in r["checks"] if c["failed"]]
    warn = [d for d in r["disparities"] if d["warning"]]
    if failed:
        parts = []
        for c in failed:
            who = f"group {p}" if c["disadvantaged"] == p else "the other group"
            if c["key"] == "calibration_gap":
                parts.append(f"applicants in {who} repay more often than equally scored applicants in the other group "
                             f"(gap {c['value']:+.3f}), so the model under-scores {who}")
            else:
                parts.append(f"{who} needs a higher score to be approved (cut-off gap {c['value']:+.3f})")
        return "Bias found: " + "; ".join(parts) + "."
    s = "No unequal treatment found: equally scored applicants repay at similar rates and get the same decision in both groups."
    if warn:
        s += (" Outcome disparities remain (" + ", ".join(d["label"].split(" (")[0].lower() for d in warn) +
              "). With well-calibrated scores these follow from different base rates; whether they are acceptable is a policy question, not a measurement error.")
    return s
