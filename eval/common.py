"""Shared helpers for running a scenario set and summarising detection."""
from __future__ import annotations

import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fairaudit.audit import audit  # noqa: E402
from fairaudit.scenarios import build  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


def alt_rules(r: dict) -> dict:
    """Simpler rules a team might use instead, measured for comparison only."""
    d = {x["key"]: x for x in r["disparities"]}
    return {
        "treatment_checks": r["flagged"],
        "four_fifths_only": d["selection_rate_ratio"]["warning"],
        "tpr_gap_only": d["tpr_gap"]["warning"],
    }


def run_one(spec: dict, config: dict | None = None) -> dict:
    sc = build(spec)
    r = audit(sc["y"], sc["score"], sc["decision"], sc["group"], config=config)
    c = {x["key"]: x for x in r["checks"]}
    d = {x["key"]: x for x in r["disparities"]}
    return {
        "id": spec["id"], "bias": sc["spec"]["bias"], "strength": sc["spec"]["strength"],
        "against": sc["spec"]["against"], "condition": spec.get("condition", ""),
        "truth_biased": sc["truth_biased"], "flagged": r["flagged"],
        "calibration_gap": round(c["calibration_gap"]["value"], 6),
        "calibration_ci": [round(v, 6) for v in c["calibration_gap"]["ci95"]],
        "threshold_gap": round(c["threshold_gap"]["value"], 6),
        "threshold_ci": [round(v, 6) for v in c["threshold_gap"]["ci95"]],
        "selection_rate_ratio": round(d["selection_rate_ratio"]["value"], 6),
        "tpr_gap": round(d["tpr_gap"]["value"], 6),
        "base_rate_A": round(r["groups"]["A"]["base_rate"], 4),
        "base_rate_B": round(r["groups"]["B"]["base_rate"], 4),
        "failed_checks": [x["key"] for x in r["checks"] if x["failed"]],
        "disadvantaged": [x["disadvantaged"] for x in r["checks"] if x["failed"]],
        "rules": alt_rules(r),
    }


def summarise(rows: list) -> dict:
    out = {}
    for rule in ("treatment_checks", "four_fifths_only", "tpr_gap_only"):
        b = [r for r in rows if r["truth_biased"]]
        f = [r for r in rows if not r["truth_biased"]]
        kb = sum(r["rules"][rule] for r in b)
        kf = sum(r["rules"][rule] for r in f)
        out[rule] = {"detected": kb, "biased": len(b), "detection_rate": round(kb / len(b), 4) if b else None,
                     "detection_ci95": wilson(kb, len(b)),
                     "false_alarms": kf, "fair": len(f), "false_alarm_rate": round(kf / len(f), 4) if f else None,
                     "false_alarm_ci95": wilson(kf, len(f))}
    by = {}
    for r in rows:
        key = r["bias"] if r["truth_biased"] else "none: " + (r["condition"] or "plain")
        e = by.setdefault(key, {"n": 0, "flagged": 0, "by_strength": {}})
        e["n"] += 1
        e["flagged"] += int(r["flagged"])
        if r["truth_biased"]:
            s = e["by_strength"].setdefault(str(r["strength"]), [0, 0])
            s[0] += int(r["flagged"]); s[1] += 1
    out["by_type"] = by
    # right direction: of detected biased cases, how many named the right group
    right = sum(1 for r in rows if r["truth_biased"] and r["flagged"]
                and all(d == ("B" if r["against"] == "B" else "others") for d in r["disadvantaged"]))
    out["direction_correct"] = {"correct": right, "detected": sum(1 for r in rows if r["truth_biased"] and r["flagged"])}
    return out


def save(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
        f.write("\n")
