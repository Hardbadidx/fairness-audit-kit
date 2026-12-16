"""Break the dev and held-out results down by condition and list every miss."""
import json
import os

from common import HERE, save


def table(rows):
    out = {}
    for r in rows:
        key = (r["condition"] or "plain") + (" / " + r["bias"] if r["truth_biased"] else " / fair")
        e = out.setdefault(key, {"n": 0, "flagged": 0, "truth_biased": r["truth_biased"]})
        e["n"] += 1
        e["flagged"] += int(r["flagged"])
    return out


def misses(rows):
    m = []
    for r in rows:
        if r["flagged"] != r["truth_biased"]:
            m.append({k: r[k] for k in ("id", "condition", "bias", "strength", "against", "calibration_gap",
                                         "calibration_ci", "threshold_gap", "threshold_ci", "failed_checks")}
                     | {"kind": "missed bias" if r["truth_biased"] else "false alarm"})
    return m


if __name__ == "__main__":
    res = {}
    for name in ("dev_results", "holdout_first_run"):
        d = json.load(open(os.path.join(HERE, name + ".json")))
        res[name] = {"by_condition": table(d["rows"]), "misses": misses(d["rows"])}
        print(f"== {name}")
        for k, v in res[name]["by_condition"].items():
            print(f"  {k:52s} {v['flagged']}/{v['n']}")
        for x in res[name]["misses"]:
            print("  MISS", x)
    save(os.path.join(HERE, "diagnostics.json"), res)
