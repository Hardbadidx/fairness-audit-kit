"""Run the held-out scenarios ONCE and record eval/holdout_first_run.json.

    python eval/run_holdout.py           # refuses if the first run already exists
    python eval/run_holdout.py --verify  # re-runs and checks it matches the record
"""
import argparse
import datetime
import json
import os
import sys

from common import HERE, run_one, save, summarise
from holdout_scenarios import specs

PATH = os.path.join(HERE, "holdout_first_run.json")


def run(subset=None):
    sp = specs()
    if subset:
        sp = [s for s in sp if s["id"] in subset]
    return [run_one(s) for s in sp]


def same(a, b, tol=1e-4):
    for x, y in zip(a, b):
        if x["id"] != y["id"] or x["flagged"] != y["flagged"] or x["failed_checks"] != y["failed_checks"]:
            return False, x["id"]
        for k in ("calibration_gap", "threshold_gap", "tpr_gap", "selection_rate_ratio"):
            if abs(x[k] - y[k]) > tol:
                return False, f"{x['id']} {k}"
    return True, None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    if a.verify:
        rec = json.load(open(PATH))
        ok, where = same(run(), rec["rows"])
        print("matches the recorded first run" if ok else f"MISMATCH at {where}")
        sys.exit(0 if ok else 1)
    if os.path.exists(PATH):
        sys.exit("holdout_first_run.json already exists: the held-out set is run only once. Use --verify.")
    rows = run()
    summ = summarise(rows)
    save(PATH, {"set": "holdout", "first_run_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                "n": len(rows), "summary": summ, "rows": rows})
    for k in ("treatment_checks", "four_fifths_only", "tpr_gap_only"):
        v = summ[k]
        print(f"{k:18s} detection {v['detected']}/{v['biased']} ({v['detection_rate']:.1%})  false alarms {v['false_alarms']}/{v['fair']} ({v['false_alarm_rate']:.1%})")
    for k, v in summ["by_type"].items():
        print(f"  {k:34s} {v['flagged']}/{v['n']}  {v['by_strength']}")
    print(summ["direction_correct"])
