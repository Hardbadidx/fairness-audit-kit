"""Run the audit on every dev scenario and save eval/dev_results.json."""
import argparse
import os

from common import HERE, run_one, save, summarise
from dev_scenarios import specs

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cal-tol", type=float)
    ap.add_argument("--thr-tol", type=float)
    ap.add_argument("--no-save", action="store_true")
    a = ap.parse_args()
    cfg = {}
    if a.cal_tol is not None:
        cfg["cal_tol"] = a.cal_tol
    if a.thr_tol is not None:
        cfg["thr_tol"] = a.thr_tol
    rows = [run_one(s, cfg or None) for s in specs()]
    summ = summarise(rows)
    for k in ("treatment_checks", "four_fifths_only", "tpr_gap_only"):
        v = summ[k]
        print(f"{k:18s} detection {v['detected']}/{v['biased']} ({v['detection_rate']:.1%})  false alarms {v['false_alarms']}/{v['fair']} ({v['false_alarm_rate']:.1%})")
    for k, v in summ["by_type"].items():
        print(f"  {k:28s} {v['flagged']}/{v['n']}  {v['by_strength']}")
    if not a.no_save:
        save(os.path.join(HERE, "dev_results.json"), {"set": "dev", "n": len(rows), "summary": summ, "rows": rows})
