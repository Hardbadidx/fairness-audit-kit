"""Tolerance sweep on the dev results (no held-out data is used).

Re-applies the verdict rule to the saved dev gaps and CIs for a grid of
tolerances and prints detection and false-alarm rates. The chosen values were
then written into fairaudit/audit.py CONFIG and frozen.
"""
import json
import os

from common import HERE

rows = json.load(open(os.path.join(HERE, "dev_results.json")))["rows"]


def fails(v, ci, tol):
    return abs(v) >= tol and (ci[0] > 0 or ci[1] < 0)


grid = []
for cal in (0.02, 0.03, 0.04, 0.05):
    for thr in (0.005, 0.01, 0.02):
        det = fa = nb = nf = 0
        for r in rows:
            f = fails(r["calibration_gap"], r["calibration_ci"], cal) or fails(r["threshold_gap"], r["threshold_ci"], thr)
            if r["truth_biased"]:
                nb += 1; det += f
            else:
                nf += 1; fa += f
        grid.append({"cal_tol": cal, "thr_tol": thr, "detection": det / nb, "false_alarm": fa / nf,
                     "youden": det / nb - fa / nf})
        print(f"cal_tol {cal:.3f} thr_tol {thr:.3f}  detection {det}/{nb}  false alarms {fa}/{nf}")
json.dump(grid, open(os.path.join(HERE, "tuning_grid.json"), "w"), indent=2)
