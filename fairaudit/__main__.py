"""Command line: audit a CSV of scores and decisions.

    python -m fairaudit data/loans_audit.csv --score score_biased --decision approved_biased
"""
import argparse
import csv
import json
import sys

import numpy as np

from .audit import audit
from .model_card import model_card


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m fairaudit", description="Audit a classifier by group.")
    ap.add_argument("csv")
    ap.add_argument("--label", default="repaid", help="column with the true outcome (0/1)")
    ap.add_argument("--score", default="score", help="column with the predicted probability")
    ap.add_argument("--decision", default="approved", help="column with the decision (0/1)")
    ap.add_argument("--group", default="group", help="column with the group")
    ap.add_argument("--protected", default="B", help="value of the group column to check")
    ap.add_argument("--name", default="Model", help="model name for the card")
    ap.add_argument("--card", help="write a Markdown model card here")
    ap.add_argument("--json", help="write the full report as JSON here")
    a = ap.parse_args(argv)
    with open(a.csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for c in (a.label, a.score, a.decision, a.group):
        if rows and c not in rows[0]:
            sys.exit(f"column {c!r} not found; columns are: {', '.join(rows[0])}")
    y = np.array([int(float(r[a.label])) for r in rows])
    s = np.array([float(r[a.score]) for r in rows])
    d = np.array([int(float(r[a.decision])) for r in rows])
    g = np.array([r[a.group] for r in rows])
    rep = audit(y, s, d, g, protected=a.protected)
    print(f"{a.name}: {rep['verdict'].upper()}")
    print(rep["summary"])
    for c in rep["checks"]:
        print(f"  {'FAIL' if c['failed'] else 'pass'}  {c['label']}: {c['value']:+.3f} (95% CI {c['ci95'][0]:+.3f} to {c['ci95'][1]:+.3f})")
    for x in rep["disparities"]:
        fmt = f"{x['value']:.3f}" if x["key"] == "selection_rate_ratio" else f"{x['value']:+.3f}"
        print(f"  {'warn' if x['warning'] else '    '}  {x['label']}: {fmt}")
    if a.card:
        with open(a.card, "w", encoding="utf-8") as f:
            f.write(model_card(rep, a.name))
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=2)
    return 1 if rep["flagged"] else 0


if __name__ == "__main__":
    sys.exit(main())
