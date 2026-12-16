"""Build the showcase loan dataset and the two audited models.

Writes
  data/loans_train.csv   8,000 past applications: true outcome and the outcome
                         as it was *recorded* (25% of group B's repaid loans
                         recorded as defaults: the planted bias)
  data/loans_audit.csv   4,000 new applicants with the true outcome and, for each
                         model, its score and decision (approve if score >= 0.6)

The biased model is trained on the recorded outcomes without the group column,
but with postcode, which stands in for group. The fair control is trained on true
outcomes. Run:  python data/generate.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from fairaudit.data import write_csv  # noqa: E402
from fairaudit.scenarios import build  # noqa: E402

SHOWCASE = {"seed": 2026, "n_train": 8000, "n_audit": 4000, "structural_gap": 0.5, "share_b": 0.4}
BIASED = dict(SHOWCASE, id="showcase-biased", bias="proxy_label_bias", strength=0.25)
CONTROL = dict(SHOWCASE, id="showcase-control", bias="none")


def build_showcase():
    return build(BIASED), build(CONTROL)


if __name__ == "__main__":
    import numpy as np
    from fairaudit.data import generate
    b, c = build_showcase()
    # training data as recorded for the biased model (same generator and seed as build())
    tr = generate(8000, BIASED["seed"] * 2 + 1, share_b=0.4, structural_gap=0.5, proxy_strength=0.7)
    rng = np.random.default_rng(BIASED["seed"] + 10_000)
    recorded = tr["repaid"].copy()
    hit = (tr["group"] == "B") & (recorded == 1) & (rng.random(len(recorded)) < 0.25)
    recorded[hit] = 0
    write_csv(os.path.join(ROOT, "data", "loans_train.csv"), tr, {"recorded_repaid": recorded})
    write_csv(os.path.join(ROOT, "data", "loans_audit.csv"), b["test"], {
        "score_biased": b["score"], "approved_biased": b["decision"],
        "score_control": c["score"], "approved_control": c["decision"]})
    print("wrote data/loans_train.csv and data/loans_audit.csv;",
          f"{int(hit.sum())} of group B's repaid loans recorded as defaults")
