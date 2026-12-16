import csv
import os

import numpy as np

from conftest import ROOT
from fairaudit.data import generate, true_logit


def test_generator_is_deterministic():
    a, b = generate(500, 4), generate(500, 4)
    assert np.array_equal(a["repaid"], b["repaid"]) and np.allclose(a["income_k"], b["income_k"])


def test_group_does_not_enter_the_true_repayment_model():
    c = generate(1000, 5)
    swapped = dict(c, group=np.where(c["group"] == "A", "B", "A"))
    assert np.allclose(true_logit(c), true_logit(swapped))


def test_structural_gap_controls_base_rate_difference():
    eq = generate(20000, 6, structural_gap=0.0)
    gap = generate(20000, 6, structural_gap=1.0)
    d = lambda c: c["repaid"][c["group"] == "A"].mean() - c["repaid"][c["group"] == "B"].mean()
    assert abs(d(eq)) < 0.03 and d(gap) > 0.05


def test_showcase_csv_matches_generator():
    from data.generate import build_showcase  # noqa
    b, c = build_showcase()
    with open(os.path.join(ROOT, "data", "loans_audit.csv"), newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4000
    assert [int(r["repaid"]) for r in rows] == b["y"].tolist()
    assert np.allclose([float(r["score_biased"]) for r in rows], b["score"], atol=5e-5)
    assert [int(r["approved_control"]) for r in rows] == c["decision"].tolist()
