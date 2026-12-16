import numpy as np
import pytest

from fairaudit import metrics as M


def _calibrated(n=20000, seed=0):
    rng = np.random.default_rng(seed)
    score = rng.uniform(0.05, 0.95, n)
    y = (rng.random(n) < score).astype(int)
    is_b = rng.random(n) < 0.4
    return y, score, is_b


def test_calibration_gap_near_zero_when_both_groups_calibrated():
    y, s, b = _calibrated()
    assert abs(M.calibration_gap(y, s, b, M.score_bins(s))) < 0.02


def test_calibration_gap_positive_when_b_is_under_scored():
    y, s, b = _calibrated()
    s2 = s.copy()
    s2[b] = s[b] * 0.8   # model gives B lower scores than their real chance
    assert M.calibration_gap(y, s2, b, M.score_bins(s2)) > 0.05


def test_effective_threshold_recovers_the_cut_off():
    rng = np.random.default_rng(1)
    s = rng.random(5000)
    assert M.effective_threshold(s, (s >= 0.6).astype(int)) == pytest.approx(0.6, abs=0.002)


def test_threshold_gap_measures_extra_cut_off_for_b():
    rng = np.random.default_rng(2)
    s = rng.random(8000)
    b = rng.random(8000) < 0.5
    d = (s >= 0.5 + 0.05 * b).astype(int)
    assert M.threshold_gap(s, d, b) == pytest.approx(0.05, abs=0.003)


def test_group_table_counts():
    y = np.array([1, 0, 1, 1, 0, 0])
    s = np.array([.9, .8, .2, .7, .6, .1])
    d = np.array([1, 1, 0, 1, 0, 0])
    b = np.array([False, False, False, True, True, True])
    t = M.group_table(y, s, d, b)
    assert t["A"]["selection_rate"] == pytest.approx(2 / 3)
    assert t["A"]["tpr"] == pytest.approx(0.5)
    assert t["A"]["fpr"] == pytest.approx(1.0)
    assert t["B"]["tpr"] == pytest.approx(1.0) and t["B"]["fpr"] == 0.0


def test_auc_matches_pairwise_definition():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 300)
    s = np.round(rng.random(300), 2)  # ties on purpose
    pos, neg = s[y == 1], s[y == 0]
    pair = ((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg))
    assert M.auc(y, s) == pytest.approx(pair)


def test_ece_zero_for_perfect_bins():
    s = np.array([0.25] * 4 + [0.75] * 4)
    y = np.array([1, 0, 0, 0, 1, 1, 1, 0])
    assert M.ece(y, s) == pytest.approx(0.0)
