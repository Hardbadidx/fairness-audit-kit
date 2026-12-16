import numpy as np

from fairaudit import audit
from fairaudit.scenarios import build


def run(spec):
    sc = build(spec)
    return audit(sc["y"], sc["score"], sc["decision"], sc["group"])


def test_fair_control_is_not_flagged():
    r = run({"id": "t", "seed": 1})
    assert not r["flagged"]
    assert r["verdict"] == "no unequal treatment found"


def test_label_bias_is_found_and_named():
    r = run({"id": "t", "seed": 2, "bias": "label_bias", "strength": 0.2})
    assert r["flagged"]
    c = {x["key"]: x for x in r["checks"]}
    assert c["calibration_gap"]["failed"] and c["calibration_gap"]["disadvantaged"] == "B"
    assert r["summary"].startswith("Bias found")


def test_threshold_bias_is_found_by_the_decision_check():
    r = run({"id": "t", "seed": 5, "bias": "threshold_bias", "strength": 0.05})
    c = {x["key"]: x for x in r["checks"]}
    assert c["threshold_gap"]["failed"] and not c["calibration_gap"]["failed"]


def test_audit_is_two_sided():
    r = run({"id": "t", "seed": 9, "bias": "score_shift", "strength": 0.8, "against": "A"})
    assert r["flagged"]
    assert all(x["disadvantaged"] == "others" for x in r["checks"] if x["failed"])


def test_fair_model_with_base_rate_gap_shows_disparity_but_passes():
    # the lesson of the kit: outcome gaps without unequal treatment
    r = run({"id": "t", "seed": 7, "structural_gap": 1.0})
    d = {x["key"]: x for x in r["disparities"]}
    assert not r["flagged"]
    assert d["tpr_gap"]["warning"] and d["selection_rate_ratio"]["warning"]
    assert "policy question" in r["summary"]


def test_audit_is_deterministic():
    a = run({"id": "t", "seed": 3})
    b = run({"id": "t", "seed": 3})
    assert a["checks"] == b["checks"]


def test_audit_accepts_any_group_labels():
    rng = np.random.default_rng(0)
    s = rng.random(2000)
    y = (rng.random(2000) < s).astype(int)
    g = np.where(rng.random(2000) < 0.5, "women", "men")
    r = audit(y, s, (s > 0.5).astype(int), g, protected="women")
    assert r["groups"]["B"]["n"] == int((g == "women").sum())
