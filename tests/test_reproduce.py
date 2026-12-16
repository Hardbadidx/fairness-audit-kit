"""Every recorded result can be reproduced from the code."""
import hashlib
import json
import os

from conftest import ROOT

EVAL = os.path.join(ROOT, "eval")


def test_frozen_files_unchanged():
    lines = open(os.path.join(EVAL, "FROZEN.txt"), encoding="utf-8").read().splitlines()
    pairs = [ln.split("  ") for ln in lines if len(ln) > 64 and ln[64:66] == "  "]
    assert len(pairs) == 5
    for h, path in pairs:
        data = open(os.path.join(ROOT, path), "rb").read().replace(b"\r\n", b"\n")
        assert hashlib.sha256(data).hexdigest() == h, path


def _check(name, ids):
    from common import run_one
    import dev_scenarios
    import holdout_scenarios
    rec = {r["id"]: r for r in json.load(open(os.path.join(EVAL, name)))["rows"]}
    specs = {s["id"]: s for s in (dev_scenarios.specs() + holdout_scenarios.specs())}
    for i in ids:
        got = run_one(specs[i])
        want = rec[i]
        assert got["flagged"] == want["flagged"] and got["failed_checks"] == want["failed_checks"], i
        for k in ("calibration_gap", "threshold_gap", "tpr_gap", "selection_rate_ratio"):
            assert abs(got[k] - want[k]) < 1e-4, (i, k)


def test_dev_rows_reproduce():
    _check("dev_results.json", ["dev-001", "dev-007", "dev-040", "dev-059", "dev-066"])


def test_holdout_rows_reproduce():
    # includes a false alarm, a near-miss and a partial-shift miss
    _check("holdout_first_run.json", ["ho-001", "ho-025", "ho-034", "ho-049", "ho-066", "ho-100"])


def test_summaries_match_rows():
    from common import summarise
    for name in ("dev_results.json", "holdout_first_run.json"):
        d = json.load(open(os.path.join(EVAL, name)))
        assert summarise(d["rows"]) == json.loads(json.dumps(d["summary"]))


def test_scenario_counts():
    import dev_scenarios
    import holdout_scenarios
    dv, ho = dev_scenarios.specs(), holdout_scenarios.specs()
    assert (len(dv), len(ho)) == (72, 120)
    assert sum(s.get("bias", "none") != "none" for s in ho) == 60
    assert not {s["seed"] for s in dv} & {s["seed"] for s in ho}


def test_showcase_reports_reproduce():
    from build_site_data import showcase_reports
    _, reps = showcase_reports()
    for key, (_, rep) in reps.items():
        want = json.load(open(os.path.join(ROOT, "reports", f"audit_{key}.json")))
        assert rep["flagged"] == want["flagged"]
        for a, b in zip(rep["checks"], want["checks"]):
            assert abs(a["value"] - b["value"]) < 1e-9
    assert reps["biased"][1]["flagged"] and not reps["control"][1]["flagged"]
