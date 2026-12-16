"""The browser version gives the same point estimates as the Python package."""
import json
import os
import shutil
import subprocess

import numpy as np
import pytest

from conftest import ROOT
from fairaudit import metrics as M
from fairaudit.audit import reliability

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")


def test_js_matches_python():
    out = json.loads(subprocess.check_output(["node", os.path.join(ROOT, "tests", "parity.js")]))
    src = open(os.path.join(ROOT, "docs", "site_data.js"), encoding="utf-8").read()
    D = json.loads(src[src.index("=") + 1:].strip().rstrip(";"))
    y = np.array(D["rows"]["y"])
    b = np.array(D["rows"]["g"]) == 1
    assert len(out) == 12
    for case in out:
        s = np.array(D["rows"][case["model"]])
        d = (s >= case["thr"] + case["ext"] * b).astype(int)
        edges = M.score_bins(s)
        py = {"calibration_gap": M.calibration_gap(y, s, b, edges), "threshold_gap": M.threshold_gap(s, d, b),
              **M.disparity_stats(y, s, d, b)}
        for k, v in py.items():
            assert case["point"][k] == pytest.approx(v, abs=1e-9), (case["model"], case["thr"], k)
        t = M.group_table(y, s, d, b)
        for g in ("A", "B"):
            for k in ("selection_rate", "tpr", "fpr", "base_rate", "precision"):
                assert case["groups"][g][k] == pytest.approx(t[g][k], abs=1e-12)
        rel = reliability(y, s, b)
        for g in ("A", "B"):
            assert len(case["rel"][g]) == len(rel[g])
            for a, b2 in zip(case["rel"][g], rel[g]):
                assert a["n"] == b2["n"] and a["pred"] == pytest.approx(b2["pred"]) and a["obs"] == pytest.approx(b2["obs"])
