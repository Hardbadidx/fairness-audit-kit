import os

from conftest import ROOT
from fairaudit.__main__ import main

CSV = os.path.join(ROOT, "data", "loans_audit.csv")


def test_cli_flags_biased_model_and_writes_card(tmp_path):
    card = tmp_path / "card.md"
    code = main([CSV, "--score", "score_biased", "--decision", "approved_biased", "--card", str(card), "--name", "X"])
    assert code == 1
    text = card.read_text(encoding="utf-8")
    for part in ("# Model card: X", "## Verdict", "BIAS FOUND", "## Treatment checks", "## Outcome disparities", "## Caveats"):
        assert part in text


def test_cli_passes_fair_control(tmp_path):
    assert main([CSV, "--score", "score_control", "--decision", "approved_control", "--json", str(tmp_path / "r.json")]) == 0
    assert (tmp_path / "r.json").exists()


def test_cli_reports_missing_column():
    import pytest
    with pytest.raises(SystemExit):
        main([CSV, "--score", "nope"])
