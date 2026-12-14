"""Check attribution, incomplete inputs and evidence boundaries in the 619 report."""
import json
from pathlib import Path
import sys

import pytest

from scripts.assess_619_v6_readiness import assess, main, summary


SOURCE = (Path(__file__).resolve().parents[1]
          / "data/paired/report.json")


@pytest.fixture
def report():
    if not SOURCE.is_file():
        pytest.skip("optional local 619 host report is unavailable")
    return json.loads(SOURCE.read_text(encoding="utf-8"))


@pytest.mark.parametrize("invalid", [None, {}, {"synthetic": False}, {"cases": []}])
def test_incomplete_report(invalid):
    with pytest.raises(ValueError):
        assess(invalid)


def test_separates_original_and_supplemented_branches(report):
    result = assess(report)
    assert result["guarded"] == dict(simulation_complete=6, paused=30, observe=40, query_call=6)
    assert result["variants"] == dict(simulation_complete=20, paused=62, observe=12, verify_effect=6)
    assert result["physical_result_verified"] is result["real_dispatch_authorized"] is False
    assert list(result["tasks"]) == ["01", "02", "03", "04", "05"]
    text = summary(result)
    assert "007 观察后发出 008" in text and "单靠补拍不能解决" in text
    assert "技能预览 1 → 0" in text and "查原调用 6" in text
    assert "004 观察后发出 005" in text and "联调" in text
    report["cases"].reverse()
    assert summary(assess(report)) == text


@pytest.mark.parametrize("field,value", [
    ("synthetic", 1), ("physical_result_verified", True), ("real_dispatch_authorized", True),
    ("host_revision", "unrelated"), ("archive_sha256", "other")])
def test_evidence_scope(report, field, value):
    report[field] = value
    with pytest.raises(ValueError):
        assess(report)


@pytest.mark.parametrize("fault", [
    "missing_arm", "duplicate", "swapped_source", "changed_control", "lost_branch", "wrong_call",
    "missing_verification", "unearned_completion", "missing_evidence", "dispatch", "wrong_blocker",
])
def test_partial_or_misleading_case_refused(report, fault):
    rows = report["cases"]
    case = next(r for r in rows if r["task"] == "05" and r["scenario"] == "nominal")
    branch = case["variants"]["supplemented"]
    if fault == "missing_arm":
        rows.pop()
    elif fault == "duplicate":
        rows[-1] = rows[0]
    elif fault == "swapped_source":
        case["source"] = rows[0]["source"]
    elif fault == "changed_control":
        branch["control"]["previews"] = []
    elif fault == "lost_branch":
        case["variants"].pop("motion_missing")
    elif fault == "wrong_call":
        branch["requests"][1]["call_id"] = branch["requests"][0]["call_id"]
    elif fault == "missing_verification":
        branch["verified"].pop()
    elif fault == "unearned_completion":
        branch["done"].pop()
    elif fault == "missing_evidence":
        branch["checks"] = []
    elif fault == "dispatch":
        branch["requests"][0]["execution_authorized"] = True
    elif fault == "wrong_blocker":
        case["guarded"]["requests"][-1]["reason"] = "missing_departure_id"
    with pytest.raises(ValueError):
        assess(report)


def test_cli_refuses_overwrite_or_incomplete_input(report, tmp_path, monkeypatch):
    dest = tmp_path / "assessment"
    source = tmp_path / "source.json"
    monkeypatch.setattr(sys, "argv", ["readiness", "--report", str(source), "--out", str(dest)])
    source.write_text('{"cases": [], "cases": []}', encoding="utf-8")
    with pytest.raises(ValueError):
        main()
    assert not dest.exists()
    source.write_text(json.dumps(report), encoding="utf-8")
    main()
    result = json.loads((dest / "readiness.json").read_text(encoding="utf-8"))
    assert summary(result) == (dest / "summary.md").read_text(encoding="utf-8")
    with pytest.raises(FileExistsError):
        main()
