"""Local decisions have the same barriers as the text-only station."""
from types import SimpleNamespace as NS

import pytest

from scripts.field619 import fixed_departure, fixed_progress as history, fixed_run, fixed_station as station, fixed_viewer


def sample():
    return dict(table="A", noun="cup", source="operator_visual_review", operator="operator-a",
                image_sha256="e" * 64, side="left")


@pytest.mark.parametrize("command,key,purpose", [
    ("compare", "cup_sample", "observe"), ("observe", "cup_sample", "observe"),
    ("place-like", "cup_goal", "transfer")])
def test_cup_modes(monkeypatch, command, key, purpose):
    monkeypatch.setattr(fixed_run, "reviewed_sample", lambda path, person: sample())
    row, mode = station._selection("panel operator-a right cup " + command + " /path/sample A.jpg")
    assert mode == purpose and row[key] == sample() and row["panel"]
    assert bool(row.get("comparison_only")) == (command == "compare")
    assert ("cup_goal" in row) != ("cup_sample" in row)


@pytest.mark.parametrize("line", ["panel operator-a right bowl compare /A.jpg", "operator-a right cup place-like",
                                  "operator-a right cup compare", "operator-a right cup transfer /A.jpg"])
def test_no_implicit_action(line):
    with pytest.raises(ValueError):
        station._selection(line)


@pytest.mark.parametrize("command,key,purpose", [
    ("observe", "cup_sample", "observe"), ("place-like", "cup_goal", "transfer")])
def test_side_is_explicit_and_needs_its_own_cup_rehearsal(command, key, purpose, monkeypatch, tmp_path):
    seen = []
    def review(path, person):
        seen.append((path.as_posix(), person))
        return sample()
    monkeypatch.setattr(fixed_run, "reviewed_sample", review)
    row, mode = station._selection(f"panel operator-a right cup side {command} /sample A.jpg")
    assert mode == purpose and row["method"] == "side" and row[key] == sample()
    assert seen == [("/sample A.jpg", "operator-a")]
    if purpose == "transfer":
        prior = dict(operator="operator-a", hand="right", noun="cup", sample=sample())
        report = dict(status="closed", previous_scope="cutoff", routine_candidate=prior,
                      window="window-00000001", ref="r1")
        monkeypatch.setattr(history, "progress", lambda *_: report)
        monkeypatch.setattr(fixed_departure, "departure", lambda _: dict(
            status="resources_clear", window=report["window"], ref="r1"))
        with pytest.raises(ValueError, match="matching_cup_rehearsal_required"):
            history.prior_cup(tmp_path, "same", row)
        prior["method"] = "side"
        assert history.prior_cup(tmp_path, "same", row) == "window-00000002"
        with pytest.raises(ValueError, match="matching_cup_rehearsal_required"):
            history.prior_cup(tmp_path, "same", dict(row, method="auto"))


@pytest.mark.parametrize("args", ["right bowl side observe /sample", "right cup side place-like",
                                  "right cup side transfer", "right cup side compare /sample",
                                  "right cup side observe", "right cup sides observe /sample"])
def test_invalid_side_selection_cannot_fall_back(args, monkeypatch):
    monkeypatch.setattr(fixed_run, "reviewed_sample", lambda *_: pytest.fail("unexpected photo"))
    with pytest.raises(ValueError):
        station._selection("panel operator-a " + args)


def test_panel_foreground_cancel_and_step(monkeypatch):
    tty = NS(isatty=lambda: True)
    monkeypatch.setattr(station, "sys", NS(stdin=tty, stdout=tty))
    os = NS(environ={"DISPLAY": ":controlled"}, getpgrp=lambda: 4, tcgetpgrp=lambda _: 4)
    monkeypatch.setattr(station, "os", os)
    decisions = []
    def confirm(**row):
        decisions.append(row)
        return len(decisions) == 1
    monkeypatch.setattr(fixed_viewer, "confirm_step", confirm)
    monkeypatch.setattr(station, "_agree", lambda *_: pytest.fail("unexpected text fallback"))
    row = dict(ref="window-" + "d"*32, purpose="transfer", operator="operator-a", panel=dict(hand="right", noun="cup"))
    station._keeper_confirmation(row, "reserve")
    with pytest.raises(ValueError, match="operator_confirmation_required"):
        station._keeper_confirmation(row, "takeover")
    assert [d["ref"] for d in decisions] == [row["ref"]] * 2
    assert "RESERVE" in decisions[0]["notice"] and "TAKEOVER" in decisions[1]["notice"]
    assert all("真实移放" in d["notice"] for d in decisions)
    os.tcgetpgrp = lambda _: 3
    with pytest.raises(ValueError, match="interactive_station_required"):
        station._keeper_confirmation(row, "takeover")
    assert len(decisions) == 2


@pytest.mark.parametrize("change", ["hold", "operator", "hand", "noun", "sample", "compare", "manifest", None])
def test_prior_cup_requires_matching_closed_timing_or_transfer(change, monkeypatch, tmp_path):
    attrs = dict(operator="operator-a", hand="right", noun="cup")
    row = dict(attrs, cup_goal=sample())
    candidate = dict(attrs, sample=sample())
    report = dict(status="closed", previous_scope="cutoff", routine_candidate=candidate, window="window-00000003", ref="orig")
    monkeypatch.setattr(history, "progress", lambda *_: report)
    if change == "hold":
        report["status"] = "hold"
    elif change in ("compare", "manifest"):
        report["previous_scope"] = "no_timing_evidence" if change == "compare" else "changed_release"
    elif change == "sample":
        candidate["sample"]["side"] = "right"
    elif change:
        candidate[change] = "other"
    else:
        receipt = dict(status="resources_clear", ref="another", window=report["window"])
        monkeypatch.setattr(fixed_departure, "departure", lambda _: receipt)
        with pytest.raises(ValueError, match="prior_cup_return_unconfirmed"):
            history.prior_cup(tmp_path, "release", row)
        receipt["ref"] = "orig"
        assert history.prior_cup(tmp_path, "release", row) == "window-00000004"
        return
    with pytest.raises(ValueError, match="matching_cup_rehearsal_required"):
        history.prior_cup(tmp_path, "release", row)


def test_no_suggestion_after_stop(tmp_path, monkeypatch):
    monkeypatch.setattr(history, "_private", lambda _: None)
    monkeypatch.setattr(history, "inspect_latest", lambda _: dict(
        status="closed", window="window-00000002", markers=["stop.request", "closed.json"]))
    assert history.progress(tmp_path, "same")["routine_candidate"] is None


@pytest.mark.parametrize("completed,query,phase", [
    (0, None, "parent_recorded"), (1, None, "grasp_recorded"), (2, None, "place_recorded"),
    (1, {"call_id": "unknown"}, "pending_query")])
def test_progress_is_read_only_even_during_holding(tmp_path, completed, query, phase, monkeypatch):
    report = dict(status="hold", window="window-00000001", execution_authorized=False, retry_allowed=False,
                  markers=["parent.json"], original=dict(query=query),
                  children=[dict(dispatched=i < completed, completed=i < completed) for i in range(2)])
    monkeypatch.setattr(history, "_private", lambda _: None)
    monkeypatch.setattr(history, "inspect_latest", lambda _: report)
    observed = history.progress(tmp_path, "release")
    assert observed["phase"] == phase and observed["status"] == "hold"
    assert not observed["retry_allowed"] and not observed["execution_authorized"]


def test_closed_cup_review_is_not_a_cutoff(tmp_path, monkeypatch):
    report = dict(status="closed", window="window-00000001", ref="sample", purpose="observe",
                  markers=["attached.json", "exit.json", "closed.json"])
    window = tmp_path / report["window"]
    window.mkdir()
    (window / "cup-review.json").touch()
    comparison = dict(current_slot="center", sample_side="left")
    result = dict(status="comparison_only", sent=False, execution_authorized=False,
                  reason="needs_transfer", comparison=comparison)
    docs = {"receiver.json": dict(purpose="observe", manifest="release"),
            "cup-review.json": dict(ref="sample", sent=False, result=result)}
    monkeypatch.setattr(history, "_private", lambda _: None)
    monkeypatch.setattr(history, "_load", lambda _, name: docs[name])
    monkeypatch.setattr(history, "_completed_observation", lambda _: False)
    monkeypatch.setattr(history, "inspect_latest", lambda _: report)
    outcome = history.progress(tmp_path, "release")
    assert outcome["routine_candidate"] is None and "左" in outcome["message"]
    result["sent"] = True
    assert history.progress(tmp_path, "release")["status"] == "hold"
