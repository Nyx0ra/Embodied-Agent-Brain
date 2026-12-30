"""Read-only comparison of one completed 619 side-grasp window and its RGB-D evidence.

The host rechecks the historical dispatches. Only pixels supply the observed
slots. Three snapshots cannot certify continuity, identity or a stable grasp.
"""
from pathlib import Path
import re

import numpy as np

from .cup_autonomy import SAMPLE, cup_slot, observe_table, proposal
from .cup_perception import locate_cup
from .dexhand_camera import dexhand_pair_advanced
from .fixed_trial import _CLOSED, _load, _read, transfer_id
from .single_cup_vision import _INVALID, _arrays, _pause, _valid
from .topagent_entry import reviewed_bridge
from .topagent_readonly import validate_saved_capture
from .v6_log import _matches, _require, digest


def _directory(folder, name):
    child = folder / name
    _require(child.is_dir() and not child.is_symlink() and child.resolve() == child,
             "missing_or_redirected_evidence")
    return child


def _records(root):
    """Recheck the station originals without live Unix owner or socket queries."""
    _require(not any((root / name).exists() or (root / name).is_symlink() for name in (
        "interrupted.json", "revoked.json", "stop.request", "lock-backup-hold.json")),
        "interrupted_station_window")
    station = _load(root, "keeper.json")
    release = _load(root, "released.json")
    request = _load(root, "release-request.json")
    ref = station["ref"]
    _require(_matches(station, purpose="transfer", grasp_method="side")
             and _matches(_load(root, "closed.json"), status="closed", window=root.name,
                          release_sha256=digest(release))
             and _matches(release, ref=ref, source="guarded_station_window",
                          direct_closed=digest(station["direct"]))
             and _matches(request, ref=ref, guard_sha256=release["guard_sha256"], source=release["source"])
             and re.fullmatch(r"host-[a-f0-9]{32}", request["host"]), "incomplete_station_release")
    parent = _load(root, "parent.json")
    trial = _directory(root, transfer_id(parent["parent"]))
    checkpoint = _load(_directory(root, request["host"]), "handback.json")
    _require(_matches(_load(trial, "run.json"), managed_window=ref, method="side",
                      wire_required=True, handback_reservation_required=True, direct_place_depth_required=True)
             and digest(_load(trial, "station-release.json")) == digest(release)
             and digest(_load(root, "guard-open.json")) == digest(_load(trial, "guard-bound.json"))
             and digest(_load(root, "guard-checked.json")) == release["guard_sha256"],
             "different_station_records")
    bridge, source = reviewed_bridge()
    # inspect_fixed_host replays review_fixed_transfer (including both original
    # replies, ownership, dispatch, frame ordering and handoff) and inspect_guard.
    report = bridge.inspect_fixed_host(checkpoint, root)
    _require(_matches(report, mode="fixed_transfer", stage="independent_review", run_id=ref,
                      hand="right", control_returned=True, handback_exclusion_ref=ref,
                      receiver_guard="handback_recorded", arm_handoff_observed=True,
                      host_call_status="ok", host_pending=None, host_return_recorded=True,
                      query=None, quarantined_replies=0)
             and report["status"] == "needs_independent_review"
             and report["reason"] == "missing_visual_review"
             and _matches(parent, ref=ref, parent=report["parent"], approval_sha256=digest(report["approval"]))
             and _matches(report["approval"], noun="cup", hand="right"), "host_or_transfer_incomplete")
    handoff = report["handoff"]
    _require(_matches(_load(root, "exit.json"), returncode=0, pid=handoff["pid"], log_id=handoff["log_id"],
                      keeper=station["keeper"])
             and _matches(release["absence"], status="absence_observed",
                          paths={k: v["path_device"] for k, v in station["locks"].items()}),
             "missing_bridge_exit_or_release")
    return trial, checkpoint, report, source


def _view(folder, report, expected, previous):
    cap, jpeg = _load(folder, "capture.json"), _read(folder, "color.jpg")
    _require((folder / "camera.json").is_file()
             and _matches(cap, run_id=report["run_id"], task_id=report["task_id"],
                          observation_call_id=expected["call_id"], sha256=expected["image_sha256"]),
             "different_outcome_view")
    depths = []
    validate_saved_capture(folder, cap, jpeg, on_depth=depths.append)
    if previous is not None:
        _require(dexhand_pair_advanced(previous["dexhand"], cap["dexhand"]), "reused_outcome_frame")
    if "depth_sha256" in expected:
        _require(_matches(expected, depth_sha256=cap["depth_sha256"], web_frame_id=cap["web_frame_id"]),
                 "different_outcome_depth")
    depth, = depths
    return dict(capture=cap, jpeg=jpeg, depth=depth)


def _change(before, after, row):
    x, y = row["x"], row["y"]
    patch = np.s_[y - 5:y + 6, x - 5:x + 6]
    valid = _valid(before[patch]) & _valid(after[patch])
    _require(valid.mean() > .85, "insufficient_outcome_depth")
    delta = float(np.median((after[patch] - before[patch])[valid]))
    _require(delta > .04, "missing_depth_change")
    return delta


def _images(root, trial, checkpoint, report, target):
    from .single_cup_host import check_sample
    host = _load(_directory(root, _load(root, "release-request.json")["host"]), "host.json")
    sample = host["cup_goal"]
    check_sample(sample)
    _require(_matches(host, run_id=report["run_id"], noun="cup", hand="right", method="side")
             and sample["side"] == target, "different_approved_target")
    previous, current = None, None
    for i, observation in enumerate(checkpoint["state"]["observations"][:2], 1):
        data = observation["data"]
        expected = dict(call_id=data["observation_call_id"], image_sha256=data["image_sha256"])
        view = _view(_directory(root, f"view{i}"), report, expected, previous)
        current = observe_table(view, previous=current)
        previous = view["capture"]
    _require(current and current["image_sha256"] == report["approval"]["image_sha256"],
             "different_approved_frame")
    views = []
    for i, expected in enumerate(report["observations"], 1):
        view = _view(_directory(trial, f"view{i}"), report, expected, previous)
        views.append(view)
        previous = view["capture"]
    first, middle, last = views
    before = observe_table(first, previous=current)
    held = locate_cup(middle, held=True)
    _require(_matches(held, decision="candidate", held=True), held["reason"])
    after = observe_table(last)
    _require(cup_slot(before) == "center" and cup_slot(after) == target, "different_observed_slots")
    b, a = before["bbox_xyxy"], after["bbox_xyxy"]
    _require(b[2] <= a[0] if target == "left" else a[2] <= b[0], "overlapping_outcome_regions")
    grasp, place = (_load(trial, name + ".json") for name in ("grasp", "place"))
    l, top, r, bottom = place["selection"]["bbox_xyxy"]
    _require(l <= (a[0]+a[2])/2 < r and top <= a[3] < bottom, "outside_selected_patch")
    if sample["source"] == SAMPLE:
        # Replay against pixels only. The original host review already
        # validates operator confirmation, timestamps, IDs and both replies.
        g = proposal(first, sample=sample, observed=current)
        p = proposal(middle, sample=sample, observed=current, grasp=g,
                     after_grasp=grasp["request"]["call_id"])
        for event, expected in ((grasp, g), (place, p)):
            item = event["live_click"]["agent_proposal"]
            _require(expected["decision"] == "candidate" and all(item[k] == expected[k] for k in (
                "profile", "action", "bbox_xyxy", "x", "y", "image_sha256", "depth_sha256",
                "sample_sha256", "observed_sha256")), "nonreproducible_agent_choice")
    first_z, last_z = _arrays(first)[1], _arrays(last)[1]
    return dict(before=before, held=held, after=after, sample_sha256=sample["image_sha256"],
                historical_source=sample["source"],
                source_cleared_delta_m=_change(first_z, last_z, before),
                target_filled_delta_m=_change(last_z, first_z, after))


def review_outcome(folder, *, target="left"):
    """Compare the requested participant side with retained same-window views."""
    limits = dict(_CLOSED, independent_witness_verified=False, continuous_hold_verified=False,
                  station_exclusion_verified=False, retry_allowed=False)
    try:
        _require(target in ("left", "right"), "invalid_participant_target")
        root = Path(folder).absolute()
        _require(root.is_dir() and root.resolve() == root, "invalid_station_directory")
        trial, checkpoint, report, source = _records(root)
        images = _images(root, trial, checkpoint, report, target)
        return dict(limits, decision="consistent", reason="same_window_rgbd_and_receipts",
                    parent=report["parent"], transfer=trial.name, host_source=source,
                    receiver_guard=report["receiver_guard"], control_returned=True,
                    native_reply_sha256=[r["reply_sha256"] for r in report["receipts"]],
                    target=target, **images)
    except ImportError:
        return dict(limits, decision="pause", reason="topagent_unavailable")
    except _INVALID + (RuntimeError,) as exc:
        return dict(limits, **_pause(exc))
