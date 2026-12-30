"""Test-only UI double accepts both generated pixels, with an in-memory client and receiver."""
import json
from copy import deepcopy

import pytest

from scene_memory import fixed_trial as fx
from scene_memory.single_cup import review_opening
from scene_memory.single_cup_host import review_in_host
from test_single_cup_vision import pixel_case
from test_dexhand_camera import _wire
from scene_memory.single_cup_handoff import review_handoff
from scene_memory.single_cup_transfer import propose_child, review_finish
from scene_memory.v6_log import digest
from single_cup_handoff_cases import _shift, handoff_case
import test_fixed_station as station_cases
from test_fixed_station import CLOCK, client, fake, installed as base_install, recorder, snapshot, station, transfer_case
from test_stock_guarded_engine import engine, system
from test_fixed_observation import _BASE
from test_posnav_phases import field20 as base_arrival, linked, trial as base_trial
from test_single_cup import fixed_packets, opening


@pytest.fixture
def trial(base_trial):
    # Set the controlled clock before the log, motion and controller links are generated.
    for row in (base_trial["capture"], base_trial["inventory"], base_trial["handoff"],
                *base_trial["handoff"]["control_events"].values(), *base_trial["handoff"]["stop_events"].values()):
        row["clock_id"] = CLOCK
    return base_trial


@pytest.fixture
def field20(base_arrival):
    _shift(base_arrival, _BASE)
    return base_arrival


@pytest.fixture
def installed(base_install, advice, monkeypatch):
    root, ports, sensor = base_install
    ports["noun"] = "cup"
    ports["inventory_for_frame"] = lambda jpeg, data: dict(
        data, robot_station="table", held=None, inventory_scope="semantic_2d_only",
        objects={"local-cup": dict(noun="cup")})
    # Use the same A photograph for the two workflows, before any approval.
    start = station_cases.open_fixed_run

    def open_station(*args, **kwargs):
        if "cup_goal" in kwargs:
            kwargs["cup_goal"]["image_sha256"] = advice["memory"]["image_sha256"]
        return start(*args, **kwargs)

    monkeypatch.setattr(station_cases, "open_fixed_run", open_station)
    return root, ports, sensor


@pytest.fixture
def advice(opening):
    opening["arrival"]["backend_exit"]["at_ns"] += _BASE
    for row in opening["sample"].values():
        row["exposure_ns"] += _BASE
    result = review_opening(**opening)
    assert result["status"] == "review_fixed_transfer", result.get("reason")
    return result


def test_original_side_choice_is_required_before_projecting_a_request(advice):
    link, packet = fixed_packets(advice)
    original = packet("grasp")
    for method in (None, "other"):
        row = propose_child(advice, link=dict(link, method=method), packet=original)
        assert row["status"] == "paused" and row["reason"] == "unknown_cup_grasp_method"
    side = propose_child(advice, link=dict(link, method="side"), packet=original)
    assert side["request"]["method"] == "side"
    assert not side["sent"] and not side["execution_authorized"]
    assert propose_child(advice, link=link, packet=original)["request"]["method"] == "auto"


def _automatic_fixture(station, monkeypatch, opening, link):
    # Injection is confined to this fake operator. No production click, grant or send path is installed.
    trial = station.run.adapter.trial
    sensor = station.sensor
    inputs = dict(opening=opening, link=link)
    history = [review_in_host(dict(opening=dict(opening, arrival=None)))]
    assert history[0]["report"]["status"] == "planned"
    regions = {}
    for i, action in enumerate(("grasp", "place")):
        case = pixel_case(action)
        regions[action] = case["region"]
        header = json.loads(sensor.responses[2*i+1].split(b"\n", 1)[0])
        rgb, depth = case["view"]["jpeg"], case["view"]["depth"]
        sensor.responses[2*i+1] = _wire(dict(header, jpg=len(rgb), png=len(depth)), rgb, depth)

    observe = trial.observe

    def observe_and_accept(observation_call_id):
        view = observe(observation_call_id)
        action = trial.stage
        if action not in regions:
            return view
        cap = view["capture"]
        region = dict(regions[action], instance_id=link["instance_id"], table_ref=link["table_ref"],
                      observation_sha256=link["observation_sha256"], identity_verified=True,
                      identity_review_ref="controlled-local-"+action, direction_verified=True,
                      web_frame_id=cap["web_frame_id"])
        if action == "grasp":
            region.update(slot_id="center")
        else:
            del region["slot_id"], region["bbox_xyxy"]
            region.update(slot_centers_px=[[340,220],[400,220],[460,220]], registration_ref="close-up",
                          center_error_px=2.)
            first = history[-1]["report"]["proposals"][0]
            receipt, = trial.receipts
            assert receipt["native_completed"] and receipt["call_id"] == first["request"]["call_id"]
            inputs["held"] = dict(call_id=receipt["call_id"], parent=link["parent"], completed=True,
                holding_arms=True, hand="right", frame=first["frame"], instance_id="cup-b",
                lifted=True, independent_of_executor=True, pending=False, review_ref="controlled-held",
                request_sha256=first["request_sha256"])
        inputs[action] = dict(view=view, region=region, action=action, now_s=sensor.clock)
        history.append(review_in_host(inputs, checkpoint=history[-1]["checkpoint"]))
        row = history[-1]["report"]
        assert row["status"] == ("grasp_preview" if action == "grasp" else "pair_preview"), row.get("reason")
        pixel = row["proposals"][-1]["pixel"]
        trial.camera.click.update({k: pixel[k] for k in ("x", "y", "bbox_xyxy")})
        return view

    monkeypatch.setattr(trial, "observe", observe_and_accept)
    return inputs, history


@pytest.mark.parametrize("station", ["standby", "side_left"], indirect=True)
def test_review_controlled_station_handback_and_reject_mixed_records(
        field20, opening, advice, station, client, monkeypatch, record_property, request):
    returned = handoff_case(field20, offset_ns=100)["returned"]
    link = returned["link"]
    link.update(station.run.adapter.current_approval(), at_ns=fx.time_ns(),
                table_ref=advice["target_table_ref"], **{k: advice[k] for k in (
                    "observation_sha256", "plan_sha256", "instance_id", "destination")})
    assert link["image_sha256"] != link["arrival_image_sha256"]
    # Read the pre-existing host choice before either selection. Old links
    # omitted the method and must continue to project the auto request.
    config = fx._load(station.run.folder, "host.json")
    if config["method"] == "side":
        request.getfixturevalue("engine")
        link["method"] = config["method"]

    # The in-memory keeper fixture omits the native release timestamp.
    # Supply its own clock at first write, before the release is persisted.
    mark = station_cases._mark

    def timestamp(folder, name, data):
        if name == "released.json":
            data["recorded_ns"] = fx.time_ns()
        mark(folder, name, data)

    monkeypatch.setattr(station_cases, "_mark", timestamp)
    inputs, history = _automatic_fixture(station, monkeypatch, opening, link)
    report = station_cases._exercise(station, client, monkeypatch)
    assert station.calls == ["grasp", "place", "durable_release"]
    root = station.window.folder
    released = fx._load(root, "released.json")
    mark(root, "closed.json", dict(status="closed", window=root.name, release_sha256=digest(released)))
    window = station_cases.window.inspect_latest(root.parent)
    assert window["status"] == "closed" and window["parent"] == link["parent"]
    returned.update(window=window, released=released, closed=fx._load(root, "closed.json"))
    returned["site"].update(window=root.name, parent=window["parent"], at_ns=fx.time_ns()+1,
                            lease_owner=station.run.adapter.lease.owner)
    plan, arrival = opening["plan"], opening["arrival"]
    returned_review = review_handoff(plan, **arrival, returned=returned)
    assert returned_review["status"] == "ready_for_navigation", returned_review.get("reason")
    projections = history[-1]["report"]["proposals"]
    assert projections[0]["request"]["method"] == config["method"]
    assert "method" not in projections[1]["request"]
    assert [c["request"] for c in report["children"]] == [p["request"] for p in projections]
    # Separate controlled endpoint witness, never inferred from the click or command.
    data = deepcopy(arrival["inventory"])
    current = dict(exposure_ns=fx.time_ns()+2, observation_call_id="after-return", image_sha256="e"*64)
    data.update(current, frame_id=90, frames=[90], evidence_ref="coral:camera:cam:90",
                after_call_id=advice["operation_call_id"], observation_id="obs90", scene_version=4,
                device_timestamp_ms=4200.)
    data["relation_evidence"].update({k: data[k] for k in ("evidence_ref", "image_sha256", "observation_call_id")})
    data["objects"]["cup"]["bbox_xyxy"] = [190, 200, 250, 280]
    layout = dict(opening["layout"], **current, review_ref="destination-check", center_clear=True,
                  hand_empty=True, withdrawn=True, reference_unchanged=True, reference_review_ref="source-check",
                  reference_sha256=advice["memory"]["reference_sha256"], empty_slots=["center", "right"])
    params = dict(plan=plan, candidate=opening["candidate"], final=dict(inventory=data, layout=layout),
                  arrival=arrival, returned=returned, folder=station.run.adapter.trial.folder, proposals=projections)
    good = review_finish(advice, **params)
    result = review_in_host(dict(inputs, final=params["final"], returned=returned, folder=params["folder"]),
                            checkpoint=history[-1]["checkpoint"])
    assert result["report"]["status"] == "consistent_offline", result["report"].get("effect")
    record_property("single_cup_finish_side" if "method" in link else "single_cup_finish", json.dumps(dict(
        source="controlled_rgbd_operator_and_in_memory_receiver", sent=False, physical_result_verified=False,
        sequence=[h["report"]["status"] for h in [*history, result]],
        pixels=[[p["pixel"]["x"], p["pixel"]["y"]] for p in projections])))
    assert good["status"] == "consistent_offline" and good["moved"], good
    assert not good["physical_result_verified"] and not good["sent"]
    # Even a consistent replay of both points cannot exchange the close-up
    # approved by the host for the earlier arrival image.
    foreign = dict(link, image_sha256=link["arrival_image_sha256"])
    mixed = dict(params, returned=dict(returned, link=foreign),
                 proposals=[dict(p, link_sha256=digest(foreign)) for p in projections])
    assert review_finish(advice, **mixed)["reason"] == "different_approved_transfer"
    wrong = deepcopy(projections)
    wrong[1]["request"]["x"] += 1
    wrong[1]["request_sha256"] = digest(wrong[1]["request"])
    assert review_finish(advice, **dict(params, proposals=wrong))["reason"] == "different_submitted_child"
    unsafe = dict(params, final=dict(inventory=data, layout=dict(layout, withdrawn=False)))
    assert review_finish(advice, **unsafe)["reason"] == "two_table_effect_unconfirmed"
    pending = dict(params, returned=dict(returned, site=dict(returned["site"], pending=True)))
    assert review_finish(advice, **pending)["reason"] == "original_handback_required"
    if config["method"] == "side":
        _check_side_return(params, advice, report, station)


def _check_side_return(params, advice, report, station):
    folder = params["folder"]
    # Even re-hashing both projections cannot substitute an auto link for side.
    missing = params["returned"]["link"].copy()
    del missing["method"]
    changed = dict(params, returned=dict(params["returned"], link=missing),
                   proposals=[dict(p, link_sha256=digest(missing)) for p in params["proposals"]])
    assert review_finish(advice, **changed)["reason"] == "different_cup_grasp_method"
    assert report["status"] == "needs_independent_review" and not report["physical_result_verified"]
    template = report["review_template"]
    capture = fx._load(folder / "view3", "capture.json")
    assert capture["after_call_id"] == template["place_call_id"]
    assert template["image_sha256"][2] == capture["sha256"]
    visual = dict(template, review_ref="controlled-independent-witness", reviewer="witness",
                  checks=dict.fromkeys(template["checks"], True), recorded_ns=fx.time_ns())
    reviewed = fx.review_fixed_trial(folder, review=visual)
    assert reviewed["status"] == "manual_consistent" and not reviewed["physical_result_verified"]
    self_review = fx.review_fixed_trial(folder, review=dict(visual, reviewer=report["operator"]))
    assert self_review["reason"] == "independent_reviewer_required"
    # A missing original cannot be replaced by a detached photo or the two
    # successful replies, even with an otherwise valid independent record.
    (folder / "view3").rename(folder / "supplement")
    incomplete = fx.review_fixed_trial(folder, review=visual)
    assert incomplete["reason"] == "missing_view3" and not incomplete["physical_result_verified"]
    assert review_finish(advice, **params)["status"] == "paused"
    assert station.calls == ["grasp", "place", "durable_release"]
