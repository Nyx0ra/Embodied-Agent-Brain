"""Synthetic bounds and independent pre-action observations for task 05."""
from copy import deepcopy
import json
from math import inf, nan, pi, sin

import pytest

from scene_memory.desk_placement import _configured, _measures
from scene_memory.v6_placement_config import build_placement_config


@pytest.fixture
def inputs():
    return dict(
        anchor=dict(task_id="stage", call_id="stage.001", subgoal_id="shelf", scene_version=0,
                    after_call=None, frame_id="img-1", usable=True,
                    facts=dict(original_id="cup-w", white_bound=True)),
        white=dict(task_id="stage", frame_ref="img-1", id="cup-w", color="white", confirmed=True,
                   frame_id="plane", calibration_id="cal-1", unit="m", angle_unit="rad",
                   xy_m=[.3, .4], yaw_rad=3 * pi / 4, xy_error_m=.002, yaw_error_rad=.01),
        calibration=dict(calibration_id="cal-1", source_frame_id="plane", frame_id="desk",
                         direction="source_to_desk", unit="m", angle_unit="rad",
                         translation_m=[.75, -.1], yaw_rad=pi / 2,
                         translation_error_m=.001, yaw_error_rad=.01),
        target=dict(frame_id="desk", unit="m", angle_unit="rad", zone_bounds_m=[-.12, -.10, .12, .14],
                    blue_radius_m=.04, grasp_clearance_m=.06, orientation_required=True,
                    target_yaw_rad=0., target_yaw_tolerance_rad=.2, white_translation_tolerance_m=.015,
                    white_yaw_tolerance_rad=.15))


def test_transform_and_uncertainty_budget(inputs):
    original = deepcopy(inputs)
    result = build_placement_config(**inputs)
    assert result["status"] == "ready" and not result["missing"] and not result["conflicts"]
    policy = result["placement_policy"]
    assert _configured(policy, "img-1", "cup-w")
    w = policy["white_start"]
    assert w["xy_m"] == pytest.approx([.35, .2])
    assert w["yaw_rad"] == pytest.approx(-3 * pi / 4)
    assert w["xy_error_m"] == pytest.approx(.003 + sin(.005))
    assert w["yaw_error_rad"] == pytest.approx(.02)
    assert result["diagnostics"]["remaining_translation_m"] == pytest.approx(.012 - sin(.005))
    assert result["diagnostics"]["remaining_yaw_rad"] == pytest.approx(.13)
    assert result["diagnostics"]["blue_center_bounds_m"] == pytest.approx([-.08, -.06, .08, .10])
    assert inputs == original
    inputs["target"]["zone_bounds_m"][0] = 42
    assert policy["zone_bounds_m"][0] == -.12
    json.dumps(result, allow_nan=False)


def test_initial_plus_terminal_uncertainty_reaches_actual_measurement_gate(inputs):
    policy = build_placement_config(**inputs)["placement_policy"]
    white = dict(policy["white_start"], confirmed=True, color="white", xy_error_m=.002)
    blue = dict(id="cup-b", confirmed=True, color="blue")
    view = dict(cups=[blue, white])
    for x, expected in ((.35, True), (.36, None), (.38, False)):
        white["xy_m"] = [x, .2]
        assert _measures(policy, view, "cup-b", "cup-w")["white_position"] is expected


@pytest.mark.parametrize("source,change", [
    ("anchor", dict(call_id="another.001")), ("anchor", dict(call_id="stage.000")),
    ("anchor", dict(scene_version=False)), ("anchor", dict(subgoal_id="stage")),
    ("anchor", dict(usable=False)), ("anchor", dict(after_call="stage.003")),
    ("anchor", dict(facts=dict(original_id="cup-w", white_bound=1))),
    ("white", dict(task_id="another")), ("white", dict(id="another")),
    ("white", dict(frame_ref="img-2")), ("white", dict(frame_id="camera")),
    ("white", dict(confirmed=1)), ("white", dict(color="blue")), ("white", dict(occluded=True)),
    ("white", dict(calibration_id="cal-2")), ("white", dict(unit="mm")),
    ("white", dict(angle_unit="deg")), ("white", dict(yaw_rad=inf)),
    ("white", dict(yaw_error_rad=-.1)), ("white", dict(xy_error_m=nan)),
    ("white", dict(xy_m=[False, .3])), ("white", dict(xy_m=[.3, .4, .5])),
    ("calibration", dict(direction="desk_to_source")), ("calibration", dict(translation_m=[1, inf])),
    ("calibration", dict(translation_error_m=True)), ("calibration", dict(yaw_error_rad=pi+.01)),
    ("target", dict(frame_id="other")), ("target", dict(blue_radius_m=0)),
    ("target", dict(grasp_clearance_m=-.1)), ("target", dict(orientation_required=0)),
    ("target", dict(white_start={})), ("target", dict(zone_bounds_m=[0., 1., 2., 0.])),
    ("target", dict(zone_bounds_m=[0., 0., .07, .1])), ("target", dict(white_yaw_tolerance_rad=4)),
    ("target", dict(target_yaw_rad=10**500)), ("target", dict(white_translation_tolerance_m=False)),
])
def test_conflicting_inputs_never_emit_a_policy(inputs, source, change):
    inputs[source].update(change)
    result = build_placement_config(**inputs)
    assert result["status"] == "conflict" and result["conflicts"]
    assert result["placement_policy"] is None
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("source,key", [
    ("anchor", "after_call"), ("anchor", "frame_id"), ("anchor", "facts"), ("white", "xy_error_m"),
    ("white", "id"), ("white", "unit"), ("white", "frame_ref"), ("calibration", "calibration_id"),
    ("calibration", "yaw_error_rad"), ("target", "orientation_required"), ("target", "angle_unit"),
    ("target", "target_yaw_tolerance_rad"), ("target", "white_translation_tolerance_m"),
])
def test_missing_measurement_or_configuration_is_unknown(inputs, source, key):
    del inputs[source][key]
    result = build_placement_config(**inputs)
    assert result["status"] == "unknown" and f"{source}.{key}" in result["missing"]
    assert result["placement_policy"] is None


def test_missing_does_not_hide_conflicting_identity(inputs):
    inputs["white"]["id"] = "other"
    inputs["target"] = None
    result = build_placement_config(**inputs)
    assert result["status"] == "conflict"
    assert "white.id" in result["conflicts"] and "target" in result["missing"]


def test_reused_image_id_different_run(inputs):
    inputs["anchor"]["run_id"] = "first"
    assert build_placement_config(**inputs)["status"] == "unknown"
    inputs["white"]["run_id"] = "second"
    assert build_placement_config(**inputs)["status"] == "conflict"
    inputs["white"]["run_id"] = "first"
    assert build_placement_config(**inputs)["diagnostics"]["run_id"] == "first"


def test_identity_transform_is_explicit(inputs):
    inputs["white"]["frame_id"] = inputs["calibration"]["source_frame_id"] = "desk"
    assert build_placement_config(**inputs)["status"] == "conflict"
    inputs["calibration"].update(translation_m=[0, 0], yaw_rad=0.)
    result = build_placement_config(**inputs)
    assert result["placement_policy"]["white_start"]["xy_m"] == inputs["white"]["xy_m"]


def test_axisymmetric_direction_exemption_requires_evidence(inputs):
    target = inputs["target"]
    target.update(orientation_required=False, axisymmetric=True)
    assert build_placement_config(**inputs)["status"] == "conflict"
    del target["target_yaw_rad"], target["target_yaw_tolerance_rad"]
    assert build_placement_config(**inputs)["status"] == "ready"
    del target["axisymmetric"]
    assert build_placement_config(**inputs)["status"] == "unknown"


def test_initial_error_alone_exhausts_tolerance(inputs):
    inputs["calibration"].update(translation_error_m=.05, yaw_error_rad=.4)
    result = build_placement_config(**inputs)
    assert result["status"] == "unknown" and result["placement_policy"] is None
    assert set(result["missing"]) == {"tighter_initial_xy_bound", "tighter_initial_yaw_bound"}
    assert result["diagnostics"]["remaining_translation_m"] < 0
    assert result["diagnostics"]["remaining_yaw_rad"] < 0


@pytest.mark.parametrize("field", ["coordinates", "errors"])
def test_overflow_rejected_without_emitting_nonfinite_diagnostics(inputs, field):
    if field == "coordinates":
        inputs["white"].update(xy_m=[1.7e308, 1.7e308])
    else:
        inputs["white"]["xy_error_m"] = inputs["calibration"]["translation_error_m"] = 10**308
    result = build_placement_config(**inputs)
    assert result["status"] == "conflict"
    json.dumps(result, allow_nan=False)


def test_exchange_accepts_generated_policy_and_binds_original_image(inputs):
    pytest.importorskip("sgtp.v6.long_task.host")
    from scene_memory.v6_exchange import V6Exchange
    from scene_memory.v6_joint import EvidenceTaskRun
    from scene_memory.v6_log import GOALS
    from scene_memory.v6_stage_guard import check

    policy = build_placement_config(**inputs)["placement_policy"]
    plan = dict(task_id="stage", execution_authorized=False, contract=dict(profile="d3-619-rehearsal-v1"),
                nodes=[dict(key=k, skills=list(v), depends_on=None) for k, v in GOALS["05"].items()])
    port = V6Exchange(EvidenceTaskRun(plan, "stage", placement_policy=policy))
    assert port.next()["request"]["subgoal_id"] == "shelf"
    state = dict(guard_config=dict(placement_policy=policy), actions_verified=["stage.002"], log=[
        dict(event="observation", subgoal="shelf", scene_version=0, frame_id="another-frame", after_call=None,
             observed=inputs["anchor"]["facts"]),
        dict(event="request", subgoal="shelf", input_frame="another-frame",
             request=dict(kind="skill_preview", skill="shelve_bowl", call_id="stage.002",
                          scene_version=0, after_call=None))])
    assert check("stage", "observe", state, {}) == (False, "wrong_white_cup_reference")


def test_dynamic_reference_is_atomic_and_survives_resume(inputs):
    pytest.importorskip("sgtp.v6.long_task.host")
    from scene_memory.v6_exchange import PROTOCOL, V6Exchange
    from scene_memory.v6_joint import EvidenceTaskRun
    from scene_memory.v6_log import GOALS

    plan = dict(task_id="stage", execution_authorized=False, contract=dict(profile="d3-619-rehearsal-v1"),
                nodes=[dict(key=k, skills=list(v), depends_on=None) for k, v in GOALS["05"].items()])
    port = V6Exchange(EvidenceTaskRun(plan, "stage"))
    assert port.next()["request"]["subgoal_id"] == "shelf"
    anchor = inputs.pop("anchor")
    anchor.update(frame_seq=1, session="synthetic")
    anchor["facts"].update(bowl_bound=True, shelf_free=True)
    message = dict(protocol=PROTOCOL, run_id=port.run_id, reply=anchor)
    before = port.checkpoint()["sha256"]
    for run in ("foreign", None):
        inputs["white"]["run_id"] = run
        with pytest.raises(ValueError, match="initial reference"):
            port.accept(message, initial_reference=inputs)
        assert port.checkpoint()["sha256"] == before
    inputs["white"]["run_id"] = port.run_id
    anchor["facts"]["shelf_free"] = False
    with pytest.raises(ValueError, match="fresh unbound"):
        port.accept(message, initial_reference=inputs)
    assert port.checkpoint()["sha256"] == before
    anchor["facts"]["shelf_free"] = True
    port.accept(message, initial_reference=inputs)
    checkpoint = json.loads(json.dumps(port.checkpoint()))
    resumed = V6Exchange.resume(plan, checkpoint, run_id=port.run_id, latest_sha256=checkpoint["sha256"])
    config = resumed.run.state["guard_config"]
    assert config["placement_policy"]["white_start"]["frame_ref"] == "img-1"
    assert config["placement_diagnostics"]["remaining_yaw_rad"] == pytest.approx(.13)
    assert resumed.next()["request"]["skill"] == "shelve_bowl"
