"""Predeclared synthetic observations for the public 619 rehearsal (02/03)."""
from copy import deepcopy


def tables(task_id, *, matching=False):
    # The A/B archive uses blue on the left, viewed facing the screen.
    ready = 2 if matching else 11
    long = {"blue": "L-B", "white": "L-W"}
    common = dict(demo_ids={"blue": "D-B", "white": "D-W"}, viewpoint_id="screen-facing")
    steps = {ready - 1: dict(common, long_ids=long), ready: dict(common, long_ids=long)}
    if not matching:
        for index, moved in ((1, "D-W"), (4, "D-B"), (7, "D-W")):
            steps[index] = dict(common, long_ids=long)
            steps[index + 2] = dict(common, long_ids=long, reference_slots=["blue", None, "white"],
                                    moved_object_ids=[moved], independent_of_executor=True)
    for offset, remaining in ((1, long), (4, {"white": "L-W"}), (7, {})):
        steps[ready + offset] = dict(common, long_ids=remaining, demo_unchanged=True,
                                    independent_of_executor=True, demo_unchanged_since=f"{task_id}.{ready:03}")
    for offset, moved in ((3, "L-B"), (6, "L-W")):
        steps[ready + offset] = dict(common, long_ids=steps[ready + offset + 1]["long_ids"],
                                     demo_slots=["blue", None, "white"], moved_object_ids=[moved],
                                     independent_of_executor=True)
    return {n: deepcopy(data) for n, data in steps.items()}


def after_wait(task_id, branch):
    extra = tables(task_id)
    for offset, cups in ((12, ["blue", "white"]), (15, ["white"]), (18, [])):
        current = dict(extra[offset], demo_ready=True, old_in_use=branch == "still_busy", old_cups=cups,
                       storage_free=True, demo_slots=["blue", None, "white"], sign_in_ready=not cups)
        if branch == "changed_while_waiting":
            current["demo_unchanged"] = False
        yield "observe", current
        if branch != "cleared" or not cups:
            return
        yield "store_old_cup", dict(status="completed", stopped=True, returned=True)
        yield "verify_effect", dict(extra[offset + 2], stored_cup=cups[0], old_cups=cups[1:], demo_ready=True)


def cleanup(*, closed=False):
    shift = 3 if closed else 0
    ids = dict(carton_id="c", box_id="b", bin_id="bin")
    return {
        4 + shift: dict(bowl_stable=True, hands_clear=True),
        7 + shift: dict(ids, stance_stable=True, pedal_reachable=True, turn_clear=True),
        9 + shift: dict(ids, phases=["grasped", "turned", "pedal_down", "lid_open", "carton_released",
                                     "pedal_up", "lid_closed", "balanced"],
                        carton_intact=True, pedal_released=True, stance_stable=True),
        10 + shift: dict(box_id="b", bin_id="bin", mat_id="m", zone_id="z", equipment_ids=["e1", "e2"],
                         contents_visible=True, mat_fits=True, pedal_outside_landing=True),
        12 + shift: dict(box_id="b", mat_id="m", held_with_both_hands=True, stable_before_release=True),
    }


def desk_return(*, closed=False):
    return dict(box_id="b", mat_id="m", zone_id="z", previously_occluded_by="b",
                workspace_clear=True, all_other_unchanged=True,
                equipment_reference="sim-009" if closed else "sim-007",
                equipment_unchanged={"e1": True, "e2": True}, returned_and_settled=True,
                zone_visible=True, desk_clear=True, box_on_mat=True, bowl_retained=True, drawer_open=False)


def variants(task, task_id, scenario):
    """Yield extra input fields, a continuation if needed, and the test oracle separately."""
    if task == "02":
        if scenario in ("middle_busy", "ambiguous_tables"):
            return
        data = tables(task_id, matching=scenario == "matching")
        if scenario == "in_use":
            for mode in ("cleared", "still_busy", "changed_while_waiting"):
                yield mode, data, mode, "simulation_complete" if mode == "cleared" else "paused"
            return
        if scenario == "not_ready":
            yield "not_ready", data, None, "paused"
            return
        yield "supplemented", data, None, "simulation_complete"
        if scenario == "matching":
            altered = deepcopy(data)
            altered[2]["demo_ids"]["blue"] = "L-B"
            yield "shared_instance", altered, None, "paused"
            return
        for name, call, patch, outcome in (
                ("wrong_cup", 3, dict(moved_object_ids=["D-B"]), "paused"),
                ("viewpoint_changed", 4, dict(viewpoint_id="other"), "paused"),
                ("replacement", 7, dict(demo_ids={"white": "new", "blue": "D-B"}), "paused"),
                ("untracked_motion", 14, dict(independent_of_executor=None), "verify_effect"),
                ("missing_history", 18, dict(demo_unchanged=None), "observe"),
                ("demo_changed", 18, dict(demo_unchanged=False), "paused")):
            altered = deepcopy(data)
            altered[call].update(patch)
            yield name, altered, None, outcome
    if task == "03":
        data = cleanup(closed=scenario == "closed")
        if scenario not in ("closed", "nominal"):
            # Never add a positive process claim to an already contradicted lid observation.
            yield scenario, {k: v for k, v in data.items() if k < 9 or scenario != "lid_open"}, None, "paused"
            return
        yield "returned", data, "returned", "simulation_complete"
        if scenario == "closed":
            return
        yield "await_return", data, None, "observe"
        yield "equipment_moved", data, "equipment_moved", "paused"
        yield "occluded", data, "occluded", "observe"
        yield "reinspect", data, "reinspect", "simulation_complete"
        for name, call, patch, outcome in (
                ("hands_not_clear", 4, dict(hands_clear=False), "paused"),
                ("pedal_unknown", 9, dict(phases=None), "verify_effect"),
                ("unstable", 9, dict(stance_stable=False), "paused"),
                ("pedal_in_landing", 10, dict(pedal_outside_landing=False), "paused"),
                ("one_hand", 12, dict(held_with_both_hands=False), "paused")):
            altered = deepcopy(data)
            altered[call].update(patch)
            yield name, altered, None, outcome
        bad = deepcopy(data)
        phases = bad[9]["phases"]
        phases[3], phases[4] = phases[4], phases[3]
        yield "release_before_open", bad, None, "paused"
