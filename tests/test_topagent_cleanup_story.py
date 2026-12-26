import pytest

from scene_memory.meeting_cleanup import _PEDAL_PHASES
from scene_memory.topagent_cleanup_story import review_cleanup
from test_topagent_desk_story import NS, _action, _row, box_rows


_ID = dict(desk_id="brown-desk-instance", drawer_id="drawer-instance", cabinet_id="cabinet-instance",
           bin_id="right-pedal-bin-instance", mat_id="mat-instance", zone_id="former-box-footprint",
           bowl_id="bowl-instance", carton_id="small-white-carton-instance", box_id="empty-box-instance")


def _nav(row, old_station, *, desk=None):
    at = row["data"]["exposure_ns"]
    n = row["seq"]
    row["navigation"] = dict(station_id=row["station_id"], from_station=old_station, desk_id=desk,
                             navigation_call_id=f"nav-{n}", clock_id="common-clock", arrived_ns=at - NS * 2,
                             standstill_ns=at - NS, run_id="run", task_id="task", map_version="map-A",
                             arrival_ref=f"nav-arrival-{n}", stop_ref=f"nav-stop-{n}")


def _finish(row):
    data = row["data"]
    data.update(source_kind="coral", synthetic=False, device_timestamp_ms=float(row["seq"]))
    row["facts"].update(method="independent_observation", source_ref=f"cleanup-review-{row['seq']}")
    if row["action"]:
        row["action"]["control"]["control_returned"] = True
    return row


def _fixture(row, name, noun=None):
    oid = f"{name}-local-{row['seq']}"
    row["data"]["objects"][oid] = dict(id=oid, noun=noun or name)
    return oid


def _proof(uid, local, **fields):
    return dict(id=uid, object_id=local, identity_method="physical_marker", identity_ref=f"marker-{uid}", **fields)


def _drawer_fact(row, *, opened, inside=False, retained=False):
    ids = {key: _ID[key] for key in ("drawer_id", "cabinet_id", "bowl_id")}
    scope = dict(ids, source_ref=f"drawer-review-{row['seq']}", drawer_open=opened,
                 bowl_inside=inside, bowl_stable=inside, space_for_bowl=opened, hands_clear=True,
                 drawer_object_id=_fixture(row, "drawer"), cabinet_object_id=_fixture(row, "cabinet"))
    if opened:
        scope["bowl_object_id"] = _fixture(row, "bowl")
    if retained:
        scope.update(bowl_retained=True, retention_ref=f"retained-bowl-review-{row['seq']}")
    row["facts"]["drawer"] = scope
    return scope


def _discard_fact(row, before=None):
    scope = {key: _ID[key] for key in ("carton_id", "bin_id", "box_id")}
    facts = dict(scope, source_ref=f"pedal-review-{row['seq']}", box_on_table=True, right_pedal_bin=True,
                 stance_stable=True, large_box_distinct=True, pedal_reachable=True, turn_clear=True,
                 carton_unique=True, bin_available=True, bin_object_id=_fixture(row, "bin"),
                 box_object_id=_fixture(row, "box"))
    if before is None:
        facts["carton_object_id"] = _fixture(row, "carton")
    else:
        action = row["action"]
        event_scope = dict(scope, before=before["observation_id"], after=row["observation_id"],
                           run_id="run", task_id="task", clock_id="common-clock", action_id=action["call_id"],
                           method="independent_observation")
        at = row["data"]["exposure_ns"]
        offsets = [75, 70, 65, 60, 55, 50, 26, 6]
        events = [dict(event_scope, kind=phase, source_ref=f"pedal-event-{phase}",
                       interval_ns=[at - offset * (NS // 10), at - (offset - 1) * (NS // 10)])
                  for phase, offset in zip(_PEDAL_PHASES, offsets)]
        facts.update(events=events, carton_in_bin=True, carton_intact=True, lid_closed=True,
                     pedal_released=True, large_box_kept=True)
    row["facts"]["discard"] = facts
    return facts


def _binding(view, *keys):
    return {f"{key}_id": view[f"{key}_object_id"] for key in keys}


def _box_suffix(first_seq, reference):
    before, landing, returned = box_rows()
    rows = [before, landing, returned]
    delta = first_seq - before["seq"]
    delay = 10 * delta * NS
    for row in rows:
        seq = row["seq"] + delta
        row.update(seq=seq, observation_id=f"obs-{seq}")
        row["data"].update(frame_id=40 + seq, evidence_ref=f"coral:cam:session:{40 + seq}",
                           exposure_ns=seq * 10 * NS, scene_version=seq, observation_call_id=f"look-{seq}")
    for key in ("operation_start_ns", "execution_ended_ns", "control_release_ns", "standstill_ns"):
        landing["action"]["control"][key] += delay
    for event in landing["facts"]["box"]["events"]:
        event.update(before=before["observation_id"], after=landing["observation_id"],
                     interval_ns=[value + delay for value in event["interval_ns"]])
    _nav(before, "pedal")
    for key in ("arrived_ns", "standstill_ns"):
        landing["navigation"][key] += delay
    _nav(returned, "mat", desk=_ID["desk_id"])
    returned["facts"]["desk"].update({key: _ID[key] for key in ("bowl_id", "drawer_id", "mat_id")},
                                    drawer_open=False, zone_visible=True, desk_clear=True, box_on_mat=True,
                                    bowl_retained=True, retention_ref="box-return-bowl-retention")
    returned["facts"]["equipment"] = {"equipment-instance": dict(
        id="equipment-instance", object_id=_fixture(returned, "device"), method="independent_comparison",
        source_ref="equipment-return-review", before=reference["observation_id"], after=returned["observation_id"],
        run_id="run", task_id="task", action_id=landing["action"]["call_id"], unchanged=True)}
    return rows


def cleanup_rows(*, discard="discard_carton", drawer_closed=False):
    start = _row(1, "drawer_survey", {}, {})
    first = _drawer_fact(start, opened=not drawer_closed)
    # The bowl is still on the desk when the drawer starts closed.
    bowl = first.get("bowl_object_id") or _fixture(start, "bowl")
    start["facts"].update(layout=dict(_ID, desk_station="desk", bin_station="pedal"), inventory_visible=True,
                          zone_id=_ID["zone_id"], occluded_by=_ID["box_id"], inventory=[
        _proof(_ID["bowl_id"], bowl, kind="bowl"),
        _proof(_ID["carton_id"], _fixture(start, "carton"), kind="carton", size="small", color="white"),
        _proof(_ID["box_id"], _fixture(start, "box"), kind="box", size="large")],
        equipment=[_proof("equipment-instance", _fixture(start, "device"))])
    rows = [start]
    if drawer_closed:
        opening = _row(2, "drawer_opening", {}, {}, action=_action("open_drawer", _binding(first, "drawer", "cabinet"), 2))
        first = _drawer_fact(opening, opened=True)
        rows.append(opening)
    n = len(rows) + 1
    put = _row(n, "bowl_storage", {}, {}, action=_action("put_bowl", _binding(first, "bowl", "drawer"), n))
    stored = _drawer_fact(put, opened=True, inside=True)
    close = _row(n + 1, "drawer_closed", {}, {}, action=_action("close_drawer", _binding(stored, "drawer", "cabinet"), n + 1))
    _drawer_fact(close, opened=False, retained=True)
    observe_bin = _row(n + 2, "pedal_before", {}, {}, station="pedal")
    check = _discard_fact(observe_bin)
    _nav(observe_bin, "desk")
    args = _binding(check, "carton", "bin")
    if discard == "discard_right":
        args["object_id"] = args.pop("carton_id")
        objects = observe_bin["data"]["objects"]
        objects[args["bin_id"]]["noun"] = "trash bin"
        objects[args["object_id"]].update(on=_fixture(observe_bin, "table"), placement_status="direct")
        observe_bin["data"]["disposal"] = dict(carton_id=args["object_id"], bin_id=args["bin_id"],
                discardable=True, designation_ref="fixture-disposable-carton", side="right",
                foot_pedal=True, review_ref="fixture-visible-right-bin")
    disposed = _row(n + 3, "pedal_disposal", {}, {}, station="pedal",
                    action=_action(discard, args, n + 3))
    _discard_fact(disposed, observe_bin)
    rows.extend((put, close, observe_bin, disposed, *_box_suffix(n + 4, start)))
    return [_finish(row) for row in rows]


@pytest.mark.parametrize("discard", ["discard_carton", "discard_right"])
@pytest.mark.parametrize("closed", [False, True])
def test_cleanup_only_advances_after_each_effect(discard, closed):
    rows = cleanup_rows(discard=discard, drawer_closed=closed)
    start = review_cleanup(rows[:1])
    assert start["next_skill"] == ("open_drawer" if closed else "put_bowl")
    assert review_cleanup(rows[:-1])["reason"] == "inspect_desk"
    result = review_cleanup(rows)
    assert result["decision"] == "complete", result
    expected = ["put_bowl-call", "close_drawer-call", discard + "-call", "move_box-call"]
    assert result["confirmed"] == (["open_drawer-call"] + expected if closed else expected)


def test_drawer_stability_and_retention_are_separate_from_closed_position():
    rows = cleanup_rows()
    rows[1]["facts"]["drawer"]["bowl_stable"] = False
    result = review_cleanup(rows[:2])
    assert result["failure"] and not result["confirmed"]
    rows = cleanup_rows()
    rows[2]["facts"]["drawer"].pop("retention_ref")
    result = review_cleanup(rows[:3])
    assert result["decision"] == "observe" and result["confirmed"] == ["put_bowl-call"]


def test_human_opening_requires_attribution_and_credits_no_robot_action():
    rows = cleanup_rows(drawer_closed=True)
    rows[1]["action"] = None
    rows[1]["data"]["after_call_id"] = None
    assert review_cleanup(rows[:2])["reason"] == "drawer_open_provenance_required"
    rows[1]["facts"]["drawer"].update(assistance="manual_open", assistance_ref="operator-opening-review")
    result = review_cleanup(rows)
    assert result["decision"] == "complete" and result["drawer_origin"] == "human"
    assert result["confirmed"][0] == "put_bowl-call"


@pytest.mark.parametrize("phase", ["lid_open", "carton_released", "lid_closed", "balanced"])
def test_terminal_disposal_callback_cannot_substitute_for_pedal_phases(phase):
    rows = cleanup_rows()
    effect = rows[4]["facts"]["discard"]
    effect["events"] = [event for event in effect["events"] if event["kind"] != phase]
    rows[4]["action"]["verified"] = True
    result = review_cleanup(rows[:5])
    assert result["decision"] == "observe" and result["reason"] == "pedal_order_unknown"
    assert result["confirmed"] == ["put_bowl-call", "close_drawer-call"]


def test_wrong_carton_binding_and_reverse_pedal_order_pause():
    rows = cleanup_rows()
    rows[4]["action"]["args"]["carton_id"] = rows[3]["facts"]["discard"]["box_object_id"]
    assert review_cleanup(rows[:5])["reason"] == "cleanup_action_binding_conflict"
    rows = cleanup_rows()
    events = rows[4]["facts"]["discard"]["events"]
    events[3]["interval_ns"], events[4]["interval_ns"] = events[4]["interval_ns"], events[3]["interval_ns"]
    result = review_cleanup(rows[:5])
    assert result["reason"] == "pedal_order_conflict" and result["failure"]


def test_occupied_box_and_blocked_pedal_preserve_earlier_progress():
    rows = cleanup_rows()
    before = rows[-3]
    box_id = before["facts"]["box"]["box_object_id"]
    before["data"]["relation_review"]["boxes"][box_id] = "occupied"
    result = review_cleanup(rows[:-2])
    assert result["reason"] == "box_contents_occupied_or_conflicting" and len(result["confirmed"]) == 3
    rows = cleanup_rows()
    rows[-2]["facts"]["box"]["pedal_clear"] = False
    result = review_cleanup(rows[:-1])
    assert result["reason"] == "pedal_clear_conflict" and len(result["confirmed"]) == 3 and result["failure"]


def test_fresh_return_must_recheck_the_same_desk_and_reserved_equipment():
    rows = cleanup_rows()
    rows[-1]["navigation"]["desk_id"] = "other-desk"
    assert review_cleanup(rows)["reason"] == "same_desk_navigation_and_stop_required"
    rows = cleanup_rows()
    rows[-1]["facts"]["equipment"]["equipment-instance"]["unchanged"] = False
    result = review_cleanup(rows)
    assert result["reason"] == "equipment_moved" and len(result["confirmed"]) == 4


def test_new_desk_view_resolves_equipment_coverage_without_repeating_navigation():
    rows = cleanup_rows()
    partial = rows[-1]
    evidence = partial["facts"].pop("equipment")
    fresh = _finish(_row(partial["seq"] + 1, "desk_reinspection", {}, dict(desk=partial["facts"]["desk"].copy())))
    fresh["facts"]["equipment"] = {key: dict(item, after=fresh["observation_id"],
                                       object_id=_fixture(fresh, "device"), source_ref="fresh-device-comparison")
                                     for key, item in evidence.items()}
    assert review_cleanup(rows)["reason"] == "equipment_comparison_missing"
    result = review_cleanup([*rows, fresh])
    assert result["decision"] == "complete" and len(result["confirmed"]) == 4


def combined_rows():
    rows = cleanup_rows(discard="discard_right")
    before, put, close = rows[:3]
    action = put["action"]
    action["control"].update(close["action"]["control"], drawer_operation="store_and_close")
    close["action"] = action
    close["data"]["after_call_id"] = action["call_id"]
    scope = {k: _ID[k] for k in ("bowl_id", "cabinet_id", "drawer_id")}
    scope.update(run_id="run", task_id="task", clock_id="common-clock", action_id=action["call_id"],
                 before=before["observation_id"], after=close["observation_id"], method="independent_observation")
    close["facts"]["drawer"]["events"] = [
        dict(scope, kind="bowl_stable_inside", source_ref="side-1", interval_ns=[23*NS, 24*NS],
             drawer_open=True, bowl_inside=True, bowl_stable=True, released=True),
        dict(scope, kind="drawer_closed", source_ref="side-2", interval_ns=[25*NS, 26*NS], drawer_open=False)]
    return [before, close, *rows[3:]]


def test_one_original_storage_call_can_cover_two_independently_reviewed_effects():
    rows = combined_rows()
    report = review_cleanup(rows)
    assert report["decision"] == "complete"
    assert report["confirmed"] == ["put_bowl-call", "discard_right-call", "move_box-call"]
    assert report["drawer_effects"] == dict(bowl_stored="put_bowl-call", drawer_closed="put_bowl-call")
    assert review_cleanup(rows[:2])["reason"] == "inspect_bin"


@pytest.mark.parametrize("fault", ["absent", "late", "wrong_call", "wrong_bowl", "reused", "no_scope"])
def test_closed_front_does_not_prove_storage_or_authorize_a_second_closure(fault):
    rows = combined_rows()
    events = rows[1]["facts"]["drawer"]["events"]
    if fault == "absent":
        events.pop(0)
    elif fault == "late":
        events[0]["interval_ns"] = [26*NS, 27*NS]
    elif fault == "wrong_call":
        events[0]["action_id"] = "other"
    elif fault == "wrong_bowl":
        events[0]["bowl_id"] = "other"
    elif fault == "reused":
        events[0]["source_ref"] = events[1]["source_ref"]
    else:
        rows[1]["action"]["control"].pop("drawer_operation")
    report = review_cleanup(rows[:2])
    assert report["decision"] == "observe" and not report["confirmed"] and "next_skill" not in report


def test_same_local_label_cannot_override_a_conflicting_instance_or_held_object():
    rows = cleanup_rows(discard="discard_right")
    data = rows[3]["data"]
    obj = data["objects"][data["disposal"]["carton_id"]]
    obj["instance_id"] = _ID["box_id"]
    assert review_cleanup(rows[:4])["decision"] == "observe"
    obj.update(instance_id=_ID["carton_id"], held_by="other-person")
    assert "next_skill" not in review_cleanup(rows[:4])
    rows[1]["station_id"] = "other"
    assert review_cleanup(rows[:2])["reason"] == "cleanup_action_at_wrong_station"


def test_unchanged_equipment_requires_the_original_type_and_live_observation():
    rows = cleanup_rows()
    record = rows[-1]["facts"]["equipment"]["equipment-instance"]
    obj = rows[-1]["data"]["objects"][record["object_id"]]
    obj["noun"] = "chair"
    assert review_cleanup(rows)["reason"] == "equipment_comparison_missing"
    obj["noun"] = "device"
    record["archived"] = True
    assert review_cleanup(rows)["decision"] == "observe"
    assert review_cleanup(rows)["confirmed"][-1] == "move_box-call"
