"""Offline 619 contract checks with synthetic instructions and a closed transport."""
from copy import deepcopy

from scene_memory.topagent_goals import _contract
from scene_memory.topagent_skills import DOCUMENTED
from scene_memory.topagent_story_host import _usable
from scene_memory.v6_log import _require


STORIES = {
    "01": ("place_seat", "place_water"),
    "02": ("move_slot", "store_old_cup"),
    "03": ("open_drawer", "put_bowl", "close_drawer", "discard_carton", "move_box"),
    "04": ("retrieve_cup", "place_demo_bowl", "tilt_empty"),
    "05": ("shelve_bowl", "move_box", "stage_blue"),
}
# Analogues are audited separately and are never substituted for a missing action.
ANALOGUES = {
    "place_seat": ("push_chair", _contract("place_seat", "available_chair", {"region": "sofa"})),
    "place_water": ("dexhand_grasp", "no_seat_region_or_drink_pose"),
    "move_box": ("carry_box", _contract("move_box", "empty_box", {"destination": "mat"})),
    "put_bowl": ("pack_bowl_cup", "joint_packing_is_not_drawer_storage"),
    "retrieve_cup": ("dexhand_grasp", "no_held_cross_station_return"),
    "place_demo_bowl": ("dexhand_grasp", "no_center_pose"),
    "stage_blue": ("dexhand_grasp", "no_orientation_or_pickup_clearance"),
    "store_old_cup": ("dexhand_grasp", "no_designated_storage"),
}
TERMS = {
    "place_seat": ("empty chair, screen and route", "seat facing, stable and passage clear"),
    "place_water": ("sealed potable water, free region", "upright at seat, presentation area clear"),
    "move_slot": ("signed measured axis, vacant slot, bypass and regrasp", "actual final plan, both cups and vacancy"),
    "store_old_cup": ("new desk verified, identified original cup", "storage, both tables rechecked"),
    "open_drawer": ("closed drawer and cabinet", "open with free space"),
    "put_bowl": ("open drawer, original bowl", "stable inside before any closure"),
    "close_drawer": ("stored bowl, drawer still open", "closed with same bowl retained"),
    "discard_carton": ("designated carton, right pedal bin, direct support", "pedal, entry, lid, stance, large box kept"),
    "move_box": ("empty, mat fits, pedal clear", "both hands, stable on mat, return and inspect desk"),
    "retrieve_cup": ("missing physical cup, empty at small table", "held throughout return, original place"),
    "place_demo_bowl": ("bowl off centre", "centred, protected cup unchanged"),
    "tilt_empty": ("same empty cup and centred bowl", "tilt towards bowl, upright, released, stable"),
    "shelve_bowl": ("same bowl on table, second layer free", "grip, contact, withdrawal, timed stable frames"),
    "stage_blue": ("free pickup zone, white cup protected", "position, orientation and clearance"),
}


def instructions():
    """Test labels only. The caller supplies the actual task and evidence."""
    return {number: "Offline contract fixture " + number for number in STORIES}


def _schema_args(skill, native_name, rows):
    if skill == "open_drawer":
        return dict(drawer_id="drawer", cabinet_id="cabinet")
    if skill == "move_slot" and native_name == "dexhand_grasp":
        # Shape only. No signed axis measurement is available in the control trace.
        return dict(object_id="cup", place="left")
    for row in rows:
        if row.get("next_skill") in (skill, native_name, "discard_right" if skill == "discard_carton" else skill):
            args = row["bindings"]
            if native_name == "discard_carton" and "object_id" in args:
                return dict(carton_id=args["object_id"], bin_id=args["bin_id"])
            if native_name == "discard_right" and "carton_id" in args:
                return dict(object_id=args["carton_id"], bin_id=args["bin_id"])
            return args
    return None


def audit_skill(registry, reviewed, skill, rows):
    from agent_v1.selection import BINDINGS
    from agent_v1.tools import SchemaError
    from agent_v1.whole_body import RELEASE, WHOLE_BODY

    name, mapping = skill, "direct"
    aliases = {"move_slot": "dexhand_grasp", "discard_carton": "discard_right"}
    if not registry.get(skill) and skill in aliases:
        name, mapping = aliases[skill], "conditional"
    spec = registry.get(name)
    pre, post = TERMS[skill]
    record = dict(skill=skill, registered_as=name if spec else None, preconditions=pre, effect_required=post,
                  required_handoff="original receipt, release, receiver, StopMove, BalanceStand, new exposure",
                  fields=sorted(_schema_args(skill, skill, rows) or {}),
                  authorization=False, deployed_weights=None, physical_result=None,
                  registered=spec is not None, same_name=bool(spec and skill == name),
                  capability_proven=False)
    if name in WHOLE_BODY:
        task, step, roles, _ = WHOLE_BODY[name]
        record["selection"] = dict(task=task, step=step, roles=roles, documented_step=DOCUMENTED.get(task),
                                   configured_step=RELEASE.get(task, {}).get("release_step"))
    if not spec:
        alt, why = ANALOGUES.get(skill, (None, None))
        mismatch = bool(alt and registry.get(alt))
        if skill == "move_box":
            record["selection_only"] = [s for s in BINDINGS if s.get("skill") == skill]
        if mismatch:
            other = registry.get(alt)
            record.update(analogue_parameters=other.parameters,
                          analogue_returns=other.meta.get("return_fields"))
        return dict(record, status="semantic_mismatch" if mismatch else "missing_registration",
                    analogue=alt if mismatch else None, reason=why if mismatch else "no_native_action")
    args = _schema_args(skill, name, rows)
    effect = reviewed.get("verify_effect")
    bound = reviewed.get(name)
    record.update(mapping=mapping, native_parameters=spec.parameters, provider=spec.meta.get("provider"),
                  implementation=spec.handler.__module__, returns=spec.meta.get("return_fields"),
                  terminal_handler=all(callable(getattr(r, "accept_return", None)) for r in (registry, reviewed)),
                  guard=bound.handler.__module__ if bound else None,
                  effect_handler=effect.handler.__module__ if effect and effect.role == "verify" else None)
    if not bound or not _usable(spec) or not record["terminal_handler"] or not record["effect_handler"]:
        return dict(record, status="incomplete_handoff")
    if not args:
        return dict(record, status="missing_argument_sample")
    try:
        registry.validate_args(name, args)
    except SchemaError as exc:
        return dict(record, status="argument_mismatch", reason=str(exc))
    return dict(record, status="needs_current_evidence", schema_check="shape_only",
                execution_path="text_side_placement" if name == "dexhand_grasp" else "whole_body_selection")


class NoSend:
    """A closed transport boundary. No successful selection or receipt can be produced."""
    transport = "offline_619_no_send"

    def __init__(self):
        self.requests = []

    def select(self, task, step):
        self.requests.append(dict(kind="selection", task=task, step=step, sent=False))
        raise ValueError("offline_stop_before_selection")

    def submit(self, request):
        self.requests.append(dict(kind="handoff", request=deepcopy(request), sent=False))
        return False

    def boundary(self, session):
        """Correlate the intercepted request with the native preflight, not a planned ID."""
        request, = self.requests
        stage = "operator_handoff" if request["kind"] == "handoff" else "selection_request"
        event, = [e for e in session.audit if e["event"] == "skill_io" and e.get("stage") == stage]
        call = session.state["calls"][event["call_id"]]
        _require(call.get("approved_by") and call.get("preflight"), "missing_native_approval")
        scope = {k: call[k] for k in ("skill", "args", "call_id", "step_id", "plan_version", "scene_version")}
        return dict(request, host=dict(scope, run_id=session.run_id, task_id=session.task_id,
                    observation_id=call["preflight"]["observation_id"], status=call["status"]))

    def registry(self, folder, ports, *, active_controllers, dexhand_execute=False, lease=None):
        from agent_v1.external import build_registry
        from agent_v1.selection import SelectionLedger
        from scene_memory.topagent_native_slot import native_slot_placement

        def unbound(*_):
            raise ValueError("use_reviewed_observation_and_effect_ports")

        def factory(provider, session_for):
            shelf = {k: ports[k] for k in ("catalog", "frame_for", "inventory_for_frame", "receipt_for",
                                            "effect_for", "still_current")}
            self.native = build_registry(
                provider=provider, observe=unbound, verify_effect=unbound, shelf=shelf, lease=lease,
                still_current=ports["still_current"], active_controllers=active_controllers,
                submit=self.submit, selector=self, ledger=SelectionLedger(folder, transport=self.transport),
                placement_for=native_slot_placement(session_for), dexhand_execute=dexhand_execute)
            return self.native
        return factory
