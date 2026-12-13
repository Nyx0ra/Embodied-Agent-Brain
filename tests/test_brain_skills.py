"""Host-authoritative end-to-end & adversarial tests for the Brain SkillHub package."""
from __future__ import annotations

import asyncio
import importlib
import json
from math import pi
from pathlib import Path

from jsonschema import Draft202012Validator
import pytest

from primitive_vla.contracts import Domain, Failure, Record, ResourceRef
from primitive_vla.memory import Memory
from primitive_vla.planning.base import Decision
from primitive_vla.runtime.agent import Agent
from primitive_vla.skills import SkillStore
from primitive_vla.tools.contracts import CallContext
from primitive_vla.tools.execution import ResourceManager
from primitive_vla.tools.registry import ToolRegistry

from scene_memory.brain_skills import (
    BRAIN_SKILLS_DIR,
    ORCHESTRATION_SKILL_ID,
    REVIEW_HANDOFF_TOOL,
    SELECT_IMAGES_TOOL,
    SUMMARIZE_ATTEMPT_TOOL,
    AttemptImageContract,
    ReviewHandoffTool,
    SelectAttemptImagesTool,
    SummarizeAttemptTool,
    register_brain_skills,
)
from scene_memory.handoff_review import (
    AdapterConfiguration,
    AdapterSpec,
    HandoffProfile,
)
from scene_memory.working_memory import TaskAwareAgent

# Exact YAML frontmatter validator from HumanoidAgent 876cf192 / 8ec3816 skills/store.py.
HOST_SKILL_METADATA_VALIDATOR = Draft202012Validator({
    "type": "object",
    "additionalProperties": False,
    "required": ["id", "version", "description"],
    "properties": {
        "id": {"type": "string", "minLength": 1},
        "version": {"type": "string", "minLength": 1},
        "description": {"type": "string", "minLength": 1},
        "required_tools": {
            "type": "array",
            "uniqueItems": True,
            "items": {"type": "string", "minLength": 1},
        },
        "tool": {
            "type": "object",
            "additionalProperties": False,
            "required": ["domain", "input_schema", "output_schema", "provider", "entrypoint"],
            "properties": {
                "domain": {"enum": ["state", "execution", "verification"]},
                "input_schema": {"type": "object"},
                "output_schema": {"type": "object"},
                "provider": {"type": "string", "minLength": 1},
                "supported_robots": {"type": "array", "items": {"type": "string"}},
                "required_resources": {"type": "array", "items": {"type": "string"}},
                "execution_mode": {"enum": ["sync", "async"]},
                "timeout": {"type": "number", "exclusiveMinimum": 0},
                "entrypoint": {"type": "string", "pattern": r"^[\w.]+:[A-Za-z_]\w*$"},
                "options": {"type": "object"},
            },
        },
    },
})


async def _noop_progress(payload, refs):
    return None


def _parse_frontmatter(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    assert text.startswith("---\n"), f"missing YAML/JSON frontmatter in {path}"
    header, body = text[4:].split("\n---\n", 1)
    assert body.strip(), f"empty skill body in {path}"
    return json.loads(header)


def _sample_adapter_spec() -> AdapterSpec:
    return AdapterSpec(
        configuration=AdapterConfiguration(
            checkpoint_id="box/ckpt_40000",
            trained_end_effector="803_dex3",
            deployed_end_effector="619_dexterous",
            adapter_version="adapter-v1",
        ),
        state_dim=2,
        state_order=("thumb_q", "index_q"),
        action_dim=2,
        action_order=("thumb_cmd", "index_cmd"),
        source_ref="spec/box_ckpt_40000",
    )


def _sample_handoff_profile(adapter_spec: AdapterSpec | None = None) -> HandoffProfile:
    return HandoffProfile(
        profile_id="box_station_619_v1",
        frame_id="map",
        map_version="map-v1",
        reference_point="base",
        position_tolerance_m=0.10,
        yaw_tolerance_rad=0.10,
        end_effector="619_dexterous",
        posture="standing",
        load="empty",
        adapter_spec=adapter_spec,
    )


def _write_adapter_evidence(memory: Memory, session_id: str, task_id: str, spec: AdapterSpec, *, skip=()) -> None:
    cfg = {
        "checkpoint_id": spec.configuration.checkpoint_id,
        "trained_end_effector": spec.configuration.trained_end_effector,
        "deployed_end_effector": spec.configuration.deployed_end_effector,
        "adapter_version": spec.configuration.adapter_version,
    }
    items = [
        ("ad-sdim", "state_dim", 2, "system"),
        ("ad-sord", "state_order", ["thumb_q", "index_q"], "system"),
        ("ad-adim", "action_dim", 2, "system"),
        ("ad-aord", "action_order", ["thumb_cmd", "index_cmd"], "retrospective_review"),
    ]
    for idx, (rec_id, check, observed, origin) in enumerate(items):
        if check in skip:
            continue
        memory.write(
            Record(
                session_id, task_id, "state.site.adapter_audit", Domain.STATE, "adapter_evidence", "recorded",
                {"adapter_evidence": {"configuration": cfg, "check": check, "observed": observed, "origin": origin}},
                id=rec_id, timestamp=100.0 + idx,
            )
        )


def test_brain_skill_package_matches_both_vendored_and_field_host_schemas():
    store = SkillStore()
    store.load(BRAIN_SKILLS_DIR)
    catalog_ids = {item["id"] for item in store.catalog()}
    assert catalog_ids == {
        ORCHESTRATION_SKILL_ID,
        REVIEW_HANDOFF_TOOL,
        SELECT_IMAGES_TOOL,
        SUMMARIZE_ATTEMPT_TOOL,
    }
    assert "长程具身任务" in store.read(ORCHESTRATION_SKILL_ID)["content"]

    md_files = sorted(BRAIN_SKILLS_DIR.rglob("skill.md"))
    assert len(md_files) == 4
    seen_ids = set()
    for path in md_files:
        meta = _parse_frontmatter(path)
        HOST_SKILL_METADATA_VALIDATOR.validate(meta)
        assert meta["id"] not in seen_ids
        seen_ids.add(meta["id"])
        if meta["id"] == ORCHESTRATION_SKILL_ID:
            assert "tool" not in meta
        else:
            tool = meta["tool"]
            assert tool["required_resources"] == []
            props = tool["input_schema"]["properties"]
            # Public schemas forbid caller-curated subsets, config picking, inline facts, and role overrides
            for forbidden in (
                "records", "image_references", "before_resource_id", "after_resource_id",
                "observe_source", "observations", "observation_record_ids", "attempt_config_record_id",
                "profile", "evidence", "evidence_record_ids", "adapter_evidence_record_ids",
            ):
                assert forbidden not in props
            Draft202012Validator.check_schema(tool["input_schema"])
            Draft202012Validator.check_schema(tool["output_schema"])
            mod_name, fn_name = tool["entrypoint"].split(":", 1)
            handler = getattr(importlib.import_module(mod_name), fn_name)(None, None, {})
            ctx = CallContext("c", "s", "t", "g1", asyncio.Event(), _noop_progress)
            assert asyncio.run(handler.cancel(ctx)) is True
    assert seen_ids == catalog_ids


def test_p1_review_handoff_explicit_generation_late_evidence_and_historical_audit(tmp_path):
    spec = _sample_adapter_spec()
    profile = _sample_handoff_profile(adapter_spec=spec)
    memory = Memory(tmp_path / "mem_handoff")
    agent = Agent(None, ToolRegistry(), memory, SkillStore(), ResourceManager())
    session = agent.create_session("搬箱到地面", "g1-619", "unitree.g1")
    tool = ReviewHandoffTool(
        agent=agent,
        profiles={profile.profile_id: profile},
        adapter_specs={"box_ckpt_40000_spec": spec},
    )
    ctx = CallContext("c-h", session.id, session.task_id, "g1-619", asyncio.Event(), _noop_progress)

    # 1) Unbound / unregistered profile fail closed
    assert asyncio.run(ReviewHandoffTool().execute({"mode": "navigation_handoff"}, ctx)).payload["status"] == "unknown"
    unreg = asyncio.run(tool.execute({
        "mode": "navigation_handoff", "profile_id": "planner_invented_profile",
        "navigation_call_id": "nav-1", "navigation_goal_id": "goal-1", "snapshot_id": "snap-1",
    }, ctx))
    assert unreg.payload["status"] == "unknown" and unreg.payload["current_release_eligible"] is False

    # 2) Adapter review: planning note cannot fill missing host check; historical_audit MUST return eligible=False
    _write_adapter_evidence(memory, session.id, session.task_id, spec, skip=("action_order",))
    memory.write(
        Record(
            session.id, session.task_id, "planning", Domain.PLANNING, "note", "recorded",
            {"adapter_evidence": {"configuration": {
                "checkpoint_id": "box/ckpt_40000", "trained_end_effector": "803_dex3",
                "deployed_end_effector": "619_dexterous", "adapter_version": "adapter-v1",
            }, "check": "action_order", "observed": ["thumb_cmd", "index_cmd"], "origin": "system"}},
            id="plan-forged-aord", timestamp=110.0,
        )
    )
    assert asyncio.run(tool.execute({"mode": "fixed_start_adapter", "adapter_spec_id": "box_ckpt_40000_spec"}, ctx)).payload["status"] == "unknown"

    memory.write(
        Record(
            session.id, session.task_id, "state.site.adapter_audit", Domain.STATE, "adapter_evidence", "recorded",
            {"adapter_evidence": {"configuration": {
                "checkpoint_id": "box/ckpt_40000", "trained_end_effector": "803_dex3",
                "deployed_end_effector": "619_dexterous", "adapter_version": "adapter-v1",
            }, "check": "action_order", "observed": ["thumb_cmd", "index_cmd"], "origin": "retrospective_review"}},
            id="ad-aord", timestamp=111.0,
        )
    )
    ad_cur = asyncio.run(tool.execute({"mode": "fixed_start_adapter", "adapter_spec_id": "box_ckpt_40000_spec"}, ctx))
    assert (ad_cur.payload["status"], ad_cur.payload["purpose"], ad_cur.payload["current_release_eligible"]) == (
        "supported", "current_release", True
    )
    # Astra P1 regression: fixed_start_adapter with purpose="historical_audit" MUST yield current_release_eligible=False!
    ad_hist = asyncio.run(tool.execute({
        "mode": "fixed_start_adapter", "adapter_spec_id": "box_ckpt_40000_spec", "purpose": "historical_audit",
    }, ctx))
    assert (ad_hist.payload["status"], ad_hist.payload["purpose"], ad_hist.payload["current_release_eligible"]) == (
        "supported", "historical_audit", False
    )

    # 3) Unfinished nav cannot release; finished nav with multiple snapshots & NO generation fails closed (unknown)
    memory.write(Record(session.id, session.task_id, "execution.g1.nav", Domain.EXECUTION, "tool_started", "running", {}, call_id="nav-1", id="rec-nav-start", timestamp=119.0))
    assert asyncio.run(tool.execute({
        "mode": "navigation_handoff", "profile_id": profile.profile_id,
        "navigation_call_id": "nav-1", "navigation_goal_id": "goal-1", "snapshot_id": "snap-1",
    }, ctx)).payload["status"] == "unknown"

    memory.write(Record(session.id, session.task_id, "execution.g1.nav", Domain.EXECUTION, "tool_finished", "completed", {}, call_id="nav-1", id="rec-nav-end", timestamp=120.0))
    scope_1 = {
        "task_id": session.task_id, "navigation_call_id": "nav-1",
        "navigation_goal_id": "goal-1", "profile_id": profile.profile_id, "snapshot_id": "snap-1",
    }
    scope_2 = {**scope_1, "snapshot_id": "snap-2"}
    goal = {"frame_id": "map", "map_version": "map-v1", "reference_point": "base", "pose": {"x": 1.0, "y": 0.0, "yaw": pi - 0.01}}
    measured = {"frame_id": "map", "map_version": "map-v1", "reference_point": "base", "pose": {"x": 1.04, "y": 0.0, "yaw": -pi + 0.02}}
    base_rows = [
        ("requested_goal", goal, "system"), ("measured_pose", measured, "system"),
        ("control_released", True, "system"), ("handoff_accepted", True, "system"),
        ("end_effector", "619_dexterous", "system"), ("posture", "standing", "system"),
        ("load", "empty", "system"), ("manually_aligned", False, "system"),
    ]
    # Write snap-1 (WITHOUT standstill yet) and snap-2 (complete) BEFORE registering host generations
    for idx, (check, val, origin) in enumerate(base_rows):
        memory.write(
            Record(
                session.id, session.task_id, "state.site.handoff", Domain.STATE, "observation", "observed",
                {"handoff_evidence": {"scope": scope_1, "check": check, "value": val, "origin": origin}},
                id=f"ho1-{check}", timestamp=130.0 + idx * 0.1,
            )
        )
    for idx, (check, val, origin) in enumerate(base_rows + [("standstill", True, "system")]):
        memory.write(
            Record(
                session.id, session.task_id, "state.site.handoff", Domain.STATE, "observation", "observed",
                {"handoff_evidence": {"scope": scope_2, "check": check, "value": val, "origin": origin}},
                id=f"ho2-{check}", timestamp=135.0 + idx * 0.1,
            )
        )
    # Without explicit host snapshot generations, multiple snapshots MUST fail closed (unknown / False)
    ambig = asyncio.run(tool.execute({
        "mode": "navigation_handoff", "profile_id": profile.profile_id,
        "navigation_call_id": "nav-1", "navigation_goal_id": "goal-1", "snapshot_id": "snap-2",
    }, ctx))
    assert ambig.payload["status"] == "unknown" and ambig.payload["current_release_eligible"] is False

    # 4) Astra P1 regression: host declares snap-1 (gen=1), snap-2 (gen=2), THEN snap-1's standstill arrives LAST!
    memory.write(
        Record(session.id, session.task_id, "state.site.handoff", Domain.STATE, "handoff_snapshot", "recorded",
               {"handoff_snapshot": {"scope": scope_1, "generation": 1}}, id="decl-snap-1", timestamp=129.0)
    )
    memory.write(
        Record(session.id, session.task_id, "state.site.handoff", Domain.STATE, "handoff_snapshot", "recorded",
               {"handoff_snapshot": {"scope": scope_2, "generation": 2}}, id="decl-snap-2", timestamp=134.0)
    )
    # Late-arriving standstill for OLD snap-1 (timestamp=145.0 > all snap-2 records!)
    memory.write(
        Record(
            session.id, session.task_id, "state.site.handoff", Domain.STATE, "observation", "observed",
            {"handoff_evidence": {"scope": scope_1, "check": "standstill", "value": True, "origin": "system"}},
            id="ho1-standstill-late", timestamp=145.0,
        )
    )
    # Old snap-1 MUST remain NOT eligible for current_release despite arriving last!
    snap1_cur = asyncio.run(tool.execute({
        "mode": "navigation_handoff", "profile_id": profile.profile_id,
        "navigation_call_id": "nav-1", "navigation_goal_id": "goal-1", "snapshot_id": "snap-1",
    }, ctx))
    assert snap1_cur.payload["status"] == "not_met" and snap1_cur.payload["current_release_eligible"] is False

    # Newer snap-2 (gen=2) MUST remain supported / True despite snap-1's late record!
    snap2_cur = asyncio.run(tool.execute({
        "mode": "navigation_handoff", "profile_id": profile.profile_id,
        "navigation_call_id": "nav-1", "navigation_goal_id": "goal-1", "snapshot_id": "snap-2",
    }, ctx))
    assert (snap2_cur.payload["status"], snap2_cur.payload["assistance"], snap2_cur.payload["current_release_eligible"]) == (
        "supported", "autonomous", True
    )

    # Late record DOES complete snap-1 for explicit historical_audit, with current_release_eligible=False
    snap1_hist = asyncio.run(tool.execute({
        "mode": "navigation_handoff", "profile_id": profile.profile_id,
        "navigation_call_id": "nav-1", "navigation_goal_id": "goal-1", "snapshot_id": "snap-1",
        "purpose": "historical_audit",
    }, ctx))
    assert (snap1_hist.payload["status"], snap1_hist.payload["assistance"], snap1_hist.payload["current_release_eligible"]) == (
        "supported", "autonomous", False
    )

    # 5) Subsequent navigation tool_started invalidates snap-2 for current_release
    memory.write(Record(session.id, session.task_id, "execution.g1.nav", Domain.EXECUTION, "tool_started", "running", {}, call_id="nav-2", id="rec-nav2-start", timestamp=150.0))
    stale_after_nav2 = asyncio.run(tool.execute({
        "mode": "navigation_handoff", "profile_id": profile.profile_id,
        "navigation_call_id": "nav-1", "navigation_goal_id": "goal-1", "snapshot_id": "snap-2",
    }, ctx))
    assert stale_after_nav2.payload["status"] == "not_met" and stale_after_nav2.payload["current_release_eligible"] is False

    # 6) Counter-evidence on snap-1 prevents historical supported too
    memory.write(
        Record(
            session.id, session.task_id, "state.site.handoff", Domain.STATE, "observation", "observed",
            {"handoff_evidence": {"scope": scope_1, "check": "standstill", "value": False, "origin": "system"}},
            id="ho1-standstill-counter", timestamp=146.0,
        )
    )
    assert asyncio.run(tool.execute({
        "mode": "navigation_handoff", "profile_id": profile.profile_id,
        "navigation_call_id": "nav-1", "navigation_goal_id": "goal-1", "snapshot_id": "snap-1",
        "purpose": "historical_audit",
    }, ctx)).payload["status"] == "unknown"


@pytest.mark.parametrize("declaration_change", [
    None, {}, {"task_id": "elsewhere"}, {"navigation_goal_id": "other-table"},
    {"profile_id": "other-profile"},
])
def test_current_release_requires_host_authority_for_exact_scope(tmp_path, declaration_change):
    memory = Memory(tmp_path)
    agent = Agent(None, ToolRegistry(), memory, SkillStore(), ResourceManager())
    session = agent.create_session("handoff", "g1", "unitree.g1")
    ctx = CallContext("review", session.id, session.task_id, "g1", asyncio.Event(), _noop_progress)
    profile = _sample_handoff_profile()
    tool = ReviewHandoffTool(agent, profiles={profile.profile_id: profile})
    args = dict(mode="navigation_handoff", profile_id=profile.profile_id, navigation_call_id="nav",
                navigation_goal_id="table", snapshot_id="at-table")
    scope = {k: v for k, v in args.items() if k != "mode"}
    scope["task_id"] = session.task_id
    memory.write(Record(session.id, session.task_id, "nav", Domain.EXECUTION, "tool_finished",
                        "completed", {}, call_id="nav", timestamp=10.0))
    pose = dict(frame_id="map", map_version="map-v1", reference_point="base", pose=dict(x=0, y=0, yaw=0))
    checks = dict(requested_goal=pose, measured_pose=pose, standstill=True, control_released=True,
                  handoff_accepted=True, end_effector=profile.end_effector, posture=profile.posture,
                  load=profile.load, manually_aligned=False)
    for check, value in checks.items():
        memory.write(Record(session.id, session.task_id, "site", Domain.STATE, "observation", "observed",
                            {"handoff_evidence": dict(scope=scope, check=check, value=value, origin="system")},
                            timestamp=12.0))
    if declaration_change is not None:
        memory.write(Record(session.id, session.task_id, "site", Domain.STATE, "handoff_snapshot", "recorded",
                            {"handoff_snapshot": dict(scope=scope | declaration_change, generation=1)},
                            timestamp=11.0))
    def review():
        result = asyncio.run(tool.execute(args, ctx)).payload
        return result["status"], result["current_release_eligible"]

    expected = ("supported", True) if declaration_change == {} else ("unknown", False)
    assert review() == expected
    tool.active_snapshot_provider = lambda session, call_id: "at-table"
    assert review() == (("supported", True) if not declaration_change else ("unknown", False))


@pytest.mark.parametrize("start_time,config_time,binding,expected", [
    (10, 9, "unbound", "success"), (10, 9, "explicit", "success"),
    (10, 9, "start_pin", "success"), (10, 10, "start_pin", "success"),
    (10, 10, "unbound", "unknown"), (10, 15, "unbound", "unknown"),
    (10, 40, "explicit", "unknown"), (10, 40, "start_pin", "unknown"),
    (10, 15, "end_pin", "unknown"), (None, 9, "explicit", "unknown"),
    (10, 9, "conflicting_end_pin", "unknown"), (10, 9, "end_pin_ambiguous", "unknown"),
])
def test_summarize_requires_a_pre_execution_config(tmp_path, start_time, config_time, binding, expected):
    memory = Memory(tmp_path)
    agent = Agent(None, ToolRegistry(), memory, SkillStore(), ResourceManager())
    session = agent.create_session("place bowl", "g1", "unitree.g1")
    ctx = CallContext("verify", session.id, session.task_id, "g1", asyncio.Event(), _noop_progress)
    attempt = dict(task_kind="tabletop_bowl", object_id="bowl", target_mark="A", rule_ref="rule")
    config = dict(attempt)
    if binding == "explicit":
        config["execution_call_id"] = "move"
    pin = {"attempt_config_record_id": "cfg"}
    start_payload = pin if binding in ("start_pin", "conflicting_end_pin") else {}
    end_payload = pin if binding in ("end_pin", "end_pin_ambiguous") else {}
    if binding == "conflicting_end_pin":
        end_payload = {"attempt_config_record_id": "other"}
    if start_time is not None:
        memory.write(Record(session.id, session.task_id, "pick", Domain.EXECUTION, "tool_started", "running",
                            start_payload, call_id="move", timestamp=start_time))
    memory.write(Record(session.id, session.task_id, "pick", Domain.EXECUTION, "tool_finished", "completed",
                        end_payload, call_id="move", timestamp=20))
    ref = memory.put_resource(b"fixture", "image/jpeg", "reviewed frame")
    for check in ("lifted", "released_upright", "inside_mark"):
        observation = dict(attempt, execution_call_id="move", check=check, value=True,
                           source="human_review", verifier="reviewer")
        memory.write(Record(session.id, session.task_id, "site", Domain.STATE, "observation", "observed",
                            {"attempt_observation": observation}, resource_refs=(ref,), timestamp=30))
    tool = SummarizeAttemptTool(agent)
    args = dict(task_kind="tabletop_bowl", execution_call_id="move")
    assert asyncio.run(tool.execute(args, ctx)).payload["outcome"] == "unknown"
    memory.write(Record(session.id, session.task_id, "site", Domain.STATE, "attempt_config", "recorded",
                        {"attempt_config": config}, id="cfg", timestamp=config_time))
    if binding == "end_pin_ambiguous":
        memory.write(Record(session.id, session.task_id, "site", Domain.STATE, "attempt_config", "recorded",
                            {"attempt_config": dict(config, target_mark="B")}, id="other", timestamp=8))
    assert asyncio.run(tool.execute(args, ctx)).payload["outcome"] == expected
    if expected == "success":
        memory.write(Record(session.id, session.task_id, "site", Domain.STATE, "attempt_config", "recorded",
                            {"attempt_config": dict(config, execution_call_id="move", target_mark="B")},
                            id="post-hoc", timestamp=40))
        result = asyncio.run(tool.execute(args, ctx))
        assert (result.payload["outcome"], result.payload["attempt_config_record_id"]) == ("success", "cfg")


def test_p1_summarize_attempt_host_bound_config_and_full_journal_counter_evidence(tmp_path):
    # Part A: Astra P1 regression — two unbound configs in same journal MUST fail closed (cannot flip success <-> unknown)
    mem_ambig = Memory(tmp_path / "mem_ver_ambig")
    agent_ambig = Agent(None, ToolRegistry(), mem_ambig, SkillStore(), ResourceManager())
    sess_a = agent_ambig.create_session("把纸箱搬放到地面目标区", "g1-619", "unitree.g1")
    tool_a = SummarizeAttemptTool(agent=agent_ambig)
    ctx_a = CallContext("va-1", sess_a.id, sess_a.task_id, "g1-619", asyncio.Event(), _noop_progress)
    img_a = mem_ambig.put_resource(b"jpeg-a", "image/jpeg", "frame")
    mem_ambig.write(Record(sess_a.id, sess_a.task_id, "execution.g1.box", Domain.EXECUTION, "tool_started", "running", {}, call_id="exec-1", timestamp=195.0))
    mem_ambig.write(Record(sess_a.id, sess_a.task_id, "execution.g1.box", Domain.EXECUTION, "tool_finished", "completed", {}, call_id="exec-1", id="ra-exec-1", timestamp=200.0))
    mem_ambig.write(Record(
        sess_a.id, sess_a.task_id, "state.site.setup", Domain.STATE, "attempt_config", "recorded",
        {"attempt_config": {"task_kind": "box_to_floor", "object_id": "box-1", "configuration_ref": "box/ckpt_40000@619", "floor_zone": "floor-zone-a", "rule_ref": "box-rule-v1"}},
        id="cfg-unbound-1", timestamp=190.0,
    ))
    mem_ambig.write(Record(
        sess_a.id, sess_a.task_id, "state.site.setup", Domain.STATE, "attempt_config", "recorded",
        {"attempt_config": {"task_kind": "box_to_floor", "object_id": "box-1", "configuration_ref": "box/ckpt_40000@619", "floor_zone": None, "rule_ref": "box-rule-v1"}},
        id="cfg-unbound-2", timestamp=191.0,
    ))
    for idx, check in enumerate(("off_table", "both_hands_released_and_withdrawn", "stable_on_floor", "inside_floor_zone")):
        mem_ambig.write(Record(
            sess_a.id, sess_a.task_id, "state.site.review", Domain.STATE, "observation", "observed",
            {"attempt_observation": {
                "task_kind": "box_to_floor", "execution_call_id": "exec-1", "object_id": "box-1",
                "configuration_ref": "box/ckpt_40000@619", "floor_zone": "floor-zone-a",
                "check": check, "value": True, "source": "human_review", "verifier": "reviewer-a", "rule_ref": "box-rule-v1",
            }},
            id=f"obs-a-{idx}", resource_refs=(img_a,), timestamp=220.0 + idx,
        ))
    # Neither default call nor attempting to pick either unbound config may certify success
    for args in (
        {"task_kind": "box_to_floor", "execution_call_id": "exec-1"},
        {"task_kind": "box_to_floor", "execution_call_id": "exec-1", "attempt_config_record_id": "cfg-unbound-1"},
        {"task_kind": "box_to_floor", "execution_call_id": "exec-1", "attempt_config_record_id": "cfg-unbound-2"},
    ):
        res = asyncio.run(tool_a.execute(args, ctx_a))
        assert res.verification.conclusion == "uncertain" and res.payload["outcome"] == "unknown"

    # Part B: Host explicitly binds one attempt_config per execution_call_id
    memory = Memory(tmp_path / "mem_ver")
    agent = Agent(None, ToolRegistry(), memory, SkillStore(), ResourceManager())
    session = agent.create_session("把纸箱搬放到地面目标区", "g1-619", "unitree.g1")
    tool = SummarizeAttemptTool(agent=agent)
    ctx = CallContext("v-1", session.id, session.task_id, "g1-619", asyncio.Event(), _noop_progress)

    img_ref = memory.put_resource(b"fake-jpeg-bytes", "image/jpeg", "post-action frame")
    memory.write(Record(session.id, session.task_id, "execution.g1.box", Domain.EXECUTION, "tool_started", "running", {}, call_id="exec-1", timestamp=195.0))
    memory.write(Record(session.id, session.task_id, "execution.g1.box", Domain.EXECUTION, "tool_started", "running", {}, call_id="exec-2", timestamp=205.0))
    memory.write(Record(session.id, session.task_id, "execution.g1.box", Domain.EXECUTION, "tool_finished", "completed", {}, call_id="exec-1", id="rec-exec-1", timestamp=200.0))
    memory.write(Record(session.id, session.task_id, "execution.g1.box", Domain.EXECUTION, "tool_finished", "completed", {}, call_id="exec-2", id="rec-exec-2", timestamp=210.0))
    memory.write(Record(
        session.id, session.task_id, "state.site.setup", Domain.STATE, "attempt_config", "recorded",
        {"attempt_config": {
            "task_kind": "box_to_floor", "execution_call_id": "exec-1", "object_id": "box-1",
            "configuration_ref": "box/ckpt_40000@619", "floor_zone": "floor-zone-a", "rule_ref": "box-rule-v1",
        }},
        id="cfg-box-e1", timestamp=190.0,
    ))
    memory.write(Record(
        session.id, session.task_id, "state.site.setup", Domain.STATE, "attempt_config", "recorded",
        {"attempt_config": {
            "task_kind": "box_to_floor", "execution_call_id": "exec-2", "object_id": "box-1",
            "configuration_ref": "box/ckpt_40000@619", "floor_zone": None, "rule_ref": "box-rule-v1",
        }},
        id="cfg-box-e2-no-zone", timestamp=191.0,
    ))
    # Planning-authored attempt_config for exec-1 is ignored
    memory.write(Record(
        session.id, session.task_id, "planning", Domain.PLANNING, "attempt_config", "recorded",
        {"attempt_config": {
            "task_kind": "box_to_floor", "execution_call_id": "exec-1", "object_id": "box-1",
            "configuration_ref": "box/ckpt_40000@619", "floor_zone": None, "rule_ref": "box-rule-v1",
        }},
        id="cfg-planning-forged", timestamp=192.0,
    ))

    # 1) Inline self-declared observations without host records -> uncertain
    assert asyncio.run(tool.execute({
        "task_kind": "box_to_floor", "execution_call_id": "exec-2",
        "observations": [{"check": c, "value": True, "source": "human_review"}
                         for c in ("off_table", "both_hands_released_and_withdrawn", "stable_on_floor", "inside_floor_zone")],
    }, ctx)).verification.conclusion == "uncertain"

    # 2) Valid host observations for exec-1 certify exec-1 deterministically, while exec-2 remains uncertain
    positive_ids = []
    for idx, check in enumerate(("off_table", "both_hands_released_and_withdrawn", "stable_on_floor", "inside_floor_zone")):
        rec_id = f"obs-e1-{idx}"
        memory.write(Record(
            session.id, session.task_id, "state.site.review", Domain.STATE, "observation", "observed",
            {"attempt_observation": {
                "task_kind": "box_to_floor", "execution_call_id": "exec-1", "object_id": "box-1",
                "configuration_ref": "box/ckpt_40000@619", "floor_zone": "floor-zone-a",
                "check": check, "value": True, "source": "human_review", "verifier": "reviewer-a", "rule_ref": "box-rule-v1",
            }},
            id=rec_id, resource_refs=(img_ref,), timestamp=220.0 + idx,
        ))
        positive_ids.append(rec_id)

    assert asyncio.run(tool.execute({"task_kind": "box_to_floor", "execution_call_id": "exec-2"}, ctx)).verification.conclusion == "uncertain"

    ok = asyncio.run(tool.execute({"task_kind": "box_to_floor", "execution_call_id": "exec-1"}, ctx))
    assert ok.verification.conclusion == "success"
    assert ok.verification.evidence == (img_ref,)
    assert ok.payload["attempt_config_record_id"] == "cfg-box-e1"
    assert all(c["sources"] == ["human_review"] for c in ok.payload["checks"])

    # Direct execute() trying to override config with exec-2's config fails closed
    override_cfg = asyncio.run(tool.execute({
        "task_kind": "box_to_floor", "execution_call_id": "exec-1", "attempt_config_record_id": "cfg-box-e2-no-zone",
    }, ctx))
    assert override_cfg.verification.conclusion == "uncertain"

    # 3) Counter-evidence added to the SAME journal turns exec-1 into unknown even if caller passes positive_ids
    memory.write(Record(
        session.id, session.task_id, "state.site.review", Domain.STATE, "observation", "observed",
        {"attempt_observation": {
            "task_kind": "box_to_floor", "execution_call_id": "exec-1", "object_id": "box-1",
            "configuration_ref": "box/ckpt_40000@619", "floor_zone": "floor-zone-a",
            "check": "stable_on_floor", "value": False, "source": "human_review", "verifier": "reviewer-b", "rule_ref": "box-rule-v1",
        }},
        id="obs-e1-counter", resource_refs=(img_ref,), timestamp=225.0,
    ))
    cherry = asyncio.run(tool.execute({
        "task_kind": "box_to_floor", "execution_call_id": "exec-1", "observation_record_ids": positive_ids,
    }, ctx))
    assert cherry.verification.conclusion == "uncertain" and "obs-e1-counter" in cherry.payload["scanned_observation_record_ids"]

    # 4) Missing floor_zone in exec-2's bound config does NOT erase verified tipped-box failure
    memory.write(Record(
        session.id, session.task_id, "state.site.review", Domain.STATE, "observation", "observed",
        {"attempt_observation": {
            "task_kind": "box_to_floor", "execution_call_id": "exec-2", "object_id": "box-1",
            "configuration_ref": "box/ckpt_40000@619", "floor_zone": None,
            "check": "stable_on_floor", "value": False, "source": "human_review", "verifier": "u1", "rule_ref": "box-rule-v1",
        }},
        id="obs-e2-tipped", resource_refs=(img_ref,), timestamp=240.0,
    ))
    tipped = asyncio.run(tool.execute({"task_kind": "box_to_floor", "execution_call_id": "exec-2"}, ctx))
    assert tipped.verification.conclusion == "failure" and tipped.payload["outcome"] == "failed"


def test_p1_and_p2_select_attempt_images_explicit_roles_role_swap_and_truncated_records(tmp_path):
    """Regressions: (a) explicit role metadata pairs cleanly and rejects other camera; (b) role swap -> unknown; (c) truncated records -> unknown."""
    memory = Memory(tmp_path / "mem_img_roles")
    agent = Agent(None, ToolRegistry(), memory, SkillStore(), ResourceManager())
    session = agent.create_session("把纸箱搬放到地面目标区", "g1-619", "unitree.g1")

    # 1) Astra P2 regression: explicit role metadata ("before" / "after" / "post_attempt_observe") on same camera pairs cleanly!
    ref_b = ResourceRef("blob:" + "1" * 64, "image/jpeg", "before", id="box-b", metadata={"camera": "head", "width": 640, "height": 480, "role": "before"})
    ref_a = ResourceRef("blob:" + "2" * 64, "image/jpeg", "after", id="box-a", metadata={"camera": "head", "width": 640, "height": 480, "role": "after"})
    ref_o = ResourceRef("blob:" + "3" * 64, "image/jpeg", "observe", id="box-o", metadata={"camera": "head", "width": 640, "height": 480, "role": "post_attempt_observe"})
    base_ts = session.created_at - 20.0
    for rec in (
        Record(session.id, session.task_id, "execution.g1.box_table_to_floor", Domain.EXECUTION, "tool_started", "running", {}, call_id="box-exec-1", id="r-bs", timestamp=base_ts + 1.0),
        Record(session.id, session.task_id, "execution.g1.box_table_to_floor", Domain.EXECUTION, "tool_finished", "completed", {"result": {"payload": {"status": "completed"}}}, call_id="box-exec-1", id="r-be", resource_refs=(ref_b, ref_a), timestamp=base_ts + 2.0),
        Record(session.id, session.task_id, "state.g1.observe", Domain.STATE, "tool_started", "running", {}, call_id="box-obs-1", id="r-os", timestamp=base_ts + 4.0),
        Record(session.id, session.task_id, "state.g1.observe", Domain.STATE, "tool_finished", "completed", {}, call_id="box-obs-1", id="r-oe", resource_refs=(ref_o,), timestamp=base_ts + 5.0),
    ):
        memory.write(rec)

    host_aliases = {
        "image_5": {"record_id": "r-be", "resource_id": "box-b"},
        "image_6": {"record_id": "r-be", "resource_id": "box-a"},
        "image_7": {"record_id": "r-oe", "resource_id": "box-o"},
    }
    contracts = {
        "execution.g1.box_table_to_floor": AttemptImageContract(
            execution_source="execution.g1.box_table_to_floor",
            observe_source="state.g1.observe",
            allow_ordered_two_image_fallback=False,
        ),
    }
    tool = SelectAttemptImagesTool(agent=agent, image_references_provider=lambda _s: host_aliases, image_contracts=contracts)
    ctx = CallContext("c-sel", session.id, session.task_id, "g1-619", asyncio.Event(), _noop_progress)

    ok = asyncio.run(tool.execute({"call_id": "box-exec-1"}, ctx))
    assert ok.payload["status"] == "paired"
    assert (ok.payload["before"]["alias"], ok.payload["terminal"]["alias"]) == ("image_5", "image_7")

    # 2) Swapping before/after in direct execute() fails closed (NEVER image_6 + image_7)
    swapped = asyncio.run(tool.execute({
        "call_id": "box-exec-1", "before_resource_id": "box-a", "after_resource_id": "box-b", "observe_source": "state.g1.observe",
    }, ctx))
    assert swapped.payload["status"] == "unknown"

    # 3) Explicit-role observe from a different camera ("wrist") does NOT replace head terminal image
    ref_wrist = ResourceRef("blob:" + "9" * 64, "image/jpeg", "wrist", id="box-w", metadata={"camera": "wrist", "width": 640, "height": 480, "role": "post_attempt_observe"})
    memory.write(Record(session.id, session.task_id, "state.g1.observe", Domain.STATE, "tool_started", "running", {}, call_id="box-obs-w", id="r-ws", timestamp=base_ts + 6.0))
    memory.write(Record(session.id, session.task_id, "state.g1.observe", Domain.STATE, "tool_finished", "completed", {}, call_id="box-obs-w", id="r-we", resource_refs=(ref_wrist,), timestamp=base_ts + 7.0))
    host_aliases["image_8"] = {"record_id": "r-we", "resource_id": "box-w"}
    still_head = asyncio.run(tool.execute({"call_id": "box-exec-1"}, ctx))
    assert still_head.payload["status"] == "paired"
    assert (still_head.payload["before"]["alias"], still_head.payload["terminal"]["alias"]) == ("image_5", "image_7")

    # 4) Intervening user_input retry in host journal blocks pairing even when caller passes truncated records
    memory2 = Memory(tmp_path / "mem_img_retry")
    agent2 = Agent(None, ToolRegistry(), memory2, SkillStore(), ResourceManager())
    session2 = agent2.create_session("把碗放到目标区", "g1-619", "unitree.g1")
    cam_meta = {"camera": "head", "width": 640, "height": 480}
    rb = ResourceRef("blob:" + "a" * 64, "image/jpeg", "before", id="img-b", metadata=cam_meta)
    ra = ResourceRef("blob:" + "b" * 64, "image/jpeg", "after", id="img-a", metadata=cam_meta)
    ro = ResourceRef("blob:" + "c" * 64, "image/jpeg", "obs", id="img-o", metadata=cam_meta)
    rec_s2 = Record(session2.id, session2.task_id, "execution.unitree.pick_bowl", Domain.EXECUTION, "tool_started", "running", {}, call_id="exec-1", id="r-start", timestamp=base_ts + 1.0)
    rec_e2 = Record(session2.id, session2.task_id, "execution.unitree.pick_bowl", Domain.EXECUTION, "tool_finished", "completed", {"result": {"payload": {"before": "before.jpg", "after": "after.jpg"}}}, call_id="exec-1", id="r-end", resource_refs=(rb, ra), timestamp=base_ts + 2.0)
    rec_retry = Record(session2.id, session2.task_id, "user", Domain.PLANNING, "user_input", "recorded", {"answer": "你再来重试一下"}, id="r-retry", timestamp=base_ts + 3.0)
    rec_os2 = Record(session2.id, session2.task_id, "state.unitree.observe", Domain.STATE, "tool_started", "running", {}, call_id="obs-1", id="r-obs-s", timestamp=base_ts + 4.0)
    rec_oe2 = Record(session2.id, session2.task_id, "state.unitree.observe", Domain.STATE, "tool_finished", "completed", {}, call_id="obs-1", id="r-obs-e", resource_refs=(ro,), timestamp=base_ts + 5.0)
    for rec in (rec_s2, rec_e2, rec_retry, rec_os2, rec_oe2):
        memory2.write(rec)
    aliases2 = {
        "image_5": {"record_id": "r-end", "resource_id": "img-b"},
        "image_6": {"record_id": "r-end", "resource_id": "img-a"},
        "image_7": {"record_id": "r-obs-e", "resource_id": "img-o"},
    }
    tool2 = SelectAttemptImagesTool(agent=agent2, image_references_provider=lambda _s: aliases2)
    ctx2 = CallContext("c-sel2", session2.id, session2.task_id, "g1-619", asyncio.Event(), _noop_progress)
    retry_res = asyncio.run(tool2.execute({
        "call_id": "exec-1",
        "records": [r.to_dict() for r in (rec_s2, rec_e2, rec_os2, rec_oe2)],
    }, ctx2))
    assert retry_res.payload["status"] == "unknown" and "intervened" in retry_res.payload["reason"]


def test_full_agent_skillhub_loop_with_host_authoritative_records(tmp_path):
    spec = _sample_adapter_spec()
    profile = _sample_handoff_profile(adapter_spec=spec)

    class _ScriptedPlanner:
        def __init__(self):
            self.step = 0
            self.seen_skills = None

        async def decide(self, context):
            self.step += 1
            if self.step == 1:
                self.seen_skills = {s["id"] for s in context.data["skills"]}
                return Decision("read_skill", {"id": ORCHESTRATION_SKILL_ID, "offset": 0, "limit": 8000})
            if self.step == 2:
                return Decision("call_tool", {
                    "name": REVIEW_HANDOFF_TOOL,
                    "arguments": {"mode": "fixed_start_adapter", "adapter_spec_id": "box_ckpt_40000_spec"},
                })
            if self.step == 3:
                return Decision("call_tool", {
                    "name": SELECT_IMAGES_TOOL,
                    "arguments": {"call_id": "exec-retry-1"},
                })
            if self.step == 4:
                return Decision("call_tool", {
                    "name": SUMMARIZE_ATTEMPT_TOOL,
                    "arguments": {"task_kind": "tabletop_bowl", "execution_call_id": "exec-retry-1"},
                })
            return Decision("finish", {"outcome": "success", "message": "verified host-authoritative loop", "evidence_ids": []})

    planner = _ScriptedPlanner()
    memory = Memory(tmp_path / "mem_loop")
    agent = Agent(planner, ToolRegistry(), memory, SkillStore(), ResourceManager())
    host_aliases = {
        "image_5": {"record_id": "rec-exec-end", "resource_id": "img-before"},
        "image_6": {"record_id": "rec-exec-end", "resource_id": "img-after"},
        "image_7": {"record_id": "rec-obs-end", "resource_id": "img-obs"},
    }
    register_brain_skills(
        agent,
        profiles={profile.profile_id: profile},
        adapter_specs={"box_ckpt_40000_spec": spec},
        image_references_provider=lambda _s: host_aliases,
    )
    session = agent.create_session("把碗放到目标区", "g1-619", "unitree.g1")

    _write_adapter_evidence(memory, session.id, session.task_id, spec)
    cam_meta = {"camera": "head", "width": 640, "height": 480}
    ref_before = ResourceRef("blob:" + "a" * 64, "image/jpeg", "拿碗前", id="img-before", metadata=cam_meta)
    ref_after = ResourceRef("blob:" + "b" * 64, "image/jpeg", "本次拿碗调用结束后", id="img-after", metadata=cam_meta)
    ref_obs = ResourceRef("blob:" + "c" * 64, "image/jpeg", "Unitree 当前头部相机画面", id="img-obs", metadata=cam_meta)
    base_ts = session.created_at - 10.0
    for rec in (
        Record(session.id, session.task_id, "state.site.setup", Domain.STATE, "attempt_config", "recorded",
               {"attempt_config": {
                   "task_kind": "tabletop_bowl", "execution_call_id": "exec-retry-1",
                   "object_id": "bowl-1", "target_mark": "mark-v1", "rule_ref": "bowl-rule-v1",
               }},
               id="cfg-bowl-1", timestamp=base_ts + 0.5),
        Record(session.id, session.task_id, "execution.unitree.pick_bowl", Domain.EXECUTION, "tool_started", "running", {}, call_id="exec-retry-1", id="rec-exec-start", timestamp=base_ts + 1.0),
        Record(session.id, session.task_id, "execution.unitree.pick_bowl", Domain.EXECUTION, "tool_finished", "completed",
               {"result": {"payload": {"before": "before.jpg", "after": "after.jpg"}}},
               call_id="exec-retry-1", id="rec-exec-end", resource_refs=(ref_before, ref_after), timestamp=base_ts + 2.0),
        Record(session.id, session.task_id, "state.unitree.observe", Domain.STATE, "tool_started", "running", {}, call_id="obs-1", id="rec-obs-start", timestamp=base_ts + 3.0),
        Record(session.id, session.task_id, "state.unitree.observe", Domain.STATE, "tool_finished", "completed", {}, call_id="obs-1", id="rec-obs-end", resource_refs=(ref_obs,), timestamp=base_ts + 4.0),
    ):
        memory.write(rec)
    for idx, check in enumerate(("lifted", "released_upright", "inside_mark")):
        memory.write(
            Record(
                session.id, session.task_id, "state.site.review", Domain.STATE, "observation", "observed",
                {"attempt_observation": {
                    "task_kind": "tabletop_bowl", "execution_call_id": "exec-retry-1", "object_id": "bowl-1",
                    "target_mark": "mark-v1", "check": check, "value": True,
                    "source": "human_review", "verifier": "reviewer-1", "rule_ref": "bowl-rule-v1",
                }},
                id=f"obs-b-{idx}", resource_refs=(ref_obs,), timestamp=base_ts + 5.0 + idx,
            )
        )

    final_session = asyncio.run(agent.run(session.id))
    assert final_session.status == "completed"
    assert ORCHESTRATION_SKILL_ID in planner.seen_skills

    img_records = memory.search(filters={"session_id": session.id, "source": SELECT_IMAGES_TOOL, "event_type": "tool_finished"}, limit=5)
    assert len(img_records) == 1
    pair_payload = img_records[0].payload["result"]["payload"]
    assert pair_payload["status"] == "paired"
    assert (pair_payload["before"]["alias"], pair_payload["terminal"]["alias"]) == ("image_5", "image_7")

    ver_records = memory.search(filters={"session_id": session.id, "source": SUMMARIZE_ATTEMPT_TOOL, "event_type": "verification"}, limit=5)
    assert len(ver_records) == 1
    assert ver_records[0].payload["result"]["verification"]["conclusion"] == "success"
    assert len(ver_records[0].payload["result"]["verification"]["evidence"]) == 1

    ta_agent = TaskAwareAgent(planner, ToolRegistry(), Memory(tmp_path / "ta_mem"), SkillStore(), ResourceManager())
    handlers = register_brain_skills(ta_agent, profiles={profile.profile_id: profile}, adapter_specs={"box_ckpt_40000_spec": spec})
    assert set(handlers) == {REVIEW_HANDOFF_TOOL, SELECT_IMAGES_TOOL, SUMMARIZE_ATTEMPT_TOOL}


def test_p1_router_schema_rejects_inline_facts_config_picking_subsets_and_role_overrides(tmp_path):
    """ToolRouter schema gate (additionalProperties: false) blocks all bypass arguments before handler execution."""
    memory = Memory(tmp_path / "mem_router")
    agent = Agent(None, ToolRegistry(), memory, SkillStore(), ResourceManager())
    register_brain_skills(agent)
    session = agent.create_session("schema boundary check", "g1-619", "unitree.g1")

    for tool_name, bad_args in (
        (REVIEW_HANDOFF_TOOL, {"mode": "navigation_handoff", "profile": {"position_tolerance_m": 10.0}}),
        (REVIEW_HANDOFF_TOOL, {"mode": "navigation_handoff", "evidence_record_ids": ["ho-1"]}),
        (SELECT_IMAGES_TOOL, {"call_id": "e1", "before_resource_id": "img-a", "after_resource_id": "img-b"}),
        (SELECT_IMAGES_TOOL, {"call_id": "e1", "records": []}),
        (SUMMARIZE_ATTEMPT_TOOL, {"task_kind": "box_to_floor", "execution_call_id": "e1", "attempt_config_record_id": "cfg-1"}),
        (SUMMARIZE_ATTEMPT_TOOL, {"task_kind": "box_to_floor", "execution_call_id": "e1", "observation_record_ids": ["obs-1"]}),
        (SUMMARIZE_ATTEMPT_TOOL, {"task_kind": "box_to_floor", "execution_call_id": "e1", "observations": []}),
    ):
        call = asyncio.run(
            agent.router.invoke(
                tool_name,
                bad_args,
                session_id=session.id,
                task_id=session.task_id,
                robot_id="g1-619",
                robot_type="unitree.g1",
            )
        )
        assert call.status == "failed"
        assert call.error is not None and call.error.kind == Failure.INTERFACE
