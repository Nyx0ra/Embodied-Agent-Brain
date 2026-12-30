"""05 on the integrated G1config sport handoff. No process, key or HTTP client.

Pass the returned registry as native_registry and its shelve_bowl spec to
story_registry. The workstation operator must deduplicate by run_id/call_id,
record the actual check.* directory and retain control until the usual return.
"""
from copy import deepcopy
from dataclasses import replace

from .action_evidence import _id
from .field_shared_shelf import SHELF_ARTIFACT, SHELF_WEIGHT, review_story_shelf
from .topagent_handoff import _latest
from .topagent_skills import DOCUMENTED, SHELF
from .v6_log import _matches, _require, digest


ENTRY = "g1config_vla"


def _entry():
    return dict(cwd="g1config", argv=["bash", "run.sh", "vla", SHELF, str(DOCUMENTED[SHELF])],
                expected_weight_sha256=SHELF_WEIGHT)


def _handoff(args, ctx, session, review_for, catalog):
    from agent_v1.external import _unique
    from agent_v1.observation import frame_objects
    from agent_v1.workstation import _request

    call = session.state["calls"][ctx.call_id]
    obs = _latest(ctx.observations)
    _require((session.run_id, session.task_id) == (ctx.run_id, ctx.task_id)
             and _matches(session.state["story_context"], number="05", catalog=digest(catalog))
             and _matches(call, skill="shelve_bowl", role="action", status="running",
                          native_return=True, args=args, step_id=ctx.step_id, scene_version=ctx.scene_version)
             and ctx.skill == call["skill"] and _id(call.get("approved_by")) and not ctx.retry
             and digest(obs) == digest(_latest(session.state["observations"])),
             "approved_native_shelf_call_required")
    checked = review_story_shelf(session, step_id=ctx.step_id, args=args, catalog=catalog, review_for=review_for)
    _require(checked["status"] == "preview_only" and checked.get("release_applicability"), checked["reason"])
    # Keep upstream role, hand and ambiguity checks. Its legacy argv and
    # /select payload never leave this function. G1config selects in start.sh.
    command = _request(args, ctx)
    _require(_matches(command, task=SHELF, step=DOCUMENTED[SHELF],
                      observation_id=checked["observation_ids"][-1]), "unexpected_shelf_release")
    _unique({oid: dict(row, noun=row.get("noun", row.get("label")))
             for oid, row in frame_objects(obs).items()}, args, ctx.skill)
    fields = ("run_id", "task_id", "call_id", "step_id", "skill", "args", "scene_version", "observation_id")
    info = dict(task=SHELF, step=DOCUMENTED[SHELF], artifact_id=SHELF_ARTIFACT, entrypoint=ENTRY)
    request = dict({k: command[k] for k in fields}, **info, **_entry(), image_sha256=obs["data"]["image_sha256"],
                   release_applicability=checked["release_applicability"])
    return request, info


def build_station_registry(*, session_for, review_for, catalog, lease, submit,
                           active_controllers, still_current, **native_ports):
    """Replace only the native 05 entry. The existing accept_return owns lease release.

    submit is the trusted operator handoff port, not a shell. No automatic
    selection, retry or approval. Keep the operator's original return with
    entrypoint/task/step/artifact_id plus the independent process evidence.
    """
    from agent_v1.external import build_registry

    _require(lease and callable(session_for) and callable(review_for), "shelf_station_ports_required")
    registry = build_registry(lease=lease, submit=submit, active_controllers=active_controllers,
                              still_current=still_current, **native_ports)
    spec = registry.get("shelve_bowl")

    def action(args, ctx):
        key = ctx.run_id, ctx.task_id, ctx.call_id
        claimed = False
        try:
            lease.claim(key)
            claimed = True
            request, info = _handoff(args, ctx, session_for(), review_for, catalog)
            _require(still_current(ctx, deepcopy(_latest(ctx.observations))) is True, "observation_expired")
            active = active_controllers()
            _require(isinstance(active, (list, tuple, set)) and not active, "unknown_or_busy_controller")
            ctx.emit("operator_handoff", request=deepcopy(request), control_returned=False)
        except Exception as exc:
            if claimed:
                lease.release(key)
            reason = str(exc)[:180] if isinstance(exc, ValueError) else type(exc).__name__
            ctx.emit("precondition_refused", error=reason, sent=False)
            return dict(status="rejected", data=dict(sent=False, error=reason))
        try:
            accepted = submit(deepcopy(request)) is True
        except Exception:
            accepted = False
        return dict(status="pending" if accepted else "unknown", data=dict(handoff=info, control_returned=False))

    registry.register(replace(spec, handler=action, version=spec.version + "-619-vla"), replace=True)
    return registry


def review_station_trace(request, *, logs_dir, directory, started_ns, ended_ns):
    """Trusted collector binds the observed directory to the request at launch.

    Parse the single exported trace without inferring an Agent ID from its
    timestamps. This supplement never proves actual weights or control return.
    """
    from .field_shelf_return import review_shelf_return

    _require(_matches(request, task=SHELF, step=DOCUMENTED[SHELF], artifact_id=SHELF_ARTIFACT,
                      entrypoint=ENTRY, skill="shelve_bowl", **_entry())
             and type(started_ns) is type(ended_ns) is int and 0 < started_ns < ended_ns,
             "invalid_shelf_export_scope")
    trace = review_shelf_return(logs_dir, request=dict(request, started_ns=started_ns), ended_ns=ended_ns)
    _require(_matches(trace, status="native_trace_only", directory=directory, time_compatible=True,
                      request_matches_selection=True, return_501_reported=True), "shelf_station_trace_conflict")
    scope = ("run_id", "task_id", "call_id", "step_id", "scene_version", "observation_id",
             "task", "step", "entrypoint", "artifact_id", "args", "image_sha256")
    return dict(trace, **{k: deepcopy(request[k]) for k in scope})
