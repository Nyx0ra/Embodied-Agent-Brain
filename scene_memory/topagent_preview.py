"""Compare 619 shelf preview records. There is deliberately no dispatch path."""
import re

from .topagent_skills import DOCUMENTED, SHELF
from .v6_log import _matches, _require

_SCRIPT = "skills/start.sh"


def _selection(value):
    _require(_matches(value, task=SHELF, step=DOCUMENTED[SHELF]) and len(value) == 2,
             "Expected only the documented second-shelf task and integer checkpoint step")


def shelf_preview(selection, field):
    """Project a reviewed selection into both formats using a files-only snapshot."""
    _selection(selection)
    _require(_matches(field, scope="files_only", execution_authorized=False, service_checked=False)
             and isinstance(field.get("paths"), dict) and isinstance(field.get("start_tasks"), list)
             and SHELF in field["start_tasks"] and isinstance(field.get("checkpoints"), list),
             "Missing read-only 619 launcher inventory")
    sha = field["paths"].get(_SCRIPT)
    _require(isinstance(sha, str) and re.fullmatch("[0-9a-f]{64}", sha),
             "Missing launcher fingerprint")
    candidates = [c for c in field["checkpoints"] if _matches(c, **selection)]
    _require(len(candidates) == 1 and _matches(candidates[0], weights_present=True,
             config_present=True, state_dim=41, action_dim=76)
             and isinstance(candidates[0].get("run"), str) and candidates[0]["run"].strip(),
             "Missing, ambiguous or incompatible 619 checkpoint metadata")
    prefix = ["bash", "/opt/robot/" + _SCRIPT, SHELF]
    return dict(
        mode="offline_projection", actual_host_request=False, sent=False,
        execution_authorized=False, physical_result_verified=False,
        selection_request=dict(stage="selection_request", method="POST", path="/select",
                               body=dict(selection), sent=False),
        vla_start_preview=dict(stage="vla_start_preview", **selection,
                               argv=[*prefix, str(selection["step"])], stop_argv=[*prefix, "stop"],
                               operator_required=True, execution_authorized=False, sent=False),
        inventory=dict(observed_at=field.get("observed_at"), script_sha256=sha,
                       checkpoint=dict(candidates[0]), service_checked=False))


def _check_event(rows, expected):
    action, = [r for r in rows if r["tool"] == "shelve_bowl" and r["status"] == "ok"]
    args, call = action["args"], action["call_id"]
    _require(isinstance(call, str) and call.strip() and _matches(args, layer=2)
             and _matches(action["result"], call_id=call, skill="shelve_bowl", step_id=args["step_id"])
             and _matches(action["result"]["data"], simulated=True, sent=False)
             and all(_matches(e, skill="shelve_bowl", call_id=call, step_id=args["step_id"], sent=False)
                     for e in action["io"]), "Unrelated or transmitted shelf action")
    event, = [e for e in action["io"] if e["stage"] in ("selection_request", "vla_start_preview")]
    _require(_matches(event, **expected), f"Unexpected {expected['stage']} format or authorization")
    if expected["stage"] == "selection_request":
        _selection(event["body"])
    return call


def compare_previews(host, g1vla, field, skills, legacy=None):
    """Check archived reports independently. Their calls never identify a common attempt."""
    replay = host["replay"]
    _require(_matches(replay, mode="simulated_report_replay", sent=False)
             and _matches(g1vla, mode="synthetic_report_inspection", execution_authorized=False,
                          physical_result_verified=False), "Expected offline reports")
    entry = skills["catalog"][SHELF]
    _require(_matches(entry, configured=True, instruction_matches=True,
                      documented_step=DOCUMENTED[SHELF], release_step=DOCUMENTED[SHELF])
             and "shelve_bowl" in entry["simulation_tools"], "Shelf release mismatch")
    result = shelf_preview(replay["selection_preview"], field)
    old = dict(run_id=replay["original_run"], checked="body_only")
    if legacy is not None:
        _require(_matches(legacy["summary"], run_id=old["run_id"], synthetic=True, profile="offline"),
                 "Legacy report does not match the replay")
        old.update(call_id=_check_event(legacy["rows"], result["selection_request"]),
                   checked="selection_request")
    new = dict(run_id=g1vla["run_id"], checked="vla_start_preview",
               call_id=_check_event(g1vla["rows"], result["vla_start_preview"]))
    return dict(result, legacy=old, g1vla=new, same_selection=True, same_transport=False)
