"""Opt-in TopAgent pixel binding for one host-owned recording, with a read-only CLI.

Importing this module, constructing the adapter, and inspecting a journal never
access a camera or controller. The live selection callback is for the approved
workstation process only. No command runner is installed by this module.
"""
from argparse import ArgumentParser
import json
from pathlib import Path

from core.structured_output import strict_json
from scene_memory.topagent_entry import reviewed_bridge
from scene_memory.topagent_handoff import _before
from scene_memory.topagent_steps import _inventory
from scene_memory.v6_log import _matches, _require
from .check_fixed import open_transfer
from .fixed_session import select_once


def fixed_host(root, *, frame_for, inventory_for_frame, hand, method, lease, active_controllers,
               require_wire=False, station_exclusion=None):
    """Use the host's normal observer and shared lease, and the reviewed station reader.

    The host owns raw observation storage. The initial and final preflight
    frames use the real camera format. Neither one substitutes for a local
    pixel click, a holding observation or the independent post-return view.
    """
    def observe(_, ctx):
        meta, jpeg = frame_for(ctx)
        result = _before(ctx, meta, jpeg)
        return _inventory(result["observations"][0]["data"], jpeg, inventory_for_frame)

    def create(parent, operator):
        window = getattr(station_exclusion, "managed", None)
        return open_transfer(root, parent=parent, hand=hand, method=method, operator=operator,
                             **({"managed": window} if window is not None else {}),
                             **({"require_wire": True} if require_wire else {}))

    bridge, _ = reviewed_bridge()
    return bridge.fixed_host(observe=observe, open_trial=create, hand=hand,
                             lease=lease, active_controllers=active_controllers, station_exclusion=station_exclusion)


def record_selection(adapter, *, action, operator_record, review_ref):
    """For an authorized live callback. Keep caller-supplied state and exact child IDs."""
    trial = adapter.trial
    try:
        approval = adapter.current_approval()
        child = trial.child(action)
        _require(_matches(operator_record, **child, operator=approval["approved_by"],
                          clock_id=trial.meta["clock_id"]), "different_operator_or_child")
        noun = approval["noun"] if action == "grasp" else "table"
        if trial.require_wire:
            _require(not any(k in operator_record for k in
                             ("approved_observation_id", "approved_object_id", "same_container")),
                     "unexpected_preconfirmed_selection")
            operator_record = dict(operator_record, approved_observation_id=approval["observation_id"],
                                   approved_object_id=approval["object_id"])
        return select_once(trial, trial.observation_call(child["scene_version"]),
                           operator=operator_record, noun=noun, review_ref=review_ref,
                           register=trial.register)
    except BaseException as exc:
        if trial and trial.stage != "paused":
            trial.pause(str(exc) if type(exc) is ValueError and str(exc).isidentifier()
                        else "fixed_selection_interrupted")
        raise


def main():
    parser = ArgumentParser(description="Review one saved fixed host checkpoint, read only.")
    parser.add_argument("--root", type=Path, required=True, help="Local transfer evidence parent")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Original TopAgent checkpoint")
    args = parser.parse_args()
    try:
        bridge, _ = reviewed_bridge()
        report = bridge.inspect_fixed_host(strict_json(args.checkpoint.read_bytes()), args.root)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        print(json.dumps(dict(status="paused", reason=str(exc), control_returned=None, holding=None,
                              next_action="query_original_call_only", resend=False), ensure_ascii=False))
        raise SystemExit(2)
    print(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
