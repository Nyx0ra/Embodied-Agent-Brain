"""Integrity and closed client checks inside one isolated fixed transfer installation."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from uuid import uuid4
from xml.etree import ElementTree


def guard_record(properties):
    """A protected in-memory path cannot certify the active daemon or the board."""
    from .check_fixed import SOURCES

    rows = [json.loads(value) for key, value in properties if key == "controlled_guard_cycle"]
    if not rows:
        return None
    row, = rows
    children = row["children"]
    if (row["source"] != "memory_only" or row["status"] != "returned"
            or row["handler_sha256"] != SOURCES["grasp/skills/service.py"]
            or row["actions_sha256"] != SOURCES["grasp/skills/actions.py"]
            or row["physical_result_verified"] is not False
            or any(row[k] != 0 for k in ("external_sends", "device_reads", "real_connections", "real_service_receipts"))
            or [c["action"] for c in children] != ["grasp", "place"]
            or len(set(row["admitted"])) != 2 or row["admitted"] != [c["invocation_ref"] for c in children]
            or len({c["receiver_binding"] for c in children}) != 1
            or not all(c["receiver_binding"] and c["receiver_result_sha256"] and c["completed"] for c in children)
            or not {"grasp", "armed", "executing", "place", "handback"} <= set(row["denied_during"])):
        raise ValueError("incomplete_guarded_receiver")
    return dict(status="checked_in_memory_only", admitted=row["admitted"],
                guarded_phases=sorted(set(row["denied_during"])), handler_sha256=row["handler_sha256"],
                actions_sha256=row["actions_sha256"],
                real_connections=0, active_receiver_verified=False, station_exclusion_verified=False,
                physical_result_verified=False)


def station_record(properties):
    cases = [json.loads(value) for name, value in properties if name == "controlled_station_cycle"]
    if not cases:
        return None
    row, = cases
    if (row["source"] != "controlled_inputs" or row["handback"] != "handback_recorded"
            or row["calls"] != ["grasp", "place", "durable_release"]
            or len(row["child_ids"]) != 2 or len(set(row["child_ids"])) != 2
            or not {"grasp", "armed", "executing", "place", "handback"} <= set(row["guarded_phases"])
            or row["physical_result_verified"] is not False
            or any(row[k] != 0 for k in ("real_connections", "device_reads", "real_receipts"))):
        raise ValueError("incomplete_controlled_station")
    return dict(row, active_receiver_verified=False, station_exclusion_verified=False)


def client_records(properties, entry):
    """Verify exact client/host edges. None of these records is a physical action."""
    rows = [(name, json.loads(value)) for name, value in properties
            if name.startswith("client_host_") or name == "pinned_client_cycle"]
    if not rows:
        return None
    cases = dict(rows)
    if len(rows) != len(cases):
        raise ValueError("duplicate_controlled_client")
    if "pinned_client_cycle" not in cases:
        return dict(status="incomplete", missing=["pinned_client_cycle"], physical_result_verified=False)
    pinned = cases.pop("pinned_client_cycle", {})
    if (len(rows) != 4 or set(cases) != {"client_host_grasp", "client_host_place", "client_host_handback"}
            or pinned.get("source") != "memory_only" or pinned["real_connections"] != 0
            or pinned["real_service_receipts"] != 0 or not pinned["handback_exclusion_ref"]
            or pinned["traces"] != [["created", "connect", "peer_identity", "first_write", "heartbeat", "closed"]] * 2):
        raise ValueError("incomplete_controlled_client")
    children = pinned["children"]
    if (len(children) != 2 or children[0]["call_id"] == children[1]["call_id"]
            or children[0]["invocation_ref"] == children[1]["invocation_ref"]
            or not children[0]["skill_listener"] or children[0]["skill_listener"] != children[1]["skill_listener"]):
        raise ValueError("different_client_invocations")
    for action, child in zip(("grasp", "place"), children):
        if (child["action"] != action or not child["completed"] or not child["service_line_sha256"]
                or child["station_exclusion_ref"] != pinned["handback_exclusion_ref"]
                or child["body_ownership_at_check"] != "fdinfo_verified"
                or child["arm_ownership_at_check"] != "fdinfo_verified"
                or not 0 <= child["at_write_s"] - child["frame_stamp_s"] <= .25
                or not child["at_write_s"] <= child["write_returned_s"] <= child["frame_stamp_s"] + .25):
            raise ValueError("invalid_pinned_client_evidence")
    for index, action in enumerate(("grasp", "place", "handback")):
        row = cases["client_host_" + action]
        if (row["entry"] != entry or row["target"] != action or row["physical_result_verified"] is not False
                or row["real_connections"] != 0 or row["external_sends"] != 0
                or row["prior_grasp_fixture"] is not (index > 0) or len(row["views"]) != index + 1):
            raise ValueError("different_controlled_client_scope")
        if index == 2:
            if row["status"] != "needs_independent_review" or not row["control_returned"]:
                raise ValueError("incomplete_controlled_handback")
        else:
            child = row["children"][index]
            if (not child["stopped_before_first_write"] or child["dispatched"] is not False
                    or child["client_connection"] != "intercepted" or child["service_reply"] is not False
                    or row["traces"][-1] != ["connect_intercepted", "first_write_hook"]):
                raise ValueError("missing_client_interception")
    # Older records remain readable. A partial report cannot pass --rehearse.
    placements = {"pinned_client_cycle": children[1],
                  **{key: row["children"][1] for key, row in cases.items() if row["prior_grasp_fixture"]}}
    missing = [key + ".measured_support" for key, row in placements.items() if "measured_support" not in row]
    if missing:
        return dict(status="incomplete", missing=missing, physical_result_verified=False)
    for row in placements.values():
        support = row["measured_support"]
        if (type(support["measured_pixels"]) is not int or not 40 <= support["measured_pixels"] <= 841
                or support["depth_sha256"] != row["selection"]["depth_sha256"]):
            raise ValueError("different_measured_support")
    return dict(status="checked_in_memory_only", cases=sorted(dict(rows)), real_connections=0, sent=False,
                measured_place_checked=True, physical_result_verified=False, original_peer_checked=False)


def verify(root):
    inventory = root / "installed.json"
    if inventory.resolve(strict=True) != inventory:
        raise ValueError("redirected_inventory")
    record = json.loads(inventory.read_bytes())
    for name, expected in record["files"].items():
        path = root / name
        if (not path.is_relative_to(root) or path.resolve(strict=True) != path or not path.is_file()
                or sha256(path.read_bytes()).hexdigest() != expected):
            raise ValueError("changed_runtime_file")
    if any(path.is_symlink() or (path.is_file() and path != inventory
           and path.relative_to(root).as_posix() not in record["files"]) for path in root.rglob("*")):
        raise ValueError("unexpected_runtime_file")
    return record


def _restrict():
    blocked = []

    def closed(event, args):
        if (event.startswith(("socket.", "subprocess.", "os.exec", "os.spawn", "os.posix_spawn"))
                or event in ("os.fork", "os.system", "pty.spawn")
                or (event == "open" and str(args[0]).startswith(("/dev/video", "/dev/ttyUSB", "/dev/ttyACM")))):
            blocked.append(event)
            raise RuntimeError("disabled_in_station_rehearsal")

    sys.addaudithook(closed)
    return blocked


def _stories(root, manifest):
    """Reopen each task in a new native registry, with the observation source disconnected."""
    blocked = _restrict()
    from agent_v1.orchestrator import Limits
    from .story_check import open_story

    data = manifest["stories"]
    if sorted(data["prompts"]) != ["01", "02", "03", "04", "05"]:
        raise ValueError("missing_story_inputs")
    # Match the reviewed CLI defaults without importing any of its runnable modes.
    limits = Limits(max_turns=25, max_calls=24)
    rows = []
    folder = root.parent / ("opening-" + uuid4().hex)
    folder.mkdir(mode=0o700)
    for number, text in data["prompts"].items():
        report, _, _ = open_story(number, text, folder / number, limits, data["shelf_instruction"])
        rows.append(report)
    if blocked:
        raise ValueError("unexpected_story_access")
    result = dict(status="checked_until_observation", topagent=manifest["topagent"], stories=rows,
                  output=folder.name, audit_blocks=blocked, execution_authorized=False, physical_result_verified=False,
                  model_requests=0, external_sends=0, device_reads=0, sent=False)
    with (folder / "openings.json").open("x", encoding="utf-8") as f:
        json.dump(result, f, allow_nan=False)
    print(json.dumps(result, allow_nan=False))
    return 0


def _rehearse(root, manifest):
    """Run only the pinned in-memory cases. No plugin discovery or actual socket."""
    import tempfile

    out = root.parent / ("check-" + uuid4().hex)
    out.mkdir(mode=0o700)
    tempfile.tempdir = str(out)
    os.environ.update(PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", FIXED_619_STATION_SOURCE=str(Path.home() / "robot"))
    xml = out / "client.xml"
    blocked = _restrict()
    from contextlib import redirect_stdout, redirect_stderr
    import pytest
    from .fixed_client import OriginalClient
    OriginalClient.workstation()
    with (out / "result.log").open("x", encoding="utf-8") as log, redirect_stdout(log), redirect_stderr(log):
        rc = pytest.main(["-q", "-p", "no:cacheprovider", "-o", "junit_family=legacy",
                          "--junitxml", str(xml), "--confcutdir", str(root),
                          "tests/test_fixed_client.py", "tests/test_fixed_admission.py",
                          "tests/test_fixed_guard.py", "tests/test_fixed_guard_locks.py",
                          "tests/test_fixed_arm_gate.py", "tests/test_fixed_arm_stream.py",
                          "tests/test_fixed_window_evidence.py", "tests/test_fixed_window_locks.py",
                          "tests/test_fixed_departure.py", "tests/test_station_offline.py",
                          "--deselect=tests/test_fixed_departure.py::test_readback_retained_window_with_controlled_kernel",
                          "tests/test_fixed_flow.py", "tests/test_fixed_viewer_flow.py",
                          "tests/test_cup_viewer.py", "tests/test_cup_sample.py", "tests/test_cup_perception.py",
                          "tests/test_cup_placement.py",
                          "--deselect=tests/test_cup_placement.py::test_retained_view_without_manual_selection",
                          "tests/test_cup_autonomy.py::test_agent_observe_stops_before_transport[side_left-portable]",
                          "tests/test_cup_autonomy.py::test_current_agent_proposals_through_guarded_client[side_left-portable]",
                          "tests/test_cup_outcome.py::test_local_depth_change_requires_direct_measurement_in_both_frames",
                          "tests/test_single_cup_compare_only.py",
                          "tests/test_fixed_station.py", "tests/test_fixed_lock_backup.py",
                          "tests/test_fixed_receiver_abort.py", "tests/test_fixed_heartbeat.py",
                          "tests/test_fixed_sender.py", "tests/test_fixed_preview_refresh.py",
                          "tests/test_stock_web_client.py", "tests/test_stock_web_backend.py",
                          "tests/test_stock_guarded_engine.py", "tests/test_fixed_observation_review.py",
                          "--deselect=tests/test_fixed_lock_backup.py::test_temporary_orphan_retains_nav_and_arm_after_real_parent_exit",
                          "--deselect=tests/test_fixed_window_locks.py::test_temp_paths_share_arm_body_only_with_child_through_parent_close",
                          "tests/test_fixed_run.py::test_console_path_uses_two_distinct_preflights_and_one_closed_click",
                          "tests/test_fixed_run.py::test_console_compares_sample_and_current_cup_and_only_measures_after_cutoff"])
    result = dict(status="hold", case_source="controlled_inputs_and_memory_peer", output=out.name,
                  python=sys.version.split()[0], topagent=manifest["topagent"], audit_blocks=blocked,
                  execution_authorized=False, physical_result_verified=False)
    if xml.is_file():
        report = ElementTree.fromstring(xml.read_bytes()).find("testsuite")
        result.update(tests=int(report.get("tests")), xml_sha256=sha256(xml.read_bytes()).hexdigest())
        if not rc and not blocked and all(report.get(k) == "0" for k in ("skipped", "errors", "failures")):
            rows = client_records(((p.get("name"), p.get("value")) for p in report.iter("property")),
                                  "1915506_native_continuation")
            admission = guard_record((p.get("name"), p.get("value")) for p in report.iter("property"))
            managed = station_record((p.get("name"), p.get("value")) for p in report.iter("property"))
            if rows and admission and managed:
                result.update(rows, device_reads=0, admission=admission, station_window=managed)
    print(json.dumps(result, allow_nan=False))
    return 0 if result["status"] == "checked_in_memory_only" else 2


def main(argv):
    root = Path.cwd()
    if Path(__file__).resolve() != root / "scripts/field619/station_check.py":
        raise ValueError("unexpected_runtime_root")
    manifest = verify(root)
    if argv == ["--stock-preview"]:
        from .stock_preview import main as preview
        return preview(root, manifest)
    if argv == ["--departure"]:
        from .fixed_departure import departure
        report = departure(root.parent / "operator-windows")
        print(json.dumps(report, ensure_ascii=False, allow_nan=False))
        return 0 if report["status"] == "resources_clear" else 2
    if argv == ["--progress"]:
        blocked = _restrict()
        from .fixed_progress import progress
        report = progress(root.parent / "operator-windows", sha256((root / "installed.json").read_bytes()).hexdigest())
        if blocked:
            raise ValueError("unexpected_station_inspection_access")
        print(json.dumps(report, ensure_ascii=False, allow_nan=False))
        return 0 if report["status"] != "hold" else 2
    if argv == ["--offline-only"]:
        from .check_station_offline import check
        out = root.parent / ("offline-" + uuid4().hex)
        out.mkdir(mode=0o700)
        result = check(Path.home() / "robot", out)
        result["output"] = out.name
        with (out / "result.json").open("x", encoding="utf-8") as fh:
            json.dump(result, fh, allow_nan=False)
        print(json.dumps(result, allow_nan=False))
        return 0
    if argv == ["--window-only"]:
        blocked = _restrict()
        from .fixed_window import inspect_latest
        report = inspect_latest(root.parent / "operator-windows")
        if blocked:
            raise ValueError("unexpected_station_inspection_access")
        print(json.dumps(report, allow_nan=False))
        return 0 if report["status"] in ("no_history", "closed", "never_armed") else 2
    if argv == ["--assemble-only"]:
        blocked = _restrict()
        from .fixed_assembly import assembly
        out = root.parent / ("assembly-" + uuid4().hex)
        out.mkdir(mode=0o700)
        result = assembly(Path.home() / "robot", out)
        if blocked:
            raise ValueError("unexpected_station_assembly_access")
        result.update(output=out.name, audit_blocks=blocked)
        with (out / "result.json").open("x", encoding="utf-8") as f:
            json.dump(result, f, allow_nan=False)
        print(json.dumps(result, allow_nan=False))
        return 0
    if argv == ["--stories-only"]:
        return _stories(root, manifest)
    if argv == ["--rehearse"]:
        return _rehearse(root, manifest)
    from .fixed_run import main as run
    return run(argv)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
