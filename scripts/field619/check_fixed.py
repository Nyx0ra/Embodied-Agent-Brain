"""Fixed-station evidence adapter. Imports only unless --status is explicit.

No action runner, command preview endpoint, monitor startup, or camera read.
--status uses the existing dashboard, including its camera status query.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from time import monotonic

from scene_memory.field_camera import FieldCamera
from scene_memory.fixed_bridge import begin_bridge
from scene_memory.fixed_trial import FixedTrial
from scene_memory.g1config_status import review_g1config_status
from scripts.field619.read_status import READER, read_snapshot, workstation_clock_id


# Files read in place on the workstation. The organization checkout lacks
# the commands.py wrapper. It cannot certify this invocation path.
SOURCES = {
    **{"g1config/" + path: value for path, value in READER.items()},
    "g1config/run.sh": "2b999d00972a3f2b138cc808dc04b4e6858dbe4fa387ade142b1045d79fe73be",
    "g1config/commands.py": "9ec97d7be06a01b2d5aa243f2c83fd6c39d1573d1342186b2e466d89cd58dc63",
    "g1config/channel.sh": "d5b0b5ddadcd12c18d0e2b019ea1adc8d11d58036b5952a04e06fa09f223ed93",
    "g1config/transport/arm.sh": "801e001ab9d93b6f2e28bd8584469ad06705b6331950c8026df86ccf38dc7572",
    "grasp/control/drive.py": "6c62969d780807e9bb4f4c050867d3f2b470d628ec105b26880a2f55a09e3f9f",
    "grasp/skills/cli.py": "8f272e3ecd8c5aff5df813260958f8865549f345d7be1dfb3390bf90a3e825b7",
    "grasp/skills/protocol.py": "3f65f365ce76c8f0da0db4d2289d35f712e9f8b0b44b9ba56afcb1871996537f",
    "grasp/skills/service.py": "a38ccf7e2c121a173902ad640419d7d20c3a535bd4df1ec00113f15a3e40d45c",
    "grasp/skills/routes.py": "2f8de8ceea06d24aff64f0a03f6e7056b49b8a91c4d043dfeffac3aa22ffafd1",
    "grasp/skills/actions.py": "fba14ed9f32661bce1fb15d8f3f7c5f606a66fdbb5b61ae05c82e888ac82c0a9",
    "grasp/web/actions.py": "6937fd5818f656fd73cb7e9848e97125f5edbe79d117afb85ada3b807a7b9ada",
    "grasp/camera/service.py": "311b3badaa573d67650669e5f70e237849b36b05edaf5f190d06bbb838201e29",
}


def source_check(base):
    observed = {}
    for relative in SOURCES:
        path = base / relative
        observed[relative] = (sha256(path.read_bytes()).hexdigest()
                              if path.resolve() == path and path.is_file() else None)
    if observed != SOURCES:
        raise ValueError("unreviewed_sources " + ", ".join(p for p in SOURCES if SOURCES[p] != observed[p]))
    return observed


def read_station():
    """Diagnostic baseline only. A recorder must obtain its own fresh windows."""
    root = Path.home() / "robot"
    files = source_check(root)
    checkpoint = begin_bridge(root / "grasp", dict(run_id="diagnostic-only", task_id="fixed-check",
                                                   call_id="bridge-read", scene_version=1))
    snapshot = read_snapshot()
    now = monotonic()
    state = review_g1config_status(snapshot, now=now, clock_id=workstation_clock_id())
    return dict(observed=files, window=checkpoint, snapshot=snapshot, observed_s=now, dashboard=state,
                status="diagnostic_only", bridge_evidence="reason" not in checkpoint,
                sent=False, allows_motion=False, execution_authorized=False, physical_result_verified=False)


def open_trial(folder, *, run_id, task_id, hand, operator, live=False):
    """For the separately authorized host. Construction does not capture."""
    root = Path.home() / "robot"
    source_check(root)
    dex = root / "grasp"
    if (dex / ".camera.sock").is_symlink():
        raise ValueError("redirected_camera_socket")
    if live:
        from .fixed_session import SelectedCamera
        camera = SelectedCamera(folder, "C", socket_path=dex / ".camera.sock")
    else:
        camera = FieldCamera(folder, "C", socket_path=dex / ".camera.sock")
    return FixedTrial(folder, run_id=run_id, task_id=task_id, operator=operator,
                      hand=hand, clock_id=workstation_clock_id(), snapshot=read_snapshot,
                      dex_root=dex, camera=camera, live=live)


def open_transfer(root, *, parent, hand, operator, method="auto", require_wire=False, managed=None):
    """Create one attachment for an already-approved host call. No acquisition."""
    from scene_memory.fixed_transfer import FixedTransfer
    from .fixed_session import SelectedCamera, current_ownership

    installation = Path.home() / "robot"
    source_check(installation)
    dex = installation / "grasp"
    socket = dex / ".camera.sock"
    if socket.is_symlink():
        raise ValueError("redirected_camera_socket")
    return FixedTransfer(root, parent=parent, hand=hand, operator=operator, method=method,
                         clock_id=workstation_clock_id(), snapshot=read_snapshot, dex_root=dex,
                         camera=lambda folder: SelectedCamera(folder, "C", socket_path=socket),
                         ownership_reader=current_ownership if managed is None else managed.ownership,
                         managed=managed, require_wire=require_wire)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--status", action="store_true", help="Read the existing workstation dashboard once")
    args = parser.parse_args(argv)
    if not args.status:
        from PIL import Image
        Image.init()
        if not {"JPEG", "PNG"} <= Image.OPEN.keys():
            raise ValueError("missing_image_decoder")
        print("imports_ok (no station access)")
        return 0
    try:
        print(json.dumps(read_station(), ensure_ascii=False, allow_nan=False))
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        reason = str(error) if isinstance(error, ValueError) else type(error).__name__
        print(json.dumps(dict(status="unknown", reason=reason, execution_authorized=False)))
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
