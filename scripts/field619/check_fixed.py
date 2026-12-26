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
    "g1config/run.sh": "30791bbd7494f3e3cf4473f7a6b25fb4aaf78d47b95377c4bbda528438998bad",
    "g1config/commands.py": "909daea974e9a118ad3f1f9c51c256cf9812a9f06b7eb73c54c7f332bfb3226b",
    "g1config/channel.sh": "d5b0b5ddadcd12c18d0e2b019ea1adc8d11d58036b5952a04e06fa09f223ed93",
    "g1config/transport/arm.sh": "fbb4960a47f161d95e30dc2fe78a2222eb9a90ced027a4d87eb16a7a214b6b0b",
    "grasp/control/drive.py": "bfc4352f9f9a40fc1ff4866d27fd5510443ee0f5f54e8b99bd27e0f980e0932b",
    "grasp/skills/cli.py": "ebadd796f91721a0f48520ab2b02065dd02840baa6a3e828819b36590a2bdc91",
    "grasp/skills/actions.py": "09b278ca5daddd308b914e14e4cc5866267f80c05f6cf6db5dc4fcb4700c4755",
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


def open_transfer(root, *, parent, hand, operator, method="auto"):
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
                         ownership_reader=current_ownership)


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
