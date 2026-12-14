"""Build the offline 619 handoff from an explicit allowlist. No host, remote or model."""
import argparse
import json
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from scene_memory.demo_contract import VERSION
from scripts.check_619_demo_routes import block_network
from scripts.fixture_619_partner import partner_cases

ROOT = Path(__file__).resolve().parents[1]
NOTE = ROOT / "OFFLINE.md"
MODULES = ("demo_cli", "demo_contract", "action_evidence", "task_chain", "guest_setup",
           "table_transfer", "meeting_cleanup", "box_outcome", "borrowed_cup", "cup_demo",
           "desk_reinspection", "desk_placement")


def _line(value):
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True) + "\n").encode()


def pack(out):
    contents = {"README.md": NOTE.read_bytes()}
    for module in MODULES:
        name = f"scene_memory/{module}.py"
        contents[name] = (ROOT / name).read_bytes()
    answers = {}
    for n, (name, kind, cp, rows, expected) in enumerate(partner_cases(), 1):
        key = f"{n:03d}"
        header = dict(contract_version=VERSION, kind=kind, checkpoint=cp, rows=[])
        contents[f"inputs/{key}.jsonl"] = _line(header) + b"".join(map(_line, rows))
        answers[key] = dict(case=name, expected=expected)
    contents["checks/expected.json"] = _line(answers)
    out.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(out, "x") as archive:
        for path, content in contents.items():
            archive.writestr(ZipInfo(path, (2026, 12, 14, 0, 0, 0)), content, compress_type=ZIP_DEFLATED)
    return len(answers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    sys.addaudithook(block_network)
    print(pack(args.out), "synthetic cases")
