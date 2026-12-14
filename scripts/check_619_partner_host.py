"""Read only bundled inputs. Rebuild the local, fixed-reader service at each step."""
import argparse
import asyncio
from hashlib import sha256
import json
from pathlib import Path
import sys
from zipfile import Path as ZipPath, ZipFile

from scene_memory.demo_cli import compare_trace
from scene_memory.demo_contract import review_packet
from scripts.check_619_demo_routes import block_network
from scripts.replay_619_task_facts import read_once


async def replay_case(source, directory):
    directory.mkdir()
    trace = directory / "host.jsonl"
    with source.open("rb") as inputs, trace.open("x", encoding="utf-8") as output:
        packet = json.loads(inputs.readline())
        if packet["rows"] != []:
            raise ValueError("checkpoint must not include future evidence")
        session, native = await read_once(directory, kind=packet["kind"], checkpoint=packet["checkpoint"])
        while True:
            index = len(packet["rows"])
            output.write(json.dumps(dict(native, through=index), ensure_ascii=False, allow_nan=False) + "\n")
            if review_packet(packet) != {k: v for k, v in native.items() if k != "fact_record_ids"}:
                raise ValueError(f"host mismatch at {source.name} step {index}")
            line = inputs.readline()
            if not line:
                break
            row = json.loads(line)
            packet["rows"].append(row)
            _, native = await read_once(directory, sid=session, observation=row)
    with trace.open("rb") as stream:
        return compare_trace(source, stream)


async def replay_bundle(bundle, out):
    out.mkdir(parents=True)
    with ZipFile(bundle) as archive:
        names = [n for n in archive.namelist() if n.startswith("inputs/")]
        if sorted(names) != [f"inputs/{i:03}.jsonl" for i in range(1, 35)]:
            raise ValueError("incomplete or unexpected input set")
        cases = {}
        for name in sorted(names):
            key = Path(name).stem
            cases[key] = await replay_case(ZipPath(archive, name), out / key)
    report = dict(synthetic=True, reader="fixed_task_facts", physical_result_verified=False,
                  real_dispatch_authorized=False, bundle_sha256=sha256(bundle.read_bytes()).hexdigest(),
                  prefixes=sum(c["through"] + 1 for c in cases.values()), cases=cases)
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if any(c["mismatched"] for c in cases.values()):
        raise ValueError("decision mismatch")
    print(len(cases), "cases,", report["prefixes"], "prefixes matched")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with asyncio.Runner() as runner:
        sys.addaudithook(block_network)
        runner.run(replay_bundle(args.bundle, args.out))
