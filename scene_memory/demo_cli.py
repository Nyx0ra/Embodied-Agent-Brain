"""Offline adapter for 619. The review API never reads a case file or answer key."""
import argparse
import json
from pathlib import Path
import sys

from .demo_contract import review_packet


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate field")
    return result


def _read(data):
    return json.loads(data, object_pairs_hook=_unique)


def read_prefix(path, through):
    """Read exactly the requested evidence prefix, including zero rows."""
    if through < 0:
        raise ValueError("negative prefix")
    with path.open("rb") as stream:
        packet = _read(stream.readline())
        if not isinstance(packet, dict) or packet.get("rows") != []:
            raise ValueError("expected checkpoint first")
        for _ in range(through):
            line = stream.readline()
            if not line:
                raise ValueError("prefix extends beyond available evidence")
            packet["rows"].append(_read(line))
    return packet


def compare_trace(path, trace):
    """Stop before consuming the next fixture receipt if the host proposal differs."""
    with path.open("rb") as stream:
        packet = _read(stream.readline())
        if not isinstance(packet, dict) or packet.get("rows") != []:
            raise ValueError("expected checkpoint first")
        while True:
            through = len(packet["rows"])
            line = trace.readline()
            if not line:
                raise ValueError("missing host decision")
            actual = _read(line)
            if (not isinstance(actual, dict) or type(actual.get("through")) is not int
                    or actual["through"] != through or actual.get("session_id") != packet["checkpoint"]["session_id"]
                    or not {"decision", "action"} <= actual.keys()):
                raise ValueError("unmatched host record")
            result = review_packet(packet)
            expected = {k: result[k] for k in ("decision", "action")}
            received = {k: actual[k] for k in expected}
            if expected != received:
                return dict(mismatched=True, through=through, reference=expected, received=received,
                            synthetic=True, real_dispatch_authorized=False)
            row = stream.readline()
            if not row:
                if trace.readline():
                    raise ValueError("host decisions beyond fixture")
                return dict(mismatched=False, through=through, synthetic=True, real_dispatch_authorized=False)
            packet["rows"].append(_read(row))


def check_cases(root):
    """Feed one row at a time, then load the separate hand-written assertions."""
    results = {}
    for path in sorted((root / "inputs").glob("*.jsonl")):
        skills, items, destinations = [], [], []
        with path.open("rb") as stream:
            packet = _read(stream.readline())
            if not isinstance(packet, dict) or packet.get("rows") != []:
                raise ValueError("expected checkpoint first")
            while True:
                result = review_packet(packet)
                if result["real_dispatch_authorized"] is not False or result["physical_result_verified"] is not False:
                    raise ValueError("unexpected execution scope")
                action = result["action"]
                if action:
                    skills.append(action["skill"])
                    items.append(action["item_id"])
                    destinations.append(action["destination_id"])
                line = stream.readline()
                if not line:
                    break
                packet["rows"].append(_read(line))
        results[path.stem] = dict(status=result["status"], skills=skills, item_ids=items,
                                  destination_ids=destinations)
    answers = _read((root / "checks" / "expected.json").read_bytes())
    if not results or not isinstance(answers, dict) or results.keys() != answers.keys():
        raise ValueError("incomplete case set")
    mismatched = [key for key in results if results[key] != answers[key]["expected"]]
    return dict(cases=len(results), mismatched=mismatched, synthetic=True, real_dispatch_authorized=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true", help="check every bundled case after replay")
    group.add_argument("--stdin", action="store_true", help="read one UTF-8 JSON packet from stdin")
    group.add_argument("--case", help="anonymous input ID such as 001")
    parser.add_argument("--compare", action="store_true", help="compare host JSONL on stdin up to first divergence")
    parser.add_argument("--through", type=int, help="number of rows to include after checkpoint (default 0)")
    args = parser.parse_args()
    if args.through is not None and args.case is None:
        parser.error("--through requires --case")
    if args.compare and (not args.case or args.through is not None):
        parser.error("--compare requires --case without --through")
    try:
        if args.check:
            result = check_cases(Path.cwd())
        elif args.stdin:
            result = review_packet(_read(sys.stdin.buffer.read()))
        else:
            if len(args.case) != 3 or not args.case.isascii() or not args.case.isdigit():
                raise ValueError("expected three digit case ID")
            path = Path("inputs") / (args.case + ".jsonl")
            result = (compare_trace(path, sys.stdin.buffer) if args.compare
                      else review_packet(read_prefix(path, args.through or 0)))
        output = (json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    except (OSError, KeyError, TypeError, ValueError, OverflowError):
        print("Invalid offline packet or replay data. Stop and inspect the original input.", file=sys.stderr)
        return 2
    sys.stdout.buffer.write(output)
    return int(bool(result.get("mismatched")))


if __name__ == "__main__":
    raise SystemExit(main())
