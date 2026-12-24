"""Check one saved DexHand A or B view. No camera, controller or web client."""
import argparse
import json
from pathlib import Path
from zipfile import BadZipFile
from zlib import error as ZlibError

from core.structured_output import strict_json
from scene_memory.field_rack_review import review_b_return, review_rack_frame


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    run = parser.add_mutually_exclusive_group(required=True)
    run.add_argument("--run", type=Path, help="A directory, B/view1 or B/view2")
    run.add_argument("--b-return", type=Path, help="Deployed observe-B single-shot return ZIP or directory")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--inventory", type=Path, help="saved CPU review or raw cpu_inventory")
    source.add_argument("--model", type=Path, help="pinned local ONNX model, CPU only")
    parser.add_argument("--profile", type=Path, help="pinned local pink profile used with --model")
    parser.add_argument("--operator", type=Path, help="original field review, defaults to RUN/operator.json")
    parser.add_argument("--output", type=Path, help="new report, otherwise print to stdout")
    args = parser.parse_args(argv)
    if args.b_return and args.operator:
        parser.error("--b-return only uses the original operator record")
    if (args.b_return and args.b_return.is_dir() and args.output
            and args.output.resolve().is_relative_to(args.b_return.resolve())):
        parser.error("--output must be outside the original B return")
    try:
        inventory = None
        if args.inventory:
            saved = strict_json(args.inventory.read_bytes())
            inventory = saved.get("inventory", saved)
            if not isinstance(inventory, dict):
                raise ValueError("invalid_cpu_inventory")
        operator = strict_json(args.operator.read_bytes()) if args.operator else None
        if args.operator and not isinstance(operator, dict):
            raise ValueError("invalid_operator_review")
        if args.b_return:
            result = review_b_return(args.b_return, inventory, model=args.model, profile=args.profile)
        else:
            result = review_rack_frame(args.run, inventory, operator=operator,
                                       model=args.model, profile=args.profile)
    except (KeyError, OSError, TypeError, ValueError, AttributeError, IndexError, OverflowError,
            ImportError, BadZipFile, ZlibError) as exc:
        result = dict(status="blocked", reason=str(exc) if isinstance(exc, ValueError) else type(exc).__name__,
                      sent=False, execution_authorized=False, physical_result_verified=False)
    report = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(report + "\n")
    else:
        print(report)
    return 0 if result["status"] == "facts_established" else 2


if __name__ == "__main__":
    raise SystemExit(main())
