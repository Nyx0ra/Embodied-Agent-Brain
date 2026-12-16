"""Write a local 619 collection plan without advancing the owner session."""

import argparse
import json
from pathlib import Path

from scene_memory.v6_capture_plan import capture_plan, review
from scene_memory.v6_log import GOALS


def write_plan(report, out):
    out = Path(out)
    data = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    markdown = review(report)
    out.mkdir(parents=True, exist_ok=False)
    (out / "capture-plan.json").write_text(data, encoding="utf-8")
    (out / "capture-plan.md").write_text(markdown, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--task", choices=GOALS)
    group.add_argument("--run", type=Path)
    parser.add_argument("--expect")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.expect and args.run is None:
        parser.error("--expect requires --run")
    report = capture_plan(args.run, task=args.task, expect=args.expect)
    write_plan(report, args.out)
    print(args.out / "capture-plan.md")


if __name__ == "__main__":
    main()
