"""Run 02-A on reviewed files only. No observation or motion mode."""
import argparse
from contextlib import redirect_stderr, redirect_stdout
import json
from pathlib import Path
import sys
import tempfile
from uuid import uuid4
from xml.etree import ElementTree

from . import station_check


def main(args):
    root = Path.cwd()
    if Path(__file__).resolve() != root / "scripts/field619/single_cup_check.py":
        raise ValueError("unexpected_review_root")
    manifest = station_check.verify(root)
    if manifest.get("offline_only") is not True:
        raise ValueError("offline_package_required")
    if args in (["--stories-only"], ["--assemble-only"], ["--rehearse"]):
        return station_check.main(args)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--window-only", action="store_true")
    mode.add_argument("--input", type=Path)
    parser.add_argument("--fixed", type=Path)
    options = parser.parse_args(args)
    if options.fixed and not options.input:
        parser.error("--fixed requires --input")
    blocked = station_check._restrict()
    if options.window_only:
        from .fixed_window import inspect_latest
        ledger = root.parent.parent / "operator-windows"
        if not ledger.is_dir() or ledger.resolve() != ledger:
            raise ValueError("original_ledger_required")
        report = inspect_latest(ledger)
        print(json.dumps(report, allow_nan=False))
        return 0 if not blocked and report["status"] in ("closed", "never_armed") else 2
    out = root.parent / ("review-" + uuid4().hex)
    out.mkdir(mode=0o700)
    print("output", out.name, flush=True)
    tempfile.tempdir = str(out)
    from core.structured_output import strict_json
    from scripts.review_619_single_cup import archive_review, review_saved
    if options.input:
        result = review_saved(strict_json(options.input.read_bytes()), fixed=options.fixed)
    else:
        import pytest
        xml = out / "native.xml"
        cases = sorted(str(path) for path in (root / "tests").glob("test_single_cup*.py"))
        cases.append(str(root / "tests/test_cup_arrival.py"))
        with (out / "result.log").open("x", encoding="utf-8") as log, redirect_stdout(log), redirect_stderr(log):
            rc = pytest.main(["-q", "-rs", "-p", "no:cacheprovider", "--confcutdir", str(root),
                              "-o", "junit_family=legacy", "--junitxml", str(xml), *cases])
        if rc or blocked:
            raise ValueError("offline_tests_failed")
        result = archive_review(xml)
        tests = list(ElementTree.parse(xml).iter("testcase"))
        if any(c.find("skipped") is not None for c in tests) or not result["transport_fallback_checked"]:
            raise ValueError("missing_offline_cases")
        result.update(tests=len(tests), python=sys.version.split()[0])
    if blocked:
        raise ValueError("unexpected_external_access")
    result.update(audit_blocks=blocked, offline_only=True, project=manifest["project"])
    with (out / "single-cup.json").open("x", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, allow_nan=False, indent=2)
    print(json.dumps(dict(output=out.name, tests=result.get("tests"),
                          status=result.get("report", result).get("status", "offline_archive"),
                          sent=False, physical_result_verified=False)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
