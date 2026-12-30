"""Extend a reviewed fixed ZIP with the 02-A offline entry. Never deploy or launch."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from . import review_runtime as rt
from scripts.review_619_stations import ARCHIVE, PAIR

EXTRA = {
    "geometry": "__init__ backprojection transforms",
    "scene_memory": """d3_nav_pack d3_nav_stations d3_scene d3_stations furniture_links
        household_grounding rim_candidates single_cup_handoff cup_arrival
        single_cup_move single_cup_station single_cup_transfer
        tabletop_semantics target_visibility topagent_stations""",
    "scripts": "check_619_topagent_readonly review_619_rack_frame review_619_single_cup review_619_stations",
    "scripts/field619": "single_cup_check",
    "tests": """single_cup_handoff_cases test_field_rack_review test_operation_view test_posnav_phases
        test_posnav_review test_single_cup test_single_cup_finish test_single_cup_g1config
        test_single_cup_handoff test_single_cup_move test_single_cup_replay test_single_cup_station
        test_cup_arrival test_topagent_dexhand test_topagent_effect test_topagent_inventory
        test_topagent_observation_needs test_topagent_readonly""",
}
V5 = ("embodied_pipeline/__init__.py", "embodied_pipeline/_legacy.py", *(
    "embodied_pipeline/execution/" + stem + ".py" for stem in
    ("__init__", "navigation_contract", "navigation_free_space", "navigation_points")))


def build(fixed, v5, out):
    root = rt.PROJECT_ROOT
    if out.resolve().is_relative_to(root) or out.suffix != ".zip":
        raise ValueError("use_new_external_zip")
    with ZipFile(fixed) as package:
        info = json.loads(package.read("installed.json"))
        if info["working_tree_changes"] or info["project"] != rt._git(root, "rev-parse", "HEAD"):
            raise ValueError("rebuild_clean_fixed_package")
        # Only the read-only launcher is exposed. Never create a second station ledger.
        entries = {name: package.read(name) for name in info["files"]
                   if name not in ("station", "arm-stage", "go")}
        if any(sha256(data).hexdigest() != info["files"][name] for name, data in entries.items()):
            raise ValueError("changed_fixed_package")
    info["v5"] = rt._git(v5, "rev-parse", "HEAD")
    if info["v5"] != "48426ab96828336ad02ca56121a010f17564fc4c" or rt._git(v5, "status", "--porcelain"):
        raise ValueError("expected_reviewed_v5")
    project = [f"{folder}/{name}.py" for folder, stems in EXTRA.items() for name in stems.split()]
    for base, paths in ((root, project), (v5, V5)):
        for name, data, _ in rt._sources(base, paths, "offline", lf=True):
            if name in entries:
                raise ValueError("duplicate_source")
            entries[name] = data
    entries["review"] = (root / "scripts/field619/review_single_cup").read_bytes().replace(b"\r\n", b"\n")
    inputs = [ARCHIVE.parent / PAIR, ARCHIVE / "scene.zip"]
    for i in (4, 5):
        view, = (root / "data/observations" / f"window-{i:08d}").glob("transfer-*/view1")
        inputs.extend((view / name).relative_to(root) for name in
                      ("camera.json", "capture.json", "color.jpg", "depth-001.png"))
    for name in inputs:
        path = root / name
        if path.resolve(strict=True) != path:
            raise ValueError("redirected_archive_input")
        entries[name.as_posix()] = path.read_bytes()
    info.update(files={k: sha256(v).hexdigest() for k, v in entries.items()}, offline_only=True,
                fixed_zip_sha256=sha256(fixed.read_bytes()).hexdigest())
    with ZipFile(out, "x", compression=ZIP_DEFLATED) as package:
        for name, data in entries.items():
            package.writestr(name, data)
        package.writestr("installed.json", json.dumps(info, sort_keys=True, indent=2))
    print(json.dumps(dict(files=len(entries), sha256=sha256(out.read_bytes()).hexdigest())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("fixed", "v5", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    build(**vars(parser.parse_args()))
