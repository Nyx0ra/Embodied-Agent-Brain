"""Make a self-contained local station review from the original 619 map pair."""
from argparse import ArgumentParser
from base64 import b64encode
import json
from pathlib import Path

import numpy as np

from scene_memory.d3_nav_pack import load_nav_pack
from scene_memory.d3_nav_stations import LAYERS, _components
from scripts.review_619_stations import ARCHIVE, PAIR, review_navigation_archive


def _raster(grid, layer, radius):
    """Rows on screen run north to south. Codes >=6 show distinct outer components."""
    cells = grid[layer]
    _, outer = _components(cells, float(grid["res"]), radius)
    if outer.max() > 250:
        raise ValueError("unexpected number of components")
    codes = np.select([grid["outside"], grid["keepout"], grid["cleared_zone"] & cells,
                       grid["unknown"], cells], [0, 3, 4, 2, 1], default=outer+5).astype(np.uint8)
    return b64encode(codes[::-1].tobytes()).decode("ascii")


def render(pack, reports):
    first = reports[0]["offline"]["stations"]
    grid = pack.grid
    radius = first["footprint_radius_m"]
    data = dict(layers=list(LAYERS), geometry=pack.report["grid"], radius=radius,
                pixels=[_raster(grid, k, radius) for k in LAYERS], zones=pack.coordinates["task_keepouts"],
                k1=pack.coordinates["conditional_clearing"]["K1"], objects=pack.report["objects"],
                shapes={n["id"]: n["bbox_center"][:2] + n["bbox_extent"][:2] for n in pack.scene.nodes},
                screens=[])
    for report in reports:
        offline = report["offline"]
        stations = offline["stations"]
        if (report["errors"] or offline["pairing"] != pack.report or not stations["owner_filter_checked"]
                or stations["footprint_radius_m"] != radius or stations["selected_goal"] is not None):
            raise ValueError("expected one reviewed offline map and original owner filter")
        rows = {}
        for row in stations["targets"]:
            points = [[p["offline_pose"]["x"], p["offline_pose"]["y"],
                       [k in p["component_by_layer"] for k in LAYERS]] for p in row["candidates"]]
            rows[row["target_id"]] = dict(tag=row["tag"], anchor=row["anchor_id"], count=row["after_boxes"],
                                           layers=row["layers"], points=points)
        data["screens"].append(dict(distance=stations["clearance_m"], rows=rows))
    text = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    return Path(__file__).with_suffix(".html").read_text(encoding="utf-8").replace("__NAV_DATA__", text)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New local review directory")
    args = parser.parse_args()
    pack = load_nav_pack(ARCHIVE.parent / PAIR, ARCHIVE / "scene.zip")
    # One additional observation distance only for the three previously
    # considered 12/24 markers with no joint candidate at the default.
    reports = [review_navigation_archive(nav_pack=ARCHIVE.parent / PAIR, desktop_filter=True, **opts)
               for opts in ({}, dict(target_ids=[73, 48, 88], clearance_m=.60))]
    if any(r["errors"] for r in reports):
        parser.error(str([r["errors"] for r in reports]))
    page = render(pack, reports)
    args.out.mkdir(parents=True)
    for name, report in zip(("stations.json", "wider.json"), reports):
        (args.out / name).write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                                     encoding="utf-8")
    (args.out / "index.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    main()
