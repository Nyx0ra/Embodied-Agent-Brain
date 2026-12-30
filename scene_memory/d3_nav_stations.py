"""Read-only stand-point screening on the matched 619 task map.

No registration to live hardware, inferred start, goal adjustment or dispatch.
The two less restrictive rasters are comparisons only. Component numbers are
local to one raster and never identify an object or a named place.
"""
from collections import Counter
from types import SimpleNamespace

import numpy as np
from scipy import ndimage

from .d3_nav_pack import D3NavPack
from .d3_stations import observation_stations
from .action_evidence import require_evidence as _require


BASE = "occ_without_overrides"
LAYERS = (BASE, "occ_without_singleton", "occ")


def _components(occ, resolution, radius):
    """Bound static connectivity from both sides, without assuming a start.

    A point in a cell k indices from an occupied square has axis distance
    between max(|k|-1, 0) and |k| cells. Lower bounds yield cells free at
    every subcell point (4-neighbours). Upper bounds exclude only fully
    blocked cells (8-neighbours, even diagonal corner contacts allowed).
    Separate components in the latter preclude even a continuous disc path.
    """
    span = int(np.ceil(radius / resolution)) + 1
    offsets = np.abs(np.arange(-span, span + 1))

    def groups(d, neighbours):
        stencil = np.hypot(d[:, None], d) * resolution <= radius + 1e-12
        blocked = ndimage.binary_dilation(occ, structure=stencil, border_value=1)
        return ndimage.label(~blocked, structure=ndimage.generate_binary_structure(2, neighbours))[0]

    return groups(np.maximum(offsets - 1, 0), 1), groups(offsets, 2)


def _exact_filter(backoff, raster, pose, radius=5):
    goal = tuple(pose[k] for k in ("x", "y", "yaw"))
    answer = backoff(raster.cells, raster.origin, raster.res, goal, radius=radius, limit=0.)
    if answer is None:
        return False
    _require(answer[1] == 0 and tuple(answer[0]) == goal, "offline_goal_changed")
    return True


def _screen(samples, rasters, point_check, backoff, radius):
    layers = {}
    kept = {}
    for name, raster in rasters.items():
        disc = exact = 0
        components, possible = Counter(), Counter()
        for sample in samples:
            pose = sample["scene_pose"]  # Verified identity for this pair only.
            result = point_check(raster, pose)
            owner_pass = backoff is None or _exact_filter(backoff, raster, pose, radius)
            exact += int(owner_pass)
            disc += int(result["free"])
            if not owner_pass or not result["free"]:
                continue
            col, row = result["cell"]
            component = int(raster.labels[row, col]) or None
            outer = int(raster.outer[row, col])
            _require(outer != 0, "inconsistent_disc_cell_bounds")
            components[str(component) if component else "fringe"] += 1
            possible[str(outer)] += 1
            item = kept.setdefault(sample["sample"], dict(
                sample=sample["sample"], offline_pose=pose, cell_xy=[col, row],
                component_by_layer={}, outer_component_by_layer={}))
            item["component_by_layer"][name] = component
            item["outer_component_by_layer"][name] = outer
        layers[name] = dict(disc_free=disc, owner_filter_unchanged=exact if backoff is not None else None,
                            retained=sum(components.values()), by_component=dict(components),
                            by_outer_component=dict(possible))
    return layers, sorted(kept.values(), key=lambda x: x["sample"])


def review_offline_stations(pack: D3NavPack, *, target_ids=None, clearance_m=None, backoff=None,
                            goal_inflation_cells=5):
    """Return only archival candidates. A missing owner filter stays explicit."""
    from embodied_pipeline.execution.navigation_free_space import FOOTPRINT_RADIUS_M, point_check

    _require(isinstance(pack, D3NavPack) and (backoff is None or callable(backoff))
             and type(goal_inflation_cells) is int and goal_inflation_cells in (1, 2, 5),
             "validated_offline_pack_required")
    nodes = {node["id"]: node for node in pack.scene.nodes}
    ids = list(nodes if target_ids is None else target_ids)
    _require(ids and all(type(i) is int and i in nodes for i in ids) and len(set(ids)) == len(ids),
             "distinct_mapped_ids_required")
    grid = pack.grid
    origin, res = grid["origin"].tolist(), float(grid["res"])
    rasters, sizes, outer_sizes = {}, {}, {}
    for name in LAYERS:
        cells = grid[name]
        labels, outer = _components(cells, res, FOOTPRINT_RADIUS_M)
        rasters[name] = SimpleNamespace(cells=cells, occ=cells.ravel().tolist(), h=cells.shape[0],
                                        w=cells.shape[1], origin=origin, res=res, labels=labels, outer=outer)
        sizes[name] = {str(i): n for i, n in enumerate(np.bincount(labels.ravel()).tolist()) if i}
        outer_sizes[name] = {str(i): n for i, n in enumerate(np.bincount(outer.ravel()).tolist()) if i}
    objects = pack.report["objects"]
    keepouts = {i: k for k, members in objects["centres_in_keepouts"].items() for i in members}
    rows = []
    for i in ids:
        review = observation_stations(pack.scene, i, clearance_m=clearance_m)
        layers, points = _screen(review["candidates"], rasters, point_check, backoff, goal_inflation_cells)
        rows.append(dict(target_id=i, anchor_id=review["anchor_id"], tag=nodes[i]["object_tag"],
                         centre_keepout=keepouts.get(i), centre_in_k1=i in objects["centres_in_k1"],
                         centre_outside_room=i in objects["centres_outside_room"],
                         crosses_room=i in objects["boxes_crossing_room"],
                         sampled=review["sampled"], after_boxes=review["candidate_count"],
                         layers=layers, candidates=points))
    return dict(map_version=pack.report["map_version"], frame_id=pack.report["frame_id"],
                scene_sha256=pack.scene.map_id, grid_sha256=pack.report["grid_sha256"],
                units=["m", "m", "rad"], clearance_m=review["clearance_m"],
                footprint_radius_m=FOOTPRINT_RADIUS_M, reference_layer=BASE,
                comparison_layers=list(LAYERS[1:]), component_cells=sizes, outer_component_cells=outer_sizes,
                owner_filter_checked=backoff is not None, targets=rows,
                goal_inflation_cells=goal_inflation_cells if backoff is not None else None,
                start_pose=None, selected_goal=None, reachable=None, visible=None,
                source_kind="map", archived=True, preview_only=True,
                execution_authorized=False, sent=False, physical_result_verified=False)
