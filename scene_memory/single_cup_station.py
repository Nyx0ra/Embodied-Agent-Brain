"""Choose an offline observation hypothesis for one reviewed table and work point."""
from collections import Counter, deque
from math import atan2, cos, dist, hypot, pi, sin, tan
from types import SimpleNamespace

from .action_evidence import EvidenceError, _id, require_evidence as _require, review_fault
from .d3_nav_pack import D3NavPack
from .d3_nav_stations import BASE, _components, _exact_filter
from .d3_stations import observation_stations
from .desk_placement import _number, _vector
from .household_grounding import _bbox
from .v6_log import _matches


def _steps(labels, start):
    """Four-neighbour distances only through cells clear at *every* subcell point."""
    x, y = start
    component = labels[y, x]
    _require(component != 0, "start_clearance_uncertain")
    height, width = labels.shape
    steps = {start: 0}
    todo = deque([start])
    while todo:
        x, y = todo.popleft()
        for i, j in ((x+1, y), (x-1, y), (x, y+1), (x, y-1)):
            if ((i, j) not in steps and 0 <= i < width and 0 <= j < height
                    and labels[j, i] == component):
                steps[i, j] = steps[x, y] + 1
                todo.append((i, j))
    return steps


def within_work_area(profile, centers, indices=(0, 1, 2)):
    """Reviewed body-frame box and field of view, in metres/radians. No default reach."""
    _require(_id(profile.get("profile_ref")) and profile["hand"] in ("left", "right")
             and isinstance(centers, list) and len(centers) == 3 and all(_vector(c, 2) for c in centers),
             "invalid_work_area")
    angle, uncertainty = profile["usable_half_fov_rad"], profile["error_m"]
    radius, height, surface = profile["radius_m"], profile["cup_height_m"], profile["table_height_m"]
    _require(all(_number(v) and v > 0 for v in (angle, uncertainty, radius, height, surface))
             and angle < pi/2 and _vector(profile["edge_distance_m"], 3)
             and all(_vector(profile[k], 2) and profile[k][0] < profile[k][1]
                     for k in ("body_x_m", "body_y_m", "table_range_m", "cup_range_m")),
             "invalid_work_area")
    if any(not (profile[k][0]+uncertainty <= v <= profile[k][1]-uncertainty)
           for k, v in (("table_range_m", surface), ("cup_range_m", height))):
        return False
    margin = radius + uncertainty
    for i in indices:
        x, y = centers[i]
        if (profile["edge_distance_m"][i] <= margin or x <= margin or
                (x-margin)*tan(angle) <= abs(y)+margin or
                not all(profile[k][0]+margin <= v <= profile[k][1]-margin
                        for k, v in (("body_x_m", x), ("body_y_m", y))) or
                any(dist(centers[i], centers[j]) <= 2*margin for j in indices if j != i)):
            return False
    return True


def _rank(raster, point_check, backoff, radius, footprint, samples, request, report):
    start = request["start_pose"]
    check = point_check(raster, start)
    _require(check["free"], "start_not_disc_clear")
    first = tuple(check["cell"])
    paths = _steps(raster.labels, first)
    wx, wy = request["work_xy_m"]
    near, far = request["distance_m"]

    def offset(pose, cell):
        return hypot(*(pose[axis] - (origin + (i + .5)*raster.res)
                       for axis, origin, i in zip(("x", "y"), raster.origin, cell)))

    excluded = Counter()
    options = []
    for row in samples:
        x, y = (row["scene_pose"][k] for k in ("x", "y"))
        distance = hypot(wx-x, wy-y)
        if not near <= distance <= far:
            excluded["observation_distance"] += 1
            continue
        # The table centre is not necessarily the place the cup must go.
        pose = dict(x=x, y=y, yaw=atan2(wy-y, wx-x))
        if "work_area" in request:
            area = request["work_area"]
            c, s = cos(pose["yaw"]), sin(pose["yaw"])
            local = [[c*(u-x)+s*(v-y), -s*(u-x)+c*(v-y)] for u, v in area["slot_xy_m"]]
            if not within_work_area(area, local):
                excluded["work_area"] += 1
                continue
        if not _exact_filter(backoff, raster, pose, radius):
            excluded["field20_endpoint"] += 1
            continue
        test = point_check(raster, pose)
        if not test["free"]:
            excluded["footprint"] += 1
            continue
        cell = tuple(test["cell"])
        if cell not in paths:
            excluded["no_conservative_corridor"] += 1
            continue
        # A length along cell centres, including the two subcell connectors.
        # Heading change proxies turn cost; it is not a controller trajectory.
        length = (paths[cell]*raster.res + offset(start, first) + offset(pose, cell)
                  if first != cell else hypot(start["x"]-x, start["y"]-y))
        delta = pose["yaw"] - start["yaw"]
        turn = abs(atan2(sin(delta), cos(delta)))
        score = length + footprint*turn + abs(distance - (near + (far-near)/2))
        options.append(dict(sample=row["sample"], selected_goal=pose, cell_xy=list(cell),
                            corridor_length_m=length, turn_rad=turn, work_distance_m=distance,
                            score_m=score))
    report.update(start_cell_xy=list(first), candidate_count=len(options), excluded=dict(excluded))
    _require(options, "no_station_with_static_corridor")
    return min(options, key=lambda row: (row["score_m"], row["sample"]))


def select_single_cup_station(pack, request, *, backoff, goal_inflation_cells=1):
    """Rank the V5 table ring in a load_nav_pack pair, without choosing the table.

    Provide the checked field20 desktop.goal_filter.backoff and its endpoint
    radius. The caller supplies reviewed table ID/ref, work_xy_m, distance_m
    [near, far], start_pose {x,y,yaw} and start_ref in this exact offline frame.
    No start is inferred from an earlier goal. Neither the request nor a static
    path establishes current localization, visibility or arm reach.
    """
    result = dict(status="paused", selected_goal=None, table_id=None, map_version=None, frame_id=None,
                  reference_layer=BASE, source_kind="map", archived=True, preview_only=True,
                  reachable=None, visible=None, arm_reach_verified=False, sent=False,
                  execution_authorized=False, physical_result_verified=False)
    try:
        _require(isinstance(pack, D3NavPack) and isinstance(request, dict), "paired_map_and_request_required")
        meta = {k: pack.report[k] for k in ("map_version", "frame_id", "scene_sha256", "grid_sha256")}
        result.update(meta)
        _require(_matches(request, map_version=meta["map_version"], frame_id=meta["frame_id"],
                          unit="m", angle_unit="rad")
                 and all(request.get(k, v) == v for k, v in meta.items())
                 and pack.scene.map_id == meta["scene_sha256"], "single_cup_map_mismatch")
        _require(callable(backoff) and type(goal_inflation_cells) is int and goal_inflation_cells in (1, 2),
                 "field20_filter_required")
        table = request.get("table_id")
        _require(type(table) is int and _id(request.get("table_ref")), "reviewed_table_required")
        node = next((n for n in pack.scene.nodes if n["id"] == table), None)
        _require(node and node["object_tag"] in ("table", "desk", "coffee table"), "mapped_table_required")
        box = _bbox(node)
        work, bounds = request.get("work_xy_m"), request.get("distance_m")
        _require(box and _vector(work, 2) and all(lo <= p <= hi for p, (lo, hi) in zip(work, box)),
                 "work_point_off_table")
        _require(_vector(bounds, 2) and 0 < bounds[0] <= bounds[1], "invalid_observation_distance")
        if "work_area" in request:
            area = request["work_area"]
            slots = area["slot_xy_m"]
            _require(_matches(area, table_ref=request["table_ref"], map_version=meta["map_version"])
                     and len(slots) == 3 and all(_vector(c, 2) and all(lo <= x <= hi for x, (lo, hi)
                              in zip(c, box)) for c in slots) and slots[1] == work, "unregistered_table_slots")
            result["work_profile_ref"] = area["profile_ref"]
            result["work_hand"] = area["hand"]
        start = request.get("start_pose")
        _require(_id(request.get("start_ref")) and isinstance(start, dict)
                 and set(start) == {"x", "y", "yaw"} and all(map(_number, start.values()))
                 and abs(start["yaw"]) <= pi, "bound_start_pose_required")
        _require(not all(lo <= start[k] <= hi for k, (lo, hi) in zip(("x", "y"), box)),
                 "start_inside_table")
        from embodied_pipeline.execution.navigation_free_space import FOOTPRINT_RADIUS_M, point_check

        review = observation_stations(pack.scene, table)
        _require(review["anchor_id"] == table, "table_cannot_use_another_anchor")
        cells, res = pack.grid[BASE], float(pack.grid["res"])
        labels, _ = _components(cells, res, FOOTPRINT_RADIUS_M)
        raster = SimpleNamespace(cells=cells, occ=cells.ravel().tolist(), h=cells.shape[0], w=cells.shape[1],
                                 origin=pack.grid["origin"].tolist(), res=res, labels=labels)
        result.update(table_id=table, table_ref=request["table_ref"], work_xy_m=list(work), distance_m=list(bounds),
                      start_pose=dict(start), start_ref=request["start_ref"], goal_inflation_cells=goal_inflation_cells,
                      footprint_radius_m=FOOTPRINT_RADIUS_M, clearance_m=review["clearance_m"],
                      sampled=review["sampled"], after_boxes=review["candidate_count"])
        winner = _rank(raster, point_check, backoff, goal_inflation_cells,
                       FOOTPRINT_RADIUS_M, review["candidates"], request, result)
        return dict(result, **winner, status="candidate", reason="offline_station_requires_live_review")
    except EvidenceError as exc:
        return dict(result, reason=str(exc))
    except ImportError:
        return dict(result, reason="station_dependencies_required")
    except (AttributeError, LookupError, TypeError, ValueError, ArithmeticError) as exc:
        return dict(result, reason="invalid_single_cup_station_input", **review_fault(exc))
