"""Calibrated 619 view only. Pixel suggestions confer no control or reach."""
from .action_evidence import _id
from .g1config_dexhand import _CLOSED
from .v6_log import _matches, _require, digest


SOURCE = "fixed_cup_rgbd_v1"
SAMPLE = "calibrated_sample"
LANDING = (470, 310, 580, 420)


def _candidate(result):
    _require(_matches(result, decision="candidate", **_CLOSED), result.get("reason", "no_candidate"))
    return result


def sample_decision(jpeg, operator):
    from .cup_sample import read_sample, sample_layout
    return dict(_candidate(read_sample(jpeg, layout=sample_layout())), operator=operator)


def check_reference(sample):
    from .cup_sample import sample_layout
    _candidate(sample)
    _require(_matches(sample, source=SAMPLE, layout_sha256=digest(sample_layout()),
                      reason="sample_cup_located", table="A", noun="cup")
             and _id(sample.get("operator")), "unregistered_sample_layout")
    u, v = sample["table_uv"]
    _require(.13 < u < .87 and ((.65 < v < .94 and sample["side"] == "left")
             or (.06 < v < .35 and sample["side"] == "right")), "inconsistent_sample_side")


def cup_slot(candidate):
    """B faces the participant. Exclude ambiguous borders between slots."""
    _candidate(candidate)
    _require(_matches(candidate, held=False, fully_visible=True, reason="upright_cyan_cup"),
             "tabletop_cup_required")
    l, _, r, bottom = candidate["bbox_xyxy"]
    x = (l + r) / 2
    _require(310 <= bottom <= 455, "cup_outside_table_band")
    for slot, low, high in (("center", 260, 430), ("left", 480, 590), ("right", 50, 180)):
        if low <= x <= high:
            return slot
    raise ValueError("cup_near_slot_boundary")


def _identity(cap):
    k = cap["dexhand"]["meta"]["intrinsics"]
    _require(cap["serial"] == "123456789012" and _id(cap["session"])
             and _matches(cap, image_size=[640, 480], source_kind="dexhand")
             and all(600 <= k[key] <= 610 for key in ("fx", "fy")),
             "unregistered_table_camera")
    fields = ("serial", "session", "device_timestamp_ms", "frame_id", "web_frame_id")
    return dict(intrinsics_sha256=digest(k), **{key: cap[key] for key in fields})


def _advance(old, cap):
    cur = _identity(cap)
    _require(all(cur[k] == old[k] for k in ("serial", "session", "intrinsics_sha256"))
             and all(cur[k] > old[k] for k in ("device_timestamp_ms", "frame_id", "web_frame_id"))
             and cap["sha256"] != old["image_sha256"], "cup_frame_not_advanced")


def _stable(a, b):
    _require(a["slot"] == b["slot"]
             and max(abs(x-y) for x, y in zip(a["bbox_xyxy"], b["bbox_xyxy"], strict=True)) <= 14
             and abs(a["depth_m"] - b["depth_m"]) <= .04, "cup_changed_since_observation")


def observe_table(view, *, previous=None, now_s=None):
    from .cup_perception import locate_cup
    cap = view["capture"]
    result = _candidate(locate_cup(view, now_s=now_s))
    result.update(source=SOURCE, slot=cup_slot(result), **_identity(cap))
    if previous is not None:
        _advance(previous, cap)
        _stable(previous, result)
    return result


def strategy(sample, current):
    """Only choose side when the supported B profile is actually recognized."""
    from .single_cup_host import cup_position_decision
    check_reference(sample)
    _require(_matches(current, source=SOURCE, slot=cup_slot(current))
             and sample["image_sha256"] != current["image_sha256"], "invalid_cup_comparison")
    result = cup_position_decision(sample["side"], current["slot"])
    if result["reason"] != "needs_transfer":
        return dict(result, decision="noop" if result["same_side"] else "pause")
    _require(sample["side"] == "left" and _matches(current, method="side", hand="right"),
             "unsupported_cup_approach")
    return dict(result, decision="candidate", method=current["method"], hand=current["hand"])


def proposal(view, *, sample, observed, grasp=None, after_grasp=None, now_s=None):
    """Recompute on every displayed RGB-D pair. Never carry over a previous pixel."""
    from .cup_placement import propose_landing
    from .cup_perception import locate_cup
    try:
        plan = _candidate(strategy(sample, observed))
        cap = view["capture"]
        common = dict(profile=SOURCE, target=sample["side"], sample_sha256=sample["image_sha256"],
                      observed_sha256=observed["image_sha256"])
        if grasp is None:
            _require(after_grasp is None and not cap.get("after_call_id"), "unexpected_grasp_context")
            point = observe_table(view, previous=observed, now_s=now_s)
            _require(_matches(point, hand=plan["hand"], method=plan["method"]), "cup_approach_changed")
            return dict(point, action="grasp", **common)
        _require(_id(after_grasp) and cap.get("after_call_id") == after_grasp
                 and _matches(_candidate(grasp), action="grasp", hand="right", method="side",
                              slot="center", **common), "different_grasp_context")
        _stable(observed, grasp)
        _advance(grasp, cap)
        held = _candidate(locate_cup(view, held=True, now_s=now_s))
        a, _, b, _ = grasp["bbox_xyxy"]
        width = b - a
        zone = (max(LANDING[0], b + (width+1)//2 + 8), *LANDING[1:])
        point = _candidate(propose_landing(view, zone=zone, footprint_px=width,
                                           hand=plan["hand"], side=sample["side"], now_s=now_s))
        _require(point["image_sha256"] == held["image_sha256"]
                 and point["depth_sha256"] == held["depth_sha256"], "mixed_place_pair")
        return dict(point, action="place", held_bbox=held["bbox_xyxy"], stable_verified=False,
                    grasp_image_sha256=grasp["image_sha256"], after_grasp=after_grasp, **common)
    except (ValueError, KeyError, TypeError, IndexError, OverflowError) as exc:
        return dict(_CLOSED, decision="pause", reason=str(exc) or "invalid_cup_input")


def check_confirmation(click, cap, action):
    """A human confirms the overlay. They never supply its coordinates."""
    item = _candidate(click["agent_proposal"])
    _require(action in ("grasp", "place") and _matches(item, profile=SOURCE, action=action,
             image_sha256=cap["sha256"], depth_sha256=cap["depth_sha256"], hand="right", target="left",
             **{k: click[k] for k in ("bbox_xyxy", "x", "y")})
             and item["web_frame_id"] == cap["web_frame_id"]
             and (item.get("method") == "side" if action == "grasp" else "method" not in item),
             "changed_agent_proposal")
