"""Link the 02-A advice to a separate fixed window. Never call its sender."""
from hashlib import sha256
from math import dist

from .action_evidence import _id, EvidenceError, require_evidence as _require, review_fault
from .desk_placement import _number, _vector
from .fixed_sender import projected_line
from .fixed_trial import transfer_id
from .single_cup import CLOSED, SLOTS, _compare
from .single_cup_handoff import review_handoff
from .single_cup_vision import propose_pixel
from .v6_log import _matches, digest


def _cup_method(link):
    # Capture host.json's choice on approval, before either child. Historic
    # links had no method and only supported automatic grasping.
    method = link.get("method", "auto")
    _require(method in ("auto", "side"), "unknown_cup_grasp_method")
    return method


def propose_child(opening, *, link, packet, held=None, previous=None):
    """Project the original CLI bytes in memory, never mint a grant or a receipt.

    link comes from the fixed host's parent approval. Its exposure is the
    current registered close-up, not the earlier navigation snapshot.
    """
    try:
        _require(_matches(opening, status="review_fixed_transfer", **CLOSED)
                 and _matches(link, granted=True, noun="cup", hand=opening["hand"],
                              run_id=opening["run_id"], task_id=opening["task_id"],
                              operation_call_id=opening["operation_call_id"],
                              observation_sha256=opening["observation_sha256"],
                              table_ref=opening["target_table_ref"], instance_id=opening["instance_id"],
                              destination=opening["destination"], plan_sha256=opening["plan_sha256"])
                 and _id(link["approval_id"]), "fixed_parent_link_required")
        method = _cup_method(link)
        parent = link["parent"]
        namespace = transfer_id(parent)
        action = packet["action"]
        _require(action in ("grasp", "place"), "unknown_child")
        pick = action == "grasp"
        version = 1 if pick else 2
        cap = packet["view"]["capture"]
        _require(parent["task_id"] == "fixed" and parent["run_id"] != opening["run_id"]
                 and _matches(cap, run_id=parent["run_id"], task_id="fixed",
                              observation_call_id=f"{namespace}.view{version}",
                              after_call_id=None if pick else namespace+".grasp"),
                 "foreign_fixed_frame")
        slot = opening["source"] if pick else opening["destination"]
        roi = packet["region"]
        if not pick and "bbox_xyxy" not in roi:
            # Derive the region from the observed participant axis, never from a clicked answer.
            center = roi["slot_centers_px"][SLOTS.index(slot)]
            size = roi["footprint_px"]
            _require(_vector(center, 2) and type(size) is int and size > 0
                     and roi.get("slot_id", slot) == slot, "unregistered_destination")
            x, y = map(round, center)
            r = max(14, (size + 1) // 2 + 3)
            roi = dict(roi, slot_id=slot, bbox_xyxy=[x-r, y-r, x+r+1, y+r+1])
            packet = dict(packet, region=roi)
        _require(_matches(roi, slot_id=slot, instance_id=opening["instance_id"],
                          table_ref=opening["target_table_ref"], identity_verified=True,
                          direction_verified=True, observation_sha256=opening["observation_sha256"])
                 and _id(roi["identity_review_ref"]), "unbound_local_instance")
        if pick:
            _require(held is None and previous is None, "unexpected_existing_grasp")
        else:
            _require(_matches(previous, status="preview", action="grasp", parent=parent,
                              link_sha256=digest(link), **CLOSED)
                     and _matches(previous["request"], method=method)
                     and previous["frame"] < cap["web_frame_id"]
                     and previous["image_sha256"] != cap["sha256"]
                     and _matches(held, call_id=namespace+".grasp", parent=parent, completed=True,
                                  holding_arms=True, hand=opening["hand"], frame=previous["frame"],
                                  instance_id=opening["instance_id"], lifted=True,
                                  independent_of_executor=True, pending=False,
                                  request_sha256=previous["request_sha256"])
                     and _id(held["review_ref"]), "same_cup_lift_and_original_receipt_required")
        pixel = propose_pixel(**packet)
        if pixel["decision"] != "proposal":
            return dict(CLOSED, status="paused", reason=pixel["reason"], pixel=pixel)
        if not pick:
            centers = roi["slot_centers_px"]
            _require(isinstance(centers, list) and len(centers) == 3
                     and all(_vector(c, 2) and 0 < c[0] < 640 and 0 < c[1] < 480 for c in centers)
                     and all(dist(c, p) > roi["footprint_px"] for i, c in enumerate(centers) for p in centers[:i])
                     and dist(centers[0], centers[2]) > max(dist(centers[1], c) for c in centers)
                     and _id(roi["registration_ref"]) and _number(roi["center_error_px"])
                     and 0 <= roi["center_error_px"] < roi["footprint_px"]/2
                     and dist(centers[SLOTS.index(slot)], [pixel["x"], pixel["y"]]) <= roi["center_error_px"],
                     "different_destination_center")
        request = dict(run_id=parent["run_id"], task_id="fixed", call_id=namespace+"."+action,
                       scene_version=version, hand=opening["hand"],
                       **{k: pixel[k] for k in ("x", "y", "frame", "action", "observation_id")})
        if pick:
            request["method"] = method
        return dict(CLOSED, status="preview", parent=parent, link_sha256=digest(link), action=action,
                    frame=pixel["frame"], image_sha256=pixel["image_sha256"], pixel=pixel,
                    request_sha256=digest(request), request=request,
                    line_sha256=sha256(projected_line(request)).hexdigest())
    except EvidenceError as exc:
        return dict(CLOSED, status="paused", reason=str(exc))
    except (TypeError, LookupError, ValueError, AttributeError, ArithmeticError) as exc:
        return dict(CLOSED, status="paused", reason="invalid_child_inputs", **review_fault(exc))


def review_finish(opening, *, plan, candidate, final, arrival, returned=None, folder=None, proposals=None):
    """Check original handback, actual submitted points and independent endpoint reviews."""
    try:
        _require(opening["status"] in ("review_fixed_transfer", "already_aligned")
                 and digest(plan) == opening["plan_sha256"], "opening_not_ready")
        moved = opening["status"] == "review_fixed_transfer"
        if moved:
            from .topagent_fixed_slot import fixed_cup_bundle
            from .fixed_trial import _load
            from .topagent_fixed import inspect_fixed_host

            result = review_handoff(plan, **arrival, returned=returned)
            _require(result["status"] == "ready_for_navigation", "original_handback_required")
            parent = result["fixed_parent"]
            ref = fixed_cup_bundle(folder, parent=parent)["fixed_ref"]
            path = folder.parent / ("host-" + digest([parent["run_id"], parent["task_id"]])[:32])
            host = inspect_fixed_host(_load(path, "handback.json"), folder.parent)
            link = returned["link"]
            original = _load(path, "host.json")
            method = _cup_method(link)
            _require(_matches(original, run_id=parent["run_id"], task_id=parent["task_id"],
                             method=method, hand=opening["hand"], noun="cup")
                     and _matches(host["children"][0]["request"], method=method),
                     "different_cup_grasp_method")
            if method == "side" or "cup_goal" in original:
                _require(_matches(original.get("cup_goal"), table="A", noun="cup",
                                  source="operator_visual_review", operator=host["approval"]["approved_by"],
                                  side=opening["destination"], image_sha256=opening["memory"]["image_sha256"]),
                         "different_cup_reference")
            _require(folder.parent.name == returned["window"]["window"]
                     and _matches(link, **host["approval"])
                     and link["clock_id"] == ref["clock_id"]
                     and link["at_ns"] <= ref["grasp_sent_ns"] < ref["place_sent_ns"]
                     < ref["bridge_return_ns"] < returned["released"]["recorded_ns"]
                     and _matches(link, observation_sha256=opening["observation_sha256"],
                              plan_sha256=digest(plan), destination=opening["destination"],
                              instance_id=opening["instance_id"], hand=opening["hand"],
                              approval_id=host["approval"]["approval_id"])
                     and len(proposals) == 2 and ref["place_sent_ns"] > ref["grasp_sent_ns"],
                     "different_approved_transfer")
            for child, proposed, view in zip(host["children"], proposals, host["observations"][:2], strict=True):
                _require(_matches(proposed, parent=parent, status="preview", **CLOSED)
                         and _matches(view, image_sha256=proposed["image_sha256"],
                                      web_frame_id=proposed["frame"], depth_sha256=proposed["pixel"]["depth_sha256"])
                         and digest(proposed["request"]) == proposed["request_sha256"]
                         and digest(child["request"]) == proposed["request_sha256"]
                         and proposed["link_sha256"] == digest(returned["link"]),
                         "different_submitted_child")
            after = result["handback_ns"]
        else:
            _require(returned is None and folder is None and proposals is None, "unexpected_transfer")
            after = opening["exposure_ns"]
        layout, data = final["layout"], final["inventory"]
        _require(data["exposure_ns"] > after and data["image_sha256"] != arrival["inventory"]["image_sha256"]
                 and _matches(layout, instance_id=opening["instance_id"], center_clear=True, hand_empty=True,
                              withdrawn=True, reference_unchanged=True, reference_sha256=opening["memory"]["reference_sha256"])
                 and _id(layout["reference_review_ref"]) and layout["reference_review_ref"] != layout["review_ref"]
                 and _compare(opening["memory"], layout, data, candidate, plan) == opening["destination"],
                 "two_table_effect_unconfirmed")
        return dict(CLOSED, status="consistent_offline", moved=moved, final_review=digest(final))
    except EvidenceError as exc:
        return dict(CLOSED, status="paused", reason=str(exc))
    except (TypeError, LookupError, ValueError, OSError, AttributeError, ArithmeticError) as exc:
        return dict(CLOSED, status="paused", reason="invalid_finish", **review_fault(exc))
