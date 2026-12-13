"""Sensitivity of two rim measurements to shelf registration, in display pixels.

Control fits and sampling perturbations never replace the primary observation.
They share the same images and cannot detect a common bias or establish contact.
"""
from dataclasses import replace

import numpy as np

from .shelf_anchors import select_shelf_anchors
from .shelf_motion import _RADIUS, register_shelf
from .split_rim import registered_rims


def control_anchors(rgb, luma, region, primary, excluded):
    """Reserve disjoint reference patches before seeing any subsequent frame."""
    if not primary:
        return dict(anchors_xy=None, reason="missing_primary_anchors")
    d = _RADIUS
    patches = [[x-d, y-d, x+d+1, y+d+1] for x, y in primary]
    return select_shelf_anchors(rgb, luma, region, excluded=[*excluded, *patches])


def _difference(rim):
    return np.subtract(rim["left"]["offset_xy_px"], rim["right"]["offset_xy_px"])


def _bounds(first, second, windows):
    """Axis-wise maximum change of L-R for fixed current-image points.

    Mapping a primary-aligned point p to the second grid gives a*p+b.
    Translation b cancels in L-R. Linear extrema on either window occur at
    corners. This bounds coordinate change only, not errors in either fit.
    """
    def corners(box):
        x, y, r, b = box
        return np.array([complex(i, j) for i in (x, r-1) for j in (y, b-1)])

    left, right = map(corners, windows)
    delta = (first.factor/second.factor-1) * (left[:, None]-right)
    return np.array([abs(delta.real).max(), abs(delta.imag).max()])


def _contrast(primary, other, first, second, windows):
    result = dict(reason=other["reason"])
    if other["reason"] not in ("paired", "sides_disagree"):
        return result
    signed = _difference(other)
    change = signed - _difference(primary)
    bounds = _bounds(first, second, windows)
    result.update(left_minus_right_xy_px=signed.tolist(),
                  change_xy_px=change.tolist(),
                  coordinate_bound_xy_px=bounds.tolist(),
                  excess_lower_bound_xy_px=np.maximum(abs(change)-bounds, 0).tolist())
    return result


def audit_registration(primary, fit, controls, region, windows, reference, current,
                       ref_box, box, *, reference_hands=(), current_hands=()):
    """Repeat a valid two-sided measurement with shelf-only changes. Never fuse."""
    if (fit is None or ref_box is None or box is None or windows is None
            or primary["reason"] not in ("paired", "sides_disagree")):
        return dict(reason="primary_unavailable", primary_reason=primary["reason"])
    rgb, luma = reference
    color, gray = current
    before, after = list(reference_hands), list(current_hands)

    def evaluate(other):
        rim = registered_rims(rgb, color, region, other, windows, ref_box, other.project_box(box),
                              reference_hands=before, current_hands=after)
        return _contrast(primary, rim, fit, other, windows)

    # A pure translation of the sampling grid cannot geometrically change
    # L-R. Any change here comes from re-sampling and measuring the same image.
    probes = []
    for shift in (-.5, .5, -.5j, .5j):
        perturbed = replace(fit, offset=fit.offset+fit.factor*shift)
        probes.append(dict(shift_xy_px=[shift.real, shift.imag], **evaluate(perturbed)))

    pts = controls["anchors_xy"]
    check = dict(reason="no_control_anchors")
    if pts:
        other = register_shelf(luma, gray, pts, region, excluded=[ref_box, *before],
                               current_excluded=[box, *after])
        check = (dict(reason="control_unregistered") if other is None else
                 dict(registration=other.as_dict(), **evaluate(other)))
    def sensitivity(checks):
        if any("change_xy_px" not in result for result in checks):
            return "unknown"
        return "changed" if any(result["reason"] != primary["reason"] for result in checks) else "unchanged"

    return dict(reason="measured", left_minus_right_xy_px=_difference(primary).tolist(),
                control=check, probes=probes, control_decision=sensitivity([check]),
                sampling_decision=sensitivity(probes))
