"""Conservative visible-surface review in one registered RGB-D image.

Scores measure support under perturbations. No persistent object binding.
"""
import numpy as np
from scipy import ndimage as ndi

from .sparse_reinspection import _colour
from .surface_recovery import estimate


def adaptive(samples, pixel):
    """Call only for a missing pixel, on measurements of one surface."""
    result = estimate(samples, pixel, gap_px=0)
    d = np.linalg.norm(samples[:, :2].astype(float)-pixel, axis=1)
    valid = (samples[:, 2] >= 200) & (samples[:, 2] <= 4000)
    if (valid & (d == 0)).any():
        raise ValueError("estimate cannot overwrite a measurement")
    # A dense one-pixel neighbour need not be rejected for curvature
    # five pixels away. Use a tighter check when immediate support exists.
    radius = 2.25 if (valid & (d <= 1.5)).any() else 5.
    near = samples[valid & (d <= radius), 2]
    choice = "unknown"
    if len(near) >= 3 and np.min(d[valid]) <= 3 and np.ptp(near) <= 15:
        choice = "nearest"
    elif result["plane"] is not None:
        choice = "plane"
    return dict(**result, choice=choice, adaptive=result.get(choice))


def _components(mask, minimum):
    labels, _ = ndi.label(mask, structure=np.ones((3, 3)))
    counts = np.bincount(labels.ravel())
    return mask & (counts[labels] >= minimum)


def _regions(rgb, z, colour):
    # Relative channel contrast recovers shaded paint. Require local support
    # so bright buttons and isolated reflections do not start a new surface.
    r, g, b = np.moveaxis(rgb.astype(float), -1, 0)
    seed = _colour(rgb, colour)
    if colour == "green":
        hue = (g-r >= .32*g) & (g-b >= .10*g) & (g >= 38)
    elif colour == "light_blue":
        hue = (b-r >= .27*b) & (g-r >= .22*b) & (b >= 140) & (g >= 120)
    else:
        raise ValueError("unsupported surface attribute")
    region = ndi.median_filter((seed | hue).astype(np.uint8), 3, mode="nearest") > 0
    region = _components(region, 25)
    # A coherent dark strip adjacent to the queried material is a potential
    # occluder. No assumption that all remaining background belongs to it.
    dark = (rgb.max(axis=2) < (42 if colour == "green" else 85)) & ~region
    dark = ndi.binary_closing(dark, iterations=2) & ~region
    dark = _components(dark, 48)
    near = ndi.binary_dilation(region, iterations=6)
    ids, _ = ndi.label(dark)
    contact = np.bincount(ids[near & dark], minlength=int(ids.max()) + 1)
    contact[0] = 0
    # Require a substantial connected neighbour. Border shadows elsewhere
    # in the crop must not contribute depth to this competitor.
    sizes = np.bincount(ids.ravel())
    sizes[contact < 15] = 0
    winner = int(sizes.argmax())
    dark = ids == winner if winner else np.zeros_like(dark)
    valid = (z >= 200) & (z <= 4000)
    measured = region & valid
    # Compare the depth to same-colour neighbours on the *same row*.
    # Without neighbours the pixel remains unconfirmed for depth use.
    medians = np.full((len(z), 1), np.nan)
    for i in np.flatnonzero(measured.sum(1) >= 10):
        medians[i] = np.median(z[i, measured[i]])
    usable = measured & (abs(z.astype(float)-medians) <= 45.)
    gaps = []
    for i in np.flatnonzero((dark & valid).sum(1) >= 5):
        if np.isfinite(medians[i, 0]):
            gaps.append(medians[i, 0]-np.median(z[i, dark[i] & valid[i]]))
    separated = len(gaps) >= 8 and np.percentile(gaps, 10) > 60
    return region, dark, usable, bool(separated)


def segment(rgb, depth_mm, box, colour):
    """Return separate visible, competing, usable-depth and uncertain masks."""
    if (rgb.dtype != np.uint8 or depth_mm.dtype != np.uint16 or depth_mm.ndim != 2
            or rgb.shape != (*depth_mm.shape, 3) or len(box) != 4
            or not all(type(t) is int for t in box)):
        raise ValueError("expected aligned RGB8 and uint16 millimetres")
    x, y, r, b = box
    if not (0 <= x < r <= rgb.shape[1] and 0 <= y < b <= rgb.shape[0]):
        raise ValueError("bad region")
    area = np.s_[y:b, x:r]
    image, z = rgb[area], depth_mm[area]
    views = [_regions(np.clip(np.rint(image*gain), 0, 255).astype(np.uint8), z, colour)
             for gain in (1., .90, 1.10)]
    votes, rivals, usable, layers = [np.sum(col, axis=0) for col in zip(*views)]
    target = votes >= 2
    competing = (rivals >= 2) & ~target
    consistent = (votes == 3) & (usable == 3)
    # Suppress sampling at strong depth boundaries even when the colour
    # appears stable. Zero returns cannot establish either side of a step.
    invalid = (z < 200) | (z > 4000)
    closest = ndi.minimum_filter(np.where(invalid, 65535, z).astype(int), size=5)
    farthest = ndi.maximum_filter(np.where(invalid, 0, z).astype(int), size=5)
    boundary = ((farthest-closest) > 60) | ndi.binary_dilation(competing, iterations=1)
    stable = consistent & ~boundary
    uncertainty = ((votes > 0) & (votes < 3)) | ((rivals > 0) & (rivals < 3))
    uncertainty |= consistent & boundary
    valid = (z >= 200) & (z <= 4000)

    def full(local):
        data = np.zeros(depth_mm.shape, bool)
        data[area] = local
        return data
    return dict(surface=full(target), competitor=full(competing), stable=full(stable),
                before_boundary=full(consistent),
                uncertain=full(uncertainty), separated=bool(layers == 3),
                agreement=float(stable.sum()/max(1, target.sum())),
                measured=float((target & valid).sum()/max(1, target.sum())))


def select_patch(review, box, side=21):
    """Prefer a fully supported patch away from the competing object."""
    if type(side) is not int or side < 5 or side % 2 == 0:
        raise ValueError("invalid patch width")
    x, y, r, b = box
    if min(r-x, b-y) < side:
        return None
    def fraction(key):
        a = review[key][y:b, x:r]
        t = np.pad(a.astype(float), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        return (t[side:, side:] + t[:-side, :-side] - t[side:, :-side] - t[:-side, side:])/side**2
    support = fraction("stable")
    penalty = fraction("competitor")+fraction("uncertain")
    distance = ndi.distance_transform_edt(np.pad(review["stable"][y:b, x:r], 1))[1:-1, 1:-1]
    h = side//2
    scores = support - penalty + np.minimum(distance[h:-h, h:-h], side)/side*.05
    v, u = map(int, np.unravel_index(scores.argmax(), scores.shape))
    if support[v, u] < .75 or penalty[v, u] > .05:
        return None
    return dict(box=(x+u, y+v, x+u+side, y+v+side), support=float(support[v, u]))


def advise(review, box, *, question, recognition, spent=False, lookalike=False):
    """Distinguish a local depth query from ordering or instance questions."""
    if question not in ("surface", "order", "identity") or type(spent) is not bool or type(lookalike) is not bool:
        raise ValueError("invalid review")
    if recognition is not None and (type(recognition) not in (int, float) or not 0 <= recognition <= 1):
        raise ValueError("expected recognition score in [0,1] or None")
    patch = select_patch(review, box)
    reason = "surface_supported"
    if lookalike or question == "identity":
        reason = "instance_unresolved"
    elif recognition is None or recognition < .70:
        reason = "weak_recognition"
    elif patch is None or review["agreement"] < .55:
        reason = "weak_surface"
    elif question == "order" and not review["separated"]:
        reason = "layers_unresolved"
    elif question == "order":
        reason = "nearer_competitor"
    ready = reason in ("surface_supported", "nearer_competitor")
    return dict(reason=reason, recognition=recognition, patch=patch, physical_identity="unknown",
                next="review_existing" if ready else ("unknown" if spent else "request_new_view"))
