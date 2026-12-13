"""Select fixed reference patches on the pale rack surrounding the working area."""
import numpy as np
from scipy import ndimage

from .shelf_motion import _overlaps, _peak, _RADIUS, _SEARCH
from .visual_change import _box


def _support(rgb, region, excluded):
    """Keep pale connected material close to and wrapping the target region."""
    x, y, r, b = region
    red, green, blue = rgb.astype(np.int16).transpose(2, 0, 1)
    pale = (green >= 150) & (abs(red-green) < 45) & (abs(green-blue) < 45)
    for l, t, u, v in [region, *excluded]:
        pale[t:v, l:u] = False
    labels, _ = ndimage.label(ndimage.binary_opening(pale, iterations=2))
    reach = max(_RADIUS, min(r-x, b-y)//4)
    near = labels[max(0, y-reach):b+reach, max(0, x-reach):r+reach]
    counts = np.bincount(near.ravel())
    candidates = []
    for i, (ys, xs) in enumerate(ndimage.find_objects(labels), 1):
        if i >= len(counts) or counts[i] < (2*_RADIUS+1)**2:
            continue
        sides = (xs.start < x-_RADIUS, xs.stop > r+_RADIUS,
                 ys.start < y-_RADIUS, ys.stop > b+_RADIUS)
        if sum(sides) >= 3:
            candidates.append(i)
    return labels == candidates[0] if len(candidates) == 1 else None


def _ranked_points(luma, mask, region, origin, excluded, size):
    # Smaller eigenvalue of the local gradient covariance suppresses straight edges.
    side = 2*_RADIUS + 1
    smooth = ndimage.gaussian_filter(luma.astype(float), .9)
    gy, gx = np.gradient(smooth)
    xx, yy, xy = [ndimage.uniform_filter(term, side) for term in (gx*gx, gy*gy, gx*gy)]
    score = .5*(xx+yy - np.hypot(xx-yy, 2*xy))
    density = ndimage.uniform_filter(mask.astype(float), side)
    x, y, r, b = region
    cx, cy = (x+r-1)/2, (y+b-1)/2
    w, h = size
    sectors = [[] for _ in range(8)]
    density[:_RADIUS] = density[-_RADIUS:] = 0
    density[:, :_RADIUS] = density[:, -_RADIUS:] = 0
    for j, i in np.argwhere(((density >= .50) & (score >= 2))[::4, ::4])*4:
        u, v = int(i)+origin[0], int(j)+origin[1]
        if (not _RADIUS < u < w-1-_RADIUS or not _RADIUS < v < h-1-_RADIUS
                or _overlaps(u, v, [region, *excluded])):
            continue
        angle = np.arctan2(v-cy, u-cx)
        sector = int(np.floor(angle*4/np.pi + .5)) % 8
        sectors[sector].append((-float(min(score[j, i], 80)*density[j, i]), u, v))
    return [sorted(points) for points in sectors]


def select_shelf_anchors(rgb, luma, region, *, excluded=()):
    """Return full-frame integer centres, or no set. Never use later frames."""
    if (rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.shape[:2] != luma.shape or not rgb.size
            or rgb.dtype.kind not in "iu" or luma.dtype.kind not in "iuf"
            or not np.isfinite(luma).all() or min(rgb.min(), luma.min()) < 0
            or max(rgb.max(), luma.max()) > 255):
        raise ValueError("expected RGB and matching finite luminance in 0..255")
    h, w = luma.shape
    x, y, r, b = region = _box(region, w, h)
    excluded = [_box(box, w, h) for box in excluded]
    pad = max(_SEARCH + _RADIUS, min(r-x, b-y))
    l, t = max(0, x-pad), max(0, y-pad)
    roi = np.s_[t:b+pad, l:r+pad]

    def local(box):
        return [max(0, box[0]-l), max(0, box[1]-t), max(0, box[2]-l), max(0, box[3]-t)]

    mask = _support(rgb[roi], local(region), [local(box) for box in excluded])
    if mask is None:
        return dict(anchors_xy=None, reason="no_unique_shelf_support")

    sectors = _ranked_points(luma[roi], mask, region, (l, t), excluded, (w, h))
    selected = []
    # One point per sector before adding redundancy. Bound matching work even
    # on a dense, ambiguous lattice. Self-match screens out repeated patches.
    queues = []
    for sector in sectors:
        pool, tried = [], []
        for neg_strength, u, v in sector:
            if len(tried) >= 24:
                break
            if any(max(abs(u-a), abs(v-b)) < 9 for a, b in tried):
                continue
            tried.append((u, v))
            peak = _peak(luma, luma, u, v, quality=True)
            if peak and peak[0] == (u, v) and peak[1] >= .1:
                # Prefer distinctive patches over strong but repetitive hole patterns.
                pool.append((neg_strength * peak[1]**1.5, u, v))
        queues.append(iter(sorted(pool)))
    for _ in range(2):
        for queue in queues:
            for _, u, v in queue:
                if any(max(abs(u-a), abs(v-b)) <= 2*_RADIUS for a, b in selected):
                    continue
                selected.append([u, v])
                break
    if len(selected) < 5:
        return dict(anchors_xy=None, reason="too_few_distinct_patches")
    angles = np.sort(np.arctan2([v-(y+b-1)/2 for u, v in selected],
                                [u-(x+r-1)/2 for u, v in selected]))
    gap = float(np.rad2deg(np.diff(np.r_[angles, angles[0]+2*np.pi]).max()))
    if gap > 160:
        return dict(anchors_xy=None, reason="one_sided_support")
    return dict(anchors_xy=selected, reason="selected", max_sector_gap_deg=gap)
