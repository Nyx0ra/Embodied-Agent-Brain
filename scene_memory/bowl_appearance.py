"""CPU exemplar matching for a coloured prop. No semantic or physical verdict."""
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json

import numpy as np
from PIL import Image
from scipy import ndimage

from .station_frame import validate_rgb_image


def _rgb(data):
    media = "image/png" if isinstance(data, bytes) and data.startswith(b"\x89PNG") else "image/jpeg"
    validate_rgb_image(data, media)
    with Image.open(BytesIO(data)) as image:
        return np.asarray(image, dtype=np.float32)


def _box(box, w, h):
    return (type(box) in (list, tuple) and len(box) == 4 and all(type(x) is int for x in box)
            and 0 <= box[0] < box[2] <= w and 0 <= box[1] < box[3] <= h)


def _chroma(rgb):
    # Project away the grey axis so shade does not select a different hue.
    color = rgb - rgb.mean(axis=-1, keepdims=True)
    length = np.linalg.norm(color, axis=-1)
    return color / np.maximum(length[..., None], 1.0), length


@dataclass(frozen=True)
class BowlAppearance:
    """A source-pinned colour patch on a known example, never a test-frame ROI."""

    reference_sha256: str
    patch_xyxy: tuple[int, int, int, int]
    color_rgb: tuple[int, int, int]

    @classmethod
    def from_reference(cls, data: bytes, patch_xyxy):
        rgb = _rgb(data)
        if not _box(patch_xyxy, rgb.shape[1], rgb.shape[0]):
            raise ValueError("invalid reference patch")
        x0, y0, x1, y1 = patch_xyxy
        patch = rgb[y0:y1, x0:x1]
        if min(patch.shape[:2]) < 8:
            raise ValueError("reference patch too small")
        median = np.median(patch, axis=(0, 1))
        hue, strength = _chroma(median)
        directions, norms = _chroma(patch)
        if strength < 25 or np.mean(((directions @ hue) >= .95) & (norms >= 18)) < .7:
            raise ValueError("reference must contain one sufficiently chromatic surface")
        return cls(sha256(data).hexdigest(), tuple(patch_xyxy), tuple(map(int, median)))

    @property
    def profile_id(self):
        fields = ["colored-bowl.v1", self.reference_sha256, self.patch_xyxy, self.color_rgb]
        return sha256(json.dumps(fields).encode()).hexdigest()

    def __call__(self, data: bytes) -> dict:
        rgb = _rgb(data)
        height, width = rgb.shape[:2]
        digest = sha256(data).hexdigest()
        result = {"profile_id": self.profile_id, "image_sha256": digest, "width": width, "height": height,
                  "scope": "appearance_only", "candidates": []}
        if digest == self.reference_sha256:
            return dict(result, status="poor_quality", reason="reference_is_not_an_observation")
        if min(width, height) < 48 or np.mean(rgb.max(-1) > 40) < .05:
            return dict(result, status="poor_quality", reason="small_or_dark_frame")
        hue, _ = _chroma(np.asarray(self.color_rgb, dtype=np.float32))
        directions, strength = _chroma(rgb)
        mask = ((directions @ hue) > .95) & (strength >= 18) & (rgb.max(-1) >= 45)
        # Closing joins small specular holes. Keep frame borders for the clipping check.
        mask = ndimage.binary_closing(np.pad(mask, 2), iterations=2)[2:-2, 2:-2]
        labels, count = ndimage.label(mask)
        minimum = max(12, round(.035 * min(width, height)))
        candidates = []
        for key, bounds in enumerate(ndimage.find_objects(labels, count), 1):
            yy, xx = bounds
            w, h = xx.stop - xx.start, yy.stop - yy.start
            if min(w, h) < minimum or not .65 <= w / h <= 2.4:
                continue
            component = labels[bounds] == key
            area = int(component.sum())
            if area < .001 * height * width or area > .4 * height * width:
                continue
            coverage = area / (w * h)
            # Use a fitted second-moment ellipse, including rotated rims.
            y, x = np.nonzero(component)
            centered = np.stack((x - x.mean(), y - y.mean()))
            cov = centered @ centered.T / area
            eigen = np.linalg.eigvalsh(cov)
            if eigen[0] <= 0 or eigen[1] > 7 * eigen[0]:
                continue
            ellipse_area = 4 * np.pi * np.sqrt(np.linalg.det(cov))
            compactness = area / ellipse_area
            if not .52 <= coverage <= .93 or compactness < .87:
                continue
            clipped = xx.start == 0 or yy.start == 0 or xx.stop == width or yy.stop == height
            pixels = rgb[bounds][component]
            shading = float(np.ptp(np.percentile(pixels.mean(-1), (5, 95))))
            # A flat coloured disk alone is insufficient. Measure edge sharpness
            # locally, so a sharp unrelated object cannot make a blurred rim pass.
            grey = rgb[max(0, yy.start-2):yy.stop+2, max(0, xx.start-2):xx.stop+2].mean(-1)
            contrast = float(np.percentile(np.abs(ndimage.laplace(grey)), 98))
            candidates.append(dict(bbox_xyxy=[xx.start, yy.start, xx.stop, yy.stop], pixels=area,
                                   fill=round(coverage, 3), compactness=round(float(compactness), 3),
                                   clipped=clipped, shading=round(shading, 2), contrast=round(contrast, 2)))
        candidates.sort(key=lambda c: (-c["pixels"], c["bbox_xyxy"]))
        result.update(candidates=candidates[:8], candidate_count=len(candidates))
        if not candidates:
            return dict(result, status="not_detected", reason="no_matching_component")
        if len(candidates) > 1:
            return dict(result, status="ambiguous", reason="multiple_similar_regions")
        match = candidates[0]
        if match["clipped"] or match["shading"] < 15 or match["contrast"] < 6:
            return dict(result, status="poor_quality", reason="clipped_flat_or_blurred")
        return dict(result, status="unique", reason="one_appearance_candidate")


def projected_match(result, projections, item_ids):
    """Match one image candidate to one graph item in the same attested view.

    Boxes are integer, half-open pixel rectangles. The caller validates the
    camera/scene/visit origin. An overlap is only a proposed correspondence.
    """
    if result["status"] != "unique" or type(projections) is not list:
        return None
    u, v, r, b = result["candidates"][0]["bbox_xyxy"]
    seen, matches = set(), []
    for row in projections:
        if (not isinstance(row, dict) or type(row.get("item_id")) is not int
                or row["item_id"] in seen or row["item_id"] < 0
                or not _box(row.get("bbox_xyxy"), result["width"], result["height"])):
            return None
        seen.add(row["item_id"])
        x0, y0, x1, y1 = row["bbox_xyxy"]
        overlap = max(0, min(r, x1) - max(u, x0)) * max(0, min(b, y1) - max(v, y0))
        union = (r-u) * (b-v) + (x1-x0) * (y1-y0) - overlap
        if overlap / union >= .5:
            matches.append({"item_id": row["item_id"], "iou": round(overlap / union, 4)})
    if not set(item_ids) <= seen or len(matches) != 1 or matches[0]["item_id"] not in item_ids:
        return None
    return matches[0]
