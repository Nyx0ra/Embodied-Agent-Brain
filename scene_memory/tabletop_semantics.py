"""Local, fixed-vocabulary RT-DETRv2 tabletop detections. No downloads or motion.

The host provides the exact ONNX file. A proposal is not an identity, a
support relation, or a claim that the view is free of occlusion.
"""
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from .rim_candidates import rim_candidates
from .station_frame import validate_rgb_image


MODEL = "onnx-community/rtdetr_v2_r18vd-ONNX"
REVISION = "936f90b6a476c6da4dfe053fc521af55285976ba"
MODEL_SHA = "583a236ac21c95a7fd94f284fc21485e42355bfef82c27011ba78fbc09ee87e2"
LABELS = {"bottle": 39, "cup": 41, "bowl": 45}
_VERSION = "tabletop-rtdetr.v3"
_PROPOSAL, _REVIEW, _STRONG, _MARGIN = .25, .45, .60, .15


def _iou(a, b):
    x, y, r, d = a
    u, v, s, t = b
    intersection = max(0, min(r, s) - max(x, u)) * max(0, min(d, t) - max(y, v))
    return intersection / ((r - x) * (d - y) + (s - u) * (t - v) - intersection)


def _decode(logits, boxes, size, mirrored):
    """All classes compete before filtering. Box edges use original RGB pixels."""
    if (logits.shape != (1, 300, 80) or boxes.shape != (1, 300, 4)
            or not np.isfinite(logits).all() or not np.isfinite(boxes).all()
            or np.any(boxes < 0) or np.any(boxes > 1)):
        raise ValueError("unexpected RT-DETRv2 output")
    width, height = size
    scores = 1 / (1 + np.exp(-np.clip(logits[0], -60., 60.)))
    result = []
    for q, label in zip(*np.nonzero(scores >= _PROPOSAL)):
        cx, cy, w, h = map(float, boxes[0, q])
        if mirrored:
            cx = 1. - cx
        edges = np.clip([cx-w/2, cy-h/2, cx+w/2, cy+h/2], 0, 1)
        x, y, r, b = np.rint(edges * [width, height, width, height]).astype(int).tolist()
        if x >= r or y >= b:
            continue
        result.append((float(scores[q, label]), int(label), [x, y, r, b]))
    return sorted(result, reverse=True)


def _select(rows, target, size):
    return _select_class(rows, target, size, LABELS[target])


def _select_class(rows, target, size, label_id):
    """Require agreement under horizontal reflection, never use it as a second observation."""
    width, height = size
    candidates = []
    for view, detections in enumerate(rows):
        for score, category, box in detections:
            if category != label_id:
                continue
            # Merge duplicate queries only at very high overlap. A second
            # distinct proposal is a reason to abstain, even if it is weaker.
            same = next((c for c in candidates if _iou(c["bbox_xyxy"], box) >= .90), None)
            if same and same["scores"][view] is not None:
                continue
            if view:
                hits = [c for c in candidates if c["scores"][0] is not None
                        and c["scores"][1] is None and _iou(c["bbox_xyxy"], box) >= .65]
                if len(hits) == 1:
                    match = hits[0]
                    match["scores"][1] = score
                    match["score"] = max(score, match["score"])
                    match["reflected_box"] = box
                    continue
            candidates.append({"bbox_xyxy": box, "score": score, "scores": [None, score] if view else [score, None]})
    for c in candidates:
        boxes = [c["bbox_xyxy"]]
        if "reflected_box" in c:
            boxes.append(c["reflected_box"])
        c["clipped"] = any(min(x, y, width-r, height-b) <= 1 for x, y, r, b in boxes)
        # In a tabletop overview, a region filling a quarter of the frame
        # can be the support itself. A close-up of a real object also needs
        # a wider view. This cannot establish a physical size or a class.
        c["needs_context"] = any(4 * (r-x) * (b-y) >= width * height for x, y, r, b in boxes)
        # Scores are independent sigmoids. A low second-class score for the
        # same region must not be counted as another object. Check the margin
        # in EACH view, so a disagreement cannot be hidden by averaging.
        rivals = set()
        for view, detections in enumerate(rows):
            score = c["scores"][view]
            if score is None:
                continue
            region = c.get("reflected_box", c["bbox_xyxy"]) if view else c["bbox_xyxy"]
            rivals.update(k for other, k, box in detections
                          if k != label_id and other >= score - _MARGIN and _iou(box, region) >= .5)
        c["competing_ids"] = sorted(rivals)
    candidates.sort(key=lambda c: -c["score"])
    weak = [c for c in candidates if c["score"] < _REVIEW]
    candidates = [c for c in candidates if c["score"] >= _REVIEW]
    if not candidates:
        status, reason = ("poor_quality", "weak_only") if weak else ("not_detected", "no_semantic_proposal")
    elif len(candidates) > 1:
        status, reason = "ambiguous", "multiple_candidates"
    else:
        c = candidates[0]
        x, y, r, b = c["bbox_xyxy"]
        if c["clipped"] or min(r-x, b-y) < 12:
            status, reason = "poor_quality", "edge_or_small"
        elif c["needs_context"]:
            status, reason = "poor_quality", "insufficient_context"
        elif c["competing_ids"]:
            status, reason = "poor_quality", "conflicting_category"
        elif None in c["scores"] or min(c["scores"]) < _STRONG:
            status, reason = "poor_quality", "weak_or_inconsistent"
        else:
            status, reason = "unique", "consistent_2d_candidate"
    return dict(target_label=target, status=status, reason=reason, candidate_count=len(candidates),
                candidates=candidates[:8], weak_proposals=weak[:8], weak_count=len(weak))


@dataclass(frozen=True)
class _TargetView:
    detector: "TabletopDetector"
    target_label: str

    @property
    def profile_id(self):
        return sha256(f"{self.detector.profile_id}/{self.target_label}".encode()).hexdigest()

    def __call__(self, data):
        return self.detector.inspect(data)[self.target_label]


class TabletopDetector:
    """Fixed COCO subset and locked CPU backend, shared across bound targets."""

    profile_id = sha256(f"{_VERSION}/{MODEL_SHA}".encode()).hexdigest()

    def __init__(self, model):
        model = Path(model)
        if model.stat().st_size != 81_057_510:
            raise ValueError("unexpected ONNX file size")
        raw = model.read_bytes()
        if sha256(raw).hexdigest() != MODEL_SHA:
            raise ValueError("unexpected ONNX digest")
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 3
        self.session = ort.InferenceSession(raw, options, providers=["CPUExecutionProvider"])
        if self.session.get_providers() != ["CPUExecutionProvider"]:
            raise ValueError("CPU execution required")

    def for_target(self, target):
        if target not in LABELS:
            raise ValueError("unsupported tabletop label")
        return _TargetView(self, target)

    def inspect(self, data: bytes, *, raw_dir=None, include_context=False) -> dict:
        media = "image/png" if isinstance(data, bytes) and data.startswith(b"\x89PNG") else "image/jpeg"
        size = validate_rgb_image(data, media)
        with Image.open(BytesIO(data)) as image:
            pixels = np.asarray(image.resize((640, 640), Image.Resampling.BILINEAR), dtype=np.float32)
        batch = pixels.transpose(2, 0, 1)[None] / np.float32(255.)
        if raw_dir is not None:
            raw_dir = Path(raw_dir)
            raw_dir.mkdir(parents=True, exist_ok=False)
        predictions = []
        for name, tensor in (("original", batch), ("reflected", batch[:, :, :, ::-1])):
            try:
                logits, boxes = self.session.run(["logits", "pred_boxes"], {"pixel_values": np.ascontiguousarray(tensor)})
            except Exception as error:
                raise ValueError("local semantic inference failed") from error
            if raw_dir is not None:
                np.savez(raw_dir / (name + ".npz"), logits=logits, pred_boxes=boxes)
            predictions.append((logits, boxes))
        return self._classify(data, size, predictions, include_context)

    @classmethod
    def _classify(cls, data, size, predictions, include_context):
        """Decode the original and reflected tensors in that order, also for archived runs."""
        if len(predictions) != 2:
            raise ValueError("expected original and reflected predictions")
        rows = [_decode(logits, boxes, size, bool(i)) for i, (logits, boxes) in enumerate(predictions)]
        digests = [sha256(logits.tobytes() + boxes.tobytes()).hexdigest() for logits, boxes in predictions]
        common = dict(scope="semantic_2d_only", image_sha256=sha256(data).hexdigest(), model_sha256=MODEL_SHA,
                      width=size[0], height=size[1], output_sha256=digests)
        categories = LABELS.copy()
        if include_context:
            # The pinned model calls these classes diningtable and tvmonitor.
            # Reuse both passes and all existing rejection criteria.
            categories.update(table=60, screen=62)
        results = {label: dict(**common, profile_id=sha256(f"{cls.profile_id}/{label}".encode()).hexdigest(),
                               **_select_class(rows, label, size, index))
                   for label, index in categories.items()}
        # Grey contours may suggest regions for a clearer view. A cup rim is
        # not a bowl detection and cannot change the semantic verdict.
        if results["bowl"]["status"] in ("poor_quality", "not_detected"):
            results["bowl"]["rim_hints"] = rim_candidates(data)
        return results
