"""Opt-in contract for host-supplied, text-conditioned 2D proposals.

No backend is bundled. Only original image bytes and the exact requested
phrase enter the provider. Graph nodes, fixed detections and reviews do not.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
import re
from typing import Callable

from .bowl_appearance import _box
from .nav_handoff_adapter import _number
from .station_frame import validate_rgb_image
from .tabletop_semantics import MODEL_SHA


@dataclass(frozen=True)
class TextRegionQuery:
    """One host-approved noun phrase and a pinned provider. No automatic fallback."""

    phrase: str
    model_sha256: str
    min_score: float
    detect: Callable[[bytes, str], dict]

    def __post_init__(self):
        if (not isinstance(self.phrase, str) or len(self.phrase) > 80
                or not re.fullmatch(r"[a-z]+(?:[ -][a-z]+){0,5}|[\u4e00-\u9fff]{1,24}", self.phrase)
                or not isinstance(self.model_sha256, str) or not re.fullmatch("[0-9a-f]{64}", self.model_sha256)
                or self.model_sha256 == MODEL_SHA or not callable(self.detect)
                or not _number(self.min_score) or not 0 < self.min_score <= 1):
            raise ValueError("expected a literal phrase, distinct model digest, cutoff and text provider")

    @property
    def profile_id(self):
        options = ["text-regions.v1", self.model_sha256, self.phrase, self.min_score]
        return sha256(json.dumps(options).encode()).hexdigest()

    def __call__(self, rgb):
        width, height = validate_rgb_image(rgb, "image/jpeg")
        identity = dict(image_sha256=sha256(rgb).hexdigest(), query=self.phrase, model_sha256=self.model_sha256)
        result = dict(**identity, scope="text_conditioned_2d_only", profile_id=self.profile_id,
                      target_label=self.phrase, width=width, height=height, candidates=[], candidate_count=0)
        try:
            reply = self.detect(rgb, self.phrase)
        except Exception:
            # A backend failure must not strand a visit or become an empty detection.
            return dict(result, status="poor_quality", reason="provider_failed", candidate_count=None)
        if (type(reply) is not dict or reply.keys() != identity.keys() | {"candidates"}
                or any(type(reply[k]) is not str or reply[k] != v for k, v in identity.items())
                or type(reply["candidates"]) is not list):
            return dict(result, status="poor_quality", reason="unbound_reply", candidate_count=None)
        boxes = []
        for item in reply["candidates"]:
            if (type(item) is not dict or item.keys() != {"bbox_xyxy", "score"}
                    or not _box(item["bbox_xyxy"], width, height)
                    or not _number(item["score"]) or not 0 <= item["score"] <= 1):
                return dict(result, status="poor_quality", reason="invalid_proposal", candidate_count=None)
            boxes.append(dict(bbox_xyxy=list(item["bbox_xyxy"]), score=item["score"]))
        result.update(candidates=boxes[:8], candidate_count=len(boxes))
        if not boxes:
            return dict(result, status="not_detected", reason="no_text_proposal")
        if max(b["score"] for b in boxes) < self.min_score:
            return dict(result, status="poor_quality", reason="weak_proposals")
        if len(boxes) > 1:
            return dict(result, status="ambiguous", reason="multiple_proposals")
        return dict(result, status="unique", reason="single_text_candidate")
