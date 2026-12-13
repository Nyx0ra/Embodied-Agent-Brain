"""Read-only evidence needs, plus a separate offline measure of projected coverage."""
from dataclasses import dataclass
from hashlib import sha256


# Only request image evidence when the existing advice calls for it. In
# particular, a pending visit, stale arrival or ambiguous goal takes priority.
_GAPS = {
    "request_surface_review": "unverified_surface",
    "observe_table": "unseen_surface",
    "request_full_coverage": "incomplete_coverage",
    "request_wider_view": "missing_context",
    "request_clear_view": "poor_visibility",
    "request_fresh_frame": "missing_fresh_frame",
    "verify_table": "uncertain_identity",
}


def observation_request(scene, state):
    """Project existing advice. No second target selection, budget or ledger."""
    plan = state.get("surface_plan")
    advice = state["next_observation"]
    action = advice["action"]
    if (not plan or state["search_status"] not in ("observation_required", "unresolved")
            or state["pending"] or state["visits_remaining"] <= 0 or action not in _GAPS
            or state["grounding"] in ("unsupported", "ambiguous")):
        return None
    key = advice.get("table_id") if plan["scope"] == "tabletop" else advice.get("anchor_id")
    if type(key) is not int or key not in plan["tiers"]["table"]:
        return None
    review = key in plan["review_only_ids"]
    if review != (action == "request_surface_review"):
        return None
    if scene.digest != state["scene_digest"]:
        raise ValueError("observation request on another scene")
    links = next((r["part_ids"] for r in plan["part_links"] if r["parent_id"] == key), [])
    return dict(scope=plan["scope"], target_label=state["target_label"], surface_id=key,
                part_hints=list(links), binding_record_id=state["binding_record_id"],
                scene_digest=scene.digest, graph_sha256=sha256(scene.nodes).hexdigest(),
                coordinate_frame=scene.coordinate_frame, map_version=state["map_version"],
                visits_remaining=state["visits_remaining"], review_only=review,
                gap=_GAPS[action], reason=advice["reason"], action=action,
                requires=["fresh_settled_frame", "surface_identity", "visible_extent",
                          "target_on_surface"], objective="new_visible_surface",
                allows_motion=False, allows_3d_object_binding=False)


def _cells(values):
    data = tuple(values)
    if any(type(i) is not int or i < 0 for i in data):
        raise ValueError("invalid voxel index")
    return frozenset(data)


@dataclass(frozen=True)
class ProjectedCoverage:
    """One offline trajectory prefix. Cell IDs are local to a fixed voxel index."""
    binding: str
    graph: str
    surface: int
    index: str
    universe: frozenset
    seen: frozenset = frozenset()

    @classmethod
    def start(cls, request, *, graph_sha256, surface_id, index_id, universe):
        if (not request or request["objective"] != "new_visible_surface"
                or request["allows_motion"] is not False or request["allows_3d_object_binding"] is not False
                or type(surface_id) is not int or surface_id < 0 or type(request["surface_id"]) is not int
                or surface_id != request["surface_id"] or graph_sha256 != request["graph_sha256"]
                or not all(isinstance(s, str) and s.strip()
                           for s in (index_id, graph_sha256, request["binding_record_id"]))):
            raise ValueError("unmatched observation request")
        return cls(request["binding_record_id"], graph_sha256, surface_id, index_id, _cells(universe))

    def measure(self, cells):
        """Return a new prefix and marginal utility. Unknown input adds no evidence."""
        if cells is None or not self.universe:
            return self, dict(new=None, repeated=None, total=len(self.seen))
        hits = _cells(cells)
        if not hits <= self.universe:
            raise ValueError("cells outside target surface")
        combined = self.seen | hits
        return (ProjectedCoverage(self.binding, self.graph, self.surface, self.index, self.universe, combined),
                dict(new=len(hits-self.seen), repeated=len(hits & self.seen), total=len(combined)))
