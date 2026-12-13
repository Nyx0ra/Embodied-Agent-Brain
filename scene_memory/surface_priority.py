"""Task-scoped observation hints, separate from the host's permission to visit."""
from core.structured_output import strict_json

from .furniture_links import furniture_links, observation_only, part_ids
from .household_grounding import _TABLE, _label


class SurfaceIndex:
    """Index only same-graph hints. No inferred parents, stations or successful visits."""

    def __init__(self, scene, enabled, tabletop_ids):
        if type(enabled) is not bool or (not enabled and tabletop_ids is not None):
            raise ValueError("tabletop inventory requires explicit surface priority")
        nodes = {n["id"]: n for n in strict_json(scene.nodes)}
        if tabletop_ids is not None and (
                not isinstance(tabletop_ids, (list, tuple))
                or any(type(i) is not int or i not in nodes for i in tabletop_ids)
                or len(set(tabletop_ids)) != len(tabletop_ids)):
            raise ValueError("expected ordered, unique table inventory within scene")
        self.enabled = enabled
        self.tabletop_ids = None if tabletop_ids is None else tuple(tabletop_ids)
        self.parts = part_ids(strict_json(scene.edges))
        self.links = furniture_links(scene) if enabled else {}
        self.blocked = self.parts | {k for k, n in nodes.items() if observation_only(n)}
        self.minimum = scene.floor_z_m + scene.min_table_height_m

    def restrict_tables(self, graph):
        if self.tabletop_ids is None or graph["status"] == "unsupported":
            return graph
        by_id = {c["table_id"]: c for c in graph["candidates"]}
        offered = [by_id[k] for k in self.tabletop_ids if k in by_id]
        # A smaller host inventory cannot resolve a graph ambiguity or create
        # a binding to a different object.
        if not offered:
            return dict(graph, candidates=[], status="needs_observation", reason="no_shared_table")
        return dict(graph, candidates=offered)

    def _plan(self, scope, tiers, allowed):
        ordered = [i for ids in tiers.values() for i in ids]
        return dict(scope=scope, tiers=tiers,
                    review_only_ids=[i for i in ordered if i not in allowed],
                    part_links=[dict(parent_id=i, part_ids=list(self.links[i])) for i in ordered if i in self.links],
                    allows_motion=False, allows_3d_object_binding=False)

    def tabletop(self, candidates):
        pending = [c for c in candidates if c["verdict"] in ("uncertain", "unknown")]
        tiers = dict(table=[c["table_id"] for c in pending], other_support=[], floor=[])
        return self._plan("tabletop", tiers, {c["table_id"] for c in pending
                                               if c["station_configured"] and c["table_id"] not in self.blocked})

    def open_pool(self, reviews, tried):
        tiers = dict(table=[], other_support=[], floor=[])
        available = {}
        for row in reviews:
            key = row["anchor_id"]
            if key in tried or key in self.parts:
                continue
            table = _label(row["label"]) in _TABLE
            reason = row["reason"]
            if reason == "floor_candidate":
                tiers["floor"].append(key)
            elif reason == "support_candidate":
                tiers["table" if table else "other_support"].append(key)
            elif (table and reason == "incomplete_or_part" and row.get("observation_only")
                  and row["entity_type"] != "object_part" and row["top_z_m"] is not None
                  and row["top_z_m"] >= self.minimum):
                # Preserve an explicitly partial tabletop for review. Never
                # upgrade a rejected leg, unsupported label or invalid box.
                tiers["table"].append(key)
            if row["eligible"] and key not in self.blocked:
                available[key] = row
        plan = self._plan("open", tiers, available)
        # Host order breaks ties. No automatic visit, reset of budget or
        # interpretation of an unknown observation as a negative.
        for tier, ids in tiers.items():
            current = [available[i] for i in ids if i in available]
            if current:
                return plan, tier, current
        return plan, None, []
