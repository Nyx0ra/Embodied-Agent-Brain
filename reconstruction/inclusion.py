"""Two-scale point-set support for geometry association and track confirmation."""
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components, maximum_bipartite_matching
from scipy.spatial import cKDTree


MIN_SUPPORT_VOXELS = 20
MIN_INCLUSION = .50
MIN_HISTORY_COVERAGE = .25
MIN_TIGHT_INCLUSION = .40
MIN_OCCUPIED_ENVELOPE = .90
MAX_OCCUPIED_VOLUME_RATIO = .10
MIN_SECONDARY_COMPONENT_FRACTION = .10
MIN_TOPOLOGY_WITNESSES = MIN_SUPPORT_VOXELS // 2


@dataclass(frozen=True)
class PairSupport:
    track_index: int
    label_compatible: bool
    intersection_voxels: int
    inclusion_ratio: float
    history_coverage: float
    envelope_distance_m: float
    tight_pairs: int
    tight_proposal_coverage: float
    tight_history_coverage: float
    proposal_radius_coverage: float

    @property
    def eligible(self):
        return (self.label_compatible and self.inclusion_ratio >= MIN_INCLUSION
                and self.tight_pairs >= MIN_SUPPORT_VOXELS
                and max(self.tight_proposal_coverage, self.tight_history_coverage) >= MIN_TIGHT_INCLUSION)


@dataclass(frozen=True)
class InclusionDecision:
    match: PairSupport | None = None
    unknown_reason: str | None = None
    pairs: tuple[PairSupport, ...] = ()


def _support(points):
    return points.min(axis=0), points.max(axis=0), cKDTree(points)


def _matched_pairs(edges):
    return int(np.count_nonzero(maximum_bipartite_matching(edges.tocsr(), perm_type="column") >= 0))


def _pair_support(proposal, history, index, label_compatible, tolerance, tight_radius):
    proposal_min, proposal_max, proposal_tree = proposal
    history_min, history_max, history_tree = history
    # A fragment can be at an edge of a large object's envelope while its
    # centroid is far from the full object centroid.
    gap = np.maximum(np.maximum(proposal_min - history_max, history_min - proposal_max), 0)
    distance = float(np.linalg.norm(gap))
    if distance > tolerance:
        return None
    edges = proposal_tree.sparse_distance_matrix(history_tree, tolerance, output_type="coo_matrix")
    # Each voxel on either side can contribute at most once, including exact
    # zero-distance pairs, which are represented by explicit sparse entries.
    intersection = _matched_pairs(edges)
    tight = intersection
    if tight_radius < tolerance:
        near = edges.data <= tight_radius
        tight_edges = coo_matrix((edges.data[near], (edges.row[near], edges.col[near])), shape=edges.shape)
        tight = _matched_pairs(tight_edges)
    return PairSupport(index, label_compatible, intersection,
                       intersection / min(proposal_tree.n, history_tree.n),
                       intersection / history_tree.n, distance, tight,
                       tight / proposal_tree.n, tight / history_tree.n,
                       len(np.unique(edges.row)) / proposal_tree.n)


def _occupied_space_noise(proposal, history, pair):
    lo, hi, proposal_tree = proposal
    history_lo, history_hi, history_tree = history
    if (proposal_tree.n > MAX_OCCUPIED_VOLUME_RATIO * history_tree.n
            or pair.proposal_radius_coverage < MIN_INCLUSION
            or (pair.tight_pairs >= MIN_SUPPORT_VOXELS and pair.tight_proposal_coverage >= MIN_TIGHT_INCLUSION)):
        return False
    extent = hi - lo
    overlap = np.maximum(np.minimum(hi, history_hi) - np.maximum(lo, history_lo), 0)
    # For planar candidates, a zero-width axis contributes full coverage if
    # its coordinate lies in the history interval.
    axis_coverage = ((lo >= history_lo) & (hi <= history_hi)).astype(float)
    np.divide(overlap, extent, out=axis_coverage, where=extent > 0)
    return np.prod(axis_coverage) >= MIN_OCCUPIED_ENVELOPE


def _has_unsupported_component(proposal, history, radius):
    points = proposal[2].data
    distance, _ = history[2].query(points)
    unsupported = distance > radius
    if not unsupported.any():
        return False
    graph = proposal[2].sparse_distance_matrix(proposal[2], radius, output_type="coo_matrix")
    _, labels = connected_components(graph.tocsr(), directed=False)
    sizes = np.bincount(labels)
    supported = np.bincount(labels[~unsupported], minlength=len(sizes))
    significant = sizes >= max(MIN_TOPOLOGY_WITNESSES, MIN_SECONDARY_COMPONENT_FRACTION * len(points))
    separate_support = supported.sum() - supported >= MIN_TOPOLOGY_WITNESSES
    return bool(np.any(significant & separate_support & (supported < MIN_TIGHT_INCLUSION * sizes)))


def associate_inclusion(proposals, history_points, *, confirmed_count, voxel_size, max_distance):
    """Decide all candidates against the same frame-start history."""
    tolerance = min(2 * voxel_size, max_distance)
    tight_radius = min(1.5 * voxel_size, max_distance)
    histories = [(label, _support(points)) for label, points in history_points]
    decisions = {}
    for row, label, points in proposals:
        if len(points) < MIN_SUPPORT_VOXELS:
            reason = "empty_geometry" if not len(points) else "insufficient_support"
            decisions[row] = InclusionDecision(unknown_reason=reason)
            continue
        if not histories:
            decisions[row] = InclusionDecision()
            continue
        proposal = _support(points)
        nearby = tuple(pair for index, (history_label, history) in enumerate(histories)
                       if (pair := _pair_support(proposal, history, index, label == history_label,
                                                 tolerance, tight_radius)) is not None)
        pairs = tuple(pair for pair in nearby if pair.intersection_voxels >= MIN_SUPPORT_VOXELS)
        compatible = [pair for pair in pairs if pair.label_compatible and pair.inclusion_ratio >= MIN_INCLUSION]
        eligible = [pair for pair in compatible if pair.eligible]
        # A noisy proposal label must not hide geometry belonging to another track.
        covered = [pair for pair in pairs if pair.history_coverage >= MIN_HISTORY_COVERAGE]
        if len(covered) > 1:
            decisions[row] = InclusionDecision(unknown_reason="multiple_history_objects", pairs=pairs)
        elif len(eligible) > 1:
            decisions[row] = InclusionDecision(unknown_reason="ambiguous_history", pairs=pairs)
        elif (not any(pair.track_index < confirmed_count for pair in eligible)
              and any(pair.track_index < confirmed_count
                      and _occupied_space_noise(proposal, histories[pair.track_index][1], pair) for pair in nearby)):
            # A match to a tentative neighbor cannot override confirmed occupancy.
            decisions[row] = InclusionDecision(unknown_reason="occupied_space_noise", pairs=nearby)
        elif eligible:
            match = eligible[0]
            if _has_unsupported_component(proposal, histories[match.track_index][1], tolerance):
                decisions[row] = InclusionDecision(unknown_reason="unsupported_disconnected_component", pairs=pairs)
            else:
                decisions[row] = InclusionDecision(match=match, pairs=pairs)
        elif any(pair.inclusion_ratio >= MIN_INCLUSION for pair in pairs):
            reason = "weak_surface_support" if compatible else "label_conflict"
            decisions[row] = InclusionDecision(unknown_reason=reason, pairs=pairs)
        else:
            decisions[row] = InclusionDecision(pairs=pairs)
    return decisions


def confirms_tentative(previous_points, current_points, *, voxel_size, max_distance):
    tight_radius = min(1.5 * voxel_size, max_distance)
    pair = _pair_support(_support(current_points), _support(previous_points), 0, True,
                         tight_radius, tight_radius)
    return (pair is not None and pair.tight_pairs >= MIN_SUPPORT_VOXELS
            and min(pair.tight_proposal_coverage, pair.tight_history_coverage) >= MIN_TIGHT_INCLUSION)


def _has_detached_witness(weak_parts, parts, history_tree, labels, radius):
    observed_tree = cKDTree(np.concatenate(parts))
    sizes = np.bincount(labels)
    for points in weak_parts:
        if observed_tree.query(points)[0].min() <= radius:
            continue
        distances, indices = history_tree.query(points)
        distinct = np.unique(indices[distances <= radius])
        counts = np.bincount(labels[distinct], minlength=len(sizes))
        component = int(counts.argmax())
        size = sizes[component]
        if (size < MIN_SECONDARY_COMPONENT_FRACTION * history_tree.n
                or counts[component] < max(MIN_TOPOLOGY_WITNESSES, MIN_TIGHT_INCLUSION * size,
                                           MIN_INCLUSION * len(points))):
            continue
        distances, _ = observed_tree.query(history_tree.data[labels == component])
        if np.mean(distances <= radius) < MIN_TIGHT_INCLUSION:
            return True
    return False


def has_consistent_fragment_topology(parts, history, weak_parts, *, voxel_size, max_distance):
    """Require a connected chain of present surfaces supported by the same historical component."""
    if len(parts) < 2 and not weak_parts:
        return True
    radius = min(2 * voxel_size, max_distance)
    history_tree = cKDTree(history)
    graph = history_tree.sparse_distance_matrix(history_tree, radius, output_type="coo_matrix")
    _, labels = connected_components(graph.tocsr(), directed=False)
    # Broad evidence may veto a write, even when too weak to authorize one.
    if weak_parts and _has_detached_witness(weak_parts, parts, history_tree, labels, radius):
        return False
    if len(parts) < 2:
        return True
    components = []
    for points in parts:
        distance, indices = history_tree.query(points)
        supporting_labels = labels[indices[distance <= radius]]
        counts = np.bincount(supporting_labels)
        if not counts.size:
            return False
        dominant = int(counts.argmax())
        if counts[dominant] < MIN_SUPPORT_VOXELS or 2 * counts[dominant] <= len(supporting_labels):
            return False
        components.append(dominant)

    adjacency = np.eye(len(parts), dtype=bool)
    for i, points in enumerate(parts):
        tree = cKDTree(points)
        for j in range(i):
            if components[i] == components[j] and tree.query(parts[j])[0].min() <= radius:
                adjacency[i, j] = adjacency[j, i] = True
    return connected_components(csr_matrix(adjacency), directed=False, return_labels=False) == 1
