"""Estimate reinspection opportunities, never clear a ray or confirm an object."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Review:
    matches: np.ndarray
    nearer: np.ndarray
    farther: np.ndarray
    supported: np.ndarray
    conflict: np.ndarray


def review_neighbours(states, frames, source_frames, candidate, fusion_frames):
    """One vote per nearby mapping frame, excluding each point's own source.

    Non-returns and off-image points abstain. Even repeated support is only a
    reason to look again, since the camera centres need not coincide.
    """
    frames = tuple(frames)
    states = np.asarray(states)
    sources = np.asarray(source_frames)
    if (sources.ndim != 1 or sources.dtype.kind not in "iu" or not len(sources)
            or not np.isin(sources, list(fusion_frames)).all()
            or candidate in fusion_frames or len(set(frames)) != len(frames)
            or not set(frames).issubset(fusion_frames)
            or states.shape != (len(frames), len(sources))
            or not np.isin(states, ["matched", "nearer", "farther", "outside", "unknown"]).all()):
        raise ValueError("invalid or overlapping depth references")
    eligible = np.asarray(frames)[:, None] != sources

    def votes(state):
        return np.count_nonzero(eligible & (states == state), axis=0)

    match, front, back = (votes(key) for key in ("matched", "nearer", "farther"))
    supported = (match >= 3) & (front == 0) & (match > back)
    return Review(match, front, back, supported, (match > 0) & (front > 0))
