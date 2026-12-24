"""Lightweight observation requests shared by the planner and field bindings."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class ObservationTarget:
    object_id:str
    fields:tuple[str,...]


@dataclass(frozen=True)
class ObservationRequest:
    """A request for evidence, not a command or a source of observed values."""
    task_id:str
    visit_id:str
    round:int
    region_id:str
    map_version:str
    observation_id:str
    source_digest:str
    targets:tuple[ObservationTarget,...]
    execution_authorized:Literal[False]=False


def _observation_targets(memory, task, query):
    if query.status not in ('ambiguous','missing_facts','attribute_conflict'):
        return ()
    keys = sorted(set(task.get('attributes', {})) | set(task.get('required_attributes', ())))
    targets = []
    for candidate in query.candidate_ids:
        fields = tuple(k for k in keys if len(memory.attribute_values(candidate, k)) != 1)
        if fields:
            targets.append(ObservationTarget(candidate, fields))
    # Even perfect inspection cannot choose between two established matches.
    if len(query.candidate_ids) - len(targets) >= 2:
        return ()
    return tuple(targets)
