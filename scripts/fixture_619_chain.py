"""Offline event envelope shared by the three 619 chain fixtures."""
from copy import deepcopy

from scripts.fixture_619_objects import INSTRUCTIONS


class Chain:
    def __init__(self, number, **config):
        self.scope = dict(task_id=f"fixture-{number:02d}", scene_version="fixture-map-v1",
                          source="synthetic_fixture", synthetic=True, real_dispatch_authorized=False)
        self.checkpoint = dict(self.scope, seq=1, call_id="start",
                               instruction=INSTRUCTIONS[number - 1], **deepcopy(config))
        self.events = []

    def _append(self, event, fields):
        previous = self.events[-1] if self.events else self.checkpoint
        seq = previous["seq"] + 1
        row = dict(self.scope, event=event, seq=seq, call_id=f"c{seq}", related_call_id=previous["call_id"])
        row.update(deepcopy(fields))
        self.events.append(row)
        return row

    def view(self, **fields):
        view = dict(frame_ref=f"fixture:view-{len(self.events)+2}", fresh_after_settle=True,
                    independent_of_executor=True)
        return self._append("chain_view", {**view, **fields})

    def act(self, skill, item_id, destination_id, **fields):
        receipt = dict(skill=skill, item_id=item_id, destination_id=destination_id,
                       status="completed", stopped=True, control_released=True, receiver_accepted=True)
        return self._append("action", {**receipt, **fields})

    def data(self):
        return self.checkpoint, self.events
