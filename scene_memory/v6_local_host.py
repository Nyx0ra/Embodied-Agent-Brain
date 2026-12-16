"""In-process entry to Chen's offline compiler and guarded TaskRun.

Only the writer that first unlocks an observation may notify its reader.
A poll, a timeout and a restart never invoke a callback. All physical
evidence is still supplied by the owner, never by the compiler.
"""
from copy import deepcopy
import json
from pathlib import Path
import re

from sgtp.v6.long_task.planning import compile_plan, engineering_plan

from . import v6_runtime as runtime
from .v6_log import _require


def compile_proposal(proposal):
    """Compile an owner-verified V6 proposal. Its response digest identifies the task, not a run."""
    _require(isinstance(proposal, dict) and isinstance(proposal.get("draft"), dict)
             and isinstance(proposal.get("instruction"), str)
             and isinstance(proposal.get("response_sha256"), str)
             and re.fullmatch("[0-9a-f]{64}", proposal["response_sha256"]), "invalid V6 proposal")
    task_id = "619-" + proposal["response_sha256"][:12]
    compiled = compile_plan(proposal["instruction"], deepcopy(proposal["draft"]))
    # Same JSON boundary as sgtp.v6.compile.run_one, without writing a plan
    # file, running its simulated world or exposing the proposal to sensors.
    return json.loads(json.dumps(engineering_plan(compiled, task_id), allow_nan=False))


class LocalHost:
    """Owner-side adapter. Keep the returned head separately for the next submission."""

    def __init__(self, folder, *, observe):
        _require(callable(observe), "expected a local observation reader")
        self.folder = Path(folder)
        self._observe = observe

    def start(self, proposal, *, module_profile, policy=None):
        _require(isinstance(module_profile, dict), "direct host requires a registered module profile")
        plan = compile_proposal(proposal)
        first = runtime.start(self.folder, plan, proposal["instruction"], module_profile=module_profile, policy=policy)
        return self._advance(first)

    def status(self, *, expect=None):
        return runtime.status(self.folder, expect=expect)

    def accept(self, *, expect, **inputs):
        """Submit one externally supplied handoff, feedback batch or late observation."""
        _require(isinstance(expect, str) and expect, "expected the saved owner head")
        _require(set(inputs) <= {"feedback", "arrival", "tool_events", "clarification", "reply",
                                 "view", "config", "rgbd", "visual", "return_trip", "process"}, "unexpected module input")
        with runtime._db(self.folder, write=True) as db:
            result = runtime._submit(db, expect, None, inputs, require_modules=True)
        return self._advance(result, return_committed=set(inputs) == {"return_trip"})

    def _advance(self, result, *, return_committed=False):
        while not result["packet"].get("return_missing"):
            head = result["head"]
            packet = deepcopy(result["packet"])
            if return_committed:
                # Only the writer of the final stop unlocks the first camera
                # notification. Recovery and ordinary status polls stay read-only.
                packet["request"] = deepcopy(result["preflight"]["observation"]["request"])
                packet.pop("observation_binding", None)
                return_committed = False
            if packet["request"]["kind"] not in ("observe", "verify_effect"):
                break
            packet["minimum_frame_seq"] = result["preflight"]["observation"]["minimum_frame_seq"]
            # No database lock during the callback. A concurrent reply wins
            # over a late callback via the same compare-and-swap as the CLI.
            try:
                incoming = self._observe(packet)
            except TimeoutError:
                incoming = None
            if incoming is None:
                return self.status(expect=head)
            _require(isinstance(incoming, dict) and isinstance(incoming.get("view"), dict)
                     and set(incoming) <= {"view", "rgbd", "visual", "config", "return_trip", "process"},
                     "reader must supply one observation and its attachments")
            result = runtime.submit(self.folder, expect=head, **incoming)
        return result
