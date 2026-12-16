"""Opt-in interception before Console.run_prompt enters V5. No UI or device imports."""

from sgtp.v6.long_task.contracts import from_instruction
from sgtp.v6.long_task.proposals import commands

from . import v6_runtime as runtime
from .v6_log import GOALS, _require


def _commands():
    approved = {}
    by_goals = {tuple(goals): task for task, goals in GOALS.items()}
    for text in commands():
        task = by_goals.get(from_instruction(text).goals)
        _require(task and task not in approved.values(), "unrecognized or duplicate demo command")
        approved[text] = task
    _require(set(approved.values()) == GOALS.keys(), "incomplete demo command set")
    return approved


class PromptBridge:
    """Bind one owner folder to one chain. None alone delegates to the old UI.

    Supply verified proposals and module registrations keyed by task. Exceptions
    must stop the submission. A repeat only reads the already committed request.
    """

    def __init__(self, host, *, proposals, profiles, placement_policy=None):
        self.host = host
        self.proposals = proposals
        self.profiles = profiles
        self.policy = placement_policy
        self.approved = _commands()

    def intercept(self, console, continuation=False, *, cable=False, legacy_commands=()):
        text = console.instruction.get("1.0", "end-1c").strip()
        task = self.approved.get(text)
        pending = console.pending_choice
        if self.host.folder.exists():
            _require(task and not (pending or continuation or cable), "resume the original demo session")
            self._idle(console)
            with runtime._db(self.host.folder) as db:
                port, instruction, _, head = runtime._restore(db, None)
                _require(port.run.task == task and instruction == text, "another command owns this session")
            return dict(task=task, decision="existing", state=self.host.status(expect=head))

        if not task:
            # Preserve a legacy ID reply without routing a pending long instruction to V5.
            prior = pending["text"].strip() if pending else ""
            _require(isinstance(legacy_commands, (tuple, list, set, frozenset)) and
                     prior not in self.approved and (prior if pending else text) in legacy_commands,
                     "confirm the full demo command")
            return None

        self._idle(console)
        _require(not (pending or continuation or cable), "demo requires a fresh normal prompt")
        proposal = self.proposals.get(task)
        _require(isinstance(proposal, dict) and proposal.get("instruction") == text,
                 "missing or mismatched proposal for this instruction")
        state = self.host.start(proposal, module_profile=self.profiles.get(task),
                                policy=self.policy if task == "05" else None)
        return dict(task=task, decision="started", state=state)

    @staticmethod
    def _idle(console):
        _require(not console.api.busy and not console.hume_panel.active() and console.g1_panel.ctl.trip is None,
                 "finish the current UI task first")
