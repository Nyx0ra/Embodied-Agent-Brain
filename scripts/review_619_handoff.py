"""Replay a retained post-placement handoff interruption without granting a retry."""
from scene_memory.fixed_trial import _load
from scene_memory.v6_log import _require
from scripts.field619 import fixed_window as window
from scripts.review_619_place_timeout import run_review


def review(folder, operator):
    row = window._interrupted_grasp_evidence(folder, operator, kind=window._HANDOFF)
    interrupted = _load(folder, "interrupted.json")["recorded_ns"]
    exited = _load(folder, "exit.json")["observed_ns"]
    _require(window._incident_kind(row) == window._HANDOFF
             and window._archive_digest(folder) == row["records_sha256"], "invalid_handoff_evidence")
    return dict(review=row, status="eligible_for_operator_review_only", execution_authorized=False,
                interrupt_to_exit_observation_ns=exited - interrupted, view3_present=False,
                host_handback_complete=False)


if __name__ == "__main__":
    run_review(review, __doc__)
