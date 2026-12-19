"""Shared order and continuous-hold checks for observed box landing phases."""

_LANDING = ("lift", "contact", "stable", "release", "withdraw")
_HOLD = "continuous_two_hand_hold"
_PHASES = (*_LANDING, _HOLD)


def _order(events, names):
    """False for a proven reversal, None for missing or overlapping bounds."""
    known = [(i, events[k]) for i, k in enumerate(names) if k in events]
    if any(a[0] > b[1] for i, a in known for j, b in known if i < j):
        return False
    if len(known) == len(names) and all(a[1] < b[0] for (_, a), (_, b) in zip(known, known[1:])):
        return True
    return None


def _hold_covers_landing(times, hold):
    """The guaranteed two-hand interval covers lift through contact and ends before release."""
    return (hold[0] <= times["lift"][0] and times["contact"][1] <= hold[1]
            and times[_HOLD][1] < times["release"][0])
