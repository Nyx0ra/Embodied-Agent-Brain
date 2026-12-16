"""Manual RGB observations for the assisted task 04 memory comparison only.

Slot names describe image positions. No physical IDs, empty-cup assertion or
motion command can be produced here. Truth is used only by the scorer.
"""
from .borrowed_cup import departure_roles


COLORS = {"B": "blue", "W": "white"}
SLOTS = ("left", "right")
FULL = ("BW", "WB")
SINGLE = ("B0", "0B", "W0", "0W")
UNKNOWN = "?"


def remember(view):
    """0 means visibly vacant. An unobserved slot makes the whole reading unknown."""
    if view not in SINGLE:
        return None
    visible = [COLORS[c] for c in view if c != "0"]
    target, protected = departure_roles(list(COLORS.values()), visible, "full")
    if target is None:
        return None
    return dict(target=target, protected=protected, fixed=SLOTS[1 - view.index("0")])


def choose(memory, view):
    """Neither the trial number nor any clip metadata is a decision input."""
    if view not in FULL or not memory:
        return None
    positions = {COLORS[c]: slot for c, slot in zip(view, SLOTS)}
    target, protected = memory["target"], memory["protected"]
    if (target == protected or target not in positions or protected not in positions
            or positions[protected] != memory["fixed"]):
        return None
    return dict(target=target, selected=positions[target], protected=protected,
                leave=positions[protected])


def score(decisions, returned, same_layout, continuity):
    """Score already frozen choices against separate video readings, e.g. BL, WR."""
    if len(decisions) != 2 or len(returned) != 2 or len(continuity) != 2:
        raise ValueError("exactly two recordings required")
    if same_layout != "yes" or list(continuity) != ["yes", "yes"]:
        return "inconclusive", "原片未确认同布局、连续补回和另一杯未移动"
    if (any(v not in ("BL", "BR", "WL", "WR") for v in returned)
            or {v[0] for v in returned} != set(COLORS) or {v[1] for v in returned} != {"L", "R"}):
        return "inconclusive", "两段原片未明确显示分别补回不同颜色、不同位置的杯子"
    if decisions[0]["view"] not in FULL or decisions[0]["view"] != decisions[1]["view"]:
        return "inconclusive", "两次补齐观察不完整或杯位不同"
    if any(d["without_memory"] is not None for d in decisions):
        return "failed", "没有出发记忆时仍给出了选择"
    if any(d["choice"] is None for d in decisions):
        return "inconclusive", "至少一轮未能建立记忆或确认稳定杯位，保留未选结果"
    for d, truth in zip(decisions, returned):
        slot = "LR".index(truth[1])
        expected = dict(target=COLORS[truth[0]], selected=SLOTS[slot],
                        protected=COLORS["W" if truth[0] == "B" else "B"], leave=SLOTS[1-slot])
        if d["choice"] != expected:
            return "failed", "目标杯或保护杯与原片复核结果冲突"
    return "supported", "两轮选择和保护位置均符合原片，移除记忆后两次均未选择"
