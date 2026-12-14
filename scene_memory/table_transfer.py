"""Task 02. Copy an observed order using the other pair, then release the long table.

Slots are in the local demonstration frame. Explicit null means a verified
vacancy only within a complete view. Each handoff needs independent evidence
that the other desk has not changed since its named observation.
"""
from .task_chain import review_chain


_SLOTS = ("left", "center", "right")
_STORAGE = ("store1", "store2")
_SWAP = (("left", "center", "buffer_clear"), ("right", "left", "bypass_clear"),
         ("center", "right", "regrasp_clear"))


def _named(value):
    return isinstance(value, str) and bool(value) and value.strip() == value


def _ask(*fields):
    return dict(status="needs_observation", reason="missing_transfer_evidence", required=list(fields))


def _blocked(reason):
    return dict(status="blocked", reason=reason)


def _gate(view, field, expected=True):
    value = view.get(field)
    if value is None:
        return _ask(field)
    if type(value) is not type(expected) or value != expected:
        return _blocked(f"unconfirmed_{field}")


def _read(view, keys):
    """Return (positions, colors, stop). Reject duplicates and unknown occupants."""
    slots = view.get("slots")
    if not isinstance(slots, dict) or not set(keys) <= slots.keys():
        return None, None, _ask("slots")
    if set(keys) != slots.keys():
        return None, None, _blocked("unexpected_slots")
    positions, colors = {}, {}
    for slot, cup in slots.items():
        if cup is None:
            continue
        if (not isinstance(cup, dict) or cup.get("occluded", False) is not False
                or not _named(cup.get("id")) or cup.get("stable") is None):
            return None, None, _ask("slots")
        item, color = cup["id"], cup.get("color")
        if (item in colors or cup.get("kind") != "cup" or color not in ("blue", "white")
                or cup.get("stable") is not True):
            return None, None, _blocked("ambiguous_or_unstable_cup")
        positions[slot], colors[item] = item, color
    if len(colors) != 2 or set(colors.values()) != {"blue", "white"}:
        return None, None, _blocked("unexpected_table_inventory")
    return positions, colors, None


def _next(state, view, desk):
    """After any movement the newest confirmed occupancy replaces the old one."""
    if state["phase"] == "store":
        stop = _gate(view, "brown_unchanged_since", expected=state["brown_ref"])
        if stop:
            return stop
        if view.get("in_use") is True:
            return dict(status="waiting", reason="long_table_in_use", required=["in_use", "slots"])
        if view.get("in_use") is not False:
            return _ask("in_use")
        if state["stored"] == 2:
            stop = _gate(view, "signup_clear")
            if stop:
                return stop
            state["long_ref"] = view["call_id"]
            state["phase"] = "final"
            state["verified_subgoal_ids"].append("signup")
            return _ask("brown_table", "grasp_clear", "long_unchanged_since")
        src, dst = (("left", "store1"), ("right", "store2"))[state["stored"]]
        skill, gate = "store_cup", "storage_clear"
    else:
        slots = state["brown"]
        if "center" not in slots:
            order = [state["brown_colors"][slots[side]] for side in ("left", "right")]
            if order == state["reference_order"]:
                stop = _gate(view, "grasp_clear")
                if stop:
                    return stop
                if state["phase"] == "final":
                    stop = _gate(view, "long_unchanged_since", expected=state["long_ref"])
                    if stop:
                        return stop
                    state["verified_subgoal_ids"].append("both_tables")
                    return dict(status="effect_verified", reason="demo_and_signup_verified")
                state["brown_ref"] = view["call_id"]
                state["phase"] = "store"
                state["verified_subgoal_ids"].append("demo")
                return _ask("long_table", "in_use", "brown_unchanged_since")
        if state["phase"] == "final" or state["brown_moves"] >= len(_SWAP):
            return _blocked("demo_order_conflict")
        src, dst, gate = _SWAP[state["brown_moves"]]
        skill = "move_cup"

    stop = _gate(view, gate)
    if stop:
        return stop
    layout = state["long" if skill == "store_cup" else "brown"]
    return dict(status="candidate", reason=gate,
                action=dict(skill=skill, item_id=layout[src], destination_id=f"{desk}:{dst}"))


def _step(checkpoint, state, view, receipt):
    long, brown = checkpoint.get("long_id"), checkpoint.get("brown_id")
    if not _named(long) or not _named(brown) or long == brown:
        return _blocked("invalid_table_pair")
    if not state:
        state.update(phase="reference", verified_subgoal_ids=[], brown_moves=0, stored=0)
    phase = state["phase"]
    at_long = phase in ("reference", "store")
    desk = long if at_long else brown
    if view.get("desk_id") != desk or view.get("assistance") is not None:
        return _blocked("wrong_table_or_assistance")
    if view.get("perspective") != "demo_left_to_right":
        return _ask("perspective")
    if view.get("full_view") is not True or view.get("hands_clear") is not True:
        return _ask("full_view", "hands_clear")
    positions, colors, stop = _read(view, _SLOTS + _STORAGE if at_long else _SLOTS)
    if stop:
        return stop
    if long in colors or brown in colors:
        return _blocked("cup_and_table_identity_conflict")

    table = "long" if at_long else "brown"
    if table not in state:
        if set(positions) != {"left", "right"}:
            return _blocked("initial_slots_occupied")
        if at_long:
            state["reference_order"] = [colors[positions[side]] for side in ("left", "right")]
            state.update(long=positions, long_colors=colors, phase="arrange")
            state["verified_subgoal_ids"].append("reference")
            return _ask("brown_table", "slots")
        if colors.keys() & state["long_colors"].keys():
            return _blocked("cross_table_identity_conflict")
        state.update(brown=positions, brown_colors=colors)
    else:
        expected = state[table].copy()
        if receipt:
            src = next(k for k, item in expected.items() if item == receipt["item_id"])
            dst = receipt["destination_id"].rsplit(":", 1)[1]
            expected[dst] = expected.pop(src)
        if colors != state[table + "_colors"] or positions != expected:
            return _blocked("unverified_cup_transition")
        if receipt:
            state[table] = positions
            count = "stored" if at_long else "brown_moves"
            state[count] += 1
            state["verified_subgoal_ids"].append(f"{table}_{state[count]}")

    decision = _next(state, view, desk)
    if receipt:
        decision["consumed"] = True
    return decision


def review_transfer(checkpoint, events):
    return review_chain(checkpoint, events, _step)
