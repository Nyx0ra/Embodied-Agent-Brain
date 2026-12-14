"""Synthetic, prefix-readable inputs and separate hand-authored 619 checks."""
from copy import deepcopy
from itertools import chain
from uuid import NAMESPACE_OID, uuid5

from scripts.fixture_619_objects import examples
from scripts.fixture_619_effects import cup_attempt, desk_attempt
from scripts.replay_619_task_facts import chain_cases, effect_cases


# These are proposals, including the one superseded by a human opening the
# drawer. Neither the receipt stream nor reviewer output is used as the oracle.
_CHAIRS = [("push_chair", f"chair-{i}", slot) for i, slot in enumerate(("inner", "middle", "outer"))]
_DRINKS = [("place_drink", f"drink-{i}", f"edge-{i+1}") for i in range(3)]
_SWAP = [("move_cup", "B1", "B:center"), ("move_cup", "B2", "B:left"), ("move_cup", "B1", "B:right")]
_STORE = [("store_cup", "L1", "L:store1"), ("store_cup", "L2", "L:store2")]
_OPEN = [("open_drawer", "drawer-1", "cabinet-1")]
_CLEAN = [("store_bowl", "bowl-1", "drawer-1"), ("close_drawer", "drawer-1", "cabinet-1"),
          ("discard_carton", "carton-1", "bin-1"), ("move_box", "box-1", "mat-1")]
_PLACE = [("place", "cup-1", "zone-1")]
_BLUE = [("retrieve", "cup-1", "desk-1"), ("pour", "cup-1", "bowl-1")]
_WHITE = [("retrieve", "cup-2", "desk-1"), ("pour", "cup-2", "bowl-1")]
_DONE = "effect_verified"
_CHECKS = {
    "normal": (_DONE, _CHAIRS + _DRINKS),
    "one_ready": (_DONE, _CHAIRS[1:] + _DRINKS),
    "water_first": (_DONE, _CHAIRS[:2] + _DRINKS + _CHAIRS[2:]),
    "substitute": (_DONE, _CHAIRS + _DRINKS),
    "entry_blocked": ("blocked", _CHAIRS + _DRINKS),
    "same_order": (_DONE, _STORE),
    "reversed_order": (_DONE, _SWAP + _STORE),
    "wait_and_resume": (_DONE, _STORE),
    "bypass_blocked": ("blocked", _SWAP[:1]),
    "drawer_open": (_DONE, _CLEAN),
    "robot_open": (_DONE, _OPEN + _CLEAN),
    "manual_open": (_DONE, _OPEN + _CLEAN),
    "box_not_empty": ("blocked", _CLEAN[:3]),
    "retrieved_blue": (_DONE, _BLUE),
    "retrieved_white": (_DONE, _WHITE),
    "manual_blue": (_DONE, _BLUE[1:]),
    "manual_white": (_DONE, _WHITE[1:]),
    "identity_changed": ("blocked", _BLUE[:1]),
    "wrong_cup_tilted": ("blocked", _BLUE[1:]),
    "bowl_centered_later": (_DONE, _BLUE),
    "placed": (_DONE, _PLACE),
    "white_moved": ("blocked", _PLACE),
    "remeasured": (_DONE, _PLACE),
    "unresolved": ("paused", _PLACE),
    "endpoints_only": ("needs_observation", _PLACE),
    "departure_occluded": ("needs_clarification", []),
    "long_desk_report": ("report_location", []),
    "cable_present": ("blocked", []),
    "views_exhausted": ("paused", []),
    "chair_timeout": ("paused", _CHAIRS[:2]),
    "swap_timeout": ("paused", _SWAP[:2]),
    "carton_timeout": ("paused", _CLEAN[:3]),
    "pour_timeout": ("paused", _BLUE),
    "place_timeout": ("paused", _PLACE),
}

# The injected timeout is followed by one plausible late view and no retries.
_TIMEOUTS = {
    "normal": ("chair_timeout", "action", 2),
    "reversed_order": ("swap_timeout", "action", 2),
    "drawer_open": ("carton_timeout", "action", 3),
    "retrieved_blue": ("pour_timeout", "pour", 1),
    "placed": ("place_timeout", "place", 1),
}


def _extra_cases():
    cp, rows, _ = cup_attempt(manual=True)
    cp.update(visible_cups=[], cup_area_visibility="occluded")
    yield "cup", "departure_occluded", (cp, rows, [])
    cp, (long, small), _ = cup_attempt()
    long["observed"] = small["observed"]
    yield "cup", "long_desk_report", (cp, [long], [])
    cp, _, _ = desk_attempt()
    _, (_, cable, partial) = examples(cp["instruction"])
    yield "desk", "cable_present", (cp, [cable], [])
    again = dict(partial, call_id="o2", seq=6, frame_ref="fixture:frame-6")
    yield "desk", "views_exhausted", (cp, [partial, again], [])


def _inputs():
    for kind, name, (cp, observations, events) in chain(chain_cases(), effect_cases(), _extra_cases()):
        rows = observations + events
        yield name, kind, cp, rows
        if name in _TIMEOUTS:
            alternate, event, ordinal = _TIMEOUTS[name]
            index = [i for i, r in enumerate(rows) if r.get("event") == event][ordinal - 1]
            late = deepcopy(rows[:index + 2])
            late[index].update(status="timeout", stopped=None, receiver_accepted=None, control_released=None)
            yield alternate, kind, cp, late


def partner_cases():
    """Yield (answer key name, kind, checkpoint, ordered inputs, answer key)."""
    for index, (name, kind, original, history) in enumerate(_inputs()):
        cp, rows = deepcopy((original, history))
        session = str(uuid5(NAMESPACE_OID, f"619-offline-{index}"))
        cp["session_id"] = session
        cp.get("facts", {}).pop("reason", None)
        for row in rows:
            row.pop("reason", None)
            row.update(session_id=session, synthetic=True, real_dispatch_authorized=False)
            if kind in ("cup", "desk") and "frame_ref" in row:
                row["frame_ref"] = f"fixture:frame-{row['seq']}"
            if "tilt_frame_ref" in row:
                row["tilt_frame_ref"] = f"fixture:frame-{row['tilt_seq']}"
            for item in row.get("observed", []):
                if item["id"] == "another-blue":
                    item["id"] = "cup-3"
        status, proposals = _CHECKS[name]
        expected = dict(status=status, skills=[p[0] for p in proposals], item_ids=[p[1] for p in proposals],
                        destination_ids=[p[2] for p in proposals])
        yield name, kind, cp, rows, expected
