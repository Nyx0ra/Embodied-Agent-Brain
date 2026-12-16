"""Conservative Chinese answers to the task 01 water-location question.

The owner supplies a trusted registry of canonical region IDs and aliases.
Only a whole utterance identifying one registered region may clear the pause.
An accepted answer is intent only. The next observation still has to establish
the selected region, bottle count, seating and clearances independently.
"""
import re
from unicodedata import normalize

from .action_evidence import _id
from .v6_exchange import PROTOCOL
from .v6_log import MISSING_WATER_REGION


_ANCHOR = ("task_id", "after_call", "frame_id")
_PREFIX = (r"(?:请|麻烦你|麻烦)? ?就? ?(?:"
           r"(?:(?:把|将)?(?:瓶装水|矿泉水|饮用水|水瓶|水))? ?(?:放|摆)(?:在|到)"
           r"|(?:摆水区域|放水区域|区域|位置)?(?:选|选用|定为|是|选择)|在|放|摆)? ?")
_ENDING = r" ?(?:吧|就行|即可)? ?[。.!]?"


def _normal(text):
    return normalize("NFKC", text).casefold()


def _resolve(text, regions):
    if not isinstance(regions, dict) or not regions:
        raise ValueError("invalid regions")
    matches = set()
    for region, aliases in regions.items():
        if not _id(region) or not isinstance(aliases, list):
            raise ValueError("invalid region entry")
        for alias in [region, *aliases]:
            if not _id(alias) or not alias.isprintable():
                raise ValueError("invalid alias")
            # Check every possible reading, including collisions between an
            # ID, an alias, and an alias with an optional prefix or suffix.
            if re.fullmatch(_PREFIX + re.escape(_normal(alias)) + _ENDING, text):
                matches.add(region)
    return matches


def clarify(port, message, regions):
    """Accept {run_id, task_id, after_call, frame_id, text} only at its original pause.

    regions is an owner-side mapping, e.g. {"zone-C": ["靠窗区", "窗边"]}.
    Non-accepted results leave the exchange untouched. On acceptance the
    caller owns checkpointing and next(), exactly as for a structured answer.
    """
    def result(status, reason, region=None):
        return dict(status=status, reason=reason, region=region)

    state = port.run.state
    terminal = state["terminal"] or {}
    if (port.run.task != "01" or terminal.get("kind") != "paused"
            or terminal.get("reason") != MISSING_WATER_REGION or state["pending"] or state["effect"]):
        return result("conflict", "not_water_pause")
    if (not isinstance(message, dict) or set(message) != {*_ANCHOR, "run_id", "text"}
            or message["run_id"] != port.run_id
            or any(message[k] != state[k] or not _id(message[k])
                   for k in _ANCHOR if k != "after_call")
            or message["after_call"] != state["after_call"]):
        return result("conflict", "wrong_pause_binding")
    raw = message["text"]
    if not isinstance(raw, str) or not raw.strip() or not raw.isprintable():
        return result("unknown", "missing_or_invalid_answer")
    text = _normal(raw).strip()
    if re.search(r"不|别|勿|禁止|取消|未定|没有|暂缓|停下", text):
        return result("unknown", "negative_or_cancelled")
    if re.search(r"或|还是|都行|随便|任选|也许|可能|[?、/]", text):
        return result("unknown", "indeterminate_answer")
    try:
        matches = _resolve(text, regions)
    except ValueError:
        return result("conflict", "invalid_region_registry")
    if len(matches) != 1:
        return result("unknown", "ambiguous_region" if matches else "no_exact_region")
    region = matches.pop()
    reply = dict(kind="clarify_water", region=region, **{k: message[k] for k in _ANCHOR})
    try:
        port.accept(dict(protocol=PROTOCOL, run_id=message["run_id"], reply=reply))
    except ValueError:
        return result("conflict", "invalid_pause_evidence_or_budget")
    return result("accepted", "fresh_observation_required", region)
