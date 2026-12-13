"""Read-only evidence requests for the native table-search progress view."""


_RECHECK = {
    "navigation": "verify_arrival",
    "superseded": "verify_arrival",
    "stop": "verify_stop",
    "camera": "request_fresh_frame",
    "frame_replay": "request_fresh_frame",
    "table_identity": "verify_table",
    "ambiguous": "clarify_target",
    "quality": "request_clear_view",
    "insufficient_context": "request_wider_view",
    "partial": "request_full_coverage",
    "no_detection": "request_full_coverage",
    "unverified": "request_review",
}


def _advice(action, reason, table_id=None):
    return {"action": action, "table_id": table_id, "reason": reason}


def observation_advice(progress: dict) -> dict:
    """Suggest evidence to seek. Only the host can reserve a visit or move.

    Resolve a recoverable gap at the current station first. Otherwise prefer
    a fresh candidate over repeating a failed approach. Preserve input order
    for ties without treating graph IDs as distances or reachability.
    """
    state = progress["search_status"]
    candidates = progress["candidates"]
    if progress["pending"] or state == "awaiting_evidence":
        return _advice("await_evidence", "visit_pending")
    current = progress["station_still_current"] is True
    if state == "found_at_visit":
        seen = next(c for c in candidates if c["verdict"] == "present")
        return _advice("report_sighting", "present" if current else "historical_sighting", seen["table_id"])
    if progress["grounding"] in ("unsupported", "ambiguous"):
        return _advice("clarify_target", progress["grounding_reason"])
    if not candidates:
        return _advice("request_scene", "no_table_candidate")
    remaining = [c for c in candidates if c["verdict"] in ("unknown", "uncertain")]
    if not remaining:
        return _advice("unresolved", "candidate_tables_checked")
    budget = progress["visits_remaining"]
    if type(budget) is not int or budget <= 0:
        return _advice("unresolved", "budget_exhausted")

    eligible = [c for c in remaining if c["can_review"] is True and c["station_configured"] is True
                and type(c["visits"]) is int and c["visits"] in (0, 1)]
    if not eligible:
        if any(c["station_configured"] is False for c in remaining):
            return _advice("request_station", "missing_station")
        if all(c["visits"] >= 2 for c in remaining):
            return _advice("unresolved", "rechecks_exhausted")
        return _advice("unresolved", "review_unavailable")
    if state != "observation_required":
        return _advice("unresolved", "review_unavailable")

    latest_id = (progress["latest_review"] or {}).get("table_object_id")
    nearby = next((c for c in eligible if current and c["table_id"] == latest_id
                   and c.get("last_reason_code") not in ("navigation", "superseded", "stop")), None)
    chosen = nearby or min(eligible, key=lambda c: c["visits"])
    key = chosen["table_id"]
    if not chosen["visits"]:
        return _advice("observe_table", "another_table" if latest_id is not None else "unvisited", key)
    if not current or key != latest_id:
        return _advice("verify_arrival", "superseded", key)
    code = chosen.get("last_reason_code")
    if code not in _RECHECK:
        code = "unverified"
    return _advice(_RECHECK[code], code, key)
