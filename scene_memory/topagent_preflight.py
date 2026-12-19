"""Read-only role discovery and freshness checks for TopAgent sessions."""
from copy import deepcopy


def before_action(session, step_id):
    """Advise the caller before invoking an action, never edit the host plan."""
    view = session.view()
    steps = {s["id"]: s for s in session.state["steps"] or ()}
    step = steps[step_id]
    calls = session.state["calls"]

    def report(reason, **fields):
        return dict(step_id=step_id, decision=reason, execution_authorized=False, **fields)

    if step["role"] != "action":
        return report("not_action")
    if step["state"] == "verified":
        return report("already_verified")
    if view["awaiting_verification"] or view["pending"]:
        return report("resolve_pending", call_id=step.get("call_id"), pending=view["pending"],
                      verify=view["awaiting_verification"])
    if step["state"] == "failed" and step.get("not_sent") is True:
        return report("replan_unsent", call_id=step["call_id"])
    if step.get("call_id"):
        return report("resolve_pending", call_id=step["call_id"])
    if view["status"] != "ready" or step_id not in view["eligible"]:
        return report("blocked")
    obs = next((o for o in reversed(session.state["observations"])
                if o["subject"] == "world" or "objects" in o["data"]), None)
    if not obs or obs["scene_version"] != view["scene_version"]:
        return report("observe")
    # Only settled bind_object results count. Previews, user text and selected
    # IDs from another observation cannot keep a binding alive.
    refresh, accepted = {}, {}
    for role, oid in step["args"].items():
        if not role.endswith("_id"):
            continue
        if oid in view["issuer_exclusions"]:
            return report("excluded")
        found = None
        invalidated = set()
        for event in reversed(session.audit):
            if event["event"] not in {"tool_result", "clarification_result", "call_settled"}:
                continue
            call = calls.get(event.get("call_id"))
            if not call or call["skill"] != "bind_object":
                continue
            if event["event"] == "call_settled":
                # Native prebind runs inside preflight, outside the model's tool turn.
                if (call.get("host") != "prebind" or event.get("status") != "ok"
                        or call.get("status") != "ok" or call.get("bound") != oid
                        or call.get("bound_observation") != obs["observation_id"]
                        or call["seq"] <= obs["seq"] or call["settled_seq"] <= call["seq"]):
                    continue
                found = (call, dict(observation_id=call["bound_observation"]))
                break
            data = event["result"].get("data", {})
            label = call["args"]["target_label"]
            if call["status"] != "ok" or data.get("status") != "ready":
                invalidated.add(label)
                continue
            if data.get("selected_object_id") == oid and data.get("needs_followup") is False:
                found = (call, data)
                break
        if not found:
            return report("inspect_roles", role=role)
        call, data = found
        item = obs["data"]["objects"].get(oid)
        label = call["args"]["target_label"]
        if (data["observation_id"] != obs["observation_id"] or label in invalidated
                or call["scene_version"] != view["scene_version"] or not item
                or item.get("noun", item.get("label")) != label or item.get("id", oid) != oid):
            refresh[role] = deepcopy(call["args"])
        else:
            accepted[role] = call["call_id"]
    if not refresh and not accepted:
        return report("inspect_roles")
    return report("rebind" if refresh else "bindings_current", refresh=refresh,
                  observation_id=obs["observation_id"], binding_calls=accepted)


def role_queries(row):
    """Extract checkable object constraints. Leave spatial and effect checks to the task."""
    skill, target, params = row["skill"], row["target"], row["parameters"]
    roles = {}

    def add(role, noun, **attrs):
        roles[role] = dict(target_label=noun, attributes=attrs)

    if skill == "place_seat":
        add("seat", "chair", pushable=True)
        add("landmark", "sofa", color="white")
    elif skill == "place_water":
        add("water", "water bottle")
    elif skill in {"move_slot", "store_old_cup"}:
        table, color = target.split(".")
        add("table", "table", **({"color": "brown"} if table == "brown" else {"station": table}))
        add("cup", "cup", color=color)
    elif skill in {"put_bowl", "close_drawer"}:
        add("drawer", "drawer")
        if skill == "put_bowl":
            add("bowl", "bowl")
    elif skill == "discard_white_carton":
        add("carton", "carton", color="white", discardable=True)
        add("bin", "trash bin", side="right", foot_pedal=True)
    elif skill == "move_box" and target == "empty_box" and params == {"destination": "mat"}:
        add("box", "box", has_items=False)
        add("mat", "mat", free=True)
    elif skill == "retrieve_cup":
        add("cup", "cup", color=target, station=params["source"])
    elif skill in {"tilt_empty", "stage_blue"}:
        add("cup", "cup", color=target)
        add("protected", "cup", color=params["protected"])
        if skill == "tilt_empty":
            add("bowl", "bowl")
        else:
            add("table", "table", color="brown")
    elif skill == "shelve_bowl" and params == {"layer": 2}:
        add("bowl", "bowl")
        add("rack", "rack")
    else:
        raise ValueError("Unsupported role contract")
    return roles


def inspect_step(call, row):
    """One non-dispatching pass over a step, scoped to a single inventory."""
    if row["execution_authorized"] is not False:
        raise ValueError("Expected a read-only preview")
    roles = role_queries(row)
    results = {}
    for name, args in roles.items():
        if name == "cup" and row["skill"] in {"move_slot", "store_old_cup"}:
            table = results["table"]
            if table["status"] != "ready":
                continue  # never pool cups from two tables
            args["attributes"]["on"], = table["candidate_ids"]
        data = call("inspect_binding", args)
        if (data["execution_authorized"] is not False or data["selected_object_id"] is not None
                or data["query"] != args):
            raise ValueError("Unexpected discovery result")
        results[name] = data
    keys = {(r["source_id"], r["observation_id"], r["scene_version"], r["evidence_ref"])
            for r in results.values()}
    if len(keys) != 1:
        raise ValueError("Mixed observations; inspect all roles again")
    waiting = {name: result["followup"] for name, result in results.items()
               if result["needs_followup"] or result["status"] != "ready"}
    return dict(call_id=row["call_id"], run_id=row["run_id"], skill=row["skill"],
                decision="defer_step" if waiting else "check_task_conditions",
                roles=results, followup=waiting, execution_authorized=False)
