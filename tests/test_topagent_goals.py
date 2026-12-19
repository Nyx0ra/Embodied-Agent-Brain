from copy import deepcopy

import pytest

from scene_memory.topagent_goals import review_goals
from scene_memory.topagent_skills import BOX, DOCUMENTED, SHELF, compare_catalog


def preview(key, skill, target, **parameters):
    task, goal = key.split(".")
    return dict(task_number=task, subgoal_id=goal, call_id=key, skill=skill,
                target=target, parameters=parameters, execution_authorized=False)


def packet(*rows):
    config = {task: dict(release_step=step, instruction="fixture") for task, step in DOCUMENTED.items()}
    return dict(rows=rows, catalog=compare_catalog(config, {}, "fixture"))


def test_read_archived_facts_without_injecting_them_into_live_integration(monkeypatch):
    integration = pytest.importorskip("agent_v1.integration")
    if not hasattr(integration.AgentSession, "_preflight"):
        pytest.skip("v1.2.5 rejects archived integration observations")
    from scripts.check_619_topagent import archive_reader

    monkeypatch.setattr(integration, "start", lambda *a, **kw: pytest.fail("live session on archived input"))
    source = dict(source_id="fixture", source_kind="archived_rgb", evidence_ref="fixture",
                  objects={"r": dict(noun="rack")})
    read = archive_reader([source])
    read("observe", {})
    candidate = read("inspect_binding", dict(target_label="rack", attributes={}))
    assert candidate["scope"] == "component_only" and candidate["archived"] is True
    assert not candidate["execution_authorized"] and candidate["selected_object_id"] is None
    with pytest.raises(ValueError, match="read-only"):
        read("shelve_bowl", {})


def test_slot_adjustment_is_local_to_selected_call():
    left = preview("02.layout", "move_slot", "brown.white", src=0, dst=1)
    right = dict(preview("02.layout", "move_slot", "brown.blue", src=2, dst=0), call_id="other")
    override = {"02.layout": {"by_call": {"other": {"parameters": {"dst": 3}}}}}
    data = packet(left, right)
    original = deepcopy(override)
    rows = review_goals(data, overrides=override)["rows"]
    assert [r["parameters"]["dst"] for r in rows] == [1, 3]
    assert override == original and right["parameters"]["dst"] == 0
    with pytest.raises(ValueError):
        review_goals(packet(left), overrides=override)


def test_comparison_separates_inventory_counts_from_task_rewrites():
    from scripts.review_619_observation import compare_goals
    data = packet(preview("01.water", "place_water", "water", region="zone-C"))
    result = dict(mode="archive", sources={
        "F1": dict(inventory=dict(objects={"one": dict(noun="cup")})),
        "F2": dict(inventory=dict(objects={"two": dict(noun="bowl")}))})
    goal = dict(nouns=["cup", "bowl"], count=2, destination="test_area")
    check = compare_goals(result, data, whole_body={}, overrides={"01.water": {"group": goal}})
    row, = check["rows"]
    assert [g["shortfall"] for g in row["capacity_by_frame"].values()] == [1, 1]
    assert not check["sent"] and data["rows"][0]["parameters"]["region"] == "zone-C"


def test_candidates_preserve_nonexecution_and_refuse_substitutions():
    data = packet(
        preview("01.seats", "place_seat", "available_chair", facing="screen", region="in_front_of_white_sofa"),
        preview("02.layout", "move_slot", "brown.white", src=0, dst=1),
        preview("03.discard", "discard_white_carton", "white_carton"),
        preview("04.demo", "tilt_empty", "blue", protected="white"),
        preview("05.shelf", "shelve_bowl", "bowl", layer=2),
        preview("05.box", "move_box", "empty_box", destination="mat"))
    original = deepcopy(data)
    report = review_goals(data)
    assert report["counts"] == dict(whole_body_candidate=2, external_skill_required=2, incompatible=2)
    assert report["sent"] is report["physical_result_verified"] is False
    assert all(r["execution_authorized"] is False for r in report["rows"])
    assert report["rows"][1]["queries"]["cup"]["attributes"] == dict(color="white")
    assert report["rows"][2]["tool"] == "discard_right"
    assert report["rows"][3]["queries"]["protected"]["attributes"] == dict(color="white")
    changes = {"03.discard": {"tool": "turn_discard_cup"},
               "02.layout": {"tool": "pack_bowl_cup"},
               "05.box": {"target": "loaded_box", "parameters": {"destination": "floor"}},
               "01.seats": {"parameters": {"facing": None, "region": "table"}}}
    rows = review_goals(data, overrides=changes)["rows"]
    assert rows[0]["status"] == rows[5]["status"] == "whole_body_candidate"
    assert rows[1]["status"] == rows[2]["status"] == "incompatible"
    assert rows[5]["queries"]["box"]["attributes"] == dict(has_items=True, open_end=True)
    assert data == original


@pytest.mark.parametrize("target,destination", [
    ("empty_box", "floor"), ("loaded_box", "mat"), ("unknown", "floor")])
def test_either_box_mismatch_blocks(target, destination):
    data = packet(preview("03.box", "move_box", target, destination=destination))
    assert review_goals(data)["rows"][0]["status"] == "incompatible"


@pytest.mark.parametrize("layer", [True, 2.0, 3, None])
def test_layer_contract_is_exact(layer):
    data = packet(preview("05.shelf", "shelve_bowl", "bowl", layer=layer))
    assert review_goals(data)["rows"][0]["status"] == "incompatible"


def test_host_and_release_checked_separately():
    data = packet(preview("05.shelf", "shelve_bowl", "bowl", layer=2))
    for host in ({}, {"shelve_bowl": (BOX, 40000)}, {"shelve_bowl": (SHELF, 40000.0)}):
        assert review_goals(data, whole_body=host)["rows"][0]["status"] == "catalog_mismatch"
    host = {"shelve_bowl": (SHELF, 40000)}
    assert review_goals(data, whole_body=host)["rows"][0]["status"] == "whole_body_candidate"
    del data["catalog"][SHELF]["instruction_matches"]
    assert review_goals(data, whole_body=host)["rows"][0]["status"] == "catalog_mismatch"


def test_change_item_group_without_mutating_old_requests_or_counting_inside_items():
    data = packet(*(dict(preview("01.water", "place_water", "bottled_water", region="zone-C"),
                         call_id=str(n)) for n in range(3)))
    view = dict(objects={"a": dict(noun="water bottle"), "b": dict(noun="cup", inside="box"),
                         "c": dict(noun="bowl")})
    baseline = review_goals(data, source=view)["rows"][0]
    assert baseline["capacity"]["shortfall"] == 2
    goal = dict(nouns=["bowl", "cup"], count=2, destination="center")
    change = {"01.water": {"group": goal}}
    new = review_goals(data, overrides=change, source=view)["rows"][0]
    assert new["capacity"]["candidate_ids"] == ["c"] and new["capacity"]["shortfall"] == 1
    assert new["group"] == goal and new["status"] == "external_skill_required"
    assert review_goals(data)["rows"][0]["capacity"] is None
    assert review_goals(data, source=view)["rows"][0] == baseline


@pytest.mark.parametrize("override", [
    {"04.misspelled": {}}, {"04.demo": {"target": "white"}},
    {"04.demo": {"execution_authorized": True}}, {"04.demo": {"group": {}}}])
def test_refuse_invalid_changes(override):
    data = packet(preview("04.demo", "tilt_empty", "blue", protected="white"))
    with pytest.raises(ValueError):
        review_goals(data, overrides=override)


def test_borrowed_cup_change_is_shared_by_retrieval_and_tilt():
    data = packet(preview("04.retrieve", "retrieve_cup", "blue", source="small"),
                  preview("04.demo", "tilt_empty", "blue", protected="white"))
    change = {"04.demo": dict(target="white", parameters=dict(protected="blue"))}
    with pytest.raises(ValueError, match="Retrieved"):
        review_goals(data, overrides=change)
    change["04.retrieve"] = dict(target="white")
    rows = review_goals(data, overrides=change)["rows"]
    assert all(r["queries"]["cup"]["attributes"]["color"] == "white" for r in rows)


def test_cannot_count_an_exported_call_twice():
    row = preview("01.water", "place_water", "bottled_water", region="zone-C")
    with pytest.raises(ValueError, match="distinct historical calls"):
        review_goals(packet(row, row))


def test_unsupported_changes_never_keep_old_queries():
    row = preview("03.drawer", "put_bowl", "bowl")
    with pytest.raises(ValueError, match="drawer"):
        review_goals(packet(row), overrides={"03.drawer": {"target": "plate"}})
    row = preview("04.retrieve", "retrieve_cup", "blue", source="small")
    with pytest.raises(ValueError, match="parameters"):
        review_goals(packet(row), overrides={"04.retrieve": {"parameters": {"distance": 2}}})


def test_saved_cup_queries_are_scoped_to_table_and_protected_cup():
    pytest.importorskip("agent_v1.integration")
    from scripts.review_619_observation import compare_goals
    rows = [preview("02.layout", "move_slot", "brown.white", src=0, dst=1),
            preview("04.demo", "tilt_empty", "blue", protected="white")]
    data = packet(*(dict(r, run_id="original") for r in rows))
    items = dict(table=dict(noun="table", color="brown"), bowl=dict(noun="bowl"),
                 w=dict(noun="cup", color="white", on="table"), b=dict(noun="cup", color="blue"))
    source = dict(source_id="fixture", source_kind="archived_rgb", objects=items, evidence_ref="fixture")
    result = dict(mode="saved_observation", inventory=source)
    def checks():
        report = compare_goals(result, data, whole_body={})
        return [row["cup_checks_by_frame"]["current"] for row in report["rows"]]
    layout, tilt = checks()
    assert layout["roles"]["cup"]["query"]["attributes"]["on"] == "table"
    assert tilt["roles"]["protected"]["candidate_ids"] == ["w"]
    assert layout["decision"] == tilt["decision"] == "check_task_conditions"
    items["w"]["placement_status"] = "conflict"
    layout, tilt = checks()
    assert layout["decision"] == tilt["decision"] == "defer_step"
    assert tilt["followup"]["protected"] == "recheck_placement"
