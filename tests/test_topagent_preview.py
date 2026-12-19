"""Offline preview contracts only. No external reports or robot dependencies."""
import pytest

from scene_memory.topagent_preview import compare_previews, shelf_preview
from scene_memory.topagent_skills import SHELF


@pytest.fixture
def sample():
    def action(call_id, **event):
        ids = dict(skill="shelve_bowl", step_id="s1", call_id=call_id)
        return dict(tool="shelve_bowl", args=dict(step_id="s1", layer=2), call_id=call_id,
                    status="ok", result=dict(**ids, data=dict(simulated=True, sent=False)),
                    io=[dict(**ids, **event, sent=False)])

    selection = dict(task=SHELF, step=40000)
    old = action("a", stage="selection_request", method="POST", path="/select", body=dict(selection))
    prefix = ["bash", "/opt/robot/skills/start.sh", SHELF]
    new = action("b", stage="vla_start_preview", **selection, argv=[*prefix, "40000"],
                 stop_argv=[*prefix, "stop"], operator_required=True, execution_authorized=False)
    ckpt = dict(**selection, run="sample", weights_present=True, config_present=True,
                state_dim=41, action_dim=76)
    entry = dict(configured=True, instruction_matches=True, documented_step=40000,
                 release_step=40000, simulation_tools=["shelve_bowl"])
    return dict(
        host=dict(replay=dict(mode="simulated_report_replay", selection_preview=selection,
                              sent=False, original_run="first")),
        legacy=dict(summary=dict(run_id="first", synthetic=True, profile="offline"), rows=[old]),
        g1vla=dict(run_id="second", rows=[new], mode="synthetic_report_inspection",
                   execution_authorized=False, physical_result_verified=False),
        field=dict(scope="files_only", service_checked=False, execution_authorized=False,
                   paths={"skills/start.sh": "a" * 64},
                   start_tasks=[SHELF], checkpoints=[ckpt]),
        skills=dict(catalog={SHELF: entry}))


def test_distinct_previews_are_not_an_actual_host_request(sample):
    result = compare_previews(**sample)
    assert result["same_selection"] and not result["same_transport"]
    assert result["legacy"]["call_id"] == "a" and result["g1vla"]["call_id"] == "b"
    assert not result["actual_host_request"] and not result["physical_result_verified"]
    assert not result["sent"] and not result["execution_authorized"]
    del sample["legacy"]
    assert compare_previews(**sample)["legacy"] == dict(run_id="first", checked="body_only")


@pytest.mark.parametrize("change", [
    dict(step=40000.0), dict(task="other"), dict(step=50000), dict(sent=True),
])
def test_strict_preview_body(sample, change):
    selection = dict(sample["host"]["replay"]["selection_preview"], **change)
    with pytest.raises(ValueError):
        shelf_preview(selection, sample["field"])


@pytest.mark.parametrize("change", [
    dict(weights_present=1), dict(config_present=False), dict(state_dim=40),
    dict(action_dim=76.0), dict(step=40000.0), dict(task="other"),
])
def test_missing_or_inconsistent_checkpoint(sample, change):
    sample["field"]["checkpoints"][0].update(change)
    with pytest.raises(ValueError, match="checkpoint"):
        compare_previews(**sample)


def test_two_matching_runs_or_unlisted_launcher(sample):
    field = sample["field"]
    field["checkpoints"].append(dict(field["checkpoints"][0], run="duplicate"))
    with pytest.raises(ValueError, match="ambiguous"):
        compare_previews(**sample)
    field["checkpoints"].pop()
    field["paths"].clear()
    with pytest.raises(ValueError, match="fingerprint"):
        compare_previews(**sample)


@pytest.mark.parametrize(("version", "change"), [
    ("legacy", dict(path="/other")), ("legacy", dict(method="GET")),
    ("legacy", dict(body=dict(task=SHELF, step=40000.0))),
    ("g1vla", dict(sent=0)), ("g1vla", dict(execution_authorized=True)),
    ("g1vla", dict(operator_required=False)), ("g1vla", dict(call_id="a")),
    ("g1vla", dict(argv=["bash", "/other/start.sh", SHELF, "40000"])),
    ("g1vla", dict(stop_argv=["bash", "/opt/robot/skills/start.sh",
                              SHELF, "stop", "extra"])),
])
def test_compare_full_events(sample, version, change):
    sample[version]["rows"][0]["io"][0].update(change)
    with pytest.raises(ValueError):
        compare_previews(**sample)
