"""Compare offline TopAgent resolutions with the 619 training and release catalogs."""
from hashlib import sha256
import json
import os
from pathlib import Path

from .v6_log import _require, digest


# Only the five task identifiers and integer steps reviewed for this host
# may replace the examples. Do not copy the private catalog into the repo.
_PINS = {
    "pack": ("2ab8eb4fba052c5ee2dcf81f7972ca2ffcec4236b3be46e5c0a0a502b7be4327", 40000),
    "box": ("2dd4f489d0e4cb21d78ed316732511b5505202e17ab849120bf73e0bb9715e8d", 40000),
    "shelf": ("cc1d29da693ae87a172ab27d6ae8c927a88894c622a12b7b606720a3d138117f", 40000),
    "discard": ("35903b6281cc65b308f8912bea3abf17d0c082cf477581c3914f21abcee65ec0", 50000),
    "chair": ("fad5e6b3645d9ec74a29a7f3d9adef94158275ed69f3e61da990398fb17c5b8d", 40000),
}


def _tasks(catalog):
    if catalog is None:
        return {alias: "example_" + alias for alias in _PINS}
    _require(isinstance(catalog, dict), "Expected a 619 release object")
    by_digest = {sha256(name.encode()).hexdigest(): name for name in catalog}
    tasks = {}
    for alias, (expected, step) in _PINS.items():
        name = by_digest.get(expected)
        row = catalog.get(name)
        _require(isinstance(row, dict) and type(row.get("release_step")) is int
                 and row["release_step"] == step, "Unmatched 619 release task or checkpoint: " + alias)
        tasks[alias] = name
    return tasks


_path = os.getenv("BRAIN_619_RELEASE")
TASKS = _tasks(json.loads(Path(_path).read_text(encoding="utf-8")) if _path else None)
SOURCE = "pinned host catalog" if _path else "example catalog"
SHELF = TASKS["shelf"]
BOX = TASKS["box"]
DOCUMENTED = {TASKS[key]: step for key, (_, step) in _PINS.items()}
# This sixth example has no corresponding release in the paired host.
DOCUMENTED["example_cup"] = 40000


def compare_catalog(config, whole_body, shelf_instruction):
    """Keep simulated tool availability separate from a G1 release declaration."""
    rows = {}
    for task, step in DOCUMENTED.items():
        release = config.get(task, {})
        tools = [name for name, (target, n, *_) in whole_body.items()
                 if task == target and type(n) is int and n == step]
        actual = release.get("release_step")
        rows[task] = dict(documented_step=step, release_step=actual, simulation_tools=tools,
                          configured=type(actual) is int and actual == step)
    rows[SHELF]["instruction_matches"] = config.get(SHELF, {}).get("instruction") == shelf_instruction
    return rows


def assess(packet, review, binding, catalog):
    """Intersect the existing V6 review with TopAgent's exact resolution. No I/O."""
    req = packet["request"]
    _require(review["preview_sha256"] == digest(packet) and req["execution_authorized"] is False,
             "expected the reviewed offline preview")
    row = dict(review, selection=None, target=req["target"], parameters=req["parameters"],
               subgoal_id=req["subgoal_id"], host_binding=binding, status="unbound",
               execution_authorized=False, physical_result_verified=False)
    if binding is None:
        if review["selection"] is not None:
            row["reason"] = "TopAgent 未绑定该动作及参数"
        return row
    keys = ("skill", "subgoal_id", "target", "parameters")
    _require(all(digest(binding[k]) == digest(req[k]) for k in keys), "different host binding")
    task, step = binding["task"], binding["step"]
    entry = catalog.get(task)
    if (not entry or not entry["configured"] or type(step) is not int
            or step != entry["documented_step"] or not entry.get("instruction_matches", True)):
        return dict(row, status="catalog_mismatch", reason="宿主、文档与发布配置的任务、指令或步数未对齐")
    if task == BOX or "policy_reuse" in binding:
        return dict(row, status="reuse_only", reason="训练为带物箱落地，空箱与指定地垫仍需独立验证"
                    if task == BOX else "宿主标记试复用")
    if task == SHELF and review["selection"] == dict(task=task, step=step):
        return dict(row, status="selection_preview", selection=review["selection"])
    return dict(row, status="unreviewed", reason="当前动作没有通过独立选模核对")
