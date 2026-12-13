"""Read-only inspection of the frozen U224 example; never runs a task."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import sys

from scene_memory import SceneMemory
from scene_memory.planner_bridge import PlannerRequest
from scene_memory.task_lifecycle import TaskRun, continuation_context
from scene_memory.task_requirements import TaskRequirements, parse_required_plan

ROOT = Path(__file__).resolve().parents[1]
BASE = 'artifacts/auto_memory_replay_u224/module_a/outputs/'
PIN = 'artifacts/auto_memory_replay_u224/root/final_pins.json'
PIN_SHA = 'd61e6fb6be25f1b0e088dd99fc45ca9bf40d48f418f7ebf63ad5bb6913bfc647'


def inspect_replay(project_root=ROOT, target_id=None):
    """Return verified saved evidence and a query, with no transitions or writes."""
    root = Path(project_root).resolve()
    raw = (root / PIN).read_bytes()
    if sha256(raw).hexdigest() != PIN_SHA:
        raise ValueError('frozen manifest fingerprint mismatch')
    pins = {x['path']: x for x in json.loads(raw)['files']}

    def verified(relative, source_ref=None):
        path = (root / relative).resolve()
        pin = pins.get(relative)
        if source_ref is not None:
            # External source bytes are bound by the already-pinned snapshot,
            # not necessarily duplicated in the consumer's artifact manifest.
            pin = {'bytes': source_ref['byte_size'], 'sha256': source_ref['sha256']}
        if pin is None or not path.is_relative_to(root):
            raise ValueError('file outside frozen inspection scope')
        data = path.read_bytes()
        if len(data) != pin['bytes'] or sha256(data).hexdigest() != pin['sha256']:
            raise ValueError('fingerprint mismatch: ' + relative)
        return data

    snapshot = json.loads(verified(BASE + 'automatic_snapshot.json'))
    memory = SceneMemory.from_fused_snapshot(snapshot, relations=[], facts=[])
    refs = snapshot['coordinate_source_refs'] + snapshot['input_lineage_refs'] + [snapshot['fused_points_ref']]
    refs += [o['source_npz'] for o in snapshot['observations']]
    for ref in refs:
        data = verified(ref['path'], ref)
        if len(data) != ref['byte_size'] or sha256(data).hexdigest() != ref['sha256']:
            raise ValueError('source declaration fingerprint mismatch')

    verified(BASE + 'replay.sqlite3')
    uri = (root / BASE / 'replay.sqlite3').as_uri() + '?mode=ro&immutable=1'
    with sqlite3.connect(uri, uri=True) as connection:
        rows = connection.execute('SELECT revision,payload FROM task_runs').fetchall()
    if len(rows) != 1:
        raise ValueError('expected the single saved U224 task')
    revision, raw_payload = rows[0]
    payload = json.loads(raw_payload)
    if payload['schema_version'] != 'required-task-run-store.v1':
        raise ValueError('unexpected saved task envelope')
    run_data = dict(payload['run'])
    for field in ('available_skills', 'journal'):
        run_data[field] = tuple(run_data[field])
    run = TaskRun(**run_data)
    requirement_data = dict(payload['requirements'])
    requirement_data['required_skills'] = tuple(requirement_data['required_skills'])
    requirements = TaskRequirements(**requirement_data)
    parse_required_plan(PlannerRequest(run.instruction, run.context_json, run.available_skills),
                        run.raw_plan, requirements)
    state = continuation_context(run)
    if state != json.loads(verified(BASE + 'task_final.json')):
        raise ValueError('saved task summary and store disagree')
    original_requirements = json.loads(verified(BASE + 'requirements.json'))
    if original_requirements != json.loads(json.dumps(asdict(requirements))):
        raise ValueError('saved requirements and store disagree')
    original_query = memory.query_context({'target_id': requirements.selected_object_id},
                                          memory.snapshot.region_id, 1_000_000)
    if json.loads(original_query.context_json()) != json.loads(run.context_json):
        raise ValueError('saved task belongs to a different snapshot or target')

    task = {'target_id': target_id} if target_id is not None else {'target_label': 'unknown'}
    query = memory.query_context(task, memory.snapshot.region_id, 1_000_000)
    if target_id is not None and target_id not in memory.objects:
        raise ValueError('unknown program track ID: ' + str(target_id))
    ids = [target_id] if target_id is not None else sorted(memory.objects)
    objects = []
    for object_id in ids:
        detail = asdict(memory.describe(object_id))
        detail['candidate_rows'] = [r for r in snapshot['candidate_rows'] if r['object_id'] == object_id]
        objects.append(detail)
    return {
        'source': {'kind': snapshot['source_kind'], 'frames': [o['frame_index'] for o in snapshot['observations']],
                   'native_candidates': snapshot['candidate_count'], 'program_tracks': snapshot['program_track_count'],
                   'geometry_ready': snapshot['geometry_ready'], 'offline_replay_only': True},
        'selection': {'target_id': target_id, 'status': query.status,
                      'task_for_selected_id': target_id == requirements.selected_object_id},
        'objects': objects,
        'saved_task': {'task_id': run.task_id, 'target_id': requirements.selected_object_id,
                       'revision': revision, 'status': run.status, 'plan_source': 'static_manual_plan',
                       'feedback_sources': state['feedback_sources'], 'steps': state['step_states'],
                       'physical_completion_verified': state['physical_completion_verified']},
    }


def render_summary(data):
    source, selection, task = data['source'], data['selection'], data['saved_task']
    lines = ['U224 冻结结果只读检查（不运行任务）',
             f"真实自动来源：{source['program_tracks']} 程序轨迹 / {source['native_candidates']} 候选 / 帧 {source['frames']}",
             'geometry_ready=false；语义、物理身份、时间、机器人注册保持 unknown',
             f"当前查询：{selection['status']}；显式ID：{selection['target_id'] or '未指定（全部列出，未绑定）'}"]
    for obj in data['objects']:
        rows = ', '.join(f"f{r['frame_index']}/row{r['row_index']}" for r in obj['candidate_rows'])
        lines += [f"\n{obj['object_id']} | label={obj['label']} | 来源：{rows}",
                  f"  已有点范围 center={obj['bbox_center']} extent={obj['bbox_extent']} m",
                  '  unknown: ' + ', '.join(obj['unknown_fields']),
                  '  证据: ' + '; '.join(obj['evidence_refs'])]
    lines += [f"\n已保存历史任务：{task['task_id']}，target={task['target_id']}，revision={task['revision']}",
              f"状态={task['status']}；计划={task['plan_source']}；反馈={','.join(task['feedback_sources'])}"]
    lines += [f"  {step['step_id']}: {step['status']}" for step in task['steps']]
    if selection['target_id'] is not None and not selection['task_for_selected_id']:
        lines += ['当前选择ID无已保存任务；上列状态属于历史首ID，不属于当前选择。']
    lines += ['physical_completion_verified=false；无真实新观察/自然语言绑定或机器人执行。']
    return '\n'.join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, default=ROOT)
    parser.add_argument('--target-id')
    parser.add_argument('--json', action='store_true')
    args = parser.parse_args(argv)
    try:
        data = inspect_replay(args.project_root, args.target_id)
        print(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) if args.json else render_summary(data))
        return 0
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as error:
        print('ERROR: ' + str(error), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
