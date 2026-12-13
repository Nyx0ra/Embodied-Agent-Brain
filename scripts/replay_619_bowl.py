"""Replay the pinned 619 field archive to the local planning boundary, without tools or a model."""
import argparse
import asyncio
from dataclasses import fields, replace
from datetime import datetime
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import stat
from zipfile import ZipFile

from primitive_vla.contracts import Domain, Record, ToolError
from primitive_vla.memory import Memory
from primitive_vla.planning import Decision
from primitive_vla.runtime.session import Session

from scene_memory.host_bridge import build_task_service


ZIP_DIGEST = '969a32ae8ff17f7647c913d32e7a329dad711a7b745c5b6cf4e54de467bb4414'
ATTEMPT_PATH = '01_bowl-wtsx4rh4/'
MEMBERS = {'report.json', 'agent/session.json', 'agent/events.jsonl', 'agent/observation.jpg',
           *(ATTEMPT_PATH + name for name in ('result.json', 'rollout.log', 'before.jpg', 'after.jpg'))}


def save(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write('\n')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def intake(source, output):
    archive = source.read_bytes()
    require(sha256(archive).hexdigest() == ZIP_DIGEST, 'input archive differs from the frozen 619 field return')
    with ZipFile(BytesIO(archive)) as package:
        members = package.infolist()
        require(len(members) == len(MEMBERS) and set(package.namelist()) == MEMBERS,
                'archive member list differs')
        require(sum(item.file_size for item in members) <= 1024 * 1024 and all(
            not item.is_dir() and not stat.S_ISLNK(item.external_attr >> 16) and not item.flag_bits & 1
            for item in members), 'unexpected archive member')
        require(package.testzip() is None, 'archive CRC failed')
        files = {name: package.read(name) for name in sorted(MEMBERS)}
    output.mkdir(parents=True, exist_ok=False)
    received = output/'received'
    received.mkdir()
    (received/'619_unitree_bowl_first_test_20261123.zip').write_bytes(archive)
    for name, data in files.items():
        path = received/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    save(output/'intake.json', {'source': str(source), 'archive_sha256': ZIP_DIGEST, 'crc': 'passed',
        'files': {name: {'bytes': len(data), 'sha256': sha256(data).hexdigest()}
                  for name, data in files.items()}})
    return files


def execution_starts(records):
    return [r for r in records if r.domain == Domain.EXECUTION and r.event_type == 'tool_started']


def baseline(files):
    report = json.loads(files['report.json'])
    raw_session = json.loads(files['agent/session.json'])
    expert = json.loads(files[ATTEMPT_PATH+'result.json'])
    attempt, = report['attempts']
    rows = [Record.from_dict(json.loads(line)) for line in files['agent/events.jsonl'].splitlines()]
    ids = {r.id: r for r in rows}
    scope = raw_session['id'], raw_session['task_id']
    require(len(ids) == len(rows) and all((r.session_id, r.task_id) == scope for r in rows)
            and all(a.timestamp <= b.timestamp for a, b in zip(rows, rows[1:])), 'journal identity/order mismatch')
    require(scope == (expert['session_id'], expert['task_id']) and scope[0] == report['session_id']
            and report['goal'] == raw_session['goal'] == rows[0].payload['goal'], 'reported task identity mismatch')
    obs_start, = [r for r in rows if r.event_type == 'tool_started' and r.domain == Domain.STATE]
    exec_start, = execution_starts(rows)
    require(obs_start.source == 'state.unitree.observe' and exec_start.source == 'execution.unitree.pick_bowl',
            'unexpected field tool name')
    call = expert['call_id']
    require(call == attempt['call_id'] == exec_start.call_id, 'reported execution call differs')
    obs, = [r for r in rows if r.event_type == 'tool_finished' and r.call_id == obs_start.call_id]
    terminal, = [r for r in rows if r.event_type == 'tool_finished' and r.call_id == call]
    returned = terminal.payload['result']
    require(returned['payload'] == expert and returned['verification'] is None
            and expert['effect'] == 'unverified' and terminal.status == expert['status'] == 'completed',
            'tool envelope differs from raw expert result')
    require(report['mode'] == expert['mode'] == 'agent' and attempt['action_count'] == expert['action_count']
            and attempt['stop_confirmed'] == expert['stop_confirmed']
            and all(datetime.fromisoformat(expert[key]) == datetime.fromisoformat(attempt[key])
                    for key in ('started_at', 'finished_at')), 'expert summary differs')
    assessment = ids[attempt['agent_assessment_event_id']]
    retry = ids[report['retry_request']['request_event_id']]
    feedback = rows[rows.index(assessment)+1]
    errors = rows[rows.index(retry)+1:]
    require(assessment.event_type == 'task_finished' and assessment.status == attempt['task_outcome'] == 'failed'
            and set(assessment.payload['evidence_ids']) == {terminal.id}
            and feedback.payload['status'] == 'failed' and len(errors) == raw_session['consecutive_errors'] == 5
            and all(r.payload == {'error': '', 'kind': 'planner_error'} and r.event_type == 'action_result'
                    and r.status == 'failed' for r in errors), 'unexpected field failure history')
    require(obs_start.timestamp <= obs.timestamp < exec_start.timestamp <= terminal.timestamp
            < assessment.timestamp <= feedback.timestamp < retry.timestamp and retry.source == 'user'
            and retry.event_type == 'user_input' and retry.payload['answer'] == report['retry_request']['request']
            and not any(r.event_type == 'tool_started' for r in errors)
            and report['retry_request']['execution_status'] == 'not_started'
            and retry.id == raw_session['user_input_record_id']
            and errors[-1].id == raw_session['last_result_record_id'] == report['retry_request']['last_error_event_id']
            and raw_session['status'] == report['session_final_status'] == 'budget_exhausted', 'timeline mismatch')
    require(not any(r.domain == Domain.VERIFICATION for r in rows), 'unexpected independent Verification record')
    images = {}
    for alias, name, record in (('image_1', 'agent/observation.jpg', obs),
                                ('image_2', attempt['before_image'], terminal),
                                ('image_3', attempt['after_image'], terminal)):
        link = raw_session['image_references'][alias]
        resource, = [ref for ref in record.resource_refs if ref.id == link['resource_id']]
        digest = sha256(files[name]).hexdigest()
        require(link['record_id'] == record.id and resource.uri == 'blob:'+digest
                and resource.media_type == 'image/jpeg', 'image journal linkage differs')
        if alias != 'image_1':
            registered = raw_session['images'][resource.id]
            require(registered['uri'] == resource.uri and registered['record_id'] == record.id
                    and registered['call_id'] == record.call_id, 'field session image registration differs')
        images[alias] = {'member': name, 'sha256': digest, 'uri': resource.uri, 'resource_id': resource.id,
                         'record_id': record.id, 'call_id': record.call_id}
    require(len({i['sha256'] for i in images.values()}) == 3, 'image roles unexpectedly reuse bytes')
    event_names = {'task_created': rows[0], 'observation_start': obs_start, 'observation_complete': obs,
                   'execution_start': exec_start, 'execution_complete': terminal,
                   'first_task_assessment': assessment, 'operator_retry': retry}
    events = {name: {'line': rows.index(r)+1, 'id': r.id, 'call_id': r.call_id,
                     'status': r.status, 'timestamp': r.timestamp} for name, r in event_names.items()}
    facts = {'session_id': scope[0], 'task_id': scope[1], 'goal': report['goal'],
        'reported_commit': report['git_commit'], 'events': events, 'images': images,
        'field_tool_calls': {'observation': 1, 'execution': 1}, 'action_count': expert['action_count'],
        'expert_started_at': expert['started_at'], 'expert_finished_at': expert['finished_at'],
        'rollout_log': {'member': ATTEMPT_PATH+'rollout.log',
                        'warning_lines': len(files[ATTEMPT_PATH+'rollout.log'].splitlines())},
        'tool_status': terminal.status, 'tool_effect': expert['effect'],
        'first_assessment': {'status': assessment.status, 'source': 'field_agent_image_comparison',
                             'record_id': assessment.id, 'message': assessment.payload['message']},
        'retry': {'answer': retry.payload['answer'], 'record_id': retry.id, 'execution_status': 'not_started'},
        'planner_errors': [{'id': r.id, 'line': rows.index(r)+1, **r.payload} for r in errors],
        'session_final_status': raw_session['status'], 'independent_verification': None,
        'stop': {'provider_stop_confirmed': expert['stop_confirmed'], 'provider_source': ATTEMPT_PATH+'result.json',
                 'physical_stop_independent': 'unknown', 'termination_reason': 'unknown'}}
    return facts, raw_session, rows, feedback, retry


def put_evidence(memory, rows, files, images):
    # Preserve original ResourceRef IDs. The pinned legacy Memory computes its own blob digest.
    for row in rows:
        memory.write(row)
    for link in images.values():
        original = memory.get_resource(link['resource_id'])
        stored = memory.put_resource(files[link['member']], original.media_type, original.description)
        require(stored.uri == original.uri and memory.read_resource(original.id) == files[link['member']],
                'native Memory blob differs from archived image')


class CapturePlanner:
    """Pause at the first actual planner entry, before selecting or dispatching an action."""
    def __init__(self):
        self.entries = []

    async def decide(self, context):
        self.entries.append(context)
        self.agent.pause(context.data['session']['id'])
        # The runner observes pause before consuming this unreachable return value.
        return Decision('wait', {'seconds': 1})


async def replay(output, facts, raw, rows, feedback, retry, files):
    try:
        Session.from_dict(raw)
    except TypeError as error:
        native_import_error = str(error)
    else:
        raise ValueError('legacy import behavior changed; recheck the replay boundary')
    supported = {f.name for f in fields(Session)}
    session = Session.from_dict({k: v for k, v in raw.items() if k in supported})
    final_memory = Memory(output/'field_final_memory')
    put_evidence(final_memory, rows, files, facts['images'])
    final_memory.save_session(session.to_dict())
    reopened = Memory(final_memory.directory)
    require(all(reopened.evidence(r.id) == r for r in rows) and not reopened.unfinished_calls(),
            'field journal did not survive native Memory reopen')
    require(all(sha256(reopened.read_resource(i['resource_id'])).hexdigest() == i['sha256']
                for i in facts['images'].values()), 'reopened image bytes differ')
    save(output/'field_final_session_projection.json', reopened.load_session(session.id))

    capture = CapturePlanner()
    service = build_task_service(capture, output/'retry_cutoff_memory')
    agent = capture.agent = service.agent
    prefix = rows[:rows.index(retry)]
    put_evidence(agent.memory, prefix, files, facts['images'])
    failed = replace(session, status='failed', consecutive_errors=0,
        decisions=sum(r.event_type == 'decision' for r in prefix),
        active_seconds=0.0, response=facts['first_assessment']['message'],
        last_result=feedback.payload, last_result_record_id=feedback.id)
    agent.memory.save_session(failed.to_dict())
    live = agent.load_session(failed.id)
    failures = {'raw_field_session_import': native_import_error}
    try:
        try:
            agent.respond(live.id, retry.payload['answer'])
        except ValueError as error:
            failures['legacy_public_respond'] = str(error)
        else:
            raise AssertionError('expected baseline terminal response refusal')
        try:
            agent.bind_task(live.id, None, item_ids=(), receptacle_id=None, terminal_predicate='placed')
        except ValueError as error:
            failures['placement_binding'] = str(error)
        else:
            raise AssertionError('missing destination must block placement binding')
        try:
            await agent._dispatch(live, Decision('finish', {'outcome': 'success', 'message': 'offline gate probe'}), 0, 1)
        except ToolError as error:
            failures['unverified_finish'] = error.to_dict()
        else:
            raise AssertionError('unverified finish was accepted')

        # Reconstruct the recorded retry cutoff. No new reply, target, or execution is authored.
        agent.memory.write(retry)
        live.status, live.response = 'ready', None
        live.last_result, live.last_result_record_id = retry.to_dict(), retry.id
        agent.memory.save_session(live.to_dict())
        native = agent.context.build(live, [])
        save(output/'native_retry_context_before_projection.json', native.data)
        facts_note = Record(live.id, live.task_id, 'replay.619.projection', Domain.PLANNING,
            'retry_cutoff_projection', 'recorded', {
                'source_kind': 'offline_projection_of_field_records_at_retry_cutoff',
                'goal': live.goal, 'first_attempt': {'call_id': facts['events']['execution_complete']['call_id'],
                    'terminal_record_id': facts['events']['execution_complete']['id'],
                    'tool_status': facts['tool_status'], 'effect': facts['tool_effect'],
                    'assessment': facts['first_assessment'],
                    'image_resource_ids': [facts['images'][key]['resource_id'] for key in ('image_2', 'image_3')]},
                'operator_retry': facts['retry'],
                'next_execution_call_id': None,
                'target': {'intent_text': '中间', 'scene_version': None, 'object_id': None,
                           'destination_region_id': None, 'geometry': None, 'binding': 'missing'},
                'stop': facts['stop']}, lifetime='long')
        agent.memory.write(facts_note)
        await agent.run(live.id)
        context, = capture.entries
        data = context.data
        records = {r['id']: r for r in data['records']}
        require(data['session']['goal'] == facts['goal'] and data['last_result']['id'] == retry.id
                and facts['first_assessment']['record_id'] in records
                and records[facts_note.id]['payload']['operator_retry']['execution_status'] == 'not_started'
                and data['tools'] == [] and data['active_calls'] == [] and live.status == 'paused'
                and len(execution_starts(agent.memory.history(live.id))) == 1 and not agent.router.calls
                and live.id not in agent.ledgers, 'replay did not preserve the safe planner boundary')
        save(output/'actual_planner_context.json', {'data': data, 'action_schema': context.action_schema})
        return {'baseline_rejections': failures, 'session_fields_kept_in_original_only': sorted(set(raw)-supported),
                'ledger_bound': False, 'local_planner_entries': len(capture.entries),
                'local_session_after_capture': live.status, 'actual_next_tool_calls': 0,
                'first_assessment_preserved': True, 'final_field_session_preserved': True,
                'source_images_reopened': len(facts['images']), 'projection_record_id': facts_note.id,
                'root_cause_of_field_planner_errors': 'unknown'}
    finally:
        await service.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    options = parser.parse_args()
    source, output = options.input.resolve(strict=True), options.out.resolve()
    files = intake(source, output)
    facts, raw, rows, feedback, retry = baseline(files)
    save(output/'field_baseline.json', facts)
    result = asyncio.run(replay(output, facts, raw, rows, feedback, retry, files))
    save(output/'replay_summary.json', result)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
