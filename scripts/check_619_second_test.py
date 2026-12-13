"""Replay only the 619 second-test request boundary, with an inert Responses transport."""
import argparse
import asyncio
from base64 import b64decode
from copy import deepcopy
from dataclasses import asdict, replace
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import primitive_vla
from primitive_vla.contracts import Domain, Record
from primitive_vla.memory import Memory
from primitive_vla.planning import ModelPlanner
from primitive_vla.runtime.agent import Agent
from primitive_vla.runtime.session import Session
from primitive_vla.skills import SkillStore
from primitive_vla.tools.contracts import ToolSpec
from primitive_vla.tools.execution import ResourceManager
from primitive_vla.tools.registry import ToolRegistry

from scene_memory.attempt_images import AttemptPair, UnknownPair, select_attempt_pair

COMMIT = '8ec38166fac07b9b809cd146691e2a8b9a6a25e0'
ARCHIVE_SHA = '2ac9cc9aecc0ecb5f276a67782574e5f1d620466f89c7f236281bb35716658aa'
ARCHIVE_ROOT = '619-agent-second-test-20261125-577af94c/'
PICK = 'execution.unitree.pick_bowl'
OBSERVE = 'state.unitree.observe'
CUTS = {22: ('image_2', 'image_3'), 26: ('image_3', 'image_4'),
        40: ('image_5', 'image_6'), 44: ('image_6', 'image_7')}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def read_field_archive(path):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == ARCHIVE_SHA, 'wrong 11-25 field archive')
    with ZipFile(BytesIO(raw)) as package:
        names = package.namelist()
        require(len(names) == len(set(names)) and all(n.startswith(ARCHIVE_ROOT)
                and '..' not in PurePosixPath(n).parts for n in names), 'invalid archive members')
        require(package.testzip() is None, 'archive CRC failed')
        return {name.removeprefix(ARCHIVE_ROOT): package.read(name) for name in names}


def field_history(files):
    index = json.loads(files['evidence-index.json'])
    field = json.loads(files['field-record.json'])
    session = json.loads(files[index['session_record']])
    events = sorted((Record.from_dict(json.loads(raw)) for name, raw in files.items()
                     if name.startswith('agent-bowl/journal/')), key=lambda r: r.timestamp)
    scope = (session['id'], session['task_id'])
    require(index['agent_commit'] == field['commit'] == COMMIT[:7] and index['session_id'] == scope[0]
            and len(events) == index['session_journal_event_count'] == 46
            and all((r.session_id, r.task_id) == scope for r in events)
            and all(a.timestamp < b.timestamp for a, b in zip(events, events[1:])), 'field identity/order differs')
    require(events[0].payload['goal'] == session['goal'] and session['status'] == 'failed'
            and session['response'] == events[-2].payload['message'], 'field goal or final result differs')

    native = {sha256(raw).hexdigest(): name for name, raw in files.items()
              if name.startswith('agent-bowl/native/') and name.endswith('.jpg')}
    by_id = {r.id: r for r in events}
    images = {}
    for alias, binding in session['image_references'].items():
        record = by_id[binding['record_id']]
        ref, = (r for r in record.resource_refs if r.id == binding['resource_id'])
        digest = ref.uri.removeprefix('blob:')
        require(ref.uri == 'blob:' + digest and asdict(ref) == json.loads(files[f'agent-bowl/resources/refs/{ref.id}.json'])
                and files[f'agent-bowl/resources/{digest}'] == files[native[digest]], 'original image lineage differs')
        images[alias] = dict(asdict(ref), record_id=record.id, source=record.source, call_id=record.call_id,
                             recorded_at=record.timestamp, sha256=digest, member=native[digest])
    require(len(images) == len(native) == 7, 'field image coverage differs')

    starts = [r for r in events if r.domain == Domain.EXECUTION and r.event_type == 'tool_started']
    finishes = [r for r in events if r.domain == Domain.EXECUTION and r.event_type == 'tool_finished']
    assessed = [r for r in events if r.event_type == 'task_finished']
    retry, = [r for r in events if r.event_type == 'user_input']
    require(len(starts) == len(finishes) == len(assessed) == 2 and retry.payload['answer'] == index['retry_input']
            and finishes[0].timestamp < assessed[0].timestamp < retry.timestamp < starts[1].timestamp,
            'unexpected attempt/retry order')
    attempts = []
    for declared, start, end, outcome in zip(index['agent_attempts'], starts, finishes, assessed, strict=True):
        source = json.loads(files[declared['result']])
        log = files[declared['rollout_log']].decode('utf-8', errors='replace')
        original_refs = [next(a for a, image in images.items() if image['id'] == r.id) for r in end.resource_refs]
        require(start.source == end.source == PICK and start.call_id == end.call_id == source['call_id'] == declared['call_id']
                and end.payload['result']['payload'] == source and end.payload['result']['verification'] is None
                and source['status'] == end.status == 'completed' and source['effect'] == 'unverified'
                and source['action_count'] == declared['action_count'] and source['stop_confirmed'] == declared['stop_confirmed']
                and outcome.status == declared['agent_task_status'] == 'failed'
                and outcome.payload['message'] == declared['agent_task_report']
                and [images[a]['member'] for a in original_refs] == [declared['before_image'], declared['after_image']]
                and log.strip(), 'field result/rollout/image/outcome mismatch')
        attempts.append({'call_id': end.call_id, 'execution_start_id': start.id, 'execution_end_id': end.id,
                         'started_at': source['started_at'], 'finished_at': source['finished_at'],
                         'tool_status': end.status, 'effect': source['effect'], 'action_count': source['action_count'],
                         'provider_stop_confirmed': source['stop_confirmed'], 'agent_status': outcome.status,
                         'agent_outcome_id': outcome.id, 'agent_evidence_ids': outcome.payload['evidence_ids'],
                         'before': original_refs[0], 'after': original_refs[1], 'rollout_member': declared['rollout_log']})
    singleton = json.loads(files[index['single']['result']])
    require(singleton['mode'] == 'single' and singleton['call_id'] == index['single']['call_id']
            and singleton['status'] == 'cancelled' and singleton['action_count'] == index['single']['action_count']
            and singleton['call_id'] not in {a['call_id'] for a in attempts}, 'single test mixed into Agent history')
    citations = events[43].payload['arguments']['evidence_ids']
    require([item for item in citations if item in images] == ['image_6', 'image_7']
            and [images[item]['record_id'] if item in images else item for item in citations]
                == assessed[-1].payload['evidence_ids'], 'wrong terminal evidence citation')
    return session, events, images, {'agent_attempts': attempts, 'retry': retry.payload['answer'],
        'single': {k: singleton[k] for k in ('call_id', 'status', 'action_count')},
        'target_mark': field['initial_setup']['target_mark'], 'success_rule': field['success_rule'],
        'terminal_decision_evidence_ids': citations}


def wire_images(body):
    """Read the image labels and original-byte hashes from serialized Responses items."""
    entries = []
    for item in body['input']:
        parts = item.get('content', item.get('output'))
        pictures = [p for p in parts if p['type'] == 'input_image'] if isinstance(parts, list) else []
        if not pictures:
            continue
        content = parts[0]['text']
        payload = json.loads(content.partition('\n')[2] if content.startswith('Runtime update') else content)
        for picture, label in zip(pictures, payload['images'], strict=True):
            media, encoded = picture['image_url'].split(';base64,', 1)
            data = b64decode(encoded, validate=True)
            entries.append({'label': label, 'sha256': sha256(data).hexdigest(), 'bytes': len(data),
                            'media_type': media.removeprefix('data:')})
    return entries


def request_without_images(body):
    copy = deepcopy(body)
    for item in copy['input']:
        key = 'output' if 'output' in item else 'content'
        parts = item.get(key)
        if not isinstance(parts, list) or not any(p['type'] == 'input_image' for p in parts):
            continue
        prefix, text = ('', parts[0]['text'])
        if text.startswith('Runtime update'):
            prefix, _, text = text.partition('\n')
            prefix += '\n'
        payload = json.loads(text)
        payload.pop('images')
        parts[0]['text'] = prefix + json.dumps(payload, ensure_ascii=False)
        item[key] = parts[:1] if key == 'content' else parts[0]['text']
    return copy


class CatalogOnly:
    async def execute(self, arguments, context):
        raise AssertionError('offline capture cannot dispatch a tool')

    async def cancel(self, context):
        raise AssertionError('offline capture cannot command a tool')


async def capture_requests(directory, files, final, events, images, field):
    # The archived host's transport is unnecessary for reading the field evidence.
    import httpx
    from primitive_vla.vlm.gpt import GPTVLM

    memory = Memory(directory)
    for image in images.values():
        digest = image['sha256']
        (memory.blobs / digest).write_bytes(files[image['member']])
    spec, = [r.payload for r in events if r.event_type == 'action_result'
             and r.payload.get('name') == PICK and 'input_schema' in r.payload]
    registry = ToolRegistry()
    spec_fields = {k: v for k, v in spec.items() if k != 'skill'}
    spec_fields.update(domain=Domain.EXECUTION, supported_robots=tuple(spec['supported_robots']),
                       required_resources=tuple(spec['required_resources']))
    registry.register(ToolSpec(**spec_fields), CatalogOnly())
    registry.register(ToolSpec(OBSERVE, Domain.STATE, 'Read the observed head camera', {'type': 'object'},
                               {'type': 'object'}, 'unitree_bowl'), CatalogOnly())
    requests = []

    def transport(request):
        require(request.url.host == 'offline.invalid' and request.url.path == '/v1/responses', 'unexpected request target')
        requests.append(json.loads(request.content))
        return httpx.Response(200, json={'status': 'completed', 'output': [{'type': 'function_call', 'name': 'decide',
            'arguments': '{"action":"wait","arguments":{"seconds":1}}'}]})

    vlm = GPTVLM('offline-placeholder', model='offline-placeholder', base_url='https://offline.invalid/v1',
                 transport=httpx.MockTransport(transport))
    planner = ModelPlanner(vlm, read_resource=memory.read_resource)
    agent = Agent(planner, registry, memory, SkillStore(), ResourceManager())
    session = Session(final['goal'], final['robot_id'], final['robot_type'], final['allowed_tools'],
                      id=final['id'], task_id=final['task_id'], status='running', created_at=final['created_at'])

    async def capture(context, expected_aliases):
        decision = await planner.decide(context)
        require(decision.action == 'wait', 'mock boundary did not return the inert response')
        body = requests[-1]
        captured = wire_images(body)
        require(tuple(row['label']['ref'] for row in captured) == expected_aliases, 'unexpected attachment order')
        for row in captured:
            source = images[row['label']['ref']]
            require(row['sha256'] == source['sha256'] and row['bytes'] == len(files[source['member']])
                    and row['media_type'] == source['media_type']
                    and row['label']['description'] == source['description']
                    and all(row['label'][k] == value for k, value in source['metadata'].items()), 'wire label/bytes differ')
        return body, captured

    baseline = {}
    comparison = {'status': 'unknown', 'reason': 'same-attempt comparable pair unavailable'}
    for ordinal, record in enumerate(events, 1):
        if record.event_type == 'decision':
            # Even non-captured decisions allocate aliases for the currently attached native images.
            context = agent.context.build(session, [])
            if ordinal in CUTS:
                require(not memory.unfinished_calls(), 'selected cutoff has active calls')
                body, captured = await capture(context, CUTS[ordinal])
                baseline[ordinal] = captured
                if ordinal == 44:
                    attempt = field['agent_attempts'][1]
                    # field_history checked the provider's two roles against the archive index.
                    pair_args = dict(call_id=attempt['call_id'], observe_source=OBSERVE,
                                     before_resource_id=images[attempt['before']]['id'],
                                     after_resource_id=images[attempt['after']]['id'])
                    prefix = events[:ordinal - 1]
                    result = select_attempt_pair(prefix, session.image_references, **pair_args)
                    if isinstance(result, AttemptPair):
                        pair = result.before.alias, result.terminal.alias
                        selected = {}  # Change only which two raw image refs the native builder can attach.
                        for alias in pair:
                            image = images[alias]
                            selected[image['id']] = {k: v for k, v in image.items() if k not in ('sha256', 'member')}
                        candidate = agent.context.build(replace(session, images=selected), [])
                        new_body, new_images = await capture(candidate, pair)
                        require(request_without_images(body) == request_without_images(new_body),
                                'comparison changed non-image request fields')
                        before, newest = pair
                        terminal_aliases = {field['agent_attempts'][1]['after'], newest}
                        roles = {}
                        for arm, images_sent in (('baseline', captured), ('candidate', new_images)):
                            sent = {r['label']['ref'] for r in images_sent}
                            roles[arm] = {'attempt_before': before in sent, 'post_attempt': bool(terminal_aliases & sent)}
                        comparison = {'status': 'paired', 'cutoff_event_id': record.id,
                                      'action_call_id': field['agent_attempts'][1]['call_id'],
                                      'baseline': captured, 'candidate': new_images, 'unchanged_non_image_wire': True,
                                      'retained_pre_post_roles': roles}
                    else:
                        comparison['reason'] = result.reason
                    without_before = dict(session.image_references)
                    without_before.pop(attempt['before'], None)
                    require(isinstance(select_attempt_pair(prefix, without_before, **pair_args), UnknownPair),
                            'missing before image must not use another attempt')
                    comparison['missing_before_control'] = 'unknown'
            session.decisions += 1
        memory.write(record)
        if record.event_type == 'tool_started':
            session.tool_calls += 1
        if record.event_type in ('action_result', 'user_input'):
            session.last_result = record.payload if record.event_type == 'action_result' else record.to_dict()
            session.last_result_record_id = record.id
            if record.event_type == 'user_input':
                session.user_input_record_id = record.id
            if record.payload == spec:
                session.capability_reads['tool:' + PICK] = record.payload
        if record.resource_refs:
            agent._attach_images(session, record)
    require(session.images == final['images'] and session.image_references == final['image_references']
            and session.decisions == final['decisions'] and session.tool_calls == final['tool_calls'],
            'native reconstruction does not match field image identity and counts')
    require(len(requests) == len(CUTS) + (comparison['status'] == 'paired') and not agent.router.calls,
            'capture count differs or a tool was dispatched')
    return {'image_budget': agent.limits.context_images, 'baseline_cuts': baseline, 'comparison': comparison,
            'mock_requests': len(requests), 'actual_model_calls': 0, 'new_tool_calls': 0}


def deny_network(event, args):
    if event == 'socket.connect' and (not isinstance(args[1], tuple) or args[1][0] not in ('127.0.0.1', '::1')):
        raise RuntimeError('network disabled for archive capture')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--source-root', type=Path, required=True)
    cli.add_argument('--input', type=Path, required=True)
    cli.add_argument('--out', type=Path, required=True)
    args = cli.parse_args()
    require(Path(primitive_vla.__file__).resolve().is_relative_to(args.source_root.resolve() / 'src'),
            'put the isolated 8ec3816 src first in PYTHONPATH')
    sys.addaudithook(deny_network)
    files = read_field_archive(args.input)
    final, events, images, field = field_history(files)
    with TemporaryDirectory(prefix='go2-619-second-capture-') as directory:
        capture = asyncio.run(capture_requests(directory, files, final, events, images, field))
    result = {'source_commit': COMMIT, 'zip_sha256': ARCHIVE_SHA, 'zip_members': len(files),
              'session_id': final['id'], 'task_id': final['task_id'], 'journal_rows': len(events),
              'field': field, 'images': images, **capture}
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out/'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({'baseline': {i: [r['label']['ref'] for r in rows] for i, rows in capture['baseline_cuts'].items()},
                      'comparison': capture['comparison'], 'actual_model_calls': 0}, ensure_ascii=False))


if __name__ == '__main__':
    main()
