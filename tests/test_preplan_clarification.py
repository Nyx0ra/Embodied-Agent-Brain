"""U250 engineering replies only: no real user study, model, or robot."""
import copy
import importlib
import importlib.util
import json
from pathlib import Path

import pytest
from scene_memory import SceneMemory, Fact
from scene_memory.planner_bridge import PlannerRequest, parse_task_plan

ROOT=Path(__file__).resolve().parents[1]
A='fixture/frame-1/2'; B='fixture/frame-1/3'; DESK='fixture/frame-1/1'
RAW='\ufeff观察我指明的杯子；不要搬运物体。\n'

def api():
    assert importlib.util.find_spec('scene_memory.preplan_clarification') is not None, 'Missing U250 pre-planning reply consumer'
    return importlib.import_module('scene_memory.preplan_clarification')

def memory(*,fact=False):
    p=json.loads((ROOT/'tests/fixtures/scene_memory/snapshot.json').read_text())
    facts=[Fact('protect',DESK,'untouched','true',('manual:protection',),kind='protection')]
    if fact:facts.append(Fact('red',B,'color','red',('manual:color',)))
    return SceneMemory.from_snapshot(p,facts=facts,relations=[])

def session(m=None,**overrides):
    values=dict(task_id='task-1',visit_id='visit-1',instruction=RAW,
      task={'target_label':'cup','required_fact_ids':['protect']},region_id='room-a',
      token_budget=200000,available_skills=('observe','describe'),constraints=('不要搬运物体。',),model_candidate_ids=(A,))
    values.update(overrides)
    return api().PreplanSession(m or memory(),**values)

def reply(s,**changes):
    v=s.view()
    d=dict(reply_id='reply-1',task_id=v.task_id,visit_id=v.visit_id,round=v.round,
      source_digest=v.source_digest,map_version=v.map_version,observation_id=v.observation_id,
      decision='confirm',target_id=B,referent_role='target',raw_text='我明确选右侧这个对象。',
      source_kind='synthetic_fixture',source_ref='fixture://u250/reply-1')
    d.update(changes)
    return api().ClarificationReply.model_validate(d)

def test_real_memory_to_request_consumer_accepts_target_outside_model_hints():
    m=memory();before=m.snapshot.model_dump_json();s=session(m)
    first=s.view();assert first.request is None and first.status=='clarification_required'
    assert set(json.loads(first.initial_query_json)['candidate_ids'])=={A,B}
    r=s.respond(reply(s),current_memory=m)
    assert r.status=='ready' and isinstance(r.request,PlannerRequest)
    assert r.request.instruction==RAW
    c=json.loads(r.request.context_json)
    assert c['selected_object_id']==B and c['clarification']['instruction']==RAW
    assert c['clarification']['constraints']==['不要搬运物体。']
    assert c['clarification']['accepted_reply']['source_kind']=='synthetic_fixture'
    assert c['clarification']['model_candidate_ids']==[A]
    assert c['facts'][0]['fact_id']=='protect' and c['objects'][0]['unknown_fields']
    raw=json.dumps(dict(schema_version='semantic-plan.v1',achievable=True,explanation='Synthetic engineering plan only.',
       steps=[dict(step_id='observe',skill='observe',target_id=B,depends_on=[])]))
    assert parse_task_plan(r.request,raw).steps[0].target_id==B
    assert RAW in r.request.messages()[1]['content'] and before==m.snapshot.model_dump_json()
    assert first.status=='clarification_required' and first.request is None

@pytest.mark.parametrize('changes',[{'task_id':'other'},{'visit_id':'other'},{'round':2},
 {'source_digest':'a'*64},{'map_version':'old'},{'observation_id':'old'}])
def test_wrong_binding_rejected_without_advancing(changes):
    m=memory();s=session(m);before=s.view()
    with pytest.raises(ValueError):s.respond(reply(s,**changes),current_memory=m)
    assert s.view()==before

def test_same_map_version_changed_scene_rejected():
    m=memory();s=session(m);other=memory();other.objects.pop(B)
    with pytest.raises(ValueError):s.respond(reply(s),current_memory=other)
    assert s.view().round==1 and s.view().request is None

@pytest.mark.parametrize('changes',[{'target_id':'not-in-scene'},{'target_id':DESK},{'referent_role':'landmark'}])
def test_object_category_and_role_validation_not_bypassed(changes):
    m=memory();s=session(m);before=s.view()
    with pytest.raises(ValueError):s.respond(reply(s,**changes),current_memory=m)
    assert s.view()==before

@pytest.mark.parametrize('decision',['unclear','deny'])
def test_nonaffirmative_keeps_pending_and_raw_reply_and_advances_round(decision):
    m=memory();s=session(m);a=reply(s,decision=decision,target_id=None,raw_text='无法确认' if decision=='unclear' else '不是这些')
    state=s.respond(a,current_memory=m)
    assert state.request is None and state.status=='clarification_required' and state.round==2
    assert json.loads(state.history_json)[0]['raw_text']==a.raw_text
    with pytest.raises(ValueError):s.respond(a,current_memory=m)
    assert s.view()==state
    ready=s.respond(reply(s,reply_id='reply-2'),current_memory=m)
    assert ready.status=='ready' and len(json.loads(ready.history_json))==2

def test_duplicate_confirm_and_conflicting_same_id_never_create_second_request():
    m=memory();s=session(m);a=reply(s);state=s.respond(a,current_memory=m)
    for value in [a,a.model_copy(update={'target_id':A})]:
        with pytest.raises(ValueError):s.respond(value,current_memory=m)
        assert s.view()==state

@pytest.mark.parametrize('task',[{'target_label':'cup','required_attributes':['color']},
 {'target_label':'cup','attributes':{'color':'blue'}},{'target_label':'cup','required_fact_ids':['absent']},
 {'target_label':'cup','required_capabilities':['grasp']}])
def test_intent_does_not_supply_missing_or_contradictory_evidence(task):
    m=memory(fact=True);s=session(m,task=task)
    result=s.respond(reply(s),current_memory=m)
    if task.get('required_attributes')==['color']:
        assert result.status=='ready'  # B already has independent fixture color evidence.
    else:assert result.request is None and result.status=='needs_evidence'
    assert not any(f.fact_id=='absent' for f in m.facts)

def test_original_explicit_target_cannot_be_replaced():
    m=memory();s=session(m,task={'target_id':A,'required_attributes':['color']})
    with pytest.raises(ValueError):s.respond(reply(s),current_memory=m)

def test_required_unknown_stays_pending_after_confirm():
    m=memory();s=session(m,task={'target_label':'cup','required_attributes':['color']})
    state=s.respond(reply(s),current_memory=m)
    assert state.status=='needs_evidence' and state.request is None
    assert json.loads(state.current_query_json)['unknown_fields']==['color']

@pytest.mark.parametrize('change',['instruction','target','erase_required_fact','alter_source','history','constraints'])
def test_public_request_revalidates_clarification_binding(change):
    m=memory();s=session(m);r=s.respond(reply(s),current_memory=m).request
    c=json.loads(r.context_json);instruction=r.instruction
    if change=='instruction':instruction='Different original task'
    if change=='target':c['clarification']['accepted_reply']['target_id']=A
    if change=='erase_required_fact':c['clarification']['task_json']='{"target_label":"cup"}'
    if change=='alter_source':c['clarification']['source_json']=c['clarification']['source_json'].replace('frame-1','other-frame')
    if change=='history':c['clarification']['history']=[]
    if change=='constraints':c['clarification']['constraints']=[]
    with pytest.raises(ValueError):PlannerRequest(instruction,json.dumps(c),r.available_skills)

def test_unsupported_query_keys_are_not_silently_dropped():
    with pytest.raises(ValueError):session(task={'target_label':'cup','unverified_spatial_relation':'on'})

def test_reply_schema_rejects_implicit_default_or_unbound_confirmation():
    s=session()
    for changes in [{'round':True},{'decision':'unclear','target_id':B},{'target_id':None},{'source_ref':' '}]:
        with pytest.raises(ValueError):reply(s,**changes)

def test_creation_cannot_ignore_original_label_or_missing_role():
    with pytest.raises(ValueError):session(task={'target_id':DESK,'target_label':'cup'})
    with pytest.raises(ValueError):session(task={})


def test_unknown_category_not_upgraded_by_user_confirmation():
    m=memory();data=m.snapshot.model_dump(mode='json')
    next(o for o in data['objects'] if o['object_id']==B)['label']='unknown'
    m=SceneMemory.from_snapshot(data,facts=list(m.facts),relations=[])
    s=session(m,task={'target_label':'cup','required_attributes':['color']})
    with pytest.raises(ValueError):s.respond(reply(s),current_memory=m)
    assert m.objects[B].label=='unknown'


def test_conflicting_required_attribute_keeps_evidence_conflict_pending():
    m=memory(fact=True)
    m=SceneMemory.from_snapshot(m.snapshot,facts=list(m.facts)+[Fact('blue',B,'color','blue',('manual:conflict',))],relations=[])
    s=session(m,task={'target_label':'cup','required_attributes':['color']})
    state=s.respond(reply(s),current_memory=m)
    assert state.status=='needs_evidence' and state.request is None
    q=json.loads(state.current_query_json)
    assert q['status']=='attribute_conflict' and 'color' in q['unknown_fields'] and q['needs_followup']
    assert {f.value for f in m.facts if f.subject_id==B and f.predicate=='color'}=={'red','blue'}


def test_initial_unique_query_cannot_bypass_required_attribute_conflict():
    m=memory(fact=True);data=m.snapshot.model_dump(mode='json')
    next(o for o in data['objects'] if o['object_id']==A)['label']='desk'
    m=SceneMemory.from_snapshot(data,facts=list(m.facts)+[Fact('blue',B,'color','blue',('manual:conflict',))],relations=[])
    s=session(m,task={'target_label':'cup','required_attributes':['color']})
    before=s.view()
    assert before.request is None and before.status=='needs_evidence'
    assert before.observation_request.targets[0].object_id == B
    assert json.loads(before.initial_query_json)['status']=='attribute_conflict'
    assert s.respond(reply(s),current_memory=m).status=='needs_evidence'
