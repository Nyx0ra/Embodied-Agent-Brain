"""Scoped effect contracts, not inferred task or physical outcomes."""
import asyncio
import json
from pathlib import Path
import time
from time import time as journal_clock

import pytest
from primitive_vla.contracts import Domain, Record, ResourceRef, ToolError
from primitive_vla.planning import Decision
from primitive_vla.planning.model import ModelPlanner
from primitive_vla.tools.contracts import ToolResult, ToolSpec, Verification
from primitive_vla.vlm import FunctionCall, VLMResponse
from scene_memory.host_bridge import build_task_service
from scene_memory.working_memory import ExecutionContract, GoalState, LedgerState, WorkingMemoryLedger
from test_host_task_chain import fixture_geometry


def test_pour_success_cannot_certify_delivery_with_legacy_terminal_verifier(tmp_path):
    from test_dynamic_prerequisite import setup, call
    async def run():
        service,s,scene,ids,*_=await setup(tmp_path/'memory')
        await call(service.agent,s,'O15',ids[0],ids[1])
        await call(service.agent,s,'verify_delivery',ids[0],ids[1])
        assert not service.agent.ledgers[s.id].complete()
        with pytest.raises(ToolError):
            await service.agent._dispatch(s,Decision('finish',{'outcome':'success','message':'too soon'}),0,20)
        await service.close()
    asyncio.run(run())


def test_completed_calls_do_not_invent_effects_and_history_is_retained(tmp_path):
    from primitive_vla.memory import Memory
    ledger=WorkingMemoryLedger(Memory(tmp_path/'memory'),LedgerState(session_id='s',task_id='t',instruction='deliver cup',
        constraints=(),protected_object_ids=(),scene_version='v1',source_refs=('source',),
        goals=(GoalState(item_id='cup',receptacle_id='table',required_action='place'),)))
    ledger.execution('cup','pour-call',False,'pour')
    ledger.execution('cup','pick-call',False,'pick')
    view=ledger.view()
    assert view['version']=='task-working-memory.v3' and len(view['executions'])==2
    assert not view['effects'] and not ledger.complete()
    assert 'next_action' not in json.dumps(view) and 'gripper_state' not in view


class EffectVerifier:
    def __init__(self,agent,session):
        self.agent,self.session=agent,session
        self.predicate='poured';self.value=True;self.subject=None
        self.wrong='';self.observation_ids=()
        self.resource_kind='fixture'
    async def execute(self,args,context):
        ledger=self.agent.ledgers[self.session.id]
        goal=next(goal for goal in ledger.active_goals() if goal.item_id==args['item_id'])
        subject=self.subject or goal.item_id
        evidence=(self.agent.memory.put_resource(b'original effect evidence','application/json'),) if self.resource_kind=='blob' else (
            ResourceRef('fixture://effect-proof','application/json'),)
        if not self.observation_ids:
            # Record's timestamp factory uses wall time, even when this test
            # advances the separate TTL clock. Publish on a later tick so a
            # coarse Windows clock cannot make post-action evidence ambiguous.
            finished = next(r for r in self.agent.memory.search(
                filters={'call_id': goal.execution_call_id, 'domain': Domain.EXECUTION})
                if r.event_type == 'tool_finished')
            async with asyncio.timeout(2):
                while journal_clock() <= finished.timestamp:
                    await asyncio.sleep(0.001)
            observation=await self.agent.observations.publish(session_id=self.session.id,task_id=self.session.task_id,
                source='fixture.effect-camera',payload={'scene_version':ledger._current.scene_version,
                    'related_call_id':goal.execution_call_id,'synthetic_fixture':True},resource_refs=evidence)
            observation_ids=(observation.id,)
        else:observation_ids=self.observation_ids
        effect={'predicate':self.predicate,'subject_id':subject,'value':self.value,
            'receptacle_id':goal.receptacle_id if self.predicate in ('inside','placed','poured') else None,
            'observation_record_ids':list(observation_ids)}
        payload={'item_id':goal.item_id,'receptacle_id':goal.receptacle_id,'scene_version':ledger._current.scene_version,
            'synthetic_fixture':True,'effect':effect}
        if self.wrong=='scene':payload['scene_version']='old'
        related=goal.execution_call_id if self.wrong!='call' else 'old-call'
        return ToolResult(payload,verification=Verification(subject,'success' if self.value is not None else 'uncertain',
            'explicit synthetic proposition',evidence if self.wrong!='resource' else (),related))
    async def cancel(self,context):return True


async def effect_host(directory,terminal=None,*,second_goal=False,session_id=None):
    service=build_task_service(None,directory);agent=service.agent;scene=fixture_geometry()
    item,box,other=sorted(scene.objects)[:3]
    s=agent.load_session(session_id) if session_id else agent.create_session('deliver cup','fixture','fixture')
    class Execute:
        async def execute(self,args,context):return ToolResult({'synthetic_fixture':True})
        async def cancel(self,context):return True
    verifier=EffectVerifier(agent,s)
    for name,domain,provider in [('pour',Domain.EXECUTION,Execute()),('place',Domain.EXECUTION,Execute()),
                                 ('verify',Domain.VERIFICATION,verifier)]:
        agent.registry.register(ToolSpec(name,domain,'fixture',{'type':'object'},{'type':'object'},'fixture'),provider)
    agent.bind_task(s.id,scene,item_ids=(item,other) if second_goal else (item,),receptacle_id=box,
        execution_contracts=(ExecutionContract('pour','pour'),ExecutionContract('place','place')),
        verification_tools=('verify',),terminal_predicate=terminal or 'placed')
    return service,s,item,box,verifier


async def dispatch(service,s,name,item,box):
    return await service.agent._dispatch(s,Decision('call_tool',{'name':name,'arguments':{'item_id':item,'receptacle_id':box}}),0,20)


def test_poured_and_inside_are_separate_and_only_terminal_predicate_can_complete(tmp_path):
    async def run():
        service,s,item,box,verifier=await effect_host(tmp_path/'memory',terminal='inside')
        ledger=service.agent.ledgers[s.id]
        await dispatch(service,s,'pour',item,box);await dispatch(service,s,'verify',item,box)
        assert not ledger.complete() and ledger.view()['effects'][0]['predicate']=='poured'
        await dispatch(service,s,'place',item,box)
        assert ledger.view()['effects'][0]['validity']=='stale'
        verifier.predicate='inside';await dispatch(service,s,'verify',item,box)
        assert ledger.complete()
        assert [e['action'] for e in ledger.view()['executions'] if e['call_id']]==['pour','place']
        before=ledger.view()
        from primitive_vla.memory import Memory
        expected=LedgerState.model_validate_json(json.dumps(before))
        assert WorkingMemoryLedger(Memory(tmp_path/'memory'),expected).view()==before
        await service.close()
    asyncio.run(run())


@pytest.mark.parametrize('wrong',['scene','call','resource','predicate','subject'])
def test_bad_effect_proof_never_creates_fact_or_completion(tmp_path,wrong):
    async def run():
        service,s,item,box,verifier=await effect_host(tmp_path/'memory',terminal='inside')
        await dispatch(service,s,'place',item,box)
        verifier.predicate='inside'
        if wrong=='predicate':verifier.predicate='pose'
        elif wrong=='subject':verifier.subject='outside-object'
        else:verifier.wrong=wrong
        await dispatch(service,s,'verify',item,box)
        ledger=service.agent.ledgers[s.id]
        assert not ledger.complete() and not ledger.view()['effects']
        await service.close()
    asyncio.run(run())


def test_inside_cannot_satisfy_default_placed_terminal(tmp_path):
    async def run():
        service,s,item,box,verifier=await effect_host(tmp_path/'memory')
        await dispatch(service,s,'place',item,box)
        verifier.predicate='inside';await dispatch(service,s,'verify',item,box)
        ledger=service.agent.ledgers[s.id]
        assert not ledger.complete() and ledger.view()['effects'][0]['predicate']=='inside'
        verifier.predicate='placed';await dispatch(service,s,'verify',item,box)
        assert ledger.complete()
        await service.close()
    asyncio.run(run())


@pytest.mark.parametrize('predicate,subject,value',[('holding',None,True),('holding',None,False),
    ('holding',None,None),('gripper_empty','gripper',True),('gripper_empty','gripper',False),('gripper_empty','gripper',None)])
def test_explicit_gripper_evidence_is_distinguishable_but_never_a_delivery(tmp_path,predicate,subject,value):
    async def run():
        service,s,item,box,verifier=await effect_host(tmp_path/'memory')
        await dispatch(service,s,'pour',item,box)
        verifier.predicate,verifier.subject,verifier.value=predicate,subject,value
        await dispatch(service,s,'verify',item,box)
        ledger=service.agent.ledgers[s.id];effect=ledger.view()['effects'][0]
        assert effect['predicate']==predicate and effect['value'] is value
        assert effect['validity']==('unknown' if value is None else 'valid')
        assert not ledger.complete() and len(ledger.view()['effects'])==1
        assert 'next_action' not in json.dumps(ledger.context_view())
        await service.close()
    asyncio.run(run())


def test_conflicting_same_call_proofs_stay_conflict_then_execution_invalidates_them(tmp_path):
    async def run():
        service,s,item,box,verifier=await effect_host(tmp_path/'memory')
        async def place(attempt):
            return await service.agent._dispatch(s,Decision('call_tool',{'name':'place','arguments':{
                'item_id':item,'receptacle_id':box,'command_id':'test-place','attempt':attempt}}),0,20)
        await place(1)
        verifier.predicate='holding';await dispatch(service,s,'verify',item,box)
        verifier.value=False;await dispatch(service,s,'verify',item,box)
        ledger=service.agent.ledgers[s.id]
        assert all(e['validity']=='conflict' for e in ledger.view()['effects'])
        service.agent.authorize_execution_retry(s.id,'test-place',2)
        await place(2)
        assert all(e['validity']=='stale' for e in ledger.view()['effects'])
        assert not any(e['predicate']=='gripper_empty' for e in ledger.view()['effects'])
        await service.close()
    asyncio.run(run())


@pytest.mark.parametrize('predicate',['holding','gripper_empty'])
def test_hand_effect_expiry_in_planner_input_preserves_history(tmp_path,monkeypatch,predicate):
    async def run():
        directory=tmp_path/'memory'
        service,s,item,box,verifier=await effect_host(directory,second_goal=True)
        agent=service.agent
        ledger=agent.ledgers[s.id]
        other=ledger.active_goals()[1].item_id
        await dispatch(service,s,'place',item,box)
        verifier.predicate='placed';await dispatch(service,s,'verify',item,box)
        await dispatch(service,s,'pour',other,box)
        verifier.predicate=predicate
        verifier.subject='gripper' if predicate=='gripper_empty' else None
        await dispatch(service,s,'verify',other,box)
        original=ledger.view()
        source=original['effects'][-1]
        observation=agent.memory.evidence(source['observation_record_ids'][0])
        verification=agent.memory.evidence(source['verification_record_id'])
        assert observation.expires_at is not None and verification.expires_at is None
        now=observation.expires_at-1
        monkeypatch.setattr(time,'time',lambda:now)

        def context():
            return agent.context.build(s,[])

        def hand(packet):
            return next(effect for effect in packet['working_memory_ledger']['effects'] if effect['predicate']==predicate)

        assert agent.memory.get(observation.id)==observation
        assert hand(context().data)['validity']=='valid'

        for now in (observation.expires_at,observation.expires_at+1):
            with pytest.raises(KeyError):agent.memory.get(observation.id)
            assert agent.memory.evidence(observation.id)==observation
            assert agent.memory.evidence(verification.id)==verification
            packet=context().data
            assert hand(packet)['validity']=='stale'
            assert hand(packet)['value'] is True  # historical observation, no inferred opposite
            assert hand(packet)['observation_record_ids']==[observation.id]
            assert packet['session']['goal']==s.goal
            assert packet['working_memory_ledger']['goals']==original['goals']
            assert original['goals'][0]['status']=='verified_done'
            assert ledger.view()==original and not ledger.complete()

        class Capture:
            async def generate(self,request):
                self.request=request
                return VLMResponse((FunctionCall('wait',{'seconds':1}),))

        capture=Capture()
        await ModelPlanner(capture).decide(context())
        assert hand(json.loads(capture.request.text))['validity']=='stale'
        assert 'Historical records' in capture.request.instructions
        with pytest.raises(ToolError,match='independent verification'):
            await agent._dispatch(s,Decision('finish',{'outcome':'success','message':'too soon'}),0,20)

        await service.close()
        service,s,_,_,verifier=await effect_host(directory,second_goal=True,session_id=s.id)
        agent=service.agent
        ledger=agent.ledgers[s.id]
        assert ledger.view()==original and hand(context().data)['validity']=='stale'

        verifier.predicate=predicate
        verifier.subject='gripper' if predicate=='gripper_empty' else None
        await dispatch(service,s,'verify',other,box)
        refreshed=hand(context().data)
        assert refreshed['validity']=='valid' and refreshed['value'] is True
        assert refreshed['observation_record_ids']!=source['observation_record_ids']
        assert ledger.view()['goals']==original['goals'] and not ledger.complete()

        await dispatch(service,s,'place',other,box)
        assert hand(context().data)['validity']=='stale'
        assert ledger.view()['goals'][0]==original['goals'][0]
        verifier.predicate='placed';verifier.subject=None
        await dispatch(service,s,'verify',other,box)
        assert ledger.complete()
        await service.close()

    asyncio.run(run())


def test_context_compacts_call_history_without_dropping_goals_or_unknowns(tmp_path):
    from primitive_vla.memory import Memory
    ledger=WorkingMemoryLedger(Memory(tmp_path/'memory'),LedgerState(session_id='s',task_id='t',instruction='deliver both',
        constraints=('do not touch protected',),protected_object_ids=('protected',),scene_version='v1',source_refs=('source',),
        goals=(GoalState(item_id='a',receptacle_id='box'),GoalState(item_id='b',receptacle_id='box'))))
    for index in range(50):ledger.execution('a',f'call-{index}',False,'pour')
    view=ledger.context_view()
    assert len(ledger.view()['executions'])==50 and len(view['executions'])==1
    assert len(view['goals'])==2 and view['protected_object_ids']==['protected']
    assert view['constraints']==['do not touch protected'] and view['effects']==[]


@pytest.mark.parametrize('fault',['verification_expired','observation_expired','blob_changed','registered_ref_changed'])
def test_retention_rechecks_original_proofs_expiry_and_resource_bytes(tmp_path,fault):
    async def run():
        service,s,item,box,verifier=await effect_host(tmp_path/'memory',terminal='inside')
        verifier.resource_kind='blob';verifier.predicate='inside'
        await dispatch(service,s,'place',item,box);await dispatch(service,s,'verify',item,box)
        ledger=service.agent.ledgers[s.id];effect=ledger._current.effects[0]
        ledger._revalidate_effect(effect)
        before=ledger.view()
        if fault.endswith('_expired'):
            id=effect.verification_record_id if fault.startswith('verification') else effect.observation_record_ids[0]
            path=service.agent.memory.journal/f'{id}.json';raw=json.loads(path.read_text(encoding='utf-8'))
            raw['expires_at']=1.;path.write_text(json.dumps(raw),encoding='utf-8')
        else:
            record=service.agent.memory.evidence(effect.verification_record_id)
            ref=record.resource_refs[0]
            if fault=='blob_changed':
                (service.agent.memory.blobs/ref.uri.removeprefix('blob:')).write_bytes(b'changed evidence')
            else:
                path=service.agent.memory.references/f'{ref.id}.json'
                raw=json.loads(path.read_text(encoding='utf-8'));raw['description']='changed original ref'
                path.write_text(json.dumps(raw),encoding='utf-8')
        with pytest.raises(ValueError):ledger._revalidate_effect(effect)
        assert ledger.view()==before
        await service.close()
    asyncio.run(run())


def test_arbitrary_revision_cannot_advance_ledger(tmp_path):
    from primitive_vla.memory import Memory
    ledger=WorkingMemoryLedger(Memory(tmp_path/'memory'),LedgerState(session_id='s',task_id='t',instruction='deliver',
        constraints=(),protected_object_ids=(),scene_version='v1',source_refs=('source',),
        goals=(GoalState(item_id='cup',receptacle_id='box'),)))
    before=ledger.view()
    with pytest.raises(ValueError):ledger.advance_scene('v2',expected_parent='v1')
    assert ledger.view()==before


def test_legacy_done_flag_after_wrong_action_cannot_complete_delivery(tmp_path):
    from primitive_vla.memory import Memory
    old=LedgerState(version='task-working-memory.v2',session_id='s',task_id='t',instruction='deliver cup',
        constraints=(),protected_object_ids=(),scene_version='v1',source_refs=('synthetic:old',),
        goals=(GoalState(item_id='cup',receptacle_id='table',status='verified_done',
            execution_action='pour',execution_call_id='old-pour',verification_record_id='synthetic-old-proof'),))
    ledger=WorkingMemoryLedger(Memory(tmp_path/'memory'),old)
    assert not ledger.complete()
