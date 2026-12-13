"""T12 engineering fixtures on synthetic IDs; no real water, model or robot."""
import asyncio,json
import pytest
from primitive_vla.contracts import Domain,ResourceRef,ToolError
from primitive_vla.planning import Decision
from primitive_vla.tools.contracts import ToolSpec,ToolResult,Verification
from scene_memory.host_bridge import build_task_service
from scene_memory.working_memory import ExecutionContract,GoalState,LedgerState,WorkingMemoryLedger
from test_host_task_chain import fixture_geometry

class T12Fixture:
    def __init__(self,agent,session,verification=False):
        self.agent,self.session,self.is_verification=agent,session,verification
        self.conclusion='success';self.wrong_call=False
    async def execute(self,args,context):
        if not self.is_verification:return ToolResult({'synthetic_fixture':True})
        ledger=self.agent.ledgers[self.session.id]
        g=next(g for g in ledger.active_goals() if g.item_id==args['item_id'])
        return ToolResult({'item_id':g.item_id,'receptacle_id':g.receptacle_id,
            'scene_version':ledger._current.scene_version,'synthetic_fixture':True},
            verification=Verification(g.item_id,self.conclusion,'synthetic clean/returned or delivered check',
                (ResourceRef('fixture://T12/verification','application/json'),),
                'stale-call' if self.wrong_call else g.execution_call_id))
    async def cancel(self,context):return True

async def setup(directory):
    scene=fixture_geometry();cup,destination,protected,cloth,table=sorted(scene.objects)[:5]
    service=build_task_service(None,directory);agent=service.agent
    session=agent.create_session('倒水后送杯，遇水渍先清理，不要碰保护对象','fixture','fixture')
    checks={}
    for name,domain in [('O15',Domain.EXECUTION),('O01',Domain.EXECUTION),('O16',Domain.EXECUTION),
                        ('O02',Domain.EXECUTION),('verify_clean',Domain.VERIFICATION),('verify_delivery',Domain.VERIFICATION)]:
        provider=T12Fixture(agent,session,domain==Domain.VERIFICATION)
        agent.registry.register(ToolSpec(name,domain,'synthetic T12 fixture',{'type':'object'},
            {'type':'object'},'fixture'),provider);checks[name]=provider
    agent.bind_task(session.id,scene,item_ids=(cup,),receptacle_id=destination,
        protected_object_ids=(protected,),constraints=('不要碰保护对象',),
        execution_contracts=tuple(ExecutionContract(n,a) for n,a in
            [('O15','pour'),('O01','pick'),('O16','wipe'),('O02','place')]),
        verification_tools=('verify_clean','verify_delivery'))
    initial=LedgerState.model_validate_json(json.dumps(agent.ledgers[session.id].view()))
    observation=await agent.observations.publish(session_id=session.id,task_id=session.task_id,
        source='fixture.T12.camera',payload={'scene_version':scene.snapshot.map_version,
            'water_present':True,'synthetic_fixture':True},
        resource_refs=(ResourceRef('fixture://T12/spill','image/png'),),significant=True)
    args={'subtask_id':'T12-clean','instruction':'先擦净水渍并将抹布放回，再继续送杯',
        'trigger_record_id':observation.id,
        'goals':(GoalState(item_id=cloth,receptacle_id=table,required_action='place',verification_tool='verify_clean'),)}
    return service,session,scene,(cup,destination,protected,cloth,table),checks,args,initial

async def call(agent,session,name,item,destination):
    return await agent._dispatch(session,Decision('call_tool',{'name':name,
        'arguments':{'item_id':item,'receptacle_id':destination}}),0,20)

def test_t12_insert_clean_verify_and_resume_original_delivery(tmp_path):
    async def run():
        service,s,scene,(cup,destination,protected,cloth,table),checks,args,initial=await setup(tmp_path/'memory')
        agent=service.agent;ledger=agent.ledgers[s.id]
        await call(agent,s,'O15',cup,destination)
        agent.insert_prerequisite(s.id,scene,**args)
        assert ledger.view()['suspended_goal_ids']==[cup]
        assert ledger.view()['current_goal_item_id']==cloth
        assert agent.context.build(s,[]).data['working_memory_ledger']['current_goal_item_id']==cloth
        with pytest.raises(ToolError,match='active task'):
            await call(agent,s,'O02',cup,destination)
        for name in ('O01','O16'):await call(agent,s,name,cloth,table)
        await call(agent,s,'verify_clean',cloth,table)
        assert ledger.view()['active_subtask_id']=='T12-clean'  # wiping alone did not return the cloth
        await call(agent,s,'O02',cloth,table)
        for conclusion,wrong in [('uncertain',False),('success',True)]:
            checks['verify_clean'].conclusion=conclusion;checks['verify_clean'].wrong_call=wrong
            await call(agent,s,'verify_clean',cloth,table)
            assert ledger.view()['active_subtask_id']=='T12-clean'
        checks['verify_clean'].conclusion='success';checks['verify_clean'].wrong_call=False
        await call(agent,s,'verify_clean',cloth,table)
        view=ledger.view()
        assert view['active_subtask_id'] is None and view['suspended_goal_ids']==[]
        assert view['current_goal_item_id']==cup and not ledger.complete()
        assert agent.context.build(s,[]).data['working_memory_ledger']['current_goal_item_id']==cup
        assert view['subtasks'][0]['status']=='verified_done'
        assert view['instruction']==s.goal and view['constraints']==['不要碰保护对象']
        assert view['protected_object_ids']==[protected] and view['goals'][0]['status']=='in_progress'
        await call(agent,s,'O02',cup,destination);await call(agent,s,'verify_delivery',cup,destination)
        assert ledger.complete()
        from primitive_vla.memory import Memory
        assert WorkingMemoryLedger(Memory(tmp_path/'memory'),initial).view()==ledger.view()
        await agent._dispatch(s,Decision('finish',{'outcome':'success','message':'synthetic T12 done'}),0,20)
        assert s.status=='completed' and not scene.facts
        await service.close()
    asyncio.run(run())

@pytest.mark.parametrize('bad',['task','scene','no_evidence','protected','duplicate','nested'])
def test_invalid_prerequisite_never_unblocks_original_task(tmp_path,bad):
    async def run():
        service,s,scene,ids,checks,args,initial=await setup(tmp_path/'memory')
        agent=service.agent;ledger=agent.ledgers[s.id]
        if bad in ('task','scene','no_evidence'):
            original=agent.memory.evidence(args['trigger_record_id'])
            from dataclasses import replace
            changed=replace(original,id='wrong-trigger',task_id='other-task' if bad=='task' else s.task_id,
                payload={**original.payload,'scene_version':'stale'} if bad=='scene' else original.payload,
                resource_refs=() if bad=='no_evidence' else original.resource_refs)
            agent.memory.write(changed);args={**args,'trigger_record_id':changed.id}
        elif bad=='protected':
            args={**args,'goals':(GoalState(item_id=ids[2],receptacle_id=ids[4],required_action='place',verification_tool='verify_clean'),)}
        else:
            agent.insert_prerequisite(s.id,scene,**args)
            if bad=='nested':args={**args,'subtask_id':'nested'}
        before=ledger.view()
        with pytest.raises((ValueError,ToolError)):agent.insert_prerequisite(s.id,scene,**args)
        assert ledger.view()==before
        if before['active_subtask_id']:
            with pytest.raises(ToolError):await call(agent,s,'O02',ids[0],ids[1])
        await service.close()
    asyncio.run(run())

def test_suspended_state_reopens_and_completed_is_not_verification(tmp_path):
    async def run():
        service,s,scene,ids,checks,args,initial=await setup(tmp_path/'memory')
        service.agent.insert_prerequisite(s.id,scene,**args)
        await call(service.agent,s,'O02',ids[3],ids[4])
        ledger=service.agent.ledgers[s.id]
        from primitive_vla.memory import Memory
        reopened=WorkingMemoryLedger(Memory(tmp_path/'memory'),initial)
        assert reopened.view()==ledger.view() and not reopened.complete()
        assert reopened.view()['active_subtask_id']=='T12-clean'
        with pytest.raises(ToolError,match='verification'):
            await service.agent._dispatch(s,Decision('finish',{'outcome':'success','message':'too soon'}),0,20)
        await service.close()
    asyncio.run(run())
