"""Scripted normal/recovery chains on synthetic geometry, with synthetic operation roles/effects."""
import asyncio
import json
from pathlib import Path
import pytest
from primitive_vla.contracts import Domain,ResourceRef,ToolError
from primitive_vla.planning import Decision
from primitive_vla.tools.contracts import ToolSpec,ToolResult,Verification
from scene_memory import SceneMemory
from scene_memory.host_bridge import build_task_service
from scene_memory.working_memory import ExecutionContract,WorkingMemoryLedger,LedgerState

ROOT=Path(__file__).resolve().parents[1]
def fixture_geometry():
    """Use synthetic objects in this source distribution. No archived scene is included."""
    from test_fused_memory import fused_payload
    raw = fused_payload()
    raw["objects"] = [
        dict(raw["objects"][i % 2], object_id=f"session-a/track-{i+1:06d}",
             label="unknown", bbox_center=[float(i), 0.0, 1.0], evidence_refs=[f"fixture:{i}"])
        for i in range(8)
    ]
    return SceneMemory.from_fused_snapshot(raw, facts=[], relations=[])

class Scripted:
    def __init__(self,steps):self.steps=iter(steps);self.contexts=[]
    async def decide(self,context):
        self.contexts.append(context.data)
        return next(self.steps)

class FixtureTool:
    """No perception, robot or model: effects below are explicit test inputs."""
    def __init__(self,agent,session,domain,*,fail_once=False,conclusion='success',wrong=''):
        self.agent,self.session,self.domain=agent,session,domain
        self.fail_once,self.conclusion,self.wrong=fail_once,conclusion,wrong
    async def execute(self,args,context):
        if self.fail_once:
            self.fail_once=False
            raise ValueError('synthetic second-item grasp failure')
        if self.domain!=Domain.VERIFICATION:return ToolResult({'synthetic_fixture':True})
        ledger=self.agent.ledgers[self.session.id]
        g=next(g for g in ledger._current.goals if g.item_id==args['item_id'])
        return ToolResult({'item_id':g.item_id,'receptacle_id':g.receptacle_id if self.wrong!='destination' else 'wrong',
            'scene_version':ledger._current.scene_version if self.wrong!='scene' else 'old-scene'},
            verification=Verification(g.item_id if self.wrong!='subject' else 'other-object',self.conclusion,'synthetic independent verifier',
                (ResourceRef('fixture://verification','application/json'),) if self.wrong!='evidence' else (),
                g.execution_call_id if self.wrong!='call' else 'old-call'))
    async def cancel(self,context):return True

def register(agent,session,name,domain,**kwargs):
    provider=FixtureTool(agent,session,domain,**kwargs)
    schema={'type':'object'}
    agent.registry.register(ToolSpec(name,domain,'synthetic test input',schema,schema,'fixture'),provider)

@pytest.mark.parametrize('recovery',[False,True])
def test_normal_and_failure_recovery_through_actual_service(tmp_path,recovery):
    async def run():
        scene=fixture_geometry();a,b,box,protected=sorted(scene.objects)[:4]
        call=lambda name,item:Decision('call_tool',{'name':name,'arguments':{'item_id':item,'receptacle_id':box}})
        steps=[call('pick',a),call('place',a),call('verify',a),call('pick_fail' if recovery else 'pick',b)]
        if recovery:steps.append(call('recover',b))
        steps += [call('place',b),call('verify',b),Decision('finish',{'outcome':'success','message':'fixture complete'})]
        planner=Scripted(steps)
        service=build_task_service(planner,tmp_path/'memory')
        session=service.start('将两个已绑定归档区域用于合成装盒任务，不要碰保护对象','fixture','fixture')
        for name in ('pick','place','recover','pick_fail'):
            register(service.agent,session,name,Domain.EXECUTION,fail_once=name=='pick_fail')
        register(service.agent,session,'verify',Domain.VERIFICATION)
        service.agent.bind_task(session.id,scene,item_ids=(a,b),receptacle_id=box,protected_object_ids=(protected,),
            constraints=('不要碰保护对象',),execution_contracts=tuple(ExecutionContract(n,'place' if n=='place' else 'recover' if n=='recover' else 'pick')
            for n in ('pick','place','recover','pick_fail')),verification_tools=('verify',))
        await service.tasks[session.id]
        assert session.status=='completed'
        ledger=service.agent.ledgers[session.id]
        assert ledger.complete()
        views=[c['working_memory_ledger'] for c in planner.contexts]
        assert all(v['constraints']==['不要碰保护对象'] and v['protected_object_ids']==[protected] for v in views)
        if recovery:
            assert any([g['status'] for g in v['goals']]==['verified_done','failed_needs_recovery'] for v in views)
        # Reopen from the actual host journal/working Memory, bound to original identity.
        expected=LedgerState.model_validate_json(json.dumps(views[0]))
        from primitive_vla.memory import Memory
        reopened=WorkingMemoryLedger(Memory(tmp_path/'memory'),expected)
        assert reopened.view()==ledger.view()
        assert scene.facts==[] or not scene.facts
        await service.close()
    asyncio.run(run())

@pytest.mark.parametrize('conclusion',['failure','uncertain'])
def test_verification_non_success_never_completes(tmp_path,conclusion):
    async def run():
        scene=fixture_geometry();item,box=sorted(scene.objects)[:2]
        service=build_task_service(None,tmp_path/'memory');agent=service.agent
        session=agent.create_session('synthetic place','fixture','fixture')
        register(agent,session,'place',Domain.EXECUTION);register(agent,session,'verify',Domain.VERIFICATION,conclusion=conclusion)
        agent.bind_task(session.id,scene,item_ids=(item,),receptacle_id=box,
            execution_contracts=(ExecutionContract('place','place'),),verification_tools=('verify',))
        for name in ('place','verify'):
            await agent._dispatch(session,Decision('call_tool',{'name':name,'arguments':{'item_id':item,'receptacle_id':box}}),0,10)
        with pytest.raises(ToolError,match='verification'):
            await agent._dispatch(session,Decision('finish',{'outcome':'success','message':'done'}),0,10)
        await service.close()
    asyncio.run(run())

def test_repeated_execution_returns_original_without_invalidating_verification(tmp_path):
    async def run():
        scene=fixture_geometry();item,box=sorted(scene.objects)[:2]
        service=build_task_service(None,tmp_path/'memory');agent=service.agent
        session=agent.create_session('synthetic place','fixture','fixture')
        register(agent,session,'place',Domain.EXECUTION);register(agent,session,'verify',Domain.VERIFICATION)
        agent.bind_task(session.id,scene,item_ids=(item,),receptacle_id=box,
            execution_contracts=(ExecutionContract('place','place'),),verification_tools=('verify',))
        receipts=[]
        for name in ('place','verify','place'):
            receipts.append(await agent._dispatch(session,Decision('call_tool',{'name':name,
                'arguments':{'item_id':item,'receptacle_id':box}}),0,10))
        assert receipts[0]['call_id']==receipts[2]['call_id']
        assert agent.ledgers[session.id].complete()
        await service.close()
    asyncio.run(run())

@pytest.mark.parametrize('wrong',['destination','scene','subject','evidence','call'])
def test_independent_but_misbound_verification_does_not_unlock(tmp_path,wrong):
    async def run():
        scene=fixture_geometry();item,box=sorted(scene.objects)[:2]
        service=build_task_service(None,tmp_path/'memory');agent=service.agent
        session=agent.create_session('synthetic place','fixture','fixture')
        register(agent,session,'place',Domain.EXECUTION);register(agent,session,'verify',Domain.VERIFICATION,wrong=wrong)
        agent.bind_task(session.id,scene,item_ids=(item,),receptacle_id=box,
            execution_contracts=(ExecutionContract('place','place'),),verification_tools=('verify',))
        for name in ('place','verify'):
            await agent._dispatch(session,Decision('call_tool',{'name':name,'arguments':{'item_id':item,'receptacle_id':box}}),0,10)
        assert not agent.ledgers[session.id].complete()
        await service.close()
    asyncio.run(run())
