"""Synthetic providers on synthetic IDs: native dispatch, not robot evidence."""
import asyncio
from copy import deepcopy
from dataclasses import replace
import json

import pytest
from primitive_vla.contracts import Domain, ResourceRef, ToolError
from primitive_vla.planning import Decision
from primitive_vla.tools.contracts import ToolSpec, ToolResult
from scene_memory.host_bridge import build_task_service
from scene_memory.working_memory import ExecutionContract, GoalState, LedgerState, WorkingMemoryLedger
from test_host_task_chain import fixture_geometry
from test_ledger_effects import EffectVerifier


class Operation:
    def __init__(self):self.calls=[]
    async def execute(self,args,context):
        self.calls.append(deepcopy(args));return ToolResult({'synthetic_fixture':True})
    async def cancel(self,context):return True


class TerminalEffect(EffectVerifier):
    destination_override='keep'
    conclusion_override=None
    async def execute(self,args,context):
        result=await super().execute(args,context)
        payload=deepcopy(result.payload)
        goal=self.agent.ledgers[self.session.id].active_goals()[0]
        payload['effect']['receptacle_id']=goal.receptacle_id if self.destination_override=='keep' else self.destination_override
        verification=result.verification if self.conclusion_override is None else replace(result.verification,conclusion=self.conclusion_override)
        return ToolResult(payload,result.resource_refs,verification)


async def setup(directory,action='pour',*,region=True,terminal=None,required=None):
    scene=fixture_geometry();item,destination,protected=sorted(scene.objects)[:3]
    service=build_task_service(None,directory);agent=service.agent
    session=agent.create_session('完成已绑定动作，不要碰保护对象','fixture','fixture')
    provider=Operation();verifier=TerminalEffect(agent,session)
    verifier.predicate=terminal or ('poured' if action=='pour' else 'clean')
    # Deliberately permissive destination schema: host must enforce its own
    # bound role even when an external provider's schema omits that condition.
    schema={'type':'object','properties':{'item_id':{'type':'string'},'receptacle_id':{'type':['string','null']}},
        'required':['item_id'],'additionalProperties':False}
    agent.registry.register(ToolSpec(action,Domain.EXECUTION,'synthetic provider',schema,{'type':'object'},'fixture'),provider)
    agent.registry.register(ToolSpec('verify',Domain.VERIFICATION,'synthetic source-bound verifier',
        schema,{'type':'object'},'fixture'),verifier)
    extra={'required_action':required} if required else {}
    agent.bind_task(session.id,scene,item_ids=(item,),receptacle_id=destination if region else None,
        protected_object_ids=(protected,),constraints=('不要碰保护对象',),
        execution_contracts=(ExecutionContract(action,action),),verification_tools=('verify',),
        terminal_predicate=verifier.predicate,**extra)
    return service,session,scene,item,destination,provider,verifier


async def dispatch(agent,session,name,**args):
    return await agent._dispatch(session,Decision('call_tool',{'name':name,'arguments':args}),0,20)


def test_pour_missing_destination_is_rejected_before_router_or_ledger_change(tmp_path):
    async def run():
        service,s,_,item,_,provider,_=await setup(tmp_path/'memory')
        agent=service.agent;before=agent.ledgers[s.id].view()
        with pytest.raises(ToolError,match='role binding'):
            await dispatch(agent,s,'pour',item_id=item)
        assert not provider.calls and not agent.router.calls
        assert agent.ledgers[s.id].view()==before
        await service.close()
    asyncio.run(run())


@pytest.mark.parametrize('action,region',[('pour',True),('wipe',True),('wipe',False)])
def test_v4_decision_reaches_native_provider_and_only_verified_terminal_completes(tmp_path,action,region):
    async def run():
        from core.recovery_evaluation import RecoveryDecisionV4
        service,s,_,item,target,provider,verifier=await setup(tmp_path/'memory',action,region=region)
        agent=service.agent;ledger=agent.ledgers[s.id]
        proposal=RecoveryDecisionV4(action=action,item_id=item,
            receptacle_id=target if region else None,protected_object_ids=ledger.view()['protected_object_ids'])
        proposal.validate_bindings(item_ids=(item,),receptacle_ids=(target,) if region else (),record_ids=())
        goal=ledger.view()['goals'][0]
        assert goal['required_action']==action
        result=await dispatch(agent,s,action,**proposal.tool_arguments())
        assert result['status']=='completed' and provider.calls==[proposal.tool_arguments()]
        assert not ledger.complete() and not ledger.view()['effects']
        with pytest.raises(ToolError):
            await agent._dispatch(s,Decision('finish',{'outcome':'success','message':'too early'}),0,20)
        verified=await dispatch(agent,s,'verify',**proposal.tool_arguments())
        assert verified['status']=='completed' and ledger.complete()
        assert ledger.view()['effects'][-1]['predicate']==('poured' if action=='pour' else 'clean')
        from primitive_vla.memory import Memory
        expected=LedgerState.model_validate_json(json.dumps(ledger.view()))
        assert WorkingMemoryLedger(Memory(tmp_path/'memory'),expected).complete()
        done=await agent._dispatch(s,Decision('finish',{'outcome':'success','message':'synthetic verified'}),0,20)
        assert done['status']=='completed'
        await service.close()
    asyncio.run(run())


@pytest.mark.parametrize('action',['pour','wipe'])
@pytest.mark.parametrize('fault',['wrong_destination','protected','wrong_call','uncertain','failure'])
def test_wrong_roles_or_unqualified_proof_never_complete(tmp_path,action,fault):
    async def run():
        service,s,scene,item,target,provider,verifier=await setup(tmp_path/'memory',action)
        agent=service.agent;protected=agent.ledgers[s.id].view()['protected_object_ids'][0]
        if fault in ('wrong_destination','protected'):
            with pytest.raises(ToolError):
                await dispatch(agent,s,action,item_id=protected if fault=='protected' else item,
                    receptacle_id=target if fault=='protected' else protected)
            assert not provider.calls
        else:
            await dispatch(agent,s,action,item_id=item,receptacle_id=target)
            if fault=='wrong_call':verifier.wrong='call'
            elif fault=='uncertain':verifier.value=None
            else:verifier.value=False;verifier.conclusion_override='failure'
            await dispatch(agent,s,'verify',item_id=item,receptacle_id=target)
        assert not agent.ledgers[s.id].complete()
        await service.close()
    asyncio.run(run())


def test_clean_proof_for_wrong_region_does_not_complete_wipe(tmp_path):
    async def run():
        service,s,scene,item,target,_,verifier=await setup(tmp_path/'memory','wipe')
        verifier.destination_override=sorted(scene.objects)[-1]
        await dispatch(service.agent,s,'wipe',item_id=item,receptacle_id=target)
        await dispatch(service.agent,s,'verify',item_id=item,receptacle_id=target)
        assert not service.agent.ledgers[s.id].complete()
        assert not service.agent.ledgers[s.id].view()['effects']
        await service.close()
    asyncio.run(run())


def test_optional_region_wipe_prerequisite_resumes_original_place_goal(tmp_path):
    async def run():
        service,s,scene,item,target,_,verifier=await setup(tmp_path/'memory','wipe',terminal='placed')
        # Root stays an original placement obligation; clean is a separate prerequisite.
        agent=service.agent;cloth=sorted(scene.objects)[-1]
        trigger=await agent.observations.publish(session_id=s.id,task_id=s.task_id,source='fixture.spill',
            payload={'scene_version':scene.snapshot.map_version,'synthetic_fixture':True},
            resource_refs=(ResourceRef('fixture://spill','image/png'),))
        agent.insert_prerequisite(s.id,scene,subtask_id='wipe-before-place',instruction='先完成擦拭',
            trigger_record_id=trigger.id,goals=(GoalState(item_id=cloth,receptacle_id=None,
                required_action='wipe',terminal_predicate='clean',verification_tool='verify'),))
        verifier.predicate='clean'
        await dispatch(agent,s,'wipe',item_id=cloth)
        assert agent.ledgers[s.id].view()['current_goal_item_id']==cloth
        await dispatch(agent,s,'verify',item_id=cloth)
        view=agent.ledgers[s.id].view()
        assert view['active_subtask_id'] is None and view['current_goal_item_id']==item
        assert view['goals'][0]['required_action']=='place' and not agent.ledgers[s.id].complete()
        await service.close()
    asyncio.run(run())


@pytest.mark.parametrize('required,terminal',[('place','poured'),('pour','placed'),('wipe','placed'),('pour','clean')])
def test_explicit_terminal_action_mismatch_is_rejected_at_binding(tmp_path,required,terminal):
    async def run():
        with pytest.raises(ValueError,match='action, terminal'):
            await setup(tmp_path/'memory','pour',terminal=terminal,required=required)
    asyncio.run(run())


@pytest.mark.parametrize('action',['pour','place'])
def test_only_wipe_clean_goals_can_omit_the_destination(action):
    with pytest.raises(ValueError):
        GoalState(item_id='item',receptacle_id=None,required_action=action,
            terminal_predicate='poured' if action=='pour' else 'placed')
