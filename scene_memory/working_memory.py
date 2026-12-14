"""Persistent task view and independent completion policy on the read-only host."""
from dataclasses import asdict, dataclass, replace
import json
import time
from hashlib import sha256
from math import inf, isfinite, nextafter
from pathlib import Path
from urllib.parse import urlparse,unquote
from typing import TYPE_CHECKING, Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator
from primitive_vla.contracts import Domain, Failure, Record, ToolError, new_id
from primitive_vla.planning.base import PlanningContext
from primitive_vla.runtime.agent import Agent
from .brain_skills import (DEFAULT_ATTEMPT_IMAGE_CONTRACTS, SUMMARIZE_ATTEMPT_TOOL,
                           AttemptImageContract, SummarizeAttemptTool, _resolve_execution_image_roles,
                           _task_journal)

if TYPE_CHECKING:
    from .box_handoff import BoxHandoffGate
    from .household_first_chain import HouseholdChain

SOURCE='go2.working_memory'
_TERMINAL_EXECUTIONS = frozenset(('completed', 'failed', 'cancelled'))
ExecutionAction=Literal['pick','place','recover','pour','wipe','push','navigate']
EXECUTION_ACTIONS=frozenset(('pick','place','recover','pour','wipe','push','navigate'))
EffectPredicate=Literal['inside','placed','poured','clean','holding','gripper_empty','passage_available']
_ACTION_TERMINALS={'pour':'poured','wipe':'clean'}
_HAND_PREDICATES=('holding','gripper_empty')
_HAND_STATE_INSTRUCTIONS=(
    '\nFor current hand state, use only holding or gripper_empty in working_memory_ledger.effects '
    'with validity="valid". Otherwise the corresponding current state is unknown. '
    'Historical records and retrieved evidence describe past observations.'
)

class GoalState(BaseModel):
    model_config=ConfigDict(extra='forbid',strict=True,frozen=True)
    item_id:str=Field(min_length=1)
    receptacle_id:str|None=Field(min_length=1)
    status:Literal['pending','in_progress','failed_needs_recovery','verified_done']='pending'
    execution_call_id:str|None=None
    verification_record_id:str|None=None
    required_action:ExecutionAction|None=None
    execution_action:ExecutionAction|None=None
    verification_tool:str|None=None
    terminal_predicate:EffectPredicate|None=None

    @model_validator(mode='after')
    def optional_wipe_region(self):
        if self.receptacle_id is None and (self.required_action!='wipe' or self.terminal_predicate!='clean'):
            raise ValueError('only an explicit wipe/clean goal may omit its target region')
        return self

class ExecutionState(BaseModel):
    model_config=ConfigDict(extra='forbid',strict=True,frozen=True)
    item_id:str
    call_id:str|None
    action:ExecutionAction|None
    status:Literal['started','running','completed','failed','cancelled','stop_unconfirmed']
    scene_version:str
    scope:str='root'

class EffectState(BaseModel):
    """A scoped proposition admitted by the host, never an action recommendation."""
    model_config=ConfigDict(extra='forbid',strict=True,frozen=True,allow_inf_nan=False)
    predicate:EffectPredicate
    subject_id:str=Field(min_length=1)
    receptacle_id:str|None=None
    value:bool|None
    related_call_id:str=Field(min_length=1)
    verification_record_id:str=Field(min_length=1)
    observation_record_ids:tuple[str,...]=()
    scene_version:str=Field(min_length=1)
    source_refs:tuple[str,...]=Field(min_length=1)
    observed_at:float|None=None
    validity:Literal['valid','stale','conflict','unknown']='valid'
    scope:str='root'
    admission:Literal['predicate','legacy-terminal']='predicate'
    source_scene_version:str|None=None

class _EffectClaim(BaseModel):
    model_config=ConfigDict(extra='forbid',strict=True,frozen=True,allow_inf_nan=False)
    predicate:EffectPredicate
    subject_id:str=Field(min_length=1)
    receptacle_id:str|None=None
    value:bool|None
    observation_record_ids:tuple[str,...]=Field(min_length=1)

class PrerequisiteState(BaseModel):
    model_config=ConfigDict(extra='forbid',strict=True,frozen=True)
    subtask_id:str=Field(min_length=1)
    instruction:str=Field(min_length=1)
    trigger_record_id:str=Field(min_length=1)
    source_refs:tuple[str,...]
    goals:tuple[GoalState,...]
    status:Literal['active','awaiting_observation','verified_done']='active'
    post_observation_source:str|None=None
    completion_observation_record_id:str|None=None

class LedgerState(BaseModel):
    model_config=ConfigDict(extra='forbid',strict=True,frozen=True)
    version:Literal['task-working-memory.v1','task-working-memory.v2','task-working-memory.v3']='task-working-memory.v3'
    session_id:str
    task_id:str
    instruction:str
    constraints:tuple[str,...]
    protected_object_ids:tuple[str,...]
    scene_version:str
    source_refs:tuple[str,...]
    goals:tuple[GoalState,...]
    subtasks:tuple[PrerequisiteState,...]=()
    active_subtask_id:str|None=None
    suspended_goal_ids:tuple[str,...]=()
    current_goal_item_id:str|None=None
    executions:tuple[ExecutionState,...]=()
    effects:tuple[EffectState,...]=()
    base_map_version:str|None=None
    scene_transitions:tuple[dict,...]=()

def _state(data):
    return LedgerState.model_validate_json(json.dumps(data,ensure_ascii=False,allow_nan=False))

def _implicit_command(scene_version,scope,name,item_id):
    role_key=json.dumps((scene_version,scope,name,item_id),ensure_ascii=False)
    return 'implicit:'+sha256(role_key.encode()).hexdigest()

def _check_resource(memory,ref,*,synthetic):
    json.dumps(ref,allow_nan=False)
    if asdict(memory.get_resource(ref['id']))!=ref:raise ValueError('registered resource differs from original proof')
    uri=ref['uri'];parsed=urlparse(uri)
    if parsed.scheme in ('fixture','synthetic'):
        if not synthetic:raise ValueError('fixture provenance must be explicit')
    elif parsed.scheme=='blob':
        raw=memory.read_resource(ref['id'])
        if sha256(raw).hexdigest()!=uri.removeprefix('blob:'):raise ValueError('effect resource bytes changed')
        digest=ref.get('metadata',{}).get('sha256')
        if digest is not None and sha256(raw).hexdigest()!=digest:raise ValueError('effect resource SHA differs')
    elif parsed.scheme=='file' and not parsed.netloc:
        name=unquote(parsed.path)
        if len(name)>2 and name[0]=='/' and name[2]==':':name=name[1:]
        path=Path(name)
        if not path.is_absolute() or str(path).startswith('\\\\'):raise ValueError('local resource required')
        if sha256(path.read_bytes()).hexdigest()!=ref.get('metadata',{}).get('sha256'):
            raise ValueError('effect resource bytes changed')
    else:raise ValueError('no unresolved external effect resources')

@dataclass(frozen=True)
class ExecutionContract:
    tool_name:str
    action:ExecutionAction
    prerequisite_only:bool=False
    box_handoff_gate:"BoxHandoffGate | None"=None
    household:"HouseholdChain | None"=None

class WorkingMemoryLedger:
    """Persist through the host Memory journal; no second executor or service."""
    def __init__(self,memory,expected:LedgerState):
        self.memory=memory
        previous=self._original(_task_journal(memory,expected.session_id,expected.task_id))
        self._record=previous
        self._current=_state(previous.payload) if previous else expected
        identity=lambda s:(s.session_id,s.task_id,s.instruction,s.constraints,s.protected_object_ids,
                           s.scene_version,s.source_refs,tuple((g.item_id,g.receptacle_id,
                               g.terminal_predicate or 'placed',g.required_action or 'place') for g in s.goals))
        if identity(self._current)!=identity(expected):raise ValueError('working memory task/source binding changed')
        if not previous:self._save(expected)

    @staticmethod
    def _original(records):
        return next((r for r in reversed(records) if r.source==SOURCE and r.domain==Domain.PLANNING
                     and r.event_type=='task_working_memory' and r.status=='recorded'),None)

    def check_original(self, records):
        original=self._original(records)
        if original is None or _state(original.payload)!=self._current:
            raise ValueError('working memory differs from immutable task journal')

    def _save(self,state):
        goals=next(s.goals for s in state.subtasks if s.subtask_id==state.active_subtask_id) if state.active_subtask_id else state.goals
        state=state.model_copy(update={'version':'task-working-memory.v3',
            'current_goal_item_id':next((g.item_id for g in goals if g.status!='verified_done'),None)})
        checked=_state(state.model_dump(mode='json'))
        record=Record(checked.session_id,checked.task_id,SOURCE,Domain.PLANNING,
            'task_working_memory','recorded',checked.model_dump(mode='json'),lifetime='long')
        if self._record is not None and record.timestamp<=self._record.timestamp:
            record=replace(record,timestamp=nextafter(self._record.timestamp,inf))
        try:
            self.memory.write(record)
        except OSError as error:
            # An unavailable projection must not roll back a durable decision.
            try:
                original=self.memory.evidence(record.id)
            except KeyError:
                raise error
            if original!=record:
                raise
        self._current=checked
        self._record=record

    def view(self):return self._current.model_dump(mode='json')

    def context_view(self):
        """Keep goals/unknowns/provenance, omit repeated historical entries only."""
        value=self.view();latest={}
        for entry in value['executions']:
            latest[entry['item_id']]=entry
        value['executions']=list(latest.values())
        current={}
        for effect in value['effects']:
            # Native record anchors resolve full resource/lineage references via
            # evidence_get; keep those bytes in the journal, not repeated here.
            effect['source_refs']=[effect['verification_record_id']]
            for key in ('observed_at','source_scene_version'):
                if effect[key] is None:effect.pop(key)
            if effect['admission']=='predicate':effect.pop('admission')
            current[(effect['predicate'],effect['subject_id'],effect['receptacle_id'])]=effect
        value['effects']=list(current.values())
        # Complete immutable event history remains in the ledger's native journal.
        if value['scene_transitions']:value['scene_transitions']=value['scene_transitions'][-1:]
        return value

    def active_goals(self):
        return (next(s.goals for s in self._current.subtasks if s.subtask_id==self._current.active_subtask_id)
                if self._current.active_subtask_id else self._current.goals)

    def insert_prerequisite(self,subtask):
        if (self._current.active_subtask_id or len(self._current.subtasks)>=8
                or any(s.subtask_id==subtask.subtask_id or s.trigger_record_id==subtask.trigger_record_id
                       for s in self._current.subtasks)):
            raise ValueError('one active prerequisite; duplicate/reused trigger or eight-subtask budget exhausted')
        if self.complete():raise ValueError('original task already complete')
        self._save(self._current.model_copy(update={'version':'task-working-memory.v3',
            'subtasks':self._current.subtasks+(subtask,),'active_subtask_id':subtask.subtask_id,
            'suspended_goal_ids':tuple(g.item_id for g in self._current.goals if g.status!='verified_done')}))

    def _update_active_goals(self,goals,*,state=None):
        current=state or self._current
        if current.active_subtask_id:
            done=all(g.status=='verified_done' and g.verification_record_id for g in goals)
            active=next(s for s in current.subtasks if s.subtask_id==current.active_subtask_id)
            waiting=done and active.post_observation_source is not None
            subtasks=tuple(s.model_copy(update={'goals':goals,
                'status':'awaiting_observation' if waiting else 'verified_done' if done else 'active'})
                if s.subtask_id==current.active_subtask_id else s for s in current.subtasks)
            current=current.model_copy(update={'subtasks':subtasks,
                'active_subtask_id':None if done and not waiting else current.active_subtask_id,
                'suspended_goal_ids':() if done and not waiting else current.suspended_goal_ids})
        else:current=current.model_copy(update={'goals':goals})
        self._save(current)

    def execution(self,item_id,call_id,failed,action=None,*,status=None):
        if action is not None and action not in EXECUTION_ACTIONS:raise ValueError('unknown execution action')
        scope=self._current.active_subtask_id or 'root'
        entry=ExecutionState(item_id=item_id,call_id=call_id,action=action,
            status=status or ('started' if call_id is None else 'failed' if failed else 'completed'),
            scene_version=self._current.scene_version,scope=scope)
        effects=tuple(e.model_copy(update={'validity':'stale'})
            if e.validity in ('valid','unknown','conflict') and (e.subject_id==item_id or e.predicate in _HAND_PREDICATES)
            else e for e in self._current.effects)
        state=self._current.model_copy(update={'executions':self._current.executions+(entry,),'effects':effects})
        goals=tuple(g.model_copy(update={'status':'failed_needs_recovery' if failed else 'in_progress',
            'execution_call_id':call_id,'execution_action':action,'verification_record_id':None}) if g.item_id==item_id else g
            for g in self.active_goals())
        self._update_active_goals(goals,state=state)

    def reconcile_execution(self, start, status):
        """Change only this invocation; an old terminal cannot retake the current goal."""
        binding=start.payload['task_execution']
        current=self._current
        entry=next((e for e in current.executions if e.call_id==start.call_id),None)
        if entry is None:
            if (binding['scene_version']!=current.scene_version
                    or binding['scope']!=(current.active_subtask_id or 'root')
                    or not any(g.item_id==binding['item_id'] for g in self.active_goals())):
                raise ValueError('unaccounted execution outside the current task binding')
            self.execution(binding['item_id'],start.call_id,status not in ('running','completed'),
                           binding['action'],status=status)
            return
        identity=(entry.item_id,entry.action,entry.scene_version,entry.scope)
        if identity!=tuple(binding[k] for k in ('item_id','action','scene_version','scope')):
            raise ValueError('execution binding differs from native call')
        if entry.status==status:
            return
        if entry.status in _TERMINAL_EXECUTIONS:
            raise ValueError('native terminal differs from the ledger')
        entries=tuple(e.model_copy(update={'status':status}) if e.call_id==start.call_id else e
                      for e in current.executions)
        state=current.model_copy(update={'executions':entries})
        if entry.scope==(current.active_subtask_id or 'root') and entry.scene_version==current.scene_version:
            goals=tuple(g.model_copy(update={'status':'in_progress' if status in ('running','completed')
                                            else 'failed_needs_recovery'})
                        if g.execution_call_id==start.call_id and g.verification_record_id is None else g
                        for g in self.active_goals())
            self._update_active_goals(goals,state=state)
        else:
            self._save(state)

    def verification(self,record,item_id):
        """Legacy terminal proof only; an unrelated last action cannot complete it."""
        goal=next((g for g in self.active_goals() if g.item_id==item_id),None)
        if (goal and goal.terminal_predicate=='placed' and goal.execution_action==(goal.required_action or 'place')):
            return self.record_effect(EffectState(predicate='placed',subject_id=item_id,receptacle_id=goal.receptacle_id,
                value=True,related_call_id=goal.execution_call_id,verification_record_id=record.id,
                scene_version=self._current.scene_version,source_refs=(record.id,),
                scope=self._current.active_subtask_id or 'root',admission='legacy-terminal'))
        goals=tuple(g.model_copy(update={'status':'verified_done','verification_record_id':record.id})
                    if (g.item_id==item_id and g.terminal_predicate is None
                        and g.execution_action==(g.required_action or 'place')) else g for g in self.active_goals())
        self._update_active_goals(goals)

    def record_effect(self,effect:EffectState):
        """Consume a host-admitted proposition, not arbitrary Tool.completed."""
        checked=EffectState.model_validate(effect.model_dump(mode='python'))
        if checked.scene_version!=self._current.scene_version:raise ValueError('effect scene differs')
        key=lambda e:(e.predicate,e.subject_id,e.receptacle_id)
        existing=self._current.effects
        if any(e.verification_record_id==checked.verification_record_id and key(e)==key(checked) for e in existing):
            return False
        conflict=any(key(e)==key(checked) and e.validity in ('valid','conflict')
            and e.related_call_id==checked.related_call_id and e.value is not None and checked.value is not None
            and e.value!=checked.value for e in existing)
        if checked.value is None:checked=checked.model_copy(update={'validity':'unknown'})
        if conflict:checked=checked.model_copy(update={'validity':'conflict'})
        effects=tuple(e.model_copy(update={'validity':'conflict' if conflict else 'stale'})
            if key(e)==key(checked) and e.validity in ('valid','conflict') and (conflict or checked.value is None)
            else e for e in existing)+(checked,)
        state=self._current.model_copy(update={'effects':effects})
        goals=[]
        for g in self.active_goals():
            matches=(checked.subject_id==g.item_id and checked.receptacle_id==g.receptacle_id
                and checked.predicate==(g.terminal_predicate or 'placed')
                and checked.related_call_id==g.execution_call_id
                and g.execution_action==(g.required_action or 'place'))
            # Legacy place contracts can accept a declared placement proposition.
            matches=matches or (g.terminal_predicate is None and checked.predicate=='placed'
                and checked.subject_id==g.item_id and checked.receptacle_id==g.receptacle_id
                and checked.related_call_id==g.execution_call_id and g.execution_action==(g.required_action or 'place'))
            if matches:
                done=checked.validity=='valid' and checked.value is True
                g=g.model_copy(update={'status':'verified_done' if done else 'in_progress',
                    'verification_record_id':checked.verification_record_id if done else None})
            goals.append(g)
        self._update_active_goals(tuple(goals),state=state)
        return True

    def complete(self):
        return (not self._current.active_subtask_id and bool(self._current.goals)
                and all(s.status=='verified_done' for s in self._current.subtasks)
                and all(g.status=='verified_done' and g.verification_record_id
                    and g.execution_action==(g.required_action or 'place')
                    and (g.required_action not in _ACTION_TERMINALS
                        or g.terminal_predicate==_ACTION_TERMINALS[g.required_action])
                    and (g.terminal_predicate is None or any(e.predicate==g.terminal_predicate
                        and e.subject_id==g.item_id and e.receptacle_id==g.receptacle_id and e.value is True
                        and e.validity=='valid' and e.scene_version==self._current.scene_version
                        and e.verification_record_id==g.verification_record_id for e in self._current.effects))
                    for g in self._current.goals))

    def hold_box_goal(self, goal, record, *, failed):
        """Retain the inconclusive/failed physical review for this exact attempt."""
        effects=tuple(e.model_copy(update={'validity':'stale'})
            if e.subject_id==goal.item_id and e.related_call_id==goal.execution_call_id and e.validity=='valid'
            else e for e in self._current.effects)
        updated=goal.model_copy(update={'status':'failed_needs_recovery' if failed else 'in_progress',
                                        'verification_record_id':record.id})
        self._update_active_goals(tuple(updated if g==goal else g for g in self.active_goals()),
                                  state=self._current.model_copy(update={'effects':effects}))

    def prepare_scene_advance(self,child,*,expected_parent,retain_effect_ids=()):
        """Validate one real B-owned child, producing a detached pending ledger state."""
        from scene_memory import SceneMemory
        state=self._current
        if not isinstance(child,SceneMemory):raise ValueError('genuine derived SceneMemory required, not a version string')
        if expected_parent!=state.scene_version:raise ValueError('ledger parent revision changed')
        if state.active_subtask_id:raise ValueError('pending prerequisite authorization must be resolved before scene publication')
        from .task_effect.evolution import validate_child
        transition=validate_child(child,session_id=state.session_id,task_id=state.task_id,revision=child.snapshot.map_version)
        if (transition.parent_version!=expected_parent or child._parent_scene.snapshot.map_version!=expected_parent
                or transition.base_map_version!=(state.base_map_version or expected_parent)
                or child._native_memory.directory.resolve()!=self.memory.directory.resolve()):
            raise ValueError('ledger requires a direct same-store/base-map parent transition')
        if any(t['event_id']==transition.event_id for t in state.scene_transitions):raise ValueError('scene event already applied')
        latest=[e for e in state.executions if e.item_id in transition.updated_object_ids and e.call_id is not None]
        if (not latest or latest[-1].call_id!=transition.related_call_id or latest[-1].status!='completed'
                or latest[-1].scene_version!=expected_parent or latest[-1].action!='place'):
            raise ValueError('scene transition is not the ledger current place execution')
        all_goals=state.goals+tuple(g for subtask in state.subtasks for g in subtask.goals)
        if any(i not in child.objects for g in all_goals for i in (g.item_id,g.receptacle_id)):
            raise ValueError('transition lost original role objects')
        if any(i not in child.objects for i in state.protected_object_ids):raise ValueError('transition lost protection')
        for identifier in (transition.execution_record_id,transition.observation_record_id,transition.verification_record_id):
            r=self.memory.evidence(identifier)
            if (r.session_id,r.task_id)!=(state.session_id,state.task_id):raise ValueError('foreign transition source')
        if type(retain_effect_ids) is not tuple or len(set(retain_effect_ids))!=len(retain_effect_ids):
            raise ValueError('explicit unique retained Verification IDs required')
        requested=set(retain_effect_ids);retained=set();effects=[]
        for effect in state.effects:
            covered=(effect.predicate=='inside' and effect.subject_id in transition.updated_object_ids
                and effect.verification_record_id==transition.verification_record_id
                and effect.related_call_id==transition.related_call_id and effect.admission=='predicate')
            carry=(effect.verification_record_id in requested and effect.predicate in ('inside','placed')
                and effect.subject_id not in transition.updated_object_ids and effect.receptacle_id not in transition.updated_object_ids
                and effect.admission=='predicate')
            keep=(covered or carry) and effect.validity=='valid' and effect.scene_version==expected_parent
            if keep:self._revalidate_effect(effect)
            if carry and keep:retained.add(effect.verification_record_id)
            effects.append(effect.model_copy(update={'scene_version':transition.scene_version,
                'source_scene_version':effect.source_scene_version or effect.scene_version}) if keep else
                effect.model_copy(update={'validity':'stale'}) if effect.validity in ('valid','unknown','conflict') else effect)
        if requested!=retained:raise ValueError('retention not covered by unaffected predicate evidence')
        def revise(goal):
            if goal.status!='verified_done':return goal
            valid=any(e.verification_record_id==goal.verification_record_id and e.validity=='valid'
                and e.scene_version==transition.scene_version for e in effects)
            return goal if valid else goal.model_copy(update={'status':'in_progress','verification_record_id':None})
        entry={**asdict(transition),'retained_effect_ids':list(retain_effect_ids)}
        refs=tuple(sorted(set(state.source_refs)|{ref for g in state.goals for i in (g.item_id,g.receptacle_id)
            for ref in child.describe(i).evidence_refs}|{ref for i in state.protected_object_ids for ref in child.describe(i).evidence_refs}))
        return _state(state.model_copy(update={'scene_version':transition.scene_version,'source_refs':refs,
            'base_map_version':transition.base_map_version,'effects':tuple(effects),
            'goals':tuple(revise(g) for g in state.goals),
            # Closed prerequisite goals remain historical achievements; their
            # effects above can still become stale and grant no new authorization.
            'subtasks':state.subtasks,
            'scene_transitions':state.scene_transitions+(entry,)}).model_dump(mode='json'))

    def _revalidate_effect(self,effect):
        """An explicit retention request never extends expired or changed proof."""
        state=self._current;now=time.time()
        record=self.memory.evidence(effect.verification_record_id)
        records=[record]+[self.memory.evidence(i) for i in effect.observation_record_ids]
        if not effect.observation_record_ids:raise ValueError('effect retention requires original observations')
        for original in records:
            if ((original.session_id,original.task_id)!=(state.session_id,state.task_id)
                    or original.expires_at is not None and original.expires_at<=now
                    or not 0<=now-original.timestamp<=300):
                raise ValueError('retained effect proof expired or belongs to another task')
        payload=record.payload['result']['payload'];verification=record.payload['result']['verification']
        claim=_EffectClaim.model_validate_json(json.dumps(payload['effect'],allow_nan=False))
        origin=effect.source_scene_version or effect.scene_version
        if (record.domain!=Domain.VERIFICATION or record.status!='completed'
                or verification['subject']!=effect.subject_id or verification['related_call_id']!=effect.related_call_id
                or verification['conclusion']!='success' or payload.get('scene_version')!=origin
                or (claim.predicate,claim.subject_id,claim.receptacle_id,claim.value,claim.observation_record_ids)!=
                   (effect.predicate,effect.subject_id,effect.receptacle_id,effect.value,effect.observation_record_ids)):
            raise ValueError('retained proposition differs from original Verification')
        proof={ref['id']:ref for ref in verification['evidence']}
        native={ref.id:asdict(ref) for ref in record.resource_refs}
        if not proof or any(native.get(k)!=v for k,v in proof.items()):raise ValueError('retained Verification evidence differs')
        for ref in proof.values():_check_resource(self.memory,ref,synthetic=payload.get('synthetic_fixture') is True or payload.get('origin')=='synthetic')
        executions=self.memory.search(filters={'session_id':state.session_id,'task_id':state.task_id,
            'call_id':effect.related_call_id,'domain':Domain.EXECUTION},limit=100)
        execution=next((r for r in executions if r.event_type=='tool_finished' and r.status=='completed'),None)
        if execution is None or execution.timestamp>record.timestamp:raise ValueError('retained execution proof missing')
        for obs in records[1:]:
            related=obs.payload.get('related_call_id')
            if 'li_effect_case' in obs.payload:
                from .task_effect import judge_case
                case=obs.payload['li_effect_case'];ctx=case['task_context'];related=ctx['action']['call_id']
                if (ctx['session_id']!=state.session_id or ctx['task_id']!=state.task_id
                        or ctx['scene_version']!=origin or payload.get('li_verdict')!=judge_case(case)
                        or ctx['map_version']!=(state.base_map_version or origin)
                        or effect.predicate!='inside' or effect.subject_id!=ctx['action']['object_id']
                        or effect.receptacle_id!=ctx['box_object_id']):
                    raise ValueError('retained Li observation differs')
            if (obs.domain!=Domain.STATE or obs.event_type!='observation' or obs.payload.get('scene_version')!=origin or related!=effect.related_call_id
                    or not execution.timestamp<obs.timestamp<=record.timestamp
                    or not {ref.id for ref in obs.resource_refs}&proof.keys()):
                raise ValueError('retained observation/call/source differs')
            if any(proof[ref.id]!=asdict(ref) for ref in obs.resource_refs if ref.id in proof):
                raise ValueError('retained observation resources changed')

    def advance_scene(self,child,*,expected_parent,retain_effect_ids=()):
        candidate=self.prepare_scene_advance(child,expected_parent=expected_parent,retain_effect_ids=retain_effect_ids)
        self._save(candidate)
        return child.transition

def attach_context_block(context: PlanningContext, key: str, value: dict) -> PlanningContext:
    """Keep native turns and images, and expose the task block in their transport."""
    data = {**context.data, key: value}
    messages = getattr(context, 'messages', ())
    if not messages:
        return replace(context, data=data)
    from primitive_vla.vlm import Message

    text = json.dumps({key: value}, ensure_ascii=False, allow_nan=False)
    return replace(context, data=data, messages=messages + ((Message('user', text), ()),))


def _hand_effect_validity(memory,effect,task_scope,now):
    """Use original evidence deadlines without changing saved propositions."""
    if not effect['observation_record_ids']:
        return 'unknown'
    try:
        for identifier in (effect['verification_record_id'],*effect['observation_record_ids']):
            record=memory.evidence(identifier)
            deadline=record.expires_at
            if ((record.session_id,record.task_id)!=task_scope
                    or deadline is not None and not isfinite(deadline)):
                return 'unknown'
            if deadline is not None and deadline<=now:
                return 'stale'
    except (KeyError,OSError,TypeError,ValueError):
        return 'unknown'
    return 'valid'

def _attached_execution_images(context, session, memory):
    """Describe the attachments the native builder actually selected."""
    aliases={v['resource_id']: k for k,v in getattr(session,'image_references',{}).items()}
    originals={}
    lineage=[]
    for image in getattr(context,'image_resources',()):
        record_id=image['record_id']
        if record_id not in originals:
            record=memory.evidence(record_id)
            roles=None
            if (record.session_id==session.id and record.task_id==session.task_id
                    and record.domain==Domain.EXECUTION and record.event_type=='tool_finished'
                    and record.call_id):
                contract=DEFAULT_ATTEMPT_IMAGE_CONTRACTS.get(record.source)
                roles=_resolve_execution_image_roles(record,contract or AttemptImageContract(record.source,''))
            originals[record_id]=record,roles
        record,roles=originals[record_id]
        if roles and image['id'] in roles and image['id'] in aliases:
            lineage.append({'ref':aliases[image['id']], 'role':'before' if image['id']==roles[0] else 'after',
                            'record_id':record.id,'source_call_id':record.call_id})
    return lineage


class LedgerContextBuilder:
    def __init__(self,base,ledgers,max_chars=6400,*,evidence_memory=None,sync_executions=None):
        self.base,self.ledgers,self.max_chars=base,ledgers,max_chars
        self.evidence_memory=evidence_memory
        self.sync_executions=sync_executions

    def build(self,session,active_calls):
        ledger=self.ledgers.get(session.id)
        if ledger is None:return self.base.build(session,active_calls)
        if self.sync_executions is not None:
            self.sync_executions(ledger)
        view=ledger.context_view() if hasattr(ledger,'context_view') else ledger.view()
        instructions=''
        if self.evidence_memory is not None:
            now=time.time()
            task_scope=(session.id,session.task_id)
            for effect in view['effects']:
                if effect['predicate'] in _HAND_PREDICATES and effect['validity']=='valid':
                    effect['validity']=_hand_effect_validity(self.evidence_memory,effect,task_scope,now)
            instructions=_HAND_STATE_INSTRUCTIONS
        size=len(json.dumps(view,ensure_ascii=False))
        if size>self.max_chars:raise ValueError('working memory exceeds explicit character budget')
        # Reserve before building so mandatory ledger cannot silently evict goal/schema.
        from primitive_vla.planning.context import ContextBuilder
        overhead = 160+240*len(getattr(session,'images',{})) if 'messages' in PlanningContext.__dataclass_fields__ else 64
        instruction_size=len(json.dumps(instructions,ensure_ascii=False))-2
        base=ContextBuilder(self.base.memory,self.base.registry,self.base.skills,
            self.base.max_chars-size-overhead-instruction_size)
        context=base.build(session,active_calls)
        context.data['instructions']+=instructions
        context=attach_context_block(context,'working_memory_ledger',view)
        lineage=_attached_execution_images(context,session,self.base.memory)
        if lineage:
            context=attach_context_block(context,'attempt_image_sources',lineage)
        if len(json.dumps(context.data,ensure_ascii=False))+len(json.dumps(context.action_schema,ensure_ascii=False))>self.base.max_chars:
            raise ValueError('context budget cannot retain working memory')
        return context

class _TaskJournalHooks:
    """Add host admission metadata while retaining the native Hooks and callbacks."""
    def __init__(self, native, agent):
        self.native = native
        self.agent = agent

    def __getattr__(self, name):
        return getattr(self.native, name)

    async def emit(self, stage, record, wake=True):
        if record.domain != Domain.EXECUTION:
            return await self.native.emit(stage, record, wake=wake)
        if stage == 'before_call' and record.event_type == 'tool_started':
            pending = self.agent._pending_execution.get(record.session_id)
            if pending is None or record.source != pending[0] or pending[2] is not None:
                raise ToolError(Failure.PERMISSION, 'execution requires task dispatch admission')
            name, binding, _ = pending
            self.agent._check_motion(record.payload['robot_id'], name, binding['action'],
                                     excluding=record.call_id)
            self.agent._pending_execution[record.session_id] = (name, binding, record.call_id)
            payload = {**record.payload, 'task_execution': binding}
            contract = self.agent.execution_contracts[record.session_id][name]
            if contract.box_handoff_gate is not None:
                payload['attempt_config_record_id'] = contract.box_handoff_gate.attempt_config_record_id
            record = replace(record, payload=payload)
        try:
            await self.native.emit(stage, record, wake=wake)
        finally:
            ledger = self.agent.ledgers.get(record.session_id)
            if ledger is not None and record.event_type in ('tool_started', 'tool_finished', 'stop_unconfirmed'):
                try:
                    self.memory.evidence(record.id)
                except KeyError:
                    pass  # No durable event to reconcile.
                else:
                    self.agent._sync_execution_journal(ledger)
                    if record.event_type=='tool_started':
                        expired=record.payload['task_execution'].get('invalidated_camera_resource_id')
                        session=self.agent.sessions[record.session_id]
                        images=getattr(session,'images',{})
                        if expired in images:
                            images.pop(expired)
                            self.memory.save_session(session.to_dict())


class TaskAwareAgent(Agent):
    """Project policy adapter; delegates scheduling, cancellation and tools upstream."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.ledgers={};self.execution_contracts={};self.verification_tools={};self.scenes={}
        self.household_epoch = new_id()
        self._pending_execution = {}
        self.hooks = _TaskJournalHooks(self.hooks, self)
        self.router.hooks = self.observations.hooks = self.hooks
        self._box_execution_tools=frozenset()
        self.context=LedgerContextBuilder(self.context,self.ledgers,evidence_memory=self.memory,
                                          sync_executions=self._sync_execution_journal)

    def load_session(self, session_id):
        already_loaded = session_id in self.sessions
        session = super().load_session(session_id)
        # A restored read-only task may have newer evidence than its session
        # snapshot. Force a fresh journal check before exposing any candidate.
        if not already_loaded and tuple(session.allowed_tools or ()) == ("state.brain.task_facts",):
            session.last_result = {}
            session.last_result_record_id = None
            self.memory.save_session(session.to_dict())
        if not already_loaded and (session.status == 'stopping'
                                   or any(call.recovered for call in self.router.active(session_id))):
            session.status = 'paused'
            self.memory.save_session(session.to_dict())
        return session

    def _sync_execution_journal(self, ledger, records=None):
        state = ledger._current
        if records is None:
            records = _task_journal(self.memory, state.session_id, state.task_id)
        ledger.check_original(records)
        ends = {}
        for record in records:
            if record.domain == Domain.EXECUTION and record.event_type == 'tool_finished':
                if record.call_id in ends:
                    raise ValueError('multiple native terminal records for an execution call')
                ends[record.call_id] = record
        stopped = {r.call_id for r in records if r.domain == Domain.EXECUTION
                   and r.event_type == 'stop_unconfirmed'}
        entries = {e.call_id:e for e in state.executions if e.call_id}
        starts = []
        for record in records:
            if record.domain != Domain.EXECUTION or record.event_type != 'tool_started':
                continue
            if 'task_execution' in record.payload:
                starts.append(record)
            elif entry := entries.get(record.call_id):
                # Older ledgers recorded the native call ID without a command key.
                # Recover the same invocation without changing its immutable record.
                key = _implicit_command(entry.scene_version,entry.scope,record.source,entry.item_id)
                starts.append(replace(record,payload={**record.payload,'task_execution':{
                    'command_id':key,'attempt':1,'scope':entry.scope,'legacy':True,
                    'scene_version':entry.scene_version,'item_id':entry.item_id,'action':entry.action}}))
        seen, seen_calls = set(), set()
        legacy_attempts = {}
        for start in starts:
            binding = start.payload['task_execution']
            key = binding['command_id'], binding['attempt']
            if (key in seen and not binding.get('legacy') or start.call_id in seen_calls
                    or start.payload.get('robot_id') != self.sessions[state.session_id].robot_id):
                raise ValueError('ambiguous execution attempt or robot in immutable journal')
            seen_calls.add(start.call_id)
            if binding.get('legacy'):
                legacy_attempts[key] = start
            else:
                seen.add(key)
            end = ends.get(start.call_id)
            live = self.router.calls.get(start.call_id)
            if end is not None:
                if (end.source != start.source or end.status not in _TERMINAL_EXECUTIONS
                        or end.payload.get('call_id') != start.call_id or end.payload.get('name') != start.source
                        or end.timestamp < start.timestamp):
                    raise ValueError('native execution start and terminal disagree')
                status = end.status
            else:
                status = 'stop_unconfirmed' if start.call_id in stopped or (live and live.recovered) else 'running'
            ledger.reconcile_execution(start, status)
        return [r for r in starts if not r.payload['task_execution'].get('legacy')]+list(legacy_attempts.values()),ends

    def _check_motion(self, robot_id, name, action, *, excluding=None):
        def uses_base(tool, kind):
            return kind == 'navigate' or bool(
                {'base', 'whole_body'}.intersection(self.registry.get(tool).spec.required_resources))

        for call in self.router.calls.values():
            if (call.id == excluding or call.context.robot_id != robot_id
                    or call.status in _TERMINAL_EXECUTIONS
                    or self.registry.get(call.name).spec.domain != Domain.EXECUTION):
                continue
            contract = self.execution_contracts.get(call.context.session_id, {}).get(call.name)
            if (call.status in ('stopping', 'stop_unconfirmed') or uses_base(name, action)
                    or uses_base(call.name, contract.action if contract else None)):
                raise ToolError(Failure.RESOURCE, 'same robot has active motion or unconfirmed stop',
                                {'blocking_call_id': call.id})

        # If a terminal journal write failed, the Router can already have released
        # the lease. An unfinished original still quarantines that robot.
        for start in self.memory.unfinished_calls():
            if start.domain != Domain.EXECUTION or start.payload.get('robot_id') != robot_id:
                continue
            call = self.router.calls.get(start.call_id)
            if call is None or call.status in _TERMINAL_EXECUTIONS:
                raise ToolError(Failure.RESOURCE, 'same robot is missing a durable execution terminal',
                                {'blocking_call_id': start.call_id})

    def authorize_execution_retry(self, session_id, command_id, attempt):
        """Record a trusted host decision for the next same-command attempt."""
        ledger=self.ledgers[session_id]
        state=ledger._current
        records=_task_journal(self.memory,session_id,state.task_id)
        starts,ends=self._sync_execution_journal(ledger,records)
        prior=[r for r in starts if r.payload['task_execution']['command_id']==command_id]
        if not prior or type(attempt) is not int:
            raise ValueError('retry needs an existing command and next attempt number')
        previous=max(prior,key=lambda r:r.payload['task_execution']['attempt'])
        binding=previous.payload['task_execution']
        if (attempt!=binding['attempt']+1 or previous.call_id not in ends
                or binding['scene_version']!=state.scene_version
                or binding['scope']!=(state.active_subtask_id or 'root')
                or not any(g.item_id==binding['item_id'] and g.status!='verified_done'
                           for g in ledger.active_goals())):
            raise ValueError('retry requires a current goal and a terminal previous attempt')
        payload={'command_id':command_id,'attempt':attempt,'previous_call_id':previous.call_id,
                 'scene_version':state.scene_version}
        existing=next((r for r in records if r.source==SOURCE and r.event_type=='retry_authorized'
                       and r.payload==payload),None)
        if existing is None:
            existing=self.memory.write(Record(session_id,state.task_id,SOURCE,Domain.PLANNING,
                                               'retry_authorized','recorded',payload))
        return existing.id

    def add_box_execution_tools(self,names):
        """Mark host execution tool names as requiring a session-bound handoff gate."""
        names=tuple(names)
        if any(type(name) is not str or not name.strip() for name in names):
            raise ValueError('named whole-box execution tools required')
        self._box_execution_tools=self._box_execution_tools.union(names)

    def bind_prepared_request(self,session_id,request,scene,*,execution_contracts=(),verification_tools=()):
        """Consume the existing validated PlannerRequest and its source-bound intent roles."""
        from scene_memory.planner_bridge import PlannerRequest
        checked=PlannerRequest(request.instruction,request.context_json,request.available_skills)
        context=json.loads(checked.context_json);roles=context.get('operation_bindings')
        if not roles or not roles.get('destination_id'):raise ValueError('prepared operation and destination roles required')
        if checked.instruction!=self.sessions[session_id].goal:raise ValueError('original task instruction differs')
        if context['snapshot_metadata']['map_version']!=scene.snapshot.map_version:raise ValueError('scene version differs')
        for obj in context['objects']:
            if obj['object_id'] not in scene.objects or json.loads(json.dumps(asdict(scene.describe(obj['object_id']))))!=obj:
                raise ValueError('prepared object does not match current source Memory')
        protected=set(roles.get('protected_ids',()))
        protected.update(f['subject_id'] for obj in context['objects'] for f in obj['facts'] if f['kind']=='protection')
        constraints=tuple(dict.fromkeys([c['text'] for c in context.get('protection_constraints',())]
            +list(context.get('clarification',{}).get('constraints',()) if context.get('clarification') else ())))
        self.bind_task(session_id,scene,item_ids=roles['object_ids'],receptacle_id=roles['destination_id'],
            protected_object_ids=tuple(sorted(protected)),constraints=constraints,
            execution_contracts=execution_contracts,verification_tools=verification_tools)

    def bind_task(self,session_id,scene,*,item_ids,receptacle_id=None,protected_object_ids=(),constraints=(),
                  execution_contracts=(),verification_tools=(),terminal_predicate:EffectPredicate|None='placed',
                  required_action:Literal['place','pour','wipe']|None=None):
        session=self.sessions[session_id]
        inferred={'poured':'pour','clean':'wipe'}.get(terminal_predicate,'place')
        required_action=inferred if required_action is None else required_action
        if (required_action not in ('place','pour','wipe')
                or terminal_predicate in ('poured','clean') and required_action!=inferred
                or required_action in _ACTION_TERMINALS and terminal_predicate!=_ACTION_TERMINALS[required_action]
                or receptacle_id is None and required_action!='wipe'):
            raise ValueError('task action, terminal predicate and destination requirements differ')
        ids=tuple(item_ids);protected=tuple(protected_object_ids);constraints=tuple(constraints)
        if (not ids or len(set(ids))!=len(ids) or receptacle_id in ids or set(ids)&set(protected)
            or receptacle_id in protected or len(set(protected))!=len(protected)):
            raise ValueError('distinct operation, receptacle and protected roles required')
        all_ids=ids+((receptacle_id,) if receptacle_id is not None else ())+protected
        if any(i not in scene.objects for i in all_ids):raise ValueError('role outside source scene')
        if scene.snapshot.schema_version=='task-scene.v1':
            from .task_effect.evolution import validate_child
            validate_child(scene,session_id=session_id,task_id=session.task_id,revision=scene.snapshot.map_version)
        if any(type(c) is not str or not c.strip() or c not in session.goal for c in constraints):
            raise ValueError('constraints must retain original instruction text')
        refs=tuple(sorted({ref for i in all_ids for ref in scene.describe(i).evidence_refs}))
        expected=LedgerState(session_id=session.id,task_id=session.task_id,instruction=session.goal,
            constraints=constraints,protected_object_ids=protected,scene_version=scene.snapshot.map_version,
            base_map_version=getattr(scene.snapshot,'base_map_version',scene.snapshot.map_version),
            source_refs=refs,goals=tuple(GoalState(item_id=i,receptacle_id=receptacle_id,
                required_action=required_action,terminal_predicate=terminal_predicate) for i in ids))
        contracts={c.tool_name:c for c in execution_contracts}
        if len(contracts)!=len(execution_contracts):raise ValueError('duplicate execution contract')
        for name,c in contracts.items():
            if (c.action not in EXECUTION_ACTIONS or type(c.prerequisite_only) is not bool
                    or self.registry.get(name).spec.domain!=Domain.EXECUTION):
                raise ValueError('execution contract domain/action mismatch')
        for name in verification_tools:
            if self.registry.get(name).spec.domain!=Domain.VERIFICATION:raise ValueError('independent verification domain required')
        household=next((c.household for c in contracts.values() if c.household is not None),None)
        from .search_handoff import check_binding
        check_binding(_task_journal(self.memory, session_id, session.task_id), household)
        if household is not None:
            household.check_task_binding(scene,ids,receptacle_id,protected,verification_tools,
                                         contracts,required_action,terminal_predicate)
            household.activate(self)
        if required_action in _ACTION_TERMINALS and not any(c.action==required_action and not c.prerequisite_only for c in contracts.values()):
            raise ValueError('task terminal action requires a bound root execution contract')
        ledger=WorkingMemoryLedger(self.memory,expected)
        self._sync_execution_journal(ledger)
        self.ledgers[session_id]=ledger
        self.add_box_execution_tools(name for name,c in contracts.items() if c.box_handoff_gate is not None)
        self.execution_contracts[session_id]=contracts
        self.verification_tools[session_id]=frozenset(verification_tools)
        self.scenes[session_id]=scene

    def insert_prerequisite(self,session_id,scene,*,subtask_id,instruction,trigger_record_id,goals,
                            post_observation_source=None):
        """A caller-selected policy consumes source-bound observation; never starts a tool."""
        ledger=self.ledgers[session_id];state=ledger._current;session=self.sessions[session_id]
        if session.status in ('completed','failed','stopped') or self.router.active(session_id):
            raise ValueError('cannot interrupt a terminal task or unconfirmed active control')
        trigger=self.memory.evidence(trigger_record_id)
        if (trigger.session_id!=session_id or trigger.task_id!=session.task_id or trigger.domain!=Domain.STATE
                or trigger.status not in ('observed','completed') or not trigger.resource_refs
                or trigger.payload.get('scene_version')!=state.scene_version
                or scene.snapshot.map_version!=state.scene_version
                or trigger.expires_at is not None and trigger.expires_at<=time.time()):
            raise ValueError('prerequisite requires current same-task scene observation and evidence')
        goals=tuple(GoalState.model_validate(g.model_dump()) for g in goals)
        item_ids=tuple(g.item_id for g in goals)
        actions={c.action for c in self.execution_contracts[session_id].values()}
        if (not goals or len(set(item_ids))!=len(item_ids) or any(g.status!='pending' or g.execution_call_id
                or g.verification_record_id or g.execution_action or g.required_action not in actions
                or g.required_action in _ACTION_TERMINALS and g.terminal_predicate!=_ACTION_TERMINALS[g.required_action]
                or g.verification_tool not in self.verification_tools[session_id] for g in goals)):
            raise ValueError('fresh unique prerequisite goals require bound action and verifier')
        all_ids=tuple(i for g in goals for i in (g.item_id,g.receptacle_id) if i is not None)
        if (any(i not in scene.objects or i in state.protected_object_ids for i in all_ids)
                or any(g.receptacle_id in item_ids for g in goals)):
            raise ValueError('prerequisite roles outside source, protected, or conflicting')
        refs=tuple(sorted({ref for i in all_ids for ref in scene.describe(i).evidence_refs}))
        ledger.insert_prerequisite(PrerequisiteState(subtask_id=subtask_id,instruction=instruction,
            trigger_record_id=trigger_record_id,source_refs=refs,goals=goals,
            post_observation_source=post_observation_source))

    def confirm_prerequisite_observation(self,session_id,record_id):
        """Chen's new post-movement passage observation, after independent Verification."""
        ledger=self.ledgers[session_id];state=ledger._current
        active=next((s for s in state.subtasks if s.subtask_id==state.active_subtask_id),None)
        if active is None or active.status!='awaiting_observation':raise ValueError('no verified prerequisite awaiting observation')
        r=self.memory.evidence(record_id);s=self.sessions[session_id]
        last=max((self.memory.evidence(g.verification_record_id) for g in active.goals),key=lambda record:record.timestamp)
        if (r.session_id!=s.id or r.task_id!=s.task_id or r.domain!=Domain.STATE
                or r.source!=active.post_observation_source or not r.resource_refs
                or r.timestamp<=last.timestamp or r.expires_at is not None and r.expires_at<=time.time()
                or r.payload.get('scene_version')!=state.scene_version
                or r.payload.get('related_call_id') not in {g.execution_call_id for g in active.goals}
                or r.payload.get('passage_available') is not True):
            raise ValueError('new same-task/source/call passage evidence required')
        ledger._save(state.model_copy(update={'subtasks':tuple(child.model_copy(update={
            'status':'verified_done','completion_observation_record_id':r.id})
            if child.subtask_id==active.subtask_id else child for child in state.subtasks),
            'active_subtask_id':None,'suspended_goal_ids':()}))

    def _validate_box_proof(self, record):
        """Resolve the four checks again, including any counter-evidence added since review."""
        result=record.payload['result']
        stored=result['payload']
        if record.source!=SUMMARIZE_ATTEMPT_TOOL:
            return
        fresh=SummarizeAttemptTool(self).evaluate(
            {'task_kind':'box_to_floor','execution_call_id':result['verification']['related_call_id']}, record)
        if (fresh.verification.conclusion!='success' or not fresh.payload.get('effect')
                or any(fresh.payload.get(k)!=stored.get(k) for k in (
                    'effect','attempt_config_record_id','scene_version','task_kind'))
                or fresh.verification.subject!=result['verification']['subject']
                or {r.id:asdict(r) for r in fresh.resource_refs}!=
                   {r['id']:r for r in result['verification']['evidence']}):
            raise ValueError('whole-box placement differs from the pre-run configuration or full observation journal')

    def _reviewed_box_goal(self, ledger, verification):
        return next((g for g in ledger.active_goals() if g.execution_call_id==verification.related_call_id
                   and g.item_id==verification.subject and g.execution_action=='place'),None)

    def _is_box_execution(self,session,call_id):
        if not self._box_execution_tools or not call_id:
            return False
        return any(row.call_id==call_id and row.domain==Domain.EXECUTION and row.event_type=='tool_started'
                   and row.source in self._box_execution_tools
                   for row in _task_journal(self.memory,session.id,session.task_id))

    def _allow_box_continuation(self, session, goals, *, next_goal=None, contract=None):
        for reviewed in goals:
            gated=self._is_box_execution(session,reviewed.execution_call_id)
            if not reviewed.verification_record_id:
                if gated:
                    raise ToolError(Failure.PRECONDITION,'whole-box result requires four-check review')
                continue
            review=self.memory.evidence(reviewed.verification_record_id)
            if review.source!=SUMMARIZE_ATTEMPT_TOOL or review.payload['result']['payload'].get('task_kind')!='box_to_floor':
                if gated:
                    raise ToolError(Failure.PRECONDITION,'whole-box result requires its bound verifier')
                continue
            if reviewed.status=='verified_done':
                if next_goal and reviewed.item_id==next_goal.item_id:
                    raise ToolError(Failure.PRECONDITION,'whole-box goal already verified')
                try:
                    self._validate_box_proof(review)
                    for ref in review.resource_refs:
                        _check_resource(self.memory,asdict(ref),synthetic=False)
                except (KeyError,ValueError,OSError) as error:
                    raise ToolError(Failure.PRECONDITION,'whole-box placement requires fresh verification') from error
            elif not (next_goal and contract and reviewed.status=='failed_needs_recovery'
                      and next_goal.item_id==reviewed.item_id and contract.action=='recover'):
                raise ToolError(Failure.PRECONDITION,'whole-box review requires observation, user input or bound recovery')

    def record_effect(self,session_id,verification_record_id):
        """Admit one explicit predicate from native immutable Verification evidence.

        Resolve observation IDs here; model-inline statements and Tool.completed
        are not a source of facts. Legacy terminal verifiers use a separate path.
        """
        ledger=self.ledgers[session_id];state=ledger._current;session=self.sessions[session_id]
        record=self.memory.evidence(verification_record_id)
        if (record.session_id!=session_id or record.task_id!=session.task_id
                or record.domain!=Domain.VERIFICATION or record.status!='completed'
                or record.event_type!='verification' or record.source not in self.verification_tools[session_id]
                or record.expires_at is not None and record.expires_at<=time.time()):
            raise ValueError('current same-task native Verification record required')
        result=record.payload['result'];payload=result['payload'];verification=result['verification']
        self._validate_box_proof(record)
        claim=_EffectClaim.model_validate_json(json.dumps(payload['effect'],allow_nan=False))
        if (payload.get('scene_version')!=state.scene_version or verification['subject']!=claim.subject_id
                or not verification['evidence'] or verification['conclusion'] not in ('success','uncertain','failure')
                or verification['conclusion']=='uncertain' and claim.value is not None
                or verification['conclusion']=='failure' and claim.value is True):
            raise ValueError('effect predicate/scene/Verification differs')
        goals=state.goals+tuple(g for child in state.subtasks for g in child.goals)
        if claim.predicate=='gripper_empty':
            if claim.subject_id!='gripper' or claim.receptacle_id is not None:raise ValueError('explicit gripper subject required')
        elif claim.subject_id not in {g.item_id for g in goals}:
            raise ValueError('effect subject is not a task object')
        matching=next((g for g in goals if g.item_id==claim.subject_id),None)
        if claim.predicate in ('inside','placed','poured') and (matching is None or claim.receptacle_id!=matching.receptacle_id):
            raise ValueError('effect destination differs')
        if (claim.predicate=='clean' and matching is not None and matching.required_action=='wipe'
                and claim.receptacle_id!=matching.receptacle_id):
            raise ValueError('wipe effect target region differs')
        global_gripper=claim.predicate in _HAND_PREDICATES
        executions=[e for e in state.executions if e.call_id is not None and (global_gripper or e.item_id==claim.subject_id)]
        latest=executions[-1] if executions else None
        if (latest is None or latest.status!='completed' or latest.scene_version!=state.scene_version
                or latest.call_id!=verification['related_call_id']):
            raise ValueError('effect is not bound to the latest current execution')
        actions={'inside':('place',),'placed':('place',),'poured':('pour',),'clean':('wipe','place')}
        if claim.predicate in actions and latest.action not in actions[claim.predicate]:
            raise ValueError('effect is bound to the wrong action')
        execution=next((r for r in _task_journal(self.memory,session_id,session.task_id)
                        if r.call_id==latest.call_id and r.domain==Domain.EXECUTION
                        and r.event_type=='tool_finished' and r.status=='completed'),None)
        if (execution is None or execution.source not in self.execution_contracts[session_id]
                or execution.timestamp>record.timestamp):raise ValueError('original completed execution evidence missing')
        if execution.source in self._box_execution_tools:
            gate=self.execution_contracts[session_id][execution.source].box_handoff_gate
            if (gate is None or record.source!=SUMMARIZE_ATTEMPT_TOOL or payload.get('task_kind')!='box_to_floor'
                    or payload.get('attempt_config_record_id')!=gate.attempt_config_record_id):
                raise ValueError('whole-box effect requires its four checks and session-bound configuration')
        proof={ref['id']:ref for ref in verification['evidence']}
        native={ref.id:asdict(ref) for ref in record.resource_refs}
        if any(native.get(k)!=v for k,v in proof.items()):raise ValueError('Verification resources changed')
        for ref in proof.values():_check_resource(self.memory,ref,synthetic=payload.get('synthetic_fixture') is True or payload.get('origin')=='synthetic')
        observations=[]
        for identifier in claim.observation_record_ids:
            obs=self.memory.evidence(identifier)
            related=obs.payload.get('related_call_id')
            if 'li_effect_case' in obs.payload:
                from .task_effect import judge_case
                case=obs.payload['li_effect_case'];ctx=case['task_context']
                verdict=judge_case(case)
                if (payload.get('case_record_id')!=obs.id or payload.get('li_verdict')!=verdict or verdict['status']!='ok'
                        or ctx['session_id']!=session_id or ctx['task_id']!=session.task_id
                        or ctx['scene_version']!=state.scene_version or claim.predicate!='inside'
                        or ctx['map_version']!=(state.base_map_version or state.scene_version)
                        or claim.subject_id!=ctx['action']['object_id'] or claim.receptacle_id!=ctx['box_object_id']
                        or claim.value!={'success':True,'failure':False,'uncertain':None}.get(verdict['conclusion'])):
                    raise ValueError('Li effect source/case/predicate differs')
                scene=self.scenes[session_id]
                if any(ctx[key]!=getattr(scene.snapshot,key) for key in ('coordinate_frame','length_unit','identity_scope')):
                    raise ValueError('effect changed frame/unit/identity basis')
                related=ctx['action']['call_id']
            if (obs.session_id!=session_id or obs.task_id!=session.task_id or obs.domain!=Domain.STATE or obs.event_type!='observation'
                    or not obs.resource_refs or obs.payload.get('scene_version')!=state.scene_version
                    or related!=latest.call_id
                    or not execution.timestamp<obs.timestamp<=record.timestamp
                    or obs.expires_at is not None and obs.expires_at<=time.time()
                    or not {r.id for r in obs.resource_refs}&proof.keys()):
                raise ValueError('current post-execution observation evidence required')
            if any(proof[r.id]!=asdict(r) for r in obs.resource_refs if r.id in proof):raise ValueError('observation resources differ')
            observations.append(obs)
        effect=EffectState(predicate=claim.predicate,subject_id=claim.subject_id,receptacle_id=claim.receptacle_id,
            value=claim.value,related_call_id=latest.call_id,verification_record_id=record.id,
            observation_record_ids=claim.observation_record_ids,scene_version=state.scene_version,
            source_refs=(execution.id,record.id)+claim.observation_record_ids+tuple(proof),
            observed_at=max(obs.timestamp for obs in observations),scope=latest.scope)
        return ledger.record_effect(effect)

    def _execution_receipt(self, call_id, ends):
        if call_id in ends:
            return {k: v for k, v in ends[call_id].payload.items() if k != 'duration_ms'}
        if call_id in self.router.calls:
            return self.router.calls[call_id].snapshot()
        raise ToolError(Failure.PRECONDITION, 'original execution receipt unavailable')

    @staticmethod
    def _has_unsettled_goal_execution(state, item_id, scope, records, ends):
        starts={r.call_id:r for r in records if r.domain==Domain.EXECUTION and r.event_type=='tool_started'}
        executions=state.executions
        for index,entry in enumerate(executions):
            if ((entry.item_id,entry.scope,entry.scene_version)!=(item_id,scope,state.scene_version)
                    or entry.status in _TERMINAL_EXECUTIONS):
                continue
            if entry.call_id is None and entry.status=='started' and index+1<len(executions):
                # Before native admission metadata, dispatch appended a null
                # marker and then its correlated call. Resolve only that pair.
                following=executions[index+1]
                start=starts.get(following.call_id)
                if (start is not None and following.call_id in ends
                        and 'task_execution' not in start.payload
                        and following.status in _TERMINAL_EXECUTIONS
                        and (following.item_id,following.scope,following.scene_version,following.action)
                            ==(entry.item_id,entry.scope,entry.scene_version,entry.action)
                        and start.payload.get('arguments',{}).get('item_id')==entry.item_id):
                    continue
            return True
        return False

    async def _dispatch_execution(self, session, decision, cursor, remaining, ledger, entry):
        name=entry.spec.name
        contract=self.execution_contracts.get(session.id,{}).get(name)
        scene=self.scenes.get(session.id)
        if name in self._box_execution_tools and (contract is None or contract.box_handoff_gate is None):
            raise ToolError(Failure.PRECONDITION,'whole-box execution needs a session-bound handoff gate')
        if ledger is None or scene is None or contract is None:
            raise ToolError(Failure.PERMISSION,'execution requires bound task, scene, roles and contract')
        state=ledger._current
        if (state.task_id!=session.task_id or state.instruction!=session.goal
                or scene.snapshot.map_version!=state.scene_version):
            raise ToolError(Failure.PRECONDITION,'execution task or scene binding differs from the journal')
        arguments=dict(decision.arguments['arguments'])
        if arguments.get('scene_version',state.scene_version)!=state.scene_version:
            raise ToolError(Failure.PRECONDITION,'execution authorization belongs to an old scene')
        records=_task_journal(self.memory,session.id,session.task_id)
        starts,ends=self._sync_execution_journal(ledger,records)
        state=ledger._current
        active=next((s for s in state.subtasks if s.subtask_id==state.active_subtask_id),None)
        if contract.prerequisite_only and active is None:
            raise ToolError(Failure.PRECONDITION,'prerequisite-only action requires an active prerequisite')
        household=contract.household
        if household:
            invalid=next(entry.input_validator.iter_errors(arguments),None)
            if invalid is not None:
                raise ToolError(Failure.INTERFACE,invalid.message)
        item_key,zone_key=(household.item_argument,household.zone_argument) if household else ('item_id','receptacle_id')
        goal=next((g for g in ledger.active_goals() if g.item_id==arguments.get(item_key)),None)
        provided_destination=(zone_key in arguments and not (contract.action=='wipe' and arguments[zone_key] is None))
        if (goal is None or contract.action in ('place','pour') and
                (arguments.get(zone_key) is None or arguments[zone_key]!=goal.receptacle_id)
                or provided_destination and arguments[zone_key]!=goal.receptacle_id):
            raise ToolError(Failure.PRECONDITION,'operation role binding mismatch for active task')

        scope=state.active_subtask_id or 'root'
        explicit='command_id' in arguments or 'attempt' in arguments
        if explicit:
            command_id=arguments.pop('command_id',None)
            attempt=arguments.pop('attempt',None)
            if type(command_id) is not str or not command_id.strip() or type(attempt) is not int or attempt<1:
                raise ToolError(Failure.INTERFACE,'command_id and positive integer attempt are required together')
            if command_id.startswith('implicit:') and command_id!=_implicit_command(
                    state.scene_version,scope,name,goal.item_id):
                raise ToolError(Failure.INTERFACE,'implicit command ID belongs to another execution role')
            for key,value in (('command_id',command_id),('attempt',attempt)):
                if key in entry.spec.input_schema.get('properties',{}):
                    arguments[key]=value
        else:
            command_id,attempt=_implicit_command(state.scene_version,scope,name,goal.item_id),1
        argument_sha256=sha256(json.dumps(arguments,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()
        binding={'command_id':command_id,'attempt':attempt,'scene_version':state.scene_version,
                 'scope':scope,'item_id':goal.item_id,'action':contract.action,'argument_sha256':argument_sha256}
        proposal=household.check_proposal(self.memory,session,name,arguments,command_id) if household else None
        matching=[r for r in starts if r.payload['task_execution']['command_id']==command_id]
        for original in matching:
            old=original.payload['task_execution']
            if original.source!=name or any(old[k]!=binding[k] for k in ('scene_version','scope','item_id','action')):
                raise ToolError(Failure.PRECONDITION,'command already bound to another execution')
            if old['attempt']==attempt:
                if (old.get('argument_sha256',argument_sha256)!=argument_sha256
                        or 'argument_sha256' not in old and original.payload['arguments']!=arguments):
                    raise ToolError(Failure.PRECONDITION,'attempt already bound to different arguments')
                return self._execution_receipt(original.call_id,ends)

        if goal.status=='verified_done':
            return self._execution_receipt(goal.execution_call_id,ends)
        prior=[r for r in starts if all(
            r.payload['task_execution'][k]==binding[k] for k in ('scene_version','scope','item_id','action'))]
        if attempt>1:
            previous=next((r for r in matching if r.payload['task_execution']['attempt']==attempt-1),None)
            if (previous is None or previous.call_id not in ends or not any(
                    r.source==SOURCE and r.event_type=='retry_authorized' and r.status=='recorded'
                    and r.payload=={'command_id':command_id,'attempt':attempt,'previous_call_id':previous.call_id,
                                    'scene_version':state.scene_version} for r in records)):
                raise ToolError(Failure.PERMISSION,'a new attempt requires explicit host authorization')
        elif prior:
            raise ToolError(Failure.PERMISSION,'existing execution needs an explicitly authorized new attempt')
        if active and active.status=='awaiting_observation':
            raise ToolError(Failure.PRECONDITION,'prerequisite post-observation gate')
        if self._has_unsettled_goal_execution(state,goal.item_id,scope,records,ends):
            raise ToolError(Failure.RESOURCE,'another attempt for this goal is still active or unconfirmed')
        if household:
            if not explicit:
                raise ToolError(Failure.PERMISSION,'household execution requires an authorized proposal command')
            handoff=household.check_dispatch(self,session,name,arguments,binding,proposal)
            binding['household']=household.configuration_id
            if handoff is not None:
                binding.update(invalidated_camera_resource_id=handoff['camera_resource_id'],
                               protected_object_ids=list(state.protected_object_ids))
        self._allow_box_continuation(session,ledger.active_goals(),next_goal=goal,contract=contract)
        if contract.box_handoff_gate is not None:
            await contract.box_handoff_gate.check(self,session,arguments)
            # The gate can yield. Recheck immutable admission before using its result.
            previous_ids={r.id for r in records}
            if records!=[r for r in _task_journal(self.memory,session.id,session.task_id)
                         if r.id in previous_ids or r.source!='host.box_handoff']:
                raise ToolError(Failure.PRECONDITION,'execution journal changed during handoff review')
        self._check_motion(session.robot_id,name,contract.action)
        if session.id in self._pending_execution:
            raise ToolError(Failure.RESOURCE,'another task execution is being dispatched')
        self._pending_execution[session.id]=(name,binding,None)
        try:
            native_decision=replace(decision,arguments={**decision.arguments,'arguments':arguments})
            return await super()._dispatch(session,native_decision,cursor,remaining)
        finally:
            self._pending_execution.pop(session.id,None)

    async def _dispatch(self,session,decision,cursor,remaining):
        ledger=self.ledgers.get(session.id)
        if decision.action=='finish' and decision.arguments.get('outcome')=='success':
            if ledger is not None:
                self._sync_execution_journal(ledger)
            if ledger is None or not ledger.complete():
                raise ToolError(Failure.PRECONDITION,'independent verification required for every task goal')
            self._allow_box_continuation(session,ledger._current.goals)
        if decision.action!='call_tool':
            return await super()._dispatch(session,decision,cursor,remaining)
        name=decision.arguments['name'];arguments=decision.arguments['arguments']
        entry=self.registry.get(name)
        if entry.spec.domain==Domain.EXECUTION:
            return await self._dispatch_execution(session,decision,cursor,remaining,ledger,entry)
        result=await super()._dispatch(session,decision,cursor,remaining)
        if ledger is not None and name in self.verification_tools[session.id]:
            self._sync_execution_journal(ledger)
            call=self.router.calls[result['call_id']]
            verification=call.result.verification if call.result else None
            payload=call.result.payload if call.result else {}
            box_review=(name==SUMMARIZE_ATTEMPT_TOOL and payload.get('task_kind')=='box_to_floor'
                        and payload.get('scene_version')==ledger._current.scene_version and verification is not None)
            if box_review or 'effect' in payload:
                records=[r for r in _task_journal(self.memory,session.id,session.task_id)
                         if r.call_id==call.id and r.domain==Domain.VERIFICATION and r.event_type=='verification']
                if len(records)!=1 or records[0].status!='completed':
                    return result
                terminal=records[0]
                box_goal=self._reviewed_box_goal(ledger,verification) if box_review else None
                if 'effect' in payload:
                    try:
                        self.record_effect(session.id,terminal.id)
                        return result
                    except (ValueError,KeyError,TypeError,OSError) as error:
                        self.memory.write(Record(session.id,session.task_id,SOURCE+'.admission',Domain.PLANNING,
                            'effect_rejected','rejected',{'verification_call_id':call.id,'reason':str(error)}))
                if box_goal is not None:
                    ledger.hold_box_goal(box_goal,terminal,failed=verification.conclusion=='failure')
                return result
            g=next((g for g in ledger.active_goals() if g.item_id==arguments.get('item_id')),None)
            if (g and g.execution_call_id and call.status=='completed' and verification
                and verification.conclusion=='success' and verification.evidence
                and verification.related_call_id==g.execution_call_id and verification.subject==g.item_id
                and g.execution_action==(g.required_action or 'place') and g.terminal_predicate in (None,'placed')
                and g.required_action not in _ACTION_TERMINALS
                and (g.verification_tool is None or name==g.verification_tool)
                and payload.get('item_id')==g.item_id and payload.get('receptacle_id')==g.receptacle_id
                and payload.get('scene_version')==ledger._current.scene_version):
                records=_task_journal(self.memory,session.id,session.task_id)
                terminal=next((r for r in records if r.call_id==call.id and r.domain==Domain.VERIFICATION
                               and r.event_type=='verification' and r.status=='completed'),None)
                completed=any(e.call_id==g.execution_call_id and e.status=='completed'
                              for e in ledger._current.executions)
                if terminal and completed and not self._is_box_execution(session,g.execution_call_id):
                    ledger.verification(terminal,g.item_id)
        return result
