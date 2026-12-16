"""Finite pre-planning intent replies -> existing Memory/PlannerRequest consumers.

Synchronous, single-owner, in-memory sessions; no NLU, model, transport, robot or
user authentication. Source kinds describe the caller's declared provenance.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
from threading import RLock
from typing import Literal, TYPE_CHECKING
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from scene_memory import SceneMemory, Fact, Relation
if TYPE_CHECKING:
    from scene_memory.planner_bridge import PlannerRequest


def _json(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)

def _load(text):
    def unique(items):
        d={}
        for k,v in items:
            if k in d:raise ValueError('duplicate JSON key')
            d[k]=v
        return d
    def bad(value):raise ValueError('nonfinite JSON')
    d=json.loads(text,object_pairs_hook=unique,parse_constant=bad);_json(d);return d

def _text(value):
    if type(value) is not str or not value.strip():raise ValueError('nonblank text required')
    return value

class _Strict(BaseModel):
    model_config=ConfigDict(extra='forbid',strict=True,frozen=True,allow_inf_nan=False)
    @field_validator('*')
    @classmethod
    def nonblank_strings(cls,value):
        if isinstance(value,str):_text(value)
        return value

class ClarificationReply(_Strict):
    reply_id:str
    task_id:str
    visit_id:str
    round:int=Field(gt=0)
    source_digest:str=Field(pattern=r'^[0-9a-f]{64}$')
    map_version:str
    observation_id:str
    decision:Literal['confirm','unclear','deny']
    target_id:str|None=None
    referent_role:Literal['target','landmark']='target'
    raw_text:str
    source_kind:Literal['synthetic_fixture','declared_user_reply']
    source_ref:str
    @model_validator(mode='after')
    def explicit_decision(self):
        if (self.decision=='confirm') != (self.target_id is not None):
            raise ValueError('only explicit confirmation carries a target; no default target')
        return self

class ClarificationBinding(_Strict):
    schema_version:Literal['preplan-clarification.v1']='preplan-clarification.v1'
    declaration_digest:str=Field(pattern=r'^[0-9a-f]{64}$')
    task_id:str
    visit_id:str
    instruction:str
    question:str
    constraints:list[str]
    task_json:str
    task_digest:str=Field(pattern=r'^[0-9a-f]{64}$')
    source_json:str
    source_digest:str=Field(pattern=r'^[0-9a-f]{64}$')
    region_id:str
    token_budget:int=Field(ge=0)
    available_skills:list[str]
    initial_query_json:str
    model_candidate_ids:list[str]
    accepted_reply:ClarificationReply
    history:list[ClarificationReply]

def _task(text):
    d=_load(text)
    allowed={'target_id','target_label','attributes','required_attributes','required_fact_ids','required_capabilities'}
    if type(d) is not dict or set(d)-allowed:raise ValueError('unsupported task query field')
    for k in ('target_id','target_label'):
        if k in d and d[k] is not None:_text(d[k])
    attrs=d.get('attributes',{})
    if type(attrs) is not dict:raise ValueError('attributes must be a mapping')
    for k,v in attrs.items():_text(k);_text(v)
    for k in ('required_attributes','required_fact_ids','required_capabilities'):
        values=d.get(k,[])
        if type(values) is not list:raise ValueError('required query fields must be lists')
        for v in values:_text(v)
    if not d.get('target_id') and not d.get('target_label'):raise ValueError('explicit target role/category query required')
    return d

def _source(memory):
    if not isinstance(memory,SceneMemory):raise ValueError('SceneMemory required')
    payload=dict(snapshot=memory.snapshot.model_dump(mode='json'),
                 facts=[asdict(f) for f in memory.facts],relations=[asdict(r) for r in memory.relations])
    text=_json(payload);checked=_memory(text)
    if ({k:v.model_dump(mode='json') for k,v in memory.objects.items()} !=
            {k:v.model_dump(mode='json') for k,v in checked.objects.items()}):
        raise ValueError('Memory object index differs from its source snapshot')
    return text,checked

def _memory(text):
    d=_load(text)
    if type(d) is not dict or set(d)!={'snapshot','facts','relations'}:raise ValueError('invalid scene source')
    facts=[Fact(**f) for f in d['facts']];relations=[Relation(**r) for r in d['relations']]
    factory=SceneMemory.from_snapshot if d['snapshot']['schema_version'].startswith('stage') else SceneMemory.from_fused_snapshot
    return factory(d['snapshot'],facts=facts,relations=relations)

def _selection_query(memory,task,reply,region,budget):
    if reply.referent_role!='target':raise ValueError('reply identifies a landmark, not the task target')
    if reply.target_id not in memory.objects:raise ValueError('target outside source scene')
    if task.get('target_id') and task['target_id']!=reply.target_id:
        raise ValueError('confirmation changes original explicit target')
    label=task.get('target_label')
    if label is not None and memory.objects[reply.target_id].label!=label:
        raise ValueError('source category does not satisfy original target role/category')
    # Only the intended object changes; all evidence/capability requirements survive.
    return _evidence_query(memory,{**task,'target_id':reply.target_id},region,budget)

def _evidence_query(memory,task,region,budget):
    q=memory.query_context(task,region,budget)
    # Apply on BOTH initial and confirmed-target paths. Legacy required_attributes
    # tests presence only; multiple source values remain conflicting evidence.
    conflicts={key for key in task.get('required_attributes',[]) if q.selected_object_id is not None and len({
        f.value for f in memory.facts if f.subject_id==q.selected_object_id and f.predicate==key})>1}
    if conflicts:
        q=replace(q,status='attribute_conflict',unknown_fields=tuple(sorted(set(q.unknown_fields)|conflicts)),
                  needs_followup=True,utf8_bytes=0)
        q=replace(q,utf8_bytes=len(q.context_json().encode('utf-8')))
    return q

def _reply_binding(reply,task_id,visit_id,round,source_digest,memory):
    if (reply.task_id,reply.visit_id,reply.round,reply.source_digest,reply.map_version,reply.observation_id)!=(
            task_id,visit_id,round,source_digest,memory.snapshot.map_version,memory.snapshot.observation_id):
        raise ValueError('wrong task/visit/round or stale scene binding')

def _declaration_digest(data):
    header={k:v for k,v in data.items() if k not in {'declaration_digest','source_json','accepted_reply','history'}}
    return sha256(_json(header).encode('utf-8')).hexdigest()

def validate_intent_binding(binding,instruction,context_json,available_skills):
    """Called again by the public PlannerRequest constructor and plan consumer."""
    b=ClarificationBinding.model_validate(binding.model_dump(mode='python'))
    if _declaration_digest(b.model_dump(mode='json'))!=b.declaration_digest:
        raise ValueError('original pending declaration changed')
    if b.instruction!=instruction or tuple(b.available_skills)!=available_skills:
        raise ValueError('original instruction or skill catalog changed')
    if any(_text(c) not in instruction for c in b.constraints):raise ValueError('constraint is not original instruction text')
    if sha256(b.source_json.encode()).hexdigest()!=b.source_digest:raise ValueError('scene source digest mismatch')
    if sha256(b.task_json.encode()).hexdigest()!=b.task_digest:raise ValueError('original query declaration digest mismatch')
    memory=_memory(b.source_json);task=_task(b.task_json)
    first=_evidence_query(memory,task,b.region_id,b.token_budget)
    if first.context_json()!=b.initial_query_json or first.status=='ready':raise ValueError('original pending query changed')
    if not b.history or b.accepted_reply!=b.history[-1] or b.accepted_reply.decision!='confirm':
        raise ValueError('missing accepted reply history')
    ids=set()
    for n,reply in enumerate(b.history,1):
        _reply_binding(reply,b.task_id,b.visit_id,n,b.source_digest,memory)
        if reply.reply_id in ids:raise ValueError('duplicate reply history')
        ids.add(reply.reply_id)
        if reply.decision=='confirm':
            q=_selection_query(memory,task,reply,b.region_id,b.token_budget)
            if n<len(b.history) and q.status=='ready':raise ValueError('reply after completed session')
    q=_selection_query(memory,task,b.accepted_reply,b.region_id,b.token_budget)
    if q.status!='ready':raise ValueError('confirmation did not satisfy evidence query')
    current=_load(context_json);current.pop('clarification',None)
    if _json(current)!=_json(_load(q.context_json())):raise ValueError('resumed query/evidence differs from original task')
    if len(context_json.encode('utf-8'))>b.token_budget:raise ValueError('clarified context exceeds byte budget')

@dataclass(frozen=True)
class ObservationTarget:
    object_id:str
    fields:tuple[str,...]


@dataclass(frozen=True)
class ObservationRequest:
    """A request for evidence, not a command or a source of observed values."""
    task_id:str
    visit_id:str
    round:int
    region_id:str
    map_version:str
    observation_id:str
    source_digest:str
    targets:tuple[ObservationTarget,...]
    execution_authorized:Literal[False]=False


def _observation_targets(memory, task, query):
    if query.status not in ('ambiguous','missing_facts','attribute_conflict'):
        return ()
    keys = sorted(set(task.get('attributes', {})) | set(task.get('required_attributes', ())))
    targets = []
    for candidate in query.candidate_ids:
        fields = tuple(k for k in keys if len(memory.attribute_values(candidate, k)) != 1)
        if fields:
            targets.append(ObservationTarget(candidate, fields))
    # Even perfect inspection cannot choose between two established matches.
    if len(query.candidate_ids) - len(targets) >= 2:
        return ()
    return tuple(targets)


@dataclass(frozen=True)
class PreplanState:
    task_id:str
    visit_id:str
    round:int
    map_version:str
    observation_id:str
    source_digest:str
    instruction:str
    question:str
    constraints:tuple[str,...]
    status:str
    initial_query_json:str
    current_query_json:str
    history_json:str
    request:PlannerRequest|None
    observation_request:ObservationRequest|None=None

class _PendingCheckpoint(_Strict):
    """Opt-in pending intent format, not an authenticated execution record."""
    schema_version:Literal['preplan-pending.v1']
    task_id:str
    visit_id:str
    round:int=Field(gt=0)
    instruction:str
    question:str
    constraints:list[str]
    task_json:str
    region_id:str
    token_budget:int=Field(ge=0)
    available_skills:list[str]
    model_candidate_ids:list[str]
    source_digest:str=Field(pattern=r'^[0-9a-f]{64}$')
    map_version:str
    observation_id:str
    initial_query_json:str
    current_query_json:str
    status:Literal['clarification_required','needs_evidence']
    history:list[ClarificationReply]

class PreplanSession:
    """One live owner serializes replies. Recreate neither session nor IDs to retry.

    Optional pending checkpoints require a caller-owned current declaration and
    round. They authenticate no user and provide no global replay prevention or
    distributed ownership/transaction guarantee. Restore only after retiring the
    previous owner; framework persistence is supplied by the caller.
    """
    def __init__(self,memory,*,task_id,visit_id,instruction,task,region_id,token_budget,
                 available_skills,constraints=(),model_candidate_ids=(),
                 question='请明确指认当前任务的目标；无法确认可以说明。'):
        self._lock=RLock()
        for s in (task_id,visit_id,instruction,region_id,question):_text(s)
        if type(token_budget) is not int or token_budget<0:raise ValueError('invalid query byte budget')
        if type(available_skills) is not tuple or not available_skills:raise ValueError('skill tuple required')
        for skill in available_skills:_text(skill)
        if len(set(available_skills))!=len(available_skills):raise ValueError('duplicate skills')
        if type(constraints) is not tuple or any(_text(c) not in instruction for c in constraints):raise ValueError('constraints must retain original instruction spans')
        self._source_json,self._memory=_source(memory)
        self._digest=sha256(self._source_json.encode()).hexdigest()
        self._task_json=_json(task);self._task=_task(self._task_json)
        if self._task.get('target_id') and self._task.get('target_label'):
            obj=self._memory.objects.get(self._task['target_id'])
            if obj is None or obj.label!=self._task['target_label']:
                raise ValueError('original explicit target/category disagree with source')
        for hint in model_candidate_ids:
            if hint not in self._memory.objects:raise ValueError('model hint outside source')
        self._hints=tuple(model_candidate_ids)  # provenance only, never a matching allowlist
        self._task_id=task_id;self._visit_id=visit_id;self._instruction=instruction;self._question=question
        self._constraints=constraints;self._region=region_id;self._budget=token_budget;self._skills=available_skills
        self._query=_evidence_query(self._memory,self._task,region_id,token_budget)
        self._initial=self._query.context_json();self._round=1;self._history=[];self._seen=set();self._request=None
        self._status=self._pending_status(self._query)
        if self._query.status=='ready':
            from scene_memory.planner_bridge import build_planner_request
            self._request=build_planner_request(self._query,instruction,available_skills=available_skills);self._status='ready'

    def _pending_status(self, query):
        if query.status == 'ambiguous' and not _observation_targets(self._memory, self._task, query):
            return 'clarification_required'
        return 'needs_evidence'

    def view(self):
        with self._lock:
            observation = None
            if self._status == 'needs_evidence':
                targets = _observation_targets(self._memory, self._task, self._query)
                if targets:
                    observation = ObservationRequest(self._task_id, self._visit_id, self._round,
                        self._region, self._memory.snapshot.map_version, self._memory.snapshot.observation_id,
                        self._digest, targets)
            return PreplanState(self._task_id,self._visit_id,self._round,self._memory.snapshot.map_version,
                self._memory.snapshot.observation_id,self._digest,self._instruction,self._question,
                self._constraints,self._status,self._initial,self._query.context_json(),
                _json([r.model_dump(mode='json') for r in self._history]),self._request,observation)

    def pending_checkpoint(self) -> str:
        """Export pending intent only; no IO, execution or physical-state claim."""
        with self._lock:
            if self._request is not None or self._status not in ('clarification_required','needs_evidence'):
                raise ValueError('only an unready pending session can be checkpointed')
            data=_PendingCheckpoint(schema_version='preplan-pending.v1',
                task_id=self._task_id,visit_id=self._visit_id,round=self._round,
                instruction=self._instruction,question=self._question,constraints=list(self._constraints),
                task_json=self._task_json,region_id=self._region,token_budget=self._budget,
                available_skills=list(self._skills),model_candidate_ids=list(self._hints),
                source_digest=self._digest,map_version=self._memory.snapshot.map_version,
                observation_id=self._memory.snapshot.observation_id,initial_query_json=self._initial,
                current_query_json=self._query.context_json(),status=self._status,history=list(self._history))
            return _json(data.model_dump(mode='json'))

    @classmethod
    def restore_pending(cls,checkpoint_json,*,current_memory,expected_round,
                        task_id,visit_id,instruction,task,region_id,token_budget,
                        available_skills,constraints=(),model_candidate_ids=(),
                        question='请明确指认当前任务的目标；无法确认可以说明。'):
        """Recompute against external expectations and replay original intent gates.

        The caller must obtain the original declaration/current round independently
        of this untrusted file. A checksum is not an authority or a global ledger.
        No ready checkpoint is exported/restored; accepted replies stay consumed
        within the new owner through the original respond/_seen path.
        """
        if type(checkpoint_json) is not str or type(expected_round) is not int or expected_round<1:
            raise ValueError('original checkpoint text and positive expected round required')
        checked=_PendingCheckpoint.model_validate(_load(checkpoint_json))
        if checked.round!=expected_round:
            raise ValueError('checkpoint differs from current expected round')
        session=cls(current_memory,task_id=task_id,visit_id=visit_id,instruction=instruction,
            task=task,region_id=region_id,token_budget=token_budget,available_skills=available_skills,
            constraints=constraints,model_candidate_ids=model_candidate_ids,question=question)
        initial=_load(session.pending_checkpoint())
        data=checked.model_dump(mode='json')
        mutable={'round','status','history','current_query_json'}
        if {k:v for k,v in data.items() if k not in mutable}!={k:v for k,v in initial.items() if k not in mutable}:
            raise ValueError('checkpoint declaration or current scene/source differs')
        for reply in checked.history:
            state=session.respond(reply,current_memory=current_memory)
            if state.request is not None:
                raise ValueError('ready history cannot be restored as pending')
        if session.pending_checkpoint()!=_json(data):
            raise ValueError('checkpoint history/round/query/status differs from recomputed pending state')
        return session

    def respond(self,reply,*,current_memory):
        with self._lock:
            # Reconstruct to catch model_copy bypasses; compare actual current scene, not reply metadata alone.
            reply=ClarificationReply.model_validate(reply.model_dump(mode='python') if isinstance(reply,ClarificationReply) else reply)
            current,_=_source(current_memory)
            if current!=self._source_json:raise ValueError('current scene changed; create a new scene-bound task')
            if reply.reply_id in self._seen:raise ValueError('reply already consumed')
            if self._request is not None:raise ValueError('pre-planning session already ready')
            _reply_binding(reply,self._task_id,self._visit_id,self._round,self._digest,self._memory)
            query=self._query;request=None;status=self._pending_status(query)
            history=self._history+[reply]
            if reply.decision=='confirm':
                query=_selection_query(self._memory,self._task,reply,self._region,self._budget)
                status='needs_evidence'
                if query.status=='ready':
                    from scene_memory.planner_bridge import PlannerRequest
                    data=dict(schema_version='preplan-clarification.v1',task_id=self._task_id,visit_id=self._visit_id,instruction=self._instruction,
                        question=self._question,constraints=list(self._constraints),task_json=self._task_json,
                        task_digest=sha256(self._task_json.encode()).hexdigest(),
                        source_json=self._source_json,source_digest=self._digest,region_id=self._region,
                        token_budget=self._budget,available_skills=list(self._skills),initial_query_json=self._initial,
                        model_candidate_ids=list(self._hints),accepted_reply=reply,history=history)
                    b=ClarificationBinding(**data,declaration_digest=_declaration_digest(data))
                    body=_load(query.context_json());body['clarification']=b.model_dump(mode='json')
                    request=PlannerRequest(self._instruction,_json(body),self._skills);status='ready'
            # Commit only after all source, role, query and PlannerRequest gates.
            self._history=history;self._seen.add(reply.reply_id);self._round+=1
            self._query=query;self._request=request;self._status=status
            return self.view()
