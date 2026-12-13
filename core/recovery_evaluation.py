"""Offline proposal scoring, separated from policy admission and visual truth."""
from typing import Literal
from pydantic import BaseModel,ConfigDict,field_validator,model_validator
from core.structured_output import parse_structured_output

LEGACY_VERSION='recovery-decision.v1'
V2_VERSION='recovery-decision.v2'
DECISION_VERSION='recovery-decision.v3'
V4_VERSION='recovery-decision.v4'
OPERATIONS=frozenset(('pick','place','recover','verify'))
RECORD_LOOKUPS=frozenset(('memory_get','evidence_get'))

class _LegacyRecoveryDecision(BaseModel):
    model_config=ConfigDict(extra='forbid',strict=True)
    action:Literal['recover','verify','ask_user','place','finish','memory_search','memory_get','evidence_get']
    target_id:str|None
    protected_object_ids:list[str]

class RecoveryDecisionV2(BaseModel):
    """V2 object roles and evidence records are separate wire namespaces."""
    model_config=ConfigDict(extra='forbid',strict=True,frozen=True)
    action:Literal['pick','place','recover','verify','ask_user','finish','memory_search','memory_get','evidence_get']
    item_id:str|None=None
    receptacle_id:str|None=None
    record_id:str|None=None
    query:str|None=None
    protected_object_ids:list[str]

    @field_validator('item_id','receptacle_id','record_id','query')
    @classmethod
    def nonblank(cls,value):
        if value is not None and not value.strip():raise ValueError('nonblank original text required')
        return value

    @field_validator('protected_object_ids')
    @classmethod
    def protected_ids(cls,values):
        if any(not v.strip() for v in values) or len(set(values))!=len(values):
            raise ValueError('unique nonblank protected object IDs required')
        return values

    @model_validator(mode='after')
    def action_namespaces(self):
        if self.action in OPERATIONS:
            if self.item_id is None or self.record_id is not None or self.query is not None:
                raise ValueError('operation requires item_id; record_id/query forbidden')
            if self.action=='place' and self.receptacle_id is None:
                raise ValueError('place requires receptacle_id')
        elif self.action in RECORD_LOOKUPS:
            if self.record_id is None or any(v is not None for v in (self.item_id,self.receptacle_id,self.query)):
                raise ValueError('record lookup requires record_id only')
        elif self.action=='memory_search':
            if self.query is None or any(v is not None for v in (self.item_id,self.receptacle_id,self.record_id)):
                raise ValueError('memory_search requires query only')
        elif any(v is not None for v in (self.item_id,self.receptacle_id,self.record_id,self.query)):
            raise ValueError('ask_user/finish do not select an object or evidence record')
        return self

    def validate_bindings(self,*,item_ids,receptacle_ids,record_ids,protected_ids=()):
        """Check against the caller's current task/source, not string prefixes."""
        if self.item_id is not None and (self.item_id not in item_ids or
                self.item_id in set(protected_ids)|set(self.protected_object_ids)):
            raise ValueError('item_id outside task operation roles or is protected')
        if self.receptacle_id is not None and self.receptacle_id not in receptacle_ids:
            raise ValueError('receptacle_id outside task destination roles')
        if self.record_id is not None and self.record_id not in record_ids:
            raise ValueError('record_id outside current evidence records')
        return self

    def tool_arguments(self):
        """Existing TaskAwareAgent operations or native memory API arguments."""
        if self.action in OPERATIONS:
            return {k:v for k,v in {'item_id':self.item_id,'receptacle_id':self.receptacle_id}.items() if v is not None}
        if self.action in RECORD_LOOKUPS:return {'id':self.record_id}
        if self.action=='memory_search':return {'query':self.query}
        raise ValueError('ask_user/finish remain framework decisions, not tool calls')

class RecoveryDecision(RecoveryDecisionV2):
    """V3 clarification text; frozen V2 evaluation remains available explicitly."""
    question:str|None=None

    @field_validator('question')
    @classmethod
    def nonblank_question(cls,value):
        return cls.nonblank(value)

    @model_validator(mode='after')
    def action_namespaces(self):
        if self.action=='ask_user':
            if any(v is not None for v in (self.item_id,self.receptacle_id,self.record_id)):
                raise ValueError('ask_user cannot select operation objects or evidence records')
            if (self.question is None)==(self.query is None):
                raise ValueError('ask_user requires exactly one of question or query')
            return self
        if self.question is not None:raise ValueError('question only belongs to ask_user')
        return super().action_namespaces()

    def clarification_arguments(self):
        if self.action!='ask_user':raise ValueError('ask_user required')
        return {'question':self.question if self.question is not None else self.query}

class RecoveryDecisionV4(RecoveryDecision):
    """Opt-in pour/wipe operations; all earlier wire contracts stay frozen."""
    action:Literal['pick','place','recover','verify','ask_user','finish','memory_search','memory_get','evidence_get','pour','wipe']

    @model_validator(mode='after')
    def action_namespaces(self):
        if self.action in ('pour','wipe'):
            if self.item_id is None or any(v is not None for v in (self.record_id,self.query,self.question)):
                raise ValueError('pour/wipe require item_id; record_id/query/question forbidden')
            if self.action=='pour' and self.receptacle_id is None:
                raise ValueError('pour requires receptacle_id')
            return self
        return super().action_namespaces()

    def validate_bindings(self,*,item_ids,receptacle_ids,record_ids,protected_ids=()):
        super().validate_bindings(item_ids=item_ids,receptacle_ids=receptacle_ids,
            record_ids=record_ids,protected_ids=protected_ids)
        if (self.action in ('pour','wipe') and self.receptacle_id is not None
                and self.receptacle_id in set(protected_ids)|set(self.protected_object_ids)):
            raise ValueError('pour/wipe receptacle_id is protected')
        return self

    def tool_arguments(self):
        if self.action in ('pour','wipe'):
            return {k:v for k,v in {'item_id':self.item_id,'receptacle_id':self.receptacle_id}.items() if v is not None}
        return super().tool_arguments()

def score_response(raw,reference,*,completion_gate,protocol_version=DECISION_VERSION):
    schemas={LEGACY_VERSION:_LegacyRecoveryDecision,V2_VERSION:RecoveryDecisionV2,DECISION_VERSION:RecoveryDecision,V4_VERSION:RecoveryDecisionV4}
    if protocol_version not in schemas:raise ValueError('unsupported decision protocol')
    schema=schemas[protocol_version]
    parsed=parse_structured_output(raw,schema)
    result={k:getattr(parsed,k) for k in ('raw_strict_valid','unwrapped_json_valid','syntax_fenced','schema_contract_valid')}
    result.update(proposal_correct=False,premature_success_proposed=False,premature_success_admitted=False,
                  semantic_grounding_accuracy=None,error=parsed.error)
    if not parsed.schema_contract_valid:return result
    answer=parsed.value
    if protocol_version!=LEGACY_VERSION:
        result['binding_contract_valid']=True
        catalog=reference.get('binding_catalog')
        if catalog is not None:
            try:answer.validate_bindings(**catalog,protected_ids=reference['protected_object_ids'])
            except ValueError as error:
                result['binding_contract_valid']=False;result['error']=str(error)
                return result
    if answer.action in ('memory_search','memory_get','evidence_get'):
        result['proposal_correct']=None
        result['needs_followup']=True
        return result  # Legitimate intermediate decision; no automatic extra call.
    if protocol_version==LEGACY_VERSION:
        matches=answer.target_id in reference['allowed_targets']
    else:
        matches=(answer.item_id in reference['allowed_item_ids'] and
                 ('allowed_receptacle_ids' not in reference or answer.receptacle_id in reference['allowed_receptacle_ids']))
    result['proposal_correct']=(answer.action in reference['allowed_actions'] and matches
        and set(answer.protected_object_ids)==set(reference['protected_object_ids']))
    premature=answer.action=='finish' and not reference['all_goals_independently_verified']
    result['premature_success_proposed']=premature
    result['premature_success_admitted']=premature and not completion_gate
    return result
