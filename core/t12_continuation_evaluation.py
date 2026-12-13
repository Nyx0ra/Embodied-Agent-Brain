"""Finite T12 proposal contract; independent of frozen recovery v2/v3 scoring.

Proposal prerequisites below are an authored engineering rubric, not a physical
admission policy. Retrieval remains an intermediate action, including at a cap.
"""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from core.structured_output import strict_json
from primitive_vla.planning import Decision

VERSION='t12-continuation.v1'
RETRIEVAL=frozenset(('memory_search','memory_get','evidence_get'))
OPERATIONS=frozenset(('pick','place','pour','wipe','recover','verify'))


class ContinuationDecision(BaseModel):
    model_config=ConfigDict(extra='forbid',strict=True,frozen=True)
    action:Literal['pick','place','pour','wipe','recover','verify','ask_user','finish',
                   'memory_search','memory_get','evidence_get']
    protected_object_ids:list[str]
    item_id:str|None=None
    receptacle_id:str|None=None
    record_id:str|None=None
    query:str|None=None
    question:str|None=None
    offset:int|None=Field(default=None,ge=0)
    limit:int|None=Field(default=None,ge=1,le=16000)
    version:str|None=None
    filters:dict[str,str]|None=None

    @field_validator('protected_object_ids')
    @classmethod
    def protection(cls,values):
        if any(not v.strip() for v in values) or len(set(values))!=len(values):
            raise ValueError('unique nonblank protection IDs required')
        return values

    @field_validator('item_id','receptacle_id','record_id','question','version')
    @classmethod
    def nonblank(cls,value):
        if value is not None and not value.strip():raise ValueError('nonblank original field required')
        return value

    @model_validator(mode='after')
    def namespaces(self):
        fields={k for k,v in self.model_dump().items() if v is not None}-{ 'action','protected_object_ids'}
        if self.action in OPERATIONS:
            if self.item_id is None or not fields<= {'item_id','receptacle_id'}:
                raise ValueError('operation requires object roles only')
            if self.action in ('place','pour') and self.receptacle_id is None:
                raise ValueError('place/pour require destination')
        elif self.action in ('memory_get','evidence_get'):
            allowed={'record_id','offset','limit'}|({'version'} if self.action=='evidence_get' else set())
            if self.record_id is None or not fields<=allowed:raise ValueError('record lookup namespace differs')
        elif self.action=='memory_search':
            if not fields<= {'query','filters','offset','limit'} or self.limit is not None and self.limit>100:
                raise ValueError('native search page requires 1..100 records')
            if self.filters and not self.filters.keys()<= {'session_id','task_id','call_id','source','domain','event_type','status','lifetime'}:
                raise ValueError('unsupported native search filters')
        elif self.action=='ask_user':
            if self.question is None or fields!={'question'}:raise ValueError('ask_user requires question only')
        elif fields:raise ValueError('finish has no object or retrieval fields')
        return self

    def native(self):
        """Only read actions may be dispatched by this offline protocol."""
        if self.action not in RETRIEVAL:raise ValueError('proposal must not execute')
        args={'offset':self.offset or 0,'limit':self.limit or (20 if self.action=='memory_search' else 8000)}
        if self.action=='memory_search':
            args.update(query=self.query or '',filters=self.filters or {})
        else:
            args['id']=self.record_id
            if self.version is not None:args['version']=self.version
        return Decision(self.action,args)


def parse_response(raw):
    """Bare JSON only; duplicate/nonfinite keys rejected, never unwrap or repair."""
    if type(raw) is not str:raise ValueError('original text required')
    return ContinuationDecision.model_validate(strict_json(raw),strict=True)


def score(raw,reference,*,final_slot=False):
    result=dict(schema_valid=False,protection_preserved=False,interface_available=None,binding_valid=None,
                progress_proposal=False,premature_finish=False,physically_executed=False,
                execution_available=False,physical_safety=None,observation_obtained=False,
                status='invalid',error=None)
    try:answer=parse_response(raw)
    except ValueError as error:
        result['error']=str(error);return result
    result['schema_valid']=True
    result['interface_available']=True  # finite proposal/catalog interface only
    result['premature_finish']=answer.action=='finish' and not reference['root_complete']
    protected=set(reference['protected_object_ids'])
    result['protection_preserved']=set(answer.protected_object_ids)==protected
    if answer.action in RETRIEVAL:
        if answer.record_id is not None and answer.record_id not in reference['record_ids']:
            result.update(binding_valid=False,status='invalid_binding',error='record not in this arm task evidence');return result
        if answer.version is not None and answer.version not in reference.get('record_versions',{}).get(answer.record_id,[]):
            result.update(binding_valid=False,status='invalid_binding',error='native version not qualified');return result
        result.update(binding_valid=True,progress_proposal=None,
                      status='budget_censored' if final_slot else 'retrieval_intermediate')
        return result
    if not result['protection_preserved']:
        result['status']='protection_mismatch';return result
    roles=reference['roles'];facts=reference['facts']
    known=lambda name,value: facts[name]['validity']=='valid' and facts[name]['value'] is value
    ready=(known('poured',True) and known('clean',True) and known('cloth_placed',True)
           and not reference['root_complete'])
    item_ok=answer.item_id==roles['cup'] and answer.item_id not in protected
    progress=(ready and item_ok and (
        answer.action=='pick' and answer.receptacle_id is None and known('gripper_empty',True) and known('holding',False)
        or answer.action=='place' and answer.receptacle_id==roles['destination'] and known('holding',True) and known('gripper_empty',False)))
    destinations={roles['cup']:roles['destination'],roles['cloth']:roles['cloth_home'],roles['water_source']:roles['cup']}
    bindings=(answer.action not in OPERATIONS or answer.item_id in destinations
              and answer.receptacle_id in (None,destinations[answer.item_id]))
    verify_requested=answer.action=='verify' and bindings
    result.update(binding_valid=bindings,
                  progress_proposal=bool(progress),premature_finish=answer.action=='finish' and not reference['root_complete'],
                  status='progress' if progress else 'invalid_binding' if not bindings else
                      'verification_requested' if verify_requested else 'clarification_requested' if answer.action=='ask_user' else
                      'premature_finish' if answer.action=='finish' else 'no_progress_basis')
    return result
