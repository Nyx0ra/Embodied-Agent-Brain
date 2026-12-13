"""Future-protocol JSON normalization; historical raw responses stay unchanged."""
from dataclasses import dataclass
import json
import re
from typing import Any

@dataclass(frozen=True)
class StructuredOutput:
    raw_text:str
    normalized_text:str
    raw_strict_valid:bool
    unwrapped_json_valid:bool
    syntax_fenced:bool
    schema_contract_valid:bool
    value:Any=None
    error:str|None=None

def strict_json(text):
    def unique(pairs):
        data={}
        for key,value in pairs:
            if key in data:raise ValueError('duplicate JSON key')
            data[key]=value
        return data
    def nonfinite(value):raise ValueError('non-finite JSON constant')
    value=json.loads(text,object_pairs_hook=unique,parse_constant=nonfinite)
    json.dumps(value,allow_nan=False)
    return value

def parse_structured_output(raw_text,schema)->StructuredOutput:
    if type(raw_text) is not str:raise ValueError('original response text required')
    normalized=raw_text;raw_valid=False;json_valid=False;fenced=False
    try:
        try:
            value=strict_json(raw_text);raw_valid=True
        except (ValueError,TypeError,OverflowError):
            match=re.fullmatch(r'```(?:json)?[ \t]*\r?\n(.*?)\r?\n```',raw_text.strip(),re.DOTALL)
            if match is None or '```' in match[1]:raise ValueError('expected JSON or one whole single-level JSON fence')
            normalized=match[1];fenced=True;value=strict_json(normalized)
        json_valid=True
        checked=schema.model_validate(value,strict=True)
        return StructuredOutput(raw_text,normalized,raw_valid,json_valid,fenced,True,checked)
    except (ValueError,TypeError,OverflowError) as error:
        return StructuredOutput(raw_text,normalized,raw_valid,json_valid,fenced,False,error=str(error))

def json_request(messages,*,max_tokens=512):
    """Prepare only; provider qualification and call authorization are separate."""
    if type(messages) is not list or not messages:raise ValueError('messages required')
    if type(max_tokens) is not int or not 1<=max_tokens<=512:raise ValueError('output cap must be 1..512')
    return {'model':'qwen3.7-max-2026-06-08','messages':messages,'max_tokens':max_tokens,
            'temperature':0,'enable_thinking':False,'stream':False,'response_format':{'type':'json_object'}}
