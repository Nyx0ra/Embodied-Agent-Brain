"""Local terminal adapter to U250, exporting requests only; never executes plans."""
from __future__ import annotations
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sys

from . import Fact,Relation,SceneMemory
from .preplan_clarification import ClarificationReply,PreplanSession,_load


def _json(value):return json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)
def _write(path,value):
    with path.open('x',encoding='utf-8') as f:f.write(_json(value)+'\n')
def _memory(raw):
    data=_load(raw['snapshot'].decode('utf-8-sig'))
    if not isinstance(data,dict) or data.get('schema_version') not in {
        'stage1.v1','stage2.v1','fusion.v1','pointcloud-fusion.v1','automatic-point-replay.v1'}:
        raise ValueError('snapshot must use an existing SceneMemory contract; no map_demo conversion')
    ext=_load(raw['extensions'].decode('utf-8-sig')) if 'extensions' in raw else {}
    if type(ext) is not dict or set(ext)-{'facts','relations'}:raise ValueError('invalid extensions')
    factory=SceneMemory.from_snapshot if data['schema_version'].startswith('stage') else SceneMemory.from_fused_snapshot
    return factory(data,facts=[Fact(**x) for x in ext.get('facts',[])],relations=[Relation(**x) for x in ext.get('relations',[])])

def _config(raw,memory):
    d=_load(raw.decode('utf-8-sig'))
    allowed={'task_id','visit_id','instruction','task','region_id','token_budget','available_skills','constraints','model_candidate_ids','question'}
    required={'task_id','visit_id','instruction','task','available_skills'}
    if type(d) is not dict or set(d)-allowed or not required.issubset(d):raise ValueError('invalid U250 request configuration')
    d=dict(d)
    for key in ('available_skills','constraints','model_candidate_ids'):
        values=d.get(key,[])
        if type(values) is not list or any(type(x) is not str for x in values):raise ValueError('configuration lists must contain strings')
        d[key]=tuple(values)
    d.setdefault('region_id',memory.snapshot.region_id);d.setdefault('token_budget',500000)
    return d

def _catalog(memory,config,state):
    candidates=set(_load(state.current_query_json)['candidate_ids']);hints=set(config['model_candidate_ids'])
    return dict(snapshot_metadata=memory.snapshot.model_dump(mode='json',exclude={'objects'}),
      objects=[dict(object_id=i,model_hint=i in hints,query_candidate=i in candidates,
                    description=asdict(memory.describe(i))) for i in sorted(memory.objects)],
      facts=[asdict(x) for x in memory.facts],relations=[asdict(x) for x in memory.relations])

def _show(catalog,output):
    print('完整源候选与证据；model_hint只是提示，不是选择全集。unknown不表示已核实。',file=output)
    print(_json(catalog),file=output)

def _reply(line,state,sequence,kind,ref):
    text=line.strip()
    if text.startswith('reply '):
        data=_load(text[6:])
        if type(data) is not dict:raise ValueError('reply must be an object')
        data=dict(data)
        # Preserve the submitted binding/decision/raw_text, annotate ACTUAL channel provenance.
        data['source_kind']=kind;data['source_ref']=ref
    else:
        if text.startswith('select '):decision='confirm';target=text[7:].strip()
        elif text in ('uncertain','deny'):decision='unclear' if text=='uncertain' else 'deny';target=None
        else:raise ValueError('use select ID, uncertain, deny, list, quit, or reply JSON; no default target')
        data=dict(reply_id=f'{state.task_id}/{state.visit_id}/input-{sequence}',task_id=state.task_id,
          visit_id=state.visit_id,round=state.round,source_digest=state.source_digest,
          map_version=state.map_version,observation_id=state.observation_id,decision=decision,
          target_id=target,referent_role='target',raw_text=line,source_kind=kind,source_ref=ref)
    return ClarificationReply.model_validate(data)

def run_dialogue(snapshot_path,request_path,out_dir,*,command_stream,output,automated,extensions_path=None):
    """One local single-owner session; automated streams MUST be declared."""
    if type(automated) is not bool:raise ValueError('explicit input mode required')
    if not automated and not command_stream.isatty():raise ValueError('non-TTY input requires --test-input; cannot claim human input')
    paths={'snapshot':Path(snapshot_path).resolve(),'request':Path(request_path).resolve()}
    if extensions_path is not None:paths['extensions']=Path(extensions_path).resolve()
    raw={key:path.read_bytes() for key,path in paths.items()}
    memory=_memory(raw);config=_config(raw['request'],memory)
    session=PreplanSession(memory,**config);initial=session.view()
    out=Path(out_dir).resolve()
    if out.exists():raise FileExistsError('out-dir must be fresh; existing data will not be overwritten')
    out.mkdir(parents=True,exist_ok=False);(out/'inputs').mkdir();(out/'states').mkdir()
    mode='automated_test' if automated else 'interactive_terminal'
    kind='synthetic_fixture' if automated else 'declared_user_reply'
    for key,body in raw.items():
        with (out/'inputs'/f'{key}.original.json').open('xb') as f:f.write(body)
    _write(out/'input_manifest.json',dict(input_mode=mode,source_kind=kind,
       inputs={k:dict(path=str(paths[k]),bytes=len(v),sha256=sha256(v).hexdigest()) for k,v in raw.items()},
       human_validation=False,model_calls=0,physical_result=False))
    catalog=_catalog(memory,config,initial);_write(out/'catalog.json',catalog);_write(out/'initial_state.json',asdict(initial))
    exported=False;sequence=0;reason='eof';code=0
    with (out/'events.jsonl').open('x',encoding='utf-8') as events:
        event_index=0
        def log(outcome,**values):
            nonlocal event_index
            event_index+=1
            events.write(json.dumps(dict(event=event_index,input=sequence,input_mode=mode,
               source_kind=kind,outcome=outcome,**values),ensure_ascii=False,allow_nan=False)+'\n');events.flush()
        def source_same():
            return all(path.read_bytes()==raw[k] for k,path in paths.items())
        def export_if_ready():
            nonlocal exported
            state=session.view()
            if state.request is not None and not exported:
                if not source_same():return False
                _write(out/'planner_request.json',asdict(state.request));exported=True
                log('planner_request_exported',path=str(out/'planner_request.json'))
                print('已导出PlannerRequest；未发送模型、未执行计划。可quit退出。',file=output)
            return True
        try:
            print('本地计划前澄清：不调用模型、不执行任务。输入模式='+mode,file=output)
            print('原指令='+_json(config['instruction'])+'；约束='+_json(config['constraints']),file=output)
            _show(catalog,output)
            if initial.status == 'clarification_required':
                print('命令：select 完整对象ID | uncertain | deny | list | quit；也可 reply 完整U250-JSON。',file=output)
            if not export_if_ready():reason='source_changed';code=3
            else:
                while True:
                    state=session.view()
                    print(f'task={state.task_id} visit={state.visit_id} round={state.round} map={state.map_version} source={state.source_digest} status={state.status}',file=output)
                    query=json.loads(state.current_query_json)
                    if state.status == 'needs_evidence':
                        reason='needs_evidence'
                        if state.observation_request:
                            _write(out/'observation_request.json',asdict(state.observation_request))
                            log('observation_requested',path='observation_request.json')
                            print('请补观察指定对象的未知或冲突属性，详见 observation_request.json。',file=output)
                        else:
                            print('当前查询无法交给规划器，需检查证据或配置。',query['status'],file=output)
                        break
                    if state.status == 'clarification_required':
                        print('澄清问题='+_json(state.question),file=output)
                    print('当前查询状态='+_json({k:query[k] for k in ('status','selected_object_id','candidate_ids','missing_fact_ids','missing_capabilities','unknown_fields','needs_followup')}),file=output);output.flush()
                    line=command_stream.readline()
                    if line=='':reason='eof';break
                    sequence+=1;log('input',raw_line=line)
                    text=line.strip()
                    if text=='quit':reason='quit';break
                    if not source_same():log('rejected',detail='source_changed');reason='source_changed';code=3;break
                    if text=='list':_show(catalog,output);log('catalog_displayed');continue
                    try:
                        reply=_reply(line,state,sequence,kind,str(out/'events.jsonl')+'#input='+str(sequence))
                        current=_memory({k:path.read_bytes() for k,path in paths.items()})
                        # No UI-side defaulting or ready flag: U250 owns all semantic/evidence gates.
                        result=session.respond(reply,current_memory=current)
                        log('accepted',reply=reply.model_dump(mode='json'),status=result.status,round=result.round)
                        _write(out/'states'/f'{sequence:04d}.json',asdict(result))
                        if not export_if_ready():log('rejected',detail='source_changed');reason='source_changed';code=3;break
                    except (ValueError,TypeError,KeyError) as error:
                        log('rejected',detail=str(error));print('未接受：'+str(error),file=output)
        except KeyboardInterrupt:
            reason='interrupt';code=130;log('interrupted')
        except (OSError,UnicodeError) as error:
            reason='source_changed';code=3;log('rejected',detail=str(error))
        final=session.view()
        _write(out/'final_status.json',dict(exit_reason=reason,exit_code=code,input_mode=mode,
          human_validation=False,task_completed=False,physical_result=False,
          planner_request_exported=exported,state=asdict(final)))
        log('session_closed',exit_reason=reason,request_exported=exported,task_completed=False)
        print(f'会话结束：{reason}；request_exported={exported}；未执行任务。',file=output)
    return code

def main(argv=None,*,stdin=None,stdout=None):
    parser=argparse.ArgumentParser(description='Local U250 clarification, no model or robot calls')
    parser.add_argument('snapshot',type=Path);parser.add_argument('--request',required=True,type=Path)
    parser.add_argument('--out-dir',required=True,type=Path);parser.add_argument('--extensions',type=Path)
    parser.add_argument('--test-input',type=Path,help='Automated UTF-8 command stream; always synthetic_fixture')
    args=parser.parse_args(argv);out=stdout or sys.stdout
    try:
        if args.test_input is not None:
            with args.test_input.open(encoding='utf-8-sig') as stream:
                return run_dialogue(args.snapshot,args.request,args.out_dir,command_stream=stream,
                    output=out,automated=True,extensions_path=args.extensions)
        return run_dialogue(args.snapshot,args.request,args.out_dir,command_stream=stdin or sys.stdin,
                    output=out,automated=False,extensions_path=args.extensions)
    except (OSError,ValueError,TypeError,KeyError) as error:
        print(json.dumps({'error':type(error).__name__,'detail':str(error)},ensure_ascii=False),file=out);return 2

if __name__=='__main__':raise SystemExit(main())
