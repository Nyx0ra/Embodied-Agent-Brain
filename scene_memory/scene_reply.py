"""U269 single-question A-side bridge; activated after recorded baseline RED.

Consumes the existing U250 reply and original TaskService, not a new server.
Single owner, synchronous submission before the resumed runner may execute.
"""
import asyncio
from dataclasses import dataclass
from hashlib import sha256

from scene_memory.preplan_clarification import ClarificationReply,PreplanState

@dataclass(frozen=True)
class ReplySubmission:
    state: PreplanState
    resumed: asyncio.Task
    framework_user_record_id: str
    raw_answer_sha256: str

class SceneReplyBoundary:
    def __init__(self,service,session_id,preplan,*,source_kind):
        if source_kind not in ('synthetic_fixture','declared_user_reply'):
            raise ValueError('Explicit provenance channel required; not authenticated identity')
        state=preplan.view();session=service.agent.sessions[session_id]
        if state.request is not None or session.status!='waiting_user' or session.goal!=state.instruction or session.question!=state.question:
            raise ValueError('Existing matching pending question required')
        previous=service.tasks.get(session_id)
        if previous is None or not previous.done():raise ValueError('Pending runner is not settled')
        self._service=service;self._session_id=session_id;self._preplan=preplan;self._source_kind=source_kind
        self._framework_task=session.task_id;self._question_record=session.last_result_record_id
        self._pending=(state.task_id,state.visit_id,state.round,state.source_digest,state.map_version,state.observation_id)
        self._closed=False

    def submit_terminal(self,*,current_memory,command_stream,output):
        """One native-host terminal answer, reusing U251 parsing and U269 admission.

        The boundary's declared source_kind remains authoritative; no human-study claim.
        Raw input including whitespace/newline is journaled before resumed planning.
        """
        import json
        from dataclasses import asdict
        from .clarify_cli import _reply
        if self._source_kind=='declared_user_reply' and not command_stream.isatty():
            raise ValueError('non-TTY terminal input must be declared synthetic_fixture')
        state=self._preplan.view()
        print(json.dumps({'instruction':state.instruction,'constraints':list(state.constraints),
            'question':state.question,'round':state.round,'map_version':state.map_version,
            'objects':[asdict(current_memory.describe(i)) for i in sorted(current_memory.objects)],
            'source_kind':self._source_kind},ensure_ascii=False),file=output)
        print('select ID | uncertain | deny; unknown remains unknown',file=output);output.flush()
        line=command_stream.readline()
        if not line:raise ValueError('No terminal reply; no resume')
        reply=_reply(line,state,state.round,self._source_kind,'terminal://current-bound-question')
        return self.submit(line,{'reply':reply},current_memory=current_memory)

    def submit(self,answer,payload,*,current_memory):
        if self._closed:raise ValueError('This question already consumed or blocked')
        if type(answer) is not str or not answer.strip():raise ValueError('Original nonempty answer required')
        # No arbitrary top-level passthrough; especially no reserved answer override.
        if type(payload) is not dict or set(payload)!={'reply'}:
            raise ValueError('Only the existing typed reply is accepted; reserved keys forbidden')
        raw=payload['reply']
        reply=ClarificationReply.model_validate(raw.model_dump(mode='python') if isinstance(raw,ClarificationReply) else raw)
        if reply.raw_text!=answer or reply.source_kind!=self._source_kind:
            raise ValueError('Original answer/provenance does not match typed reply')
        state=self._preplan.view();session=self._service.agent.sessions[self._session_id]
        if (state.task_id,state.visit_id,state.round,state.source_digest,state.map_version,state.observation_id)!=self._pending:
            raise ValueError('Project question changed; bind a fresh current question explicitly')
        previous=self._service.tasks.get(self._session_id)
        if (session.task_id!=self._framework_task or session.status!='waiting_user' or
            session.last_result_record_id!=self._question_record or session.question!=state.question or
            session.goal!=state.instruction or previous is None or not previous.done()):
            raise ValueError('Framework task/question changed or runner active')
        # Original U250 checks task/visit/round/scene/object/role/evidence, then commits.
        # Expected validation refusal happens before any original framework write.
        result=self._preplan.respond(reply,current_memory=current_memory)
        digest=sha256(answer.encode('utf-8')).hexdigest()
        controlled={'go2_reply':reply.model_dump(mode='json'),'go2_preplan':{
            'task_id':state.task_id,'visit_id':state.visit_id,'answered_round':state.round,
            'next_round':result.round,'source_digest':state.source_digest,'map_version':state.map_version,
            'observation_id':state.observation_id,'instruction':state.instruction,'constraints':list(state.constraints),
            'framework_session_id':self._session_id,'framework_task_id':self._framework_task,
            'question_record_id':self._question_record,'raw_answer_sha256':digest,
            'status':result.status,'PlannerRequest_present':result.request is not None,
            'source_kind':reply.source_kind,'physical_completion_verified':False}}
        try:
            resumed=self._service.respond(self._session_id,answer,controlled)
            record=self._service.agent.memory.get(session.last_result_record_id)
            if (record.session_id!=self._session_id or record.task_id!=self._framework_task or
                record.event_type!='user_input' or record.payload.get('answer')!=answer or
                record.payload.get('go2_reply')!=controlled['go2_reply'] or
                record.payload.get('go2_preplan')!=controlled['go2_preplan']):
                raise RuntimeError('Original framework reply receipt mismatch')
        except Exception:
            # No distributed transaction claim. Project state may have committed;
            # do not export/retry a ready request after a transport/storage error.
            self._closed=True;self._service.agent.pause(self._session_id)
            raise
        self._closed=True
        return ReplySubmission(result,resumed,record.id,digest)
