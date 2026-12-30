"""Use the reviewed extension points. The stock run_en.py is never patched."""
from hashlib import sha256
from inspect import signature
import json
import logging
from pathlib import Path

_LEGACY_SHA256 = "0aad051e788fb50d243c7e29e8df6b9c9e2395d0a596972e552dc5fd27eff747"
_NATIVE_SHA256 = "959c7f5f3128b52bfa3b2febeab902b700c5bdf4b470e59b3e2b21d668e83db8"

# Positional and keyword forms used by fixed admission and story restore.
_STORY_START = ("number", "run_id", "task_id", "client", "limits", "evidence", "registry_for", "action_names")
_BRIDGE_CALLS = (
    ("fixed_host", 0, ("observe", "open_trial", "hand", "lease", "active_controllers", "station_exclusion")),
    ("inspect_fixed_host", 2, ()),
    ("story_evidence", 2, ()),
    ("story_evidence", 2, ("folder", "frame_source", "review_source", "cup_source", "effect_source", "clock")),
    ("connect_story", 1, _STORY_START),
    ("connect_story", 1, (*_STORY_START, "checkpoint", "scene_version", "include_hume")),
    ("story_progress", 1, ()),
    ("reviewed_session_class", 0, ()),
    ("story_registry", 2, ("actions", "native_registry", "session_for")),
)


def reviewed_bridge():
    """Choose the complete installed interface or the explicit 8d83da9 compatibility path."""
    from agent_v1.scene_bridge import continuation

    path = Path(continuation.__file__)
    fingerprint = sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if fingerprint == _LEGACY_SHA256:
        from types import SimpleNamespace
        from .topagent_evidence import StoryEvidence
        from .topagent_fixed import FixedHost, inspect_fixed_host
        from .topagent_integration import connect_story, story_progress
        return SimpleNamespace(fixed_host=FixedHost, inspect_fixed_host=inspect_fixed_host,
                               connect_story=connect_story, story_progress=story_progress,
                               story_evidence=StoryEvidence), "8d83da9_project_adapter"
    for name, positional, keywords in _BRIDGE_CALLS:
        try:
            signature(getattr(continuation, name, None)).bind(*([None] * positional), **dict.fromkeys(keywords))
        except (TypeError, ValueError):
            logging.getLogger(__name__).warning("Incompatible TopAgent continuation entry %s", name)
            raise ValueError("incompatible_topagent_continuation") from None
    # New compatible local continuations have their own provenance label. The
    # installation verifier still checks the staged sources against its manifest.
    if fingerprint != _NATIVE_SHA256:
        logging.getLogger(__name__).warning("Compatible TopAgent continuation LF SHA-256 %s at %s",
                                            fingerprint, path)
        return continuation, "compatible_native_continuation"
    return continuation, "1915506_native_continuation"


def client_for(turns):
    from agent_v1.llm import ChatClient

    def recorded(url, headers, body, timeout):
        name, args = turns.popleft()
        call = dict(id=f"replay_{len(json.loads(body)['messages'])}", type="function",
                    function=dict(name=name, arguments=json.dumps(args)))
        message = dict(role="assistant", content=None, tool_calls=[call])
        return 200, json.dumps(dict(choices=[dict(message=message, finish_reason="tool_calls")])).encode()

    return ChatClient(transport=recorded, environ={}, max_calls=40)
