"""Expose the contract classes without requiring Pydantic for JSON-only readers."""
from importlib import import_module

__all__ = [
    "SensorFramePacket",
    "SceneObjectNode",
    "SceneGraphDelivery",
    "SPAVStepPlanResult",
]


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(name)
    value = getattr(import_module(".contracts", __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()).union(__all__))
