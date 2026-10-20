"""Fig: behavior prompts to reproducible elicitation protocols.

Public APIs load lazily so native engine environments can use stdlib-only
intervention adapters without importing model-provider dependencies.
"""

from importlib import import_module

__version__ = "0.3.0"
__all__ = [
    "BehaviorTaxonomy",
    "ElicitationProtocol",
    "Fig",
    "GameSelector",
    "InterventionOpportunity",
    "InterventionSelector",
    "EvaluatorBuilder",
    "EvaluatorBundle",
]
_EXPORTS = {
    "BehaviorTaxonomy": "models",
    "ElicitationProtocol": "models",
    "InterventionOpportunity": "models",
    "Fig": "pipeline",
    "GameSelector": "selection",
    "InterventionSelector": "selection",
    "EvaluatorBuilder": "evaluators",
    "EvaluatorBundle": "evaluators",
}


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f".{_EXPORTS[name]}", __name__), name)
    globals()[name] = value
    return value
