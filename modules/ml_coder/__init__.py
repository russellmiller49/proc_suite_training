"""Machine learning utilities for the CPT coder and registry predictor.

IMPORTANT: keep this module lightweight.

Several submodules (e.g. registry predictor/schema) load external resources on
import. Eager imports here can cause unrelated scripts (like model training) to
fail just by importing a single helper from `modules.ml_coder.*`.

We therefore expose public symbols via **lazy imports** (PEP 562).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

__all__ = [
    # CPT predictor
    "MLCoderService",
    "MLCoderPredictor",
    # Registry predictor
    "RegistryMLPredictor",
    "RegistryFieldPrediction",
    "RegistryCaseClassification",
    # Registry training
    "train_registry_model",
    "evaluate_registry_model",
    "train_and_evaluate_registry",
]

if TYPE_CHECKING:
    # These are only for type-checkers; they won't execute at runtime.
    from .predictor import MLCoderPredictor, MLCoderService
    from .registry_predictor import RegistryCaseClassification, RegistryFieldPrediction, RegistryMLPredictor
    from .registry_training import evaluate_registry_model, train_and_evaluate as train_and_evaluate_registry
    from .registry_training import train_registry_model


def __getattr__(name: str) -> Any:
    if name in {"MLCoderService", "MLCoderPredictor"}:
        from . import predictor as _predictor

        return getattr(_predictor, name)

    if name in {"RegistryMLPredictor", "RegistryFieldPrediction", "RegistryCaseClassification"}:
        from . import registry_predictor as _registry_predictor

        return getattr(_registry_predictor, name)

    if name in {"train_registry_model", "evaluate_registry_model", "train_and_evaluate_registry"}:
        from . import registry_training as _registry_training

        if name == "train_and_evaluate_registry":
            return getattr(_registry_training, "train_and_evaluate")
        return getattr(_registry_training, name)

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__))
