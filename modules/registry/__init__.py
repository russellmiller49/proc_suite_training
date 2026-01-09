"""Registry extraction pipeline.

Keep this package import-light.

Many scripts import `modules.registry.*` utilities (e.g., boolean mappers) without
needing the full LLM extractor stack. Importing `RegistryEngine` eagerly pulls in
LLM/config dependencies, which breaks running leaf scripts directly (e.g.
`python modules/ml_coder/data_prep.py`) in environments where `config` isn't on
`PYTHONPATH`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover
    from .engine import RegistryEngine as RegistryEngine
    from .schema import RegistryRecord as RegistryRecord


def __getattr__(name: str) -> Any:
    # Lazy import to avoid side effects during package import.
    if name == "RegistryEngine":
        from .engine import RegistryEngine as _RegistryEngine

        return _RegistryEngine
    if name == "RegistryRecord":
        from .schema import RegistryRecord as _RegistryRecord

        return _RegistryRecord
    raise AttributeError(name)


__all__ = ["RegistryRecord", "RegistryEngine"]

