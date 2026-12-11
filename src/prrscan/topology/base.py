"""Abstract base class and registry for pluggable topology backends."""

from __future__ import annotations

from abc import ABC, abstractmethod

from prrscan.models import TopologyResult


class TopologyBackend(ABC):
    """Abstract interface for signal peptide / TM helix / orientation prediction."""

    name: str = "base"

    @abstractmethod
    def predict(self, sequences: dict[str, str]) -> dict[str, TopologyResult]:
        """Predict membrane topology for a batch of protein sequences."""


_BACKEND_REGISTRY: dict[str, type[TopologyBackend]] = {}


def register_backend(name: str, cls: type[TopologyBackend]) -> None:
    """Register a TopologyBackend implementation by name."""
    _BACKEND_REGISTRY[name.lower()] = cls


def get_topology_backend(name: str, **kwargs: object) -> TopologyBackend:
    """Instantiate a registered TopologyBackend by name."""
    key = name.lower()
    if key not in _BACKEND_REGISTRY:
        available = ", ".join(sorted(_BACKEND_REGISTRY))
        raise ValueError(f"Unknown topology backend '{name}'. Available: {available}")
    return _BACKEND_REGISTRY[key](**kwargs)
