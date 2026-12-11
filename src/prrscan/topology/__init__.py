"""Pluggable membrane topology prediction backends (TMbed, external Phobius/DeepTMHMM2)."""

from prrscan.topology.base import TopologyBackend, get_topology_backend, register_backend
from prrscan.topology.external import ExternalTopologyBackend, parse_3line_topology
from prrscan.topology.tmbed import TMbedBackend

__all__ = [
    "ExternalTopologyBackend",
    "TMbedBackend",
    "TopologyBackend",
    "get_topology_backend",
    "parse_3line_topology",
    "register_backend",
]
