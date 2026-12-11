"""Core data structures for PRRscan's evidence-driven 3-layer architecture."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Optional


@dataclass(frozen=True)
class DomainHit:
    """Single HMM domain hit returned by pyhmmer in Layer 1."""

    query_id: str
    hmm_name: str
    hmm_accession: str
    source_db: str
    category: str
    env_from: int  # 1-based inclusive
    env_to: int  # 1-based inclusive
    ali_from: int  # 1-based inclusive
    ali_to: int  # 1-based inclusive
    evalue: float
    bitscore: float
    hmm_motifs: tuple[tuple[str, str, int, int], ...] = ()

    @property
    def length(self) -> int:
        return max(0, self.env_to - self.env_from + 1)

    @property
    def midpoint(self) -> float:
        return (self.env_from + self.env_to) / 2.0


@dataclass(frozen=True)
class TopologySegment:
    """Continuous membrane/compartment segment along a protein sequence (1-based)."""

    label: Literal["SP", "TM", "IN", "OUT", "BETA"]
    start: int  # 1-based inclusive
    end: int  # 1-based inclusive

    @property
    def length(self) -> int:
        return max(0, self.end - self.start + 1)


@dataclass(frozen=True)
class GPISlot:
    """Future-ready slot for GPI-anchor prediction (e.g., LLG1/LLG2, LYM1/LYM3)."""

    predicted: bool
    omega_site: Optional[int] = None
    score: Optional[float] = None
    backend: Optional[str] = None


@dataclass
class TopologyResult:
    """Membrane topology prediction for a single protein."""

    seq_id: str
    backend: str
    signal_peptide: Optional[TopologySegment] = None
    tm_helices: list[TopologySegment] = field(default_factory=list)
    segments: list[TopologySegment] = field(default_factory=list)
    gpi_anchor: Optional[GPISlot] = None
    raw_topology: Optional[str] = None

    @property
    def has_sp(self) -> bool:
        return self.signal_peptide is not None

    @property
    def tm_count(self) -> int:
        return len(self.tm_helices)

    @property
    def has_tm(self) -> bool:
        return len(self.tm_helices) > 0

    def summary(self) -> str:
        parts = []
        if self.has_sp:
            sp = self.signal_peptide
            parts.append(f"SP({sp.start}-{sp.end})")
        if self.tm_helices:
            tm_str = ",".join(f"{t.start}-{t.end}" for t in self.tm_helices)
            parts.append(f"TMx{len(self.tm_helices)}({tm_str})")
        else:
            parts.append("TMx0")
        if self.gpi_anchor and self.gpi_anchor.predicted:
            parts.append(f"GPI({self.gpi_anchor.omega_site or '?'})")
        return ";".join(parts)


@dataclass(frozen=True)
class KinaseMotifResult:
    """Catalytic motif assessment of an extracted kinase domain."""

    kinase_type: Literal["RD", "non-RD", "Pseudokinase", "Unknown", "None"]
    has_vaik: bool = False
    hrd_motif: Optional[str] = None
    dfg_motif: Optional[str] = None
    details: str = ""
    vaik_motif: Optional[str] = None
    vaik_region: Optional[tuple[int, int]] = None
    hrd_region: Optional[tuple[int, int]] = None
    dfg_region: Optional[tuple[int, int]] = None
    method: str = "sequence_regex"


@dataclass(frozen=True)
class NearestRefHit:
    """Nearest reference annotation against RefPlantPRR (annotation-only, not for filtering)."""

    ref_id: str
    identity: float
    coverage: float
    ref_class: str
    ref_subfamily: str


@dataclass
class IntegratedTopology:
    """Layer 2 integration of HMM domains with membrane topology."""

    ectodomain_hits: list[DomainHit] = field(default_factory=list)
    kinase_hits: list[DomainHit] = field(default_factory=list)
    itak_hits: list[DomainHit] = field(default_factory=list)
    exclusion_hits: list[DomainHit] = field(default_factory=list)
    ectodomain_categories: list[str] = field(default_factory=list)
    primary_ectodomain_category: str = "None"
    itak_subfamily: Optional[str] = None
    ectodomain_region: Optional[tuple[int, int]] = None
    kinase_region: Optional[tuple[int, int]] = None
    ectodomain_seq: Optional[str] = None
    kinase_seq: Optional[str] = None
    cytoplasmic_tail_length: Optional[int] = None
    topology_consistent: bool = False
    topology_flags: list[str] = field(default_factory=list)
    architecture: str = ""
    has_kinase_fragment: bool = False


@dataclass
class ProteinEvidence:
    """Complete Layer 1 + Layer 2 evidence bundle passed to Layer 3 classifier."""

    seq_id: str
    length: int
    domains: list[DomainHit] = field(default_factory=list)
    topology: Optional[TopologyResult] = None
    kinase_motif: KinaseMotifResult = field(
        default_factory=lambda: KinaseMotifResult(kinase_type="None")
    )
    nearest_ref: Optional[NearestRefHit] = None
    integrated: Optional[IntegratedTopology] = None
    sequence: str = ""


@dataclass
class ClassificationResult:
    """Final Layer 3 classification record."""

    seq_id: str
    receptor_class: str
    ectodomain_type: str
    subfamily: str
    kinase_type: str
    topology_summary: str
    evidence_flags: list[str] = field(default_factory=list)
    rule_matched: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
