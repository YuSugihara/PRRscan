"""Layer 2 integration of HMM domains with membrane topology and sequence slicing."""

from __future__ import annotations

from collections import defaultdict

from prrscan.hmm.registry import (
    LYSM_PFAM_GA_DOM,
    RLP_LYSM_MAX_EVALUE,
    is_wak_core_domain,
    parse_itak_subfamily,
    passes_rlp_lysm_criteria,
)

MIN_CANONICAL_TM_LEN: int = 12
from prrscan.layer2.kinase import analyze_kinase_motifs_from_hmm
from prrscan.models import (
    DomainHit,
    IntegratedTopology,
    NearestRefHit,
    ProteinEvidence,
    TopologyResult,
)
from prrscan.topology.gpi import predict_gpi_anchor

ECTODOMAIN_PRIORITY: tuple[str, ...] = (
    "Malectin-LRR",
    "LRR",
    "LysM",
    "WAK/EGF",
    "G-Lectin",
    "L-Lectin",
    "C-Lectin",
    "CRK/DUF26",
    "Malectin/CrRLK1L",
    "Other_Ectodomain",
)


def _overlaps(a_start: int, a_end: int, b_start: int, b_end: int, min_overlap: int = 10) -> bool:
    ov = min(a_end, b_end) - max(a_start, b_start) + 1
    return ov >= min_overlap


def _resolve_primary_ectodomain(hits: list[DomainHit]) -> tuple[list[str], str]:
    if not hits:
        return [], "None"

    score_by_cat: dict[str, float] = defaultdict(float)
    for h in hits:
        score_by_cat[h.category] += h.bitscore

    cats = sorted(score_by_cat.keys(), key=lambda c: -score_by_cat[c])

    # Composite architecture: Malectin + LRR -> Malectin-LRR
    if "Malectin/CrRLK1L" in score_by_cat and "LRR" in score_by_cat:
        return cats, "Malectin-LRR"

    for cat in cats:
        if cat != "Other":
            return cats, cat
    return cats, cats[0]


def integrate_evidence(
    seq_id: str,
    sequence: str,
    domains: list[DomainHit],
    topology: TopologyResult | None = None,
    nearest_ref: NearestRefHit | None = None,
    rlp_lysm_max_evalue: float = RLP_LYSM_MAX_EVALUE,
) -> ProteinEvidence:
    """Integrate Layer 1 HMM hits and membrane topology into Layer 2 evidence."""
    seq_len = len(sequence)

    pfam_hits = [d for d in domains if d.source_db == "pfam"]
    itak_hits = [d for d in domains if d.source_db == "itak"]

    raw_kinase_hits = [d for d in pfam_hits if d.category == "Kinase"]
    exclusion_hits = [d for d in pfam_hits if d.category == "Exclusion"]
    raw_ecto_hits = [d for d in pfam_hits if d.category not in ("Kinase", "Exclusion")]

    # Determine kinase region & extract kinase sequence (guard against <100aa spurious hits)
    kinase_region: tuple[int, int] | None = None
    kinase_seq: str | None = None
    valid_kinase_hits: list[DomainHit] = []
    if raw_kinase_hits:
        best_k = max(raw_kinase_hits, key=lambda h: h.bitscore)
        k_start = best_k.env_from
        k_end = best_k.env_to
        # Merge multiple contiguous kinase fragments if belonging to the same kinase domain
        for kh in raw_kinase_hits:
            if abs(kh.env_from - k_end) <= 40 or abs(k_start - kh.env_to) <= 40:
                k_start = min(k_start, kh.env_from)
                k_end = max(k_end, kh.env_to)
        if (k_end - k_start + 1) >= 100:
            kinase_region = (k_start, k_end)
            kinase_seq = sequence[k_start - 1 : k_end]
            valid_kinase_hits = raw_kinase_hits
    kinase_hits = valid_kinase_hits
    has_kinase_fragment = bool(raw_kinase_hits and not valid_kinase_hits)

    # Overall best iTAK kinase family: only assign RLK-Pelle subfamily if top hit is RLK-Pelle_*
    itak_subfamily: str | None = None
    if itak_hits:
        best_itak = max(itak_hits, key=lambda h: h.bitscore)
        is_rlk, subfam = parse_itak_subfamily(best_itak.hmm_name)
        if is_rlk:
            itak_subfamily = subfam

    flags: list[str] = []
    if itak_hits and itak_subfamily is None:
        flags.append("non_rlk_itak_kinase")
    if has_kinase_fragment:
        flags.append("truncated_kinase_fragment")
    if exclusion_hits:
        flags.append("exclusion_domain_detected")

    # Filter out ectodomain hits that strongly overlap a higher-scoring kinase domain,
    # and guard against ultra-weak LysM (PF01476) noise unless corroborated by RLK-Pelle_LysM
    # or Pfam Gathering Threshold (GA: seq>=20.9, dom>=11.8) across tandem repeats.
    ecto_hits: list[DomainHit] = []
    weak_lysm_dropped = False
    filter_weak_lysm = (not kinase_hits) or (bool(itak_hits) and itak_subfamily != "LysM")
    raw_lysm_hits = [h for h in raw_ecto_hits if h.category == "LysM"]
    lysm_passes_ga_or_ev = passes_rlp_lysm_criteria(
        raw_lysm_hits, lysm_max_evalue=rlp_lysm_max_evalue
    )
    for h in raw_ecto_hits:
        if any(
            _overlaps(h.env_from, h.env_to, k.env_from, k.env_to, min_overlap=25)
            and k.bitscore > h.bitscore
            for k in kinase_hits
        ):
            continue
        if filter_weak_lysm and h.category == "LysM":
            passes_this = h.evalue <= rlp_lysm_max_evalue or (
                lysm_passes_ga_or_ev and h.bitscore >= LYSM_PFAM_GA_DOM
            )
            if not passes_this:
                weak_lysm_dropped = True
                continue
        ecto_hits.append(h)

    if weak_lysm_dropped:
        flags.append("weak_lysm_filtered")

    ecto_categories, primary_ecto = _resolve_primary_ectodomain(ecto_hits)
    if (
        not kinase_hits
        and primary_ecto == "WAK/EGF"
        and not any(is_wak_core_domain(h.hmm_accession, h.hmm_name) for h in ecto_hits)
    ):
        flags.append("egf_only_without_wak_domain")

    # Determine ectodomain region & topology consistency

    if topology is not None and topology.gpi_anchor is None:
        topology.gpi_anchor = predict_gpi_anchor(
            sequence,
            has_sp=topology.has_sp,
            has_tm=topology.has_tm,
        )

    ecto_region: tuple[int, int] | None = None
    ecto_seq: str | None = None
    cytoplasmic_tail_length: int | None = None
    topology_consistent = False

    sp_end = topology.signal_peptide.end if (topology and topology.signal_peptide) else 0
    raw_tm_helices = topology.tm_helices if topology else []
    tm_helices = raw_tm_helices
    if len(raw_tm_helices) >= 2:
        canonical_tms = [seg for seg in raw_tm_helices if seg.length >= MIN_CANONICAL_TM_LEN]
        if canonical_tms and len(canonical_tms) < len(raw_tm_helices):
            tm_helices = canonical_tms
            flags.append("short_tm_fragment_filtered")

    # Corroborating LysM fallback if Pfam missed short LysM but TM + RLK-Pelle_LysM are present
    if primary_ecto == "None" and itak_subfamily == "LysM" and tm_helices and kinase_hits:
        primary_ecto = "LysM"
        ecto_categories = ["LysM"]
        flags.append("ecto_inferred_from_kinase_subfamily")

    if tm_helices:
        first_tm = tm_helices[0]
        last_tm = tm_helices[-1]
        cytoplasmic_tail_length = max(0, seq_len - last_tm.end)

        # For kinase-negative RLPs where TMbed calls an N-terminal SP as TM1, slice up to last_tm
        sp_like_tm1 = kinase_region is None and len(tm_helices) == 2 and first_tm.start <= 25
        if sp_like_tm1:
            ecto_start = first_tm.end + 1
            ecto_end = last_tm.start - 1
        else:
            ecto_start = sp_end + 1 if sp_end < first_tm.start else 1
            ecto_end = first_tm.start - 1
        if ecto_end >= ecto_start:
            ecto_region = (ecto_start, ecto_end)
            ecto_seq = sequence[ecto_start - 1 : ecto_end]

        if kinase_region is not None and ecto_hits:
            max_ecto_end = max(h.env_to for h in ecto_hits)
            min_kinase_start = kinase_region[0]
            # Expect ectodomain N-terminal to TM and kinase C-terminal to TM (15aa tolerance)
            if max_ecto_end <= first_tm.start + 15 and min_kinase_start >= last_tm.end - 15:
                topology_consistent = True
            else:
                if max_ecto_end > first_tm.start + 15:
                    flags.append("ectodomain_crosses_tm")
                if min_kinase_start < last_tm.end - 15:
                    flags.append("kinase_n_terminal_to_tm")
        elif kinase_region is not None:
            if kinase_region[0] >= last_tm.end - 15:
                topology_consistent = True
            else:
                flags.append("kinase_n_terminal_to_tm")
        elif ecto_hits:
            max_ecto_end = max(h.env_to for h in ecto_hits)
            single_pass_rlp_tm = len(tm_helices) == 1 or sp_like_tm1
            if not single_pass_rlp_tm:
                flags.append("multi_tm_non_rlp")
            if cytoplasmic_tail_length > 120:
                flags.append("long_cytoplasmic_tail")
            if max_ecto_end > last_tm.start + 15:
                flags.append("ectodomain_crosses_tm")
            if single_pass_rlp_tm and max_ecto_end <= last_tm.start + 15 and cytoplasmic_tail_length <= 250:
                topology_consistent = True
    else:
        flags.append("no_tm")
        if ecto_hits:
            ecto_start = max(sp_end + 1, min(h.env_from for h in ecto_hits))
            ecto_end = max(h.env_to for h in ecto_hits)
            ecto_region = (ecto_start, ecto_end)
            ecto_seq = sequence[ecto_start - 1 : ecto_end]

    if topology and not topology.has_sp:
        flags.append("no_sp")
    if not kinase_hits:
        flags.append("no_kinase")
    if not ecto_hits and primary_ecto == "None":
        flags.append("no_ectodomain")

    # Architecture string (e.g., SP-LRR-TM-KD)
    arch_parts: list[str] = []
    if topology and topology.has_sp:
        arch_parts.append("SP")
    if primary_ecto != "None":
        arch_parts.append(primary_ecto)
    if tm_helices:
        arch_parts.append("TM" if len(tm_helices) == 1 else f"TMx{len(tm_helices)}")
    if kinase_hits:
        arch_parts.append("KD")
    if topology and topology.gpi_anchor and topology.gpi_anchor.predicted:
        arch_parts.append("GPI")

    kinase_motif = analyze_kinase_motifs_from_hmm(
        kinase_hits=kinase_hits,
        kinase_seq=kinase_seq,
        seq_offset=kinase_region[0] if kinase_region else 1,
    )

    integrated = IntegratedTopology(
        ectodomain_hits=ecto_hits,
        kinase_hits=kinase_hits,
        itak_hits=itak_hits,
        exclusion_hits=exclusion_hits,
        ectodomain_categories=ecto_categories,
        primary_ectodomain_category=primary_ecto,
        itak_subfamily=itak_subfamily,
        ectodomain_region=ecto_region,
        kinase_region=kinase_region,
        ectodomain_seq=ecto_seq,
        kinase_seq=kinase_seq,
        cytoplasmic_tail_length=cytoplasmic_tail_length,
        topology_consistent=topology_consistent,
        topology_flags=flags,
        architecture="-".join(arch_parts) if arch_parts else "None",
        has_kinase_fragment=has_kinase_fragment,
    )

    return ProteinEvidence(
        seq_id=seq_id,
        length=seq_len,
        domains=domains,
        topology=topology,
        kinase_motif=kinase_motif,
        nearest_ref=nearest_ref,
        integrated=integrated,
        sequence=sequence,
    )
