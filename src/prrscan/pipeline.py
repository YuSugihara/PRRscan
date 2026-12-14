"""End-to-end multi-stage pipeline orchestrating Layer 1, Layer 2, and Layer 3."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Literal

from prrscan.hmm.registry import has_valid_rlp_ectodomain, parse_itak_subfamily
from prrscan.hmm.scanner import HmmScanner
from prrscan.layer2.integrator import integrate_evidence
from prrscan.layer3.classifier import RuleClassifier
from prrscan.models import ClassificationResult, DomainHit, ProteinEvidence, TopologyResult
from prrscan.topology.base import TopologyBackend, get_topology_backend


def _is_top_itak_rlk_pelle(hits: list[DomainHit]) -> bool:
    if not hits:
        return False
    top = max(hits, key=lambda h: h.bitscore)
    return parse_itak_subfamily(top.hmm_name)[0]


def run_pipeline(
    sequences: dict[str, str],
    pfam_hmm_path: Path | str,
    itak_hmm_path: Path | str | None = None,
    topology_backend: TopologyBackend | str | None = "tmbed",
    topology_kwargs: dict[str, object] | None = None,
    prefilter_hmm: bool = True,
    fast_topology: bool = False,
    mode: Literal["all", "rlk", "rlp"] = "all",
    rules_path: Path | str | None = None,
    cpus: int = 0,
    evalue: float = 1e-3,
    dom_evalue: float = 1e-3,
    progress: bool = False,
) -> tuple[list[ProteinEvidence], list[ClassificationResult]]:
    """Run Layer 1 (HMM + Topology), Layer 2 (Integration), and Layer 3 (Classification).

    Uses lossless staged prefiltering when ``prefilter_hmm`` is True:
    - Stage 1a: Scan all sequences against Pfam-A PRR/kinase/exclusion subset.
    - Stage 1b: Scan ONLY Pfam-kinase-positive sequences against iTAK ``Plant_Pkinase_fam.hmm``.
    - Stage 1c: Route only receptor candidates (``mode='all'``, ``'rlk'``, or ``'rlp'``) to topology.
    When ``fast_topology`` is True (with ``prefilter_hmm=True`` and ``itak_hmm_path`` provided),
    topology prediction is also skipped for canonical RLKs (with ectodomain + RLK-Pelle kinase)
    and RLCKs (without ectodomain) whose receptor class, ectodomain, subfamily, and kinase motif
    are invariant to membrane topology.
    """
    def _log(msg: str) -> None:
        if progress:
            print(msg, flush=True)

    _log(f"[1/4] Pfam-A HMM scan ({len(sequences):,} proteins)...")
    t0 = time.perf_counter()
    pfam_scanner = HmmScanner(
        pfam_hmm_path,
        source_db="pfam",
        evalue=evalue,
        dom_evalue=dom_evalue,
        sensitive_dom_evalue_cap=None,
        cpus=cpus,
    )
    pfam_hits = pfam_scanner.scan(sequences)
    n_pfam_pos = sum(1 for hits in pfam_hits.values() if hits)
    _log(f"  -> {n_pfam_pos:,} proteins with Pfam hits ({time.perf_counter() - t0:.1f}s)")

    # Stage 1b: Run iTAK kinase subfamily scan only on sequences with a Pfam Kinase hit
    itak_hits: dict[str, list[DomainHit]] = {sid: [] for sid in sequences}
    if itak_hmm_path is not None:
        kinase_candidates = {
            sid: seq
            for sid, seq in sequences.items()
            if any(h.category == "Kinase" for h in pfam_hits.get(sid, []))
        }
        _log(f"[2/4] iTAK kinase subfamily scan ({len(kinase_candidates):,} kinase candidates)...")
        if kinase_candidates:
            t1 = time.perf_counter()
            itak_scanner = HmmScanner(
                itak_hmm_path, source_db="itak", evalue=evalue, dom_evalue=dom_evalue, cpus=cpus
            )
            itak_hits.update(itak_scanner.scan(kinase_candidates))
            _log(f"  -> done ({time.perf_counter() - t1:.1f}s)")
        else:
            _log("  -> skipped (0 kinase candidates)")
    else:
        _log("[2/4] iTAK kinase subfamily scan skipped (no --itak-hmm provided)")

    merged_hits: dict[str, list[DomainHit]] = {}
    candidate_seqs: dict[str, str] = {}
    skipped_topology_ids: set[str] = set()
    cached_evidences: dict[str, ProteinEvidence] = {}
    fast_topo_active = (
        fast_topology
        and prefilter_hmm
        and itak_hmm_path is not None
        and topology_backend is not None
    )

    for sid, seq in sequences.items():
        p_hits = pfam_hits.get(sid, [])
        i_hits = itak_hits.get(sid, [])
        combined = p_hits + i_hits
        combined.sort(key=lambda h: (h.env_from, -h.bitscore))
        merged_hits[sid] = combined

        if not prefilter_hmm:
            candidate_seqs[sid] = seq
            continue

        has_pfam_kinase = any(h.category == "Kinase" for h in p_hits)
        has_exclusion = any(h.category == "Exclusion" for h in p_hits)
        has_rlp_ecto = has_valid_rlp_ectodomain(p_hits, lysm_max_evalue=dom_evalue)

        def _maybe_skip_invariant_kinase() -> bool:
            if not fast_topo_active:
                return False
            ev0 = integrate_evidence(
                seq_id=sid,
                sequence=seq,
                domains=combined,
                topology=None,
                rlp_lysm_max_evalue=dom_evalue,
            )
            integ0 = ev0.integrated
            has_valid_kinase = bool(integ0 and integ0.kinase_hits)
            itak_subfam = integ0.itak_subfamily if integ0 else None
            has_ecto = bool(
                integ0 and (integ0.ectodomain_hits or integ0.primary_ectodomain_category != "None")
            )
            is_rlck = bool(itak_subfam and itak_subfam.startswith("RLCK"))
            if has_valid_kinase and itak_subfam is not None and (has_ecto or is_rlck):
                skipped_topology_ids.add(sid)
                cached_evidences[sid] = ev0
                return True
            return False

        if mode == "rlk":
            if has_pfam_kinase and (itak_hmm_path is None or _is_top_itak_rlk_pelle(i_hits)):
                if not _maybe_skip_invariant_kinase():
                    candidate_seqs[sid] = seq
        elif mode == "rlp":
            if not has_pfam_kinase and has_rlp_ecto and not has_exclusion:
                candidate_seqs[sid] = seq
        else:
            if not p_hits:
                continue
            if has_pfam_kinase:
                # Skip non-RLK-Pelle cytoplasmic kinases (MAPK/CDPK/AGC)
                if itak_hmm_path is not None and not _is_top_itak_rlk_pelle(i_hits):
                    continue
                if not _maybe_skip_invariant_kinase():
                    candidate_seqs[sid] = seq
            else:
                # For kinase-negative proteins, route only canonical RLP ectodomains without exclusions
                if has_rlp_ecto and not has_exclusion:
                    candidate_seqs[sid] = seq

    topo_results: dict[str, TopologyResult] = {}
    if topology_backend is not None and candidate_seqs:
        topo_name = (
            topology_backend
            if isinstance(topology_backend, str)
            else getattr(topology_backend, "name", "custom")
        )
        skip_note = (
            f", skipped {len(skipped_topology_ids):,} fast-topology"
            if skipped_topology_ids
            else ""
        )
        _log(f"[3/4] Topology prediction ({topo_name}, {len(candidate_seqs):,} candidates{skip_note})...")
        t2 = time.perf_counter()
        eff_kwargs = dict(topology_kwargs or {})
        if topology_backend == "tmbed" and "progress" not in eff_kwargs:
            eff_kwargs["progress"] = progress
        backend_obj = (
            get_topology_backend(topology_backend, **eff_kwargs)
            if isinstance(topology_backend, str)
            else topology_backend
        )
        topo_results = backend_obj.predict(candidate_seqs)
        _log(f"  -> topology done ({len(topo_results):,} proteins, {time.perf_counter() - t2:.1f}s)")
    else:
        _log("[3/4] Topology prediction skipped (0 candidates or backend=none)")

    _log(f"[4/4] Layer 2/3 integration & classification ({len(sequences):,} proteins)...")
    t3 = time.perf_counter()
    evidences: list[ProteinEvidence] = []
    for sid, seq in sequences.items():
        if sid in cached_evidences:
            ev = cached_evidences[sid]
        else:
            ev = integrate_evidence(
                seq_id=sid,
                sequence=seq,
                domains=merged_hits[sid],
                topology=topo_results.get(sid),
                rlp_lysm_max_evalue=dom_evalue,
            )
        evidences.append(ev)

    classifier = RuleClassifier(rules_path=rules_path)
    classifications = classifier.classify_all(evidences)
    if skipped_topology_ids:
        for res in classifications:
            if res.seq_id in skipped_topology_ids:
                res.topology_summary = "skipped_fast_topology"
                cleaned_flags = [
                    f for f in res.evidence_flags if f not in ("no_tm", "tm_not_detected")
                ]
                if "topology_skipped_fast_mode" not in cleaned_flags:
                    cleaned_flags.append("topology_skipped_fast_mode")
                res.evidence_flags = cleaned_flags
                if res.receptor_class == "RLK":
                    res.rule_matched = "rlk_fast_topology_invariant"
                elif res.receptor_class == "RLCK":
                    res.rule_matched = "rlck_fast_topology_invariant"
    _log(f"  -> done ({time.perf_counter() - t3:.1f}s)")
    return evidences, classifications
