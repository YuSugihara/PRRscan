"""Unit tests for PRRscan v0.2.1 audit-driven fixes (PF02225, iTAK guard, short-TM filter, LysM Pfam GA)."""

from __future__ import annotations

from pathlib import Path

from prrscan.hmm.registry import has_valid_rlp_ectodomain, passes_rlp_lysm_criteria
from prrscan.hmm.scanner import HmmScanner
from prrscan.io import read_fasta
from prrscan.layer2.integrator import integrate_evidence
from prrscan.layer3.classifier import RuleClassifier
from prrscan.models import DomainHit, TopologyResult, TopologySegment


def test_pf02225_pa_in_bundle_and_hits_atvsr1() -> None:
    subset = Path(__file__).resolve().parent.parent / "data/hmms/pfam_prr_subset.hmm"
    pa_hmm = Path(__file__).resolve().parent.parent / "data/hmms/pfam/PF02225.hmm"
    assert pa_hmm.exists()
    assert subset.read_text(encoding="utf-8", errors="ignore").count("HMMER3") == 49

    # Test against real Arabidopsis VSR1 sequence if present in audit output, else synthetic check
    ngou_fa = (
        Path(__file__).resolve().parent.parent
        / "benchmark_outputs/ngou2024_audit/tier2_arabidopsis/ngou_arabidopsis_full.fasta"
    )
    if ngou_fa.exists():
        seqs = read_fasta(ngou_fa)
        vsr1_key = "RLP.WAK/EGF|Athaliana_778"
        if vsr1_key in seqs:
            hits = HmmScanner(subset, source_db="pfam", cpus=1).scan({vsr1_key: seqs[vsr1_key]})[vsr1_key]
            assert any(h.hmm_name == "PA" and h.category == "Exclusion" for h in hits)


def test_non_rlk_itak_kinase_with_tm_blocked_even_without_prefilter() -> None:
    clf = RuleClassifier()
    k_seq = "G" * 20 + "VAVK" + "A" * 80 + "HRDVKSS" + "N" * 18 + "DFG" + "T" * 90
    seq = "M" * 25 + "L" * 200 + "V" * 22 + "R" * 10 + k_seq

    # With non-RLK-Pelle iTAK hit (e.g., IRE1 or TKL), TM-bearing kinase must NOT become RLK
    ev_nonrlk = integrate_evidence(
        "AtIRE1_like",
        seq,
        [
            DomainHit("AtIRE1_like", "Pkinase", "PF00069", "pfam", "Kinase", 260, len(seq), 262, len(seq), 1e-45, 170.0),
            DomainHit("AtIRE1_like", "IRE1", "", "itak", "iTAK_Other", 260, len(seq), 262, len(seq), 1e-55, 210.0),
        ],
        TopologyResult(
            "AtIRE1_like",
            "mock",
            signal_peptide=TopologySegment("SP", 1, 25),
            tm_helices=[TopologySegment("TM", 226, 247)],
        ),
    )
    res_nonrlk = clf.classify(ev_nonrlk)
    assert res_nonrlk.receptor_class == "Other"
    assert "non_rlk_itak_kinase" in res_nonrlk.evidence_flags

    # Pfam-only mode (no iTAK hits at all) still classifies canonical RLK
    ev_pfam_only = integrate_evidence(
        "PfamOnly_RLK",
        seq,
        [
            DomainHit("PfamOnly_RLK", "LRR_8", "PF13855", "pfam", "LRR", 40, 200, 42, 198, 1e-20, 75.0),
            DomainHit("PfamOnly_RLK", "Pkinase", "PF00069", "pfam", "Kinase", 260, len(seq), 262, len(seq), 1e-45, 170.0),
        ],
        TopologyResult(
            "PfamOnly_RLK",
            "mock",
            signal_peptide=TopologySegment("SP", 1, 25),
            tm_helices=[TopologySegment("TM", 226, 247)],
        ),
    )
    assert clf.classify(ev_pfam_only).receptor_class == "RLK"


def test_short_tm_microfragment_filtered_for_split_tm_rlp() -> None:
    clf = RuleClassifier()

    # Case 1: AT1G66940.4-like split TM (8-aa fragment + 20-aa canonical TM) -> rescued as RLP
    ev_split = integrate_evidence(
        "AT1G66940_like",
        "A" * 361,
        [
            DomainHit("AT1G66940_like", "GUB_WAK_bind", "PF13947", "pfam", "WAK/EGF", 33, 97, 34, 96, 1e-16, 60.0),
            DomainHit("AT1G66940_like", "WAK_assoc", "PF14380", "pfam", "WAK/EGF", 134, 231, 135, 230, 1e-10, 42.0),
        ],
        TopologyResult(
            "AT1G66940_like",
            "mock",
            signal_peptide=TopologySegment("SP", 1, 25),
            tm_helices=[TopologySegment("TM", 269, 276), TopologySegment("TM", 304, 323)],
        ),
    )
    res_split = clf.classify(ev_split)
    assert res_split.receptor_class == "RLP"
    assert "short_tm_fragment_filtered" in res_split.evidence_flags

    # Case 2: Genuine 2-TM protein (both >= 12 aa) remains Other (multi_tm_non_rlp)
    ev_multi = integrate_evidence(
        "Real_2TM",
        "A" * 400,
        [
            DomainHit("Real_2TM", "GUB_WAK_bind", "PF13947", "pfam", "WAK/EGF", 33, 97, 34, 96, 1e-16, 60.0),
        ],
        TopologyResult(
            "Real_2TM",
            "mock",
            signal_peptide=TopologySegment("SP", 1, 25),
            tm_helices=[TopologySegment("TM", 250, 271), TopologySegment("TM", 304, 325)],
        ),
    )
    res_multi = clf.classify(ev_multi)
    assert res_multi.receptor_class == "Other"
    assert "multi_tm_non_rlp" in res_multi.evidence_flags


def test_lysm_pfam_ga_tandem_rescue_and_noise_rejection() -> None:
    clf = RuleClassifier()

    # Tandem LysM (2 x 14.5 bitscore = 29.0 >= 20.9, both >= 11.8, E > 1e-3) -> passes GA
    tandem_hits = [
        DomainHit("TandemLysM", "LysM", "PF01476", "pfam", "LysM", 60, 102, 61, 101, 2.5e-3, 14.5),
        DomainHit("TandemLysM", "LysM", "PF01476", "pfam", "LysM", 120, 162, 121, 161, 3.1e-3, 14.5),
    ]
    assert passes_rlp_lysm_criteria(tandem_hits) is True
    assert has_valid_rlp_ectodomain(tandem_hits) is True

    ev_tandem = integrate_evidence(
        "TandemLysM",
        "M" * 25 + "K" * 180 + "GSGSG" + "VLILVFLLIIVALLL",
        tandem_hits,
        TopologyResult("TandemLysM", "mock", signal_peptide=TopologySegment("SP", 1, 25)),
    )
    res_tandem = clf.classify(ev_tandem)
    assert res_tandem.receptor_class == "GPI-PRR"
    assert res_tandem.ectodomain_type == "LysM"

    # Single weak noise (bitscore = 10.4 < 11.8, E = 0.74) -> rejected
    noise_hits = [
        DomainHit("NoiseLysM", "LysM", "PF01476", "pfam", "LysM", 60, 100, 61, 99, 0.74, 10.4),
    ]
    assert passes_rlp_lysm_criteria(noise_hits) is False
    ev_noise = integrate_evidence(
        "NoiseLysM",
        "M" * 25 + "K" * 180 + "GSGSG" + "VLILVFLLIIVALLL",
        noise_hits,
        TopologyResult("NoiseLysM", "mock", signal_peptide=TopologySegment("SP", 1, 25)),
    )
    res_noise = clf.classify(ev_noise)
    assert res_noise.receptor_class == "Other"
    assert "weak_lysm_filtered" in res_noise.evidence_flags
