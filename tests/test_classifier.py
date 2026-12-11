"""Unit tests for Layer 2 integration and Layer 3 declarative classification."""

from prrscan.layer2.integrator import integrate_evidence
from prrscan.layer3.classifier import RuleClassifier
from prrscan.models import DomainHit, GPISlot, TopologyResult, TopologySegment


def _kinase_seq() -> str:
    return "G" * 20 + "VAVK" + "A" * 80 + "HCDIKPA" + "S" * 18 + "DFG" + "T" * 90


def test_canonical_rlk_classification() -> None:
    k_seq = _kinase_seq()
    seq = "M" * 25 + "L" * 300 + "V" * 22 + "R" * 20 + k_seq
    topo = TopologyResult(
        seq_id="FLS2",
        backend="mock",
        signal_peptide=TopologySegment("SP", 1, 25),
        tm_helices=[TopologySegment("TM", 326, 347)],
    )
    domains = [
        DomainHit("FLS2", "LRR_8", "PF13855", "pfam", "LRR", 60, 280, 62, 278, 1e-20, 80.0),
        DomainHit("FLS2", "Pkinase", "PF00069", "pfam", "Kinase", 368, len(seq), 370, len(seq), 1e-50, 180.0),
        DomainHit("FLS2", "RLK-Pelle_LRR-XII", "", "itak", "iTAK_RLK", 368, len(seq), 370, len(seq), 1e-60, 210.0),
    ]
    ev = integrate_evidence("FLS2", seq, domains, topo)
    res = RuleClassifier().classify(ev)
    assert res.receptor_class == "RLK"
    assert res.ectodomain_type == "LRR"
    assert res.subfamily == "LRR-XII"
    assert res.kinase_type == "non-RD"
    assert res.rule_matched == "rlk_canonical"


def test_malectin_lrr_composite_classification() -> None:
    k_seq = _kinase_seq()
    seq = "M" * 20 + "A" * 400 + "V" * 22 + k_seq
    topo = TopologyResult(
        seq_id="IOS1",
        backend="mock",
        signal_peptide=TopologySegment("SP", 1, 20),
        tm_helices=[TopologySegment("TM", 421, 442)],
    )
    domains = [
        DomainHit("IOS1", "Malectin_like", "PF12819", "pfam", "Malectin/CrRLK1L", 40, 220, 42, 218, 1e-15, 65.0),
        DomainHit("IOS1", "LRR_8", "PF13855", "pfam", "LRR", 240, 390, 242, 388, 1e-15, 60.0),
        DomainHit("IOS1", "Pkinase", "PF00069", "pfam", "Kinase", 450, len(seq), 452, len(seq), 1e-45, 160.0),
    ]
    ev = integrate_evidence("IOS1", seq, domains, topo)
    res = RuleClassifier().classify(ev)
    assert res.receptor_class == "RLK"
    assert res.ectodomain_type == "Malectin-LRR"


def test_rlp_and_gpi_prr_rules() -> None:
    clf = RuleClassifier()
    # RLP
    topo_rlp = TopologyResult(
        seq_id="RLP23",
        backend="mock",
        signal_peptide=TopologySegment("SP", 1, 22),
        tm_helices=[TopologySegment("TM", 780, 802)],
    )
    ev_rlp = integrate_evidence(
        "RLP23",
        "A" * 820,
        [DomainHit("RLP23", "LRR_8", "PF13855", "pfam", "LRR", 80, 720, 82, 718, 1e-30, 110.0)],
        topo_rlp,
    )
    res_rlp = clf.classify(ev_rlp)
    assert res_rlp.receptor_class == "RLP"
    assert res_rlp.ectodomain_type == "LRR"

    # GPI-PRR (future slot)
    topo_gpi = TopologyResult(
        seq_id="LYM1",
        backend="mock",
        signal_peptide=TopologySegment("SP", 1, 24),
        tm_helices=[],
        gpi_anchor=GPISlot(predicted=True, omega_site=380, score=0.98, backend="mock"),
    )
    ev_gpi = integrate_evidence(
        "LYM1",
        "A" * 410,
        [DomainHit("LYM1", "LysM", "PF01476", "pfam", "LysM", 60, 180, 62, 178, 1e-20, 75.0)],
        topo_gpi,
    )
    res_gpi = clf.classify(ev_gpi)
    assert res_gpi.receptor_class == "GPI-PRR"
    assert res_gpi.ectodomain_type == "LysM"


def test_rlck_membrane_anchored_vs_soluble_or_truncated_rlk() -> None:
    clf = RuleClassifier()
    k_seq = _kinase_seq()

    # 1. Membrane-anchored RLCK (RLCK-V with N-terminal TM anchor, no ectodomain) -> RLCK
    seq_ma = "M" * 4 + "V" * 20 + "R" * 20 + k_seq
    ev_ma = integrate_evidence(
        "AtRLCK_V",
        seq_ma,
        [
            DomainHit("AtRLCK_V", "Pkinase", "PF00069", "pfam", "Kinase", 45, len(seq_ma), 47, len(seq_ma), 1e-50, 180.0),
            DomainHit("AtRLCK_V", "RLK-Pelle_RLCK-V", "", "itak", "iTAK_RLK", 45, len(seq_ma), 47, len(seq_ma), 1e-60, 210.0),
        ],
        TopologyResult("AtRLCK_V", "mock", tm_helices=[TopologySegment("TM", 5, 25)]),
    )
    res_ma = clf.classify(ev_ma)
    assert res_ma.receptor_class == "RLCK"
    assert res_ma.ectodomain_type == "None"
    assert res_ma.subfamily == "RLCK-V"
    assert res_ma.rule_matched == "rlck_membrane_anchored"
    assert "membrane_anchored_rlck" in res_ma.evidence_flags

    # 2. Cytoplasmic RLCK-* without TM or ectodomain -> RLCK
    ev_cyto = integrate_evidence(
        "AtBIK1",
        k_seq,
        [
            DomainHit("AtBIK1", "Pkinase", "PF00069", "pfam", "Kinase", 1, len(k_seq), 2, len(k_seq), 1e-50, 180.0),
            DomainHit("AtBIK1", "RLK-Pelle_RLCK-VIIa-2", "", "itak", "iTAK_RLK", 1, len(k_seq), 2, len(k_seq), 1e-60, 210.0),
        ],
        TopologyResult("AtBIK1", "mock", tm_helices=[]),
    )
    res_cyto = clf.classify(ev_cyto)
    assert res_cyto.receptor_class == "RLCK"
    assert res_cyto.rule_matched == "rlck_cytoplasmic"

    # 3. Non-RLCK subfamily (e.g., DLSV) without TM or ectodomain -> Soluble_or_Truncated_RLK
    ev_sol = integrate_evidence(
        "TruncDLSV",
        k_seq,
        [
            DomainHit("TruncDLSV", "Pkinase", "PF00069", "pfam", "Kinase", 1, len(k_seq), 2, len(k_seq), 1e-50, 180.0),
            DomainHit("TruncDLSV", "RLK-Pelle_DLSV", "", "itak", "iTAK_RLK", 1, len(k_seq), 2, len(k_seq), 1e-60, 210.0),
        ],
        TopologyResult("TruncDLSV", "mock", tm_helices=[]),
    )
    res_sol = clf.classify(ev_sol)
    assert res_sol.receptor_class == "Soluble_or_Truncated_RLK"
    assert res_sol.subfamily == "DLSV"
    assert res_sol.rule_matched == "soluble_or_truncated_rlk"
    assert "non_rlck_subfamily_no_tm_no_ecto" in res_sol.evidence_flags

    # 4. RLCK-VIIa-2 with true Malectin/CrRLK1L ectodomain + TM -> stays RLK
    seq_hybrid = "M" * 22 + "A" * 220 + "V" * 22 + "R" * 10 + k_seq
    ev_hybrid = integrate_evidence(
        "HybridRLK",
        seq_hybrid,
        [
            DomainHit("HybridRLK", "Malectin_like", "PF12819", "pfam", "Malectin/CrRLK1L", 40, 220, 42, 218, 1e-15, 65.0),
            DomainHit("HybridRLK", "Pkinase", "PF00069", "pfam", "Kinase", 275, len(seq_hybrid), 277, len(seq_hybrid), 1e-50, 180.0),
            DomainHit("HybridRLK", "RLK-Pelle_RLCK-VIIa-2", "", "itak", "iTAK_RLK", 275, len(seq_hybrid), 277, len(seq_hybrid), 1e-60, 210.0),
        ],
        TopologyResult("HybridRLK", "mock", signal_peptide=TopologySegment("SP", 1, 22), tm_helices=[TopologySegment("TM", 243, 264)]),
    )
    res_hybrid = clf.classify(ev_hybrid)
    assert res_hybrid.receptor_class == "RLK"
    assert res_hybrid.rule_matched == "rlk_canonical"
