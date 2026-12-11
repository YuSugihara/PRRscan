"""Unit tests for RLP exclusion domains, GPI-anchor prediction, tail rules, and --mode rlp routing."""

from __future__ import annotations

from pathlib import Path

from prrscan.hmm.registry import categorize_pfam, is_wak_core_domain
from prrscan.hmm.scanner import HmmScanner
from prrscan.layer2.integrator import integrate_evidence
from prrscan.layer3.classifier import RuleClassifier
from prrscan.models import DomainHit, TopologyResult, TopologySegment
from prrscan.pipeline import run_pipeline
from prrscan.topology.gpi import predict_gpi_anchor


def test_pfam_exclusion_categorization() -> None:
    assert categorize_pfam("PF00931.26", "NB-ARC") == "Exclusion"
    assert categorize_pfam("PF01582.25", "TIR") == "Exclusion"
    assert categorize_pfam("PF05659.16", "RPW8") == "Exclusion"
    assert categorize_pfam("PF00646.38", "F-box") == "Exclusion"
    assert categorize_pfam("PF12937.12", "F-box-like") == "Exclusion"
    assert categorize_pfam("PF04554.19", "Extensin_2") == "Exclusion"
    assert categorize_pfam("PF00481.25", "PP2C") == "Exclusion"
    assert categorize_pfam("PF02225.24", "PA") == "Exclusion"


def test_wak_core_domain_helper() -> None:
    assert is_wak_core_domain("PF13947.13", "GUB_WAK_bind") is True
    assert is_wak_core_domain("PF14380.13", "WAK_assoc") is True
    assert is_wak_core_domain("PF08488.17", "WAK") is True
    assert is_wak_core_domain("PF12662.10", "cEGF") is False
    assert is_wak_core_domain("PF07645.18", "EGF_CA") is False


def test_gpi_heuristic_positive_and_negative() -> None:
    # LYM1-like GPI anchor signal: SP+, TM-, polar spacer + omega (S/G/A/N/D/C) + hydrophobic tail
    gpi_seq = "M" * 25 + "K" * 180 + "GSGSG" + "VLILVFLLIIVALLL"
    pos = predict_gpi_anchor(gpi_seq, has_sp=True, has_tm=False)
    assert pos.predicted is True
    assert pos.omega_site is not None

    # PGIP / secreted protein without hydrophobic tail
    sec_seq = "M" * 25 + "L" * 180 + "DEKRDQNRKSPQETDKR"
    neg_sec = predict_gpi_anchor(sec_seq, has_sp=True, has_tm=False)
    assert neg_sec.predicted is False
    assert neg_sec.omega_site is None

    # Requires has_sp=True and has_tm=False
    assert predict_gpi_anchor(gpi_seq, has_sp=False, has_tm=False).predicted is False
    assert predict_gpi_anchor(gpi_seq, has_sp=True, has_tm=True).predicted is False


def test_exclusion_domain_and_tail_and_other_ecto_guards() -> None:
    clf = RuleClassifier()

    # 1. NLR (NB-ARC + LRR + false C-term TM) must be blocked from RLP
    topo_nlr = TopologyResult(
        seq_id="NLR1",
        backend="mock",
        signal_peptide=TopologySegment("SP", 1, 22),
        tm_helices=[TopologySegment("TM", 750, 770)],
    )
    ev_nlr = integrate_evidence(
        "NLR1",
        "A" * 790,
        [
            DomainHit("NLR1", "NB-ARC", "PF00931", "pfam", "Exclusion", 160, 420, 162, 418, 1e-40, 150.0),
            DomainHit("NLR1", "LRR_8", "PF13855", "pfam", "LRR", 500, 720, 502, 718, 1e-15, 55.0),
        ],
        topo_nlr,
    )
    res_nlr = clf.classify(ev_nlr)
    assert res_nlr.receptor_class == "Other"
    assert "exclusion_domain_detected" in res_nlr.evidence_flags

    # 2. Cytoplasmic tail > 250 aa must not be called canonical RLP (truncated/divergent kinase)
    topo_long_tail = TopologyResult(
        seq_id="TruncRLK",
        backend="mock",
        signal_peptide=TopologySegment("SP", 1, 22),
        tm_helices=[TopologySegment("TM", 600, 622)],
    )
    ev_long = integrate_evidence(
        "TruncRLK",
        "A" * 960,
        [DomainHit("TruncRLK", "LRR_8", "PF13855", "pfam", "LRR", 80, 560, 82, 558, 1e-25, 90.0)],
        topo_long_tail,
    )
    res_long = clf.classify(ev_long)
    assert res_long.receptor_class == "Other"
    assert "long_cytoplasmic_tail" in res_long.evidence_flags

    # 3. Other_Ectodomain (e.g., WD40) without kinase is excluded from RLP
    topo_wd40 = TopologyResult(
        seq_id="WD40_TM",
        backend="mock",
        signal_peptide=TopologySegment("SP", 1, 22),
        tm_helices=[TopologySegment("TM", 400, 422)],
    )
    ev_wd = integrate_evidence(
        "WD40_TM",
        "A" * 440,
        [DomainHit("WD40_TM", "WD40", "PF00400", "pfam", "Other_Ectodomain", 60, 350, 62, 348, 1e-20, 75.0)],
        topo_wd40,
    )
    assert clf.classify(ev_wd).receptor_class == "Other"

    # 4. Secreted canonical ectodomain (e.g., PGIP) -> Secreted_Ectodomain
    topo_pgip = TopologyResult(
        seq_id="PGIP1",
        backend="mock",
        signal_peptide=TopologySegment("SP", 1, 22),
        tm_helices=[],
    )
    ev_pgip = integrate_evidence(
        "PGIP1",
        "M" * 22 + "L" * 280 + "DEKRDQNRKSPQETDKR",
        [DomainHit("PGIP1", "LRR_8", "PF13855", "pfam", "LRR", 60, 270, 62, 268, 1e-20, 80.0)],
        topo_pgip,
    )
    res_pgip = clf.classify(ev_pgip)
    assert res_pgip.receptor_class == "Secreted_Ectodomain"
    assert res_pgip.subfamily == "LRR-Secreted"


def test_mode_rlp_routing_skips_exclusions_and_kinases(monkeypatch) -> None:
    routed_ids: list[str] = []

    class _FakeScanner:
        def __init__(self, hmm_path, source_db="pfam", **kwargs) -> None:
            self.source_db = source_db

        def scan(self, sequences: dict[str, str]) -> dict[str, list[DomainHit]]:
            out: dict[str, list[DomainHit]] = {sid: [] for sid in sequences}
            if self.source_db == "pfam":
                out["AtRLP23"] = [
                    DomainHit("AtRLP23", "LRR_8", "PF13855", "pfam", "LRR", 60, 700, 62, 698, 1e-30, 120.0)
                ]
                out["AtNLR"] = [
                    DomainHit("AtNLR", "NB-ARC", "PF00931", "pfam", "Exclusion", 150, 400, 152, 398, 1e-35, 130.0),
                    DomainHit("AtNLR", "LRR_8", "PF13855", "pfam", "LRR", 480, 700, 482, 698, 1e-15, 60.0),
                ]
                out["AtFLS2"] = [
                    DomainHit("AtFLS2", "LRR_8", "PF13855", "pfam", "LRR", 60, 700, 62, 698, 1e-30, 120.0),
                    DomainHit("AtFLS2", "Pkinase", "PF00069", "pfam", "Kinase", 820, 1100, 822, 1098, 1e-50, 180.0),
                ]
                out["AtWD40"] = [
                    DomainHit("AtWD40", "WD40", "PF00400", "pfam", "Other_Ectodomain", 50, 300, 52, 298, 1e-20, 75.0)
                ]
            return out

    class _RecordingTopo:
        def predict(self, sequences: dict[str, str]) -> dict[str, TopologyResult]:
            routed_ids.extend(sorted(sequences.keys()))
            return {
                sid: TopologyResult(
                    seq_id=sid,
                    backend="mock",
                    signal_peptide=TopologySegment("SP", 1, 24),
                    tm_helices=[TopologySegment("TM", 740, 762)],
                )
                for sid in sequences
            }

    import prrscan.pipeline as pipeline_mod

    monkeypatch.setattr(pipeline_mod, "HmmScanner", _FakeScanner)

    _, results = run_pipeline(
        sequences={
            "AtRLP23": "A" * 790,
            "AtNLR": "A" * 800,
            "AtFLS2": "A" * 1150,
            "AtWD40": "A" * 400,
        },
        pfam_hmm_path=Path("dummy.hmm"),
        itak_hmm_path=None,
        topology_backend=_RecordingTopo(),
        mode="rlp",
    )
    assert routed_ids == ["AtRLP23"]
    by_id = {r.seq_id: r for r in results}
    assert by_id["AtRLP23"].receptor_class == "RLP"
    assert by_id["AtNLR"].receptor_class == "Other"
    assert by_id["AtFLS2"].receptor_class == "Other"
    assert by_id["AtWD40"].receptor_class == "Other"


def test_vsr_egf_only_excluded_while_wak_rlp_and_egf_rlk_preserved() -> None:
    clf = RuleClassifier()

    # 1. VSR-like protein (SP + cEGF + EGF_CA + TM, no PA hit detected, no WAK core, no kinase)
    topo_vsr = TopologyResult(
        seq_id="VSR1_like",
        backend="mock",
        signal_peptide=TopologySegment("SP", 1, 24),
        tm_helices=[TopologySegment("TM", 560, 582)],
    )
    ev_vsr = integrate_evidence(
        "VSR1_like",
        "A" * 620,
        [
            DomainHit("VSR1_like", "cEGF", "PF12662", "pfam", "WAK/EGF", 495, 515, 496, 514, 5e-7, 28.0),
            DomainHit("VSR1_like", "EGF_CA", "PF07645", "pfam", "WAK/EGF", 516, 552, 517, 550, 3e-4, 21.0),
        ],
        topo_vsr,
    )
    res_vsr = clf.classify(ev_vsr)
    assert res_vsr.receptor_class == "Other"
    assert "egf_only_without_wak_domain" in res_vsr.evidence_flags

    # 2. Genuine WAK-RLP (SP + GUB_WAK_bind + cEGF + TM, no kinase)
    ev_wak_rlp = integrate_evidence(
        "WAK_RLP",
        "A" * 350,
        [
            DomainHit("WAK_RLP", "GUB_WAK_bind", "PF13947", "pfam", "WAK/EGF", 30, 110, 32, 108, 1e-14, 55.0),
            DomainHit("WAK_RLP", "cEGF", "PF12662", "pfam", "WAK/EGF", 210, 235, 211, 234, 1e-6, 27.0),
        ],
        TopologyResult(
            seq_id="WAK_RLP",
            backend="mock",
            signal_peptide=TopologySegment("SP", 1, 24),
            tm_helices=[TopologySegment("TM", 290, 312)],
        ),
    )
    res_wak_rlp = clf.classify(ev_wak_rlp)
    assert res_wak_rlp.receptor_class == "RLP"
    assert res_wak_rlp.ectodomain_type == "WAK/EGF"

    # 3. Kinase-positive WAK-RLK with EGF-only ectodomain must remain RLK
    k_seq = "G" * 20 + "VAVK" + "A" * 80 + "HRDVKSS" + "N" * 18 + "DFG" + "T" * 90
    rlk_seq = "A" * 260 + k_seq
    ev_wak_rlk = integrate_evidence(
        "WAK_RLK",
        rlk_seq,
        [
            DomainHit("WAK_RLK", "cEGF", "PF12662", "pfam", "WAK/EGF", 150, 190, 151, 189, 1e-6, 26.0),
            DomainHit("WAK_RLK", "Pkinase", "PF00069", "pfam", "Kinase", 261, len(rlk_seq), 262, len(rlk_seq), 1e-50, 180.0),
        ],
        TopologyResult(
            seq_id="WAK_RLK",
            backend="mock",
            signal_peptide=TopologySegment("SP", 1, 24),
            tm_helices=[TopologySegment("TM", 210, 232)],
        ),
    )
    res_wak_rlk = clf.classify(ev_wak_rlk)
    assert res_wak_rlk.receptor_class == "RLK"
    assert res_wak_rlk.ectodomain_type == "WAK/EGF"


def test_mode_rlp_skips_vsr_and_weak_lysm(monkeypatch) -> None:
    routed_ids: list[str] = []

    class _FakeScanner:
        def __init__(self, hmm_path, source_db="pfam", **kwargs) -> None:
            self.source_db = source_db

        def scan(self, sequences: dict[str, str]) -> dict[str, list[DomainHit]]:
            out: dict[str, list[DomainHit]] = {sid: [] for sid in sequences}
            out["VSR1"] = [
                DomainHit("VSR1", "cEGF", "PF12662", "pfam", "WAK/EGF", 495, 515, 496, 514, 5e-7, 28.0),
            ]
            out["WeakLysM"] = [
                DomainHit("WeakLysM", "LysM", "PF01476", "pfam", "LysM", 120, 160, 122, 158, 8.4, 6.2),
            ]
            out["TrueLYM1"] = [
                DomainHit("TrueLYM1", "LysM", "PF01476", "pfam", "LysM", 115, 163, 116, 162, 1e-8, 32.0),
            ]
            return out

    class _RecordingTopo:
        def predict(self, sequences: dict[str, str]) -> dict[str, TopologyResult]:
            routed_ids.extend(sorted(sequences.keys()))
            return {
                sid: TopologyResult(
                    seq_id=sid,
                    backend="mock",
                    signal_peptide=TopologySegment("SP", 1, 25),
                    tm_helices=[TopologySegment("TM", 550, 572)] if sid == "VSR1" else [],
                )
                for sid in sequences
            }

    import prrscan.pipeline as pipeline_mod

    monkeypatch.setattr(pipeline_mod, "HmmScanner", _FakeScanner)

    _, results = run_pipeline(
        sequences={
            "VSR1": "A" * 620,
            "WeakLysM": "M" * 25 + "K" * 180 + "GSGSG" + "VLILVFLLIIVALLL",
            "TrueLYM1": "M" * 25 + "K" * 180 + "GSGSG" + "VLILVFLLIIVALLL",
        },
        pfam_hmm_path=Path("dummy.hmm"),
        topology_backend=_RecordingTopo(),
        mode="rlp",
    )
    assert routed_ids == ["TrueLYM1"]
    by_id = {r.seq_id: r for r in results}
    assert by_id["TrueLYM1"].receptor_class == "GPI-PRR"
    assert by_id["VSR1"].receptor_class == "Other"
    assert by_id["WeakLysM"].receptor_class == "Other"


def test_weak_lysm_filtered_on_rlp_but_preserved_on_kinase_rlk() -> None:
    clf = RuleClassifier()

    # Weak LysM without kinase -> filtered out
    ev_weak = integrate_evidence(
        "WeakLysM_GPI",
        "M" * 25 + "K" * 180 + "GSGSG" + "VLILVFLLIIVALLL",
        [DomainHit("WeakLysM_GPI", "LysM", "PF01476", "pfam", "LysM", 100, 140, 102, 138, 8.4, 6.1)],
        TopologyResult("WeakLysM_GPI", "mock", signal_peptide=TopologySegment("SP", 1, 25)),
    )
    res_weak = clf.classify(ev_weak)
    assert res_weak.receptor_class == "Other"
    assert "weak_lysm_filtered" in res_weak.evidence_flags

    # Weak LysM with kinase (OsCERK1-like) -> preserved as LysM-RLK
    k_seq = "G" * 20 + "VAVK" + "A" * 80 + "HRDVKSS" + "N" * 18 + "DFG" + "T" * 90
    seq = "M" * 25 + "L" * 200 + "V" * 22 + "R" * 10 + k_seq
    ev_cerk = integrate_evidence(
        "OsCERK1",
        seq,
        [
            DomainHit("OsCERK1", "LysM", "PF01476", "pfam", "LysM", 120, 160, 122, 158, 0.25, 5.8),
            DomainHit("OsCERK1", "Pkinase", "PF00069", "pfam", "Kinase", 260, len(seq), 262, len(seq), 1e-50, 180.0),
        ],
        TopologyResult(
            "OsCERK1",
            "mock",
            signal_peptide=TopologySegment("SP", 1, 25),
            tm_helices=[TopologySegment("TM", 226, 247)],
        ),
    )
    res_cerk = clf.classify(ev_cerk)
    assert res_cerk.receptor_class == "RLK"
    assert res_cerk.ectodomain_type == "LysM"


def test_truncated_kinase_fragment_and_non_lysm_rlk_weak_lysm_guard() -> None:
    clf = RuleClassifier()

    # 1. <100 aa kinase fragment (C-terminally truncated RLK) must NOT leak into RLP or Secreted
    seq_trunc = "M" * 22 + "L" * 300 + "V" * 22 + "R" * 10 + "G" * 60
    ev_trunc = integrate_evidence(
        "TruncRLK_frag",
        seq_trunc,
        [
            DomainHit("TruncRLK_frag", "LRR_8", "PF13855", "pfam", "LRR", 60, 290, 62, 288, 1e-25, 90.0),
            DomainHit("TruncRLK_frag", "Pkinase", "PF00069", "pfam", "Kinase", 355, 410, 356, 408, 1e-10, 42.0),
            DomainHit("TruncRLK_frag", "RLK-Pelle_DLSV", "", "itak", "iTAK_RLK", 355, 410, 356, 408, 1e-12, 48.0),
        ],
        TopologyResult(
            "TruncRLK_frag",
            "mock",
            signal_peptide=TopologySegment("SP", 1, 22),
            tm_helices=[TopologySegment("TM", 323, 344)],
        ),
    )
    assert ev_trunc.integrated is not None
    assert ev_trunc.integrated.has_kinase_fragment is True
    assert "truncated_kinase_fragment" in ev_trunc.integrated.topology_flags
    res_trunc = clf.classify(ev_trunc)
    assert res_trunc.receptor_class == "Other"

    # 2. Non-LysM RLK (e.g., RLK-Pelle_RKF3) with weak LysM (e=17.0) must filter out weak LysM
    k_seq = "G" * 20 + "VAVK" + "A" * 80 + "HRDVKSS" + "N" * 18 + "DFG" + "T" * 90
    seq_rkf3 = "M" * 25 + "L" * 200 + "V" * 22 + "R" * 10 + k_seq
    ev_rkf3 = integrate_evidence(
        "RKF3_weak_lysm",
        seq_rkf3,
        [
            DomainHit("RKF3_weak_lysm", "LysM", "PF01476", "pfam", "LysM", 120, 160, 122, 158, 17.0, 5.6),
            DomainHit("RKF3_weak_lysm", "Pkinase", "PF00069", "pfam", "Kinase", 260, len(seq_rkf3), 262, len(seq_rkf3), 1e-40, 150.0),
            DomainHit("RKF3_weak_lysm", "RLK-Pelle_RKF3", "", "itak", "iTAK_RLK", 260, len(seq_rkf3), 262, len(seq_rkf3), 1e-50, 190.0),
        ],
        TopologyResult(
            "RKF3_weak_lysm",
            "mock",
            signal_peptide=TopologySegment("SP", 1, 25),
            tm_helices=[TopologySegment("TM", 226, 247)],
        ),
    )
    res_rkf3 = clf.classify(ev_rkf3)
    assert res_rkf3.receptor_class == "RLK"
    assert res_rkf3.ectodomain_type == "Other"
    assert "weak_lysm_filtered" in res_rkf3.evidence_flags


def test_scanner_sensitive_dom_evalue_cap() -> None:
    lysm_hmm = Path(__file__).resolve().parent.parent / "data/hmms/pfam/PF01476.hmm"
    if not lysm_hmm.exists():
        return
    # Weak marginal match vs absent cap: ensure scanner initializes and enforces sensitive_dom_evalue_cap
    scanner_strict = HmmScanner(lysm_hmm, source_db="pfam", sensitive_dom_evalue_cap=1e-3, cpus=1)
    assert scanner_strict.sensitive_dom_evalue_cap == 1e-3
    # Sequence with a random/noisy segment that shouldn't pass e <= 1e-3
    hits = scanner_strict.scan({"noise": "ACDEFGHIKLMNPQRSTVWY" * 15})
    assert all(h.evalue <= 1e-3 for h in hits["noise"])
