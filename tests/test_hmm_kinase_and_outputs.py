"""Unit tests for HMM-column kinase typing, domains TSV, excluded TSV, and default FASTAs."""

from __future__ import annotations

import csv
from pathlib import Path

from prrscan.cli import build_parser
from prrscan.hmm.scanner import extract_hmm_motifs_from_alignment
from prrscan.io import read_fasta
from prrscan.layer2.integrator import integrate_evidence
from prrscan.layer2.kinase import analyze_kinase_motifs_from_hmm
from prrscan.layer3.classifier import RuleClassifier
from prrscan.models import DomainHit, GPISlot, TopologyResult, TopologySegment
from prrscan.report import (
    write_domains_table,
    write_excluded_hits_table,
    write_receptor_fastas,
)


def test_extract_hmm_motifs_from_alignment_handles_insertions_and_gaps() -> None:
    # Build synthetic Pkinase alignment covering cols 25..145 with 1 insertion before VAIK and 1 gap
    hmm_parts = []
    tgt_parts = []
    # Cols 25..26 match
    hmm_parts.append("kk")
    tgt_parts.append("IV")
    # 1 insertion in target (hmm='.', tgt='q') -> target advances, hmm_col stays 27
    hmm_parts.append(".")
    tgt_parts.append("q")
    # Cols 27..30 (VAIK)
    hmm_parts.append("vAiK")
    tgt_parts.append("YAVK")
    # Cols 31..120 (90 match cols)
    hmm_parts.append("a" * 90)
    tgt_parts.append("A" * 90)
    # Cols 121..123 (HxD)
    hmm_parts.append("HrD")
    tgt_parts.append("HCD")
    # Cols 124..140 (17 match cols)
    hmm_parts.append("a" * 17)
    tgt_parts.append("A" * 17)
    # Cols 141..143 (DFG with deletion on col 142)
    hmm_parts.append("DFG")
    tgt_parts.append("D-G")

    motifs = extract_hmm_motifs_from_alignment(
        hmm_seq="".join(hmm_parts),
        target_seq="".join(tgt_parts),
        hmm_from=25,
        target_from=501,
        hmm_name="Pkinase",
    )
    by_name = {m[0]: m for m in motifs}
    assert by_name["VAIK"] == ("VAIK", "YAVK", 504, 507)
    assert by_name["HxD"] == ("HxD", "HCD", 598, 600)
    assert by_name["DFG"] == ("DFG", "D-G", 618, 619)


def test_analyze_kinase_motifs_from_hmm_and_fallback() -> None:
    k_seq = "A" * 280
    hit_rd = DomainHit(
        "q1", "Pkinase", "PF00069", "pfam", "Kinase", 200, 480, 202, 478, 1e-60, 210.0,
        hmm_motifs=(("VAIK", "VAVK", 225, 228), ("HxD", "HRD", 320, 322), ("DFG", "DFG", 340, 342)),
    )
    res_rd = analyze_kinase_motifs_from_hmm([hit_rd], k_seq, seq_offset=200)
    assert res_rd.kinase_type == "RD"
    assert res_rd.method == "hmm_columns"
    assert res_rd.vaik_motif == "VAVK"
    assert res_rd.vaik_region == (225, 228)
    assert res_rd.hrd_region == (320, 322)
    assert res_rd.dfg_region == (340, 342)

    hit_nonrd = DomainHit(
        "q2", "PK_Tyr_Ser-Thr", "PF07714", "pfam", "Kinase", 200, 480, 202, 478, 1e-60, 220.0,
        hmm_motifs=(("VAIK", "VAIK", 225, 228), ("HxD", "HCD", 320, 322), ("DFG", "DFG", 340, 342)),
    )
    res_nonrd = analyze_kinase_motifs_from_hmm([hit_nonrd], k_seq, seq_offset=200)
    assert res_nonrd.kinase_type == "non-RD"
    assert res_nonrd.method == "hmm_columns"

    # Mutated VAIK (VAVR instead of VAIK) must be called Pseudokinase even if regex wouldn't catch it
    hit_pseudo = DomainHit(
        "q3", "Pkinase", "PF00069", "pfam", "Kinase", 200, 480, 202, 478, 1e-50, 170.0,
        hmm_motifs=(("VAIK", "VAVR", 225, 228), ("HxD", "HRD", 320, 322), ("DFG", "DFG", 340, 342)),
    )
    res_pseudo = analyze_kinase_motifs_from_hmm([hit_pseudo], k_seq, seq_offset=200)
    assert res_pseudo.kinase_type == "Pseudokinase"
    assert res_pseudo.method == "hmm_columns"

    # When hmm_motifs is empty, falls back to regex
    regex_k = "G" * 20 + "VAIK" + "A" * 80 + "HRDVKSS" + "N" * 18 + "DFG" + "T" * 100
    hit_empty = DomainHit("q4", "Pkinase", "PF00069", "pfam", "Kinase", 100, 100 + len(regex_k) - 1, 100, 100 + len(regex_k) - 1, 1e-60, 200.0)
    res_fb = analyze_kinase_motifs_from_hmm([hit_empty], regex_k, seq_offset=100)
    assert res_fb.kinase_type == "RD"
    assert res_fb.method == "sequence_regex"
    assert res_fb.vaik_region == (120, 123)


def test_domains_excluded_and_fasta_exports(tmp_path: Path) -> None:
    rlk_seq = (
        "M" * 22
        + "L" * 198
        + "GAIAGIVIGCVLVVGIGLAL"
        + "K" * 10
        + "E" * 250
    )
    sec_seq = "M" * 22 + "S" * 160 + "E" * 40
    ste_seq = "A" * 400
    bg_seq = "Q" * 150

    ev_rlk = integrate_evidence(
        "AtRLK1",
        rlk_seq,
        [
            DomainHit("AtRLK1", "LRR_8", "PF13855", "pfam", "LRR", 35, 190, 37, 188, 1e-20, 80.0),
            DomainHit(
                "AtRLK1", "Pkinase", "PF00069", "pfam", "Kinase", 260, 490, 262, 488, 1e-60, 210.0,
                hmm_motifs=(("VAIK", "VAIK", 285, 288), ("HxD", "HCD", 380, 382), ("DFG", "DFG", 400, 402)),
            ),
            DomainHit("AtRLK1", "RLK-Pelle_LRR-XII-1", "", "itak", "iTAK_RLK", 260, 490, 262, 488, 1e-70, 250.0),
        ],
        TopologyResult(
            "AtRLK1",
            "tmbed_mps",
            signal_peptide=TopologySegment("SP", 1, 22),
            tm_helices=[TopologySegment("TM", 221, 240)],
        ),
    )
    ev_sec = integrate_evidence(
        "AtSec1",
        sec_seq,
        [DomainHit("AtSec1", "LRR_8", "PF13855", "pfam", "LRR", 40, 180, 42, 178, 1e-18, 72.0)],
        TopologyResult("AtSec1", "tmbed_mps", signal_peptide=TopologySegment("SP", 1, 22), tm_helices=[]),
    )
    ev_ste = integrate_evidence(
        "AtMAP3K",
        ste_seq,
        [
            DomainHit("AtMAP3K", "Pkinase", "PF00069", "pfam", "Kinase", 50, 350, 52, 348, 1e-50, 180.0),
            DomainHit("AtMAP3K", "STE_STE11", "", "itak", "iTAK_Other", 50, 350, 52, 348, 1e-70, 250.0),
        ],
        None,
    )
    ev_bg = integrate_evidence("AtBg", bg_seq, [], None)

    evs = [ev_rlk, ev_sec, ev_ste, ev_bg]
    results = RuleClassifier().classify_all(evs)

    dom_tsv = tmp_path / "out_domains.tsv"
    n_dom = write_domains_table(evs, results, dom_tsv, species="Arabidopsis thaliana")
    assert n_dom > 0
    with dom_tsv.open("r", encoding="utf-8") as fh:
        dom_rows = list(csv.DictReader(fh, delimiter="\t"))
    assert all(r["seq_id"] in ("AtRLK1", "AtSec1") for r in dom_rows)
    tm_rows = [r for r in dom_rows if r["feature_type"] == "TM"]
    assert len(tm_rows) == 1
    assert tm_rows[0]["sequence"] == "GAIAGIVIGCVLVVGIGLAL"
    assert "GxxxG" not in tm_rows[0]["domain_name"]
    motif_rows = {r["domain_name"]: r for r in dom_rows if r["feature_type"] == "Motif"}
    assert motif_rows["VAIK"]["sequence"] == "VAIK" and motif_rows["VAIK"]["start"] == "285"
    assert motif_rows["HxD"]["sequence"] == "HCD" and motif_rows["HxD"]["start"] == "380"
    assert motif_rows["DFG"]["sequence"] == "DFG" and motif_rows["DFG"]["start"] == "400"

    excl_tsv = tmp_path / "out_excluded.tsv"
    n_excl = write_excluded_hits_table(evs, results, excl_tsv, species="Arabidopsis thaliana")
    assert n_excl == 1
    with excl_tsv.open("r", encoding="utf-8") as fh:
        excl_rows = list(csv.DictReader(fh, delimiter="\t"))
    assert [r["seq_id"] for r in excl_rows] == ["AtMAP3K"]

    prr_fa = tmp_path / "out_prr.fasta"
    kin_fa = tmp_path / "out_kinase.fasta"
    ecto_fa = tmp_path / "out_ectodomain.fasta"
    counts = write_receptor_fastas(evs, results, prr_fa, kin_fa, ecto_fa)
    assert counts == {"prr_fasta": 2, "kinase_fasta": 1, "ecto_fasta": 2}
    assert set(read_fasta(prr_fa).keys()) == {"AtRLK1", "AtSec1"}
    assert set(read_fasta(kin_fa).keys()) == {"AtRLK1"}
    assert set(read_fasta(ecto_fa).keys()) == {"AtRLK1", "AtSec1"}
    assert len(prr_fa.read_text(encoding="utf-8").splitlines()) == 4
    assert len(kin_fa.read_text(encoding="utf-8").splitlines()) == 2
    assert len(ecto_fa.read_text(encoding="utf-8").splitlines()) == 4


def test_cli_new_output_flags() -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "scan",
            "in.fa",
            "--out-tsv",
            "out.tsv",
            "--include-other",
            "--no-fasta",
        ]
    )
    assert args.include_other is True
    assert args.no_fasta is True
    defaults = parser.parse_args(["scan", "in.fa", "--out-tsv", "out.tsv"])
    assert defaults.include_other is False
    assert defaults.no_fasta is False
    assert defaults.no_topology_cache is False
    assert defaults.out_topology_3line is None

    topo_args = parser.parse_args(
        [
            "scan",
            "in.fa",
            "--out-tsv",
            "out.tsv",
            "--out-topology-3line",
            "cache.3line.gz",
            "--no-topology-cache",
        ]
    )
    assert topo_args.out_topology_3line == Path("cache.3line.gz")
    assert topo_args.no_topology_cache is True


def test_topology_3line_and_gzip_roundtrip(tmp_path: Path) -> None:
    from prrscan.models import ProteinEvidence
    from prrscan.topology.external import parse_3line_file, parse_3line_topology, write_topology_3line

    raw_str = "S" * 22 + "o" * 40 + "H" * 22 + "i" * 30
    seq = "M" * len(raw_str)
    topo = parse_3line_topology("AtRLP_test", raw_str, backend="tmbed_mps")
    ev1 = ProteinEvidence(seq_id="AtRLP_test", length=len(seq), topology=topo, sequence=seq)
    ev2 = ProteinEvidence(seq_id="AtBg_no_topo", length=50, topology=None, sequence="A" * 50)

    for fname in ("cache.3line", "cache.3line.gz"):
        out_p = tmp_path / fname
        written = write_topology_3line([ev1, ev2], out_p)
        assert written == 1
        loaded = parse_3line_file(out_p, backend="3line")
        assert list(loaded.keys()) == ["AtRLP_test"]
        rec = loaded["AtRLP_test"]
        assert rec.has_sp is True
        assert rec.signal_peptide == topo.signal_peptide
        assert rec.tm_helices == topo.tm_helices
        assert rec.segments == topo.segments
        assert rec.raw_topology == topo.raw_topology
