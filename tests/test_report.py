"""Unit tests for automatic PRRscan summary tables and unified per-gene PRR reports."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from prrscan.cli import main as cli_main
from prrscan.io import write_fasta
from prrscan.layer2.integrator import integrate_evidence
from prrscan.layer3.classifier import RuleClassifier
from prrscan.models import DomainHit, GPISlot, TopologyResult, TopologySegment
from prrscan.report import (
    PRR_RECEPTOR_CLASSES,
    format_summary_text,
    write_prr_report_table,
    write_run_log,
    write_summary_table,
)


def _sample_evidences_and_results():
    k_rd = "G" * 20 + "VAVK" + "A" * 80 + "HRDVKSS" + "N" * 18 + "DFG" + "T" * 90
    k_nonrd = "G" * 20 + "VAIK" + "A" * 80 + "HCDIKPA" + "S" * 18 + "DFG" + "T" * 90

    ev_rlk = integrate_evidence(
        "Gene_RLK",
        "M" * 24 + "L" * 200 + "V" * 22 + "R" * 10 + k_nonrd,
        [
            DomainHit("Gene_RLK", "LRR_8", "PF13855", "pfam", "LRR", 40, 200, 42, 198, 1e-20, 80.0),
            DomainHit("Gene_RLK", "Pkinase", "PF00069", "pfam", "Kinase", 257, 480, 258, 479, 1e-50, 180.0),
            DomainHit("Gene_RLK", "RLK-Pelle_LRR-XII-1", "", "itak", "iTAK_RLK", 257, 480, 258, 479, 1e-60, 210.0),
        ],
        TopologyResult("Gene_RLK", "mock", signal_peptide=TopologySegment("SP", 1, 24), tm_helices=[TopologySegment("TM", 225, 246)]),
    )
    ev_rlck = integrate_evidence(
        "Gene_RLCK",
        k_rd,
        [
            DomainHit("Gene_RLCK", "Pkinase", "PF00069", "pfam", "Kinase", 1, len(k_rd), 2, len(k_rd), 1e-50, 180.0),
            DomainHit("Gene_RLCK", "RLK-Pelle_RLCK-VIIa-2", "", "itak", "iTAK_RLK", 1, len(k_rd), 2, len(k_rd), 1e-60, 210.0),
        ],
        TopologyResult("Gene_RLCK", "mock", tm_helices=[]),
    )
    ev_trunc = integrate_evidence(
        "Gene_TruncRLK",
        k_rd,
        [
            DomainHit("Gene_TruncRLK", "Pkinase", "PF00069", "pfam", "Kinase", 1, len(k_rd), 2, len(k_rd), 1e-50, 180.0),
            DomainHit("Gene_TruncRLK", "RLK-Pelle_DLSV", "", "itak", "iTAK_RLK", 1, len(k_rd), 2, len(k_rd), 1e-60, 210.0),
        ],
        TopologyResult("Gene_TruncRLK", "mock", tm_helices=[]),
    )
    ev_rlp = integrate_evidence(
        "Gene_RLP",
        "A" * 520,
        [DomainHit("Gene_RLP", "LRR_8", "PF13855", "pfam", "LRR", 50, 460, 52, 458, 1e-25, 95.0)],
        TopologyResult("Gene_RLP", "mock", signal_peptide=TopologySegment("SP", 1, 22), tm_helices=[TopologySegment("TM", 480, 502)]),
    )
    ev_gpi = integrate_evidence(
        "Gene_GPI",
        "A" * 410,
        [DomainHit("Gene_GPI", "LysM", "PF01476", "pfam", "LysM", 60, 180, 62, 178, 1e-12, 45.0)],
        TopologyResult(
            "Gene_GPI",
            "mock",
            signal_peptide=TopologySegment("SP", 1, 24),
            tm_helices=[],
            gpi_anchor=GPISlot(predicted=True, omega_site=385, score=0.9, backend="mock"),
        ),
    )
    ev_sec = integrate_evidence(
        "Gene_Secreted",
        "M" * 22 + "L" * 280 + "DEKRDQNRKSPQETDKR",
        [DomainHit("Gene_Secreted", "LRR_8", "PF13855", "pfam", "LRR", 60, 270, 62, 268, 1e-20, 80.0)],
        TopologyResult("Gene_Secreted", "mock", signal_peptide=TopologySegment("SP", 1, 22), tm_helices=[]),
    )
    ev_other = integrate_evidence("Gene_Other", "M" * 150, [], TopologyResult("Gene_Other", "mock"))
    evs = [ev_sec, ev_other, ev_gpi, ev_rlp, ev_trunc, ev_rlck, ev_rlk]
    results = RuleClassifier().classify_all(evs)
    return evs, results


def test_summary_and_unified_prr_report_tables(tmp_path: Path) -> None:
    evs, results = _sample_evidences_and_results()

    sum_path = tmp_path / "summary.tsv"
    rep_path = tmp_path / "report.tsv"

    sum_rows = write_summary_table(results, sum_path, evidences=evs, species="Stapelia leendertziae")
    n_rep = write_prr_report_table(evs, results, rep_path, species="Stapelia leendertziae")
    assert n_rep == 6  # all 6 PRR classes retained, Other excluded

    with sum_path.open("r", encoding="utf-8") as fh:
        loaded_sum = list(csv.DictReader(fh, delimiter="\t"))
    assert len(loaded_sum) == len(sum_rows)
    cls_totals = {
        r["receptor_class"]: int(r["count"])
        for r in loaded_sum
        if r["section"] == "class_summary"
    }
    assert cls_totals["RLK"] == 1
    assert cls_totals["RLCK"] == 1
    assert cls_totals["Soluble_or_Truncated_RLK"] == 1
    assert cls_totals["RLP"] == 1
    assert cls_totals["GPI-PRR"] == 1
    assert cls_totals["Secreted_Ectodomain"] == 1
    assert cls_totals["Total_Kinase_Receptors"] == 3
    assert cls_totals["Total_NonKinase_PRRs"] == 2
    assert cls_totals["Total_All_PRRs"] == 6
    assert cls_totals["Other"] == 1
    assert cls_totals["Total_Proteome"] == 7

    assert any(
        r["section"] == "class_by_ectodomain" and r["receptor_class"] == "GPI-PRR" and r["category"] == "LysM"
        for r in loaded_sum
    )
    assert any(
        r["section"] == "class_by_kinase_type" and r["receptor_class"] == "RLK" and r["category"] == "non-RD"
        for r in loaded_sum
    )

    with rep_path.open("r", encoding="utf-8") as fh:
        rep_rows = list(csv.DictReader(fh, delimiter="\t"))
    assert [r["receptor_class"] for r in rep_rows] == list(PRR_RECEPTOR_CLASSES)
    assert rep_rows[0]["species"] == "Stapelia leendertziae"
    assert rep_rows[0]["top_itak_hit"].startswith("LRR-XII-1(")
    assert rep_rows[4]["gpi_predicted"] == "True"
    assert rep_rows[4]["gpi_omega_site"] == "385"

    txt = format_summary_text(results, species="Stapelia leendertziae")
    assert "Total_All_PRRs=6" in txt
    assert "GPI-PRR=1" in txt


def test_cli_scan_auto_generates_summary_and_prr_report(tmp_path: Path, monkeypatch) -> None:
    fasta_path = tmp_path / "prot.fasta"
    topo_path = tmp_path / "topo.3line"
    out_tsv = tmp_path / "scan.tsv"

    k_seq = "G" * 20 + "VAVK" + "A" * 80 + "HRDVKSS" + "N" * 18 + "DFG" + "T" * 90
    rlk_seq = "M" * 25 + "L" * 200 + "V" * 22 + "R" * 10 + k_seq
    rlp_seq = "M" * 22 + "L" * 200 + "V" * 22 + "R" * 10
    other_seq = "A" * 120
    write_fasta({"AtRLK": rlk_seq, "AtRLP": rlp_seq, "Cyto": other_seq}, fasta_path)
    topo_path.write_text(
        f">AtRLK\n{rlk_seq}\n{'S'*25}{'o'*200}{'h'*22}{'i'*(len(rlk_seq)-247)}\n"
        f">AtRLP\n{rlp_seq}\n{'S'*22}{'o'*200}{'h'*22}{'i'*10}\n",
        encoding="utf-8",
    )

    class _FakeScanner:
        def __init__(self, hmm_path, source_db="pfam", **kwargs) -> None:
            self.source_db = source_db

        def scan(self, sequences: dict[str, str]) -> dict[str, list[DomainHit]]:
            out: dict[str, list[DomainHit]] = {sid: [] for sid in sequences}
            if self.source_db == "pfam":
                out["AtRLK"] = [
                    DomainHit("AtRLK", "LRR_8", "PF13855", "pfam", "LRR", 40, 210, 42, 208, 1e-20, 80.0),
                    DomainHit("AtRLK", "Pkinase", "PF00069", "pfam", "Kinase", 258, len(rlk_seq), 260, len(rlk_seq), 1e-50, 180.0),
                ]
                out["AtRLP"] = [
                    DomainHit("AtRLP", "LRR_8", "PF13855", "pfam", "LRR", 40, 210, 42, 208, 1e-20, 80.0),
                ]
            elif self.source_db == "itak":
                out["AtRLK"] = [
                    DomainHit("AtRLK", "RLK-Pelle_LRR-XII-1", "", "itak", "iTAK_RLK", 258, len(rlk_seq), 260, len(rlk_seq), 1e-60, 210.0),
                ]
            return out

    import prrscan.pipeline as pipeline_mod

    monkeypatch.setattr(pipeline_mod, "HmmScanner", _FakeScanner)

    rc = cli_main(
        [
            "scan",
            str(fasta_path),
            "--pfam-hmm",
            "dummy.hmm",
            "--itak-hmm",
            "dummy_itak.hmm",
            "--species",
            "Test species",
            "--topology-backend",
            "external",
            "--topology-file",
            str(topo_path),
            "--out-tsv",
            str(out_tsv),
        ]
    )
    assert rc == 0
    auto_sum = tmp_path / "scan_summary.tsv"
    auto_md = tmp_path / "scan_summary.md"
    auto_rep = tmp_path / "scan_prr_report.tsv"
    auto_run = tmp_path / "scan_run_info.json"
    assert auto_sum.exists()
    assert auto_md.exists()
    assert auto_rep.exists()
    assert auto_run.exists()
    md_text = auto_md.read_text(encoding="utf-8")
    assert "Receptor Class Overview" in md_text
    assert "Ectodomain Type Breakdown" in md_text
    assert "Kinase Catalytic Motif Breakdown" in md_text
    assert "prrscan scan " in md_text
    run_info = json.loads(auto_run.read_text(encoding="utf-8"))
    assert run_info["subcommand"] == "scan"
    assert run_info["species"] == "Test species"
    assert "timestamp_utc" in run_info
    assert "prrscan_version" in run_info
    assert "prrscan scan " in run_info["command"]
    assert run_info["class_counts"]["RLK"] == 1
    assert run_info["class_counts"]["RLP"] == 1
    with auto_rep.open("r", encoding="utf-8") as fh:
        rep_ids = [r["seq_id"] for r in csv.DictReader(fh, delimiter="\t")]
    assert rep_ids == ["AtRLK", "AtRLP"]

    # Direct write_run_log check (e.g., phylo)
    phylo_log = write_run_log(
        tmp_path / "prrscan_phylo_run_info.json",
        command_name="phylo",
        argv=["--out-dir", "out", "--style", "both"],
        version="0.1.0",
        extra={"n_tips": 10},
    )
    assert phylo_log["subcommand"] == "phylo"
    assert phylo_log["command"] == "prrscan --out-dir out --style both"

    # --no-summary skips writing summary/report/run_info files
    out_nosum = tmp_path / "nosum.tsv"
    rc2 = cli_main(
        [
            "scan",
            str(fasta_path),
            "--pfam-hmm",
            "dummy.hmm",
            "--itak-hmm",
            "dummy_itak.hmm",
            "--topology-backend",
            "external",
            "--topology-file",
            str(topo_path),
            "--no-summary",
            "--out-tsv",
            str(out_nosum),
        ]
    )
    assert rc2 == 0
    assert out_nosum.exists()
    assert not (tmp_path / "nosum_summary.tsv").exists()
    assert not (tmp_path / "nosum_summary.md").exists()
    assert not (tmp_path / "nosum_prr_report.tsv").exists()
    assert not (tmp_path / "nosum_run_info.json").exists()
