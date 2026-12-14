"""Unit and integration tests for prrscan.phylo and `prrscan phylo` CLI."""

from __future__ import annotations

import csv
import os
import subprocess
import sys
from pathlib import Path

import pytest

from prrscan.cli import build_parser
from prrscan.io import read_fasta, write_fasta
from prrscan.phylo.plot import plot_rlk_tree
from prrscan.phylo.runner import (
    assess_homolog_consistency,
    classify_patristic_confidence,
    clean_tip_id,
    compute_patristic_homologs,
    prepare_phylo_inputs,
)


def test_clean_tip_id_sanitization_and_dedup() -> None:
    used: set[str] = set()
    t1 = clean_tip_id("RefPRR", "sp|Q9FL28|FLS2_ARATH", used)
    t2 = clean_tip_id("RefPRR", "sp|Q9FL28|FLS2_ARATH", used)
    t3 = clean_tip_id("Query Species", "gene:01/alpha beta", used)
    assert t1 == "RefPRR__Q9FL28_FLS2_ARATH"
    assert t2 == "RefPRR__Q9FL28_FLS2_ARATH_2"
    assert t3 == "Query_Species__gene_01_alpha_beta"
    assert len(used) == 3


def test_prepare_phylo_inputs_with_ref_and_queries(tmp_path: Path) -> None:
    ref_fa = tmp_path / "ref.fasta"
    ref_tsv = tmp_path / "ref_bench.tsv"
    ref_csv = tmp_path / "ref_table.csv"
    write_fasta(
        {
            "AtFLS2|Arabidopsis_thaliana": "MKLLVVFL",
            "AtBRI1|Arabidopsis_thaliana": "MKTLLLFF",
        },
        ref_fa,
    )
    with ref_tsv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=[
                "key",
                "fasta_header",
                "ref_id",
                "ref_ecto",
                "pred_subfamily",
                "pred_kinase_type",
            ],
            delimiter="\t",
        )
        w.writeheader()
        w.writerow(
            {
                "key": "AtFLS2|Arabidopsis_thaliana",
                "fasta_header": "AtFLS2|Arabidopsis_thaliana",
                "ref_id": "AtFLS2",
                "ref_ecto": "LRR",
                "pred_subfamily": "LRR-XII",
                "pred_kinase_type": "non-RD",
            }
        )
        w.writerow(
            {
                "key": "AtBRI1|Arabidopsis_thaliana",
                "fasta_header": "AtBRI1|Arabidopsis_thaliana",
                "ref_id": "AtBRI1",
                "ref_ecto": "LRR",
                "pred_subfamily": "LRR-Xb",
                "pred_kinase_type": "RD",
            }
        )
    with ref_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["ID", "Dataset_Scope"])
        w.writeheader()
        w.writerow({"ID": "AtFLS2", "Dataset_Scope": "Core_PRR"})
        w.writerow({"ID": "AtBRI1", "Dataset_Scope": "NonPRR_Reference"})

    q_fa = tmp_path / "oryza.fasta"
    q_tsv = tmp_path / "oryza.tsv"
    write_fasta({"OsGene1": "MVVVVV", "OsGene2": "MLLLLL"}, q_fa)
    with q_tsv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=["seq_id", "ectodomain_type", "subfamily", "kinase_type"],
            delimiter="\t",
        )
        w.writeheader()
        w.writerow(
            {
                "seq_id": "OsGene1",
                "ectodomain_type": "LRR",
                "subfamily": "LRR-XII",
                "kinase_type": "non-RD",
            }
        )
        w.writerow(
            {
                "seq_id": "OsGene2",
                "ectodomain_type": "LysM",
                "subfamily": "NA",
                "kinase_type": "RD",
            }
        )

    out_fa, out_meta = prepare_phylo_inputs(
        queries=[("Oryza sativa", q_fa, q_tsv)],
        out_fasta=tmp_path / "combined.fasta",
        out_metadata=tmp_path / "combined_meta.tsv",
        ref_fasta=ref_fa,
        ref_tsv=ref_tsv,
        ref_csv=ref_csv,
        include_rlck_landmarks=False,
        min_kinase_len=0,
    )
    seqs = read_fasta(out_fa)
    assert len(seqs) == 4
    with out_meta.open("r", encoding="utf-8") as fh:
        rows = {r["orig_id"]: r for r in csv.DictReader(fh, delimiter="\t")}
    assert rows["AtFLS2|Arabidopsis_thaliana"]["dataset_scope"] == "Core_PRR"
    assert rows["AtBRI1|Arabidopsis_thaliana"]["dataset_scope"] == "NonPRR_Reference"
    assert rows["OsGene1"]["source"] == "Oryza sativa"
    assert rows["OsGene1"]["ectodomain_type"] == "LRR"


def test_prepare_phylo_inputs_filters_rlck_and_short_kinases(tmp_path: Path) -> None:
    ref_fa = tmp_path / "ref.fasta"
    # Diverged 135 aa reference pseudokinase (like OsMYR1) must always be kept regardless of min_kinase_len.
    write_fasta({"OsMYR1|Oryza_sativa": "A" * 135}, ref_fa)

    q_fa = tmp_path / "query.fasta"
    q_tsv = tmp_path / "query.tsv"
    write_fasta(
        {
            "Q_RLK_full": "M" * 250,
            "Q_RLK_short": "M" * 120,
            "Q_RLCK_160": "M" * 160,
        },
        q_fa,
    )
    with q_tsv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=["seq_id", "receptor_class", "ectodomain_type", "subfamily", "kinase_type"],
            delimiter="\t",
        )
        w.writeheader()
        w.writerow(
            {
                "seq_id": "Q_RLK_full",
                "receptor_class": "RLK",
                "ectodomain_type": "LRR",
                "subfamily": "LRR-XII-1",
                "kinase_type": "non-RD",
            }
        )
        w.writerow(
            {
                "seq_id": "Q_RLK_short",
                "receptor_class": "RLK",
                "ectodomain_type": "LRR",
                "subfamily": "LRR-XII-1",
                "kinase_type": "Unknown",
            }
        )
        w.writerow(
            {
                "seq_id": "Q_RLCK_160",
                "receptor_class": "RLCK",
                "ectodomain_type": "None",
                "subfamily": "RLCK-XII-2",
                "kinase_type": "Unknown",
            }
        )

    # Default: classes='both', min_kinase_len=150 (with bundled RLCK landmarks disabled)
    fa_def, meta_def = prepare_phylo_inputs(
        queries=[("Oryza sativa", q_fa, q_tsv)],
        out_fasta=tmp_path / "def.fasta",
        out_metadata=tmp_path / "def.tsv",
        ref_fasta=ref_fa,
        include_rlck_landmarks=False,
    )
    with meta_def.open("r", encoding="utf-8") as fh:
        rows_def = {r["orig_id"]: r for r in csv.DictReader(fh, delimiter="\t")}
    assert set(rows_def) == {"OsMYR1|Oryza_sativa", "Q_RLK_full", "Q_RLCK_160"}
    assert rows_def["Q_RLK_full"]["receptor_class"] == "RLK"
    assert rows_def["Q_RLCK_160"]["receptor_class"] == "RLCK"
    assert len(read_fasta(fa_def)) == 3

    # Default with bundled conserved RLCK landmarks enabled automatically includes AtBIK1/AtPBS1/AtBSK1
    fa_lm, meta_lm = prepare_phylo_inputs(
        queries=[("Oryza sativa", q_fa, q_tsv)],
        out_fasta=tmp_path / "lm.fasta",
        out_metadata=tmp_path / "lm.tsv",
        ref_fasta=ref_fa,
    )
    with meta_lm.open("r", encoding="utf-8") as fh:
        rows_lm = list(csv.DictReader(fh, delimiter="\t"))
    assert any(r["dataset_scope"] == "RLCK_Reference" and r["ref_label"] == "AtBIK1" for r in rows_lm)
    assert len(read_fasta(fa_lm)) > 3

    # classes='rlk' excludes RLCK queries and omits RLCK landmarks
    fa_rlk, meta_rlk = prepare_phylo_inputs(
        queries=[("Oryza sativa", q_fa, q_tsv)],
        out_fasta=tmp_path / "rlk.fasta",
        out_metadata=tmp_path / "rlk.tsv",
        ref_fasta=ref_fa,
        classes="rlk",
    )
    with meta_rlk.open("r", encoding="utf-8") as fh:
        rows_rlk = {r["orig_id"]: r for r in csv.DictReader(fh, delimiter="\t")}
    assert set(rows_rlk) == {"OsMYR1|Oryza_sativa", "Q_RLK_full"}

    # classes='rlck' excludes RLK refs & RLK queries, keeps RLCK queries + bundled RLCK landmarks
    fa_rlck, meta_rlck = prepare_phylo_inputs(
        queries=[("Oryza sativa", q_fa, q_tsv)],
        out_fasta=tmp_path / "rlck_only.fasta",
        out_metadata=tmp_path / "rlck_only.tsv",
        ref_fasta=ref_fa,
        classes="rlck",
    )
    with meta_rlck.open("r", encoding="utf-8") as fh:
        rows_rlck_only = list(csv.DictReader(fh, delimiter="\t"))
    assert all(r["receptor_class"] == "RLCK" for r in rows_rlck_only)
    assert any(r["orig_id"] == "Q_RLCK_160" for r in rows_rlck_only)
    assert any(r["dataset_scope"] == "RLCK_Reference" for r in rows_rlck_only)
    assert not any(r["orig_id"] == "OsMYR1|Oryza_sativa" for r in rows_rlck_only)
    assert len(read_fasta(fa_rlck)) >= 10


def _write_synthetic_tree_and_meta(tmp_path: Path, include_atha: bool = True) -> tuple[Path, Path]:
    tree_path = tmp_path / "syn.nwk"
    meta_path = tmp_path / "syn_meta.tsv"
    # Includes a 0.0-branch-length sister pair (SIF2 vs Atha_SIF2) plus clear clade structure.
    if include_atha:
        nwk = (
            "(((Ref_SIF2:0.0,Atha_SIF2:0.0)0.99:0.20,Oryza_1:0.15)0.95:0.30,"
            "(Dev_BRI1:0.25,(Ref_WAK1:0.18,Oryza_2:0.12)0.88:0.22)0.90:0.30);\n"
        )
    else:
        nwk = (
            "((Ref_SIF2:0.10,Oryza_1:0.15)0.95:0.30,"
            "(Dev_BRI1:0.25,(Ref_WAK1:0.18,Oryza_2:0.12)0.88:0.22)0.90:0.30);\n"
        )
    tree_path.write_text(nwk, encoding="utf-8")

    rows = [
        {
            "tip_id": "Ref_SIF2",
            "orig_id": "SIF2|Arabidopsis_thaliana",
            "source": "RefPlantPRR",
            "dataset_scope": "Core_PRR",
            "species": "Arabidopsis_thaliana",
            "ectodomain_type": "Malectin-LRR",
            "subfamily": "NA",
            "kinase_type": "RD",
            "is_refplantprr": "True",
            "ref_label": "SIF2",
        },
        {
            "tip_id": "Dev_BRI1",
            "orig_id": "AtBRI1|Arabidopsis_thaliana",
            "source": "Developmental_Reference",
            "dataset_scope": "NonPRR_Reference",
            "species": "Arabidopsis_thaliana",
            "ectodomain_type": "LRR",
            "subfamily": "LRR-Xb",
            "kinase_type": "RD",
            "is_refplantprr": "False",
            "ref_label": "AtBRI1",
        },
        {
            "tip_id": "Ref_WAK1",
            "orig_id": "AtWAK1|Arabidopsis_thaliana",
            "source": "RefPlantPRR",
            "dataset_scope": "Core_PRR",
            "species": "Arabidopsis_thaliana",
            "ectodomain_type": "WAK/EGF",
            "subfamily": "NA",
            "kinase_type": "non-RD",
            "is_refplantprr": "True",
            "ref_label": "AtWAK1",
        },
        {
            "tip_id": "Oryza_1",
            "orig_id": "Os01g0100",
            "source": "Oryza sativa",
            "dataset_scope": "Proteome",
            "species": "Oryza sativa",
            "ectodomain_type": "Malectin-LRR",
            "subfamily": "NA",
            "kinase_type": "RD",
            "is_refplantprr": "False",
            "ref_label": "",
        },
        {
            "tip_id": "Oryza_2",
            "orig_id": "Os02g0200",
            "source": "Oryza sativa",
            "dataset_scope": "Proteome",
            "species": "Oryza sativa",
            "ectodomain_type": "WAK/EGF",
            "subfamily": "NA",
            "kinase_type": "non-RD",
            "is_refplantprr": "False",
            "ref_label": "",
        },
    ]
    if include_atha:
        rows.append(
            {
                "tip_id": "Atha_SIF2",
                "orig_id": "AT1G51850",
                "source": "Arabidopsis thaliana",
                "dataset_scope": "Proteome",
                "species": "Arabidopsis thaliana",
                "ectodomain_type": "Malectin-LRR",
                "subfamily": "NA",
                "kinase_type": "RD",
                "is_refplantprr": "False",
                "ref_label": "",
            }
        )

    with meta_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    return tree_path, meta_path


def test_compute_patristic_homologs_exact_distances(tmp_path: Path) -> None:
    tree_path, meta_path = _write_synthetic_tree_and_meta(tmp_path, include_atha=True)
    out_tsv = tmp_path / "homologs.tsv"
    rows = compute_patristic_homologs(tree_path, meta_path, out_tsv)
    by_qid = {r["query_id"]: r for r in rows}

    assert by_qid["AT1G51850"]["nearest_ref_id"] == "SIF2"
    assert float(by_qid["AT1G51850"]["nearest_ref_patristic_dist"]) == pytest.approx(0.0, abs=1e-4)
    assert by_qid["AT1G51850"]["patristic_confidence"] == "High"
    assert by_qid["AT1G51850"]["homolog_consistency"] == "Consistent"
    assert by_qid["Os01g0100"]["nearest_ref_id"] == "SIF2"
    assert float(by_qid["Os01g0100"]["nearest_ref_patristic_dist"]) == pytest.approx(0.35, abs=1e-4)
    assert float(by_qid["Os01g0100"]["mrca_ref_support"]) == pytest.approx(0.95, abs=1e-3)
    assert by_qid["Os01g0100"]["nearest_atha_id"] == "AT1G51850"
    assert by_qid["Os01g0100"]["receptor_class"] == "RLK"
    assert by_qid["Os01g0100"]["nearest_ref_class"] == "RLK"
    assert by_qid["Os02g0200"]["nearest_ref_id"] == "AtWAK1"
    assert float(by_qid["Os02g0200"]["nearest_ref_patristic_dist"]) == pytest.approx(0.30, abs=1e-4)

    # Without Arabidopsis thaliana proteome present, nearest_atha_id column is omitted cleanly.
    no_atha_dir = tmp_path / "no_atha"
    no_atha_dir.mkdir(parents=True, exist_ok=True)
    t2, m2 = _write_synthetic_tree_and_meta(no_atha_dir, include_atha=False)
    rows2 = compute_patristic_homologs(t2, m2, no_atha_dir / "homologs.tsv")
    assert "nearest_atha_id" not in rows2[0]


def test_plot_rlk_tree_rectangular(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    if "MPLCONFIGDIR" not in os.environ:
        monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mpl"))
    tree_path, meta_path = _write_synthetic_tree_and_meta(tmp_path, include_atha=True)

    out_png = tmp_path / "tree_rectangular.png"
    out_pdf = tmp_path / "tree_rectangular.pdf"
    out_svg = tmp_path / "tree_rectangular.svg"
    itol_dir = tmp_path / "itol_rectangular"
    stats = plot_rlk_tree(
        tree_path=tree_path,
        meta_path=meta_path,
        out_png=out_png,
        out_pdf=out_pdf,
        out_itol_dir=itol_dir,
        out_svg=out_svg,
        style="rectangular",
    )
    assert stats["n_tips"] == 6
    assert stats["n_labels"] == 3
    assert stats["n_dev"] == 1
    assert stats["n_sup"] == 2
    assert out_png.stat().st_size > 1000
    assert out_pdf.stat().st_size > 1000
    assert out_svg.stat().st_size > 1000
    assert "background-color:#FFFFFF" in out_svg.read_text(encoding="utf-8")[:500]
    assert (itol_dir / "itol_species.txt").exists()
    assert (itol_dir / "itol_kinase_type.txt").exists()
    assert (itol_dir / "itol_ectodomain.txt").exists()
    assert not (itol_dir / "itol_receptor_class.txt").exists()

    with pytest.raises(ValueError, match="Unsupported plot style"):
        plot_rlk_tree(
            tree_path=tree_path,
            meta_path=meta_path,
            out_png=tmp_path / "circ.png",
            out_pdf=tmp_path / "circ.pdf",
            out_itol_dir=itol_dir,
            style="circular",
        )


def test_plot_rlk_and_rlck_4track_and_itol(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    if "MPLCONFIGDIR" not in os.environ:
        monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mpl"))
    tree_path, meta_path = _write_synthetic_tree_and_meta(tmp_path, include_atha=True)
    with meta_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    for row in rows:
        row["receptor_class"] = "RLCK" if row["tip_id"] == "Oryza_2" else "RLK"
    meta4 = tmp_path / "syn_meta_4track.tsv"
    with meta4.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(rows)

    out_png = tmp_path / "tree4_rectangular.png"
    out_pdf = tmp_path / "tree4_rectangular.pdf"
    out_svg = tmp_path / "tree4_rectangular.svg"
    itol_dir = tmp_path / "itol4_rectangular"
    stats = plot_rlk_tree(
        tree_path=tree_path,
        meta_path=meta4,
        out_png=out_png,
        out_pdf=out_pdf,
        out_itol_dir=itol_dir,
        out_svg=out_svg,
        style="rectangular",
    )
    assert stats["n_tips"] == 6
    assert out_png.stat().st_size > 1000
    assert out_pdf.stat().st_size > 1000
    assert out_svg.stat().st_size > 1000
    assert (itol_dir / "itol_receptor_class.txt").exists()


def test_plot_rlck_only_2track_and_no_refs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    if "MPLCONFIGDIR" not in os.environ:
        monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mpl"))
    tree_path = tmp_path / "rlck_only.nwk"
    tree_path.write_text("((OsRLCK_1:0.10,OsRLCK_2:0.12)0.95:0.20,AtRLCK_1:0.18);\n", encoding="utf-8")
    meta_path = tmp_path / "rlck_only_meta.tsv"
    fieldnames = [
        "tip_id",
        "orig_id",
        "source",
        "dataset_scope",
        "receptor_class",
        "species",
        "ectodomain_type",
        "subfamily",
        "kinase_type",
        "is_refplantprr",
        "ref_label",
    ]
    rows = [
        {
            "tip_id": "OsRLCK_1",
            "orig_id": "OsRLCK_1",
            "source": "Oryza sativa",
            "dataset_scope": "Proteome",
            "receptor_class": "RLCK",
            "species": "Oryza sativa",
            "ectodomain_type": "None",
            "subfamily": "RLCK-VIIa-2",
            "kinase_type": "RD",
            "is_refplantprr": "False",
            "ref_label": "",
        },
        {
            "tip_id": "OsRLCK_2",
            "orig_id": "OsRLCK_2",
            "source": "Oryza sativa",
            "dataset_scope": "Proteome",
            "receptor_class": "RLCK",
            "species": "Oryza sativa",
            "ectodomain_type": "None",
            "subfamily": "RLCK-XII-1",
            "kinase_type": "Pseudokinase",
            "is_refplantprr": "False",
            "ref_label": "",
        },
        {
            "tip_id": "AtRLCK_1",
            "orig_id": "AtRLCK_1",
            "source": "Arabidopsis thaliana",
            "dataset_scope": "Proteome",
            "receptor_class": "RLCK",
            "species": "Arabidopsis thaliana",
            "ectodomain_type": "None",
            "subfamily": "RLCK-VIIa-1",
            "kinase_type": "non-RD",
            "is_refplantprr": "False",
            "ref_label": "",
        },
    ]
    with meta_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t")
        w.writeheader()
        w.writerows(rows)

    homolog_rows = compute_patristic_homologs(tree_path, meta_path, tmp_path / "homologs_rlck.tsv")
    assert len(homolog_rows) == 3
    assert all(r["nearest_ref_patristic_dist"] == "NA" for r in homolog_rows)

    out_png = tmp_path / "tree_rlck.png"
    out_pdf = tmp_path / "tree_rlck.pdf"
    itol_dir = tmp_path / "itol_rlck"
    stats = plot_rlk_tree(
        tree_path=tree_path,
        meta_path=meta_path,
        out_png=out_png,
        out_pdf=out_pdf,
        out_itol_dir=itol_dir,
        style="rectangular",
    )
    assert stats["n_tips"] == 3
    assert stats["n_labels"] == 0
    assert out_png.stat().st_size > 1000
    assert not (itol_dir / "itol_receptor_class.txt").exists()


def test_kinase_length_histogram_and_landmark_priority(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from prrscan.phylo.plot import _landmark_tier, plot_kinase_length_histogram

    if "MPLCONFIGDIR" not in os.environ:
        monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mpl"))

    assert _landmark_tier("AtBIK1", "RLCK_Reference") < _landmark_tier("AtPBL1", "RLCK_Reference")
    assert _landmark_tier("AtPBS1", "RLCK_Reference") < _landmark_tier("AtCDG1", "RLCK_Reference")

    q_fa = tmp_path / "q.fasta"
    q_tsv = tmp_path / "q.tsv"
    write_fasta(
        {
            "rlk_keep": "M" * 270,
            "rlk_drop": "M" * 120,
            "rlck_keep": "M" * 265,
            "rlck_drop": "M" * 135,
        },
        q_fa,
    )
    with q_tsv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=["seq_id", "receptor_class", "ectodomain_type", "subfamily", "kinase_type"],
            delimiter="\t",
        )
        w.writeheader()
        w.writerow({"seq_id": "rlk_keep", "receptor_class": "RLK", "ectodomain_type": "LRR", "subfamily": "LRR-XII-1", "kinase_type": "non-RD"})
        w.writerow({"seq_id": "rlk_drop", "receptor_class": "RLK", "ectodomain_type": "LRR", "subfamily": "LRR-XII-1", "kinase_type": "Unknown"})
        w.writerow({"seq_id": "rlck_keep", "receptor_class": "RLCK", "ectodomain_type": "None", "subfamily": "RLCK-VIIa-2", "kinase_type": "RD"})
        w.writerow({"seq_id": "rlck_drop", "receptor_class": "RLCK", "ectodomain_type": "None", "subfamily": "RLCK-VIIa-2", "kinase_type": "Unknown"})

    prepare_phylo_inputs(
        queries=[("Oryza sativa", q_fa, q_tsv)],
        out_fasta=tmp_path / "out.fasta",
        out_metadata=tmp_path / "out_meta.tsv",
        include_rlck_landmarks=False,
        min_kinase_len=150,
    )
    dist_tsv = tmp_path / "kinase_length_distribution.tsv"
    assert dist_tsv.exists()
    hist_png = tmp_path / "hist.png"
    hist_pdf = tmp_path / "hist.pdf"
    hist_svg = tmp_path / "hist.svg"
    summary = plot_kinase_length_histogram(
        stats_tsv=dist_tsv,
        min_kinase_len=150,
        out_png=hist_png,
        out_pdf=hist_pdf,
        out_svg=hist_svg,
    )
    assert summary["RLK"] == {"total": 2, "kept": 1, "excluded": 1}
    assert summary["RLCK"] == {"total": 2, "kept": 1, "excluded": 1}
    assert hist_png.stat().st_size > 1000
    assert hist_pdf.stat().st_size > 1000
    assert hist_svg.stat().st_size > 1000


def test_cli_phylo_parser_and_lazy_import() -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "phylo",
            "--query",
            "Arabidopsis thaliana:atha.fa:atha.tsv",
            "--out-dir",
            "out_phylo",
        ]
    )
    assert args.command == "phylo"
    assert args.style == "rectangular"
    assert args.classes == "both"
    assert args.include_rlck is None
    assert args.no_rlck_landmarks is False
    assert args.min_kinase_len == 150

    args2 = parser.parse_args(
        [
            "phylo",
            "--query",
            "Arabidopsis thaliana:atha.fa:atha.tsv",
            "--classes",
            "rlck",
            "--no-rlck-landmarks",
            "--include-rlck",
            "--min-kinase-len",
            "200",
            "--out-dir",
            "out_phylo",
        ]
    )
    assert args2.classes == "rlck"
    assert args2.no_rlck_landmarks is True
    assert args2.include_rlck is True
    assert args2.min_kinase_len == 200

    res = subprocess.run(
        [sys.executable, "-m", "prrscan.cli", "phylo", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0
    assert "--existing-tree" in res.stdout
    assert "--classes" in res.stdout
    assert "--no-rlck-landmarks" in res.stdout
    assert "--include-rlck" in res.stdout
    assert "--min-kinase-len" in res.stdout

    # Ensure importing prrscan.cli alone does not eagerly import matplotlib/Bio/toytree.
    lazy_res = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, prrscan.cli; assert 'matplotlib' not in sys.modules; assert 'Bio' not in sys.modules; assert 'toytree' not in sys.modules",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert lazy_res.returncode == 0


def test_patristic_confidence_consistency_and_expanded_rlck_landmarks(tmp_path: Path) -> None:
    assert classify_patristic_confidence(0.25) == "High"
    assert classify_patristic_confidence(0.85) == "Moderate"
    assert classify_patristic_confidence(1.35) == "Low"
    assert classify_patristic_confidence(1.65) == "Distant"
    assert classify_patristic_confidence(None) == "None"

    assert assess_homolog_consistency("RLK", "RLK", "LRR", "LRR") == "Consistent"
    assert assess_homolog_consistency("RLK", "RLCK", "Other", "None") == "class_mismatch"
    assert assess_homolog_consistency("Soluble_or_Truncated_RLK", "RLK", "Other", "LRR") == "truncated_rlk_to_rlk"
    assert assess_homolog_consistency("RLK", "RLK", "LRR", "LysM") == "ecto_mismatch"
    assert assess_homolog_consistency("RLK", "RLCK", "LRR", "LysM") == "class_mismatch;ecto_mismatch"

    # Bundled landmarks should now have 23 rows, RD updates for AtPBL19/RIPK/PCRK1/CST/PBS1/CARK1,
    # and coverage for RLCK-V/XI/IXa/X/XV/VIIb
    lm_tsv = Path(__file__).resolve().parent.parent / "src/prrscan/data/rlck_landmarks.tsv"
    rows = list(csv.DictReader(lm_tsv.open(encoding="utf-8"), delimiter="\t"))
    by_id = {r["ref_id"]: r for r in rows}
    assert len(rows) == 23
    for rid in ("AtPBL19", "AtRIPK", "AtPCRK1", "AtCST", "AtPBS1", "AtCARK1"):
        assert by_id[rid]["pred_kinase_type"] == "RD", rid
    subfams = {r["ref_subfamily"] for r in rows}
    for sf in ("RLCK-V", "RLCK-XI", "RLCK-IXa", "RLCK-X", "RLCK-XV", "RLCK-VIIb"):
        assert sf in subfams

    # Soluble_or_Truncated_RLK must be kept when classes='both'
    q_fa = tmp_path / "q.fasta"
    q_tsv = tmp_path / "q.tsv"
    write_fasta({"Trunc1": "M" * 260}, q_fa)
    with q_tsv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=["seq_id", "receptor_class", "ectodomain_type", "subfamily", "kinase_type"],
            delimiter="\t",
        )
        w.writeheader()
        w.writerow(
            {
                "seq_id": "Trunc1",
                "receptor_class": "Soluble_or_Truncated_RLK",
                "ectodomain_type": "None",
                "subfamily": "DLSV",
                "kinase_type": "RD",
            }
        )
    _, meta = prepare_phylo_inputs(
        queries=[("Oryza sativa", q_fa, q_tsv)],
        out_fasta=tmp_path / "both.fasta",
        out_metadata=tmp_path / "both_meta.tsv",
        include_rlck_landmarks=False,
        classes="both",
    )
    meta_rows = {r["orig_id"]: r for r in csv.DictReader(meta.open(encoding="utf-8"), delimiter="\t")}
    assert meta_rows["Trunc1"]["receptor_class"] == "Soluble_or_Truncated_RLK"


def test_load_and_root_toytree_high_precision_fasttree_branches(tmp_path: Path) -> None:
    from prrscan.phylo.plot import _load_and_root_toytree

    nwk = (
        "(((TipA:0.123456,TipB:0.234567)0.95:0.345678,TipC:0.456789)0.90:0.567891,"
        "(TipD:0.678912,(TipE:0.789123,TipF:0.891234)0.85:0.912345)0.99:0.112233);\n"
    )
    tree_path = tmp_path / "fasttree_like.nwk"
    tree_path.write_text(nwk, encoding="utf-8")

    tt = _load_and_root_toytree(tree_path)
    assert set(tt.get_tip_labels()) == {"TipA", "TipB", "TipC", "TipD", "TipE", "TipF"}
