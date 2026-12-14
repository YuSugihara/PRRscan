"""Phylogenetic analysis and visualization utilities for PRRscan."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Literal

from prrscan.phylo.plot import plot_kinase_length_histogram, plot_rlk_tree
from prrscan.phylo.runner import (
    clean_tip_id,
    compute_patristic_homologs,
    prepare_phylo_inputs,
    run_alignment,
    run_tree_inference,
)

__all__ = [
    "clean_tip_id",
    "prepare_phylo_inputs",
    "run_alignment",
    "run_tree_inference",
    "compute_patristic_homologs",
    "plot_rlk_tree",
    "plot_kinase_length_histogram",
    "run_phylo_pipeline",
]


def run_phylo_pipeline(
    out_dir: Path,
    queries: list[tuple[str, Path, Path]] | None = None,
    ref_fasta: Path | None = None,
    ref_tsv: Path | None = None,
    ref_csv: Path | None = None,
    existing_tree: Path | None = None,
    existing_metadata: Path | None = None,
    style: str = "rectangular",
    threads: int = 0,
    famsa_bin: str = "famsa",
    tree_bin: str = "VeryFastTree",
    skip_plot: bool = False,
    classes: Literal["both", "rlk", "rlck"] = "both",
    include_rlck: bool | None = None,
    include_rlck_landmarks: bool = True,
    min_kinase_len: int = 150,
    progress: bool = False,
) -> dict[str, Any]:
    """Run end-to-end RLK/RLCK kinase phylogeny construction, patristic lookup, and plotting."""
    def _log(msg: str) -> None:
        if progress:
            print(msg, flush=True)

    if style != "rectangular":
        raise ValueError(f"Unsupported style {style!r}; only 'rectangular' is supported.")

    if (existing_tree is None) != (existing_metadata is None):
        raise ValueError("--existing-tree and --existing-metadata must be provided together.")

    out_dir.mkdir(parents=True, exist_ok=True)
    if existing_tree is not None and existing_metadata is not None:
        tree_path = existing_tree
        meta_path = existing_metadata
        aln_path: Path | None = None
        _log("[Phylo] Using existing tree; computing patristic homologs & plotting...")
    else:
        query_list = list(queries or [])
        if not query_list and ref_fasta is None:
            raise ValueError("Provide at least one --query or --existing-tree/--existing-metadata.")
        _log("[Phylo 1/4] Preparing kinase FASTA & metadata...")
        t1 = time.perf_counter()
        fasta_path, meta_path = prepare_phylo_inputs(
            queries=query_list,
            out_fasta=out_dir / "combined_rlk_kinase.fasta",
            out_metadata=out_dir / "combined_rlk_metadata.tsv",
            ref_fasta=ref_fasta,
            ref_tsv=ref_tsv,
            ref_csv=ref_csv,
            classes=classes,
            include_rlck=include_rlck,
            include_rlck_landmarks=include_rlck_landmarks,
            min_kinase_len=min_kinase_len,
        )
        n_seqs = sum(1 for line in fasta_path.read_text(encoding="utf-8").splitlines() if line.startswith(">"))
        _log(f"  -> {n_seqs:,} sequences ready ({time.perf_counter() - t1:.1f}s)")

        _log("[Phylo 2/4] Running FAMSA alignment...")
        t2 = time.perf_counter()
        aln_path = run_alignment(
            fasta_path,
            out_dir / "combined_rlk_kinase.aln.fasta",
            threads=threads,
            famsa_bin=famsa_bin,
        )
        _log(f"  -> done ({time.perf_counter() - t2:.1f}s)")

        _log(f"[Phylo 3/4] Running tree inference ({Path(tree_bin).name})...")
        t3 = time.perf_counter()
        tree_path = run_tree_inference(
            aln_path,
            out_dir / "combined_rlk_kinase.nwk",
            threads=threads,
            tree_bin=tree_bin,
        )
        _log(f"  -> done ({time.perf_counter() - t3:.1f}s)")
        _log("[Phylo 4/4] Computing patristic homologs & plotting...")

    t4 = time.perf_counter()
    homologs_tsv = out_dir / "patristic_homologs.tsv"
    homolog_rows = compute_patristic_homologs(tree_path, meta_path, homologs_tsv)

    plot_stats: dict[str, dict[str, int]] = {}
    length_hist_path: Path | None = None
    if not skip_plot:
        plot_stats[style] = plot_rlk_tree(
            tree_path=tree_path,
            meta_path=meta_path,
            out_png=out_dir / f"rlk_tree_{style}.png",
            out_pdf=out_dir / f"rlk_tree_{style}.pdf",
            out_itol_dir=out_dir / "itol",
            out_svg=out_dir / f"rlk_tree_{style}.svg",
            style=style,
        )
        len_tsv = out_dir / "kinase_length_distribution.tsv"
        if len_tsv.exists():
            length_hist_path = out_dir / "kinase_length_distribution.png"
            plot_kinase_length_histogram(
                stats_tsv=len_tsv,
                min_kinase_len=min_kinase_len,
                out_png=length_hist_path,
                out_pdf=out_dir / "kinase_length_distribution.pdf",
                out_svg=out_dir / "kinase_length_distribution.svg",
            )
    _log(f"  -> done ({len(homolog_rows):,} query rows, {time.perf_counter() - t4:.1f}s)")

    return {
        "tree": tree_path,
        "metadata": meta_path,
        "alignment": aln_path,
        "homologs_tsv": homologs_tsv,
        "n_homolog_rows": len(homolog_rows),
        "plots": plot_stats,
        "length_histogram": length_hist_path,
    }
