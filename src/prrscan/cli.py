"""Command-line interface for PRRscan."""

from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path

from prrscan import __version__
from prrscan.io import read_fasta, write_json, write_tsv
from prrscan.pipeline import run_pipeline
from prrscan.report import (
    PRR_RECEPTOR_CLASSES,
    format_summary_text,
    write_domains_table,
    write_excluded_hits_table,
    write_prr_report_table,
    write_receptor_fastas,
    write_run_log,
    write_summary_markdown,
    write_summary_table,
)
from prrscan.topology.external import write_topology_3line


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="prrscan",
        description="Extract and classify plant cell-surface receptors (PRR / RLK / RLP) from proteome FASTA.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    subparsers = parser.add_subparsers(dest="command")
    scan_p = subparsers.add_parser("scan", help="Scan a proteome FASTA file")
    scan_p.add_argument("fasta", type=Path, help="Input protein FASTA file")
    scan_p.add_argument(
        "--pfam-hmm",
        type=Path,
        default=Path("data/hmms/pfam_prr_subset.hmm"),
        help="Path to Pfam-A receptor/kinase HMM file",
    )
    scan_p.add_argument(
        "--itak-hmm",
        type=Path,
        default=None,
        help="Optional path to iTAK Plant_Pkinase_fam.hmm file",
    )
    scan_p.add_argument(
        "--mode",
        choices=["all", "rlk", "rlp"],
        default="all",
        help="Candidate routing mode before topology prediction (default: all)",
    )
    scan_p.add_argument(
        "--topology-backend",
        choices=["tmbed", "external", "none"],
        default="tmbed",
        help="Membrane topology backend (default: tmbed)",
    )
    scan_p.add_argument(
        "--topology-file",
        type=Path,
        default=None,
        help="Pre-computed topology file when --topology-backend=external",
    )
    scan_p.add_argument(
        "--topology-format",
        choices=["3line", "tmbed", "deeptmhmm2", "phobius"],
        default="3line",
        help="Format of --topology-file (default: 3line)",
    )
    scan_p.add_argument("--use-gpu", action="store_true", help="Enable GPU for TMbed if available")
    scan_p.add_argument(
        "--model-dir",
        type=Path,
        default=None,
        help="Optional local directory containing ProtT5 weights for TMbed",
    )
    scan_p.add_argument(
        "--no-prefilter",
        action="store_true",
        help="Run topology backend on all sequences instead of HMM-hit candidates only",
    )
    scan_p.add_argument(
        "--fast-topology",
        action="store_true",
        help=(
            "Skip topology prediction for class-invariant canonical RLKs and RLCKs "
            "(~3-4x faster with identical receptor_class, ectodomain_type, subfamily, "
            "and kinase_type; requires --itak-hmm and default prefiltering)"
        ),
    )
    scan_p.add_argument("--cpus", type=int, default=0, help="Worker threads for pyhmmer")
    scan_p.add_argument("--out-tsv", type=Path, required=True, help="Output TSV path")
    scan_p.add_argument("--out-json", type=Path, default=None, help="Optional output JSON path")
    scan_p.add_argument(
        "--species",
        type=str,
        default=None,
        help="Optional species label recorded in automatic summary and PRR report tables",
    )
    scan_p.add_argument(
        "--out-summary-tsv",
        type=Path,
        default=None,
        help="Output TSV path for all-PRR counts summary (default: <out-tsv stem>_summary.tsv)",
    )
    scan_p.add_argument(
        "--out-summary-md",
        type=Path,
        default=None,
        help="Output Markdown path for human-readable PRR summary (default: <out-tsv stem>_summary.md)",
    )
    scan_p.add_argument(
        "--out-prr-report",
        type=Path,
        default=None,
        help="Output TSV path for unified PRR-only per-gene report (default: <out-tsv stem>_prr_report.tsv)",
    )
    scan_p.add_argument(
        "--out-domains-tsv",
        type=Path,
        default=None,
        help="Output TSV path for per-domain/topology/motif table (default: <out-tsv stem>_domains.tsv)",
    )
    scan_p.add_argument(
        "--out-excluded-tsv",
        type=Path,
        default=None,
        help="Output TSV path for domain-hit-positive Other proteins (default: <out-tsv stem>_excluded.tsv)",
    )
    scan_p.add_argument(
        "--include-other",
        action="store_true",
        help="Include background 'Other' proteins in --out-tsv (by default --out-tsv writes identified PRRs only)",
    )
    scan_p.add_argument(
        "--no-summary",
        action="store_true",
        help="Disable automatic writing of _summary, _prr_report, _domains, _excluded, and _run_info files",
    )
    scan_p.add_argument(
        "--out-prr-fasta",
        type=Path,
        default=None,
        help="FASTA output of full-length identified PRR sequences (default: <out-tsv stem>_prr.fasta)",
    )
    scan_p.add_argument(
        "--out-kinase-fasta",
        type=Path,
        default=None,
        help="FASTA output of extracted kinase domains (default: <out-tsv stem>_kinase.fasta)",
    )
    scan_p.add_argument(
        "--out-ecto-fasta",
        type=Path,
        default=None,
        help="FASTA output of extracted ectodomains (default: <out-tsv stem>_ectodomain.fasta)",
    )
    scan_p.add_argument(
        "--no-fasta",
        action="store_true",
        help="Disable automatic writing of _prr.fasta, _kinase.fasta, and _ectodomain.fasta",
    )
    scan_p.add_argument(
        "--out-topology-3line",
        type=Path,
        default=None,
        help="Output path for 3-line topology cache (default: <out-tsv stem>_topology.3line.gz when topology runs)",
    )
    scan_p.add_argument(
        "--no-topology-cache",
        action="store_true",
        help="Disable automatic writing of <stem>_topology.3line.gz",
    )

    phylo_p = subparsers.add_parser(
        "phylo",
        help="Build or plot an RLK kinase phylogeny and compute patristic homologs",
    )
    phylo_p.add_argument(
        "--query",
        action="append",
        default=[],
        metavar="SPECIES:FASTA:TSV",
        help='Repeatable query specification "Species Name:kinase.fasta:prrscan.tsv"',
    )
    phylo_p.add_argument("--ref-fasta", type=Path, default=None, help="Optional RefPlantPRR reference kinase FASTA")
    phylo_p.add_argument("--ref-tsv", type=Path, default=None, help="Optional RefPlantPRR benchmark metadata TSV")
    phylo_p.add_argument("--ref-csv", type=Path, default=None, help="Optional RefPlantPRR CSV table with Dataset_Scope")
    phylo_p.add_argument("--existing-tree", type=Path, default=None, help="Skip MSA/ML and use an existing Newick tree")
    phylo_p.add_argument("--existing-metadata", type=Path, default=None, help="Metadata TSV matching --existing-tree")
    phylo_p.add_argument("--out-dir", type=Path, required=True, help="Output directory for tree, homologs, and plots")
    phylo_p.add_argument(
        "--style",
        choices=["rectangular"],
        default="rectangular",
        help="Tree plot style (default: rectangular)",
    )
    phylo_p.add_argument("--threads", type=int, default=0, help="Worker threads for FAMSA / VeryFastTree")
    phylo_p.add_argument("--famsa-bin", default="famsa", help="Path or name of FAMSA binary (default: famsa)")
    phylo_p.add_argument("--tree-bin", default="VeryFastTree", help="Path or name of VeryFastTree/FastTree binary")
    phylo_p.add_argument(
        "--classes",
        choices=["both", "rlk", "rlck"],
        default="both",
        help="Receptor kinase classes to include: both (RLK + RLCK, default), rlk, or rlck",
    )
    phylo_p.add_argument(
        "--include-rlck",
        action="store_true",
        default=None,
        help="Legacy alias ensuring RLCKs are included alongside RLKs (default with --classes both)",
    )
    phylo_p.add_argument(
        "--no-rlck-landmarks",
        action="store_true",
        help="Do not automatically add bundled conserved RLCK landmarks (BIK1, PBS1, BSK1, etc.)",
    )
    phylo_p.add_argument(
        "--min-kinase-len",
        type=int,
        default=150,
        help="Minimum query kinase domain length in aa (default: 150; 0 to disable)",
    )
    phylo_p.add_argument("--skip-plot", action="store_true", help="Compute tree and patristic homologs without plotting")
    return parser


def _parse_query_spec(spec: str, parser: argparse.ArgumentParser) -> tuple[str, Path, Path]:
    parts = spec.rsplit(":", 2)
    if len(parts) != 3 or not parts[0].strip() or not parts[1].strip() or not parts[2].strip():
        parser.error(f"Invalid --query {spec!r}; expected 'Species Name:kinase.fasta:prrscan.tsv'")
    return parts[0].strip(), Path(parts[1].strip()), Path(parts[2].strip())


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    raw_argv = list(argv) if argv is not None else list(sys.argv[1:])
    cmd_str = shlex.join(["prrscan", *raw_argv])
    args = parser.parse_args(raw_argv)
    if args.command is None:
        parser.print_help()
        return 0

    if args.command == "scan":
        seqs = read_fasta(args.fasta)
        topo_backend: str | None = (
            None if args.topology_backend == "none" else args.topology_backend
        )
        topo_kwargs: dict[str, object] = {}
        if topo_backend == "tmbed":
            topo_kwargs["use_gpu"] = args.use_gpu
            if args.model_dir is not None:
                topo_kwargs["model_dir"] = args.model_dir
        elif topo_backend == "external":
            if args.topology_file is None:
                parser.error("--topology-file is required when --topology-backend=external")
            topo_kwargs["path"] = args.topology_file
            topo_kwargs["fmt"] = args.topology_format

        evidences, results = run_pipeline(
            sequences=seqs,
            pfam_hmm_path=args.pfam_hmm,
            itak_hmm_path=args.itak_hmm,
            topology_backend=topo_backend,
            topology_kwargs=topo_kwargs,
            prefilter_hmm=not args.no_prefilter,
            fast_topology=args.fast_topology,
            mode=args.mode,
            cpus=args.cpus,
            progress=True,
        )
        tsv_results = (
            results
            if args.include_other
            else [r for r in results if r.receptor_class in PRR_RECEPTOR_CLASSES]
        )
        write_tsv(tsv_results, args.out_tsv)
        if args.out_json is not None:
            write_json(results, args.out_json)

        prr_fasta_path: Path | None = None
        kin_fasta_path: Path | None = None
        ecto_fasta_path: Path | None = None
        fasta_counts: dict[str, int] = {}
        if not args.no_fasta:
            prr_fasta_path = args.out_prr_fasta or args.out_tsv.with_name(
                f"{args.out_tsv.stem}_prr.fasta"
            )
            kin_fasta_path = args.out_kinase_fasta or args.out_tsv.with_name(
                f"{args.out_tsv.stem}_kinase.fasta"
            )
            ecto_fasta_path = args.out_ecto_fasta or args.out_tsv.with_name(
                f"{args.out_tsv.stem}_ectodomain.fasta"
            )
            fasta_counts = write_receptor_fastas(
                evidences,
                results,
                prr_fasta_path=prr_fasta_path,
                kinase_fasta_path=kin_fasta_path,
                ecto_fasta_path=ecto_fasta_path,
            )

        if not args.no_summary:
            summary_path = args.out_summary_tsv or args.out_tsv.with_name(
                f"{args.out_tsv.stem}_summary.tsv"
            )
            summary_md_path = args.out_summary_md or args.out_tsv.with_name(
                f"{args.out_tsv.stem}_summary.md"
            )
            report_path = args.out_prr_report or args.out_tsv.with_name(
                f"{args.out_tsv.stem}_prr_report.tsv"
            )
            domains_path = args.out_domains_tsv or args.out_tsv.with_name(
                f"{args.out_tsv.stem}_domains.tsv"
            )
            excluded_path = args.out_excluded_tsv or args.out_tsv.with_name(
                f"{args.out_tsv.stem}_excluded.tsv"
            )
            run_info_path = args.out_tsv.with_name(f"{args.out_tsv.stem}_run_info.json")
            write_summary_table(results, summary_path, evidences=evidences, species=args.species)
            write_summary_markdown(
                results, summary_md_path, species=args.species, command=cmd_str
            )
            n_prr_rows = write_prr_report_table(
                evidences, results, report_path, species=args.species
            )
            n_domain_rows = write_domains_table(
                evidences,
                results,
                domains_path,
                species=args.species,
                include_other=args.include_other,
            )
            n_excluded_rows = write_excluded_hits_table(
                evidences, results, excluded_path, species=args.species
            )
            topo_cache_path: Path | None = None
            n_topo_cached = 0
            if (
                not args.no_topology_cache
                and topo_backend is not None
                and any(ev.topology and ev.topology.raw_topology for ev in evidences)
            ):
                topo_cache_path = args.out_topology_3line or args.out_tsv.with_name(
                    f"{args.out_tsv.stem}_topology.3line.gz"
                )
                n_topo_cached = write_topology_3line(evidences, topo_cache_path)
            class_counts = {
                cls: sum(1 for r in results if r.receptor_class == cls)
                for cls in (*PRR_RECEPTOR_CLASSES, "Other")
            }
            write_run_log(
                run_info_path,
                command_name="scan",
                argv=raw_argv,
                version=__version__,
                extra={
                    "species": args.species or "",
                    "mode": args.mode,
                    "topology_backend": topo_backend or "none",
                    "fast_topology": bool(args.fast_topology),
                    "topology_skipped_fast_mode": sum(
                        1 for r in results if r.topology_summary == "skipped_fast_topology"
                    ),
                    "include_other": bool(args.include_other),
                    "total_proteome": len(results),
                    "excluded_with_domain_hits": n_excluded_rows,
                    "domain_feature_rows": n_domain_rows,
                    "topology_cached_records": n_topo_cached,
                    "fasta_counts": fasta_counts,
                    "class_counts": class_counts,
                    "outputs": {
                        "out_tsv": str(args.out_tsv),
                        "out_summary_tsv": str(summary_path),
                        "out_summary_md": str(summary_md_path),
                        "out_prr_report": str(report_path),
                        "out_domains_tsv": str(domains_path),
                        "out_excluded_tsv": str(excluded_path),
                        **(
                            {"out_topology_3line": str(topo_cache_path)}
                            if topo_cache_path is not None
                            else {}
                        ),
                        **(
                            {"out_json": str(args.out_json)}
                            if args.out_json is not None
                            else {}
                        ),
                        **(
                            {
                                "out_prr_fasta": str(prr_fasta_path),
                                "out_kinase_fasta": str(kin_fasta_path),
                                "out_ecto_fasta": str(ecto_fasta_path),
                            }
                            if not args.no_fasta
                            else {}
                        ),
                    },
                },
            )
            print(format_summary_text(results, species=args.species))
            if topo_cache_path is not None:
                print(f"Topology 3-line cache ({n_topo_cached} seqs) -> {topo_cache_path}")
            print(f"Summary table -> {summary_path}")
            print(f"Summary report -> {summary_md_path}")
            print(f"Unified PRR report ({n_prr_rows} receptors) -> {report_path}")
            print(f"Domain/motif table ({n_domain_rows} features) -> {domains_path}")
            print(f"Excluded domain-hit table ({n_excluded_rows} proteins) -> {excluded_path}")
            if not args.no_fasta:
                print(
                    f"FASTA exports (prr={fasta_counts.get('prr_fasta', 0)}, "
                    f"kinase={fasta_counts.get('kinase_fasta', 0)}, "
                    f"ectodomain={fasta_counts.get('ecto_fasta', 0)}) -> {prr_fasta_path.parent}"
                )
            print(f"Run log -> {run_info_path}")

        return 0

    if args.command == "phylo":
        if (args.existing_tree is None) != (args.existing_metadata is None):
            parser.error("--existing-tree and --existing-metadata must be provided together")
        queries = [_parse_query_spec(spec, parser) for spec in args.query]
        if args.existing_tree is None and not queries and args.ref_fasta is None:
            parser.error("Provide at least one --query (or --ref-fasta), or --existing-tree + --existing-metadata")

        from prrscan.phylo import run_phylo_pipeline

        summary = run_phylo_pipeline(
            out_dir=args.out_dir,
            queries=queries,
            ref_fasta=args.ref_fasta,
            ref_tsv=args.ref_tsv,
            ref_csv=args.ref_csv,
            existing_tree=args.existing_tree,
            existing_metadata=args.existing_metadata,
            style=args.style,
            threads=args.threads,
            famsa_bin=args.famsa_bin,
            tree_bin=args.tree_bin,
            skip_plot=args.skip_plot,
            classes=args.classes,
            include_rlck=args.include_rlck,
            include_rlck_landmarks=not args.no_rlck_landmarks,
            min_kinase_len=args.min_kinase_len,
            progress=True,
        )
        phylo_run_info = args.out_dir / "prrscan_phylo_run_info.json"
        write_run_log(
            phylo_run_info,
            command_name="phylo",
            argv=raw_argv,
            version=__version__,
            extra={"summary": summary},
        )
        print(
            f"PRRscan phylo complete -> {args.out_dir} "
            f"(homolog_rows={summary['n_homolog_rows']}, styles={list(summary['plots'].keys())})"
        )
        print(f"Run log -> {phylo_run_info}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
