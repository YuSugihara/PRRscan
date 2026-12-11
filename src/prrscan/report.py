"""Summary and unified per-gene PRR report table generation for PRRscan outputs."""

from __future__ import annotations

import csv
import json
import os
import platform
import shlex
import sys
from collections import Counter
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

from prrscan.hmm.registry import parse_itak_subfamily
from prrscan.io import write_fasta
from prrscan.models import ClassificationResult, ProteinEvidence

PRR_RECEPTOR_CLASSES: tuple[str, ...] = (
    "RLK",
    "RLCK",
    "Soluble_or_Truncated_RLK",
    "RLP",
    "GPI-PRR",
    "Secreted_Ectodomain",
)
KINASE_RECEPTOR_CLASSES: frozenset[str] = frozenset(
    {"RLK", "RLCK", "Soluble_or_Truncated_RLK"}
)
NON_KINASE_PRR_CLASSES: frozenset[str] = frozenset({"RLP", "GPI-PRR"})
_CLASS_RANK: dict[str, int] = {
    cls: idx for idx, cls in enumerate((*PRR_RECEPTOR_CLASSES, "Other"))
}
_KINASE_TYPE_ORDER: tuple[str, ...] = ("RD", "non-RD", "Pseudokinase", "Unknown", "None")
_QC_OTHER_FLAGS: frozenset[str] = frozenset(
    {
        "truncated_kinase_fragment",
        "weak_lysm_filtered",
        "egf_only_without_wak_domain",
        "exclusion_domain_detected",
    }
)


def _pct(count: int, denom: int) -> str:
    if denom <= 0:
        return "0.00"
    return f"{(100.0 * count / denom):.2f}"


def _make_summary_row(
    species: str | None,
    section: str,
    receptor_class: str,
    category: str,
    count: int,
    class_denom: int,
    proteome_denom: int,
) -> dict[str, str]:
    row: dict[str, str] = {}
    if species:
        row["species"] = species
    row.update(
        {
            "section": section,
            "receptor_class": receptor_class,
            "category": category,
            "count": str(count),
            "pct_of_class": _pct(count, class_denom),
            "pct_of_proteome": _pct(count, proteome_denom),
        }
    )
    return row


def build_summary_rows(
    results: Sequence[ClassificationResult],
    evidences: Sequence[ProteinEvidence] | None = None,
    species: str | None = None,
) -> list[dict[str, str]]:
    """Build a tidy multi-section summary table covering RLK, RLCK, RLP, GPI-PRR, and Secreted PRRs."""
    del evidences  # reserved for optional future length/domain quantiles
    total_proteome = len(results)
    class_counts: Counter[str] = Counter(r.receptor_class for r in results)

    rows: list[dict[str, str]] = []

    # 1. Class summary + high-level rollups
    for cls in PRR_RECEPTOR_CLASSES:
        cnt = class_counts.get(cls, 0)
        rows.append(
            _make_summary_row(
                species, "class_summary", cls, "class_total", cnt, cnt or total_proteome, total_proteome
            )
        )

    tot_kin = sum(class_counts.get(c, 0) for c in KINASE_RECEPTOR_CLASSES)
    tot_nonkin = sum(class_counts.get(c, 0) for c in NON_KINASE_PRR_CLASSES)
    tot_all_prr = sum(class_counts.get(c, 0) for c in PRR_RECEPTOR_CLASSES)
    other_cnt = class_counts.get("Other", 0)
    for label, cnt in (
        ("Total_Kinase_Receptors", tot_kin),
        ("Total_NonKinase_PRRs", tot_nonkin),
        ("Total_All_PRRs", tot_all_prr),
        ("Other", other_cnt),
        ("Total_Proteome", total_proteome),
    ):
        rows.append(
            _make_summary_row(
                species, "class_summary", label, "rollup", cnt, total_proteome, total_proteome
            )
        )

    # 2. Breakdown within each PRR class by ectodomain, kinase_type, subfamily, and flags
    by_cls_ecto: dict[str, Counter[str]] = {c: Counter() for c in PRR_RECEPTOR_CLASSES}
    by_cls_ktype: dict[str, Counter[str]] = {c: Counter() for c in PRR_RECEPTOR_CLASSES}
    by_cls_subfam: dict[str, Counter[str]] = {c: Counter() for c in PRR_RECEPTOR_CLASSES}
    flag_counts: Counter[tuple[str, str]] = Counter()

    for res in results:
        cls = res.receptor_class
        if cls in by_cls_ecto:
            by_cls_ecto[cls][res.ectodomain_type] += 1
            by_cls_ktype[cls][res.kinase_type] += 1
            by_cls_subfam[cls][res.subfamily] += 1
            for flag in res.evidence_flags:
                flag_counts[(cls, flag)] += 1
        elif cls == "Other":
            for flag in res.evidence_flags:
                if flag in _QC_OTHER_FLAGS:
                    flag_counts[(cls, flag)] += 1

    for cls in PRR_RECEPTOR_CLASSES:
        c_tot = class_counts.get(cls, 0)
        if c_tot == 0:
            continue
        for ecto, cnt in sorted(by_cls_ecto[cls].items(), key=lambda x: (-x[1], x[0])):
            rows.append(
                _make_summary_row(
                    species, "class_by_ectodomain", cls, ecto, cnt, c_tot, total_proteome
                )
            )

    for cls in ("RLK", "RLCK", "Soluble_or_Truncated_RLK"):
        c_tot = class_counts.get(cls, 0)
        if c_tot == 0:
            continue
        kt_ctr = by_cls_ktype[cls]
        ordered_kts = [k for k in _KINASE_TYPE_ORDER if kt_ctr.get(k, 0) > 0]
        ordered_kts.extend(sorted(k for k in kt_ctr if k not in _KINASE_TYPE_ORDER and kt_ctr[k] > 0))
        for ktype in ordered_kts:
            rows.append(
                _make_summary_row(
                    species, "class_by_kinase_type", cls, ktype, kt_ctr[ktype], c_tot, total_proteome
                )
            )

    for cls in PRR_RECEPTOR_CLASSES:
        c_tot = class_counts.get(cls, 0)
        if c_tot == 0:
            continue
        for subfam, cnt in sorted(by_cls_subfam[cls].items(), key=lambda x: (-x[1], x[0])):
            rows.append(
                _make_summary_row(
                    species, "class_by_subfamily", cls, subfam, cnt, c_tot, total_proteome
                )
            )

    for (cls, flag), cnt in sorted(
        flag_counts.items(),
        key=lambda item: (_CLASS_RANK.get(item[0][0], 99), -item[1], item[0][1]),
    ):
        c_tot = class_counts.get(cls, 0)
        rows.append(
            _make_summary_row(
                species, "evidence_flags", cls, flag, cnt, c_tot, total_proteome
            )
        )

    return rows


def write_summary_table(
    results: Sequence[ClassificationResult],
    path: Path | str,
    evidences: Sequence[ProteinEvidence] | None = None,
    species: str | None = None,
) -> list[dict[str, str]]:
    """Write the PRRscan proteome summary TSV table and return the serialized rows."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = build_summary_rows(results, evidences=evidences, species=species)
    fieldnames = (["species"] if species else []) + [
        "section",
        "receptor_class",
        "category",
        "count",
        "pct_of_class",
        "pct_of_proteome",
    ]
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    return rows


_PRR_REPORT_BASE_FIELDS: tuple[str, ...] = (
    "seq_id",
    "length",
    "receptor_class",
    "ectodomain_type",
    "subfamily",
    "kinase_type",
    "kinase_details",
    "kinase_len",
    "has_sp",
    "tm_count",
    "gpi_predicted",
    "gpi_omega_site",
    "cytoplasmic_tail_len",
    "architecture",
    "topology_summary",
    "rule_matched",
    "evidence_flags",
    "pfam_domains",
    "top_itak_hit",
)

_ECTO_FASTA_CLASSES: frozenset[str] = frozenset(
    {"RLK", "RLP", "GPI-PRR", "Secreted_Ectodomain"}
)


def _build_prr_report_row(
    ev: ProteinEvidence | None,
    res: ClassificationResult,
    species: str | None = None,
) -> dict[str, str]:
    integ = ev.integrated if ev else None
    topo = ev.topology if ev else None
    gpi = topo.gpi_anchor if topo else None
    gpi_pred = bool(gpi and gpi.predicted)
    kseq = integ.kinase_seq if integ else None

    pfam_str = ""
    top_itak = ""
    if ev:
        pfam_str = ";".join(
            f"{d.hmm_name}({d.hmm_accession}:{d.env_from}-{d.env_to},{d.evalue:.1e})"
            for d in ev.domains
            if d.source_db == "pfam"
        )
        itak_list = sorted(
            (d for d in ev.domains if d.source_db == "itak"),
            key=lambda d: -d.bitscore,
        )
        if itak_list:
            _, clean_sub = parse_itak_subfamily(itak_list[0].hmm_name)
            top_itak = f"{clean_sub}({itak_list[0].bitscore:.1f})"

    row: dict[str, str] = {}
    if species:
        row["species"] = species
    topo_skipped = res.topology_summary == "skipped_fast_topology"
    row.update(
        {
            "seq_id": res.seq_id,
            "length": str(ev.length) if ev else "",
            "receptor_class": res.receptor_class,
            "ectodomain_type": res.ectodomain_type,
            "subfamily": res.subfamily,
            "kinase_type": res.kinase_type,
            "kinase_details": ev.kinase_motif.details if ev else "",
            "kinase_len": str(len(kseq)) if kseq else "",
            "has_sp": "NA" if topo_skipped else str(bool(topo and topo.has_sp)),
            "tm_count": "NA" if topo_skipped else str(topo.tm_count if topo else 0),
            "gpi_predicted": str(gpi_pred),
            "gpi_omega_site": (
                str(gpi.omega_site) if (gpi_pred and gpi and gpi.omega_site is not None) else ""
            ),
            "cytoplasmic_tail_len": (
                str(integ.cytoplasmic_tail_length)
                if (integ and integ.cytoplasmic_tail_length is not None)
                else ""
            ),
            "architecture": integ.architecture if integ else "",
            "topology_summary": res.topology_summary,
            "rule_matched": res.rule_matched,
            "evidence_flags": ";".join(res.evidence_flags),
            "pfam_domains": pfam_str,
            "top_itak_hit": top_itak,
        }
    )
    return row


def write_prr_report_table(
    evidences: Sequence[ProteinEvidence],
    results: Sequence[ClassificationResult],
    path: Path | str,
    species: str | None = None,
    include_other: bool = False,
) -> int:
    """Write a unified per-gene PRR report TSV across RLK, RLCK, TruncRLK, RLP, GPI-PRR, and Secreted PRRs."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ev_by_id = {ev.seq_id: ev for ev in evidences}
    fieldnames = (["species"] if species else []) + list(_PRR_REPORT_BASE_FIELDS)

    report_rows: list[dict[str, str]] = []
    for res in results:
        if not include_other and res.receptor_class not in PRR_RECEPTOR_CLASSES:
            continue
        report_rows.append(_build_prr_report_row(ev_by_id.get(res.seq_id), res, species=species))

    report_rows.sort(
        key=lambda r: (
            _CLASS_RANK.get(r["receptor_class"], 99),
            r["ectodomain_type"],
            r["subfamily"],
            r["seq_id"],
        )
    )
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(report_rows)
    return len(report_rows)


def write_excluded_hits_table(
    evidences: Sequence[ProteinEvidence],
    results: Sequence[ClassificationResult],
    path: Path | str,
    species: str | None = None,
) -> int:
    """Write domain-hit-positive ``Other`` proteins that were excluded during PRR classification."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ev_by_id = {ev.seq_id: ev for ev in evidences}
    fieldnames = (["species"] if species else []) + list(_PRR_REPORT_BASE_FIELDS)

    excluded_rows: list[dict[str, str]] = []
    for res in results:
        if res.receptor_class != "Other":
            continue
        ev = ev_by_id.get(res.seq_id)
        if ev is None or not ev.domains:
            continue
        excluded_rows.append(_build_prr_report_row(ev, res, species=species))

    excluded_rows.sort(
        key=lambda r: (r["ectodomain_type"], r["top_itak_hit"] or r["pfam_domains"], r["seq_id"])
    )
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(excluded_rows)
    return len(excluded_rows)


def write_domains_table(
    evidences: Sequence[ProteinEvidence],
    results: Sequence[ClassificationResult],
    path: Path | str,
    species: str | None = None,
    include_other: bool = False,
) -> int:
    """Write per-domain/topology/motif rows (NLRtracker Domains.tsv style) with coordinates and sequences."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ev_by_id = {ev.seq_id: ev for ev in evidences}
    fieldnames = (["species"] if species else []) + [
        "seq_id",
        "receptor_class",
        "ectodomain_type",
        "subfamily",
        "feature_type",
        "domain_name",
        "accession",
        "category",
        "start",
        "end",
        "evalue",
        "bitscore",
        "sequence",
    ]

    def _slice(seq: str, start_1based: int, end_1based: int) -> str:
        if not seq or start_1based <= 0 or end_1based < start_1based:
            return ""
        return seq[start_1based - 1 : end_1based]

    def _make_row(
        res: ClassificationResult,
        feature_type: str,
        domain_name: str,
        accession: str,
        category: str,
        start: int,
        end: int,
        evalue: str,
        bitscore: str,
        sequence: str,
    ) -> tuple[tuple[int, str, str, str, int, int, str], dict[str, str]]:
        row: dict[str, str] = {}
        if species:
            row["species"] = species
        row.update(
            {
                "seq_id": res.seq_id,
                "receptor_class": res.receptor_class,
                "ectodomain_type": res.ectodomain_type,
                "subfamily": res.subfamily,
                "feature_type": feature_type,
                "domain_name": domain_name,
                "accession": accession,
                "category": category,
                "start": str(start),
                "end": str(end),
                "evalue": evalue,
                "bitscore": bitscore,
                "sequence": sequence,
            }
        )
        sort_key = (
            _CLASS_RANK.get(res.receptor_class, 99),
            res.ectodomain_type,
            res.subfamily,
            res.seq_id,
            start,
            end,
            feature_type,
        )
        return sort_key, row

    entries: list[tuple[tuple[int, str, str, str, int, int, str], dict[str, str]]] = []
    for res in results:
        if not include_other and res.receptor_class not in PRR_RECEPTOR_CLASSES:
            continue
        ev = ev_by_id.get(res.seq_id)
        if ev is None:
            continue
        seq = ev.sequence
        topo = None if res.topology_summary == "skipped_fast_topology" else ev.topology
        if topo is not None:
            if topo.signal_peptide is not None:
                sp = topo.signal_peptide
                entries.append(
                    _make_row(
                        res,
                        "SP",
                        "SignalPeptide",
                        topo.backend,
                        "Topology",
                        sp.start,
                        sp.end,
                        "",
                        "",
                        _slice(seq, sp.start, sp.end),
                    )
                )
            for idx, tm in enumerate(topo.tm_helices, start=1):
                entries.append(
                    _make_row(
                        res,
                        "TM",
                        f"TM{idx}",
                        topo.backend,
                        "Topology",
                        tm.start,
                        tm.end,
                        "",
                        "",
                        _slice(seq, tm.start, tm.end),
                    )
                )
            if topo.gpi_anchor and topo.gpi_anchor.predicted:
                gpi = topo.gpi_anchor
                g_start = gpi.omega_site if gpi.omega_site is not None else max(1, ev.length - 20)
                g_end = ev.length
                entries.append(
                    _make_row(
                        res,
                        "GPI",
                        "GPI_anchor",
                        gpi.backend or "heuristic",
                        "Topology",
                        g_start,
                        g_end,
                        "",
                        "",
                        _slice(seq, g_start, g_end),
                    )
                )

        for d in ev.domains:
            if d.source_db == "pfam":
                ftype = d.category if d.category in ("Kinase", "Exclusion") else "Ectodomain"
                entries.append(
                    _make_row(
                        res,
                        ftype,
                        d.hmm_name,
                        d.hmm_accession,
                        d.category,
                        d.env_from,
                        d.env_to,
                        f"{d.evalue:.1e}",
                        f"{d.bitscore:.1f}",
                        _slice(seq, d.env_from, d.env_to),
                    )
                )

        itak_hits = [d for d in ev.domains if d.source_db == "itak"]
        if itak_hits:
            best_itak = max(itak_hits, key=lambda d: d.bitscore)
            _, clean_sub = parse_itak_subfamily(best_itak.hmm_name)
            entries.append(
                _make_row(
                    res,
                    "iTAK",
                    clean_sub,
                    best_itak.hmm_name,
                    best_itak.category,
                    best_itak.env_from,
                    best_itak.env_to,
                    f"{best_itak.evalue:.1e}",
                    f"{best_itak.bitscore:.1f}",
                    _slice(seq, best_itak.env_from, best_itak.env_to),
                )
            )

        km = ev.kinase_motif
        for m_name, m_seq, m_reg in (
            ("VAIK", km.vaik_motif, km.vaik_region),
            ("HxD", km.hrd_motif, km.hrd_region),
            ("DFG", km.dfg_motif, km.dfg_region),
        ):
            if m_seq and m_reg is not None:
                entries.append(
                    _make_row(
                        res,
                        "Motif",
                        m_name,
                        km.method,
                        "Catalytic_Motif",
                        m_reg[0],
                        m_reg[1],
                        "",
                        "",
                        m_seq,
                    )
                )

    entries.sort(key=lambda item: item[0])
    rows = [item[1] for item in entries]
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def write_receptor_fastas(
    evidences: Sequence[ProteinEvidence],
    results: Sequence[ClassificationResult],
    prr_fasta_path: Path | str | None = None,
    kinase_fasta_path: Path | str | None = None,
    ecto_fasta_path: Path | str | None = None,
) -> dict[str, int]:
    """Write full-length PRR, extracted kinase domain, and extracted ectodomain FASTA files."""
    ev_by_id = {ev.seq_id: ev for ev in evidences}
    ordered = sorted(
        results,
        key=lambda r: (_CLASS_RANK.get(r.receptor_class, 99), r.ectodomain_type, r.subfamily, r.seq_id),
    )
    prr_seqs: dict[str, str] = {}
    kin_seqs: dict[str, str] = {}
    ecto_seqs: dict[str, str] = {}

    for res in ordered:
        ev = ev_by_id.get(res.seq_id)
        if ev is None:
            continue
        integ = ev.integrated
        if prr_fasta_path is not None and res.receptor_class in PRR_RECEPTOR_CLASSES and ev.sequence:
            hdr = (
                f"{ev.seq_id} class={res.receptor_class} ecto={res.ectodomain_type} "
                f"subfam={res.subfamily} kinase={res.kinase_type}"
            )
            prr_seqs[hdr] = ev.sequence
        if (
            kinase_fasta_path is not None
            and res.receptor_class in KINASE_RECEPTOR_CLASSES
            and integ
            and integ.kinase_seq
        ):
            k_reg = f"{integ.kinase_region[0]}-{integ.kinase_region[1]}" if integ.kinase_region else "NA"
            hdr = (
                f"{ev.seq_id} class={res.receptor_class} subfam={res.subfamily} "
                f"kinase={res.kinase_type} region={k_reg}"
            )
            kin_seqs[hdr] = integ.kinase_seq
        if (
            ecto_fasta_path is not None
            and res.receptor_class in _ECTO_FASTA_CLASSES
            and integ
            and integ.ectodomain_seq
        ):
            e_reg = (
                f"{integ.ectodomain_region[0]}-{integ.ectodomain_region[1]}"
                if integ.ectodomain_region
                else "NA"
            )
            hdr = f"{ev.seq_id} class={res.receptor_class} ecto={res.ectodomain_type} region={e_reg}"
            ecto_seqs[hdr] = integ.ectodomain_seq

    counts: dict[str, int] = {}
    if prr_fasta_path is not None:
        write_fasta(prr_seqs, prr_fasta_path)
        counts["prr_fasta"] = len(prr_seqs)
    if kinase_fasta_path is not None:
        write_fasta(kin_seqs, kinase_fasta_path)
        counts["kinase_fasta"] = len(kin_seqs)
    if ecto_fasta_path is not None:
        write_fasta(ecto_seqs, ecto_fasta_path)
        counts["ecto_fasta"] = len(ecto_seqs)
    return counts


def format_summary_text(
    results: Sequence[ClassificationResult],
    species: str | None = None,
) -> str:
    """Format a concise console summary across all PRR receptor classes."""
    counts: Counter[str] = Counter(r.receptor_class for r in results)
    tot_all = sum(counts.get(c, 0) for c in PRR_RECEPTOR_CLASSES)
    header = f"PRRscan Summary ({species})" if species else "PRRscan Summary"
    lines = [
        f"{header}: proteome={len(results)} | Total_All_PRRs={tot_all} | "
        f"RLK={counts['RLK']}, RLCK={counts['RLCK']}, "
        f"Soluble_or_Truncated_RLK={counts['Soluble_or_Truncated_RLK']}, "
        f"RLP={counts['RLP']}, GPI-PRR={counts['GPI-PRR']}, "
        f"Secreted_Ectodomain={counts['Secreted_Ectodomain']}, Other={counts['Other']}"
    ]
    kin_results = [r for r in results if r.receptor_class in KINASE_RECEPTOR_CLASSES]
    if kin_results:
        ktypes = Counter(r.kinase_type for r in kin_results)
        lines.append(
            f"  Kinase motifs (n={len(kin_results)}): "
            + ", ".join(f"{k}={ktypes[k]}" for k in _KINASE_TYPE_ORDER if ktypes[k] > 0)
        )
    return "\n".join(lines)


def format_summary_markdown(
    results: Sequence[ClassificationResult],
    species: str | None = None,
    command: str | None = None,
) -> str:
    """Render a human-readable Markdown summary of all identified PRR classes and subfamilies."""
    total_proteome = len(results)
    counts: Counter[str] = Counter(r.receptor_class for r in results)
    tot_kin = sum(counts.get(c, 0) for c in KINASE_RECEPTOR_CLASSES)
    tot_nonkin = sum(counts.get(c, 0) for c in NON_KINASE_PRR_CLASSES)
    tot_all = sum(counts.get(c, 0) for c in PRR_RECEPTOR_CLASSES)

    title = f"# PRRscan Summary — *{species}*" if species else "# PRRscan Summary"
    lines: list[str] = [
        title,
        "",
        *( [f"- **Command**: `{command}`"] if command else [] ),
        f"- **Total proteome proteins scanned**: `{total_proteome:,}`",
        f"- **Total identified PRR / receptor proteins (`Total_All_PRRs`)**: **`{tot_all:,}`** ({_pct(tot_all, total_proteome)}%)",
        "",
        "## 1. Receptor Class Overview",
        "",
        "| Receptor Class | Category | Count | % of Proteome |",
        "| :--- | :--- | ---: | ---: |",
    ]
    for cls in PRR_RECEPTOR_CLASSES:
        cnt = counts.get(cls, 0)
        lines.append(f"| `{cls}` | class_total | {cnt:,} | {_pct(cnt, total_proteome)}% |")
    for label, cnt in (
        ("Total_Kinase_Receptors", tot_kin),
        ("Total_NonKinase_PRRs", tot_nonkin),
        ("Total_All_PRRs", tot_all),
        ("Other", counts.get("Other", 0)),
        ("Total_Proteome", total_proteome),
    ):
        lines.append(f"| **{label}** | rollup | **{cnt:,}** | {_pct(cnt, total_proteome)}% |")

    # 2. Ectodomain x Receptor Class matrix
    ecto_cols = ("RLK", "RLP", "GPI-PRR", "Secreted_Ectodomain")
    ecto_by_cls: dict[str, Counter[str]] = {c: Counter() for c in ecto_cols}
    ecto_totals: Counter[str] = Counter()
    for r in results:
        if r.receptor_class in ecto_by_cls:
            ecto_by_cls[r.receptor_class][r.ectodomain_type] += 1
            ecto_totals[r.ectodomain_type] += 1

    if ecto_totals:
        lines.extend(
            [
                "",
                "## 2. Ectodomain Type Breakdown",
                "",
                "| Ectodomain | RLK | RLP | GPI-PRR | Secreted_Ectodomain | Total |",
                "| :--- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for ecto, tot in sorted(ecto_totals.items(), key=lambda x: (-x[1], x[0])):
            vals = [f"{ecto_by_cls[c].get(ecto, 0):,}" for c in ecto_cols]
            lines.append(f"| `{ecto}` | " + " | ".join(vals) + f" | **{tot:,}** |")

    # 3. Kinase catalytic motif breakdown
    kin_cols = ("RD", "non-RD", "Pseudokinase", "Unknown")
    kin_rows = []
    for cls in ("RLK", "RLCK", "Soluble_or_Truncated_RLK"):
        sub = [r for r in results if r.receptor_class == cls]
        if not sub:
            continue
        kt_ctr = Counter(r.kinase_type for r in sub)
        kin_rows.append((cls, kt_ctr, len(sub)))

    if kin_rows:
        lines.extend(
            [
                "",
                "## 3. Kinase Catalytic Motif Breakdown",
                "",
                "| Receptor Class | RD | non-RD | Pseudokinase | Unknown | Total |",
                "| :--- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for cls, kt_ctr, tot in kin_rows:
            vals = [f"{kt_ctr.get(k, 0):,}" for k in kin_cols]
            lines.append(f"| `{cls}` | " + " | ".join(vals) + f" | **{tot:,}** |")

    # 4. Top subfamilies across PRR classes
    subfam_ctr: Counter[tuple[str, str]] = Counter(
        (r.receptor_class, r.subfamily)
        for r in results
        if r.receptor_class in PRR_RECEPTOR_CLASSES and r.subfamily not in ("", "NA")
    )
    if subfam_ctr:
        lines.extend(
            [
                "",
                "## 4. Top Receptor Subfamilies",
                "",
                "| Subfamily | Receptor Class | Count |",
                "| :--- | :--- | ---: |",
            ]
        )
        for (cls, subfam), cnt in sorted(
            subfam_ctr.items(), key=lambda x: (-x[1], _CLASS_RANK.get(x[0][0], 99), x[0][1])
        )[:20]:
            lines.append(f"| `{subfam}` | `{cls}` | {cnt:,} |")

    # 5. Diagnostic / QC evidence flags
    flag_ctr: Counter[tuple[str, str]] = Counter()
    for r in results:
        for flag in r.evidence_flags:
            if r.receptor_class in PRR_RECEPTOR_CLASSES or flag in _QC_OTHER_FLAGS:
                flag_ctr[(r.receptor_class, flag)] += 1
    if flag_ctr:
        lines.extend(
            [
                "",
                "## 5. Diagnostic & QC Flags",
                "",
                "| Receptor Class | Evidence Flag | Count |",
                "| :--- | :--- | ---: |",
            ]
        )
        for (cls, flag), cnt in sorted(
            flag_ctr.items(), key=lambda x: (_CLASS_RANK.get(x[0][0], 99), -x[1], x[0][1])
        ):
            lines.append(f"| `{cls}` | `{flag}` | {cnt:,} |")

    lines.append("")
    return "\n".join(lines)


def write_summary_markdown(
    results: Sequence[ClassificationResult],
    path: Path | str,
    species: str | None = None,
    command: str | None = None,
) -> str:
    """Write a human-readable Markdown summary report and return its content."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = format_summary_markdown(results, species=species, command=command)
    out_path.write_text(text, encoding="utf-8")
    return text


def write_run_log(
    path: Path | str,
    command_name: str,
    argv: Sequence[str],
    version: str,
    extra: dict[str, object] | None = None,
) -> dict[str, object]:
    """Write a JSON provenance record capturing the exact CLI command, version, and outputs."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    record: dict[str, object] = {
        "prrscan_version": version,
        "subcommand": command_name,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "cwd": os.getcwd(),
        "python_version": platform.python_version(),
        "executable": sys.executable,
        "command": shlex.join(["prrscan", *[str(a) for a in argv]]),
        "argv": [str(a) for a in argv],
    }
    if extra:
        record.update(extra)
    out_path.write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
    return record
