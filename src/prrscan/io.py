"""FASTA, TSV, and JSON I/O utilities for PRRscan."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Iterable

from prrscan.models import ClassificationResult


def read_fasta(path: Path | str, full_header: bool = False) -> dict[str, str]:
    """Read sequences from a FASTA file into an ordered dict {seq_id: sequence}.

    By default, the sequence ID is taken as the first whitespace-delimited token after '>'.
    If ``full_header`` is True, the entire stripped header line is preserved.
    Trailing stop codons ('*') and whitespace are stripped.
    """
    sequences: dict[str, str] = {}
    current_id: str | None = None
    chunks: list[str] = []

    with Path(path).open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current_id is not None:
                    sequences[current_id] = "".join(chunks).rstrip("*")
                header = line[1:].strip()
                if full_header:
                    current_id = header
                else:
                    current_id = header.split()[0] if header else ""
                chunks = []
            else:
                chunks.append(line.replace(" ", ""))
        if current_id is not None:
            sequences[current_id] = "".join(chunks).rstrip("*")

    return sequences


def write_fasta(sequences: dict[str, str], path: Path | str, width: int | None = None) -> None:
    """Write {seq_id: sequence} dictionary to a FASTA file.

    Sequences are written on a single line by default (``width=None`` or
    ``width <= 0``), and wrapped to ``width`` characters when a positive
    ``width`` is provided.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for seq_id, seq in sequences.items():
            fh.write(f">{seq_id}\n")
            if width is None or width <= 0:
                fh.write(f"{seq}\n")
            else:
                for i in range(0, len(seq), width):
                    fh.write(f"{seq[i:i + width]}\n")


def write_tsv(results: Iterable[ClassificationResult], path: Path | str) -> None:
    """Export classification results to a tab-separated file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "seq_id",
        "receptor_class",
        "ectodomain_type",
        "subfamily",
        "kinase_type",
        "topology_summary",
        "rule_matched",
        "evidence_flags",
    ]
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for res in results:
            writer.writerow(
                {
                    "seq_id": res.seq_id,
                    "receptor_class": res.receptor_class,
                    "ectodomain_type": res.ectodomain_type,
                    "subfamily": res.subfamily,
                    "kinase_type": res.kinase_type,
                    "topology_summary": res.topology_summary,
                    "rule_matched": res.rule_matched,
                    "evidence_flags": ";".join(res.evidence_flags),
                }
            )


def write_json(results: Iterable[ClassificationResult], path: Path | str) -> None:
    """Export classification results to formatted JSON."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = [asdict(res) for res in results]
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
