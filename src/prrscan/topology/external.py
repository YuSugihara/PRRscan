"""Parser and backend for pre-computed external topology predictions (TMbed/DeepTMHMM2/Phobius)."""

from __future__ import annotations

from collections.abc import Sequence
import gzip
import re
from pathlib import Path

from prrscan.models import ProteinEvidence, TopologyResult, TopologySegment
from prrscan.topology.base import TopologyBackend, register_backend


def _merge_runs(chars: str, mapping: dict[str, str]) -> list[tuple[str, int, int]]:
    """Collapse a per-residue topology string into contiguous (label, start, end) 1-based runs."""
    if not chars:
        return []
    runs: list[tuple[str, int, int]] = []
    cur_label = mapping.get(chars[0], chars[0])
    start = 1
    for idx, ch in enumerate(chars[1:], start=2):
        label = mapping.get(ch, ch)
        if label != cur_label:
            runs.append((cur_label, start, idx - 1))
            cur_label = label
            start = idx
    runs.append((cur_label, start, len(chars)))
    return runs


def parse_3line_topology(
    seq_id: str,
    topo_str: str,
    backend: str = "3line",
) -> TopologyResult:
    """Parse TMbed (S/H/h/B/b/.) or DeepTMHMM2 (S/M/I/i/O/o) per-residue topology string."""
    topo = topo_str.strip()
    if not topo:
        return TopologyResult(seq_id=seq_id, backend=backend, raw_topology="")

    is_deeptmhmm = any(ch in topo for ch in ("I", "i", "O", "o", "M", "P"))
    segments: list[TopologySegment] = []
    signal_peptide: TopologySegment | None = None
    tm_helices: list[TopologySegment] = []

    if is_deeptmhmm:
        label_map = {
            "S": "SP",
            "s": "SP",
            "M": "TM",
            "m": "TM",
            "H": "TM",
            "h": "TM",
            "I": "IN",
            "i": "IN",
            "O": "OUT",
            "o": "OUT",
            "P": "OUT",
            "B": "BETA",
            "b": "BETA",
        }
        for label, start, end in _merge_runs(topo, label_map):
            if label not in ("SP", "TM", "IN", "OUT", "BETA"):
                label = "OUT"
            seg = TopologySegment(label=label, start=start, end=end)  # type: ignore[arg-type]
            segments.append(seg)
            if label == "SP" and signal_peptide is None:
                signal_peptide = seg
            elif label == "TM":
                tm_helices.append(seg)
        return TopologyResult(
            seq_id=seq_id,
            backend=backend,
            signal_peptide=signal_peptide,
            tm_helices=tm_helices,
            segments=segments,
            raw_topology=topo,
        )

    # TMbed format: S (SP), H (alpha TM in->out), h (alpha TM out->in),
    # B (beta in->out), b (beta out->in), . (non-membrane)
    raw_runs = _merge_runs(topo, {})
    # First identify SP, TM, BETA segments
    for idx, (ch, start, end) in enumerate(raw_runs):
        if ch == "S":
            seg = TopologySegment(label="SP", start=start, end=end)
            segments.append(seg)
            if signal_peptide is None:
                signal_peptide = seg
        elif ch in ("H", "h"):
            seg = TopologySegment(label="TM", start=start, end=end)
            segments.append(seg)
            tm_helices.append(seg)
        elif ch in ("B", "b"):
            seg = TopologySegment(label="BETA", start=start, end=end)
            segments.append(seg)
        else:
            # Determine IN vs OUT orientation of soluble '.' run from adjacent oriented helices/SP
            inferred: str | None = None
            if idx > 0:
                prev_ch = raw_runs[idx - 1][0]
                if prev_ch in ("S", "H", "B"):
                    inferred = "OUT"
                elif prev_ch in ("h", "b"):
                    inferred = "IN"
            if inferred is None and idx + 1 < len(raw_runs):
                next_ch = raw_runs[idx + 1][0]
                if next_ch in ("h", "b"):
                    inferred = "OUT"
                elif next_ch in ("H", "B"):
                    inferred = "IN"
            if inferred is None:
                inferred = "IN"
            segments.append(
                TopologySegment(label=inferred, start=start, end=end)  # type: ignore[arg-type]
            )

    return TopologyResult(
        seq_id=seq_id,
        backend=backend,
        signal_peptide=signal_peptide,
        tm_helices=tm_helices,
        segments=segments,
        raw_topology=topo,
    )


def parse_3line_file(path: Path | str, backend: str = "external_3line") -> dict[str, TopologyResult]:
    """Read a multi-record 3-line topology file (.3line or .3line.gz: >id, sequence, topology)."""
    in_path = Path(path)
    if in_path.suffix == ".gz":
        with gzip.open(in_path, "rt", encoding="utf-8") as fh:
            raw_text = fh.read()
    else:
        raw_text = in_path.read_text(encoding="utf-8")

    results: dict[str, TopologyResult] = {}
    lines = [
        line.strip()
        for line in raw_text.splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    idx = 0
    while idx < len(lines):
        header = lines[idx]
        if not header.startswith(">"):
            idx += 1
            continue
        seq_id = header[1:].strip().split()[0]
        if idx + 2 < len(lines) and not lines[idx + 1].startswith(">"):
            topo_line = lines[idx + 2]
            results[seq_id] = parse_3line_topology(seq_id, topo_line, backend=backend)
            idx += 3
        else:
            idx += 1
    return results


def write_topology_3line(evidences: Sequence[ProteinEvidence], path: Path | str) -> int:
    """Write predicted 3-line topology strings (>id, sequence, topology) to .3line or .3line.gz."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if out_path.suffix == ".gz" else Path.open
    written = 0
    with opener(out_path, "wt", encoding="utf-8") as fh:  # type: ignore[call-overload]
        for ev in evidences:
            topo = ev.topology
            if topo is not None and topo.raw_topology:
                fh.write(f">{ev.seq_id}\n{ev.sequence}\n{topo.raw_topology}\n")
                written += 1
    return written


_PHOBIUS_TM_RE = re.compile(r"([io])(\d+)-(\d+)([io])")
_PHOBIUS_SP_RE = re.compile(r"n(\d+)-(\d+)c(\d+)/(\d+)([io])")


def parse_phobius_short_file(path: Path | str) -> dict[str, TopologyResult]:
    """Parse Phobius `-short` tabular output into TopologyResult objects."""
    results: dict[str, TopologyResult] = {}
    with Path(path).open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line or line.startswith("SEQENCE") or line.startswith("SEQ"):
                continue
            parts = line.split()
            if len(parts) < 4:
                continue
            seq_id = parts[0]
            pred = parts[3]
            sp_seg: TopologySegment | None = None
            tm_segs: list[TopologySegment] = []
            segments: list[TopologySegment] = []

            sp_match = _PHOBIUS_SP_RE.search(pred)
            if sp_match:
                sp_end = int(sp_match.group(3))
                sp_seg = TopologySegment(label="SP", start=1, end=sp_end)
                segments.append(sp_seg)

            for m in _PHOBIUS_TM_RE.finditer(pred):
                tm_seg = TopologySegment(label="TM", start=int(m.group(2)), end=int(m.group(3)))
                tm_segs.append(tm_seg)
                segments.append(tm_seg)

            results[seq_id] = TopologyResult(
                seq_id=seq_id,
                backend="phobius",
                signal_peptide=sp_seg,
                tm_helices=tm_segs,
                segments=segments,
                raw_topology=pred,
            )
    return results


class ExternalTopologyBackend(TopologyBackend):
    """Topology backend reading pre-computed TMbed, DeepTMHMM2 (.3line), or Phobius outputs."""

    name = "external"

    def __init__(self, path: Path | str, fmt: str = "3line") -> None:
        self.path = Path(path)
        self.fmt = fmt.lower()
        self._cached: dict[str, TopologyResult] | None = None

    def _load(self) -> dict[str, TopologyResult]:
        if self._cached is None:
            if self.fmt in ("3line", "tmbed", "deeptmhmm", "deeptmhmm2"):
                self._cached = parse_3line_file(self.path, backend=self.fmt)
            elif self.fmt == "phobius":
                self._cached = parse_phobius_short_file(self.path)
            else:
                raise ValueError(f"Unsupported external topology format: {self.fmt}")
        return self._cached

    def predict(self, sequences: dict[str, str]) -> dict[str, TopologyResult]:
        loaded = self._load()
        out: dict[str, TopologyResult] = {}
        for seq_id in sequences:
            if seq_id in loaded:
                out[seq_id] = loaded[seq_id]
            else:
                out[seq_id] = TopologyResult(seq_id=seq_id, backend=f"{self.fmt}:missing")
        return out


register_backend("external", ExternalTopologyBackend)
