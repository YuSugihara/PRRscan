"""Phylogenetic dataset assembly, MSA/ML tree inference, and patristic homolog calculation."""

from __future__ import annotations

import csv
import math
import re
import shutil
import subprocess
from importlib import resources
from pathlib import Path
from typing import Literal

from prrscan.io import read_fasta, write_fasta

_UNSAFE_NEWICK_RE = re.compile(r"[^A-Za-z0-9._-]+")

METADATA_FIELDNAMES: tuple[str, ...] = (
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
)


def clean_tip_id(prefix: str, raw_id: str, used: set[str]) -> str:
    """Create a Newick-safe, unique tip identifier with ``prefix``."""
    parts = raw_id.split("|")
    if len(parts) >= 3 and parts[0] in ("sp", "tr"):
        core = f"{parts[1]}_{parts[2]}"
    else:
        core = raw_id
    sanitized_prefix = _UNSAFE_NEWICK_RE.sub("_", prefix).strip("_") or "Tip"
    sanitized_core = _UNSAFE_NEWICK_RE.sub("_", core).strip("_") or "seq"
    base = f"{sanitized_prefix}__{sanitized_core}"
    tip = base
    idx = 2
    while tip in used:
        tip = f"{base}_{idx}"
        idx += 1
    used.add(tip)
    return tip


def _species_prefix(species_name: str, used_prefixes: set[str]) -> str:
    """Derive a compact unique Newick prefix from a species name."""
    tokens = [re.sub(r"[^A-Za-z0-9]+", "", tok) for tok in species_name.split() if tok]
    if len(tokens) >= 2:
        raw = f"{tokens[0][0]}{tokens[1][:4]}".capitalize()
    elif tokens:
        raw = tokens[0][:6]
    else:
        raw = "Query"
    prefix = raw or "Query"
    idx = 2
    while prefix in used_prefixes:
        prefix = f"{raw}{idx}"
        idx += 1
    used_prefixes.add(prefix)
    return prefix


def _infer_ref_fields(key: str) -> tuple[str, str]:
    """Infer (ref_id, species) from a RefPlantPRR-style FASTA key."""
    parts = key.split("|")
    if len(parts) >= 2:
        return parts[0], parts[1].replace("_", " ")
    return key, "Unknown"


def _resolve_phylo_classes(
    classes: str = "both",
    include_rlck: bool | None = None,
) -> tuple[str, set[str]]:
    """Resolve phylo class filter mode ('both', 'rlk', or 'rlck')."""
    if include_rlck is False and classes != "rlck":
        mode = "rlk"
    elif include_rlck is True and classes not in ("rlk", "rlck"):
        mode = "both"
    else:
        mode = classes
    if mode == "both":
        return "both", {"RLK", "RLCK", "Soluble_or_Truncated_RLK"}
    if mode == "rlk":
        return "rlk", {"RLK"}
    if mode == "rlck":
        return "rlck", {"RLCK"}
    raise ValueError(f"Unsupported classes={classes!r}; expected 'both', 'rlk', or 'rlck'.")


def _load_bundled_rlck_landmarks() -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    """Load bundled conserved Arabidopsis RLCK landmark kinase sequences and metadata."""
    data_pkg = resources.files("prrscan.data")
    fa_file = data_pkg.joinpath("rlck_landmarks.fasta")
    tsv_file = data_pkg.joinpath("rlck_landmarks.tsv")
    if not fa_file.is_file():
        return {}, {}
    seqs: dict[str, str] = {}
    cur_id: str | None = None
    chunks: list[str] = []
    for raw in fa_file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith(">"):
            if cur_id is not None:
                seqs[cur_id] = "".join(chunks)
            cur_id = line[1:].strip().split()[0]
            chunks = []
        else:
            chunks.append(line.replace(" ", ""))
    if cur_id is not None:
        seqs[cur_id] = "".join(chunks)

    meta: dict[str, dict[str, str]] = {}
    if tsv_file.is_file():
        for row in csv.DictReader(tsv_file.read_text(encoding="utf-8").splitlines(), delimiter="\t"):
            meta[row["ref_id"]] = row
    return seqs, meta


def prepare_phylo_inputs(
    queries: list[tuple[str, Path, Path]],
    out_fasta: Path,
    out_metadata: Path,
    ref_fasta: Path | None = None,
    ref_tsv: Path | None = None,
    ref_csv: Path | None = None,
    classes: Literal["both", "rlk", "rlck"] = "both",
    include_rlck: bool | None = None,
    include_rlck_landmarks: bool = True,
    min_kinase_len: int = 150,
) -> tuple[Path, Path]:
    """Merge optional RefPlantPRR/RLCK references and query kinase FASTAs into a tree input set.

    Each item in ``queries`` is ``(species_name, kinase_fasta_path, prrscan_tsv_path)``.
    ``classes`` selects ``'both'`` (default, RLK + RLCK), ``'rlk'`` (RLK only), or ``'rlck'``
    (RLCK only). When RLCKs are included and ``include_rlck_landmarks`` is True, conserved
    clade-marker RLCKs (e.g. BIK1, PBS1, BSK1, ZRK1, CARK1, CRCK1) are also added.
    Query sequences require ``len(seq) >= min_kinase_len`` when ``min_kinase_len > 0``.
    Curated reference sequences are never dropped by length. Returns ``(out_fasta, out_metadata)``.
    """
    mode, allowed_classes = _resolve_phylo_classes(classes=classes, include_rlck=include_rlck)
    used_ids: set[str] = set()
    used_prefixes: set[str] = {"RefPRR", "DevRef", "RefRLCK"}
    seen_ref_ids: set[str] = set()
    combined_seqs: dict[str, str] = {}
    meta_rows: list[dict[str, str]] = []

    if ref_fasta is not None:
        id_to_scope: dict[str, str] = {}
        if ref_csv is not None and ref_csv.exists():
            with ref_csv.open("r", encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    id_to_scope[row["ID"]] = row.get("Dataset_Scope", "Core_PRR")

        ref_meta: dict[str, dict[str, str]] = {}
        if ref_tsv is not None and ref_tsv.exists():
            with ref_tsv.open("r", encoding="utf-8") as fh:
                ref_meta = {r["key"]: r for r in csv.DictReader(fh, delimiter="\t")}

        ref_seqs = read_fasta(ref_fasta)
        for key, seq in ref_seqs.items():
            if not seq:
                continue
            r = ref_meta.get(key, {})
            ref_class = (r.get("ref_class") or "RLK").strip() or "RLK"
            if ref_class not in allowed_classes:
                continue
            inferred_id, inferred_sp = _infer_ref_fields(key)
            hdr = r.get("fasta_header", key)
            species = hdr.split("|")[1] if "|" in hdr else inferred_sp
            ref_id = r.get("ref_id") or inferred_id
            scope = id_to_scope.get(ref_id, r.get("dataset_scope", "Core_PRR"))
            is_dev = scope == "NonPRR_Reference"
            prefix = "DevRef" if is_dev else ("RefRLCK" if ref_class == "RLCK" else "RefPRR")
            source = "Developmental_Reference" if is_dev else ("RLCK_Reference" if ref_class == "RLCK" else "RefPlantPRR")
            tip = clean_tip_id(prefix, f"{ref_id}_{species}", used_ids)
            combined_seqs[tip] = seq
            seen_ref_ids.add(ref_id)
            meta_rows.append(
                {
                    "tip_id": tip,
                    "orig_id": key,
                    "source": source,
                    "dataset_scope": scope,
                    "receptor_class": ref_class,
                    "species": species,
                    "ectodomain_type": r.get("ref_ecto") or r.get("pred_ecto") or "Other",
                    "subfamily": r.get("pred_subfamily") or r.get("ref_subfamily") or "NA",
                    "kinase_type": r.get("pred_kinase_type", "Unknown"),
                    "is_refplantprr": "False" if is_dev else "True",
                    "ref_label": ref_id,
                }
            )

    if mode in ("both", "rlck") and include_rlck_landmarks:
        rlck_seqs, rlck_meta = _load_bundled_rlck_landmarks()
        for key, seq in rlck_seqs.items():
            if not seq:
                continue
            inferred_id, inferred_sp = _infer_ref_fields(key)
            r = rlck_meta.get(inferred_id, {})
            ref_id = r.get("ref_id") or inferred_id
            if ref_id in seen_ref_ids:
                continue
            seen_ref_ids.add(ref_id)
            species = r.get("species") or inferred_sp
            tip = clean_tip_id("RefRLCK", f"{ref_id}_{species}", used_ids)
            combined_seqs[tip] = seq
            meta_rows.append(
                {
                    "tip_id": tip,
                    "orig_id": key,
                    "source": "RLCK_Reference",
                    "dataset_scope": "RLCK_Reference",
                    "receptor_class": "RLCK",
                    "species": species,
                    "ectodomain_type": r.get("ref_ecto", "None"),
                    "subfamily": r.get("ref_subfamily", "NA"),
                    "kinase_type": r.get("pred_kinase_type", "Unknown"),
                    "is_refplantprr": "True",
                    "ref_label": ref_id,
                }
            )

    length_rows: list[dict[str, str]] = []
    for species, fa_path, tsv_path in queries:
        prefix = _species_prefix(species, used_prefixes)
        seqs = read_fasta(fa_path)
        meta: dict[str, dict[str, str]] = {}
        if tsv_path.exists():
            with tsv_path.open("r", encoding="utf-8") as fh:
                meta = {r["seq_id"]: r for r in csv.DictReader(fh, delimiter="\t")}
        for sid, seq in seqs.items():
            if not seq:
                continue
            r = meta.get(sid, {})
            rec_class = (r.get("receptor_class") or "").strip()
            if rec_class and rec_class not in allowed_classes:
                continue
            kept = min_kinase_len <= 0 or len(seq) >= min_kinase_len
            length_rows.append(
                {
                    "species": species,
                    "seq_id": sid,
                    "receptor_class": rec_class or "RLK",
                    "subfamily": r.get("subfamily", "NA"),
                    "kinase_len": str(len(seq)),
                    "kept": "True" if kept else "False",
                }
            )
            if not kept:
                continue
            tip = clean_tip_id(prefix, sid, used_ids)
            combined_seqs[tip] = seq
            meta_rows.append(
                {
                    "tip_id": tip,
                    "orig_id": sid,
                    "source": species,
                    "dataset_scope": "Proteome",
                    "receptor_class": rec_class or "RLK",
                    "species": species,
                    "ectodomain_type": r.get("ectodomain_type", "Other"),
                    "subfamily": r.get("subfamily", "NA"),
                    "kinase_type": r.get("kinase_type", "Unknown"),
                    "is_refplantprr": "False",
                    "ref_label": "",
                }
            )

    if not combined_seqs:
        raise ValueError("No non-empty kinase sequences provided to prepare_phylo_inputs().")

    write_fasta(combined_seqs, out_fasta)
    out_metadata.parent.mkdir(parents=True, exist_ok=True)
    with out_metadata.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(METADATA_FIELDNAMES), delimiter="\t")
        writer.writeheader()
        writer.writerows(meta_rows)

    if length_rows:
        len_tsv = out_fasta.parent / "kinase_length_distribution.tsv"
        with len_tsv.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(
                fh,
                fieldnames=["species", "seq_id", "receptor_class", "subfamily", "kinase_len", "kept"],
                delimiter="\t",
            )
            writer.writeheader()
            writer.writerows(length_rows)

    return out_fasta, out_metadata


def _resolve_executable(binary: str, fallbacks: tuple[str, ...] = ()) -> str:
    """Resolve an executable path via direct path or PATH lookup."""
    candidate = Path(binary)
    if candidate.is_file():
        return str(candidate)
    found = shutil.which(binary)
    if found:
        return found
    for fb in fallbacks:
        fb_found = shutil.which(fb)
        if fb_found:
            return fb_found
    tried = ", ".join((binary, *fallbacks))
    raise FileNotFoundError(
        f"Required phylogeny tool not found on PATH ({tried}). "
        f"Install it (e.g. via conda/homebrew) or pass its path explicitly."
    )


def run_alignment(
    fasta_path: Path,
    out_aln: Path,
    threads: int = 0,
    famsa_bin: str = "famsa",
) -> Path:
    """Run FAMSA multiple sequence alignment on ``fasta_path``."""
    exe = _resolve_executable(famsa_bin)
    out_aln.parent.mkdir(parents=True, exist_ok=True)
    cmd = [exe]
    if threads > 0:
        cmd.extend(["-t", str(threads)])
    cmd.extend([str(fasta_path), str(out_aln)])
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return out_aln


def run_tree_inference(
    aln_path: Path,
    out_nwk: Path,
    threads: int = 0,
    tree_bin: str = "VeryFastTree",
) -> Path:
    """Infer an approximate ML phylogeny using VeryFastTree (LG) or FastTree."""
    fallbacks = ("FastTree", "fasttree") if tree_bin == "VeryFastTree" else ()
    exe = _resolve_executable(tree_bin, fallbacks=fallbacks)
    out_nwk.parent.mkdir(parents=True, exist_ok=True)
    if "veryfasttree" in Path(exe).name.lower():
        cmd = [exe, "-lg"]
        if threads > 0:
            cmd.extend(["-threads", str(threads)])
        cmd.extend(["-out", str(out_nwk), str(aln_path)])
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    else:
        cmd = [exe, "-lg", str(aln_path)]
        res = subprocess.run(cmd, check=True, capture_output=True, text=True)
        out_nwk.write_text(res.stdout, encoding="utf-8")
    return out_nwk


_UNINFORMATIVE_ECTOS: frozenset[str] = frozenset({"", "None", "Other", "Other_Ectodomain", "Unknown"})


def classify_patristic_confidence(dist: float | None) -> str:
    """Assign a discrete phylogenetic proximity tier from patristic distance."""
    if dist is None or math.isnan(dist) or math.isinf(dist):
        return "None"
    if dist < 0.6:
        return "High"
    if dist < 1.2:
        return "Moderate"
    if dist < 1.5:
        return "Low"
    return "Distant"


def assess_homolog_consistency(
    query_class: str,
    ref_class: str,
    query_ecto: str,
    ref_ecto: str,
) -> str:
    """Flag receptor_class or ectodomain mismatches between a query and its nearest tree reference."""
    flags: list[str] = []
    if query_class and ref_class and ref_class != "NA":
        if query_class == "Soluble_or_Truncated_RLK" and ref_class == "RLK":
            flags.append("truncated_rlk_to_rlk")
        elif query_class != ref_class:
            flags.append("class_mismatch")
    if (
        query_ecto not in _UNINFORMATIVE_ECTOS
        and ref_ecto not in _UNINFORMATIVE_ECTOS
        and query_ecto != ref_ecto
    ):
        flags.append("ecto_mismatch")
    return ";".join(flags) if flags else "Consistent"


def compute_patristic_homologs(
    tree_path: Path,
    meta_path: Path,
    out_tsv: Path,
    query_sources: list[str] | None = None,
) -> list[dict[str, str]]:
    """Compute nearest reference & patristic distances for query RLKs from a Newick tree."""
    from Bio import Phylo

    tree = Phylo.read(str(tree_path), "newick")
    try:
        tree.root_at_midpoint()
    except Exception:
        pass

    with meta_path.open("r", encoding="utf-8") as fh:
        metadata = {row["tip_id"]: row for row in csv.DictReader(fh, delimiter="\t")}

    parent_map: dict = {tree.root: None}
    root_dist: dict = {tree.root: 0.0}

    def _dfs(clade, dist_so_far: float) -> None:
        for child in clade.clades:
            parent_map[child] = clade
            bl = child.branch_length if child.branch_length is not None else 0.0
            d_child = dist_so_far + bl
            root_dist[child] = d_child
            _dfs(child, d_child)

    _dfs(tree.root, 0.0)

    def _ancestors(node) -> list:
        path = []
        cur = node
        while cur is not None:
            path.append(cur)
            cur = parent_map[cur]
        return path[::-1]

    terminals = tree.get_terminals()
    anc_paths = {t: _ancestors(t) for t in terminals}

    def _patristic_and_support(u, v) -> tuple[float, float | None]:
        pu = anc_paths[u]
        pv = anc_paths[v]
        lca = pu[0]
        for a, b in zip(pu, pv):
            if a is b:
                lca = a
            else:
                break
        dist = root_dist[u] + root_dist[v] - 2.0 * root_dist[lca]
        return dist, lca.confidence

    ref_tips = [
        t
        for t in terminals
        if metadata.get(t.name, {}).get("dataset_scope")
        in ("Core_PRR", "NonPRR_Reference", "RLCK_Reference")
    ]
    atha_tips = [
        t
        for t in terminals
        if metadata.get(t.name, {}).get("dataset_scope") == "Proteome"
        and metadata.get(t.name, {}).get("source") == "Arabidopsis thaliana"
    ]
    allowed_sources = set(query_sources) if query_sources else None
    query_tips = [
        t
        for t in terminals
        if metadata.get(t.name, {}).get("dataset_scope") == "Proteome"
        and (allowed_sources is None or metadata.get(t.name, {}).get("source") in allowed_sources)
    ]

    has_atha = bool(atha_tips)
    out_rows: list[dict[str, str]] = []

    for qtip in query_tips:
        qrow = metadata[qtip.name]
        best_ref = None
        best_ref_dist = math.inf
        best_ref_sup: float | None = None
        for rtip in ref_tips:
            d, sup = _patristic_and_support(qtip, rtip)
            if d < best_ref_dist:
                best_ref_dist = d
                best_ref = rtip
                best_ref_sup = sup

        rmeta = metadata[best_ref.name] if best_ref else {}
        q_cls = qrow.get("receptor_class") or "RLK"
        if best_ref:
            r_cls = rmeta.get("receptor_class") or (
                "RLCK" if rmeta.get("dataset_scope") == "RLCK_Reference" else "RLK"
            )
        else:
            r_cls = "NA"
        q_ecto = qrow.get("ectodomain_type", "Other")
        r_ecto = rmeta.get("ectodomain_type", "")
        ref_dist_val = best_ref_dist if best_ref else None
        row: dict[str, str] = {
            "query_species": qrow.get("source", "Unknown"),
            "query_id": qrow.get("orig_id", qtip.name),
            "tip_id": qtip.name,
            "receptor_class": q_cls,
            "ectodomain_type": q_ecto,
            "subfamily": qrow.get("subfamily", "NA"),
            "kinase_type": qrow.get("kinase_type", "Unknown"),
            "nearest_ref_id": rmeta.get("ref_label", ""),
            "nearest_ref_class": r_cls,
            "nearest_ref_scope": rmeta.get("dataset_scope", "Unknown") if best_ref else "NA",
            "nearest_ref_species": rmeta.get("species", ""),
            "nearest_ref_ecto": r_ecto,
            "nearest_ref_patristic_dist": f"{best_ref_dist:.4f}" if best_ref else "NA",
            "patristic_confidence": classify_patristic_confidence(ref_dist_val),
            "homolog_consistency": assess_homolog_consistency(q_cls, r_cls, q_ecto, r_ecto),
            "mrca_ref_support": f"{best_ref_sup:.3f}" if best_ref_sup is not None else "NA",
        }

        if has_atha:
            best_atha = None
            best_atha_dist = math.inf
            best_atha_sup: float | None = None
            for atip in atha_tips:
                if atip is qtip and len(atha_tips) > 1:
                    continue
                d, sup = _patristic_and_support(qtip, atip)
                if d < best_atha_dist:
                    best_atha_dist = d
                    best_atha = atip
                    best_atha_sup = sup
            ameta = metadata[best_atha.name] if best_atha else {}
            row["nearest_atha_id"] = ameta.get("orig_id", "")
            row["nearest_atha_patristic_dist"] = (
                f"{best_atha_dist:.4f}" if best_atha else "NA"
            )
            row["mrca_atha_support"] = (
                f"{best_atha_sup:.3f}" if best_atha_sup is not None else "NA"
            )

        out_rows.append(row)

    out_rows.sort(
        key=lambda r: (
            float(r["nearest_ref_patristic_dist"])
            if r["nearest_ref_patristic_dist"] != "NA"
            else math.inf,
            r["query_species"],
            r["query_id"],
        )
    )

    base_fields = [
        "query_species",
        "query_id",
        "tip_id",
        "receptor_class",
        "ectodomain_type",
        "subfamily",
        "kinase_type",
        "nearest_ref_id",
        "nearest_ref_class",
        "nearest_ref_scope",
        "nearest_ref_species",
        "nearest_ref_ecto",
        "nearest_ref_patristic_dist",
        "patristic_confidence",
        "homolog_consistency",
        "mrca_ref_support",
    ]
    if has_atha:
        base_fields.extend(
            ["nearest_atha_id", "nearest_atha_patristic_dist", "mrca_atha_support"]
        )

    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    with out_tsv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=base_fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(out_rows)

    return out_rows
