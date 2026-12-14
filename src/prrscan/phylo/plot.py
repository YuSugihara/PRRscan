"""Publication-ready rectangular RLK/RLCK phylogeny plotting via toytree and iTOL export."""

from __future__ import annotations

import csv
import html
import io
import math
from collections import Counter
from pathlib import Path

KNOWN_SPECIES_COLORS: dict[str, str] = {
    "Arabidopsis thaliana": "#155774",
    "Stapelia leendertziae": "#C93B2B",
}

FALLBACK_SPECIES_PALETTE: tuple[str, ...] = (
    "#2A8C82",
    "#3070AD",
    "#7A3E65",
    "#009E73",
    "#C88A2E",
    "#9E5DB5",
    "#B8195A",
    "#4E9A47",
    "#525E6B",
    "#C66526",
    "#74B3D8",
    "#D87B00",
    "#0F766E",
    "#64748B",
)

ECTO_COLORS: dict[str, str] = {
    "LRR": "#009E73",
    "LysM": "#C66526",
    "WAK/EGF": "#7A3E65",
    "G-Lectin": "#B8195A",
    "L-Lectin": "#4E9A47",
    "CRK/DUF26": "#C88A2E",
    "Malectin-LRR": "#9E5DB5",
    "Malectin/CrRLK1L": "#3070AD",
    "C-Lectin": "#2A8C82",
    "Other_Ectodomain": "#969EA8",
    "Other": "#A9C3D1",
    "None": "#EAEFF4",
}

ECTO_ORDER: tuple[str, ...] = (
    "LRR",
    "LysM",
    "WAK/EGF",
    "G-Lectin",
    "L-Lectin",
    "CRK/DUF26",
    "Malectin-LRR",
    "Malectin/CrRLK1L",
    "C-Lectin",
    "Other_Ectodomain",
    "Other",
    "None",
)

KINASE_TYPE_COLORS: dict[str, str] = {
    "RD": "#525E6B",
    "non-RD": "#C93B2B",
    "Pseudokinase": "#D87B00",
    "Unknown": "#EAEFF4",
}

KINASE_TYPE_ORDER: tuple[str, ...] = ("RD", "non-RD", "Pseudokinase", "Unknown")

RECEPTOR_CLASS_COLORS: dict[str, str] = {
    "RLK": "#155774",
    "RLCK": "#9E5DB5",
    "Soluble_or_Truncated_RLK": "#C88A2E",
}

RECEPTOR_CLASS_ORDER: tuple[str, ...] = ("RLK", "RLCK", "Soluble_or_Truncated_RLK")

FLAGSHIP_LANDMARKS: set[str] = {
    # Core PRR flagships
    "AtFLS2",
    "AtEFR",
    "OsXa21",
    "AtCERK1",
    "AtLYK5",
    "AtBAK1",
    "AtSOBIR1",
    "AtPEPR1",
    "AtWAK1",
    "FER",
    "DORN1",
    "LORE",
    "AtCRK2",
    "SlCORE",
    "SIF2",
    "Stb6",
    "Pi-d2",
    # Developmental flagships
    "AtBRI1",
    "AtCLV1",
    "AtTMK1",
    "AtGSO1",
    "AtACR4",
    "AtSUB",
    "AtPERK1",
    "AtEMS1",
    "AtPRK6",
    "BoSRK6",
    "AtFEI1",
    # Conserved RLCK flagships
    "AtBIK1",
    "AtPBS1",
    "AtBSK1",
    "AtRIPK",
    "AtZRK1",
    "AtCARK1",
    "AtRBK1",
    "AtCRCK1",
    "AtPUB32",
    "At1g01540",
    "At2g45590",
    "At3g26700",
    "At1g80640",
    "At3g15890",
    "AtPBL28",
}

CANONICAL_LANDMARKS: set[str] = {
    "AtFLS2",
    "AtEFR",
    "OsXa21",
    "AtCERK1",
    "AtLYK5",
    "AtBAK1",
    "AtSOBIR1",
    "AtPEPR1",
    "AtWAK1",
    "FER",
    "DORN1",
    "LORE",
    "AtCRK2",
    "SNC4",
    "Stb6",
    "Pi-d2",
    "IOS1",
    "SIF2",
    "AtBIR2",
    "SlCORE",
    "AtBRI1",
    "AtCLV1",
    "AtGSO1",
    "AtFEI1",
    "AtPRK6",
    "AtSUB",
    "AtTMK1",
    "AtPERK1",
    "AtACR4",
    "BoSRK6",
    "AtEMS1",
    "MpTDR",
    # Conserved plant RLCK landmarks
    "AtBIK1",
    "AtPBL1",
    "AtPBL19",
    "AtRIPK",
    "AtPCRK1",
    "AtCST",
    "AtPBS1",
    "AtPBL27",
    "AtCDG1",
    "AtBSK1",
    "AtBSK3",
    "AtBSK5",
    "AtZRK1",
    "AtCARK1",
    "AtRBK1",
    "AtCRCK1",
    "AtPUB32",
    "At1g01540",
    "At2g45590",
    "At3g26700",
    "At1g80640",
    "At3g15890",
    "AtPBL28",
}

SECONDARY_LANDMARKS: set[str] = {
    "AtMIK2",
    "OsCERK1",
    "AcSCORE",
    "SlFLS3",
    "OsFLS2",
    "ANX1",
    "RFO3",
    "SRF3",
    "Xa3/Xa26",
}

LANDMARK_PRIORITY: set[str] = FLAGSHIP_LANDMARKS | CANONICAL_LANDMARKS | SECONDARY_LANDMARKS


def _landmark_tier(label: str, scope: str) -> int:
    """Rank reference tips for non-overlapping callout placement (0 = highest)."""
    if label in FLAGSHIP_LANDMARKS:
        return 0
    if (
        label in CANONICAL_LANDMARKS
        or label in SECONDARY_LANDMARKS
        or scope in ("NonPRR_Reference", "RLCK_Reference")
    ):
        return 1
    return 2


def _load_metadata(path: Path) -> dict[str, dict[str, str]]:
    with path.open("r", encoding="utf-8") as fh:
        return {row["tip_id"]: row for row in csv.DictReader(fh, delimiter="\t")}


def _build_species_palette(metadata: dict[str, dict[str, str]]) -> dict[str, str]:
    """Assign consistent colors to every query species present in metadata."""
    palette: dict[str, str] = {}
    fallback_idx = 0
    for row in metadata.values():
        scope = row.get("dataset_scope", "Proteome")
        src = row.get("source", "")
        if scope != "Proteome" or not src or src in (
            "RefPlantPRR",
            "Developmental_Reference",
            "RLCK_Reference",
            "Unknown",
        ):
            continue
        if src in palette:
            continue
        if src in KNOWN_SPECIES_COLORS:
            palette[src] = KNOWN_SPECIES_COLORS[src]
        else:
            palette[src] = FALLBACK_SPECIES_PALETTE[fallback_idx % len(FALLBACK_SPECIES_PALETTE)]
            fallback_idx += 1
    return palette


def write_itol_files(
    metadata: dict[str, dict[str, str]],
    out_dir: Path,
    species_colors: dict[str, str],
) -> None:
    """Export iTOL annotation strip and symbol files alongside plotted figures."""
    out_dir.mkdir(parents=True, exist_ok=True)

    sp_names = list(species_colors.keys())
    sp_cols = [species_colors[s] for s in sp_names]
    with (out_dir / "itol_species.txt").open("w", encoding="utf-8") as fh:
        fh.write("DATASET_COLORSTRIP\nSEPARATOR TAB\nDATASET_LABEL\tQuery_Species\nCOLOR\t#155774\n")
        if sp_names:
            fh.write("LEGEND_TITLE\tQuery Species\n")
            fh.write("LEGEND_SHAPES\t" + "\t".join(["1"] * len(sp_names)) + "\n")
            fh.write("LEGEND_COLORS\t" + "\t".join(sp_cols) + "\n")
            fh.write("LEGEND_LABELS\t" + "\t".join(sp_names) + "\n")
        fh.write("DATA\n")
        for tid, row in metadata.items():
            src = row.get("source", "")
            if src in species_colors:
                fh.write(f"{tid}\t{species_colors[src]}\t{src}\n")

    with (out_dir / "itol_ref_scope.txt").open("w", encoding="utf-8") as fh:
        fh.write("DATASET_COLORSTRIP\nSEPARATOR TAB\nDATASET_LABEL\tReference_Scope\nCOLOR\t#C93B2B\n")
        fh.write("LEGEND_TITLE\tReference Scope\n")
        fh.write("LEGEND_SHAPES\t1\t1\t1\n")
        fh.write("LEGEND_COLORS\t#C93B2B\t#7E22CE\t#0F766E\n")
        fh.write("LEGEND_LABELS\tCore_PRR (Immune PRR)\tNonPRR_Reference (Dev/Hormone)\tRLCK_Reference (Cytoplasmic Kinase)\n")
        fh.write("DATA\n")
        for tid, row in metadata.items():
            scope = row.get("dataset_scope", "")
            if scope == "Core_PRR":
                fh.write(f"{tid}\t#C93B2B\tCore_PRR\n")
            elif scope == "NonPRR_Reference":
                fh.write(f"{tid}\t#7E22CE\tNonPRR_Reference\n")
            elif scope == "RLCK_Reference":
                fh.write(f"{tid}\t#0F766E\tRLCK_Reference\n")

    used_ectos = sorted({row.get("ectodomain_type", "Other") for row in metadata.values()})
    with (out_dir / "itol_ectodomain.txt").open("w", encoding="utf-8") as fh:
        fh.write("DATASET_COLORSTRIP\nSEPARATOR TAB\nDATASET_LABEL\tEctodomain_Type\nCOLOR\t#009E73\n")
        fh.write("LEGEND_TITLE\tEctodomain Type\n")
        fh.write("LEGEND_SHAPES\t" + "\t".join(["1"] * len(used_ectos)) + "\n")
        fh.write("LEGEND_COLORS\t" + "\t".join(ECTO_COLORS.get(e, "#A9C3D1") for e in used_ectos) + "\n")
        fh.write("LEGEND_LABELS\t" + "\t".join(used_ectos) + "\n")
        fh.write("DATA\n")
        for tid, row in metadata.items():
            ecto = row.get("ectodomain_type", "Other")
            fh.write(f"{tid}\t{ECTO_COLORS.get(ecto, '#A9C3D1')}\t{ecto}\n")

    used_kins = [k for k in KINASE_TYPE_ORDER if any((r.get("kinase_type") or "Unknown") == k for r in metadata.values())]
    if not used_kins:
        used_kins = ["Unknown"]
    with (out_dir / "itol_kinase_type.txt").open("w", encoding="utf-8") as fh:
        fh.write("DATASET_COLORSTRIP\nSEPARATOR TAB\nDATASET_LABEL\tKinase_Type\nCOLOR\t#525E6B\n")
        fh.write("LEGEND_TITLE\tKinase Type\n")
        fh.write("LEGEND_SHAPES\t" + "\t".join(["1"] * len(used_kins)) + "\n")
        fh.write("LEGEND_COLORS\t" + "\t".join(KINASE_TYPE_COLORS.get(k, "#EAEFF4") for k in used_kins) + "\n")
        fh.write("LEGEND_LABELS\t" + "\t".join(used_kins) + "\n")
        fh.write("DATA\n")
        for tid, row in metadata.items():
            ktype = row.get("kinase_type") or "Unknown"
            fh.write(f"{tid}\t{KINASE_TYPE_COLORS.get(ktype, '#EAEFF4')}\t{ktype}\n")

    used_classes = [
        k for k in RECEPTOR_CLASS_ORDER if any((r.get("receptor_class") or "RLK") == k for r in metadata.values())
    ]
    if len(used_classes) >= 2:
        with (out_dir / "itol_receptor_class.txt").open("w", encoding="utf-8") as fh:
            fh.write("DATASET_COLORSTRIP\nSEPARATOR TAB\nDATASET_LABEL\tReceptor_Class\nCOLOR\t#155774\n")
            fh.write("LEGEND_TITLE\tReceptor Class\n")
            fh.write("LEGEND_SHAPES\t" + "\t".join(["1"] * len(used_classes)) + "\n")
            fh.write("LEGEND_COLORS\t" + "\t".join(RECEPTOR_CLASS_COLORS.get(k, "#969EA8") for k in used_classes) + "\n")
            fh.write("LEGEND_LABELS\t" + "\t".join(used_classes) + "\n")
            fh.write("DATA\n")
            for tid, row in metadata.items():
                rclass = row.get("receptor_class") or "RLK"
                col = RECEPTOR_CLASS_COLORS.get(rclass, "#969EA8")
                fh.write(f"{tid}\t{col}\t{rclass}\n")

    with (out_dir / "itol_refplantprr_highlights.txt").open("w", encoding="utf-8") as fh:
        fh.write("DATASET_SYMBOL\nSEPARATOR TAB\nDATASET_LABEL\tRefPlantPRR_vs_Developmental\nCOLOR\t#C93B2B\n")
        fh.write("MAXIMUM_SIZE\t10\nDATA\n")
        for tid, row in metadata.items():
            scope = row.get("dataset_scope", "")
            lbl = row.get("ref_label", tid)
            if scope == "Core_PRR":
                fh.write(f"{tid}\t2\t8\t#C93B2B\t1\t1.0\t{lbl}\n")
            elif scope == "NonPRR_Reference":
                fh.write(f"{tid}\t3\t10\t#7E22CE\t1\t1.0\t{lbl}\n")
            elif scope == "RLCK_Reference":
                fh.write(f"{tid}\t4\t8\t#0F766E\t1\t1.0\t{lbl}\n")


def _load_and_root_toytree(tree_path: Path):
    """Midpoint root and ladderize via Biopython, enforcing exact branch-length and tip invariance."""
    from Bio import Phylo
    import toytree

    bio_tr = Phylo.read(str(tree_path), "newick")
    orig_bls = [
        float(cl.branch_length) if cl.branch_length is not None else 0.0
        for cl in bio_tr.find_clades()
        if cl is not bio_tr.root
    ]
    orig_tips = {t.name for t in bio_tr.get_terminals() if t.name}

    try:
        bio_tr.root_at_midpoint()
    except Exception:
        pass
    bio_tr.ladderize()

    buf = io.StringIO()
    Phylo.write(bio_tr, buf, "newick", format_branch_length="%.12g")
    tt = toytree.tree(buf.getvalue())

    after_total = sum(float(n.dist) for n in tt if not n.is_root())
    before_total = sum(orig_bls)
    if not math.isclose(after_total, before_total, rel_tol=1e-7, abs_tol=1e-6):
        raise ValueError(f"Branch length invariance check failed: {before_total} vs {after_total}")
    if orig_tips and set(tt.get_tip_labels()) != orig_tips:
        raise ValueError("Tree tip set changed after rooting/ladderization.")
    return tt


def _extract_node_support(node) -> float:
    """Parse numeric support from either node.support or internal node.name (FastTree float)."""
    if not math.isnan(node.support):
        return float(node.support)
    raw = (node.name or "").strip()
    if raw:
        try:
            return float(raw)
        except ValueError:
            return math.nan
    return math.nan


def _select_callout_items(
    highlight_tips: list[tuple[int, float, float, str, str, float, float]],
    min_sep: float,
) -> list[tuple[float, str, str, float, float]]:
    """Select well-separated callout items prioritizing NonPRR_Reference and key landmarks."""
    ordered = sorted(highlight_tips, key=lambda item: (item[0], item[1]))
    placed: list[float] = []
    selected: list[tuple[float, str, str, float, float]] = []
    for _tier, _sort_key, pos, label, scope, tx, ty in ordered:
        if all(abs(pos - pa) >= min_sep for pa in placed):
            placed.append(pos)
            selected.append((pos, label, scope, tx, ty))
    return selected


def _draw_legend_block(
    axes,
    *,
    x0: float,
    y_top: float,
    dy: float,
    title: str,
    items: list[tuple[str, str, str, bool]],
    box_w: float,
    box_h: float,
    x_text_offset: float,
    fontsize: float = 8.0,
    title_fontsize: float = 9.0,
) -> float:
    """Draw a compact, borderless vertical legend block on toyplot axes; return bottom y."""
    axes.text(
        x0,
        y_top,
        html.escape(title),
        style={
            "font-family": "Helvetica",
            "font-size": f"{title_fontsize}px",
            "font-weight": "bold",
            "fill": "#111111",
            "text-anchor": "start",
        },
        annotation=True,
    )
    y = y_top - dy * 1.15
    for lbl, col, shape, is_italic in items:
        if shape != "rect":
            m_sz = 4.0 if col == "#22272E" else 6.0
            axes.scatterplot(
                x0 + box_w * 0.5,
                y,
                marker=shape,
                size=m_sz,
                color=col,
                mstyle={"stroke": "#FFFFFF", "stroke-width": 0.65},
            )
        else:
            border = "#C3CBD6" if col.upper() in ("#EAEFF4", "#FFFFFF", "#F1F5F9") else "none"
            axes.rectangle(
                x0,
                x0 + box_w,
                y - box_h * 0.5,
                y + box_h * 0.5,
                color=col,
                style={"stroke": border, "stroke-width": 0.4} if border != "none" else None,
            )
        txt = f"<i>{html.escape(lbl)}</i>" if is_italic else html.escape(lbl)
        axes.text(
            x0 + x_text_offset,
            y,
            txt,
            style={
                "font-family": "Helvetica",
                "font-size": f"{fontsize}px",
                "fill": "#22272E",
                "text-anchor": "start",
                "-toyplot-vertical-align": "middle",
            },
            annotation=True,
        )
        y -= dy
    return y


def _emit_merged_column_rects(axes, x0: float, x1: float, y_colors: list[tuple[float, str]]) -> None:
    """Merge consecutive y-sorted tip colors into run-length rectangles and outline with #C3CBD6."""
    if not y_colors:
        return
    ordered = sorted(y_colors, key=lambda item: item[0])
    run_y0, run_col = ordered[0]
    run_y1 = run_y0
    for y_val, col in ordered[1:]:
        if col == run_col and abs(y_val - run_y1 - 1.0) < 1e-6:
            run_y1 = y_val
        else:
            axes.rectangle(x0, x1, run_y0 - 0.5, run_y1 + 0.5, color=run_col, style={"stroke": "none"})
            run_y0 = y_val
            run_y1 = y_val
            run_col = col
    axes.rectangle(x0, x1, run_y0 - 0.5, run_y1 + 0.5, color=run_col, style={"stroke": "none"})

    y_min = ordered[0][0] - 0.5
    y_max = ordered[-1][0] + 0.5
    axes.plot(
        [x0, x1, x1, x0, x0],
        [y_min, y_min, y_max, y_max, y_min],
        color="#C3CBD6",
        style={"stroke-width": 0.4},
    )


def _export_canvas(
    canvas,
    out_png: Path,
    out_pdf: Path,
    out_svg: Path,
    dpi: int = 300,
) -> None:
    """Export toyplot canvas cleanly with white background to SVG, vector PDF (reportlab), and PNG (pypdfium2)."""
    import pypdfium2
    import toyplot.pdf
    import toyplot.svg

    out_png.parent.mkdir(parents=True, exist_ok=True)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    out_svg.parent.mkdir(parents=True, exist_ok=True)

    canvas.style["background-color"] = "#FFFFFF"
    toyplot.svg.render(canvas, str(out_svg))
    toyplot.pdf.render(canvas, str(out_pdf))

    doc = pypdfium2.PdfDocument(str(out_pdf))
    try:
        img = doc[0].render(scale=dpi / 72.0, fill_color=(255, 255, 255, 255)).to_pil()
        img.save(out_png, dpi=(dpi, dpi))
    finally:
        doc.close()


def _plot_rectangular(
    tt,
    metadata: dict[str, dict[str, str]],
    species_colors: dict[str, str],
    out_png: Path,
    out_pdf: Path,
    svg_path: Path,
) -> dict[str, int]:
    """Render rectangular toytree figure with multi-column tracks, distinct reference callouts, and compact legends."""
    import numpy as np
    import toyplot

    n_tips = tt.ntips
    tree_h = float(tt.treenode.height) or 1.0

    present_classes = {(metadata.get(n.name or "", {}).get("receptor_class") or "RLK") for n in tt[:n_tips]}
    has_rlk = "RLK" in present_classes
    show_class = len(present_classes) >= 2
    show_ecto = has_rlk

    width_px = 780
    if n_tips > 3000:
        height_px = 1800
    elif n_tips > 800:
        height_px = 1400
    else:
        height_px = max(500, min(1100, int(n_tips * 28.0)))

    canvas = toyplot.Canvas(width=width_px, height=height_px, style={"background-color": "#FFFFFF"})
    axes = canvas.cartesian(
        bounds=(22, width_px - 22, 38, height_px - 22),
        margin=0,
    )
    axes.show = False

    _, _, mark = tt.draw(
        axes=axes,
        layout="r",
        edge_type="p",
        edge_colors="#525E6B",
        edge_widths=0.32 if n_tips > 3000 else (0.55 if n_tips > 400 else 0.9),
        tip_labels=False,
        scale_bar=False,
        padding=0.0,
        xbaseline=0.0,
    )

    sup_mask = np.zeros(tt.nnodes, dtype=bool)
    for idx in range(tt.ntips, tt.nnodes - 1):
        val = _extract_node_support(tt[idx])
        if not math.isnan(val) and val >= 0.95:
            sup_mask[idx] = True
    n_sup = int(sup_mask.sum())
    if n_sup > 0:
        sup_size = 1.5 if n_tips > 3000 else (2.0 if n_tips > 300 else 3.4)
        tt.annotate.add_node_markers(
            axes,
            marker="o",
            size=sup_size,
            color="#22272E",
            mask=sup_mask,
            style={"stroke": "#FFFFFF", "stroke-width": 0.35},
        )

    coords = mark.ntable
    has_refs = any(
        metadata.get(tt[i].name or "", {}).get("dataset_scope") in ("Core_PRR", "NonPRR_Reference", "RLCK_Reference")
        for i in range(n_tips)
    )
    col_x_start = tree_h * (0.175 if has_refs else 0.16)
    w_sp = tree_h * 0.042
    gap_c = tree_h * 0.012
    w_cls = tree_h * 0.036
    w_kin = tree_h * 0.042
    w_ec = tree_h * 0.052

    x_sp0, x_sp1 = col_x_start, col_x_start + w_sp
    cur_x = x_sp1 + gap_c
    if show_class:
        x_cls0, x_cls1 = cur_x, cur_x + w_cls
        cur_x = x_cls1 + gap_c
    else:
        x_cls0 = x_cls1 = 0.0
    x_kin0, x_kin1 = cur_x, cur_x + w_kin
    cur_x = x_kin1 + gap_c
    if show_ecto:
        x_ec0, x_ec1 = cur_x, cur_x + w_ec
        track_right = x_ec1
    else:
        x_ec0 = x_ec1 = 0.0
        track_right = x_kin1

    sp_counts: Counter[str] = Counter()
    scope_counts: Counter[str] = Counter()
    class_counts: Counter[str] = Counter()
    kin_counts: Counter[str] = Counter()
    ec_counts: Counter[str] = Counter()

    core_mask = np.zeros(tt.nnodes, dtype=bool)
    dev_mask = np.zeros(tt.nnodes, dtype=bool)
    rlck_mask = np.zeros(tt.nnodes, dtype=bool)
    highlight_tips: list[tuple[int, float, float, str, str, float, float]] = []

    sp_rows: list[tuple[float, str]] = []
    cls_rows: list[tuple[float, str]] = []
    kin_rows: list[tuple[float, str]] = []
    ec_rows: list[tuple[float, str]] = []

    for idx in range(n_tips):
        tid = tt[idx].name or ""
        row = metadata.get(tid, {})
        src = row.get("source", "Unknown")
        scope = row.get("dataset_scope", "Proteome")
        rclass = row.get("receptor_class") or "RLK"
        ktype = row.get("kinase_type") or "Unknown"
        ecto = row.get("ectodomain_type", "Other")
        label = row.get("ref_label") or tid

        sp_counts[src] += 1
        scope_counts[scope] += 1
        class_counts[rclass] += 1
        kin_counts[ktype] += 1
        ec_counts[ecto] += 1

        tx, ty = float(coords[idx, 0]), float(coords[idx, 1])
        sp_rows.append((ty, species_colors.get(src, "#EAEFF4")))
        if show_class:
            cls_rows.append((ty, RECEPTOR_CLASS_COLORS.get(rclass, "#969EA8")))
        kin_rows.append((ty, KINASE_TYPE_COLORS.get(ktype, "#EAEFF4")))
        if show_ecto:
            ec_rows.append((ty, ECTO_COLORS.get(ecto, "#A9C3D1")))

        if scope == "Core_PRR":
            core_mask[idx] = True
            highlight_tips.append((_landmark_tier(label, scope), -ty, ty, label, scope, tx, ty))
        elif scope == "NonPRR_Reference":
            dev_mask[idx] = True
            highlight_tips.append((_landmark_tier(label, scope), -ty, ty, label, scope, tx, ty))
        elif scope == "RLCK_Reference":
            rlck_mask[idx] = True
            highlight_tips.append((_landmark_tier(label, scope), -ty, ty, label, scope, tx, ty))

    _emit_merged_column_rects(axes, x_sp0, x_sp1, sp_rows)
    if show_class:
        _emit_merged_column_rects(axes, x_cls0, x_cls1, cls_rows)
    _emit_merged_column_rects(axes, x_kin0, x_kin1, kin_rows)
    if show_ecto:
        _emit_merged_column_rects(axes, x_ec0, x_ec1, ec_rows)

    ref_sz = 4.6 if n_tips > 3000 else (5.4 if n_tips > 300 else 6.2)
    if core_mask.any():
        tt.annotate.add_node_markers(
            axes,
            marker="o",
            size=ref_sz,
            color="#C93B2B",
            mask=core_mask,
            style={"stroke": "#FFFFFF", "stroke-width": 0.75},
        )
    if dev_mask.any():
        tt.annotate.add_node_markers(
            axes,
            marker="d",
            size=ref_sz + 0.4,
            color="#7E22CE",
            mask=dev_mask,
            style={"stroke": "#FFFFFF", "stroke-width": 0.75},
        )
    if rlck_mask.any():
        tt.annotate.add_node_markers(
            axes,
            marker="^",
            size=ref_sz + 0.4,
            color="#0F766E",
            mask=rlck_mask,
            style={"stroke": "#FFFFFF", "stroke-width": 0.75},
        )

    min_sep_y = max(0.8, n_tips / 105.0)
    callout_items = _select_callout_items(highlight_tips, min_sep=min_sep_y)
    lbl_x = col_x_start - tree_h * 0.012
    for _y_pos, label, scope, tx, ty in callout_items:
        if scope == "NonPRR_Reference":
            line_col, text_col, fw, l_op = "#7E22CE", "#6B21A8", "bold", 0.80
        elif scope == "RLCK_Reference":
            line_col, text_col, fw, l_op = "#0F766E", "#0F766E", "bold", 0.80
        else:
            line_col, text_col, l_op = "#C93B2B", "#B91C1C", 0.78
            fw = "bold" if label in CANONICAL_LANDMARKS else "normal"
        if tx < lbl_x - tree_h * 0.008:
            axes.plot(
                [tx, lbl_x - tree_h * 0.006],
                [ty, ty],
                color=line_col,
                style={"stroke-width": 0.75, "stroke-dasharray": "1.8,2.0", "stroke-opacity": l_op},
            )
        axes.text(
            lbl_x,
            ty,
            html.escape(label),
            style={
                "font-family": "Helvetica",
                "font-size": "8.6px",
                "font-weight": fw,
                "fill": text_col,
                "text-anchor": "end",
                "-toyplot-vertical-align": "middle",
            },
            annotation=True,
        )

    top_pad = max(0.85, n_tips * 0.044)
    bot_pad = max(0.9, n_tips * 0.032)

    hdr_y = (n_tips - 0.5) + max(0.18, n_tips * 0.006)
    hdr_style = {
        "font-family": "Helvetica",
        "font-size": "8.0px",
        "font-weight": "bold",
        "fill": "#111111",
        "text-anchor": "start",
    }
    axes.text((x_sp0 + x_sp1) * 0.5, hdr_y, "Species", angle=35, style=hdr_style, annotation=True)
    if show_class:
        axes.text((x_cls0 + x_cls1) * 0.5, hdr_y, "Receptor class", angle=35, style=hdr_style, annotation=True)
    axes.text((x_kin0 + x_kin1) * 0.5, hdr_y, "Kinase type", angle=35, style=hdr_style, annotation=True)
    if show_ecto:
        axes.text((x_ec0 + x_ec1) * 0.5, hdr_y, "Ectodomain", angle=35, style=hdr_style, annotation=True)

    sp_items = [(sp, col, "rect", True) for sp, col in species_colors.items()]
    if scope_counts["Core_PRR"] > 0:
        sp_items.append(("Immune PRR reference", "#C93B2B", "o", False))
    if scope_counts["NonPRR_Reference"] > 0:
        sp_items.append(("Developmental RLK reference", "#7E22CE", "d", False))
    if scope_counts["RLCK_Reference"] > 0:
        sp_items.append(("RLCK reference", "#0F766E", "^", False))
    if n_sup > 0:
        sp_items.append(("SH-like support >= 0.95", "#22272E", "o", False))

    cls_labels = {"Soluble_or_Truncated_RLK": "Soluble / truncated RLK"}
    ec_labels = {"Other_Ectodomain": "Other ectodomain"}
    cls_items = (
        [
            (cls_labels.get(k, k), RECEPTOR_CLASS_COLORS[k], "rect", False)
            for k in RECEPTOR_CLASS_ORDER
            if class_counts[k] > 0
        ]
        if show_class
        else []
    )
    extra_kins = sorted(k for k in kin_counts if k not in KINASE_TYPE_ORDER and kin_counts[k] > 0)
    kin_items = [
        (k, KINASE_TYPE_COLORS.get(k, "#EAEFF4"), "rect", False)
        for k in (*KINASE_TYPE_ORDER, *extra_kins)
        if kin_counts[k] > 0
    ]
    extra_ectos = sorted(k for k in ec_counts if k not in ECTO_ORDER and ec_counts[k] > 0)
    ec_items = (
        [
            (ec_labels.get(k, k), ECTO_COLORS.get(k, "#A9C3D1"), "rect", False)
            for k in (*ECTO_ORDER, *extra_ectos)
            if ec_counts[k] > 0
        ]
        if show_ecto
        else []
    )

    n_blocks = (
        (1 if sp_items else 0)
        + (1 if cls_items else 0)
        + (1 if kin_items else 0)
        + (1 if ec_items else 0)
    )
    total_rows = len(sp_items) + len(cls_items) + len(kin_items) + len(ec_items) + max(1, n_blocks) * 2.0
    avail_px = height_px - 60.0
    row_px = min(14.5, max(10.5, avail_px / max(1.0, total_rows)))
    y_span = (n_tips - 1.0) + top_pad + bot_pad
    dy = y_span * (row_px / max(1.0, avail_px))

    leg_x = track_right + tree_h * 0.065
    box_w = tree_h * 0.036
    box_h = dy * 0.56
    text_off = box_w + tree_h * 0.015
    cur_y = (n_tips - 0.5) - dy * 0.2
    leg_fs = 7.8 if row_px >= 12.0 else 7.2

    if sp_items:
        cur_y = _draw_legend_block(
            axes,
            x0=leg_x,
            y_top=cur_y,
            dy=dy,
            title="Species & References",
            items=sp_items,
            box_w=box_w,
            box_h=box_h,
            x_text_offset=text_off,
            fontsize=leg_fs,
        )
        cur_y -= dy * 0.65
    if cls_items:
        cur_y = _draw_legend_block(
            axes,
            x0=leg_x,
            y_top=cur_y,
            dy=dy,
            title="Receptor Class",
            items=cls_items,
            box_w=box_w,
            box_h=box_h,
            x_text_offset=text_off,
            fontsize=leg_fs,
        )
        cur_y -= dy * 0.65
    if kin_items:
        cur_y = _draw_legend_block(
            axes,
            x0=leg_x,
            y_top=cur_y,
            dy=dy,
            title="Kinase Type",
            items=kin_items,
            box_w=box_w,
            box_h=box_h,
            x_text_offset=text_off,
            fontsize=leg_fs,
        )
        cur_y -= dy * 0.65
    if ec_items:
        _draw_legend_block(
            axes,
            x0=leg_x,
            y_top=cur_y,
            dy=dy,
            title="Ectodomain",
            items=ec_items,
            box_w=box_w,
            box_h=box_h,
            x_text_offset=text_off,
            fontsize=leg_fs,
        )

    scale_val = 0.5 if tree_h >= 1.0 else (0.2 if tree_h >= 0.4 else 0.1)
    sx0, sx1 = -tree_h, -tree_h + scale_val
    sy = -bot_pad * 0.48
    tick_h = bot_pad * 0.14
    axes.plot([sx0, sx1], [sy, sy], color="#111111", style={"stroke-width": 1.2})
    axes.plot([sx0, sx0], [sy - tick_h, sy + tick_h], color="#111111", style={"stroke-width": 1.0})
    axes.plot([sx1, sx1], [sy - tick_h, sy + tick_h], color="#111111", style={"stroke-width": 1.0})
    axes.text(
        (sx0 + sx1) * 0.5,
        sy - tick_h * 1.4,
        f"{scale_val:g}",
        style={
            "font-family": "Helvetica",
            "font-size": "8.0px",
            "fill": "#111111",
            "text-anchor": "middle",
            "-toyplot-vertical-align": "top",
        },
        annotation=True,
    )

    axes.x.domain.min = -tree_h * 1.03
    axes.x.domain.max = track_right + tree_h * 0.74
    axes.y.domain.min = -bot_pad
    axes.y.domain.max = (n_tips - 0.5) + top_pad

    _export_canvas(canvas, out_png, out_pdf, svg_path, dpi=300)
    return {
        "n_tips": n_tips,
        "n_labels": len(callout_items),
        "n_dev": sum(1 for _, _, sc, _, _ in callout_items if sc == "NonPRR_Reference"),
        "n_rlck_ref": sum(1 for _, _, sc, _, _ in callout_items if sc == "RLCK_Reference"),
        "n_sup": n_sup,
    }


def plot_rlk_tree(
    tree_path: Path,
    meta_path: Path,
    out_png: Path,
    out_pdf: Path,
    out_itol_dir: Path,
    out_svg: Path | None = None,
    style: str = "rectangular",
) -> dict[str, int]:
    """Render an annotated rectangular RLK/RLCK phylogeny via toytree and write iTOL annotation files."""
    if style != "rectangular":
        raise ValueError(f"Unsupported plot style {style!r}; only 'rectangular' is supported.")

    tt = _load_and_root_toytree(tree_path)
    metadata = _load_metadata(meta_path)
    species_colors = _build_species_palette(metadata)
    write_itol_files(metadata, out_itol_dir, species_colors)
    svg_path = out_svg or out_pdf.with_suffix(".svg")
    return _plot_rectangular(tt, metadata, species_colors, out_png, out_pdf, svg_path)


def plot_kinase_length_histogram(
    stats_tsv: Path,
    min_kinase_len: int,
    out_png: Path,
    out_pdf: Path | None = None,
    out_svg: Path | None = None,
) -> dict[str, dict[str, int]]:
    """Plot pre-filter query kinase length histograms showing kept vs excluded counts by class."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    lengths_by_cls: dict[str, list[int]] = {}
    species_set: set[str] = set()
    with stats_tsv.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            klen = int(row["kinase_len"])
            rcls = (row.get("receptor_class") or "RLK").strip() or "RLK"
            lengths_by_cls.setdefault(rcls, []).append(klen)
            if row.get("species"):
                species_set.add(row["species"])

    ordered_classes = [c for c in RECEPTOR_CLASS_ORDER if lengths_by_cls.get(c)]
    for c in sorted(lengths_by_cls):
        if c not in ordered_classes and lengths_by_cls[c]:
            ordered_classes.append(c)

    if not ordered_classes:
        return {}

    n_panels = len(ordered_classes)
    fig, axes = plt.subplots(1, n_panels, figsize=(6.8 * n_panels, 4.8), dpi=250, squeeze=False)
    summary: dict[str, dict[str, int]] = {}

    for idx, rcls in enumerate(ordered_classes):
        ax = axes[0, idx]
        arr = sorted(lengths_by_cls[rcls])
        total = len(arr)
        kept = [x for x in arr if min_kinase_len <= 0 or x >= min_kinase_len]
        excluded = [x for x in arr if min_kinase_len > 0 and x < min_kinase_len]
        summary[rcls] = {"total": total, "kept": len(kept), "excluded": len(excluded)}

        p99 = arr[min(total - 1, int(total * 0.99))]
        x_max = max(380, int(((p99 + 49) // 10) * 10))
        x_min = max(80, ((arr[0] // 10) * 10))
        edges = list(range(x_min, x_max + 11, 10))

        kept_col = RECEPTOR_CLASS_COLORS.get(rcls, "#155774")
        excl_col = "#F87171"

        kept_clip = [min(x, x_max - 1) for x in kept]
        excl_clip = [min(x, x_max - 1) for x in excluded]

        if min_kinase_len > 0:
            ax.axvspan(x_min, min_kinase_len, color="#FEE2E2", alpha=0.55, zorder=0)
            ax.hist(excl_clip, bins=edges, color=excl_col, edgecolor="white", linewidth=0.5, zorder=2)
        ax.hist(kept_clip, bins=edges, color=kept_col, edgecolor="white", linewidth=0.5, zorder=2)

        if min_kinase_len > 0:
            ax.axvline(min_kinase_len, color="#DC2626", linestyle="--", linewidth=1.6, zorder=3)

        med = arr[total // 2]
        n_over = sum(1 for x in arr if x > x_max)
        kept_pct = (100.0 * len(kept) / total) if total else 0.0
        excl_pct = (100.0 * len(excluded) / total) if total else 0.0
        info_lines = [
            f"Total: {total:,}",
            f"Kept (>= {min_kinase_len} aa): {len(kept):,} ({kept_pct:.1f}%)"
            if min_kinase_len > 0
            else f"Kept (no cutoff): {len(kept):,} (100.0%)",
            f"Excluded (< {min_kinase_len} aa): {len(excluded):,} ({excl_pct:.1f}%)"
            if min_kinase_len > 0
            else "Excluded: 0 (0.0%)",
            f"Median: {med} aa | Range: {arr[0]}–{arr[-1]} aa",
        ]
        if n_over > 0:
            info_lines.append(f"Clipped > {x_max} aa: {n_over}")
        ax.text(
            0.03,
            0.96,
            "\n".join(info_lines),
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8.2,
            color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#CBD5E1", alpha=0.94),
            zorder=4,
        )

        handles = [Patch(facecolor=kept_col, label=f"Kept {rcls} (n={len(kept):,})")]
        if min_kinase_len > 0:
            handles.append(Patch(facecolor=excl_col, label=f"Excluded <{min_kinase_len} aa (n={len(excluded):,})"))
        ax.legend(handles=handles, loc="upper right", fontsize=8.0, frameon=True, edgecolor="#CBD5E1")

        ax.set_title(f"{rcls} Kinase Domain Length Distribution", fontsize=10.8, fontweight="bold", pad=8)
        ax.set_xlabel("Extracted kinase domain length (aa, 10-aa bins)", fontsize=9.2)
        ax.set_ylabel("Gene count", fontsize=9.2)
        ax.set_xlim(x_min, x_max)
        ax.grid(axis="y", alpha=0.25, linestyle=":")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    sp_note = f"{len(species_set)} query species" if species_set else "Query dataset"
    cutoff_note = f"--min-kinase-len {min_kinase_len} aa" if min_kinase_len > 0 else "No length cutoff"
    fig.suptitle(
        f"Kinase Domain Length Filtering Summary ({sp_note} | {cutoff_note})",
        fontsize=12.0,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=250, bbox_inches="tight")
    if out_pdf is not None:
        out_pdf.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_pdf, bbox_inches="tight")
    if out_svg is not None:
        out_svg.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_svg, bbox_inches="tight")
    plt.close(fig)
    return summary
