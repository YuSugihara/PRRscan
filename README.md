# PRRscan

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YuSugihara/PRRscan/blob/main/notebooks/PRRscan_Colab.ipynb)

Evidence-driven extraction, classification, and phylogenetic visualization of plant cell-surface receptors (**PRR / RLK / RLCK / RLP / GPI-PRR**) from proteome FASTA files.

![PRRscan Workflow](docs/prrscan_workflow_v0.2.png)

## Architecture

PRRscan separates sequence evidence extraction from rule-based receptor classification (see [docs/pipeline_architecture.md](docs/pipeline_architecture.md)):

- **Layer 1 (Feature Extraction)**:
  - `pyhmmer` scans against 49 CC0 Pfam-A receptor/kinase/exclusion HMMs ([`data/hmms/pfam_prr_subset.hmm`](data/hmms/pfam_prr_subset.hmm)) and optional 156 MIT-licensed iTAK/Lehti-Shiu plant kinase subfamily HMMs (`Plant_Pkinase_fam.hmm`).
  - Pluggable membrane topology via **TMbed** (default, local ProtT5 weights, Apple MPS / CUDA / CPU), `--fast-topology` class-invariant acceleration, or external `.3line` / DeepTMHMM2 / Phobius topology files (`--topology-backend external`).
  - Pure-Python C-terminal GPI-anchor screening separates `GPI-PRR` from `Secreted_Ectodomain`.
- **Layer 2 (Topology Integration & Motif Typing)**:
  - Reconciles ectodomain / transmembrane / intracellular kinase orientation, extracts kinase and ectodomain sequences, and detects conserved kinase catalytic motifs (`VAIK` / `HxD` / `DFG` -> `RD`, `non-RD`, `Pseudokinase`, `Unknown`).
- **Layer 3 (Declarative Classifier)**:
  - YAML-driven rules (`src/prrscan/data/rules.yaml`) assign `RLK`, `RLCK`, `Soluble_or_Truncated_RLK`, `RLP`, `GPI-PRR`, `Secreted_Ectodomain`, or `Other`.
- **Phylogenetics (`prrscan phylo`)**:
  - Builds kinase-domain alignments (`FAMSA`) and approximate-ML trees (`VeryFastTree` / `FastTree`), computes patristic distances to reference PRRs/RLCKs (`patristic_homologs.tsv`), exports 5-6 iTOL annotation tracks, plots pre-filter kinase length distributions, and renders publication-ready rectangular phylogenies via `toytree` (`SVG`, `PDF`, `PNG`).

## Google Colab

No local GPU? Run `prrscan scan` and `prrscan phylo` directly in your browser on a free **Colab T4 GPU** using [`notebooks/PRRscan_Colab.ipynb`](notebooks/PRRscan_Colab.ipynb):

- Upload a proteome FASTA (`.fa`, `.faa`, `.fasta`, or `.gz`) directly from your computer (run name is auto-derived from the filename).
- Runs full `prrscan scan` (TMbed on T4 GPU) and kinase phylogeny construction (`prrscan phylo`) out of the box.
- Renders summary tables and phylogenetic plots inline, and exports all outputs as a single `.zip` archive.

## Installation

Requires **Python >= 3.10**. Using [`uv`](https://docs.astral.sh/uv/) or `pip`:

```bash
# Core HMM + topology integration + classifier
pip install -e .

# With local TMbed membrane topology prediction
pip install -e ".[tmbed]"

# With phylogeny plotting (toytree + reportlab PDF + pypdfium2 PNG, no Ghostscript/R needed)
pip install -e ".[phylo]"

# Full setup including dev tests
pip install -e ".[tmbed,phylo,dev]"
```

For `prrscan phylo`, install external CLI binaries `famsa` and `VeryFastTree` (or `FastTree`) on `PATH` (for example via Bioconda):

```bash
conda install -c bioconda famsa veryfasttree
```

## HMM Setup

- `data/hmms/pfam_prr_subset.hmm` (49 CC0 Pfam-A HMMs) is bundled in the repository.
- Download and SHA256-verify the MIT-licensed iTAK `Plant_Pkinase_fam.hmm` (required for kinase subfamily annotation and `--fast-topology`):

```bash
python scripts/download_hmms.py
```

This writes `data/hmms/itak/Plant_Pkinase_fam.hmm`.

## Usage

### 1. Scan a Proteome (`prrscan scan`)

```bash
prrscan scan proteome.faa \
  --pfam-hmm data/hmms/pfam_prr_subset.hmm \
  --itak-hmm data/hmms/itak/Plant_Pkinase_fam.hmm \
  --fast-topology \
  --species "Arabidopsis thaliana" \
  --cpus 8 \
  --out-tsv results/Atha_prrscan.tsv
```

When `--no-summary` and `--no-fasta` are not set, `prrscan scan` writes:
- `*_prrscan.tsv` (compact 8-column PRR call table) & `*_prr_report.tsv` (20-column full report)
- `*_summary.tsv`, `*_summary.md`, `*_domains.tsv`, `*_excluded.tsv`, `*_run_info.json`
- `*_prr.fasta`, `*_kinase.fasta`, `*_ectodomain.fasta`, and `*_topology.3line.gz` cache

To reuse precomputed topology (`--topology-backend external`):

```bash
prrscan scan proteome.faa \
  --itak-hmm data/hmms/itak/Plant_Pkinase_fam.hmm \
  --topology-backend external \
  --topology-file results/Atha_prrscan_topology.3line.gz \
  --out-tsv results/Atha_prrscan.tsv
```

### 2. Build & Plot Kinase Phylogeny (`prrscan phylo`)

```bash
prrscan phylo \
  --query "Species A:A_kinase.fasta:A_prrscan.tsv" \
  --query "Species B:B_kinase.fasta:B_prrscan.tsv" \
  --ref-fasta RefPlantPRR_rlk_kinase.fasta \
  --ref-tsv RefPlantPRR_benchmark.tsv \
  --classes both \
  --min-kinase-len 150 \
  --style rectangular \
  --threads 8 \
  --out-dir results/phylo
```

To re-plot or recompute patristic homologs from an existing tree without re-running MSA/ML inference:

```bash
prrscan phylo \
  --existing-tree results/phylo/combined_rlk_kinase.nwk \
  --existing-metadata results/phylo/combined_rlk_metadata.tsv \
  --style rectangular \
  --out-dir results/phylo
```

## Testing

```bash
pytest -q
```

## Licenses & Data Sources

- **PRRscan**: GNU General Public License v3.0 ([`LICENSE`](LICENSE))
- **Pfam-A HMM subset**: CC0 1.0 Universal ([docs/hmm_sources.md](docs/hmm_sources.md))
- **iTAK `Plant_Pkinase_fam.hmm`**: MIT License ([`kentnf/iTAK`](https://github.com/kentnf/iTAK))
- **TMbed / ProtT5**: Apache-2.0 / MIT
