# PRRscan Pipeline Architecture (v0.2)

This document uses a compact Mermaid flowchart designed for clean vertical rendering in Obsidian **Pele** (`obsidianmd/pele`) and GitHub Markdown.

```mermaid
flowchart TD
    IN([Proteome FASTA]) --> PFAM["Layer 1a: Pfam-A Screen<br/>49 CC0 HMMs"]

    PFAM -->|Kinase+| ITAK["Layer 1b: iTAK Kinases<br/>156 Plant HMMs"]
    PFAM -->|Canonical Ecto, No Kinase| EPATH["RLP Candidate Path<br/>No Exclusions"]
    PFAM -.->|No Hit / Excluded| DROP["Skipped Pre-TMbed<br/>MAPK · NLR · F-box · WD40"]

    ITAK -->|RLK-Pelle| TMBED["Layer 1c: TMbed<br/>MPS w/ empty_cache()"]
    ITAK -.->|Non-RLK| DROP
    EPATH -->|--mode all / rlp| TMBED

    TMBED -->|SP+, TM-| GPI["C-term GPI Screen<br/>Hydrophobic Tail + ω"]
    TMBED --> L2["Layer 2: Integration<br/>Orientation & Motifs"]
    GPI --> L2

    L2 --> RLK["RLK<br/>Ecto + TM + KD"]
    L2 --> RLCK["RLCK<br/>No TM + KD"]
    L2 --> RLP["RLP<br/>Ecto + 1 TM, Short Tail"]
    L2 --> GPIPRR["GPI-PRR<br/>SP + Ecto + GPI"]
    L2 --> SEC["Secreted / Other<br/>e.g., PGIPs"]

    RLK --> PHY_IN["prrscan phylo<br/>--classes both · rlk · rlck"]
    RLCK --> PHY_IN
    PHY_IN --> PHY_TREE["FAMSA + VeryFastTree<br/>+ PRR / Dev / RLCK Markers"]
    PHY_TREE --> PHY_OUT["Rectangular Tree · iTOL<br/>Length Histogram · Homologs"]
```

### Stage Reference (v0.2)
- **Layer 1a (`Pfam-A`, 49 CC0 HMMs)**: `2` kinase (`PF00069`, `PF07714`), `39` ectodomains (incl. relaxed-filter `LysM*` `PF01476` at `T=7.0, domT=5.5, F1=F2=F3=0.1`, accepting `E<=1e-3` or Pfam `GA` `seq>=20.9, dom>=11.8` for RLP/GPI-PRR), and `8` RLP exclusion HMMs (`NB-ARC`, `TIR`, `RPW8`, `F-box`, `F-box-like`, `Extensin_2`, `PP2C`, `PA`); intracellular `Other_Ectodomain` hits (`WD40`, `RCC1`, `NHL`) and EGF-only non-WAK hits are also blocked from RLP/all non-kinase routing.
- **Layer 1b (`iTAK`, 156 HMMs)**: Selects top-bitscore plant kinase family (`RLK-Pelle_*` retained; `MAPK`/`CDPK`/`AGC`/`STE` filtered out before TMbed).
- **Layer 1c (`TMbed` & GPI)**: Native Apple MPS (`float16` ProtT5 + 5 CNNs with periodic `torch.mps.empty_cache()`), CUDA, CPU subprocess, or external `.3line`; `--mode {all, rlk, rlp}` routes only selected candidates. Pure-Python C-terminal GPI screen separates `GPI-PRR` (`OsCEBiP`, `LYM1/2/3`) from `Secreted_Ectodomain` (`PGIP1/2`, `Xa21D`, `CaMBL1`); ultra-short-tail single-pass TM RLPs such as `AtTMM` (`2 aa` cytoplasmic tail) remain a known TMbed `tm=0` boundary case.
- **Layer 2 & 3 (`rules.yaml`)**: Filters sub-canonical `<12 aa` TM micro-fragments when `>=2` TM helices are called (`short_tm_fragment_filtered`), enforces RLK orientation + `is_non_rlk_itak_kinase: false` Layer-3 guard (protecting `--no-prefilter` / external topology runs), enforces RLP single-pass TM + `cytoplasmic_tail <= 250 aa`, catalytic motif typing (`VAIK`/`HxD`/`DFG` → `RD`, `non-RD`, `Pseudokinase`, `Unknown`), and kinase/ectodomain FASTA slicing.
- **Downstream (`prrscan phylo`)**: Defaults to `--classes both` (`RLK + RLCK`, with `--classes rlk` and `--classes rlck` options), `--style rectangular`, and `--min-kinase-len 150`. Automatically exports `kinase_length_distribution.{tsv,png,pdf,svg}` and highlights bundled conserved `RLCK_Reference` landmarks (`AtBIK1`, `AtPBS1`, `AtBSK1`, `AtRIPK`, `AtZRK1`, `AtCARK1`, `AtRBK1`, `AtCRCK1`, `AtPUB32`, etc.) alongside `RefPlantPRR` and `Developmental_Reference`.
