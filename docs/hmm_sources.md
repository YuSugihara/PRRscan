# HMM Sources, Acquisition & Licensing Survey (Phase 0)

`PRRscan` avoids phylogenetic/training bias by **never** constructing custom HMMs from `RefPlantPRR`. Instead, Layer 1 relies exclusively on established, unbiased standard HMM libraries. Below is our Phase 0 audit of retrieval methods, licenses, and redistribution eligibility for `pip` / `bioconda` packaging.

---

## 1. Pfam-A Subset (EMBL-EBI InterPro)
- **Source / URL**: EMBL-EBI InterPro API (`https://www.ebi.ac.uk/interpro/api/entry/pfam/<PFXXXXX>?annotation=hmm`) or bulk FTP (`Pfam-A.hmm.gz`).
- **License**: **CC0 1.0 Universal (Public Domain Dedication)**.
- **Redistribution**: **Yes — unrestricted**. Subset HMM files may be redistributed directly inside `pip` / `bioconda` packages or fetched on demand with checksum verification.
- **Cutoffs**: All 41 downloaded Pfam-A HMMs include curated Pfam Gathering (`GA`) thresholds (`41/41` verified via `pyhmmer`). For the short 43-aa `LysM` domain (`PF01476`), `PRRscan` uses a database-size-invariant bitscore scan (`T=7.0`, `domT=5.5`, `F1=F2=F3=0.1`) to avoid MSV heuristic drop-out on plant LysM-RLKs/RLPs while maintaining zero false positives.
- **v0.2 Curated Subset (49 HMMs in `data/hmms/pfam_prr_subset.hmm`)**:
  - **Kinase (2)**: `PF00069` (`Pkinase`), `PF07714` (`PK_Tyr_Ser-Thr`)
  - **LRR & Caps (11)**: `PF00560` (`LRR_1`), `PF07723` (`LRR_2`), `PF07725` (`LRR_3`), `PF12799` (`LRR_4`), `PF13306` (`LRR_5`), `PF13516` (`LRR_6`), `PF13855` (`LRR_8`), `PF14580` (`LRR_9`), `PF08263` (`LRRNT_2`), `PF01463` (`LRRCT`), `PF01462` (`LRRNT`)
  - **LysM (1)**: `PF01476` (`LysM`)
  - **WAK / EGF (8)**: `PF13947` (`Wall_assoc`), `PF14380` (`WAK_assoc`), `PF08488` (`GUB_WAK_bind`), `PF00008` (`EGF`), `PF07645` (`EGF_CA`), `PF12662` (`cEGF`), `PF12947` (`EGF_3`), `PF07974` (`EGF_2`)
  - **G-Lectin (5)**: `PF01453` (`B_lectin`), `PF00954` (`S_locus_glycop`), `PF08276` (`PAN_2`), `PF00024` (`PAN_1`), `PF14295` (`PAN_4`)
  - **L-Lectin (1)**: `PF00139` (`Lectin_legB`)
  - **C-Lectin (1)**: `PF00059` (`Lectin_C`)
  - **CRK / DUF26 (1)**: `PF01657` (`Stress-antifung`)
  - **Malectin / CrRLK1L (2)**: `PF11721` (`Malectin`), `PF12819` (`Malectin_like`)
  - **Other plant RLK ectodomains (9)**: `PF00314` (`Thaumatin`), `PF00020` (`TNFR_c6`), `PF13540` (`RCC1_2`), `PF00415` (`RCC1`), `PF00530` (`SRCR`), `PF01436` (`NHL`), `PF00400` (`WD40`), `PF00200` (`Disintegrin`), `PF03009` (`GDPD`)
  - **Negative-exclusion non-PRR domains (8, for RLP/all screening)**: `PF00931` (`NB-ARC`), `PF01582` (`TIR`), `PF05659` (`RPW8`), `PF00646` (`F-box`), `PF12937` (`F-box-like`), `PF04554` (`Extensin_2`), `PF00481` (`PP2C`), `PF02225` (`PA`)

---

## 2. iTAK / Lehti-Shiu Plant Kinase Subfamily HMMs (`kentnf/iTAK`)
- **Repository**: `https://github.com/kentnf/iTAK` (v2)
- **Database Release Asset**: `https://github.com/kentnf/iTAK/releases/download/db-v1/itak-db-v1.tar.gz` (SHA256: `ca1a2c3057290fddef4769fa1a4dfeef7318a3d1b65eaf17e170495ddca10dd4`)
- **License**: **MIT License** (verified in `kentnf/iTAK` `LICENSE` file).
- **Redistribution**: **Yes** (under MIT terms; `PRRscan` can either download/cache `itak-db-v1.tar.gz` with SHA256 verification via a DB setup command or bundle `Plant_Pkinase_fam.hmm` with attribution/MIT notice).
- **Contents Verified**:
  - `Plant_Pkinase_fam.hmm`: **156 HMMs** covering all plant protein kinase families (originally defined by Lehti-Shiu & Shiu 2012), including **65 `RLK-Pelle_*` subfamily HMMs** (e.g., `RLK-Pelle_LRR-XI-1`, `RLK-Pelle_LRR-XII-1`, `RLK-Pelle_WAK`, `RLK-Pelle_CrRLK1L-1`, `RLK-Pelle_DLSV`, `RLK-Pelle_L-LEC`, `RLK-Pelle_SD-2b`, `RLK-Pelle_LysM`, `RLK-Pelle_RLCK-*`).
  - **Note on Cutoffs**: `Plant_Pkinase_fam.hmm` does **not** embed `GA` thresholds (`0/156`), so scanning uses E-value / bitscore thresholds (`E <= 1e-3`, selecting top family hit). Using all 156 kinase HMMs rather than only the 65 `RLK-Pelle_*` HMMs prevents non-RLK kinases (e.g., MAPK/CDPK/AGC) from spuriously matching an RLK subfamily.

---

## 3. LRRprofiler (`cgottin/LRRprofiler` / `ranwez/LRRprofiler`)
- **Repositories**: `https://github.com/cgottin/LRRprofiler` and `https://github.com/ranwez/LRRprofiler`
- **License**: **None specified** (`license: None` on GitHub; no `LICENSE` file in repository root).
- **External Dependencies in LRRprofiler**:
  - Uses **`SMART_LRR*.hmm`** profiles derived from the SMART database (which restricts commercial redistribution).
  - Pipeline scripts also depend on **TMHMM v2.0c** (academic-use-only license).
  - Also contains NLR-specific profiles (`LRR_NLR_ARATH.hmm`, `LRR_NLR_ORYSJ_*.hmm`, `NB-ARC.hmm`, `TIR*.hmm`).
- **Assessment & Recommendation**:
  - **Do NOT bundle `LRRprofiler` HMMs** in `PRRscan`'s default `pip` / `bioconda` distribution due to missing repository license and SMART/TMHMM non-OSS terms.
  - Evaluate in Phase 0 whether CC0 **Pfam-A LRR HMMs** (`PF00560`, `PF07723`, `PF07725`, `PF12799`, `PF13306`, `PF13516`, `PF13855`, `PF14580`, `PF08263`, `PF01463`, `PF01462`) already achieve high LRR recall on `RefPlantPRR`; only consider optional/user-supplied LRR HMMs if Pfam-A LRR sensitivity proves insufficient.

---

## 4. Membrane Topology Backend (`TMbed`)
- **Repository**: `https://github.com/BernhoferM/TMbed` (`v1.0.2`)
- **License**: **Apache-2.0** (CNN predictor & Python package); underlying encoder **`Rostlab/prot_t5_xl_half_uniref50-enc`** is **MIT** (ProtTrans).
- **Redistribution**: **Yes** (Apache-2.0 / MIT; ProtT5 weights downloaded on first run to local cache).
- **Pluggability**: Default OSS local backend (`TMbedBackend`), cleanly swappable via `TopologyBackend` interface (`ExternalTopologyBackend` for DeepTMHMM2 `.3line` or Phobius `-short` results).
