"""Mappings from standard unbiased HMMs (Pfam-A, iTAK) to receptor domain categories."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from prrscan.models import DomainHit

PFAM_KINASE_ACCESSIONS: dict[str, str] = {
    "PF00069": "Kinase",  # Pkinase
    "PF07714": "Kinase",  # PK_Tyr_Ser-Thr
}

PFAM_KINASE_NAMES: set[str] = {
    "Pkinase",
    "PK_Tyr_Ser-Thr",
    "Pkinase_Tyr",
}

# Mapping of Pfam base accession -> PRRscan ectodomain category.
PFAM_ECTODOMAIN_CATEGORIES: dict[str, str] = {
    # LRR family & LRR caps
    "PF00560": "LRR",  # LRR_1
    "PF07723": "LRR",  # LRR_2
    "PF07725": "LRR",  # LRR_3
    "PF12799": "LRR",  # LRR_4
    "PF13306": "LRR",  # LRR_5
    "PF13516": "LRR",  # LRR_6
    "PF13855": "LRR",  # LRR_8
    "PF14580": "LRR",  # LRR_9
    "PF08263": "LRR",  # LRRNT_2
    "PF01463": "LRR",  # LRRCT
    "PF01462": "LRR",  # LRRNT
    # LysM
    "PF01476": "LysM",  # LysM
    # WAK / EGF
    "PF13947": "WAK/EGF",  # GUB_WAK_bind
    "PF14380": "WAK/EGF",  # WAK_assoc
    "PF08488": "WAK/EGF",  # WAK (Wall_assoc)
    "PF00008": "WAK/EGF",  # EGF
    "PF07645": "WAK/EGF",  # EGF_CA
    "PF12662": "WAK/EGF",  # cEGF
    "PF12947": "WAK/EGF",  # EGF_3
    "PF07974": "WAK/EGF",  # EGF_2
    # G-Lectin (B-lectin / S-locus / PAN)
    "PF01453": "G-Lectin",  # B_lectin
    "PF00954": "G-Lectin",  # S_locus_glycop
    "PF08276": "G-Lectin",  # PAN_2
    "PF00024": "G-Lectin",  # PAN_1
    "PF14295": "G-Lectin",  # PAN_4
    # L-Lectin
    "PF00139": "L-Lectin",  # Lectin_legB
    # C-Lectin
    "PF00059": "C-Lectin",  # Lectin_C
    # CRK / DUF26
    "PF01657": "CRK/DUF26",  # Stress-antifung
    # Malectin / CrRLK1L
    "PF11721": "Malectin/CrRLK1L",  # Malectin
    "PF12819": "Malectin/CrRLK1L",  # Malectin_like
    # Other known plant RLK/PRR ectodomains
    "PF00314": "Other_Ectodomain",  # Thaumatin (PR5K)
    "PF00020": "Other_Ectodomain",  # TNFR_c6 (CR4/ACR4)
    "PF13540": "Other_Ectodomain",  # RCC1_2
    "PF00415": "Other_Ectodomain",  # RCC1
    "PF00530": "Other_Ectodomain",  # SRCR
    "PF01436": "Other_Ectodomain",  # NHL
    "PF00400": "Other_Ectodomain",  # WD40
    "PF00200": "Other_Ectodomain",  # Disintegrin
    "PF03009": "Other_Ectodomain",  # GDPD (SNC4)
}

PFAM_NAME_TO_CATEGORY: dict[str, str] = {
    "LRR_1": "LRR",
    "LRR_2": "LRR",
    "LRR_3": "LRR",
    "LRR_4": "LRR",
    "LRR_5": "LRR",
    "LRR_6": "LRR",
    "LRR_8": "LRR",
    "LRR_9": "LRR",
    "LRRNT_2": "LRR",
    "LRRCT": "LRR",
    "LRRNT": "LRR",
    "LysM": "LysM",
    "Wall_assoc": "WAK/EGF",
    "WAK": "WAK/EGF",
    "WAK_assoc": "WAK/EGF",
    "GUB_WAK_bind": "WAK/EGF",
    "EGF": "WAK/EGF",
    "EGF_CA": "WAK/EGF",
    "cEGF": "WAK/EGF",
    "EGF_3": "WAK/EGF",
    "EGF_2": "WAK/EGF",
    "B_lectin": "G-Lectin",
    "S_locus_glycop": "G-Lectin",
    "PAN_2": "G-Lectin",
    "PAN_1": "G-Lectin",
    "PAN_4": "G-Lectin",
    "Lectin_legB": "L-Lectin",
    "Lectin_C": "C-Lectin",
    "Stress-antifung": "CRK/DUF26",
    "Malectin": "Malectin/CrRLK1L",
    "Malectin_like": "Malectin/CrRLK1L",
    "Thaumatin": "Other_Ectodomain",
    "TNFR_c6": "Other_Ectodomain",
    "RCC1_2": "Other_Ectodomain",
    "RCC1": "Other_Ectodomain",
    "SRCR": "Other_Ectodomain",
    "NHL": "Other_Ectodomain",
    "WD40": "Other_Ectodomain",
    "Disintegrin": "Other_Ectodomain",
    "GDPD": "Other_Ectodomain",
}

PFAM_EXCLUSION_ACCESSIONS: dict[str, str] = {
    "PF00931": "Exclusion",  # NB-ARC (NLR)
    "PF01582": "Exclusion",  # TIR (NLR)
    "PF05659": "Exclusion",  # RPW8 (RNL)
    "PF00646": "Exclusion",  # F-box
    "PF12937": "Exclusion",  # F-box-like
    "PF04554": "Exclusion",  # Extensin_2 (LRX)
    "PF00481": "Exclusion",  # PP2C
    "PF02225": "Exclusion",  # PA (VSR vacuolar sorting receptor)
}

PFAM_EXCLUSION_NAMES: set[str] = {
    "NB-ARC",
    "TIR",
    "RPW8",
    "F-box",
    "F-box-like",
    "Extensin_2",
    "PP2C",
    "PA",
}

RLP_CANONICAL_ECTODOMAINS: frozenset[str] = frozenset(
    {
        "LRR",
        "Malectin-LRR",
        "LysM",
        "WAK/EGF",
        "G-Lectin",
        "L-Lectin",
        "C-Lectin",
        "CRK/DUF26",
        "Malectin/CrRLK1L",
    }
)

WAK_CORE_ACCESSIONS: frozenset[str] = frozenset({"PF13947", "PF14380", "PF08488"})
WAK_CORE_NAMES: frozenset[str] = frozenset({"GUB_WAK_bind", "WAK_assoc", "WAK", "Wall_assoc"})
RLP_LYSM_MAX_EVALUE: float = 1e-3
LYSM_PFAM_GA_SEQ: float = 20.9
LYSM_PFAM_GA_DOM: float = 11.8


def is_wak_core_domain(accession: str, name: str) -> bool:
    """Return True if a Pfam hit is a core WAK ectodomain (not EGF-repeat-only)."""
    return strip_pfam_version(accession) in WAK_CORE_ACCESSIONS or name in WAK_CORE_NAMES


def passes_rlp_lysm_criteria(
    lysm_hits: Iterable[DomainHit],
    lysm_max_evalue: float = RLP_LYSM_MAX_EVALUE,
) -> bool:
    """Return True if LysM hits pass either E-value cutoff or Pfam GA (seq>=20.9, dom>=11.8)."""
    hits_list = list(lysm_hits)
    if not hits_list:
        return False
    if any(h.evalue <= lysm_max_evalue for h in hits_list):
        return True
    qualifying_sum = sum(h.bitscore for h in hits_list if h.bitscore >= LYSM_PFAM_GA_DOM)
    return qualifying_sum >= LYSM_PFAM_GA_SEQ


def is_valid_rlp_ectodomain_hit(
    hit: DomainHit,
    lysm_max_evalue: float = RLP_LYSM_MAX_EVALUE,
) -> bool:
    """Validate whether a Pfam hit qualifies as a kinase-negative RLP/GPI-PRR ectodomain."""
    if hit.category not in RLP_CANONICAL_ECTODOMAINS:
        return False
    if hit.category == "WAK/EGF":
        return is_wak_core_domain(hit.hmm_accession, hit.hmm_name)
    if hit.category == "LysM":
        return hit.evalue <= lysm_max_evalue
    return True


def has_valid_rlp_ectodomain(
    hits: Iterable[DomainHit],
    lysm_max_evalue: float = RLP_LYSM_MAX_EVALUE,
) -> bool:
    """Return True if any Pfam hit qualifies as a valid kinase-negative RLP ectodomain."""
    hit_list = list(hits)
    if any(
        h.category != "LysM" and is_valid_rlp_ectodomain_hit(h, lysm_max_evalue=lysm_max_evalue)
        for h in hit_list
    ):
        return True
    return passes_rlp_lysm_criteria(
        (h for h in hit_list if h.category == "LysM"),
        lysm_max_evalue=lysm_max_evalue,
    )


def strip_pfam_version(accession: str) -> str:
    """Normalize 'PF00069.28' -> 'PF00069'."""
    if not accession:
        return ""
    return accession.split(".", 1)[0].strip()


def categorize_pfam(accession: str, name: str) -> str:
    """Map a Pfam HMM hit to a PRRscan domain category."""
    base_acc = strip_pfam_version(accession)
    if base_acc in PFAM_KINASE_ACCESSIONS:
        return PFAM_KINASE_ACCESSIONS[base_acc]
    if base_acc in PFAM_EXCLUSION_ACCESSIONS:
        return PFAM_EXCLUSION_ACCESSIONS[base_acc]
    if base_acc in PFAM_ECTODOMAIN_CATEGORIES:
        return PFAM_ECTODOMAIN_CATEGORIES[base_acc]
    if name in PFAM_KINASE_NAMES:
        return "Kinase"
    if name in PFAM_EXCLUSION_NAMES:
        return "Exclusion"
    if name in PFAM_NAME_TO_CATEGORY:
        return PFAM_NAME_TO_CATEGORY[name]
    if name.startswith("LRR"):
        return "LRR"
    return "Other"


def parse_itak_subfamily(hmm_name: str) -> tuple[bool, str]:
    """Parse an iTAK / Lehti-Shiu HMM name into (is_rlk_pelle, subfamily).

    Example: 'RLK-Pelle_LRR-XII-1' -> (True, 'LRR-XII-1').
    """
    clean = hmm_name.strip()
    if clean.startswith("RLK-Pelle_"):
        return True, clean[len("RLK-Pelle_") :]
    if clean.startswith("RLK-Pelle"):
        return True, clean
    return False, clean
