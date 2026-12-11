"""Layer 1 HMM domain scanning and domain category registry."""

from prrscan.hmm.registry import (
    PFAM_ECTODOMAIN_CATEGORIES,
    PFAM_KINASE_ACCESSIONS,
    categorize_pfam,
    parse_itak_subfamily,
)
from prrscan.hmm.scanner import HmmScanner

__all__ = [
    "HmmScanner",
    "PFAM_ECTODOMAIN_CATEGORIES",
    "PFAM_KINASE_ACCESSIONS",
    "categorize_pfam",
    "parse_itak_subfamily",
]
