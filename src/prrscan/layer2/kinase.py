"""Sequence-based detection of kinase catalytic motifs (VAIK, HRD/HxD, DFG)."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Sequence

from prrscan.models import DomainHit, KinaseMotifResult

# Subdomain II (VAIK): hydrophobic/polar triad + catalytic Lys (includes YAVK, AAVK, AAIK, TAIK, TAVK, WAVK)
_VAIK_RE = re.compile(r"[VILMFYACTWG][AVILMCGST][IVLMCA]K")
# Subdomain VIb (HRD / HxD): plant RLK/RLCK catalytic loop
# (e.g. HRDVKS, HRDIKP, YRDFKAS, FRDFKSS, HRDLKVSN, HRDIKLKN, HRDVKDSN)
_HXD_RE = re.compile(r"([HYF][A-Z][DN])([ILMVF][KRSNQT][PASTCDEVLG][ASTNQEHPMRK])")
# Fallback catalytic loop for pseudokinases with mutated Asp (e.g. HKNLKSS, HQNICSS, HKNFKSA, HGCIKSSKIL)
_HXD_LOOSE_RE = re.compile(r"([HYF][A-Z][A-Z])([ILMVF][KRSNQT][PASTCDEVLG][A-Z][NMK][ILMV])")
# Subdomain VII (DFG): Mg2+-binding loop
# Stage 1: canonical active D[FYWL][GA] (DFG/DLG/DYG/DWG/DFA) + RLCK-VIII active DFD/DFN (e.g. AtCARK1)
_DFG_CANONICAL_RE = re.compile(r"(D[FYWL][GA]|DF[DN])")
# Stage 2: Asp->Asn mutated DFG-like triplets (e.g. NFG/NFA), only used if no canonical active motif is found
_DFG_MUTATED_RE = re.compile(r"(N[FYWL][GA])")


@dataclass(frozen=True)
class _HxdCandidate:
    score: int
    abs_pos: int
    motif: str
    dfg_motif: str | None
    dfg_abs_pos: int | None


def _find_dfg_after(seq: str, hrd_abs_pos: int) -> tuple[str | None, bool, int | None]:
    """Search +10..+55 aa downstream of a candidate HxD start for DFG/DFG-like motifs."""
    n = len(seq)
    dfg_start = min(n, hrd_abs_pos + 10)
    dfg_end = min(n, hrd_abs_pos + 55)
    dfg_region = seq[dfg_start:dfg_end]

    m_canon = _DFG_CANONICAL_RE.search(dfg_region)
    if m_canon:
        return m_canon.group(1), True, 10 + m_canon.start()

    m_mut = _DFG_MUTATED_RE.search(dfg_region)
    if m_mut:
        return m_mut.group(1), False, 10 + m_mut.start()

    for offset in range(8, min(35, len(dfg_region) - 2)):
        tri = dfg_region[offset : offset + 3]
        if tri.endswith("G") and tri[1] in "FYWLM":
            return tri, False, 10 + offset

    return None, False, None


def _score_hxd_candidate(
    seq: str,
    loop_start: int,
    match: re.Match[str],
    is_strict: bool,
) -> _HxdCandidate:
    """Score a candidate HxD match by downstream DFG pairing and catalytic-loop conservation."""
    n = len(seq)
    abs_pos = loop_start + match.start()
    motif = match.group(1)
    dfg_motif, dfg_is_canonical, dfg_dist = _find_dfg_after(seq, abs_pos)

    score = 0
    if dfg_is_canonical:
        score += 40
    elif dfg_motif is not None:
        score += 18
    if dfg_dist is not None and 16 <= dfg_dist <= 38:
        score += 15
    if abs_pos + 7 < n and seq[abs_pos + 7] == "N":
        score += 20
    elif abs_pos + 8 < n and seq[abs_pos + 8] == "N":
        score += 8
    if abs_pos + 4 < n and seq[abs_pos + 4] in "KR":
        score += 6
    if motif[2] == "D":
        score += 10
    if motif[0] == "H":
        score += 4
    if is_strict:
        score += 5

    return _HxdCandidate(
        score=score,
        abs_pos=abs_pos,
        motif=motif,
        dfg_motif=dfg_motif,
        dfg_abs_pos=(abs_pos + dfg_dist) if (dfg_motif is not None and dfg_dist is not None) else None,
    )


def _finalize_kinase_result(
    has_vaik: bool,
    vaik_motif: str | None,
    hrd_motif: str | None,
    dfg_motif: str | None,
    vaik_region: tuple[int, int] | None,
    hrd_region: tuple[int, int] | None,
    dfg_region: tuple[int, int] | None,
    details: str,
    method: str,
) -> KinaseMotifResult:
    has_hrd_d = hrd_motif is not None and len(hrd_motif) == 3 and hrd_motif[2] == "D"
    has_dfg_d = dfg_motif is not None and len(dfg_motif) == 3 and dfg_motif[0] == "D"

    if hrd_motif is None and dfg_motif is None:
        ktype = "Unknown"
    elif not has_vaik or not has_hrd_d or not has_dfg_d:
        ktype = "Pseudokinase"
    elif hrd_motif is not None and hrd_motif[1] == "R":
        ktype = "RD"
    else:
        ktype = "non-RD"

    return KinaseMotifResult(
        kinase_type=ktype,
        has_vaik=has_vaik,
        hrd_motif=hrd_motif,
        dfg_motif=dfg_motif,
        details=details,
        vaik_motif=vaik_motif,
        vaik_region=vaik_region,
        hrd_region=hrd_region,
        dfg_region=dfg_region,
        method=method,
    )


def analyze_kinase_motifs(kinase_seq: str | None, seq_offset: int = 1) -> KinaseMotifResult:
    """Classify an extracted kinase domain as RD, non-RD, Pseudokinase, or Unknown.

    Evaluates the three canonical catalytic residues in plant RLK/Pelle kinases:
    1. Lys (K) in subdomain II VAIK motif
    2. Asp (D) in subdomain VIb HxD catalytic loop (and Arg at pos 2 for RD vs non-RD)
    3. Asp (D) in subdomain VII DFG Mg2+-binding motif
    """
    if not kinase_seq:
        return KinaseMotifResult(kinase_type="None", details="no_kinase_domain")

    seq = kinase_seq.upper().strip()
    n = len(seq)
    if n < 100:
        return KinaseMotifResult(
            kinase_type="Unknown",
            details=f"kinase_fragment_too_short:{n}aa",
        )

    # 1. Search catalytic loop (HRD/HxD) in central-to-C-terminal half (30%..85%),
    # ranking all candidate matches by downstream DFG pairing and conserved loop positions.
    loop_start = int(n * 0.30)
    loop_end = int(n * 0.85)
    loop_region = seq[loop_start:loop_end]

    strict_matches = list(_HXD_RE.finditer(loop_region))
    loose_matches = list(_HXD_LOOSE_RE.finditer(loop_region))

    candidates = [_score_hxd_candidate(seq, loop_start, m, True) for m in strict_matches]
    if not candidates:
        candidates = [_score_hxd_candidate(seq, loop_start, m, False) for m in loose_matches]
    elif all(c.dfg_motif is None for c in candidates) and loose_matches:
        candidates.extend(_score_hxd_candidate(seq, loop_start, m, False) for m in loose_matches)

    hrd_motif: str | None = None
    hrd_abs_pos: int | None = None
    dfg_motif: str | None = None
    dfg_abs_pos: int | None = None

    if candidates:
        best = max(candidates, key=lambda c: (c.score, -c.abs_pos))
        hrd_motif = best.motif
        hrd_abs_pos = best.abs_pos
        dfg_motif = best.dfg_motif
        dfg_abs_pos = best.dfg_abs_pos
    else:
        # Search broadly in 45%..90% if HxD wasn't found cleanly
        broad_start = int(n * 0.45)
        broad_region = seq[broad_start : int(n * 0.90)]
        m_dfg = _DFG_CANONICAL_RE.search(broad_region) or _DFG_MUTATED_RE.search(broad_region)
        if m_dfg:
            dfg_motif = m_dfg.group(1)
            dfg_abs_pos = broad_start + m_dfg.start()

    # 2. Search VAIK motif in N-terminal region (upstream of HRD if found, else first 55%)
    vaik_end = hrd_abs_pos - 20 if hrd_abs_pos is not None else int(n * 0.55)
    vaik_end = max(1, min(n, vaik_end))
    vaik_region_seq = seq[:vaik_end]
    m_vaik = _VAIK_RE.search(vaik_region_seq)
    has_vaik = m_vaik is not None
    vaik_motif = m_vaik.group(0) if m_vaik else None
    vaik_region = (seq_offset + m_vaik.start(), seq_offset + m_vaik.end() - 1) if m_vaik else None
    hrd_region = (seq_offset + hrd_abs_pos, seq_offset + hrd_abs_pos + 2) if hrd_abs_pos is not None else None
    dfg_region = (seq_offset + dfg_abs_pos, seq_offset + dfg_abs_pos + 2) if dfg_abs_pos is not None else None

    details = f"VAIK={'yes' if has_vaik else 'no'},HxD={hrd_motif or '?'},DFG={dfg_motif or '?'}"
    return _finalize_kinase_result(
        has_vaik=has_vaik,
        vaik_motif=vaik_motif,
        hrd_motif=hrd_motif,
        dfg_motif=dfg_motif,
        vaik_region=vaik_region,
        hrd_region=hrd_region,
        dfg_region=dfg_region,
        details=details,
        method="sequence_regex",
    )


def analyze_kinase_motifs_from_hmm(
    kinase_hits: Sequence[DomainHit],
    kinase_seq: str | None,
    seq_offset: int = 1,
) -> KinaseMotifResult:
    """Classify kinase catalytic motifs directly from pyhmmer HMM alignment columns when available."""
    if not kinase_seq:
        return KinaseMotifResult(kinase_type="None", details="no_kinase_domain")
    n = len(kinase_seq.strip())
    if n < 100:
        return KinaseMotifResult(
            kinase_type="Unknown",
            details=f"kinase_fragment_too_short:{n}aa",
        )

    hits_with_motifs = [h for h in kinase_hits if h.hmm_motifs]
    if not hits_with_motifs:
        return analyze_kinase_motifs(kinase_seq, seq_offset=seq_offset)

    best = max(
        hits_with_motifs,
        key=lambda h: (sum(1 for _m, _s, st, _e in h.hmm_motifs if st > 0), h.bitscore),
    )
    motif_map = {name: (mseq, st, en) for name, mseq, st, en in best.hmm_motifs}
    vaik_seq, vaik_s, vaik_e = motif_map.get("VAIK", ("----", 0, 0))
    hrd_seq, hrd_s, hrd_e = motif_map.get("HxD", ("---", 0, 0))
    dfg_seq, dfg_s, dfg_e = motif_map.get("DFG", ("---", 0, 0))

    if vaik_s == 0 and hrd_s == 0 and dfg_s == 0:
        return analyze_kinase_motifs(kinase_seq, seq_offset=seq_offset)

    has_vaik = len(vaik_seq) == 4 and vaik_seq[3] == "K"
    hrd_val: str | None = hrd_seq if hrd_s > 0 else None
    dfg_val: str | None = dfg_seq if dfg_s > 0 else None
    details = f"VAIK={vaik_seq},HxD={hrd_seq},DFG={dfg_seq} (hmm:{best.hmm_name})"
    return _finalize_kinase_result(
        has_vaik=has_vaik,
        vaik_motif=vaik_seq if vaik_s > 0 else None,
        hrd_motif=hrd_val,
        dfg_motif=dfg_val,
        vaik_region=(vaik_s, vaik_e) if vaik_s > 0 else None,
        hrd_region=(hrd_s, hrd_e) if hrd_s > 0 else None,
        dfg_region=(dfg_s, dfg_e) if dfg_s > 0 else None,
        details=details,
        method="hmm_columns",
    )
