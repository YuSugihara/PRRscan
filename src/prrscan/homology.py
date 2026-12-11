"""Sequence-homology annotation (pyhmmer phmmer) for RLPs, GPI-PRRs, and receptor ectodomains."""

from __future__ import annotations

from dataclasses import dataclass

import pyhmmer


KNOWN_GPI_PRR_IDS: frozenset[str] = frozenset(
    {
        "LYM1",
        "LYM2",
        "LYM3",
        "LYP4",
        "LYP6",
        "OsCEBiP",
        "TaCEBiP",
        "CEBiP",
    }
)


@dataclass(frozen=True)
class HomologyHit:
    """Best local/global-coverage phmmer match for a query protein against a reference panel."""

    query_id: str
    target_id: str
    bitscore: float
    evalue: float
    pident: float
    query_cov: float
    target_cov: float
    confidence: str


def _decode_name(name: object) -> str:
    if isinstance(name, (bytes, bytearray)):
        return name.decode("utf-8", errors="replace")
    return str(name)


def classify_homology_confidence(pident: float, query_cov: float, evalue: float) -> str:
    """Assign a discrete homology confidence tier from percent identity, coverage, and E-value."""
    if pident >= 45.0 and query_cov >= 60.0 and evalue <= 1e-30:
        return "High"
    if pident >= 30.0 and query_cov >= 45.0 and evalue <= 1e-10:
        return "Moderate"
    if evalue <= 1e-5:
        return "Low"
    return "None"


def find_nearest_homologs(
    query_seqs: dict[str, str],
    ref_seqs: dict[str, str],
    evalue: float = 1e-5,
    cpus: int = 0,
) -> dict[str, HomologyHit]:
    """Find the top-bitscore `phmmer` match in ``ref_seqs`` for each sequence in ``query_seqs``."""
    clean_queries = {
        sid: seq.strip().upper().replace(" ", "").rstrip("*")
        for sid, seq in query_seqs.items()
        if seq and seq.strip().rstrip("*")
    }
    clean_refs = {
        tid: seq.strip().upper().replace(" ", "").rstrip("*")
        for tid, seq in ref_seqs.items()
        if seq and seq.strip().rstrip("*")
    }
    if not clean_queries or not clean_refs:
        return {}

    alpha = pyhmmer.easel.Alphabet.amino()
    q_digital = [
        pyhmmer.easel.TextSequence(name=sid.encode("utf-8"), sequence=seq).digitize(alpha)
        for sid, seq in clean_queries.items()
    ]
    t_digital = [
        pyhmmer.easel.TextSequence(name=tid.encode("utf-8"), sequence=seq).digitize(alpha)
        for tid, seq in clean_refs.items()
    ]

    out: dict[str, HomologyHit] = {}
    for top_hits in pyhmmer.hmmer.phmmer(q_digital, t_digital, cpus=cpus, E=evalue):
        qid = _decode_name(top_hits.query.name)
        qlen = max(1, len(clean_queries.get(qid, "")))
        best_hit: HomologyHit | None = None
        for hit in top_hits:
            if not hit.domains:
                continue
            tid = _decode_name(hit.name)
            tlen = max(1, len(clean_refs.get(tid, "")))
            best_dom = max(hit.domains, key=lambda d: d.score)
            aln = best_dom.alignment
            matches = sum(
                a.upper() == b.upper() and a.isalpha()
                for a, b in zip(aln.hmm_sequence, aln.target_sequence)
            )
            aligned_cols = sum(
                a.isalpha() or b.isalpha()
                for a, b in zip(aln.hmm_sequence, aln.target_sequence)
            )
            pident = 100.0 * matches / max(1, aligned_cols)
            query_cov = 100.0 * (aln.hmm_to - aln.hmm_from + 1) / qlen
            target_cov = 100.0 * (aln.target_to - aln.target_from + 1) / tlen
            cand = HomologyHit(
                query_id=qid,
                target_id=tid,
                bitscore=float(hit.score),
                evalue=float(hit.evalue),
                pident=round(pident, 2),
                query_cov=round(query_cov, 2),
                target_cov=round(target_cov, 2),
                confidence=classify_homology_confidence(pident, query_cov, float(hit.evalue)),
            )
            if best_hit is None or cand.bitscore > best_hit.bitscore:
                best_hit = cand
        if best_hit is not None:
            out[qid] = best_hit
    return out


def assess_rlk_cross_check(
    ref_hit: HomologyHit | None,
    atha_hit: HomologyHit | None,
    rlk_hit: HomologyHit | None,
    rlk_id_map: dict[str, str] | None = None,
    ratio_threshold: float = 1.25,
    margin_threshold: float = 50.0,
) -> tuple[bool, str]:
    """Flag candidate RLPs whose ectodomain matches an RLK ectodomain substantially better than RLPs."""
    best_rlp_bits = max(ref_hit.bitscore if ref_hit else 0.0, atha_hit.bitscore if atha_hit else 0.0)
    if (
        rlk_hit is not None
        and rlk_hit.bitscore > best_rlp_bits * ratio_threshold
        and rlk_hit.bitscore >= best_rlp_bits + margin_threshold
    ):
        label = rlk_id_map.get(rlk_hit.target_id, rlk_hit.target_id) if rlk_id_map else rlk_hit.target_id
        return True, f"RLK_like:{label}(bits={rlk_hit.bitscore:.1f})"
    return False, "RLP_consistent"


def is_rlk_like_row(row: dict[str, str]) -> bool:
    """Return True if an annotated RLP/GPI-PRR row is flagged as RLK_like."""
    return row.get("rlk_ecto_cross_check", "RLP_consistent") != "RLP_consistent"


def partition_rlk_like_rows(
    rows: list[dict[str, str]],
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Split annotated rows into (clean_rows, flagged_rlk_like_rows)."""
    clean: list[dict[str, str]] = []
    flagged: list[dict[str, str]] = []
    for row in rows:
        if is_rlk_like_row(row):
            flagged.append(row)
        else:
            clean.append(row)
    return clean, flagged


def classify_secreted_prr_rescue(
    ref_id: str,
    ref_confidence: str,
    atha_gene: str,
    atha_class: str,
    atha_confidence: str,
) -> str:
    """Identify Secreted_Ectodomain proteins that strongly resemble known GPI-PRRs or RLPs."""
    high_or_mod = ("High", "Moderate")
    if (ref_id in KNOWN_GPI_PRR_IDS and ref_confidence in high_or_mod) or (
        atha_class == "GPI-PRR" and atha_confidence in high_or_mod
    ):
        return "likely_truncated_GPI-PRR"
    if (ref_id and ref_id != "No_hit" and ref_confidence in high_or_mod) or (
        atha_class == "RLP" and atha_confidence in high_or_mod
    ):
        return "known_PRR_ectodomain_homolog"
    return ""
