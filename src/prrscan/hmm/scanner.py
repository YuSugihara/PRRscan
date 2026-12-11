"""pyhmmer-based HMM scanner for Layer 1 domain extraction."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import pyhmmer

from prrscan.hmm.registry import categorize_pfam, parse_itak_subfamily, strip_pfam_version
from prrscan.models import DomainHit


def _to_str(val: str | bytes | None) -> str:
    if val is None:
        return ""
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="replace")
    return str(val)


def _default_categorizer(source_db: str) -> Callable[[str, str], str]:
    if source_db == "pfam":
        return categorize_pfam
    if source_db == "itak":
        return lambda _acc, name: "iTAK_RLK" if parse_itak_subfamily(name)[0] else "iTAK_Other"
    return lambda _acc, _name: source_db


# Short divergent repeat HMMs (e.g., 43-aa LysM PF01476) require relaxed MSV heuristic
# filters and database-size-invariant bitscore cutoffs to recover plant PRRs.
_SENSITIVE_BITSCORE_HMMS: dict[str, tuple[float, float]] = {
    "PF01476": (7.0, 5.5),  # LysM: (seq_bitscore T, dom_bitscore domT)
}

# Exact 1-based HMM consensus columns for plant RLK/Pelle catalytic triads.
_KINASE_HMM_MOTIF_COLS: dict[str, tuple[tuple[str, int, int], ...]] = {
    "Pkinase": (("VAIK", 27, 30), ("HxD", 121, 123), ("DFG", 141, 143)),
    "PK_Tyr_Ser-Thr": (("VAIK", 31, 34), ("HxD", 125, 127), ("DFG", 145, 147)),
}


def extract_hmm_motifs_from_alignment(
    hmm_seq: str,
    target_seq: str,
    hmm_from: int,
    target_from: int,
    hmm_name: str,
) -> tuple[tuple[str, str, int, int], ...]:
    """Extract catalytic motif residues and 1-based sequence coordinates from an HMM alignment."""
    spec = _KINASE_HMM_MOTIF_COLS.get(hmm_name)
    if spec is None:
        return ()

    col_map: dict[int, tuple[str, int | None]] = {}
    hmm_col = hmm_from
    tgt_pos = target_from
    for h_ch, t_ch in zip(hmm_seq, target_seq):
        if h_ch != ".":
            if t_ch not in ("-", "."):
                col_map[hmm_col] = (t_ch.upper(), tgt_pos)
                tgt_pos += 1
            else:
                col_map[hmm_col] = ("-", None)
            hmm_col += 1
        elif t_ch not in ("-", "."):
            tgt_pos += 1

    extracted: list[tuple[str, str, int, int]] = []
    for motif_name, c1, c2 in spec:
        chars: list[str] = []
        positions: list[int] = []
        for col in range(c1, c2 + 1):
            res, pos = col_map.get(col, ("-", None))
            chars.append(res)
            if pos is not None:
                positions.append(pos)
        start_pos = min(positions) if positions else 0
        end_pos = max(positions) if positions else 0
        extracted.append((motif_name, "".join(chars), start_pos, end_pos))
    return tuple(extracted)


class HmmScanner:
    """Wrapper around pyhmmer.hmmer.hmmsearch supporting Pfam and iTAK HMM libraries."""

    def __init__(
        self,
        hmm_path: Path | str,
        source_db: str = "pfam",
        evalue: float = 1e-3,
        dom_evalue: float = 1e-3,
        use_gathering: bool = False,
        sensitive_short_hmms: bool = True,
        sensitive_dom_evalue_cap: float | None = None,
        cpus: int = 0,
    ) -> None:
        self.hmm_path = Path(hmm_path)
        self.source_db = source_db
        self.evalue = evalue
        self.dom_evalue = dom_evalue
        self.use_gathering = use_gathering
        self.sensitive_short_hmms = sensitive_short_hmms
        self.sensitive_dom_evalue_cap = sensitive_dom_evalue_cap
        self.cpus = cpus
        self._categorizer = _default_categorizer(source_db)

    def _run_search(
        self,
        hmms: list[pyhmmer.plan7.HMM],
        seq_block: pyhmmer.easel.DigitalSequenceBlock,
        results: dict[str, list[DomainHit]],
        search_kwargs: dict[str, object],
        dom_evalue_cap: float | None = None,
        dom_score_floor: float | None = None,
    ) -> None:
        if not hmms:
            return
        for top_hits in pyhmmer.hmmer.hmmsearch(hmms, seq_block, **search_kwargs):
            hmm_name = _to_str(top_hits.query.name)
            raw_acc = _to_str(top_hits.query.accession)
            hmm_acc = strip_pfam_version(raw_acc)
            category = self._categorizer(hmm_acc, hmm_name)

            for hit in top_hits:
                if not hit.included:
                    continue
                query_id = _to_str(hit.name)
                for domain in hit.domains:
                    if not domain.included:
                        continue
                    if dom_evalue_cap is not None and domain.i_evalue > dom_evalue_cap:
                        continue
                    if dom_score_floor is not None and domain.score < dom_score_floor:
                        continue
                    ali = domain.alignment
                    hmm_motifs = (
                        extract_hmm_motifs_from_alignment(
                            ali.hmm_sequence,
                            ali.target_sequence,
                            ali.hmm_from,
                            ali.target_from,
                            hmm_name,
                        )
                        if self.source_db == "pfam" and hmm_name in _KINASE_HMM_MOTIF_COLS
                        else ()
                    )
                    results[query_id].append(
                        DomainHit(
                            query_id=query_id,
                            hmm_name=hmm_name,
                            hmm_accession=hmm_acc,
                            source_db=self.source_db,
                            category=category,
                            env_from=domain.env_from,
                            env_to=domain.env_to,
                            ali_from=ali.target_from,
                            ali_to=ali.target_to,
                            evalue=domain.i_evalue,
                            bitscore=domain.score,
                            hmm_motifs=hmm_motifs,
                        )
                    )

    def scan(self, sequences: dict[str, str]) -> dict[str, list[DomainHit]]:
        """Scan all provided protein sequences against the HMM file."""
        results: dict[str, list[DomainHit]] = {seq_id: [] for seq_id in sequences}
        if not sequences:
            return results
        if not self.hmm_path.exists():
            raise FileNotFoundError(f"HMM file not found: {self.hmm_path}")

        alphabet = pyhmmer.easel.Alphabet.amino()
        digital_seqs = [
            pyhmmer.easel.TextSequence(name=seq_id.encode("utf-8"), sequence=seq).digitize(
                alphabet
            )
            for seq_id, seq in sequences.items()
        ]
        seq_block = pyhmmer.easel.DigitalSequenceBlock(alphabet, digital_seqs)

        with pyhmmer.plan7.HMMFile(self.hmm_path) as hmm_file:
            hmms = list(hmm_file)

        standard_hmms: list[pyhmmer.plan7.HMM] = []
        sensitive_groups: dict[tuple[float, float], list[pyhmmer.plan7.HMM]] = {}

        for hmm in hmms:
            acc = strip_pfam_version(_to_str(hmm.accession))
            if self.sensitive_short_hmms and self.source_db == "pfam" and acc in _SENSITIVE_BITSCORE_HMMS:
                thresholds = _SENSITIVE_BITSCORE_HMMS[acc]
                sensitive_groups.setdefault(thresholds, []).append(hmm)
            else:
                standard_hmms.append(hmm)

        search_kwargs: dict[str, object] = {"cpus": self.cpus}
        if self.use_gathering and standard_hmms and all(
            hmm.cutoffs.gathering_available() for hmm in standard_hmms
        ):
            search_kwargs["bit_cutoffs"] = "gathering"
            dom_e_cap = None
        else:
            search_kwargs["E"] = self.evalue
            search_kwargs["domE"] = self.dom_evalue
            dom_e_cap = self.dom_evalue

        self._run_search(standard_hmms, seq_block, results, search_kwargs, dom_evalue_cap=dom_e_cap)

        for (seq_t, dom_t), group_hmms in sensitive_groups.items():
            sens_kwargs: dict[str, object] = {
                "cpus": self.cpus,
                "T": seq_t,
                "domT": dom_t,
                "incT": seq_t,
                "incdomT": dom_t,
                "F1": 0.1,
                "F2": 0.1,
                "F3": 0.1,
            }
            self._run_search(
                group_hmms,
                seq_block,
                results,
                sens_kwargs,
                dom_evalue_cap=self.sensitive_dom_evalue_cap,
                dom_score_floor=dom_t,
            )

        for seq_id in results:
            results[seq_id].sort(key=lambda h: (h.env_from, -h.bitscore))
        return results
