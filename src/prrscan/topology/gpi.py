"""Lightweight C-terminal GPI-anchor signal predictor for PRRscan."""

from __future__ import annotations

from prrscan.models import GPISlot

_KD_HYDROPHOBICITY: dict[str, float] = {
    "I": 4.5,
    "V": 4.2,
    "L": 3.8,
    "F": 2.8,
    "C": 2.5,
    "M": 1.9,
    "A": 1.8,
    "G": -0.4,
    "T": -0.7,
    "S": -0.8,
    "W": -0.9,
    "Y": -1.3,
    "P": -1.6,
    "H": -3.2,
    "E": -3.5,
    "Q": -3.5,
    "D": -3.5,
    "N": -3.5,
    "K": -3.9,
    "R": -4.5,
}
_CHARGED = frozenset({"D", "E", "K", "R"})
_OMEGA_RESIDUES = frozenset({"G", "A", "S", "N", "D", "C"})


def predict_gpi_anchor(sequence: str, has_sp: bool, has_tm: bool = False) -> GPISlot:
    """Detect a canonical C-terminal GPI-anchor signal (omega site + spacer + hydrophobic tail).

    Only active when a protein carries an N-terminal signal peptide and has no predicted
    transmembrane helices (e.g., LysM GPI-PRRs such as LYM1/LYM2/LYM3/CEBiP). Note that
    ultra-short-tail (1-3 aa) single-pass TM RLPs such as AtTMM (Q9SSD1, 2-aa tail `SS`) can
    be called `tm=0` by TMbed and share C-terminal hydrophobicity with true GPI signals
    (e.g., LYM1 and LLG2).
    """
    seq = sequence.strip().upper().rstrip("*")
    if not has_sp or has_tm or len(seq) < 60:
        return GPISlot(predicted=False, omega_site=None, score=0.0, backend="gpi_heuristic")

    n = len(seq)
    win_len = 14
    best_kd = -99.0
    best_omega: int | None = None
    best_any_kd = -99.0

    # Tail window of length 14 ending within the last 5 residues of the C-terminus
    min_end = max(win_len, n - 5)
    for tail_end in range(min_end, n + 1):
        tail_start = tail_end - win_len  # 0-based
        tail = seq[tail_start:tail_end]
        charged = sum(1 for ch in tail if ch in _CHARGED)
        mean_kd = sum(_KD_HYDROPHOBICITY.get(ch, -0.5) for ch in tail) / win_len
        if mean_kd > best_any_kd:
            best_any_kd = mean_kd
        if mean_kd < 1.50 or charged > 1:
            continue

        spacer_start = max(0, tail_start - 6)
        spacer = seq[spacer_start:tail_start]
        if len(spacer) < 4:
            continue
        spacer_kd = sum(_KD_HYDROPHOBICITY.get(ch, -0.5) for ch in spacer) / len(spacer)
        if spacer_kd >= 1.0:
            continue

        # Omega site 1..12 residues N-terminal to the hydrophobic tail start (15..35 aa from C-terminus)
        omega_cand: int | None = None
        for dist in range(1, 13):
            idx = tail_start - dist
            if idx < 0:
                break
            from_c = n - idx
            if 15 <= from_c <= 35 and seq[idx] in _OMEGA_RESIDUES:
                omega_cand = idx + 1  # 1-based position
                break
        if omega_cand is not None and mean_kd > best_kd:
            best_kd = mean_kd
            best_omega = omega_cand

    if best_omega is not None:
        return GPISlot(
            predicted=True,
            omega_site=best_omega,
            score=round(best_kd, 3),
            backend="gpi_heuristic",
        )
    fallback_score = 0.0 if best_any_kd < -50.0 else round(best_any_kd, 3)
    return GPISlot(
        predicted=False,
        omega_site=None,
        score=fallback_score,
        backend="gpi_heuristic",
    )
