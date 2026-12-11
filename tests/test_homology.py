"""Unit tests for pyhmmer phmmer homology annotation."""

from __future__ import annotations

from prrscan.homology import (
    KNOWN_GPI_PRR_IDS,
    HomologyHit,
    assess_rlk_cross_check,
    classify_homology_confidence,
    classify_secreted_prr_rescue,
    find_nearest_homologs,
    partition_rlk_like_rows,
)


def test_classify_homology_confidence_tiers() -> None:
    assert classify_homology_confidence(60.0, 80.0, 1e-40) == "High"
    assert classify_homology_confidence(35.0, 50.0, 1e-15) == "Moderate"
    assert classify_homology_confidence(22.0, 30.0, 1e-6) == "Low"
    assert classify_homology_confidence(22.0, 30.0, 1e-3) == "None"


def test_find_nearest_homologs_picks_best_hit_and_handles_empty() -> None:
    assert find_nearest_homologs({}, {"r1": "MKKLSLVLLALLLVSAQALQNLSVLNLSSNKL"}) == {}
    assert find_nearest_homologs({"q1": "MKKLSLVLLALLLVSAQALQNLSVLNLSSNKL"}, {}) == {}

    # 80-aa LRR-like sequence so E-value is strongly significant
    base = "MKKLSLVLLALLLVSAQALQNLSVLNLSSNKLSGPIPSDFGNLTELVSLDLSSNQLSGEIPPELGNLTQLQVLNLSHNRLSGPI"
    diverged = "ACDEFGHIKLMNPQRSTVWY" * 4
    refs = {
        "CloseRef": base,
        "DistRef": base[:40] + "WWWW" * 10,
    }
    queries = {
        "Q_exact": base,
        "Q_div": diverged,
    }
    hits = find_nearest_homologs(queries, refs, evalue=1e-5, cpus=1)
    assert "Q_exact" in hits
    h = hits["Q_exact"]
    assert h.target_id == "CloseRef"
    assert h.pident == 100.0
    assert h.query_cov == 100.0
    assert h.target_cov == 100.0
    assert h.confidence == "High"
    assert "Q_div" not in hits


def test_rlk_cross_check_and_partition() -> None:
    ref_hit = HomologyHit("q1", "SlVe1", 200.0, 1e-50, 45.0, 70.0, 70.0, "High")
    atha_hit = HomologyHit("q1", "RLP7", 190.0, 1e-45, 42.0, 70.0, 70.0, "Moderate")
    weak_rlk = HomologyHit("q1", "PEPR1_ecto", 230.0, 1e-60, 46.0, 75.0, 75.0, "High")
    strong_rlk = HomologyHit("q1", "FER_ecto", 400.0, 1e-120, 68.0, 90.0, 90.0, "High")

    is_flag_w, label_w = assess_rlk_cross_check(ref_hit, atha_hit, weak_rlk)
    assert is_flag_w is False
    assert label_w == "RLP_consistent"

    is_flag_s, label_s = assess_rlk_cross_check(ref_hit, atha_hit, strong_rlk, rlk_id_map={"FER_ecto": "FER"})
    assert is_flag_s is True
    assert label_s == "RLK_like:FER(bits=400.0)"

    rows = [
        {"seq_id": "g1", "rlk_ecto_cross_check": label_w},
        {"seq_id": "g2", "rlk_ecto_cross_check": label_s},
    ]
    clean, flagged = partition_rlk_like_rows(rows)
    assert [r["seq_id"] for r in clean] == ["g1"]
    assert [r["seq_id"] for r in flagged] == ["g2"]


def test_classify_secreted_prr_rescue() -> None:
    assert classify_secreted_prr_rescue("LYM2", "High", "LYM2", "GPI-PRR", "High") == "likely_truncated_GPI-PRR"
    assert classify_secreted_prr_rescue("No_hit", "None", "LYM1", "GPI-PRR", "Moderate") == "likely_truncated_GPI-PRR"
    assert classify_secreted_prr_rescue("StoVe1", "Moderate", "RLP7", "RLP", "Low") == "known_PRR_ectodomain_homolog"
    assert classify_secreted_prr_rescue("No_hit", "None", "PGIP1", "RLP", "Low") == ""


def test_known_gpi_prr_ids_excludes_attmm_tm_rlp() -> None:
    assert "AtTMM" not in KNOWN_GPI_PRR_IDS
    assert "TMM" not in KNOWN_GPI_PRR_IDS
    assert "LYM1" in KNOWN_GPI_PRR_IDS
    assert "OsCEBiP" in KNOWN_GPI_PRR_IDS
