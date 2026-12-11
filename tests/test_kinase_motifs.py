"""Unit tests for kinase catalytic motif classification (RD / non-RD / Pseudokinase)."""

from pathlib import Path

from prrscan.io import read_fasta
from prrscan.layer2.kinase import analyze_kinase_motifs


def _make_kinase_domain(vaik: str, hxd: str, dfg: str) -> str:
    # Build a synthetic ~240 aa kinase domain placing motifs in canonical positions
    n_term = "G" * 20 + vaik + "A" * 80
    mid = hxd + "IKPANIL" + "S" * 15 + dfg + "T" * 90
    return n_term + mid


def test_rd_kinase_detection() -> None:
    seq = _make_kinase_domain("VAVK", "HRD", "DFG")
    res = analyze_kinase_motifs(seq)
    assert res.kinase_type == "RD"
    assert res.has_vaik is True
    assert res.hrd_motif == "HRD"
    assert res.dfg_motif == "DFG"


def test_rd_kinase_plant_rlk_loops_and_yavk() -> None:
    # Plant RLKs commonly carry HRDVKS / HRDLKS / HRDIKS and YAVK (e.g. AtPEPR1)
    seq = "G" * 20 + "YAVK" + "A" * 80 + "HRDVKSS" + "N" * 18 + "DFG" + "T" * 90
    res = analyze_kinase_motifs(seq)
    assert res.kinase_type == "RD"
    assert res.has_vaik is True
    assert res.hrd_motif == "HRD"
    assert res.dfg_motif == "DFG"

    seq2 = "G" * 20 + "VAIK" + "A" * 80 + "HRDLKST" + "N" * 18 + "DFG" + "T" * 90
    assert analyze_kinase_motifs(seq2).kinase_type == "RD"


def test_rd_kinase_bik1_pbl2_yrdfk_and_frdfk() -> None:
    # BIK1 / PBL2 (RLCK-VIIa-2) carry VIYRDFKASNILL / YRDFKTS rather than [ILMV] at pos+1 after D
    seq_bik1 = "G" * 20 + "VAVK" + "A" * 78 + "VIYRDFKASNILL" + "S" * 12 + "DFG" + "T" * 90
    res_bik1 = analyze_kinase_motifs(seq_bik1)
    assert res_bik1.kinase_type == "RD"
    assert res_bik1.has_vaik is True
    assert res_bik1.hrd_motif == "YRD"
    assert res_bik1.dfg_motif == "DFG"

    seq_frd = "G" * 20 + "VAIK" + "A" * 80 + "FRDFKSS" + "N" * 18 + "DFG" + "T" * 90
    res_frd = analyze_kinase_motifs(seq_frd)
    assert res_frd.kinase_type == "RD"
    assert res_frd.hrd_motif == "FRD"

    seq_hrd_f = "G" * 20 + "VAVK" + "A" * 80 + "HRDFKTS" + "N" * 18 + "DFG" + "T" * 90
    res_hrd_f = analyze_kinase_motifs(seq_hrd_f)
    assert res_hrd_f.kinase_type == "RD"
    assert res_hrd_f.hrd_motif == "HRD"


def test_pseudokinase_with_phe_after_hxd() -> None:
    # HKNFKSA (mutated catalytic Asp -> Asn with Phe at pos+1)
    seq_hkn = "G" * 20 + "VAVK" + "A" * 80 + "HKNFKSA" + "N" * 18 + "DFG" + "T" * 90
    res_hkn = analyze_kinase_motifs(seq_hkn)
    assert res_hkn.kinase_type == "Pseudokinase"
    assert res_hkn.hrd_motif == "HKN"

    # Loose fallback with Q and Phe (HGQFKSSNL)
    seq_loose = "G" * 20 + "VAVK" + "A" * 80 + "HGQFKSSNL" + "N" * 18 + "DFG" + "T" * 90
    res_loose = analyze_kinase_motifs(seq_loose)
    assert res_loose.kinase_type == "Pseudokinase"
    assert res_loose.hrd_motif == "HGQ"


def test_non_rd_kinase_detection() -> None:
    seq = _make_kinase_domain("VAIK", "HCD", "DFG")
    res = analyze_kinase_motifs(seq)
    assert res.kinase_type == "non-RD"
    assert res.has_vaik is True
    assert res.hrd_motif == "HCD"
    assert res.dfg_motif == "DFG"


def test_pseudokinase_missing_hrd_asp_and_vaik() -> None:
    seq = _make_kinase_domain("VAIR", "HGN", "DFG")
    res = analyze_kinase_motifs(seq)
    assert res.kinase_type == "Pseudokinase"
    assert res.has_vaik is False
    assert res.hrd_motif == "HGN"


def test_pseudokinase_mutated_dfg() -> None:
    seq = _make_kinase_domain("VAVK", "HRD", "SFG")
    res = analyze_kinase_motifs(seq)
    assert res.kinase_type == "Pseudokinase"
    assert res.dfg_motif == "SFG"


def test_none_or_short_kinase() -> None:
    assert analyze_kinase_motifs(None).kinase_type == "None"
    assert analyze_kinase_motifs("MKVL" * 10).kinase_type == "Unknown"


def test_dfg_two_stage_canonical_beats_upstream_nfa_or_nfg() -> None:
    # 1(a): Beta-8 NFA/NFG must not steal canonical DFGL downstream (e.g. DENFAAKVADFGL)
    seq = "G" * 20 + "VAVK" + "A" * 80 + "HRDVKSSNILLDENFAAKVADFGLSK" + "T" * 90
    res = analyze_kinase_motifs(seq)
    assert res.kinase_type == "RD"
    assert res.dfg_motif == "DFG"

    # Genuine Asp->Asn mutant without canonical D[FYWL][GA] or DF[DN] must still report NFA -> Pseudokinase
    seq_mut = "G" * 20 + "VAVK" + "A" * 80 + "HRDVKSSNILLDENFAAKVASFGLSK" + "T" * 90
    res_mut = analyze_kinase_motifs(seq_mut)
    assert res_mut.kinase_type == "Pseudokinase"
    assert res_mut.dfg_motif == "NFA"


def test_hxd_loop_extended_residues_at_pos_plus_three() -> None:
    # 1(b): LORE / BoSRK6 (HRDLKVSN), TaPEPR1 (HRDIKLKN), CRK3 (HRDIKLSN), CrRLK1L-1 (HRDVKDSN/HCDVKDSN)
    for loop, expected_type, expected_hxd in [
        ("HRDLKVSN", "RD", "HRD"),
        ("HRDIKLKN", "RD", "HRD"),
        ("HRDIKLSN", "RD", "HRD"),
        ("HRDVKDSN", "RD", "HRD"),
        ("HCDVKDSN", "non-RD", "HCD"),
    ]:
        seq = "G" * 20 + "VAVK" + "A" * 80 + loop + "S" * 15 + "DFG" + "T" * 90
        res = analyze_kinase_motifs(seq)
        assert res.kinase_type == expected_type, loop
        assert res.hrd_motif == expected_hxd


def test_vaik_extended_first_residue_taik_tavk_wavk() -> None:
    # 1(c): LjNFR1/MtLYK3 (TAIK), McSCORE (TAVK), SlSYR2 (WAVK)
    for vaik in ("TAIK", "TAVK", "WAVK"):
        seq = "G" * 20 + vaik + "A" * 80 + "HRDVKSS" + "N" * 18 + "DFG" + "T" * 90
        res = analyze_kinase_motifs(seq)
        assert res.has_vaik is True, vaik
        assert res.kinase_type == "RD", vaik


def test_rlck8_dfd_dfn_and_bsk1_regression_guard() -> None:
    # 1(d): DFD (AtCARK1) and DFN must classify as RD rather than falling through to downstream VLG
    seq_dfd = (
        "G" * 20
        + "VAVK"
        + "A" * 78
        + "VIHRDIKSSNVLLFDDDVAKIADFDLSNQAPDMAARLHSTRVLGTFG"
        + "T" * 90
    )
    res_dfd = analyze_kinase_motifs(seq_dfd)
    assert res_dfd.kinase_type == "RD"
    assert res_dfd.dfg_motif == "DFD"

    seq_dfn = "G" * 20 + "VAVK" + "A" * 80 + "HRDIKSS" + "N" * 18 + "DFN" + "T" * 90
    res_dfn = analyze_kinase_motifs(seq_dfn)
    assert res_dfn.kinase_type == "RD"
    assert res_dfn.dfg_motif == "DFN"

    # Real bundled AtCARK1 & AtBSK1 regression check:
    # AtCARK1 must be RD (DFD); AtBSK1 carries EGRPLYHDLNAY and MUST remain Pseudokinase (never YHD)
    fa_path = Path(__file__).resolve().parent.parent / "src/prrscan/data/rlck_landmarks.fasta"
    lm_seqs = {k.split("|")[0]: v for k, v in read_fasta(fa_path).items()}
    cark1 = analyze_kinase_motifs(lm_seqs["AtCARK1"])
    assert cark1.kinase_type == "RD"
    assert cark1.dfg_motif == "DFD"

    bsk1 = analyze_kinase_motifs(lm_seqs["AtBSK1"])
    assert bsk1.kinase_type == "Pseudokinase"
    assert bsk1.hrd_motif != "YHD"


def test_paired_hxd_dfg_beats_upstream_false_hxd_matches() -> None:
    # OsWAK14-style upstream HTDLSVR in alpha-D/E before true HRDVKSSN + DFG
    seq_wak14 = (
        "G" * 20
        + "VAIK"
        + "A" * 56
        + "HTDLSVR"
        + "A" * 30
        + "HRDVKSSN"
        + "S" * 12
        + "DFG"
        + "T" * 90
    )
    res_wak14 = analyze_kinase_motifs(seq_wak14)
    assert res_wak14.kinase_type == "RD"
    assert res_wak14.hrd_motif == "HRD"
    assert res_wak14.dfg_motif == "DFG"

    # CEPR1-style upstream HHD before true HRDIKSTN + DFG
    seq_cepr1 = (
        "G" * 20
        + "VAVK"
        + "A" * 70
        + "HHDVVPA"
        + "S" * 3
        + "HRDIKSTN"
        + "S" * 12
        + "DFG"
        + "T" * 90
    )
    res_cepr1 = analyze_kinase_motifs(seq_cepr1)
    assert res_cepr1.kinase_type == "RD"
    assert res_cepr1.hrd_motif == "HRD"
    assert res_cepr1.dfg_motif == "DFG"

    # Stapelia Helixer_Sleen_chr02_001456.1-style upstream HEDVRPH before true HRDIKAS + DFG
    seq_stap = (
        "G" * 20
        + "VAVK"
        + "A" * 65
        + "HEDVRPH"
        + "A" * 12
        + "HRDIKASN"
        + "S" * 12
        + "DFG"
        + "T" * 90
    )
    res_stap = analyze_kinase_motifs(seq_stap)
    assert res_stap.kinase_type == "RD"
    assert res_stap.hrd_motif == "HRD"
    assert res_stap.dfg_motif == "DFG"

    # Maize pan1-style dead pseudokinase (VAVR + HGCIKSSKIL + GFGL)
    seq_pan1 = (
        "G" * 20
        + "VAVR"
        + "A" * 95
        + "HGCIKSSKIL"
        + "LDDELRAHVS"
        + "GFG"
        + "T" * 90
    )
    res_pan1 = analyze_kinase_motifs(seq_pan1)
    assert res_pan1.kinase_type == "Pseudokinase"
    assert res_pan1.hrd_motif == "HGC"
    assert res_pan1.dfg_motif == "GFG"
