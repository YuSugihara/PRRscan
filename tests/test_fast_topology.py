"""Unit tests for lossless --fast-topology mode."""

from __future__ import annotations

import csv
from pathlib import Path

from prrscan.cli import build_parser
from prrscan.models import DomainHit, TopologyResult, TopologySegment
from prrscan.pipeline import run_pipeline
from prrscan.report import write_prr_report_table


def _hrd_dfg_seq(total_len: int = 900, k_start: int = 560) -> str:
    chars = ["A"] * total_len
    # Canonical VAIK ... HRD ... DFG catalytic triad inside [k_start-1, k_start+270]
    for offset, motif in ((30, "VAIK"), (140, "HRD"), (180, "DFG")):
        idx = k_start + offset
        chars[idx : idx + len(motif)] = list(motif)
    return "".join(chars)


def test_fast_topology_matches_full_mode_across_all_classes(
    monkeypatch, tmp_path: Path
) -> None:
    seqs = {
        "canon_rlk_tm": _hrd_dfg_seq(950, 580),
        "canon_rlk_no_tm": _hrd_dfg_seq(950, 580),
        "cyto_rlck": _hrd_dfg_seq(420, 60),
        "anchored_rlck": _hrd_dfg_seq(450, 100),
        "unrecog_tm_rlk": _hrd_dfg_seq(850, 500),
        "lysm_fallback_rlk": _hrd_dfg_seq(700, 360),
        "truncated_soluble_rlk": _hrd_dfg_seq(420, 60),
        "canon_rlp": "M" * 24 + "A" * 700 + "L" * 22 + "KKK",
        "gpi_prr": "M" * 24 + "K" * 180 + "GSGSG" + "VLILVFLLIIVALLL",
        "secreted_ecto": "M" * 24 + "E" * 220,
        "non_rlk_kinase": _hrd_dfg_seq(500, 120),
        "exclusion_nlr": "A" * 800,
        "tiny_kinase_frag": "A" * 300,
    }

    pfam_map = {
        "canon_rlk_tm": [
            DomainHit("canon_rlk_tm", "LRR_8", "PF13855", "pfam", "LRR", 80, 460, 82, 458, 1e-25, 95.0),
            DomainHit("canon_rlk_tm", "Pkinase", "PF00069", "pfam", "Kinase", 580, 860, 581, 855, 1e-60, 210.0),
        ],
        "canon_rlk_no_tm": [
            DomainHit("canon_rlk_no_tm", "LRR_8", "PF13855", "pfam", "LRR", 80, 460, 82, 458, 1e-25, 95.0),
            DomainHit("canon_rlk_no_tm", "Pkinase", "PF00069", "pfam", "Kinase", 580, 860, 581, 855, 1e-60, 210.0),
        ],
        "cyto_rlck": [
            DomainHit("cyto_rlck", "Pkinase", "PF00069", "pfam", "Kinase", 60, 340, 61, 338, 1e-60, 210.0),
        ],
        "anchored_rlck": [
            DomainHit("anchored_rlck", "Pkinase", "PF00069", "pfam", "Kinase", 100, 380, 101, 378, 1e-60, 210.0),
        ],
        "unrecog_tm_rlk": [
            DomainHit("unrecog_tm_rlk", "Pkinase", "PF00069", "pfam", "Kinase", 500, 780, 501, 778, 1e-60, 210.0),
        ],
        "lysm_fallback_rlk": [
            DomainHit("lysm_fallback_rlk", "Pkinase", "PF00069", "pfam", "Kinase", 360, 640, 361, 638, 1e-60, 210.0),
        ],
        "truncated_soluble_rlk": [
            DomainHit("truncated_soluble_rlk", "Pkinase", "PF00069", "pfam", "Kinase", 60, 340, 61, 338, 1e-60, 210.0),
        ],
        "canon_rlp": [
            DomainHit("canon_rlp", "LRR_8", "PF13855", "pfam", "LRR", 80, 660, 82, 658, 1e-25, 95.0),
        ],
        "gpi_prr": [
            DomainHit("gpi_prr", "LysM", "PF01476", "pfam", "LysM", 50, 160, 52, 158, 1e-12, 48.0),
        ],
        "secreted_ecto": [
            DomainHit("secreted_ecto", "LRR_8", "PF13855", "pfam", "LRR", 40, 200, 42, 198, 1e-15, 58.0),
        ],
        "non_rlk_kinase": [
            DomainHit("non_rlk_kinase", "Pkinase", "PF00069", "pfam", "Kinase", 120, 400, 121, 398, 1e-60, 210.0),
        ],
        "exclusion_nlr": [
            DomainHit("exclusion_nlr", "NB-ARC", "PF00931", "pfam", "Exclusion", 150, 420, 152, 418, 1e-40, 140.0),
            DomainHit("exclusion_nlr", "LRR_8", "PF13855", "pfam", "LRR", 500, 740, 502, 738, 1e-20, 70.0),
        ],
        "tiny_kinase_frag": [
            DomainHit("tiny_kinase_frag", "Pkinase", "PF00069", "pfam", "Kinase", 100, 160, 102, 158, 1e-5, 25.0),
        ],
    }

    itak_map = {
        "canon_rlk_tm": [DomainHit("canon_rlk_tm", "RLK-Pelle_LRR-XII", "RLK-Pelle_LRR-XII", "itak", "Kinase", 580, 860, 581, 855, 1e-70, 250.0)],
        "canon_rlk_no_tm": [DomainHit("canon_rlk_no_tm", "RLK-Pelle_LRR-XII", "RLK-Pelle_LRR-XII", "itak", "Kinase", 580, 860, 581, 855, 1e-70, 250.0)],
        "cyto_rlck": [DomainHit("cyto_rlck", "RLK-Pelle_RLCK-VIIa-2", "RLK-Pelle_RLCK-VIIa-2", "itak", "Kinase", 60, 340, 61, 338, 1e-70, 250.0)],
        "anchored_rlck": [DomainHit("anchored_rlck", "RLK-Pelle_RLCK-XII-1", "RLK-Pelle_RLCK-XII-1", "itak", "Kinase", 100, 380, 101, 378, 1e-70, 250.0)],
        "unrecog_tm_rlk": [DomainHit("unrecog_tm_rlk", "RLK-Pelle_DLSV", "RLK-Pelle_DLSV", "itak", "Kinase", 500, 780, 501, 778, 1e-70, 250.0)],
        "lysm_fallback_rlk": [DomainHit("lysm_fallback_rlk", "RLK-Pelle_LysM", "RLK-Pelle_LysM", "itak", "Kinase", 360, 640, 361, 638, 1e-70, 250.0)],
        "truncated_soluble_rlk": [DomainHit("truncated_soluble_rlk", "RLK-Pelle_DLSV", "RLK-Pelle_DLSV", "itak", "Kinase", 60, 340, 61, 338, 1e-70, 250.0)],
        "non_rlk_kinase": [DomainHit("non_rlk_kinase", "STE_STE11", "STE_STE11", "itak", "Kinase", 120, 400, 121, 398, 1e-70, 250.0)],
        "tiny_kinase_frag": [DomainHit("tiny_kinase_frag", "RLK-Pelle_DLSV", "RLK-Pelle_DLSV", "itak", "Kinase", 100, 160, 102, 158, 1e-5, 25.0)],
    }

    topo_map = {
        "canon_rlk_tm": TopologyResult("canon_rlk_tm", "mock", signal_peptide=TopologySegment("SP", 1, 24), tm_helices=[TopologySegment("TM", 510, 532)]),
        "canon_rlk_no_tm": TopologyResult("canon_rlk_no_tm", "mock", signal_peptide=TopologySegment("SP", 1, 24), tm_helices=[]),
        "cyto_rlck": TopologyResult("cyto_rlck", "mock", signal_peptide=None, tm_helices=[]),
        "anchored_rlck": TopologyResult("anchored_rlck", "mock", signal_peptide=None, tm_helices=[TopologySegment("TM", 15, 37)]),
        "unrecog_tm_rlk": TopologyResult("unrecog_tm_rlk", "mock", signal_peptide=TopologySegment("SP", 1, 24), tm_helices=[TopologySegment("TM", 430, 452)]),
        "lysm_fallback_rlk": TopologyResult("lysm_fallback_rlk", "mock", signal_peptide=TopologySegment("SP", 1, 24), tm_helices=[TopologySegment("TM", 290, 312)]),
        "truncated_soluble_rlk": TopologyResult("truncated_soluble_rlk", "mock", signal_peptide=None, tm_helices=[]),
        "canon_rlp": TopologyResult("canon_rlp", "mock", signal_peptide=TopologySegment("SP", 1, 24), tm_helices=[TopologySegment("TM", 725, 747)]),
        "gpi_prr": TopologyResult("gpi_prr", "mock", signal_peptide=TopologySegment("SP", 1, 24), tm_helices=[]),
        "secreted_ecto": TopologyResult("secreted_ecto", "mock", signal_peptide=TopologySegment("SP", 1, 24), tm_helices=[]),
    }

    class _FakeScanner:
        def __init__(self, hmm_path: Path | str, source_db: str = "pfam", **kwargs) -> None:
            self.source_db = source_db

        def scan(self, target_seqs: dict[str, str]) -> dict[str, list[DomainHit]]:
            src = pfam_map if self.source_db == "pfam" else itak_map
            return {sid: list(src.get(sid, [])) for sid in target_seqs}

    seen_calls: list[set[str]] = []

    class _SpyTopo:
        def predict(self, target_seqs: dict[str, str]) -> dict[str, TopologyResult]:
            seen_calls.append(set(target_seqs.keys()))
            return {
                sid: topo_map.get(sid, TopologyResult(seq_id=sid, backend="mock"))
                for sid in target_seqs
            }

    import prrscan.pipeline as pipeline_mod

    monkeypatch.setattr(pipeline_mod, "HmmScanner", _FakeScanner)

    _, res_full = run_pipeline(
        sequences=seqs,
        pfam_hmm_path=Path("dummy_pfam.hmm"),
        itak_hmm_path=Path("dummy_itak.hmm"),
        topology_backend=_SpyTopo(),
        fast_topology=False,
    )
    ev_fast, res_fast = run_pipeline(
        sequences=seqs,
        pfam_hmm_path=Path("dummy_pfam.hmm"),
        itak_hmm_path=Path("dummy_itak.hmm"),
        topology_backend=_SpyTopo(),
        fast_topology=True,
    )

    assert len(seen_calls) == 2
    full_routed, fast_routed = seen_calls
    assert full_routed == {
        "canon_rlk_tm",
        "canon_rlk_no_tm",
        "cyto_rlck",
        "anchored_rlck",
        "unrecog_tm_rlk",
        "lysm_fallback_rlk",
        "truncated_soluble_rlk",
        "canon_rlp",
        "gpi_prr",
        "secreted_ecto",
        "tiny_kinase_frag",
    }
    assert fast_routed == {
        "unrecog_tm_rlk",
        "lysm_fallback_rlk",
        "truncated_soluble_rlk",
        "canon_rlp",
        "gpi_prr",
        "secreted_ecto",
        "tiny_kinase_frag",
    }

    full_by_id = {r.seq_id: r for r in res_full}
    fast_by_id = {r.seq_id: r for r in res_fast}

    # Sanity check class coverage
    assert fast_by_id["canon_rlk_tm"].receptor_class == "RLK"
    assert fast_by_id["cyto_rlck"].receptor_class == "RLCK"
    assert fast_by_id["anchored_rlck"].receptor_class == "RLCK"
    assert fast_by_id["unrecog_tm_rlk"].receptor_class == "RLK"
    assert fast_by_id["lysm_fallback_rlk"].receptor_class == "RLK"
    assert fast_by_id["lysm_fallback_rlk"].ectodomain_type == "LysM"
    assert fast_by_id["truncated_soluble_rlk"].receptor_class == "Soluble_or_Truncated_RLK"
    assert fast_by_id["canon_rlp"].receptor_class == "RLP"
    assert fast_by_id["gpi_prr"].receptor_class == "GPI-PRR"
    assert fast_by_id["secreted_ecto"].receptor_class == "Secreted_Ectodomain"
    assert fast_by_id["non_rlk_kinase"].receptor_class == "Other"
    assert fast_by_id["exclusion_nlr"].receptor_class == "Other"
    assert fast_by_id["tiny_kinase_frag"].receptor_class == "Other"

    for sid in seqs:
        rf = full_by_id[sid]
        rq = fast_by_id[sid]
        assert (
            rq.receptor_class,
            rq.ectodomain_type,
            rq.subfamily,
            rq.kinase_type,
        ) == (
            rf.receptor_class,
            rf.ectodomain_type,
            rf.subfamily,
            rf.kinase_type,
        )

    for skipped_id, expected_rule in (
        ("canon_rlk_tm", "rlk_fast_topology_invariant"),
        ("canon_rlk_no_tm", "rlk_fast_topology_invariant"),
        ("cyto_rlck", "rlck_fast_topology_invariant"),
        ("anchored_rlck", "rlck_fast_topology_invariant"),
    ):
        r = fast_by_id[skipped_id]
        assert r.topology_summary == "skipped_fast_topology"
        assert "topology_skipped_fast_mode" in r.evidence_flags
        assert "no_tm" not in r.evidence_flags
        assert "tm_not_detected" not in r.evidence_flags
        assert r.rule_matched == expected_rule

    report_path = tmp_path / "prr_report.tsv"
    write_prr_report_table(ev_fast, res_fast, report_path)
    with report_path.open("r", encoding="utf-8") as fh:
        rows = {row["seq_id"]: row for row in csv.DictReader(fh, delimiter="\t")}
    assert rows["canon_rlk_tm"]["has_sp"] == "NA"
    assert rows["canon_rlk_tm"]["tm_count"] == "NA"
    assert rows["cyto_rlck"]["has_sp"] == "NA"
    assert rows["cyto_rlck"]["tm_count"] == "NA"
    assert rows["canon_rlp"]["has_sp"] == "True"
    assert rows["canon_rlp"]["tm_count"] == "1"


def test_fast_topology_guards_without_itak_or_prefilter(monkeypatch) -> None:
    seqs = {
        "canon_rlk": _hrd_dfg_seq(900, 560),
    }
    pfam_map = {
        "canon_rlk": [
            DomainHit("canon_rlk", "LRR_8", "PF13855", "pfam", "LRR", 80, 460, 82, 458, 1e-25, 95.0),
            DomainHit("canon_rlk", "Pkinase", "PF00069", "pfam", "Kinase", 560, 840, 561, 838, 1e-60, 210.0),
        ],
    }

    class _FakeScanner:
        def __init__(self, hmm_path: Path | str, source_db: str = "pfam", **kwargs) -> None:
            self.source_db = source_db

        def scan(self, target_seqs: dict[str, str]) -> dict[str, list[DomainHit]]:
            return {sid: list(pfam_map.get(sid, [])) for sid in target_seqs}

    routed: list[set[str]] = []

    class _SpyTopo:
        def predict(self, target_seqs: dict[str, str]) -> dict[str, TopologyResult]:
            routed.append(set(target_seqs.keys()))
            return {
                sid: TopologyResult(
                    seq_id=sid,
                    backend="mock",
                    signal_peptide=TopologySegment("SP", 1, 24),
                    tm_helices=[TopologySegment("TM", 490, 512)],
                )
                for sid in target_seqs
            }

    import prrscan.pipeline as pipeline_mod

    monkeypatch.setattr(pipeline_mod, "HmmScanner", _FakeScanner)

    # Without iTAK HMM, canonical RLK must still be routed to topology
    run_pipeline(
        sequences=seqs,
        pfam_hmm_path=Path("dummy_pfam.hmm"),
        itak_hmm_path=None,
        topology_backend=_SpyTopo(),
        prefilter_hmm=True,
        fast_topology=True,
    )
    # With prefilter_hmm=False, nothing is skipped
    run_pipeline(
        sequences=seqs,
        pfam_hmm_path=Path("dummy_pfam.hmm"),
        itak_hmm_path=Path("dummy_itak.hmm"),
        topology_backend=_SpyTopo(),
        prefilter_hmm=False,
        fast_topology=True,
    )
    assert routed == [{"canon_rlk"}, {"canon_rlk"}]


def test_cli_fast_topology_flag() -> None:
    parser = build_parser()
    default_args = parser.parse_args(["scan", "in.fa", "--out-tsv", "out.tsv"])
    assert default_args.fast_topology is False
    fast_args = parser.parse_args(["scan", "in.fa", "--out-tsv", "out.tsv", "--fast-topology"])
    assert fast_args.fast_topology is True
