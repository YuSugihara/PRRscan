"""Unit tests for core dataclasses and FASTA/TSV/JSON I/O."""

from pathlib import Path

from prrscan.io import read_fasta, write_fasta, write_json, write_tsv
from prrscan.models import ClassificationResult, GPISlot, TopologyResult, TopologySegment


def test_fasta_roundtrip(tmp_path: Path) -> None:
    long_seq = "M" * 120
    seqs = {
        "protA": long_seq,
        "protB": "MASSSGGGGHHHH",
    }
    fasta_path = tmp_path / "test.fasta"
    write_fasta({"protA": long_seq + "*", "protB": "MASSSGGGGHHHH"}, fasta_path)
    lines = fasta_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 4
    assert lines[0] == ">protA"
    assert lines[1] == long_seq + "*"
    loaded = read_fasta(fasta_path)
    assert loaded == seqs

    wrapped_path = tmp_path / "wrapped.fasta"
    write_fasta({"protA": long_seq}, wrapped_path, width=80)
    wrapped_lines = wrapped_path.read_text(encoding="utf-8").splitlines()
    assert len(wrapped_lines) == 3
    assert len(wrapped_lines[1]) == 80
    assert len(wrapped_lines[2]) == 40
    assert read_fasta(wrapped_path) == {"protA": long_seq}


def test_topology_summary_with_gpi_slot() -> None:
    topo = TopologyResult(
        seq_id="LLG1",
        backend="mock",
        signal_peptide=TopologySegment("SP", 1, 22),
        tm_helices=[],
        gpi_anchor=GPISlot(predicted=True, omega_site=145, score=0.95, backend="netgpi"),
    )
    assert topo.has_sp is True
    assert topo.has_tm is False
    assert "SP(1-22)" in topo.summary()
    assert "TMx0" in topo.summary()
    assert "GPI(145)" in topo.summary()


def test_tsv_and_json_export(tmp_path: Path) -> None:
    results = [
        ClassificationResult(
            seq_id="AtFLS2|Arabidopsis",
            receptor_class="RLK",
            ectodomain_type="LRR",
            subfamily="LRR-XII",
            kinase_type="non-RD",
            topology_summary="SP(1-23);TMx1(805-827)",
            evidence_flags=[],
            rule_matched="rlk_canonical",
        )
    ]
    tsv_path = tmp_path / "out.tsv"
    json_path = tmp_path / "out.json"
    write_tsv(results, tsv_path)
    write_json(results, json_path)

    tsv_text = tsv_path.read_text(encoding="utf-8")
    assert "AtFLS2|Arabidopsis" in tsv_text
    assert "non-RD" in tsv_text
    assert "rlk_canonical" in json_path.read_text(encoding="utf-8")
