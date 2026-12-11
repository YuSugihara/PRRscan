"""Unit tests for TMbed / DeepTMHMM2 / Phobius topology parsers."""

from pathlib import Path

from prrscan.topology.external import (
    ExternalTopologyBackend,
    parse_3line_file,
    parse_3line_topology,
    parse_phobius_short_file,
)


def test_parse_tmbed_3line_sp_and_tm() -> None:
    # S (1-4), . OUT (5-8), h out->in TM (9-12), . IN (13-16)
    topo_str = "SSSS....hhhh...."
    res = parse_3line_topology("AtFLS2", topo_str, backend="tmbed")
    assert res.has_sp is True
    assert res.signal_peptide.start == 1
    assert res.signal_peptide.end == 4
    assert res.tm_count == 1
    assert res.tm_helices[0].start == 9
    assert res.tm_helices[0].end == 12
    assert [s.label for s in res.segments] == ["SP", "OUT", "TM", "IN"]


def test_parse_deeptmhmm_3line() -> None:
    topo_str = "SSSOOOMMMIII"
    res = parse_3line_topology("AtCERK1", topo_str, backend="deeptmhmm2")
    assert res.has_sp is True
    assert res.tm_count == 1
    assert [s.label for s in res.segments] == ["SP", "OUT", "TM", "IN"]


def test_parse_tmbed_format4_3line() -> None:
    topo_str = "SSSSoooohhhhiiii"
    res = parse_3line_topology("AtEFR", topo_str, backend="tmbed")
    assert res.has_sp is True
    assert res.tm_count == 1
    assert res.tm_helices[0].start == 9
    assert res.tm_helices[0].end == 12
    assert [s.label for s in res.segments] == ["SP", "OUT", "TM", "IN"]


def test_parse_3line_file_and_external_backend(tmp_path: Path) -> None:
    content = (
        ">seq1 description ignored\n"
        "MAAAAKKKKLLLLPPPP\n"
        "SSSS....hhhh.....\n"
        ">seq2\n"
        "MGGGGSSSS\n"
        ".........\n"
    )
    f = tmp_path / "preds.3line"
    f.write_text(content, encoding="utf-8")

    parsed = parse_3line_file(f)
    assert parsed["seq1"].has_sp is True
    assert parsed["seq1"].tm_count == 1
    assert parsed["seq2"].has_sp is False
    assert parsed["seq2"].tm_count == 0

    backend = ExternalTopologyBackend(f, fmt="3line")
    out = backend.predict({"seq1": "MAAAAKKKKLLLLPPPP", "seq3": "MMMM"})
    assert out["seq1"].tm_count == 1
    assert out["seq3"].backend == "3line:missing"


def test_parse_phobius_short(tmp_path: Path) -> None:
    content = (
        "SEQENCE ID                     TM SP PREDICTION\n"
        "AtFLS2                          1  Y n5-15c22/23o805-827i\n"
        "AtRLP23                         1  Y n4-14c20/21o790-812i\n"
    )
    f = tmp_path / "phobius.txt"
    f.write_text(content, encoding="utf-8")
    parsed = parse_phobius_short_file(f)
    assert parsed["AtFLS2"].has_sp is True
    assert parsed["AtFLS2"].signal_peptide.end == 22
    assert parsed["AtFLS2"].tm_helices[0].start == 805
    assert parsed["AtFLS2"].tm_helices[0].end == 827
