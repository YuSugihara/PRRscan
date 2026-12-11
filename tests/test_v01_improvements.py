"""Unit tests for v0.1 improvements: PF03009 GDPD, iTAK top-hit guard, staged prefiltering, and FASTA export."""

from pathlib import Path

from prrscan.cli import main as cli_main
from prrscan.hmm.registry import categorize_pfam
from prrscan.io import read_fasta, write_fasta
from prrscan.layer2.integrator import integrate_evidence
from prrscan.layer3.classifier import RuleClassifier
from prrscan.models import DomainHit, TopologyResult, TopologySegment
from prrscan.pipeline import run_pipeline
from prrscan.topology.base import TopologyBackend


def _kinase_seq() -> str:
    return "G" * 20 + "VAVK" + "A" * 80 + "HRDVKSS" + "N" * 18 + "DFG" + "T" * 90


def test_pf03009_gdpd_categorization() -> None:
    assert categorize_pfam("PF03009.24", "GDPD") == "Other_Ectodomain"
    assert categorize_pfam("", "GDPD") == "Other_Ectodomain"


def test_non_rlk_top_itak_hit_blocks_rlk_subfamily() -> None:
    k_seq = _kinase_seq()
    seq = "M" * 50 + k_seq
    domains = [
        DomainHit("MAP3K", "Pkinase", "PF00069", "pfam", "Kinase", 51, len(seq), 52, len(seq), 1e-50, 180.0),
        DomainHit("MAP3K", "STE_STE11", "", "itak", "iTAK_Other", 51, len(seq), 52, len(seq), 1e-80, 320.0),
        DomainHit("MAP3K", "RLK-Pelle_LRR-XII-1", "", "itak", "iTAK_RLK", 51, len(seq), 52, len(seq), 1e-20, 95.0),
    ]
    ev = integrate_evidence("MAP3K", seq, domains)
    assert ev.integrated is not None
    assert ev.integrated.itak_subfamily is None
    res = RuleClassifier().classify(ev)
    assert res.receptor_class == "Other"


def test_short_kinase_hit_guard_and_lysm_corroboration() -> None:
    # 1. Spurious <100aa kinase hit should be ignored
    ev_short = integrate_evidence(
        "frag",
        "A" * 200,
        [DomainHit("frag", "Pkinase", "PF00069", "pfam", "Kinase", 10, 60, 12, 58, 1e-4, 20.0)],
    )
    assert ev_short.integrated is not None
    assert not ev_short.integrated.kinase_hits
    assert ev_short.kinase_motif.kinase_type == "None"

    # 2. Corroborating RLK-Pelle_LysM fallback when Pfam LysM is absent
    k_seq = _kinase_seq()
    seq = "M" * 25 + "L" * 200 + "V" * 22 + k_seq
    topo = TopologyResult(
        seq_id="OsCERK1",
        backend="mock",
        signal_peptide=TopologySegment("SP", 1, 25),
        tm_helices=[TopologySegment("TM", 226, 247)],
    )
    domains = [
        DomainHit("OsCERK1", "Pkinase", "PF00069", "pfam", "Kinase", 260, len(seq), 262, len(seq), 1e-50, 180.0),
        DomainHit("OsCERK1", "RLK-Pelle_LysM", "", "itak", "iTAK_RLK", 260, len(seq), 262, len(seq), 1e-80, 330.0),
    ]
    ev_lysm = integrate_evidence("OsCERK1", seq, domains, topo)
    res_lysm = RuleClassifier().classify(ev_lysm)
    assert res_lysm.receptor_class == "RLK"
    assert res_lysm.ectodomain_type == "LysM"
    assert "ecto_inferred_from_kinase_subfamily" in res_lysm.evidence_flags


def test_cli_domain_fasta_export_and_staged_prefilter(tmp_path: Path, monkeypatch) -> None:
    # Build minimal dummy FASTA + 3-line topology file and fake HmmScanner to avoid HMM file dependency
    fasta_path = tmp_path / "proteome.fasta"
    topo_path = tmp_path / "topo.3line"
    out_tsv = tmp_path / "out.tsv"
    out_kin = tmp_path / "kinase.fasta"
    out_ecto = tmp_path / "ecto.fasta"

    k_seq = _kinase_seq()
    rlk_seq = "M" * 25 + "L" * 200 + "V" * 22 + "R" * 10 + k_seq
    other_seq = "A" * 120

    write_fasta({"AtRLK1": rlk_seq, "CytoProt": other_seq}, fasta_path)
    topo_path.write_text(
        f">AtRLK1\n{rlk_seq}\n{'S'*25}{'o'*200}{'h'*22}{'i'*(len(rlk_seq)-247)}\n",
        encoding="utf-8",
    )

    class _FakeScanner:
        def __init__(self, hmm_path, source_db="pfam", **kwargs) -> None:
            self.source_db = source_db

        def scan(self, sequences: dict[str, str]) -> dict[str, list[DomainHit]]:
            out: dict[str, list[DomainHit]] = {sid: [] for sid in sequences}
            for sid, seq in sequences.items():
                if sid == "AtRLK1":
                    if self.source_db == "pfam":
                        out[sid] = [
                            DomainHit(sid, "LRR_8", "PF13855", "pfam", "LRR", 40, 210, 42, 208, 1e-20, 80.0),
                            DomainHit(sid, "Pkinase", "PF00069", "pfam", "Kinase", 258, len(seq), 260, len(seq), 1e-50, 180.0),
                        ]
                    elif self.source_db == "itak":
                        out[sid] = [
                            DomainHit(sid, "RLK-Pelle_LRR-XII-1", "", "itak", "iTAK_RLK", 258, len(seq), 260, len(seq), 1e-60, 210.0),
                        ]
            return out

    import prrscan.pipeline as pipeline_mod

    monkeypatch.setattr(pipeline_mod, "HmmScanner", _FakeScanner)

    rc = cli_main(
        [
            "scan",
            str(fasta_path),
            "--pfam-hmm",
            "dummy.hmm",
            "--itak-hmm",
            "dummy_itak.hmm",
            "--mode",
            "rlk",
            "--topology-backend",
            "external",
            "--topology-file",
            str(topo_path),
            "--out-tsv",
            str(out_tsv),
            "--out-kinase-fasta",
            str(out_kin),
            "--out-ecto-fasta",
            str(out_ecto),
        ]
    )
    assert rc == 0
    assert "AtRLK1\tRLK\tLRR\tLRR-XII-1\tRD" in out_tsv.read_text(encoding="utf-8")
    kin_fa = read_fasta(out_kin)
    ecto_fa = read_fasta(out_ecto)
    assert list(kin_fa.keys()) == ["AtRLK1"]
    assert list(ecto_fa.keys()) == ["AtRLK1"]
    assert len(kin_fa["AtRLK1"]) == len(rlk_seq) - 257
    assert len(ecto_fa["AtRLK1"]) == 200
