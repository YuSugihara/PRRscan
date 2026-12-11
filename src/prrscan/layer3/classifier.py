"""Declarative YAML rule classifier for RLK, RLCK, RLP, and future GPI-PRR classes."""

from __future__ import annotations

from importlib import resources
from pathlib import Path
from typing import Any

import yaml

from prrscan.hmm.registry import RLP_CANONICAL_ECTODOMAINS, is_wak_core_domain
from prrscan.models import ClassificationResult, ProteinEvidence


def load_rules(path: Path | str | None = None) -> list[dict[str, Any]]:
    """Load classification rules from YAML file (defaults to bundled rules.yaml)."""
    if path is None:
        raw_text = (
            resources.files("prrscan.data").joinpath("rules.yaml").read_text(encoding="utf-8")
        )
    else:
        raw_text = Path(path).read_text(encoding="utf-8")
    data = yaml.safe_load(raw_text)
    return list(data.get("rules", []))


def _extract_features(ev: ProteinEvidence) -> dict[str, Any]:
    integ = ev.integrated
    topo = ev.topology
    has_kinase = bool(integ and integ.kinase_hits)
    has_kinase_fragment = bool(integ and integ.has_kinase_fragment)
    has_ectodomain = bool(
        integ and (integ.ectodomain_hits or integ.primary_ectodomain_category != "None")
    )
    has_exclusion_domain = bool(integ and integ.exclusion_hits)
    has_wak_core = bool(
        integ and any(is_wak_core_domain(h.hmm_accession, h.hmm_name) for h in integ.ectodomain_hits)
    )
    has_rlp_ectodomain = bool(
        integ
        and integ.primary_ectodomain_category in RLP_CANONICAL_ECTODOMAINS
        and (integ.primary_ectodomain_category != "WAK/EGF" or has_wak_core)
    )
    has_tm = bool(topo and topo.has_tm)
    has_sp = bool(topo and topo.has_sp)
    has_gpi = bool(topo and topo.gpi_anchor and topo.gpi_anchor.predicted)
    topology_consistent = bool(integ and integ.topology_consistent)
    rlp_topology_valid = bool(
        topology_consistent
        and integ is not None
        and (integ.cytoplasmic_tail_length is None or integ.cytoplasmic_tail_length <= 250)
    )
    itak_rlk_pelle = bool(integ and integ.itak_subfamily is not None)
    is_rlck_subfamily = bool(integ and integ.itak_subfamily and integ.itak_subfamily.startswith("RLCK"))
    is_non_rlk_itak_kinase = bool(integ and integ.itak_hits and integ.itak_subfamily is None)
    return {
        "has_kinase": has_kinase,
        "has_kinase_fragment": has_kinase_fragment,
        "has_ectodomain": has_ectodomain,
        "has_exclusion_domain": has_exclusion_domain,
        "has_rlp_ectodomain": has_rlp_ectodomain,
        "has_tm": has_tm,
        "has_sp": has_sp,
        "has_gpi": has_gpi,
        "topology_consistent": topology_consistent,
        "rlp_topology_valid": rlp_topology_valid,
        "itak_rlk_pelle": itak_rlk_pelle,
        "is_rlck_subfamily": is_rlck_subfamily,
        "is_non_rlk_itak_kinase": is_non_rlk_itak_kinase,
    }


def _rule_matches(when: dict[str, Any], features: dict[str, Any]) -> bool:
    for key, expected in when.items():
        if key not in features:
            return False
        if features[key] != expected:
            return False
    return True


class RuleClassifier:
    """Evaluates declarative YAML rules over Layer 2 ProteinEvidence."""

    def __init__(self, rules_path: Path | str | None = None) -> None:
        self.rules = load_rules(rules_path)

    def classify(self, ev: ProteinEvidence) -> ClassificationResult:
        features = _extract_features(ev)
        integ = ev.integrated
        topo = ev.topology

        ectodomain_type = integ.primary_ectodomain_category if integ else "None"
        if (
            ectodomain_type == "None"
            and features["has_kinase"]
            and features["has_tm"]
            and not features["is_rlck_subfamily"]
        ):
            ectodomain_type = "Other"

        subfamily = "NA"
        if integ and integ.itak_subfamily:
            subfamily = integ.itak_subfamily
        elif (
            ectodomain_type not in ("None", "Other")
            and not features["has_kinase"]
            and not features["has_kinase_fragment"]
            and not features["itak_rlk_pelle"]
        ):
            if features["has_rlp_ectodomain"] and not features["has_exclusion_domain"]:
                if features["has_tm"] and features["rlp_topology_valid"]:
                    subfamily = f"{ectodomain_type}-RLP"
                elif features["has_gpi"] and not features["has_tm"]:
                    subfamily = f"{ectodomain_type}-GPI-PRR"
                elif features["has_sp"] and not features["has_tm"] and not features["has_gpi"]:
                    subfamily = f"{ectodomain_type}-Secreted"
                else:
                    subfamily = ectodomain_type
            else:
                subfamily = ectodomain_type

        topo_summary = topo.summary() if topo else "no_topology"
        flags = list(integ.topology_flags) if integ else []

        for rule in self.rules:
            if _rule_matches(rule.get("when", {}), features):
                extra_flags = rule.get("add_flags", [])
                return ClassificationResult(
                    seq_id=ev.seq_id,
                    receptor_class=rule["receptor_class"],
                    ectodomain_type=ectodomain_type,
                    subfamily=subfamily,
                    kinase_type=ev.kinase_motif.kinase_type,
                    topology_summary=topo_summary,
                    evidence_flags=flags + list(extra_flags),
                    rule_matched=rule["name"],
                    metadata={
                        "architecture": integ.architecture if integ else "",
                        "kinase_details": ev.kinase_motif.details,
                    },
                )

        return ClassificationResult(
            seq_id=ev.seq_id,
            receptor_class="Other",
            ectodomain_type=ectodomain_type,
            subfamily=subfamily,
            kinase_type=ev.kinase_motif.kinase_type,
            topology_summary=topo_summary,
            evidence_flags=flags,
            rule_matched="fallback",
        )

    def classify_all(self, evidences: list[ProteinEvidence]) -> list[ClassificationResult]:
        return [self.classify(ev) for ev in evidences]
