"""Prediction service combining RDKit chemistry, structural alerts, and optional AmesNet."""

from __future__ import annotations

from typing import Any

from backend.chemistry.alerts.definitions import STRAIN_TYPES, STRAINS
from backend.chemistry.alerts.engine import score_alerts
from backend.chemistry.depiction import draw_svg
from backend.chemistry.descriptors import check_domain, compute_descriptors
from backend.chemistry.standardize import standardize
from backend.ml.inference import AmesPredictor


def predict_molecule(
    smiles: str,
    threshold: float = 0.5,
    predictor: AmesPredictor | None = None,
) -> dict[str, Any]:
    """Run standardization, descriptors, alert highlighting, and GNN/rule prediction."""
    canonical_smiles, mol = standardize(smiles)
    descriptors = compute_descriptors(mol)
    in_dom, warnings = check_domain(mol)

    rule_tasks, matched_alerts, max_rule_p = score_alerts(mol, threshold=threshold)

    highlight_atoms: list[int] = []
    highlight_bonds: list[int] = []
    alerts_payload: list[dict[str, Any]] = []
    for alert in matched_alerts:
        highlight_atoms.extend(alert.atoms)
        highlight_bonds.extend(alert.bonds)
        alerts_payload.append(
            {
                "name": alert.name,
                "why": alert.why,
                "atoms": alert.atoms,
                "bonds": alert.bonds,
            }
        )

    svg = draw_svg(mol, highlight_atoms=highlight_atoms, highlight_bonds=highlight_bonds)

    if predictor is not None and predictor.available and predictor.mode == "per_strain":
        mode = "trained_gnn_per_strain"
        probs_16 = predictor.predict_per_strain(mol)
        tasks: list[dict[str, Any]] = []
        idx = 0
        for s9 in (False, True):
            for strain in STRAINS:
                p = probs_16[idx]
                idx += 1
                drivers = [
                    a.name
                    for a in matched_alerts
                    if strain in a.weights and a.weights[strain][1 if s9 else 0] > 0
                ]
                tasks.append(
                    {
                        "strain": strain,
                        "s9": s9,
                        "p": p,
                        "positive": p >= threshold,
                        "type": STRAIN_TYPES[strain],
                        "drivers": drivers,
                        "source": "gnn",
                    }
                )
        overall_p = round(max(probs_16), 4)
        overall = {"p": overall_p, "positive": overall_p >= threshold, "source": "gnn"}
    elif predictor is not None and predictor.available and predictor.mode == "overall":
        mode = "trained_gnn_overall"
        overall_p = predictor.predict_overall(mol)
        overall = {"p": overall_p, "positive": overall_p >= threshold, "source": "gnn"}
        tasks = rule_tasks
    else:
        mode = "rule_based"
        overall = {"p": max_rule_p, "positive": max_rule_p >= threshold, "source": "rules"}
        tasks = rule_tasks

    return {
        "smiles": canonical_smiles,
        "mode": mode,
        "descriptors": descriptors,
        "in_domain": in_dom,
        "warnings": warnings,
        "overall": overall,
        "tasks": tasks,
        "alerts": alerts_payload,
        "svg": svg,
    }
