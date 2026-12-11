"""Unit tests for structural alerts and noisy-OR scoring."""

from __future__ import annotations

import pytest

from backend.chemistry.alerts.engine import match_alerts, score_alerts
from backend.chemistry.standardize import standardize


@pytest.mark.parametrize(
    ("smiles", "expected_alert"),
    [
        ("c1ccccc1[N+](=O)[O-]", "Aromatic nitro"),
        ("Nc1ccc2ccccc2c1", "Primary aromatic amine"),
        ("C1OC1", "Epoxide"),
        ("CN(C)N=O", "N-nitroso"),
        ("CCN(CCCl)CCCl", "Nitrogen/sulfur mustard"),
        ("CCOS(=O)(=O)OCC", "Alkyl sulfonate/sulfate"),
        ("CN=[N+]=[N-]", "Azide"),
        ("NN", "Hydrazine"),
        ("C=CC=O", "alpha,beta-unsat. aldehyde"),
        ("c1ccc2cc3ccccc3cc2c1", "Polycyclic aromatic (>=3 fused aromatic rings)"),
        ("c1ccc2c(c1)ccc3c2ccc4ccccc43", "Polycyclic aromatic (>=3 fused aromatic rings)"),
        ("c1ccccc1N=Nc2ccccc2", "Aromatic azo"),
    ],
)
def test_positive_structural_alerts(smiles: str, expected_alert: str) -> None:
    _, mol = standardize(smiles)
    matched = match_alerts(mol)
    names = {m.name for m in matched}
    assert expected_alert in names, f"Expected {expected_alert!r} for {smiles}, got {names}"


@pytest.mark.parametrize(
    "smiles",
    [
        "CCO",  # ethanol
        "c1ccccc1",  # benzene
        "CC(=O)Nc1ccc(O)cc1",  # paracetamol
        "CC(=O)Oc1ccccc1C(=O)O",  # aspirin
        "CC(C)Cc1ccc(C(C)C(=O)O)cc1",  # ibuprofen
    ],
)
def test_negative_molecules_have_no_alerts(smiles: str) -> None:
    _, mol = standardize(smiles)
    matched = match_alerts(mol)
    assert matched == [], f"Expected no alerts for {smiles}, got {[m.name for m in matched]}"


def test_aromatic_amine_higher_p_with_s9_on_ta98() -> None:
    _, mol = standardize("Nc1ccc2ccccc2c1")  # 2-naphthylamine
    tasks, _, _ = score_alerts(mol, threshold=0.5)
    ta98_minus = next(t for t in tasks if t["strain"] == "TA98" and t["s9"] is False)
    ta98_plus = next(t for t in tasks if t["strain"] == "TA98" and t["s9"] is True)
    assert ta98_plus["p"] > ta98_minus["p"]
    assert ta98_plus["positive"] is True
    assert ta98_minus["positive"] is False


def test_azide_salt_and_phenyl_azide_match() -> None:
    # Organic azide
    _, phenyl_azide = standardize("c1ccccc1N=[N+]=[N-]")
    assert "Azide" in {m.name for m in match_alerts(phenyl_azide)}
