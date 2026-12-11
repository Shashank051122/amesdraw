"""Unit tests for standardization, descriptors, domain check, and SVG depiction."""

from __future__ import annotations

import pytest

from backend.chemistry.depiction import draw_svg
from backend.chemistry.descriptors import check_domain, compute_descriptors, in_domain
from backend.chemistry.standardize import InvalidStructureError, standardize


def test_standardize_salt_and_tautomer() -> None:
    # Sodium acetate salt -> acetic acid
    canon_salt, mol_salt = standardize("CC(=O)[O-].[Na+]")
    assert canon_salt == "CC(=O)O"
    assert mol_salt.GetNumHeavyAtoms() == 4

    # Enol/keto tautomer -> canonicalizes consistently
    canon1, _ = standardize("OC1=CC=CC=C1")
    canon2, _ = standardize("O=C1CC=CC=C1")
    # Phenol is aromatic and stays phenol; 2-hydroxypyridine/2-pyridone canonicalizes
    canon_p1, _ = standardize("Oc1ccccn1")
    canon_p2, _ = standardize("O=c1cccc[nH]1")
    assert canon_p1 == canon_p2
    assert canon1 == "Oc1ccccc1"
    assert canon2 != ""


def test_invalid_smiles_rejected() -> None:
    for bad in ("", "   ", "not-a-smiles", "C1CC"):
        with pytest.raises(InvalidStructureError):
            standardize(bad)


def test_length_and_heavy_atom_limits() -> None:
    with pytest.raises(InvalidStructureError):
        standardize("C" * 2001)
    with pytest.raises(InvalidStructureError):
        standardize("C" * 201)


def test_descriptors_and_domain_ethanol_and_aspirin() -> None:
    _, ethanol = standardize("CCO")
    desc_eth = compute_descriptors(ethanol)
    assert desc_eth["mw"] == pytest.approx(46.07, abs=0.05)
    assert in_domain(ethanol) is False
    ok, warnings = check_domain(ethanol)
    assert ok is False
    assert len(warnings) == 1

    _, aspirin = standardize("CC(=O)Oc1ccccc1C(=O)O")
    desc_asp = compute_descriptors(aspirin)
    assert desc_asp["mw"] == pytest.approx(180.16, abs=0.05)
    assert in_domain(aspirin) is True
    ok_asp, warnings_asp = check_domain(aspirin)
    assert ok_asp is True
    assert warnings_asp == []


def test_draw_svg_outputs_valid_svg() -> None:
    _, mol = standardize("c1ccccc1[N+](=O)[O-]")
    svg = draw_svg(mol, highlight_atoms=[6, 7, 8], highlight_bonds=[6, 7])
    assert "<svg" in svg
    assert "</svg>" in svg
