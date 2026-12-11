"""Physicochemical descriptors and applicability-domain checks."""

from __future__ import annotations

from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, rdMolDescriptors

MIN_DOMAIN_MW = 100.0
MAX_DOMAIN_MW = 1000.0


def compute_descriptors(mol: Chem.Mol) -> dict[str, float | int]:
    """Compute physicochemical descriptors for an RDKit Mol."""
    return {
        "mw": round(float(Descriptors.MolWt(mol)), 2),
        "logp": round(float(Crippen.MolLogP(mol)), 2),
        "tpsa": round(float(rdMolDescriptors.CalcTPSA(mol)), 2),
        "hbd": int(rdMolDescriptors.CalcNumHBD(mol)),
        "hba": int(rdMolDescriptors.CalcNumHBA(mol)),
        "rotb": int(rdMolDescriptors.CalcNumRotatableBonds(mol)),
        "heavy_atoms": int(mol.GetNumHeavyAtoms()),
    }


def check_domain(mol: Chem.Mol) -> tuple[bool, list[str]]:
    """Check whether the molecule is within the 100-1000 Da applicability domain."""
    mw = float(Descriptors.MolWt(mol))
    if MIN_DOMAIN_MW <= mw <= MAX_DOMAIN_MW:
        return True, []
    return False, [
        f"Molecular weight ({mw:.1f} Da) is outside the 100-1000 Da applicability domain; "
        "predictions may be less reliable."
    ]


def in_domain(mol: Chem.Mol) -> bool:
    """Return True if molecular weight is within 100-1000 Da."""
    ok, _ = check_domain(mol)
    return ok
