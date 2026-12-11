"""SMILES parsing and chemical structure standardization using RDKit."""

from __future__ import annotations

from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

# Silence noisy RDKit stderr warnings for expected invalid SMILES inputs.
RDLogger.DisableLog("rdApp.*")

MAX_SMILES_LENGTH = 2000
MAX_HEAVY_ATOMS = 200

_LARGEST_FRAGMENT = rdMolStandardize.LargestFragmentChooser()
_UNCHARGER = rdMolStandardize.Uncharger()
_TAUTOMER_ENUMERATOR = rdMolStandardize.TautomerEnumerator()


class InvalidStructureError(ValueError):
    """Raised when a SMILES string cannot be parsed or exceeds structural limits."""


def standardize(smiles: str) -> tuple[str, Chem.Mol]:
    """Parse and standardize a SMILES string into (canonical_smiles, mol).

    Applies LargestFragmentChooser, Uncharger, and TautomerEnumerator.Canonicalize.
    Enforces a maximum input length of 2000 characters and 200 heavy atoms.
    """
    if not isinstance(smiles, str):
        raise InvalidStructureError("SMILES must be a string.")
    cleaned = smiles.strip()
    if not cleaned:
        raise InvalidStructureError("Please enter or draw a chemical structure.")
    if len(cleaned) > MAX_SMILES_LENGTH:
        raise InvalidStructureError(
            f"SMILES length ({len(cleaned)}) exceeds the {MAX_SMILES_LENGTH}-character limit."
        )

    mol = Chem.MolFromSmiles(cleaned)
    if mol is None:
        raise InvalidStructureError(
            "That structure could not be read. Check the SMILES or redraw the molecule."
        )

    if mol.GetNumHeavyAtoms() == 0:
        raise InvalidStructureError("Structure contains no heavy atoms.")
    if mol.GetNumHeavyAtoms() > MAX_HEAVY_ATOMS:
        raise InvalidStructureError(
            f"Structure has {mol.GetNumHeavyAtoms()} heavy atoms (limit: {MAX_HEAVY_ATOMS})."
        )

    mol = _LARGEST_FRAGMENT.choose(mol)
    mol = _UNCHARGER.uncharge(mol)
    mol = _TAUTOMER_ENUMERATOR.Canonicalize(mol)
    Chem.SanitizeMol(mol)

    if mol.GetNumHeavyAtoms() == 0:
        raise InvalidStructureError("Standardized structure contains no heavy atoms.")
    if mol.GetNumHeavyAtoms() > MAX_HEAVY_ATOMS:
        raise InvalidStructureError(
            f"Structure has {mol.GetNumHeavyAtoms()} heavy atoms (limit: {MAX_HEAVY_ATOMS})."
        )

    canonical_smiles = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
    # Re-parse canonical SMILES so atom indices align cleanly with canonical representation.
    canonical_mol = Chem.MolFromSmiles(canonical_smiles)
    if canonical_mol is None:
        raise InvalidStructureError("Standardized structure could not be re-parsed.")
    return canonical_smiles, canonical_mol
