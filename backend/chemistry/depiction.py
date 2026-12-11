"""2D SVG molecule depiction with substructure highlighting via RDKit."""

from __future__ import annotations

from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D


def draw_svg(
    mol: Chem.Mol,
    highlight_atoms: list[int] | None = None,
    highlight_bonds: list[int] | None = None,
    size: tuple[int, int] = (420, 320),
) -> str:
    """Render an RDKit Mol to a clean 2D SVG with optional atom/bond highlights."""
    width, height = size
    work_mol = Chem.Mol(mol)
    rdDepictor.Compute2DCoords(work_mol)
    prepared = rdMolDraw2D.PrepareMolForDrawing(work_mol)

    drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
    opts = drawer.drawOptions()
    opts.clearBackground = False
    opts.padding = 0.08
    opts.bondLineWidth = 1.8

    atoms = sorted(set(highlight_atoms or []))
    bonds = sorted(set(highlight_bonds or []))

    # Soft coral highlight color matching the macOS danger/warning aesthetic.
    highlight_rgba = (1.0, 0.27, 0.23, 0.28)
    atom_colors = {idx: highlight_rgba for idx in atoms}
    bond_colors = {idx: highlight_rgba for idx in bonds}

    drawer.DrawMolecule(
        prepared,
        highlightAtoms=atoms,
        highlightAtomColors=atom_colors,
        highlightBonds=bonds,
        highlightBondColors=bond_colors,
    )
    drawer.FinishDrawing()
    svg = drawer.GetDrawingText()
    return svg.strip()
