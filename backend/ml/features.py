"""Molecular graph featurization and batch collation for AmesNet."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from rdkit import Chem

from backend.chemistry.alerts.definitions import STRAINS

ATOM_ELEMENTS: tuple[str, ...] = ("C", "N", "O", "F", "P", "S", "Cl", "Br", "I", "B", "Si", "Se")
ATOM_DIM = 31  # 13 elem + 5 deg + 3 charge + 4 H + 4 hyb + 1 aromatic + 1 in_ring
BOND_DIM = 6   # 4 bond type + 1 conjugated + 1 in_ring
CONTEXT_DIM = 9  # 8 strains + 1 S9 flag

_HYB_MAP = {
    Chem.rdchem.HybridizationType.SP: 0,
    Chem.rdchem.HybridizationType.SP2: 1,
    Chem.rdchem.HybridizationType.SP3: 2,
}

_BOND_TYPE_MAP = {
    Chem.rdchem.BondType.SINGLE: 0,
    Chem.rdchem.BondType.DOUBLE: 1,
    Chem.rdchem.BondType.TRIPLE: 2,
    Chem.rdchem.BondType.AROMATIC: 3,
}

STRAIN_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(STRAINS)}


@dataclass(frozen=True)
class MolGraph:
    """Tensor representation of a single molecular graph."""

    x: torch.Tensor           # (N, ATOM_DIM)
    edge_index: torch.Tensor  # (2, E)
    edge_attr: torch.Tensor   # (E, BOND_DIM)


def _atom_features(atom: Chem.Atom) -> list[float]:
    sym = atom.GetSymbol()
    elem_vec = [0.0] * (len(ATOM_ELEMENTS) + 1)
    if sym in ATOM_ELEMENTS:
        elem_vec[ATOM_ELEMENTS.index(sym)] = 1.0
    else:
        elem_vec[-1] = 1.0

    deg = min(max(atom.GetDegree(), 0), 4)
    deg_vec = [1.0 if i == deg else 0.0 for i in range(5)]

    chg = min(max(atom.GetFormalCharge(), -1), 1)
    chg_vec = [1.0 if c == chg else 0.0 for c in (-1, 0, 1)]

    hs = min(max(atom.GetTotalNumHs(), 0), 3)
    h_vec = [1.0 if i == hs else 0.0 for i in range(4)]

    hyb_idx = _HYB_MAP.get(atom.GetHybridization(), 3)
    hyb_vec = [1.0 if i == hyb_idx else 0.0 for i in range(4)]

    arom = [1.0 if atom.GetIsAromatic() else 0.0]
    in_ring = [1.0 if atom.IsInRing() else 0.0]

    return elem_vec + deg_vec + chg_vec + h_vec + hyb_vec + arom + in_ring


def _bond_features(bond: Chem.Bond) -> list[float]:
    btype = _BOND_TYPE_MAP.get(bond.GetBondType(), 0)
    type_vec = [1.0 if i == btype else 0.0 for i in range(4)]
    conj = [1.0 if bond.GetIsConjugated() else 0.0]
    in_ring = [1.0 if bond.IsInRing() else 0.0]
    return type_vec + conj + in_ring


def mol_to_graph(mol: Chem.Mol) -> MolGraph:
    """Convert an RDKit Mol into a directed MolGraph with bidirectional edges."""
    atom_feats = [_atom_features(atom) for atom in mol.GetAtoms()]
    x = torch.tensor(atom_feats, dtype=torch.float32)

    src_list: list[int] = []
    dst_list: list[int] = []
    edge_feats: list[list[float]] = []

    for bond in mol.GetBonds():
        u = bond.GetBeginAtomIdx()
        v = bond.GetEndAtomIdx()
        bf = _bond_features(bond)
        src_list.extend([u, v])
        dst_list.extend([v, u])
        edge_feats.extend([bf, bf])

    if src_list:
        edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
        edge_attr = torch.tensor(edge_feats, dtype=torch.float32)
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, BOND_DIM), dtype=torch.float32)

    return MolGraph(x=x, edge_index=edge_index, edge_attr=edge_attr)


def make_context_vector(strain: str | None = None, s9: bool | None = None) -> list[float]:
    """Build the 9-d context vector (8 strain one-hot + 1 S9 flag).

    When strain is None (overall mode), returns an all-zero vector.
    """
    vec = [0.0] * CONTEXT_DIM
    if strain is not None and strain in STRAIN_TO_IDX:
        vec[STRAIN_TO_IDX[strain]] = 1.0
    if s9 is not None:
        vec[8] = 1.0 if s9 else 0.0
    return vec


def all_16_contexts() -> torch.Tensor:
    """Return a (16, 9) tensor covering all 8 strains x (-S9, +S9)."""
    rows = [make_context_vector(strain, s9) for s9 in (False, True) for strain in STRAINS]
    return torch.tensor(rows, dtype=torch.float32)


def collate_graphs(
    graphs: list[MolGraph],
    contexts: list[list[float]],
    labels: list[float] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Collate a list of MolGraphs and context vectors into a single batched graph."""
    xs: list[torch.Tensor] = []
    edge_indices: list[torch.Tensor] = []
    edge_attrs: list[torch.Tensor] = []
    batch_idx: list[torch.Tensor] = []

    node_offset = 0
    for g_idx, g in enumerate(graphs):
        n_nodes = g.x.size(0)
        xs.append(g.x)
        if g.edge_index.numel() > 0:
            edge_indices.append(g.edge_index + node_offset)
            edge_attrs.append(g.edge_attr)
        batch_idx.append(torch.full((n_nodes,), g_idx, dtype=torch.long))
        node_offset += n_nodes

    x_batched = torch.cat(xs, dim=0)
    if edge_indices:
        ei_batched = torch.cat(edge_indices, dim=1)
        ea_batched = torch.cat(edge_attrs, dim=0)
    else:
        ei_batched = torch.zeros((2, 0), dtype=torch.long)
        ea_batched = torch.zeros((0, BOND_DIM), dtype=torch.float32)

    batch_tensor = torch.cat(batch_idx, dim=0)
    ctx_tensor = torch.tensor(contexts, dtype=torch.float32)
    y_tensor = torch.tensor(labels, dtype=torch.float32) if labels is not None else None
    return x_batched, ei_batched, ea_batched, batch_tensor, ctx_tensor, y_tensor
