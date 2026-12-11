"""Structural alert matching and noisy-OR probability scoring."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from rdkit import Chem

from backend.chemistry.alerts.definitions import (
    ALERT_DEFINITIONS,
    NOISY_OR_BASE_RATE,
    STRAIN_TYPES,
    STRAINS,
    AlertDefinition,
)

# Pre-compile SMARTS patterns once at import time.
_COMPILED_PATTERNS: dict[str, tuple[Chem.Mol, ...]] = {
    alert.name: tuple(
        pat for smarts in alert.smarts if (pat := Chem.MolFromSmarts(smarts)) is not None
    )
    for alert in ALERT_DEFINITIONS
    if not alert.is_pah_rule
}


@dataclass(frozen=True)
class MatchedAlert:
    """A matched structural alert on a specific molecule."""

    name: str
    why: str
    atoms: list[int]
    bonds: list[int]
    weights: dict[str, tuple[float, float]]


def _bonds_within_atoms(mol: Chem.Mol, atom_indices: set[int]) -> list[int]:
    """Return bond indices whose endpoints are both in `atom_indices`."""
    bonds: list[int] = []
    for bond in mol.GetBonds():
        if bond.GetBeginAtomIdx() in atom_indices and bond.GetEndAtomIdx() in atom_indices:
            bonds.append(bond.GetIdx())
    return sorted(bonds)


def _match_pah_rings(mol: Chem.Mol) -> tuple[list[int], list[int]]:
    """Find connected components of >= 3 fused aromatic rings via RingInfo."""
    ring_info = mol.GetRingInfo()
    atom_rings = ring_info.AtomRings()
    aromatic_rings: list[set[int]] = []
    for ring in atom_rings:
        if all(mol.GetAtomWithIdx(idx).GetIsAromatic() for idx in ring):
            aromatic_rings.append(set(ring))

    if len(aromatic_rings) < 3:
        return [], []

    n = len(aromatic_rings)
    adj: list[list[int]] = [[] for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            # Two rings are fused if they share at least 2 atoms (a bond).
            if len(aromatic_rings[i] & aromatic_rings[j]) >= 2:
                adj[i].append(j)
                adj[j].append(i)

    visited = [False] * n
    matched_atoms: set[int] = set()
    for start in range(n):
        if visited[start]:
            continue
        comp: list[int] = []
        queue = deque([start])
        visited[start] = True
        while queue:
            cur = queue.popleft()
            comp.append(cur)
            for nxt in adj[cur]:
                if not visited[nxt]:
                    visited[nxt] = True
                    queue.append(nxt)
        if len(comp) >= 3:
            for ring_idx in comp:
                matched_atoms.update(aromatic_rings[ring_idx])

    if not matched_atoms:
        return [], []
    return sorted(matched_atoms), _bonds_within_atoms(mol, matched_atoms)


def _match_smarts_alert(mol: Chem.Mol, alert: AlertDefinition) -> tuple[list[int], list[int]]:
    """Return unique matched atom and bond indices for a SMARTS-based alert."""
    patterns = _COMPILED_PATTERNS.get(alert.name, ())
    atoms: set[int] = set()
    bonds: set[int] = set()
    for pat in patterns:
        for match in mol.GetSubstructMatches(pat):
            match_set = set(match)
            atoms.update(match_set)
            bonds.update(_bonds_within_atoms(mol, match_set))
    return sorted(atoms), sorted(bonds)


def match_alerts(mol: Chem.Mol) -> list[MatchedAlert]:
    """Match all structural alerts against an RDKit Mol."""
    matched: list[MatchedAlert] = []
    for alert in ALERT_DEFINITIONS:
        if alert.is_pah_rule:
            atoms, bonds = _match_pah_rings(mol)
        else:
            atoms, bonds = _match_smarts_alert(mol, alert)
        if atoms:
            matched.append(
                MatchedAlert(
                    name=alert.name,
                    why=alert.why,
                    atoms=atoms,
                    bonds=bonds,
                    weights=alert.weights,
                )
            )
    return matched


def score_alerts(
    mol: Chem.Mol, threshold: float = 0.5
) -> tuple[list[dict], list[MatchedAlert], float]:
    """Evaluate all 16 (strain, S9) tasks using noisy-OR over matched alerts.

    Returns:
        (tasks_list, matched_alerts, max_probability)
    """
    matched = match_alerts(mol)
    tasks: list[dict] = []
    max_p = 0.0

    for s9 in (False, True):
        for strain in STRAIN_INDEX_ORDER():
            survival = 1.0 - NOISY_OR_BASE_RATE
            drivers: list[str] = []
            for alert in matched:
                pair = alert.weights.get(strain)
                if pair is None:
                    continue
                w = pair[1] if s9 else pair[0]
                if w > 0:
                    survival *= 1.0 - w
                    drivers.append(alert.name)
            prob = round(1.0 - survival, 4)
            max_p = max(max_p, prob)
            tasks.append(
                {
                    "strain": strain,
                    "s9": s9,
                    "p": prob,
                    "positive": prob >= threshold,
                    "type": STRAIN_TYPES[strain],
                    "drivers": drivers,
                    "source": "rules",
                }
            )

    return tasks, matched, round(max_p, 4)


def STRAIN_INDEX_ORDER() -> list[str]:
    """Canonical strain column order: base-pair strains then frameshift strains."""
    return list(STRAINS)
