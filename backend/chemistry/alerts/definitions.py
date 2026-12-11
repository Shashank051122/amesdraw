"""Illustrative structural alert SMARTS table for Ames mutagenicity screening.

NOTE: The per-strain (-S9, +S9) weights below are illustrative educational heuristics
derived from classical Salmonella mutagenicity structural alerts. They are NOT
empirically fitted clinical or regulatory parameters.
"""

from __future__ import annotations

from dataclasses import dataclass

STRAIN_INFO: list[tuple[str, str]] = [
    ("TA100", "base-pair"),
    ("TA102", "base-pair"),
    ("TA104", "base-pair"),
    ("TA1535", "base-pair"),
    ("TA97", "frameshift"),
    ("TA98", "frameshift"),
    ("TA1537", "frameshift"),
    ("TA1538", "frameshift"),
]

STRAINS: list[str] = [s for s, _ in STRAIN_INFO]
STRAIN_TYPES: dict[str, str] = dict(STRAIN_INFO)

NOISY_OR_BASE_RATE = 0.04


@dataclass(frozen=True)
class AlertDefinition:
    """Definition of a single structural alert."""

    name: str
    smarts: tuple[str, ...]
    why: str
    # Mapping: strain -> (minus_s9_weight, plus_s9_weight)
    weights: dict[str, tuple[float, float]]
    is_pah_rule: bool = False


ALERT_DEFINITIONS: tuple[AlertDefinition, ...] = (
    AlertDefinition(
        name="Aromatic nitro",
        smarts=("c[N+](=O)[O-]", "cN(=O)=O"),
        why="nitroreduction -> hydroxylamine -> DNA adducts",
        weights={
            "TA98": (0.80, 0.70),
            "TA100": (0.70, 0.60),
            "TA97": (0.55, 0.50),
            "TA1537": (0.50, 0.45),
            "TA1538": (0.60, 0.55),
            "TA1535": (0.20, 0.20),
            "TA102": (0.20, 0.20),
            "TA104": (0.20, 0.20),
        },
    ),
    AlertDefinition(
        name="Primary aromatic amine",
        smarts=("c[NX3;H2]",),
        why="CYP N-hydroxylation by S9 -> nitrenium ion",
        weights={
            "TA98": (0.15, 0.65),
            "TA1538": (0.15, 0.60),
            "TA100": (0.10, 0.40),
            "TA97": (0.10, 0.40),
            "TA1537": (0.10, 0.40),
        },
    ),
    AlertDefinition(
        name="N-hydroxy aryl amine",
        smarts=("c[NX3][OX2H]",),
        why="proximate mutagen of aromatic amines",
        weights={
            "TA98": (0.70, 0.70),
            "TA100": (0.55, 0.55),
            "TA1538": (0.65, 0.65),
        },
    ),
    AlertDefinition(
        name="Aromatic azo",
        smarts=("c[NX2]=[NX2]c",),
        why="azo reduction releases aromatic amines",
        weights={
            "TA98": (0.20, 0.60),
            "TA1538": (0.20, 0.50),
            "TA100": (0.15, 0.35),
        },
    ),
    AlertDefinition(
        name="N-nitroso",
        smarts=("[#7][NX2]=O",),
        why="alpha-hydroxylation -> alkyl diazonium",
        weights={
            "TA100": (0.30, 0.70),
            "TA1535": (0.30, 0.70),
            "TA98": (0.10, 0.30),
            "TA104": (0.20, 0.40),
        },
    ),
    AlertDefinition(
        name="Epoxide",
        smarts=("C1OC1",),
        why="direct alkylating agent",
        weights={
            "TA100": (0.75, 0.65),
            "TA1535": (0.75, 0.65),
            "TA104": (0.50, 0.45),
            "TA98": (0.20, 0.15),
        },
    ),
    AlertDefinition(
        name="Aziridine",
        smarts=("C1NC1",),
        why="direct alkylating agent",
        weights={
            "TA100": (0.75, 0.65),
            "TA1535": (0.75, 0.65),
            "TA104": (0.45, 0.40),
            "TA102": (0.40, 0.35),
        },
    ),
    AlertDefinition(
        name="Nitrogen/sulfur mustard",
        smarts=("[NX3,SX2][CH2][CH2][Cl,Br,I]",),
        why="aziridinium/episulfonium formation",
        weights={
            "TA100": (0.80, 0.75),
            "TA1535": (0.80, 0.75),
            "TA102": (0.45, 0.45),
            "TA104": (0.45, 0.45),
        },
    ),
    AlertDefinition(
        name="Alkyl halide (weak)",
        smarts=("[CX4][Cl,Br,I]",),
        why="SN2 alkylation of DNA bases",
        weights={
            "TA100": (0.35, 0.30),
            "TA1535": (0.35, 0.30),
            "TA104": (0.20, 0.20),
        },
    ),
    AlertDefinition(
        name="Alkyl sulfonate/sulfate",
        smarts=("[CX4]O[SX4](=O)(=O)",),
        why="direct alkylating agent",
        weights={
            "TA100": (0.70, 0.65),
            "TA1535": (0.70, 0.65),
            "TA104": (0.35, 0.35),
        },
    ),
    AlertDefinition(
        name="Azide",
        smarts=("N=[N+]=[N-]",),
        why="azidoalanine metabolite",
        weights={
            "TA100": (0.80, 0.70),
            "TA1535": (0.80, 0.70),
        },
    ),
    AlertDefinition(
        name="Diazo",
        smarts=("[#6]=[N+]=[N-]",),
        why="alkylating diazonium precursor",
        weights={
            "TA100": (0.70, 0.65),
            "TA1535": (0.65, 0.60),
        },
    ),
    AlertDefinition(
        name="Triazene",
        smarts=("[#6]N=N[NX3]",),
        why="releases alkyl diazonium",
        weights={
            "TA100": (0.30, 0.60),
            "TA1535": (0.30, 0.55),
        },
    ),
    AlertDefinition(
        name="Hydrazine",
        smarts=("[NX3;!a;!$(N-C=O)][NX3;!a]",),
        why="radical/diazene formation",
        weights={
            "TA100": (0.55, 0.60),
            "TA1535": (0.45, 0.50),
            "TA102": (0.50, 0.50),
            "TA104": (0.40, 0.40),
        },
    ),
    AlertDefinition(
        name="Aldehyde",
        smarts=("[CX3H1](=O)[#6]",),
        why="Schiff base / crosslinks",
        weights={
            "TA104": (0.45, 0.40),
            "TA102": (0.40, 0.35),
            "TA100": (0.30, 0.28),
        },
    ),
    AlertDefinition(
        name="alpha,beta-unsat. aldehyde",
        smarts=("C=C[CX3H1]=O",),
        why="Michael acceptor + aldehyde",
        weights={
            "TA100": (0.60, 0.55),
            "TA104": (0.60, 0.55),
            "TA102": (0.45, 0.45),
        },
    ),
    AlertDefinition(
        name="Acyl halide",
        smarts=("C(=O)[Cl,Br]",),
        why="acylating agent",
        weights={
            "TA100": (0.45, 0.40),
            "TA1535": (0.35, 0.30),
        },
    ),
    AlertDefinition(
        name="Isocyanate",
        smarts=("N=C=O",),
        why="carbamoylating agent",
        weights={
            "TA100": (0.30, 0.30),
            "TA1535": (0.25, 0.25),
        },
    ),
    AlertDefinition(
        name="Aliphatic nitro",
        smarts=("[CX4][N+](=O)[O-]",),
        why="weak alert",
        weights={
            "TA100": (0.30, 0.30),
            "TA102": (0.20, 0.20),
        },
    ),
    AlertDefinition(
        name="Aromatic N-oxide",
        smarts=("[n+][O-]",),
        why="redox-active",
        weights={
            "TA98": (0.40, 0.40),
            "TA100": (0.30, 0.30),
            "TA104": (0.30, 0.30),
        },
    ),
    AlertDefinition(
        name="Polycyclic aromatic (>=3 fused aromatic rings)",
        smarts=(),
        why="diol-epoxide / intercalation, needs S9",
        weights={
            "TA98": (0.20, 0.75),
            "TA100": (0.15, 0.60),
            "TA97": (0.15, 0.50),
            "TA1537": (0.20, 0.55),
            "TA1538": (0.20, 0.65),
        },
        is_pah_rule=True,
    ),
)
