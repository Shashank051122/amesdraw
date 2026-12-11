"""Chemical name/SMILES resolver: RDKit SMILES -> PubChem -> Ollama fallback."""

from __future__ import annotations

import logging
from typing import Any
from urllib.parse import quote

import requests

from backend.chemistry.standardize import InvalidStructureError, standardize
from backend.llm.client import OllamaError

logger = logging.getLogger("amesdraw.resolver")

PUBCHEM_URL = (
    "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
    "{query}/property/IsomericSMILES,CanonicalSMILES/JSON"
)
PUBCHEM_TITLE_URL = (
    "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/smiles/"
    "{smiles}/property/Title/JSON"
)

_LOCAL_COMMON_NAMES: dict[str, str] = {
    "O=[N+]([O-])c1ccccc1": "Nitrobenzene",
    "Nc1ccc2ccccc2c1": "2-Naphthylamine",
    "C1CO1": "Ethylene oxide",
    "c1ccc2c(c1)ccc3c2ccc4ccccc43": "Benzo[a]pyrene",
    "CC(=O)Nc1ccc(O)cc1": "Paracetamol",
    "CC(=O)Oc1ccccc1C(=O)O": "Aspirin",
    "Nc1ccccc1": "Aniline",
    "CCO": "Ethanol",
    "c1ccccc1": "Benzene",
    "Oc1ccccc1": "Phenol",
    "CC(C)Cc1ccc(C(C)C(=O)O)cc1": "Ibuprofen",
    "Cn1cnc2c1c(=O)n(C)c(=O)n2C": "Caffeine",
}


class ResolutionError(ValueError):
    """Raised when a chemical query cannot be resolved to a valid SMILES."""


def _lookup_pubchem(name: str, timeout: int) -> str | None:
    url = PUBCHEM_URL.format(query=quote(name, safe=""))
    try:
        resp = requests.get(url, timeout=timeout)
        if resp.status_code != 200:
            return None
        payload = resp.json()
        props = payload.get("PropertyTable", {}).get("Properties", [])
        if not props:
            return None
        entry = props[0]
        return (
            entry.get("IsomericSMILES")
            or entry.get("CanonicalSMILES")
            or entry.get("SMILES")
            or entry.get("ConnectivitySMILES")
        )
    except Exception as exc:
        logger.debug("PubChem lookup failed for %r: %s", name, exc)
        return None


def resolve_query(
    query: str,
    ollama_client: Any,
    pubchem_timeout: int = 8,
    model: str | None = None,
    provider: str | None = None,
) -> dict[str, Any]:
    """Resolve user input (SMILES or chemical name) into canonical SMILES + provenance."""
    cleaned = query.strip()
    if not cleaned:
        raise ResolutionError("Please enter a SMILES string or chemical name.")

    # 1. Direct SMILES parse with RDKit.
    try:
        canon, _ = standardize(cleaned)
        return {"smiles": canon, "source": "smiles", "verified": True}
    except InvalidStructureError:
        pass

    # 2. PubChem PUG REST lookup.
    pubchem_smiles = _lookup_pubchem(cleaned, timeout=pubchem_timeout)
    if pubchem_smiles:
        try:
            canon, _ = standardize(pubchem_smiles)
            return {"smiles": canon, "source": "pubchem", "verified": True}
        except InvalidStructureError:
            pass

    # 3. Local Ollama / cloud LLM fallback (never trusted without RDKit validation).
    try:
        from backend.llm.router import LLMRouter

        if isinstance(ollama_client, LLMRouter):
            llm_smiles, _confidence = ollama_client.name_to_smiles(
                cleaned, model=model, provider=provider
            )
        else:
            llm_smiles, _confidence = ollama_client.name_to_smiles(cleaned, model=model)
        canon, _ = standardize(llm_smiles)
        return {"smiles": canon, "source": "llm", "verified": False}
    except (OllamaError, InvalidStructureError, ValueError) as exc:
        raise ResolutionError(
            f"Could not resolve {cleaned!r} via SMILES, PubChem, or AI ({exc})."
        ) from exc


def lookup_name_from_smiles(smiles: str, timeout: int = 3) -> str | None:
    """Return a common chemical name for a SMILES string if known locally or on PubChem."""
    try:
        canon, _ = standardize(smiles)
    except InvalidStructureError:
        return None

    if canon in _LOCAL_COMMON_NAMES:
        return _LOCAL_COMMON_NAMES[canon]

    try:
        url = PUBCHEM_TITLE_URL.format(smiles=quote(canon, safe=""))
        resp = requests.get(url, timeout=timeout)
        if resp.status_code != 200:
            return None
        props = resp.json().get("PropertyTable", {}).get("Properties", [])
        if not props:
            return None
        title = props[0].get("Title")
        return str(title).strip() if title else None
    except Exception as exc:
        logger.debug("PubChem reverse name lookup failed: %s", exc)
        return None
