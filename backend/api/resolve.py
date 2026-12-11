"""Chemical name / SMILES resolution endpoint: POST /api/resolve."""

from __future__ import annotations

from flask import Blueprint, current_app, jsonify, request

from backend.api.schemas import ResolveRequest, ValidationError
from backend.services.resolver_service import lookup_name_from_smiles, resolve_query

bp = Blueprint("resolve", __name__)


@bp.post("/api/resolve")
def post_resolve():
    """Resolve a SMILES string or chemical name via RDKit -> PubChem -> Ollama."""
    payload = request.get_json(silent=True)
    if payload is None:
        raise ValidationError("Invalid or missing JSON body.")
    req = ResolveRequest.from_dict(payload)
    settings = current_app.extensions["settings"]
    client = current_app.extensions["ollama_client"]
    result = resolve_query(
        req.query,
        ollama_client=client,
        pubchem_timeout=settings.pubchem_timeout,
        model=req.model,
        provider=req.provider,
    )
    return jsonify(result)


@bp.post("/api/name")
def post_name():
    """Reverse-lookup a common chemical name for a SMILES string."""
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or not isinstance(payload.get("smiles"), str):
        raise ValidationError("Field 'smiles' must be a string.")
    smiles = payload["smiles"].strip()
    if not smiles:
        return jsonify({"name": None})
    name = lookup_name_from_smiles(smiles)
    return jsonify({"name": name})
