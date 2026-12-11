"""Mutagenicity prediction endpoint: POST /api/predict."""

from __future__ import annotations

from flask import Blueprint, current_app, jsonify, request

from backend.api.schemas import PredictRequest, ValidationError
from backend.services.prediction_service import predict_molecule

bp = Blueprint("predict", __name__)


@bp.post("/api/predict")
def post_predict():
    """Predict Ames mutagenicity, descriptors, alerts, and highlighted SVG."""
    payload = request.get_json(silent=True)
    if payload is None:
        raise ValidationError("Invalid or missing JSON body.")
    settings = current_app.extensions["settings"]
    predictor = current_app.extensions["predictor"]
    req = PredictRequest.from_dict(payload, default_threshold=settings.default_threshold)
    result = predict_molecule(req.smiles, threshold=req.threshold, predictor=predictor)
    return jsonify(result)
