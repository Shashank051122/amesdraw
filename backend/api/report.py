"""Standalone HTML report download endpoint: POST /api/report."""

from __future__ import annotations

from flask import Blueprint, Response, current_app, request

from backend.api.schemas import ReportRequest, ValidationError

bp = Blueprint("report", __name__)


@bp.post("/api/report")
def post_report():
    """Render and return a downloadable standalone HTML screening report."""
    payload = request.get_json(silent=True)
    if payload is None:
        raise ValidationError("Invalid or missing JSON body.")
    req = ReportRequest.from_dict(payload)
    report_service = current_app.extensions["report_service"]
    html = report_service.render_html(req.prediction, explanation=req.explanation)
    return Response(
        html,
        mimetype="text/html; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="amesdraw-report.html"'},
    )
