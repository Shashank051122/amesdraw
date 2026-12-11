"""Blueprint registration for the AmesDraw HTTP API."""

from __future__ import annotations

from flask import Flask

from backend.api.errors import register_error_handlers
from backend.api.explain import bp as explain_bp
from backend.api.predict import bp as predict_bp
from backend.api.report import bp as report_bp
from backend.api.resolve import bp as resolve_bp
from backend.api.status import bp as status_bp


def register_api(app: Flask) -> None:
    """Register all API blueprints and central error handlers."""
    register_error_handlers(app)
    app.register_blueprint(status_bp)
    app.register_blueprint(resolve_bp)
    app.register_blueprint(predict_bp)
    app.register_blueprint(explain_bp)
    app.register_blueprint(report_bp)
