"""Centralized JSON error handlers for the Flask application."""

from __future__ import annotations

import logging

from flask import Flask, jsonify
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge

from backend.api.schemas import ValidationError
from backend.chemistry.standardize import InvalidStructureError
from backend.llm.client import OllamaError
from backend.services.resolver_service import ResolutionError

logger = logging.getLogger("amesdraw.api")


def register_error_handlers(app: Flask) -> None:
    """Attach consistent JSON error responses to the Flask app."""

    @app.errorhandler(ValidationError)
    @app.errorhandler(InvalidStructureError)
    @app.errorhandler(ResolutionError)
    def handle_bad_request(exc: Exception):
        return jsonify({"error": str(exc)}), 400

    @app.errorhandler(OllamaError)
    def handle_ollama_error(exc: OllamaError):
        return jsonify({"error": str(exc)}), 502

    @app.errorhandler(RequestEntityTooLarge)
    def handle_too_large(_exc: RequestEntityTooLarge):
        return jsonify({"error": "Request body exceeds the 20 KB limit."}), 413

    @app.errorhandler(HTTPException)
    def handle_http_exception(exc: HTTPException):
        return jsonify({"error": exc.description or exc.name}), exc.code or 500

    @app.errorhandler(Exception)
    def handle_unexpected(exc: Exception):
        logger.exception("Unhandled server error: %s", exc)
        return jsonify({"error": "An unexpected server error occurred."}), 500
