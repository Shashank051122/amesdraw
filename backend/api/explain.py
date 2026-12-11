"""SSE streaming endpoints for AI explanations and follow-up chat."""

from __future__ import annotations

import json
from collections.abc import Iterator

from flask import Blueprint, Response, current_app, jsonify, request, stream_with_context

from backend.api.schemas import ChatRequest, ExplainRequest, ValidationError
from backend.llm.client import OllamaError
from backend.llm.router import LLMRouter
from backend.services.explanation_service import stream_chat, stream_explanation

bp = Blueprint("explain", __name__)


def _sse_response(chunks: Iterator[str]) -> Response:
    @stream_with_context
    def generate() -> Iterator[str]:
        try:
            for chunk in chunks:
                yield f"data: {json.dumps({'chunk': chunk})}\n\n"
            yield f"data: {json.dumps({'done': True})}\n\n"
        except OllamaError as exc:
            yield f"data: {json.dumps({'error': str(exc)})}\n\n"

    return Response(
        generate(),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


def _check_rate_limit_and_llm(provider: str | None = None):
    limiter = current_app.extensions["rate_limiter"]
    client_ip = request.remote_addr or "local"
    if not limiter.allow(client_ip):
        return jsonify({"error": "Rate limit exceeded (30 requests per minute)."}), 429

    client = current_app.extensions["ollama_client"]
    if isinstance(client, LLMRouter):
        if not client.is_reachable(provider=provider):
            return jsonify({"error": "Selected AI provider is not available."}), 502
    elif not client.is_reachable():
        return jsonify({"error": "Local Ollama server is not reachable."}), 502
    return None


@bp.post("/api/explain")
def post_explain():
    """Stream a plain-English explanation of the current prediction JSON."""
    payload = request.get_json(silent=True)
    if payload is None:
        raise ValidationError("Invalid or missing JSON body.")
    req = ExplainRequest.from_dict(payload)

    err_resp = _check_rate_limit_and_llm(provider=req.provider)
    if err_resp is not None:
        return err_resp

    client = current_app.extensions["ollama_client"]
    chunks = stream_explanation(client, req.prediction, model=req.model, provider=req.provider)
    return _sse_response(chunks)


@bp.post("/api/chat")
def post_chat():
    """Stream a follow-up answer grounded in the current prediction JSON."""
    payload = request.get_json(silent=True)
    if payload is None:
        raise ValidationError("Invalid or missing JSON body.")
    req = ChatRequest.from_dict(payload)

    err_resp = _check_rate_limit_and_llm(provider=req.provider)
    if err_resp is not None:
        return err_resp

    client = current_app.extensions["ollama_client"]
    chunks = stream_chat(
        client, req.prediction, req.messages, model=req.model, provider=req.provider
    )
    return _sse_response(chunks)
