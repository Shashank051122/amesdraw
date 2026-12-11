"""Unit tests for Groq, OpenRouter, and LLMRouter auto-selection."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import requests

from backend.config import Settings
from backend.llm.cloud_client import GROQ_CURATED_MODELS, CloudLLMClient
from backend.llm.router import LLMRouter


def _make_settings(tmp_path: Path, **overrides) -> Settings:
    base = Path(__file__).resolve().parents[3]
    defaults = dict(
        base_dir=base,
        data_dir=tmp_path / "data",
        models_dir=tmp_path / "models",
        frontend_dir=base / "frontend",
        templates_dir=base / "backend" / "templates",
        prompt_path=base / "backend" / "llm" / "prompts" / "explain_system.txt",
        ollama_host="http://localhost:11434",
        ollama_model="qwen3:8b",
        ollama_timeout=10,
        host="127.0.0.1",
        port=5050,
        default_threshold=0.50,
        log_level="WARNING",
        llm_provider="auto",
        groq_api_key="",
        groq_model="llama-3.3-70b-versatile",
        openrouter_api_key="",
        openrouter_model="openrouter/free",
    )
    defaults.update(overrides)
    return Settings(**defaults)


def test_router_prefers_ollama_on_mac_when_reachable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _make_settings(tmp_path, groq_api_key="gsk_test", openrouter_api_key="or_test")
    router = LLMRouter(cfg)
    monkeypatch.setattr(router.ollama, "is_reachable", lambda: True)
    monkeypatch.setattr(router.ollama, "list_models", lambda: ["qwen3:8b"])

    name, _ = router.resolve_provider("auto")
    assert name == "ollama"

    snap = router.status_snapshot()
    assert snap["active_provider"] == "ollama"
    assert snap["ollama_up"] is True
    assert snap["providers"]["groq"]["available"] is True
    assert snap["providers"]["openrouter"]["available"] is True


def test_router_falls_back_to_groq_then_openrouter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _make_settings(tmp_path, groq_api_key="gsk_test", openrouter_api_key="or_test")
    router = LLMRouter(cfg)
    monkeypatch.setattr(router.ollama, "is_reachable", lambda: False)
    monkeypatch.setattr(router.ollama, "list_models", lambda: [])

    name, _ = router.resolve_provider("auto")
    assert name == "groq"

    cfg_or = _make_settings(tmp_path, groq_api_key="", openrouter_api_key="or_test")
    router_or = LLMRouter(cfg_or)
    monkeypatch.setattr(router_or.ollama, "is_reachable", lambda: False)
    monkeypatch.setattr(router_or.ollama, "list_models", lambda: [])

    name_or, _ = router_or.resolve_provider("auto")
    assert name_or == "openrouter"


def test_cloud_client_streams_and_strips_think(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeCloudStream:
        status_code = 200

        def iter_lines(self, decode_unicode: bool = True):
            lines = [
                "data: " + json.dumps({"choices": [{"delta": {"content": "<think>plan</think>The **Ames test** "}}]}),
                "data: " + json.dumps({"choices": [{"delta": {"content": "flags nitrobenzene."}}]}),
                "data: [DONE]",
            ]
            return iter(lines)

        def close(self) -> None:
            pass

    monkeypatch.setattr(requests, "request", lambda *a, **kw: FakeCloudStream())
    client = CloudLLMClient(
        provider="groq",
        base_url="https://api.groq.com/openai/v1",
        api_key="gsk_test",
        default_model="llama-3.3-70b-versatile",
        curated_models=GROQ_CURATED_MODELS,
    )
    out = "".join(client.chat_stream([{"role": "user", "content": "Hi"}]))
    assert out == "The **Ames test** flags nitrobenzene."
