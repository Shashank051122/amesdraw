"""Unit tests for Ollama LLM client and parsing with mocked HTTP responses."""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest
import requests

from backend.llm.client import NAME_TO_SMILES_SCHEMA, OllamaClient, OllamaError
from backend.llm.parsing import StreamThinkFilter, strip_think, validate_json_against_schema


def test_strip_think_removes_blocks() -> None:
    raw = "<think>internal reasoning\nmore</think>Hello world."
    assert strip_think(raw) == "Hello world."
    assert strip_think("<THINK>abc</THINK>  Result") == "Result"
    assert strip_think("Prefix <think>unclosed") == "Prefix"


def test_stream_think_filter_across_chunk_boundaries() -> None:
    filt = StreamThinkFilter()
    chunks = ["<thi", "nk>secret ", "thoughts</thi", "nk>Visible ", "answer!"]
    out = "".join(filt.feed(c) for c in chunks) + filt.flush()
    assert out == "Visible answer!"


def test_validate_json_against_schema() -> None:
    good = '```json\n{"smiles": "CCO", "confidence": "high"}\n```'
    parsed = validate_json_against_schema(good, NAME_TO_SMILES_SCHEMA)
    assert parsed == {"smiles": "CCO", "confidence": "high"}

    with pytest.raises(ValueError):
        validate_json_against_schema('{"smiles": "CCO", "confidence": "ultra"}', NAME_TO_SMILES_SCHEMA)

    with pytest.raises(ValueError):
        validate_json_against_schema('{"smiles": "CCO"}', NAME_TO_SMILES_SCHEMA)


def test_list_models_and_unreachable(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {"models": [{"name": "qwen3:8b"}, {"name": "llama3.2:3b"}]}
    monkeypatch.setattr(requests, "request", lambda *a, **kw: mock_resp)

    client = OllamaClient()
    assert client.list_models() == ["qwen3:8b", "llama3.2:3b"]

    def raise_conn(*_a, **_kw):
        raise requests.ConnectionError("refused")

    monkeypatch.setattr(requests, "request", raise_conn)
    assert client.list_models() == []
    assert client.is_reachable() is False


def test_chat_stream_sends_think_false_and_strips_think(monkeypatch: pytest.MonkeyPatch) -> None:
    captured_payload: dict = {}

    class FakeStreamResp:
        status_code = 200

        def iter_lines(self, decode_unicode: bool = True):
            lines = [
                json.dumps({"message": {"content": "<think>hidden</think>The "}, "done": False}),
                json.dumps({"message": {"content": "Ames test checks DNA."}, "done": True}),
            ]
            return iter(lines)

        def close(self) -> None:
            pass

    def fake_request(method, url, json=None, stream=False, timeout=None):
        captured_payload["json"] = json
        return FakeStreamResp()

    monkeypatch.setattr(requests, "request", fake_request)
    client = OllamaClient(default_model="qwen3:8b")
    text = "".join(client.chat_stream([{"role": "user", "content": "Hi"}]))
    assert captured_payload["json"]["think"] is False
    assert captured_payload["json"]["stream"] is True
    assert text == "The Ames test checks DNA."


def test_name_to_smiles_accepts_valid_and_rejects_invalid(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_valid(*_a, **_kw):
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {
            "message": {"content": json.dumps({"smiles": "c1ccccc1[N+](=O)[O-]", "confidence": "high"})}
        }
        return resp

    monkeypatch.setattr(requests, "request", fake_valid)
    client = OllamaClient()
    smiles, conf = client.name_to_smiles("nitrobenzene")
    assert smiles == "O=[N+]([O-])c1ccccc1"
    assert conf == "high"

    def fake_invalid(*_a, **_kw):
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {
            "message": {"content": json.dumps({"smiles": "NOT_VALID_SMILES!!", "confidence": "low"})}
        }
        return resp

    monkeypatch.setattr(requests, "request", fake_invalid)
    with pytest.raises(OllamaError):
        client.name_to_smiles("mystery")
