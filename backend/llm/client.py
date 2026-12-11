"""Local Ollama HTTP client using requests (no external AI SDKs)."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import requests
from rdkit import Chem

from backend.llm.parsing import StreamThinkFilter, validate_json_against_schema

logger = logging.getLogger("amesdraw.llm")

NAME_TO_SMILES_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "smiles": {"type": "string"},
        "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
    },
    "required": ["smiles", "confidence"],
}


class OllamaError(RuntimeError):
    """Raised when the local Ollama server fails or is unreachable."""


class OllamaClient:
    """Thin HTTP client for a local Ollama instance."""

    def __init__(
        self,
        host: str = "http://localhost:11434",
        default_model: str = "qwen3:8b",
        timeout: int = 120,
        system_prompt_path: Path | None = None,
    ) -> None:
        self.host = host.rstrip("/")
        self.default_model = default_model
        self.timeout = timeout
        self.system_prompt_path = system_prompt_path or (
            Path(__file__).resolve().parent / "prompts" / "explain_system.txt"
        )

    def _load_system_prompt(self) -> str:
        try:
            return self.system_prompt_path.read_text(encoding="utf-8").strip()
        except OSError:
            return (
                "You are a careful cheminformatics assistant inside AmesDraw. "
                "Use only the provided JSON numbers and alerts."
            )

    def _request_with_retry(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
        stream: bool = False,
        timeout: int | None = None,
    ) -> requests.Response:
        url = f"{self.host}{path}"
        req_timeout = timeout if timeout is not None else self.timeout
        last_exc: Exception | None = None

        for attempt in range(2):
            try:
                resp = requests.request(
                    method,
                    url,
                    json=json_body,
                    stream=stream,
                    timeout=req_timeout,
                )
                if resp.status_code >= 500 and attempt == 0:
                    resp.close()
                    continue
                if resp.status_code >= 400:
                    detail = resp.text[:240]
                    resp.close()
                    raise OllamaError(f"Ollama returned HTTP {resp.status_code}: {detail}")
                return resp
            except requests.RequestException as exc:
                last_exc = exc
                if attempt == 0:
                    continue
                break

        raise OllamaError(f"Cannot reach Ollama at {self.host}: {last_exc}")

    def is_reachable(self) -> bool:
        """Return True if the local Ollama server responds to GET /api/tags."""
        try:
            resp = self._request_with_retry("GET", "/api/tags", timeout=3)
            resp.close()
            return True
        except OllamaError:
            return False

    def list_models(self) -> list[str]:
        """Return pulled model names from GET /api/tags, or [] if Ollama is down."""
        try:
            resp = self._request_with_retry("GET", "/api/tags", timeout=4)
            data = resp.json()
            resp.close()
            models = data.get("models", [])
            return [m["name"] for m in models if isinstance(m, dict) and "name" in m]
        except Exception as exc:
            logger.debug("list_models failed: %s", exc)
            return []

    def chat_stream(
        self,
        messages: list[dict[str, str]],
        model: str | None = None,
        temperature: float = 0.2,
    ) -> Iterator[str]:
        """Stream assistant text chunks from POST /api/chat with think=False."""
        target_model = model or self.default_model
        payload = {
            "model": target_model,
            "messages": messages,
            "stream": True,
            "think": False,
            "options": {"temperature": temperature},
        }
        resp = self._request_with_retry("POST", "/api/chat", json_body=payload, stream=True)
        think_filter = StreamThinkFilter()
        try:
            for raw_line in resp.iter_lines(decode_unicode=True):
                if not raw_line:
                    continue
                try:
                    event = json.loads(raw_line)
                except json.JSONDecodeError:
                    continue
                if "error" in event:
                    raise OllamaError(str(event["error"]))
                content = event.get("message", {}).get("content", "")
                if content:
                    visible = think_filter.feed(content)
                    if visible:
                        yield visible
                if event.get("done"):
                    break
            tail = think_filter.flush()
            if tail:
                yield tail
        finally:
            resp.close()

    def chat_json(
        self,
        messages: list[dict[str, str]],
        schema: dict[str, Any],
        model: str | None = None,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        """Request structured JSON output from POST /api/chat and validate against schema."""
        target_model = model or self.default_model
        payload = {
            "model": target_model,
            "messages": messages,
            "stream": False,
            "think": False,
            "format": schema,
            "options": {"temperature": temperature},
        }
        resp = self._request_with_retry("POST", "/api/chat", json_body=payload)
        try:
            data = resp.json()
        finally:
            resp.close()

        if "error" in data:
            raise OllamaError(str(data["error"]))
        raw_content = data.get("message", {}).get("content", "")
        try:
            return validate_json_against_schema(raw_content, schema)
        except ValueError as exc:
            raise OllamaError(str(exc)) from exc

    def explain_result(
        self,
        prediction_json: dict[str, Any],
        model: str | None = None,
    ) -> Iterator[str]:
        """Stream a plain-English explanation for a prediction payload."""
        compact_context = _build_explanation_context(prediction_json)
        messages = [
            {"role": "system", "content": self._load_system_prompt()},
            {
                "role": "user",
                "content": (
                    "Explain this AmesDraw screening result in plain language:\n\n"
                    f"{json.dumps(compact_context, indent=2)}"
                ),
            },
        ]
        return self.chat_stream(messages, model=model, temperature=0.2)

    def chat_followup(
        self,
        prediction_json: dict[str, Any],
        history: list[dict[str, str]],
        model: str | None = None,
    ) -> Iterator[str]:
        """Stream a follow-up answer keeping up to the last 10 turns and current prediction."""
        compact_context = _build_explanation_context(prediction_json)
        trimmed_history = [
            {"role": m["role"], "content": m["content"]}
            for m in history[-10:]
            if m.get("role") in {"user", "assistant"} and m.get("content")
        ]
        messages = [
            {"role": "system", "content": self._load_system_prompt()},
            {
                "role": "user",
                "content": (
                    "Current AmesDraw prediction context JSON (use ONLY these values):\n"
                    f"{json.dumps(compact_context)}"
                ),
            },
            *trimmed_history,
        ]
        return self.chat_stream(messages, model=model, temperature=0.2)

    def name_to_smiles(self, name: str, model: str | None = None) -> tuple[str, str]:
        """Fallback: ask local Ollama for a chemical's SMILES and validate with RDKit."""
        query = name.strip()
        if not query:
            raise ValueError("Chemical name cannot be empty.")
        messages = [
            {
                "role": "system",
                "content": (
                    "You convert chemical names to SMILES strings. "
                    "Return JSON with fields 'smiles' and 'confidence'. "
                    "If unsure, give your best SMILES and set confidence to 'low'."
                ),
            },
            {
                "role": "user",
                "content": f"What is the SMILES string for: {query}",
            },
        ]
        parsed = self.chat_json(
            messages=messages,
            schema=NAME_TO_SMILES_SCHEMA,
            model=model,
            temperature=0.0,
        )
        candidate = parsed["smiles"].strip()
        mol = Chem.MolFromSmiles(candidate) if candidate else None
        if mol is None or mol.GetNumHeavyAtoms() == 0:
            raise OllamaError(
                f"Local AI suggested an invalid SMILES ({candidate!r}) for {query!r}."
            )
        canonical = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
        return canonical, str(parsed["confidence"])


def _build_explanation_context(prediction_json: dict[str, Any]) -> dict[str, Any]:
    """Strip bulky SVG markup from prediction JSON before sending to Ollama."""
    return {
        "smiles": prediction_json.get("smiles"),
        "mode": prediction_json.get("mode"),
        "in_domain": prediction_json.get("in_domain"),
        "warnings": prediction_json.get("warnings", []),
        "descriptors": prediction_json.get("descriptors", {}),
        "overall": prediction_json.get("overall", {}),
        "tasks": prediction_json.get("tasks", []),
        "alerts": [
            {"name": a.get("name"), "why": a.get("why")}
            for a in prediction_json.get("alerts", [])
        ],
    }
