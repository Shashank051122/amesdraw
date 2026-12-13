"""HTTP client for Groq and OpenRouter chat completion APIs (via requests, no extra SDK)."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import requests
from rdkit import Chem

from backend.llm.client import NAME_TO_SMILES_SCHEMA, OllamaError, _build_explanation_context
from backend.llm.parsing import StreamThinkFilter, validate_json_against_schema

logger = logging.getLogger("amesdraw.llm.cloud")

GROQ_CURATED_MODELS: tuple[str, ...] = (
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
)

OPENROUTER_CURATED_MODELS: tuple[str, ...] = (
    "openrouter/free",
    "google/gemma-4-31b-it:free",
    "nvidia/nemotron-3-ultra-550b-a55b:free",
)


class CloudLLMClient:
    """OpenAI-compatible HTTP client for Groq and OpenRouter."""

    def __init__(
        self,
        *,
        provider: str,
        base_url: str,
        api_key: str,
        default_model: str,
        curated_models: tuple[str, ...],
        timeout: int = 60,
        system_prompt_path: Path | None = None,
    ) -> None:
        self.provider = provider
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key.strip()
        self.default_model = default_model
        self.curated_models = curated_models
        self.timeout = timeout
        self.system_prompt_path = system_prompt_path or (
            Path(__file__).resolve().parent / "prompts" / "explain_system.txt"
        )
        self._cached_models: list[str] | None = None

    @property
    def configured(self) -> bool:
        return bool(self.api_key)

    def _headers(self) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        if self.provider == "openrouter":
            headers["HTTP-Referer"] = "https://amesdraw.local"
            headers["X-Title"] = "AmesDraw"
        return headers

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
        if not self.configured:
            raise OllamaError(f"{self.provider.capitalize()} API key is not configured.")

        url = f"{self.base_url}{path}"
        req_timeout = timeout if timeout is not None else self.timeout
        last_exc: Exception | None = None

        for attempt in range(2):
            try:
                resp = requests.request(
                    method,
                    url,
                    headers=self._headers(),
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
                    raise OllamaError(
                        f"{self.provider.capitalize()} returned HTTP {resp.status_code}: {detail}"
                    )
                return resp
            except requests.RequestException as exc:
                last_exc = exc
                if attempt == 0:
                    continue
                break

        raise OllamaError(f"Cannot reach {self.provider.capitalize()}: {last_exc}")

    def is_reachable(self) -> bool:
        return self.configured

    def list_models(self) -> list[str]:
        """Return available models, fetching live from /models when configured."""
        if not self.configured:
            return []
        if self._cached_models is not None:
            return list(self._cached_models)

        curated = list(dict.fromkeys([self.default_model, *self.curated_models]))
        try:
            resp = self._request_with_retry("GET", "/models", timeout=5)
            data = resp.json()
            resp.close()
            live_ids = [
                str(m["id"])
                for m in data.get("data", [])
                if isinstance(m, dict) and m.get("id")
            ]
            if self.provider == "openrouter":
                free_live = [m for m in live_ids if m == "openrouter/free" or m.endswith(":free")]
                merged = list(dict.fromkeys([*curated, *free_live[:20]]))
            else:
                merged = list(
                    dict.fromkeys(
                        [m for m in curated if m in live_ids] or curated
                    )
                )
                for mid in live_ids:
                    if mid not in merged and "whisper" not in mid.lower() and "guard" not in mid.lower():
                        merged.append(mid)
            self._cached_models = merged[:25]
            return list(self._cached_models)
        except Exception as exc:
            logger.debug("%s list_models fallback to curated: %s", self.provider, exc)
            return curated

    def chat_stream(
        self,
        messages: list[dict[str, str]],
        model: str | None = None,
        temperature: float = 0.2,
    ) -> Iterator[str]:
        """Stream assistant text chunks from POST /chat/completions."""
        target_model = model or self.default_model
        payload = {
            "model": target_model,
            "messages": messages,
            "stream": True,
            "temperature": temperature,
        }
        resp = self._request_with_retry("POST", "/chat/completions", json_body=payload, stream=True)
        think_filter = StreamThinkFilter()
        try:
            for raw_line in resp.iter_lines(decode_unicode=True):
                if not raw_line:
                    continue
                line = raw_line.strip()
                if not line.startswith("data: "):
                    continue
                data_str = line[6:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    event = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                if "error" in event:
                    err = event["error"]
                    msg = err.get("message", str(err)) if isinstance(err, dict) else str(err)
                    raise OllamaError(msg)
                choices = event.get("choices", [])
                if not choices:
                    continue
                delta = choices[0].get("delta", {})
                content = delta.get("content", "")
                if content:
                    visible = think_filter.feed(content)
                    if visible:
                        yield visible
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
        """Request JSON output from POST /chat/completions and validate against schema."""
        target_model = model or self.default_model
        payload: dict[str, Any] = {
            "model": target_model,
            "messages": messages,
            "stream": False,
            "temperature": temperature,
            "response_format": {"type": "json_object"},
        }
        resp = self._request_with_retry("POST", "/chat/completions", json_body=payload)
        try:
            data = resp.json()
        finally:
            resp.close()

        if "error" in data:
            err = data["error"]
            msg = err.get("message", str(err)) if isinstance(err, dict) else str(err)
            raise OllamaError(msg)

        choices = data.get("choices", [])
        raw_content = choices[0].get("message", {}).get("content", "") if choices else ""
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
                    "Explain this AmesDraw screening result clearly:\n\n"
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
        """Ask the cloud model for a chemical's SMILES JSON and validate with RDKit."""
        query = name.strip()
        if not query:
            raise ValueError("Chemical name cannot be empty.")
        messages = [
            {
                "role": "system",
                "content": (
                    "You convert chemical names to SMILES strings. "
                    'Respond strictly with a JSON object: {"smiles": "...", "confidence": "low"|"medium"|"high"}.'
                ),
            },
            {"role": "user", "content": f"What is the SMILES string for: {query}"},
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
                f"{self.provider.capitalize()} suggested an invalid SMILES ({candidate!r}) for {query!r}."
            )
        canonical = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
        return canonical, str(parsed["confidence"])
