"""Parsing and sanitization utilities for Ollama responses."""

from __future__ import annotations

import json
import re
from typing import Any

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE | re.DOTALL)


def strip_think(text: str) -> str:
    """Remove any <think>...</think> reasoning blocks from LLM output."""
    if not text:
        return ""
    cleaned = _THINK_BLOCK_RE.sub("", text)
    # Handle an unclosed <think> tag if a response was truncated mid-thought.
    open_idx = cleaned.lower().find("<think>")
    if open_idx != -1:
        cleaned = cleaned[:open_idx]
    return cleaned.strip()


class StreamThinkFilter:
    """Incremental filter that strips <think>...</think> blocks across streamed chunks."""

    def __init__(self) -> None:
        self._buffer = ""
        self._in_think = False

    def feed(self, chunk: str) -> str:
        """Consume a streamed chunk and return visible text outside <think> tags."""
        if not chunk:
            return ""
        self._buffer += chunk
        out: list[str] = []

        while self._buffer:
            lower = self._buffer.lower()
            if self._in_think:
                end_idx = lower.find("</think>")
                if end_idx == -1:
                    # Keep a small suffix in case '</think>' spans chunk boundaries.
                    if len(self._buffer) > 8:
                        self._buffer = self._buffer[-8:]
                    break
                self._buffer = self._buffer[end_idx + len("</think>") :]
                self._in_think = False
            else:
                start_idx = lower.find("<think>")
                if start_idx == -1:
                    # Keep up to 6 trailing chars in case '<think>' starts at boundary.
                    safe_len = max(0, len(self._buffer) - 6)
                    if safe_len > 0:
                        out.append(self._buffer[:safe_len])
                        self._buffer = self._buffer[safe_len:]
                    break
                if start_idx > 0:
                    out.append(self._buffer[:start_idx])
                self._buffer = self._buffer[start_idx + len("<think>") :]
                self._in_think = True

        return "".join(out)

    def flush(self) -> str:
        """Flush any remaining buffered text outside <think> blocks."""
        if self._in_think:
            self._buffer = ""
            return ""
        rem = self._buffer
        self._buffer = ""
        return rem


def validate_json_against_schema(raw_text: str, schema: dict[str, Any]) -> dict[str, Any]:
    """Parse JSON from `raw_text` and validate required fields, types, and enums."""
    cleaned = strip_think(raw_text)
    cleaned = _CODE_FENCE_RE.sub("", cleaned).strip()
    if not cleaned:
        raise ValueError("LLM returned empty JSON response.")

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError(f"LLM returned invalid JSON: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object from LLM.")

    required = schema.get("required", [])
    for key in required:
        if key not in data:
            raise ValueError(f"Missing required field in LLM JSON: {key!r}")

    properties = schema.get("properties", {})
    for key, spec in properties.items():
        if key not in data:
            continue
        val = data[key]
        expected_type = spec.get("type")
        if expected_type == "string" and not isinstance(val, str):
            raise ValueError(f"Field {key!r} must be a string.")
        if expected_type == "number" and not isinstance(val, (int, float)):
            raise ValueError(f"Field {key!r} must be a number.")
        if expected_type == "boolean" and not isinstance(val, bool):
            raise ValueError(f"Field {key!r} must be a boolean.")
        enum_vals = spec.get("enum")
        if enum_vals is not None and val not in enum_vals:
            raise ValueError(f"Field {key!r} value {val!r} not in allowed {enum_vals}.")

    return data
