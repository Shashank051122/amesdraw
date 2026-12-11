"""Check local Ollama availability, pull configured model if absent, and smoke-test."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.config import Settings  # noqa: E402
from backend.llm.client import OllamaClient, OllamaError  # noqa: E402


def _pull_model(host: str, model: str) -> bool:
    ollama_bin = shutil.which("ollama")
    if ollama_bin:
        print(f"Pulling {model} via `ollama pull {model}`...")
        proc = subprocess.run([ollama_bin, "pull", model])
        return proc.returncode == 0

    print(f"Pulling {model} via POST {host}/api/pull...")
    try:
        with requests.post(
            f"{host}/api/pull",
            json={"name": model, "stream": True},
            stream=True,
            timeout=600,
        ) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines(decode_unicode=True):
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    continue
                status = ev.get("status", "")
                if status:
                    print(f"  {status}")
        return True
    except requests.RequestException as exc:
        print(f"Pull failed: {exc}")
        return False


def main() -> int:
    settings = Settings.from_env()
    client = OllamaClient(
        host=settings.ollama_host,
        default_model=settings.ollama_model,
        timeout=settings.ollama_timeout,
    )

    if not client.is_reachable():
        print("Install Ollama from https://ollama.com, start it, then re-run.")
        return 1

    models = client.list_models()
    print(f"Ollama reachable at {settings.ollama_host}. Pulled models: {models}")

    target = settings.ollama_model
    has_target = any(m == target or m.startswith(f"{target}:") for m in models)
    if not has_target:
        if not _pull_model(settings.ollama_host, target):
            print(f"FAIL: could not pull model {target}")
            return 1

    print(f"Running 1-token smoke test on {target}...")
    try:
        chunks = list(
            client.chat_stream(
                messages=[{"role": "user", "content": "Reply with OK"}],
                model=target,
                temperature=0.0,
            )
        )
        reply = "".join(chunks).strip()
        if reply:
            print(f"OK ({reply[:60]})")
            return 0
        print("FAIL: empty response from Ollama")
        return 1
    except OllamaError as exc:
        print(f"FAIL: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
