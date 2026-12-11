"""Cross-platform CLI entry point for AmesDraw tasks."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _run(cmd: list[str]) -> int:
    print(f"+ {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=ROOT)
    return proc.returncode


def cmd_setup() -> int:
    """Verify Python version, RDKit, Torch, Ollama reachability, and local JSME."""
    print("AmesDraw environment check")
    print("=" * 40)
    ok = True

    py_ok = sys.version_info >= (3, 11)
    print(f"[{'OK' if py_ok else 'FAIL'}] Python {sys.version.split()[0]} (need >= 3.11)")
    ok &= py_ok

    for pkg in ("flask", "rdkit", "torch", "sklearn", "pandas", "numpy", "requests"):
        try:
            __import__(pkg)
            print(f"[OK] import {pkg}")
        except Exception as exc:
            print(f"[FAIL] import {pkg}: {exc}")
            ok = False

    jsme_dir = ROOT / "frontend" / "vendor" / "jsme"
    has_jsme = any(jsme_dir.glob("*.js")) if jsme_dir.exists() else False
    if has_jsme:
        print(f"[OK] Local JSME found in {jsme_dir}")
    else:
        print("[WARN] Local JSME not found. Run: python scripts/fetch_jsme.py")

    from backend.config import Settings
    from backend.llm.client import OllamaClient

    settings = Settings.from_env()
    client = OllamaClient(settings.ollama_host, settings.ollama_model, timeout=5)
    models = client.list_models()
    if client.is_reachable():
        print(f"[OK] Ollama reachable at {settings.ollama_host} ({len(models)} model(s))")
    else:
        print(f"[WARN] Ollama not reachable at {settings.ollama_host} (app still runs in screening mode)")

    return 0 if ok else 1


def cmd_check_ollama() -> int:
    return _run([sys.executable, str(ROOT / "scripts" / "check_ollama.py")])


def cmd_data() -> int:
    return _run([sys.executable, str(ROOT / "scripts" / "prepare_data.py")])


def cmd_train(extra: list[str]) -> int:
    return _run([sys.executable, "-m", "backend.ml.train", *extra])


def cmd_run() -> int:
    from backend.config import Settings
    from backend.main import create_app

    settings = Settings.from_env()
    app = create_app(settings)
    print(f"Starting AmesDraw at http://{settings.host}:{settings.port}")
    app.run(host=settings.host, port=settings.port, debug=False, threaded=True)
    return 0


def cmd_test(extra: list[str]) -> int:
    return _run([sys.executable, "-m", "pytest", *extra])


def cmd_lint() -> int:
    return _run([sys.executable, "-m", "ruff", "check", "."])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AmesDraw task runner")
    parser.add_argument(
        "command",
        choices=["setup", "check-ollama", "data", "train", "run", "test", "lint"],
        help="Command to execute",
    )
    args, extra = parser.parse_known_args(argv)
    os.chdir(ROOT)

    if args.command == "setup":
        return cmd_setup()
    if args.command == "check-ollama":
        return cmd_check_ollama()
    if args.command == "data":
        return cmd_data()
    if args.command == "train":
        return cmd_train(extra)
    if args.command == "run":
        return cmd_run()
    if args.command == "test":
        return cmd_test(extra)
    if args.command == "lint":
        return cmd_lint()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
