"""Start AmesDraw in a subprocess, exercise endpoints with 5 molecules, and print PASS/FAIL."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
PORT = 5099
BASE_URL = f"http://127.0.0.1:{PORT}"

EXAMPLES = [
    ("Nitrobenzene", "c1ccccc1[N+](=O)[O-]"),
    ("2-Naphthylamine", "Nc1ccc2ccccc2c1"),
    ("Ethylene oxide", "C1OC1"),
    ("Benzo[a]pyrene", "c1ccc2c(c1)ccc3c2ccc4ccccc43"),
    ("Paracetamol", "CC(=O)Nc1ccc(O)cc1"),
]


def _wait_ready(timeout: float = 15.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            r = requests.get(f"{BASE_URL}/api/status", timeout=1)
            if r.status_code == 200:
                return True
        except requests.RequestException:
            pass
        time.sleep(0.25)
    return False


def main() -> int:
    env = os.environ.copy()
    env["AMESDRAW_PORT"] = str(PORT)
    env["AMESDRAW_HOST"] = "127.0.0.1"
    proc = subprocess.Popen(
        [sys.executable, "-m", "backend.main"],
        cwd=ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    results: list[tuple[str, bool, str]] = []
    try:
        if not _wait_ready():
            print("FAIL: Server did not start within 15s.")
            return 1

        r_home = requests.get(f"{BASE_URL}/", timeout=5)
        results.append(("GET /", r_home.status_code == 200, f"HTTP {r_home.status_code}"))

        r_status = requests.get(f"{BASE_URL}/api/status", timeout=5)
        st = r_status.json()
        results.append(
            (
                "GET /api/status",
                r_status.status_code == 200,
                f"ml={st.get('ml_mode') or 'rules'}, ollama={st.get('ollama_up')}",
            )
        )

        last_pred = None
        for name, smiles in EXAMPLES:
            r_res = requests.post(f"{BASE_URL}/api/resolve", json={"query": smiles}, timeout=5)
            r_pred = requests.post(f"{BASE_URL}/api/predict", json={"smiles": smiles}, timeout=5)
            ok = r_res.status_code == 200 and r_pred.status_code == 200
            detail = ""
            if r_pred.status_code == 200:
                last_pred = r_pred.json()
                detail = (
                    f"p={last_pred['overall']['p']:.2f} "
                    f"pos={last_pred['overall']['positive']} "
                    f"mode={last_pred['mode']}"
                )
            results.append((f"Resolve+Predict {name}", ok, detail))

        if last_pred is not None:
            r_rep = requests.post(
                f"{BASE_URL}/api/report",
                json={"prediction": last_pred, "explanation": "Demo check."},
                timeout=5,
            )
            results.append(
                (
                    "POST /api/report",
                    r_rep.status_code == 200 and "AmesDraw" in r_rep.text,
                    f"{len(r_rep.text)} bytes",
                )
            )
    finally:
        proc.terminate()
        proc.wait(timeout=5)

    print("\nAmesDraw Demo Checks")
    print("=" * 68)
    all_ok = True
    for check, passed, info in results:
        tag = "PASS" if passed else "FAIL"
        print(f"[{tag}] {check:<32} {info}")
        all_ok &= passed
    print("=" * 68)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
