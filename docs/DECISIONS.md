# Engineering & Design Decisions (`DECISIONS.md`)

Every default or architectural choice made where the specification allowed flexibility is recorded below.

## 1. Repository & Runner Layout
- **Prompt A layout adopted:** Replaced the flat root layout with `backend/`, `frontend/`, `scripts/`, `tests/`, and `docs/`.
- **Single entry point (`manage.py run` / `backend/main.py`):** Instead of a root `app.py`, `backend/main.py` exposes `create_app()` and `python manage.py run` starts the local server on `127.0.0.1:5050` by default (avoiding macOS AirPlay Receiver conflict on port 5000).

## 2. Python Version & Dependency Pinning
- **Python 3.11.15 venv:** Used Python 3.11 rather than 3.14 to ensure wheel availability and stability for RDKit, PyTorch, and scikit-learn.
- **TDC AMES fallback:** `PyTDC` was omitted from `requirements.txt` because its upstream dependency pins conflict with modern `numpy`/`torch`/`scikit-learn` wheels. `backend/ml/data.py` tries `from tdc.single_pred import Tox` first if installed, and falls back directly to TDC's official Harvard Dataverse file (`datafile/4259564`).

## 3. Chemistry & Scaffold Split
- **RDKit `MurckoDecompose` fallback:** `rdkit==2026.9.3` on macOS arm64 raises `RuntimeError: bad any cast` inside `Chem.MurckoDecompose`. `backend/ml/data.py` tries `MurckoScaffold.MurckoScaffoldSmiles` first and falls back to `_pure_rdkit_murcko_scaffold()` (iterative pruning of terminal non-ring atoms), preserving Bemis-Murcko cyclic skeletons across all platforms.
- **Canonicalization alignment:** `standardize()` re-parses the canonical SMILES after `LargestFragmentChooser`, `Uncharger`, and `TautomerEnumerator.Canonicalize` so atom/bond indices used by alerts and `MolDraw2DSVG` always match the canonical molecule.

## 4. Machine Learning Architecture
- **Pure PyTorch message passing:** Implemented `MessagePassingLayer` using `torch.Tensor.index_add_` directly (no PyTorch Geometric dependency).
- **Atom & bond feature dimensions:** 31-dimensional atom one-hot vector (13 element buckets, 5 degree bins, 3 formal-charge bins, 4 H-count bins, 4 hybridization bins, aromatic, in-ring) and 6-dimensional bond vector (4 bond types, conjugated, in-ring).
- **RF baseline in `per_strain` mode:** Concatenates the 2048-bit radius-2 Morgan fingerprint with the 9-d context vector so Random Forest and AmesNet are evaluated identically on both `overall` and `per_strain` splits.

## 5. Ollama & API Design
- **Non-thinking mode:** Every `/api/chat` call passes `"think": false`, and `StreamThinkFilter` + `strip_think()` strip any `<think>...</think>` tags across chunk boundaries.
- **Pre-stream Ollama reachability check:** `/api/explain` and `/api/chat` verify `client.is_reachable()` before opening the SSE stream so offline Ollama returns HTTP `502` JSON cleanly rather than failing mid-stream.
- **20 KB request cap & rate limit:** Enforced `MAX_CONTENT_LENGTH = 20480` (returning HTTP `413` JSON) and a 30 req/min/IP sliding-window rate limiter on `/api/explain` and `/api/chat` (returning HTTP `429` JSON).

## 6. Frontend macOS-Style Design
- **Sensitivity slider mapping:** Slider runs from `Balanced` (left, threshold 0.50) through `Cautious` (right, threshold 0.30, down to 0.10) by mapping `threshold = 1 - sliderValue`, matching natural left-to-right sensitivity escalation while covering the full 0.10–0.90 threshold range.
- **Offline-first JSME:** `scripts/fetch_jsme.py` bundles JSME into `frontend/vendor/jsme/`; the editor prefers the local bundle, falls back to CDN, and keeps the SMILES/name text inputs functional if both fail.
- **High-contrast SVG & heatmap:** Both JSME and RDKit SVG containers keep a crisp white background in dark mode so dark chemical bonds remain legible; heatmap cell palettes maintain WCAG AA contrast.
