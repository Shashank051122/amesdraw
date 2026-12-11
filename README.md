# AmesDraw

AmesDraw is a local web application for screening small molecules for **Ames mutagenicity** using an interactive structure editor, RDKit structural alerts, a task-conditioned PyTorch graph neural network (AmesNet-style), and plain-language explanations generated locally by Ollama. It draws inspiration from Integle's InDraw structure editor and the AmesNet preprint (*Umansky et al., bioRxiv 2025*). This repository is an independent educational/research re-implementation.

---

## Hard Rules & Scientific Honesty

1. **The LLM never predicts mutagenicity.** Predictions come strictly from either (a) the trained PyTorch GNN (`models/amesnet.pt`) or (b) deterministic RDKit SMARTS structural alerts. Ollama is used solely for plain-language explanations, follow-up Q&A, and an unverified name-to-SMILES fallback (always validated by RDKit).
2. **No fabricated data or metrics.** Every metric in this README and `models/model_card.md` is read directly from `models/metrics.json` produced by running `backend/ml/train.py`.
3. **Heuristics are heuristics.** The 21 SMARTS/ring-based structural alerts and their per-strain noisy-OR weights are illustrative educational priors, not empirically calibrated clinical or regulatory risk models.

---

## Screenshots

| View | Screenshot |
| :--- | :--- |
| **Empty state** | `docs/screenshots/empty_state.png` |
| **Positive prediction (Light)** | `docs/screenshots/positive_light.png` |
| **Positive prediction (Dark)** | `docs/screenshots/positive_dark.png` |
| **Negative prediction (Paracetamol)** | `docs/screenshots/negative_paracetamol.png` |
| **Ollama offline state** | `docs/screenshots/ollama_down.png` |
| **Settings sheet** | `docs/screenshots/settings_sheet.png` |
| **Mobile view (390 px)** | `docs/screenshots/mobile_390.png` |

*(Capture or refresh all screenshots locally using Playwright against `python manage.py run`.)*

---

## Quick Start (Windows / macOS / Linux)

### 1. Install & Start Ollama

Install Ollama from [ollama.com](https://ollama.com), then pull a model suited to your machine:

| Hardware Tier | Recommended Model | Approximate Size |
| :--- | :--- | :--- |
| **Low-RAM (< 8 GB)** | `qwen3:4b` or `llama3.2:3b` | ~2.0–2.6 GB |
| **Standard (8–16 GB RAM)** *(default)* | `qwen3:8b` | ~5.0 GB |
| **Strong (>= 16 GB VRAM/RAM)** | `qwen3:14b` | ~9.0 GB |

```bash
ollama pull qwen3:8b
```

*(You can override `OLLAMA_MODEL` in `.env` or switch models live in the Settings sheet.)*

### 2. Set Up Python Environment & Local Assets

```bash
python -m venv .venv
# macOS / Linux:
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1

pip install -r requirements.txt
python scripts/fetch_jsme.py
python scripts/check_ollama.py
python manage.py setup
```

### 3. Prepare Data & Train the Model

```bash
python scripts/prepare_data.py
python -m backend.ml.train --epochs 60 --seed 42
```

*(Or use `python manage.py data` and `python manage.py train`.)*

### 4. Launch AmesDraw

```bash
python manage.py run
```

Open `http://127.0.0.1:5050` in your browser.

---

## Hosting & Cloud AI (`Groq` / `OpenRouter` + `Render`)

- **On your Mac (`LLM_PROVIDER=auto`):** AmesDraw automatically uses your **local Ollama** (`http://localhost:11434`) whenever it is running.
- **When deployed online (no local Ollama):** Set `GROQ_API_KEY` (default `llama-3.3-70b-versatile`) and/or `OPENROUTER_API_KEY` (default `openrouter/free`), and AmesDraw automatically falls back to Groq or OpenRouter—and lets you switch providers anytime in **Settings**.
- **Deploy to Render:** Push this repository to GitHub and create a Blueprint from [render.yaml](render.yaml) (configured with `gunicorn`, `PORT`, `standard` plan, and secret prompts for `GROQ_API_KEY` / `OPENROUTER_API_KEY`), or run the included [Dockerfile](Dockerfile).

---

## Measured Model Performance (`models/metrics.json`)

- **Dataset:** TDC AMES (`overall` mode, 6,786 unique standardized molecules with MW 100–1000 Da; train `5,428` / val `679` / test `679`; positive rate `55.57%`)
- **Split note:** Scaffold-split test set (rarest Bemis-Murcko scaffolds), an out-of-domain proxy, not the original paper's split.
- **Confidence intervals:** 95% stratified bootstrap (`n = 1000`).

| Metric | AmesNet GNN | Random Forest (2048-bit Morgan FP) |
| :--- | :---: | :---: |
| **Sensitivity** | **0.7222** (0.6667–0.7712) | 0.6863 (0.6340–0.7418) |
| **Specificity** | 0.8579 (0.8204–0.8954) | **0.9062** (0.8767–0.9357) |
| **Balanced Accuracy** | 0.7901 (0.7568–0.8189) | **0.7962** (0.7672–0.8266) |
| **MCC** | 0.5884 (0.5197–0.6433) | **0.6138** (0.5580–0.6721) |
| **AUROC** | 0.8516 (0.8233–0.8816) | **0.8679** (0.8430–0.8952) |

### Note on Per-Strain Data

The AmesNet paper's multi-source per-strain dataset (ISSSTY / OASIS / EFSA / MHLW) is not redistributed via a single public one-click endpoint. AmesDraw supports full 16-task per-strain training automatically if you supply your own CSV at `data/ames_per_strain.csv` with columns `smiles,strain,s9,label[,split]`. Without that file, AmesDraw trains on the public TDC AMES overall dataset (`trained_gnn_overall` mode) and populates the 16-cell strain grid with the rule-based heuristic view.

---

## Limitations

- **Overall vs. per-strain supervision:** On the public TDC dataset, the GNN predicts overall mutagenicity while per-strain cells reflect heuristic alert priors.
- **Applicability domain:** Compounds outside `100–1000 Da` are flagged as out-of-domain.
- **Screening only:** Not validated for regulatory submissions (e.g., ICH M7) or clinical decisions.

---

## Troubleshooting

| Issue | Solution |
| :--- | :--- |
| **Ollama not found / not running** | Install from [ollama.com](https://ollama.com), run `ollama serve`, and pull a model. AmesDraw still runs predictions without Ollama. |
| **Port 11434 busy or custom host** | Set `OLLAMA_HOST=http://localhost:<port>` in `.env`. |
| **RDKit install issues** | Use Python 3.11 or 3.12 (`pip install rdkit` or conda-forge `rdkit`). |
| **JSME blank offline** | Run `python scripts/fetch_jsme.py` once while online; if unavailable, the SMILES and Chemical name inputs continue working. |

---

## Credits

- **RDKit** for chemical standardization, descriptors, SMARTS matching, and 2D SVG depiction.
- **JSME** (Peter Ertl / Bruno Bienfait) for the browser structure editor.
- **PyTorch** and **scikit-learn** for GNN modeling, Random Forest baseline, and evaluation metrics.
- **Ollama** for local LLM inference.
- **Therapeutics Data Commons (TDC)** for the public AMES benchmark dataset.
- Inspired by **AmesNet** (*Umansky et al., bioRxiv 2025*) and **Integle InDraw**.
