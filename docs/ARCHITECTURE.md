# AmesDraw Architecture

AmesDraw follows a strict layered architecture with clear separation between the browser UI, HTTP transport, business services, and domain/ML modules.

## Layer Diagram

```mermaid
flowchart TD
    UI["Frontend (Native ES Modules + CSS Tokens)"] -->|"fetch / SSE"| API["backend/api (Flask Blueprints + Schemas)"]
    API --> SVC["backend/services (No Flask imports)"]
    SVC --> CHEM["backend/chemistry (RDKit, Descriptors, SMARTS Alerts, SVG)"]
    SVC --> ML["backend/ml (PyTorch AmesNet + Inference)"]
    SVC --> LLM["backend/llm (Local Ollama HTTP Client + Parsing)"]
```

### Layering Rules

1. **`backend/api/`** parses and validates JSON requests (`schemas.py`), enforces request size/rate limits, delegates to `services/`, and formats HTTP/SSE responses (`errors.py`).
2. **`backend/services/`** orchestrates predictions, name resolution, explanations, and report rendering without importing Flask.
3. **`backend/chemistry/`**, **`backend/ml/`**, and **`backend/llm/`** encapsulate RDKit chemistry, PyTorch modeling, and Ollama HTTP communication independently.
4. **`backend/config.py`** is the single source of truth for environment-backed settings.
5. **`frontend/js/api.js`** is the single module aware of backend endpoint URLs.

---

## Request-Flow Walkthrough

**Scenario:** User draws a molecule in JSME -> verdict appears -> explanation streams.

1. **Draw & Sync (`editor.js`)**: Modifying a structure in JSME triggers `AfterStructureModified`, updating the SMILES input and calling `analyzeMolecule()` after a 350 ms debounce.
2. **Prediction (`api.js` -> `api/predict.py` -> `services/prediction_service.py`)**:
   - `standardize()` normalizes salt fragments, charges, and tautomers via RDKit.
   - `compute_descriptors()` and `check_domain()` calculate MW, logP, TPSA, HBD/HBA, rotatable bonds, and verify the 100–1000 Da domain.
   - `score_alerts()` matches 21 structural alerts (20 SMARTS + fused PAH ring detector) and computes noisy-OR probabilities + highlighted atom/bond indices.
   - If trained AmesNet weights (`models/amesnet.pt`) exist, `AmesPredictor` computes the GNN overall or 16-task probabilities.
   - `draw_svg()` renders a highlighted 2D SVG.
3. **UI Render (`verdict.js`, `structureView.js`, `heatmap.js`, `alertsList.js`)**:
   - The verdict banner animates in with the mode badge (`Trained model` or `Rule-based heuristic`), confidence gauge, highlighted SVG, 8x2 accessible strain heatmap, alerts list, and property tiles.
4. **Local Explanation (`explanation.js` -> `api/explain.py` -> `llm/client.py`)**:
   - If Ollama is running, the frontend automatically opens an SSE stream to `/api/explain` with the prediction JSON (excluding SVG markup).
   - `OllamaClient.explain_result()` sends `think: false` to `POST /api/chat`, strips any `<think>...</think>` blocks incrementally via `StreamThinkFilter`, and streams chunks into the UI.
