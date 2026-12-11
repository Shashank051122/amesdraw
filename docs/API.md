# AmesDraw HTTP API Contract

All API endpoints return JSON (except SSE streams and HTML report downloads) with consistent error responses:

```json
{ "error": "Human-readable message" }
```

- Request body size is capped at **20 KB** (`413 Payload Too Large` if exceeded).
- LLM endpoints (`/api/explain`, `/api/chat`) are rate-limited to **30 requests/minute per IP** (`429 Too Many Requests`).

---

## 1. `GET /api/status`

Returns Ollama availability, available pulled models, ML model availability, and real training metrics if present.

**Response `200 OK`**

```json
{
  "ollama_up": true,
  "ollama_model": "qwen3:8b",
  "models_available": ["qwen3:8b", "llama3.2:3b"],
  "ml_available": true,
  "ml_mode": "overall",
  "metrics_summary": { "dataset_name": "TDC AMES (overall)", "...": "..." }
}
```

---

## 2. `POST /api/resolve`

Resolves a user query in order: RDKit SMILES parse -> PubChem PUG REST (8 s timeout) -> Local Ollama JSON fallback (validated by RDKit).

**Request**

```json
{
  "query": "nitrobenzene",
  "model": "qwen3:8b"
}
```

**Response `200 OK`**

```json
{
  "smiles": "O=[N+]([O-])c1ccccc1",
  "source": "pubchem",
  "verified": true
}
```

- `source`: `"smiles"` | `"pubchem"` | `"llm"`
- `verified`: `true` for SMILES and PubChem, `false` when suggested by Ollama.
- Errors: `400 Bad Request` if empty or unresolvable.

---

## 2b. `POST /api/name`

Reverse-looks up a common chemical name from a SMILES string (checks built-in common names first, then PubChem `Title`).

**Request:** `{"smiles": "Nc1ccccc1"}`

**Response `200 OK`:** `{"name": "Aniline"}` (or `{"name": null}` if unknown/offline).

---

## 3. `POST /api/predict`

Standardizes the molecule, computes descriptors, checks the 100–1000 Da domain, matches structural alerts, and runs AmesNet GNN (if trained) or rule-based noisy-OR scoring.

**Request**

```json
{
  "smiles": "c1ccccc1[N+](=O)[O-]",
  "threshold": 0.5
}
```

**Response `200 OK`**

```json
{
  "smiles": "O=[N+]([O-])c1ccccc1",
  "mode": "trained_gnn_overall",
  "descriptors": {
    "mw": 123.11,
    "logp": 1.85,
    "tpsa": 43.14,
    "hbd": 0,
    "hba": 2,
    "rotb": 1,
    "heavy_atoms": 9
  },
  "in_domain": true,
  "warnings": [],
  "overall": {
    "p": 0.91,
    "positive": true,
    "source": "gnn"
  },
  "tasks": [
    {
      "strain": "TA100",
      "s9": false,
      "p": 0.712,
      "positive": true,
      "type": "base-pair",
      "drivers": ["Aromatic nitro"],
      "source": "rules"
    }
  ],
  "alerts": [
    {
      "name": "Aromatic nitro",
      "why": "nitroreduction -> hydroxylamine -> DNA adducts",
      "atoms": [0, 1, 2, 3],
      "bonds": [0, 1, 2]
    }
  ],
  "svg": "<svg ...>...</svg>"
}
```

- `mode`: `"trained_gnn_per_strain"` | `"trained_gnn_overall"` | `"rule_based"`
- `threshold` must be in `[0.1, 0.9]`. Errors: `400 Bad Request`.

---

## 4. `POST /api/explain`

Streams a plain-language explanation from local Ollama via Server-Sent Events (`text/event-stream`).

**Request**

```json
{
  "prediction": { "smiles": "O=[N+]([O-])c1ccccc1", "...": "..." },
  "model": "qwen3:8b"
}
```

**Stream Events**

```text
data: {"chunk": "The Ames test checks whether..."}

data: {"done": true}
```

- Errors: `400 Bad Request`, `429 Too Many Requests`, `502 Bad Gateway` if Ollama is unreachable.

---

## 5. `POST /api/chat`

Streams follow-up answers anchored on the current prediction JSON (keeps up to the last 10 turns).

**Request**

```json
{
  "prediction": { "smiles": "O=[N+]([O-])c1ccccc1", "...": "..." },
  "messages": [
    { "role": "user", "content": "Which strains matter most?" }
  ],
  "model": "qwen3:8b"
}
```

**Stream Events:** Same SSE format as `/api/explain`.

---

## 6. `POST /api/report`

Generates a downloadable standalone HTML screening report.

**Request**

```json
{
  "prediction": { "smiles": "O=[N+]([O-])c1ccccc1", "...": "..." },
  "explanation": "Optional explanation text"
}
```

**Response `200 OK`:** `text/html; charset=utf-8` with `Content-Disposition: attachment; filename="amesdraw-report.html"`.
