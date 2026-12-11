"""Model loading and single-molecule inference for AmesNet."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import torch
from rdkit import Chem

from backend.ml.features import all_16_contexts, collate_graphs, make_context_vector, mol_to_graph
from backend.ml.model import AmesNet

logger = logging.getLogger("amesdraw.ml.inference")


def select_device() -> torch.device:
    """Choose CUDA, Apple MPS, or CPU automatically."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class AmesPredictor:
    """Inference wrapper holding optional trained AmesNet weights and metadata."""

    def __init__(self, models_dir: Path) -> None:
        self.models_dir = models_dir
        self.device = select_device()
        self.model: AmesNet | None = None
        self.mode: str | None = None  # "overall" or "per_strain"
        self.metrics_summary: dict[str, Any] | None = None
        self._load()

    @property
    def available(self) -> bool:
        return self.model is not None and self.mode in {"overall", "per_strain"}

    def _load(self) -> None:
        weights_path = self.models_dir / "amesnet.pt"
        meta_path = self.models_dir / "meta.json"
        metrics_path = self.models_dir / "metrics.json"

        if metrics_path.exists():
            try:
                self.metrics_summary = json.loads(metrics_path.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.warning("Could not read metrics.json: %s", exc)

        if not weights_path.exists() or not meta_path.exists():
            logger.info("No trained AmesNet weights found in %s; using rule-based mode.", self.models_dir)
            return

        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            mode = meta.get("mode")
            if mode not in {"overall", "per_strain"}:
                logger.warning("Invalid mode %r in meta.json; ignoring weights.", mode)
                return

            model = AmesNet()
            state = torch.load(weights_path, map_location="cpu", weights_only=True)
            model.load_state_dict(state)
            model.to(self.device)
            model.eval()

            self.model = model
            self.mode = mode
            logger.info("Loaded AmesNet (%s mode) on %s", mode, self.device)
        except Exception as exc:
            logger.warning("Failed to load AmesNet weights: %s", exc)
            self.model = None
            self.mode = None

    @torch.inference_mode()
    def predict_overall(self, mol: Chem.Mol) -> float:
        """Predict overall Ames mutagenicity probability for one molecule."""
        if self.model is None:
            raise RuntimeError("AmesNet model is not loaded.")
        graph = mol_to_graph(mol)
        x, ei, ea, batch, ctx, _ = collate_graphs([graph], [make_context_vector(None, None)])
        logit = self.model(
            x.to(self.device),
            ei.to(self.device),
            ea.to(self.device),
            batch.to(self.device),
            ctx.to(self.device),
        )
        return round(float(torch.sigmoid(logit).item()), 4)

    @torch.inference_mode()
    def predict_per_strain(self, mol: Chem.Mol) -> list[float]:
        """Predict all 16 (strain, S9) probabilities in a single batched forward pass."""
        if self.model is None:
            raise RuntimeError("AmesNet model is not loaded.")
        graph = mol_to_graph(mol)
        x, ei, ea, batch, _, _ = collate_graphs([graph], [make_context_vector(None, None)])
        emb = self.model.encode_graph(
            x.to(self.device),
            ei.to(self.device),
            ea.to(self.device),
            batch.to(self.device),
        )
        contexts = all_16_contexts().to(self.device)
        emb_16 = emb.expand(16, -1)
        logits = self.model.predict_from_embedding(emb_16, contexts)
        probs = torch.sigmoid(logits).cpu().tolist()
        return [round(float(p), 4) for p in probs]
