"""Tests for AmesNet tensor shapes, 16-context batching, determinism, and --quick smoke train."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch

from backend.chemistry.standardize import standardize
from backend.ml.data import clean_and_split_dataframe
from backend.ml.features import all_16_contexts, collate_graphs, make_context_vector, mol_to_graph
from backend.ml.inference import AmesPredictor
from backend.ml.model import AmesNet
from backend.ml.train import run_training, set_seed


def test_model_forward_shapes_and_16_context_batch() -> None:
    _, mol1 = standardize("c1ccccc1[N+](=O)[O-]")
    _, mol2 = standardize("CC(=O)Nc1ccc(O)cc1")
    g1 = mol_to_graph(mol1)
    g2 = mol_to_graph(mol2)

    x, ei, ea, batch, ctx, _ = collate_graphs(
        [g1, g2],
        [make_context_vector("TA98", True), make_context_vector("TA100", False)],
    )
    model = AmesNet()
    model.eval()
    logits = model(x, ei, ea, batch, ctx)
    assert logits.shape == (2,)

    # Single molecule batched across all 16 contexts
    x1, ei1, ea1, b1, _, _ = collate_graphs([g1], [make_context_vector(None, None)])
    emb = model.encode_graph(x1, ei1, ea1, b1)
    assert emb.shape == (1, 512)
    logits_16 = model.predict_from_embedding(emb.expand(16, -1), all_16_contexts())
    assert logits_16.shape == (16,)


def test_model_determinism_with_fixed_seed() -> None:
    _, mol = standardize("Nc1ccc2ccccc2c1")
    g = mol_to_graph(mol)
    x, ei, ea, batch, ctx, _ = collate_graphs([g], [make_context_vector("TA98", True)])

    set_seed(123)
    m1 = AmesNet()
    m1.eval()
    out1 = m1(x, ei, ea, batch, ctx)

    set_seed(123)
    m2 = AmesNet()
    m2.eval()
    out2 = m2(x, ei, ea, batch, ctx)

    assert torch.allclose(out1, out2)


def test_quick_synthetic_training_smoke_run(tmp_path: Path) -> None:
    # Synthetic test-only SMILES table (never used in production app).
    synthetic_rows = [
        {"smiles": "c1ccccc1[N+](=O)[O-]", "label": 1},
        {"smiles": "Nc1ccc2ccccc2c1", "label": 1},
        {"smiles": "c1ccc2c(c1)ccc3c2ccc4ccccc43", "label": 1},
        {"smiles": "CCN(CCCl)CCCl", "label": 1},
        {"smiles": "CN(C)N=O", "label": 1},
        {"smiles": "c1ccc2cc3ccccc3cc2c1", "label": 1},
        {"smiles": "c1ccccc1N=Nc2ccccc2", "label": 1},
        {"smiles": "CCOS(=O)(=O)OCC", "label": 1},
        {"smiles": "CC(=O)Nc1ccc(O)cc1", "label": 0},
        {"smiles": "CC(=O)Oc1ccccc1C(=O)O", "label": 0},
        {"smiles": "CC(C)Cc1ccc(C(C)C(=O)O)cc1", "label": 0},
        {"smiles": "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "label": 0},
        {"smiles": "CC(C)(C)NCC(O)c1ccc(O)c(CO)c1", "label": 0},
        {"smiles": "COc1ccc(CC(=O)O)cc1", "label": 0},
        {"smiles": "O=C(O)c1ccccc1O", "label": 0},
        {"smiles": "c1ccc(CO)cc1", "label": 0},
    ]
    raw_df = pd.DataFrame(synthetic_rows)
    clean_df, _ = clean_and_split_dataframe(raw_df, mode="overall")
    models_dir = tmp_path / "models"

    metrics = run_training(
        clean_df,
        mode="overall",
        models_dir=models_dir,
        epochs=3,
        seed=42,
        quick=True,
        dataset_name="synthetic-test-only",
    )
    assert (models_dir / "amesnet.pt").exists()
    assert (models_dir / "meta.json").exists()
    assert (models_dir / "metrics.json").exists()
    assert (models_dir / "model_card.md").exists()
    assert "baseline_rf" in metrics

    predictor = AmesPredictor(models_dir)
    assert predictor.available is True
    assert predictor.mode == "overall"
    _, mol = standardize("c1ccccc1[N+](=O)[O-]")
    p = predictor.predict_overall(mol)
    assert 0.0 <= p <= 1.0
