"""Training script for AmesNet GNN and Random Forest baseline."""

from __future__ import annotations

import argparse
import json
import random
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from rdkit import Chem
from sklearn.metrics import balanced_accuracy_score

from backend.config import Settings
from backend.ml.data import DatasetUnavailableError, prepare_dataset, print_dataset_stats
from backend.ml.evaluate import (
    evaluate_per_strain,
    render_model_card,
    stratified_bootstrap_ci,
    train_and_eval_rf_baseline,
)
from backend.ml.features import MolGraph, collate_graphs, make_context_vector, mol_to_graph
from backend.ml.inference import select_device
from backend.ml.model import AmesNet


def set_seed(seed: int) -> None:
    """Fix Python, NumPy, and PyTorch random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _precompute_rows(
    df: pd.DataFrame,
    mode: str,
) -> tuple[list[MolGraph], list[list[float]], list[float]]:
    graph_cache: dict[str, MolGraph] = {}
    graphs: list[MolGraph] = []
    contexts: list[list[float]] = []
    labels: list[float] = []

    for rec in df.to_dict(orient="records"):
        smi = rec["smiles"]
        if smi not in graph_cache:
            mol = Chem.MolFromSmiles(smi)
            graph_cache[smi] = mol_to_graph(mol)
        graphs.append(graph_cache[smi])
        if mode == "per_strain":
            contexts.append(make_context_vector(rec["strain"], bool(rec["s9"])))
        else:
            contexts.append(make_context_vector(None, None))
        labels.append(float(rec["label"]))
    return graphs, contexts, labels


def _iterate_batches(
    graphs: list[MolGraph],
    contexts: list[list[float]],
    labels: list[float],
    batch_size: int,
    shuffle: bool,
    rng: random.Random,
):
    indices = list(range(len(graphs)))
    if shuffle:
        rng.shuffle(indices)
    for start in range(0, len(indices), batch_size):
        chunk = indices[start : start + batch_size]
        yield collate_graphs(
            [graphs[i] for i in chunk],
            [contexts[i] for i in chunk],
            [labels[i] for i in chunk],
        )


@torch.inference_mode()
def _predict_probs(
    model: AmesNet,
    graphs: list[MolGraph],
    contexts: list[list[float]],
    labels: list[float],
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    probs: list[float] = []
    dummy_rng = random.Random(0)
    for x, ei, ea, batch, ctx, _ in _iterate_batches(
        graphs, contexts, labels, batch_size, shuffle=False, rng=dummy_rng
    ):
        logits = model(
            x.to(device),
            ei.to(device),
            ea.to(device),
            batch.to(device),
            ctx.to(device),
        )
        probs.extend(torch.sigmoid(logits).cpu().tolist())
    return np.asarray(probs, dtype=float)


def run_training(
    df: pd.DataFrame,
    mode: str,
    models_dir: Path,
    *,
    epochs: int = 60,
    seed: int = 42,
    quick: bool = False,
    dataset_name: str = "TDC AMES",
) -> dict:
    """Train AmesNet + RF baseline and persist weights, metadata, metrics, and model card."""
    set_seed(seed)
    models_dir.mkdir(parents=True, exist_ok=True)
    device = select_device()
    rng = random.Random(seed)

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    if quick:
        train_df = train_df.iloc[: min(len(train_df), 256)].reset_index(drop=True)
        val_df = val_df.iloc[: min(len(val_df), 64)].reset_index(drop=True)
        test_df = test_df.iloc[: min(len(test_df), 64)].reset_index(drop=True)
        epochs = min(epochs, 3)

    n_bootstrap = 100 if quick else 1000
    batch_size = 128

    tr_g, tr_c, tr_y = _precompute_rows(train_df, mode)
    va_g, va_c, va_y = _precompute_rows(val_df, mode)
    te_g, te_c, te_y = _precompute_rows(test_df, mode)

    pos_count = max(sum(1 for y in tr_y if y == 1.0), 1)
    neg_count = max(sum(1 for y in tr_y if y == 0.0), 1)
    pos_weight = torch.tensor([neg_count / pos_count], dtype=torch.float32, device=device)

    model = AmesNet().to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)

    best_bal_acc = -1.0
    best_state: dict | None = None
    patience = 8
    no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        n_samples = 0
        for x, ei, ea, batch, ctx, y in _iterate_batches(
            tr_g, tr_c, tr_y, batch_size, shuffle=True, rng=rng
        ):
            optimizer.zero_grad()
            logits = model(
                x.to(device),
                ei.to(device),
                ea.to(device),
                batch.to(device),
                ctx.to(device),
            )
            loss = criterion(logits, y.to(device))
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(y)
            n_samples += len(y)

        val_probs = _predict_probs(model, va_g, va_c, va_y, batch_size, device)
        val_true = np.asarray(va_y, dtype=int)
        val_pred = (val_probs >= 0.5).astype(int)
        val_bal = (
            float(balanced_accuracy_score(val_true, val_pred))
            if len(np.unique(val_true)) > 1
            else 0.5
        )
        avg_loss = total_loss / max(n_samples, 1)
        print(f"Epoch {epoch:02d}/{epochs:02d} | train_loss={avg_loss:.4f} | val_bal_acc={val_bal:.4f}")

        if val_bal > best_bal_acc:
            best_bal_acc = val_bal
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping at epoch {epoch} (best val_bal_acc={best_bal_acc:.4f}).")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    weights_path = models_dir / "amesnet.pt"
    torch.save(model.state_dict(), weights_path)

    meta = {"mode": mode, "seed": seed, "quick": quick}
    (models_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    test_probs = _predict_probs(model, te_g, te_c, te_y, batch_size, device)
    test_true = np.asarray(te_y, dtype=int)

    per_task = None
    if mode == "per_strain":
        per_task, gnn_metrics = evaluate_per_strain(
            test_df, test_probs, threshold=0.5, n_bootstrap=n_bootstrap, seed=seed
        )
    else:
        gnn_metrics = stratified_bootstrap_ci(
            test_true, test_probs, threshold=0.5, n_bootstrap=n_bootstrap, seed=seed
        )

    rf_metrics = train_and_eval_rf_baseline(
        train_df, test_df, mode=mode, seed=seed, n_bootstrap=n_bootstrap
    )

    metrics = {
        "dataset_name": dataset_name,
        "mode": mode,
        "seed": seed,
        "quick": quick,
        "date": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "split_note": "Scaffold-split test set, an out-of-domain proxy, not the paper's split.",
        "row_counts": {
            "train": len(train_df),
            "val": len(val_df),
            "test": len(test_df),
        },
        "gnn": gnn_metrics,
        "baseline_rf": rf_metrics,
    }
    if per_task is not None:
        metrics["per_task"] = per_task

    (models_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (models_dir / "model_card.md").write_text(render_model_card(metrics), encoding="utf-8")
    return metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train AmesNet GNN and RF baseline")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quick", action="store_true", help="Fast 3-epoch smoke test on subset")
    args = parser.parse_args(argv)

    settings = Settings.from_env()
    try:
        mode, df, stats = prepare_dataset(settings.data_dir)
    except DatasetUnavailableError:
        return 1

    print_dataset_stats(mode, stats)
    ds_name = "User per-strain AMES CSV" if mode == "per_strain" else "TDC AMES (overall)"
    metrics = run_training(
        df,
        mode,
        settings.models_dir,
        epochs=args.epochs,
        seed=args.seed,
        quick=args.quick,
        dataset_name=ds_name,
    )
    print("\nTest metrics written to models/metrics.json:")
    print(json.dumps({"gnn": metrics["gnn"], "baseline_rf": metrics["baseline_rf"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
