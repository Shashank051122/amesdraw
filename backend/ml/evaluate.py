"""Evaluation metrics, stratified bootstrap 95% CIs, RF baseline, and model card writer."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, matthews_corrcoef, recall_score, roc_auc_score

from backend.ml.features import make_context_vector

_MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute sensitivity, specificity, balanced accuracy, MCC, and AUROC."""
    y_pred = (y_prob >= threshold).astype(int)
    sens = float(recall_score(y_true, y_pred, pos_label=1, zero_division=0))
    spec = float(recall_score(y_true, y_pred, pos_label=0, zero_division=0))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred)) if len(np.unique(y_true)) > 1 else 0.5
    mcc = float(matthews_corrcoef(y_true, y_pred)) if len(np.unique(y_true)) > 1 else 0.0
    try:
        auroc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.5
    except ValueError:
        auroc = 0.5
    return {
        "sensitivity": round(sens, 4),
        "specificity": round(spec, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "mcc": round(mcc, 4),
        "auroc": round(auroc, 4),
    }


def stratified_bootstrap_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Compute point estimates and 95% CIs via stratified bootstrap resampling."""
    point = compute_binary_metrics(y_true, y_prob, threshold=threshold)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]

    if len(pos_idx) == 0 or len(neg_idx) == 0:
        return {
            k: {"value": v, "ci_low": v, "ci_high": v}
            for k, v in point.items()
        }

    rng = np.random.default_rng(seed)
    boot: dict[str, list[float]] = {k: [] for k in point}

    for _ in range(n_bootstrap):
        p_samp = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        n_samp = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        idx = np.concatenate([p_samp, n_samp])
        m = compute_binary_metrics(y_true[idx], y_prob[idx], threshold=threshold)
        for k, v in m.items():
            boot[k].append(v)

    summary: dict[str, dict[str, float]] = {}
    for k, vals in boot.items():
        arr = np.asarray(vals, dtype=float)
        summary[k] = {
            "value": point[k],
            "ci_low": round(float(np.percentile(arr, 2.5)), 4),
            "ci_high": round(float(np.percentile(arr, 97.5)), 4),
        }
    return summary


def evaluate_per_strain(
    df_test: pd.DataFrame,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> tuple[dict[str, Any], dict[str, dict[str, float]]]:
    """Evaluate per-(strain, s9) metrics and sample-size-weighted averages."""
    per_task: dict[str, Any] = {}
    metric_keys = ("sensitivity", "specificity", "balanced_accuracy", "mcc", "auroc")
    weighted_sums = {k: 0.0 for k in metric_keys}
    total_n = 0

    for (strain, s9), grp in df_test.groupby(["strain", "s9"]):
        idx = grp.index.to_numpy()
        y_t = grp["label"].to_numpy(dtype=int)
        y_p = y_prob[idx]
        m = compute_binary_metrics(y_t, y_p, threshold=threshold)
        task_key = f"{strain}_{'+S9' if bool(s9) else '-S9'}"
        per_task[task_key] = {"n": len(grp), **m}
        for k in metric_keys:
            weighted_sums[k] += m[k] * len(grp)
        total_n += len(grp)

    weighted_avg = {
        k: round(weighted_sums[k] / max(total_n, 1), 4)
        for k in metric_keys
    }
    overall_ci = stratified_bootstrap_ci(
        df_test["label"].to_numpy(dtype=int),
        y_prob,
        threshold=threshold,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )
    for k, v in weighted_avg.items():
        overall_ci[k]["weighted_task_avg"] = v
    return per_task, overall_ci


def _featurize_morgan(df: pd.DataFrame, mode: str) -> np.ndarray:
    rows: list[np.ndarray] = []
    for rec in df.to_dict(orient="records"):
        mol = Chem.MolFromSmiles(rec["smiles"])
        fp = _MORGAN_GEN.GetFingerprintAsNumPy(mol).astype(np.float32)
        if mode == "per_strain":
            ctx = np.asarray(make_context_vector(rec["strain"], bool(rec["s9"])), dtype=np.float32)
            rows.append(np.concatenate([fp, ctx]))
        else:
            rows.append(fp)
    return np.vstack(rows)


def train_and_eval_rf_baseline(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    mode: str,
    seed: int = 42,
    n_bootstrap: int = 1000,
) -> dict[str, dict[str, float]]:
    """Train Random Forest on 2048-bit Morgan fingerprints (radius 2) on the exact same split."""
    x_train = _featurize_morgan(train_df, mode)
    y_train = train_df["label"].to_numpy(dtype=int)
    x_test = _featurize_morgan(test_df, mode)
    y_test = test_df["label"].to_numpy(dtype=int)

    rf = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1,
    )
    rf.fit(x_train, y_train)
    probs = rf.predict_proba(x_test)[:, 1]
    return stratified_bootstrap_ci(y_test, probs, threshold=0.5, n_bootstrap=n_bootstrap, seed=seed)


def render_model_card(metrics: dict[str, Any]) -> str:
    """Generate markdown model card directly from computed metrics.json."""
    gnn = metrics["gnn"]
    rf = metrics["baseline_rf"]
    rows_info = metrics["row_counts"]

    def fmt(entry: dict[str, float]) -> str:
        return f"{entry['value']:.3f} ({entry['ci_low']:.3f}–{entry['ci_high']:.3f})"

    lines = [
        "# AmesNet Model Card",
        "",
        f"- **Dataset:** {metrics['dataset_name']}",
        f"- **Mode:** `{metrics['mode']}`",
        f"- **Trained at:** {metrics['date']}",
        f"- **Seed:** {metrics['seed']}",
        f"- **Split note:** {metrics['split_note']}",
        f"- **Row counts (train / val / test):** {rows_info['train']} / {rows_info['val']} / {rows_info['test']}",
        "",
        "## Test Set Performance (95% Stratified Bootstrap CI)",
        "",
        "| Metric | AmesNet GNN | Random Forest (Morgan FP) |",
        "| :--- | :---: | :---: |",
        f"| **Sensitivity** | {fmt(gnn['sensitivity'])} | {fmt(rf['sensitivity'])} |",
        f"| **Specificity** | {fmt(gnn['specificity'])} | {fmt(rf['specificity'])} |",
        f"| **Balanced Accuracy** | {fmt(gnn['balanced_accuracy'])} | {fmt(rf['balanced_accuracy'])} |",
        f"| **MCC** | {fmt(gnn['mcc'])} | {fmt(rf['mcc'])} |",
        f"| **AUROC** | {fmt(gnn['auroc'])} | {fmt(rf['auroc'])} |",
        "",
        "## Limitations",
        "",
        "- Trained for research and educational screening only; not a regulatory Ames assay.",
        "- Scaffold split approximates out-of-domain generalization but differs from the original AmesNet paper's multi-source per-strain split.",
    ]
    return "\n".join(lines) + "\n"
