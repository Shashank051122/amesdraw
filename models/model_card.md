# AmesNet Model Card

- **Dataset:** TDC AMES (overall)
- **Mode:** `overall`
- **Trained at:** 2026-12-08 06:41 UTC
- **Seed:** 42
- **Split note:** Scaffold-split test set, an out-of-domain proxy, not the paper's split.
- **Row counts (train / val / test):** 5428 / 679 / 679

## Test Set Performance (95% Stratified Bootstrap CI)

| Metric | AmesNet GNN | Random Forest (Morgan FP) |
| :--- | :---: | :---: |
| **Sensitivity** | 0.722 (0.667–0.771) | 0.686 (0.634–0.742) |
| **Specificity** | 0.858 (0.820–0.895) | 0.906 (0.877–0.936) |
| **Balanced Accuracy** | 0.790 (0.757–0.819) | 0.796 (0.767–0.827) |
| **MCC** | 0.588 (0.520–0.643) | 0.614 (0.558–0.672) |
| **AUROC** | 0.852 (0.823–0.882) | 0.868 (0.843–0.895) |

## Limitations

- Trained for research and educational screening only; not a regulatory Ames assay.
- Scaffold split approximates out-of-domain generalization but differs from the original AmesNet paper's multi-source per-strain split.
