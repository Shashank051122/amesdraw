# AmesDraw — Student Interview Notes

A plain-language reference guide for presenting **AmesDraw** in an ML or cheminformatics internship interview.

---

## 1. What Is the Ames Test?

The **Ames test** is a classic biological assay that checks whether a chemical mutates DNA in *Salmonella typhimurium* bacteria. It uses **8 bacterial strains** grouped by mutation mechanism:
- **Base-pair substitution strains:** `TA100`, `TA102`, `TA104`, `TA1535`
- **Frameshift strains:** `TA97`, `TA98`, `TA1537`, `TA1538`

Each strain is run **without S9** (`-S9`, direct-acting mutagens) and **with S9** (`+S9`, rat liver enzymes mimicking metabolic activation—for example, primary aromatic amines or PAHs that only become DNA-reactive after CYP oxidation). That yields **16 strain-condition tasks** (`8 x 2`).

---

## 2. What Does "Task-Conditioned Learning" Mean?

Instead of training 16 separate models or a rigid 16-output head, **AmesNet** uses a **dual-branch neural network**:
1. **Branch 1 (Molecular Graph Encoder):** 4 edge-conditioned message-passing layers (`index_add_` in pure PyTorch) + mean pooling -> **512-d molecule embedding**.
2. **Branch 2 (Context Vector):** **9-d one-hot vector** (8 strains + 1 S9 flag).
3. **Fusion MLP:** Concatenate `(512 + 9 = 521)` -> `256 -> 128 -> 1` logit.

This lets a single shared graph encoder share chemical representation across all 16 tasks while conditioning predictions on the exact `(strain, S9)` context.

---

## 3. Why Sensitivity Matters Most

In early safety screening, missing a true mutagen (**false negative**) is far more costly than flagging a clean compound for a follow-up check (**false positive**). Therefore:
- **Primary metric:** **Sensitivity** (recall of mutagens).
- **Secondary metric:** **Balanced accuracy** (accounts for class imbalance).
- During training, `BCEWithLogitsLoss` uses `pos_weight = neg / pos`, and the UI exposes a **Sensitivity slider** (`Balanced 50%` <-> `Cautious 30%`).

---

## 4. Rule-Based vs. Learned vs. LLM Responsibilities

| Component | What It Does | What It Never Does |
| :--- | :--- | :--- |
| **Trained GNN (`AmesNet`)** | Learns graph features from data (`TDC AMES` or user `ames_per_strain.csv`) | Does not explain results in prose |
| **SMARTS Structural Alerts** | Matches 21 well-known mutagenic motifs and highlights atoms/bonds | Not calibrated clinical probabilities |
| **Local Ollama LLM (`qwen3:8b`)** | Explains JSON numbers, answers student questions, optional name->SMILES fallback (RDKit-checked) | **Never** predicts mutagenicity or invents numbers |

---

## 5. Real Measured Results & Their Limits

On the public **TDC AMES** benchmark (`6,786` cleaned molecules in `100–1000 Da`, Bemis-Murcko rarest-scaffold OOD split: `5,428` train / `679` val / `679` test, `1000`-resample stratified bootstrap):

- **AmesNet GNN:** Sensitivity **0.7222** (`0.6667–0.7712`), Specificity **0.8579**, Balanced Acc **0.7901**, MCC **0.5884**, AUROC **0.8516**
- **Random Forest (Morgan FP, 2048 bits):** Sensitivity **0.6863** (`0.6340–0.7418`), Specificity **0.9062**, Balanced Acc **0.7962**, MCC **0.6138**, AUROC **0.8679**

**Key takeaway:** Using `pos_weight` gave the GNN higher sensitivity (`72.2%` vs `68.6%`), while Morgan-FP Random Forest slightly outperformed on AUROC (`0.868` vs `0.852`) on this single-task scaffold split—a realistic, honest comparison rather than cherry-picked GNN hype.

---

## 6. Ten Likely Interview Questions & Short Answers

1. **Why didn't you use PyTorch Geometric?**  
   To avoid CUDA/wheel build issues across Windows, macOS, and Linux. Implementing edge-conditioned message passing directly with `index_add_` took ~70 lines of pure PyTorch.
2. **Why Bemis-Murcko scaffold splitting instead of random splitting?**  
   Random splits leak near-identical chemical series between train and test. Assigning the rarest scaffolds to test (`~10%`) simulates out-of-domain generalization to novel scaffolds.
3. **Why does the LLM never compute the mutagenicity score?**  
   LLMs hallucinate probabilities and are non-deterministic. Keeping prediction strictly inside PyTorch/RDKit guarantees reproducibility and allows the LLM to act purely as a grounded explainer.
4. **How do you prevent the LLM from hallucinating SMILES?**  
   Name resolution tries RDKit SMILES first, PubChem PUG REST second, and Ollama third with JSON schema constraints (`format`), RDKit validation, and an explicit amber "unverified" banner.
5. **Why `think: false` and `<think>` stripping for Qwen3?**  
   Reasoning models can emit internal `<think>` tokens that leak into user UI or break JSON parsing. Both requesting `think: false` and filtering `<think>` across SSE chunk boundaries protect the UX.
6. **What is noisy-OR in `alerts.py`?**  
   Each matched alert contributes an independent probability $w_i$ on top of a `0.04` base rate: $p = 1 - (1 - 0.04)\prod_i (1 - w_i)$. Multiple alerts combine smoothly without exceeding `1.0`.
7. **Why standardize salts, charges, and tautomers before training?**  
   Otherwise identical active ingredients with different counterions (`[Na+]`, `[Cl-]`) or tautomeric forms look like separate molecules and can leak across train/test splits.
8. **Why did Random Forest slightly beat the GNN on AUROC?**  
   On ~5.4k training molecules without multi-strain supervision, circular Morgan fingerprints already capture local mutagenic substructures strongly, whereas deep GNNs shine more with larger multi-task datasets.
9. **How is applicability domain handled?**  
   Molecules outside `100–1000 Da` are filtered during training and trigger an explicit domain warning banner in the UI and HTML report.
10. **How did you keep the frontend fast without React/Vite?**  
    Native ES modules (`<script type="module">`), CSS custom-property design tokens for light/dark themes, and a tiny observable store in `state.js`—zero build step, zero runtime framework overhead.

---

## 7. Five Ideas for Future Work

1. **Acquire per-strain public datasets** (e.g., harmonizing Hansen/ISSSTY/OASIS) to train the full 16-task conditioned model.
2. **Gradient-based atom attribution** (Integrated Gradients / GNNExplainer) so GNN predictions also highlight influential atoms alongside SMARTS alerts.
3. **Tanimoto nearest-neighbor similarity** against the training set in `check_domain()` for structural applicability domain beyond molecular weight.
4. **Probability calibration** (temperature scaling or isotonic regression on the validation split) so predicted percentages match empirical frequencies.
5. **Batch SDF/CSV screening tab** for evaluating dozens of candidate analogs in a single table export.
