"""Dataset loading, TDC download fallback, cleaning, and Bemis-Murcko scaffold split."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import requests
from rdkit.Chem.Scaffolds import MurckoScaffold

from backend.chemistry.descriptors import in_domain
from backend.chemistry.standardize import InvalidStructureError, standardize

TDC_AMES_DATAVERSE_URL = "https://dataverse.harvard.edu/api/access/datafile/4259564"


class DatasetUnavailableError(RuntimeError):
    """Raised when no local dataset exists and remote download fails."""


@dataclass(frozen=True)
class DatasetStats:
    raw_rows: int
    valid_in_domain_rows: int
    conflicts_dropped: int
    duplicates_dropped: int
    final_rows: int
    unique_molecules: int
    train_rows: int
    val_rows: int
    test_rows: int
    positive_rate: float


def _download_tdc_ames(data_dir: Path) -> pd.DataFrame:
    """Download the public TDC AMES dataset via PyTDC or Harvard Dataverse."""
    data_dir.mkdir(parents=True, exist_ok=True)
    raw_csv = data_dir / "ames_overall.csv"
    if raw_csv.exists():
        return pd.read_csv(raw_csv)

    # 1. Try PyTDC if installed.
    try:
        from tdc.single_pred import Tox  # type: ignore

        tox = Tox(name="AMES", path=str(data_dir))
        df = tox.get_data()
        col_map = {"Drug": "smiles", "Y": "label"}
        df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
        df[["smiles", "label"]].to_csv(raw_csv, index=False)
        return df[["smiles", "label"]]
    except Exception as exc:
        print(f"PyTDC import/download unavailable ({exc}); trying Harvard Dataverse URL...")

    # 2. Direct Harvard Dataverse download.
    try:
        resp = requests.get(TDC_AMES_DATAVERSE_URL, timeout=60)
        resp.raise_for_status()
        tab_path = data_dir / "ames.tab"
        tab_path.write_bytes(resp.content)
        df = pd.read_csv(tab_path, sep="\t")
        if "Drug" in df.columns and "Y" in df.columns:
            df = df.rename(columns={"Drug": "smiles", "Y": "label"})
        elif "SMILES" in df.columns and "Y" in df.columns:
            df = df.rename(columns={"SMILES": "smiles", "Y": "label"})
        if "smiles" not in df.columns or "label" not in df.columns:
            raise ValueError(f"Unexpected columns in downloaded file: {list(df.columns)}")
        df[["smiles", "label"]].to_csv(raw_csv, index=False)
        return df[["smiles", "label"]]
    except Exception as exc:
        instructions = (
            "Failed to download the public TDC AMES dataset automatically.\n"
            f"Error: {exc}\n\n"
            "Manual instructions:\n"
            f"1. Download ames.tab from {TDC_AMES_DATAVERSE_URL}\n"
            "2. Or place a CSV with columns `smiles,label` at data/ames_overall.csv\n"
            "   (or per-strain data at data/ames_per_strain.csv with `smiles,strain,s9,label`).\n"
            "3. Re-run: python scripts/prepare_data.py\n"
            "Note: The AmesDraw web app still works without training in Rule-based heuristic mode."
        )
        print(instructions)
        raise DatasetUnavailableError(instructions) from exc


def _pure_rdkit_murcko_scaffold(mol) -> str:
    """Compute Bemis-Murcko scaffold by iteratively pruning terminal non-ring atoms."""
    from rdkit import Chem

    rw = Chem.RWMol(mol)
    while True:
        to_remove = [
            atom.GetIdx()
            for atom in rw.GetAtoms()
            if not atom.IsInRing() and atom.GetDegree() <= 1
        ]
        if not to_remove:
            break
        for idx in sorted(to_remove, reverse=True):
            rw.RemoveAtom(idx)
    if rw.GetNumAtoms() == 0:
        return ""
    frag = rw.GetMol()
    try:
        Chem.SanitizeMol(frag)
    except Exception:
        pass
    return Chem.MolToSmiles(frag, isomericSmiles=False, canonical=True)


def _murcko_scaffold_smiles(mol) -> str:
    """Return Bemis-Murcko scaffold SMILES, falling back if RDKit MurckoDecompose fails."""
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    except RuntimeError:
        return _pure_rdkit_murcko_scaffold(mol)


def _scaffold_split(smiles_list: list[str], val_frac: float = 0.1, test_frac: float = 0.1) -> dict[str, str]:
    """Assign rarest Bemis-Murcko scaffolds to test (~10%) and val (~10%), rest to train."""
    from rdkit import Chem

    scaffold_groups: dict[str, list[str]] = defaultdict(list)
    for smi in sorted(set(smiles_list)):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        scaf = _murcko_scaffold_smiles(mol)
        key = scaf if scaf else f"_NOSCAF_{smi}"
        scaffold_groups[key].append(smi)

    # Sort smallest (rarest) scaffold groups first for an OOD proxy split.
    ordered_groups = sorted(scaffold_groups.items(), key=lambda kv: (len(kv[1]), kv[0]))
    total = sum(len(v) for _, v in ordered_groups)
    target_test = max(1, int(round(total * test_frac)))
    target_val = max(1, int(round(total * val_frac)))

    assignments: dict[str, str] = {}
    test_count = 0
    val_count = 0

    for _, group in ordered_groups:
        if test_count < target_test:
            split_name = "test"
            test_count += len(group)
        elif val_count < target_val:
            split_name = "val"
            val_count += len(group)
        else:
            split_name = "train"
        for smi in group:
            assignments[smi] = split_name
    return assignments


def clean_and_split_dataframe(
    raw_df: pd.DataFrame,
    mode: str,
) -> tuple[pd.DataFrame, DatasetStats]:
    """Standardize SMILES, filter MW 100-1000, drop conflicts/duplicates, and scaffold-split."""
    raw_rows = len(raw_df)
    records: list[dict] = []

    has_split_col = "split" in raw_df.columns
    for row in raw_df.to_dict(orient="records"):
        raw_smi = row.get("smiles")
        raw_lbl = row.get("label")
        if raw_smi is None or pd.isna(raw_lbl):
            continue
        try:
            lbl = int(float(raw_lbl))
        except (TypeError, ValueError):
            continue
        if lbl not in (0, 1):
            continue
        try:
            canon, mol = standardize(str(raw_smi))
        except InvalidStructureError:
            continue
        if not in_domain(mol):
            continue

        strain = str(row.get("strain", "")).strip() if mode == "per_strain" else ""
        s9_val = False
        if mode == "per_strain":
            raw_s9 = row.get("s9", False)
            s9_val = str(raw_s9).strip().lower() in {"1", "true", "yes", "+s9", "s9+"}
            if not strain:
                continue

        rec = {
            "smiles": canon,
            "strain": strain,
            "s9": s9_val,
            "label": lbl,
        }
        if has_split_col and str(row.get("split", "")).strip().lower() in {"train", "val", "test"}:
            rec["split"] = str(row["split"]).strip().lower()
        records.append(rec)

    valid_df = pd.DataFrame(records)
    valid_count = len(valid_df)
    if valid_df.empty:
        raise DatasetUnavailableError("No valid in-domain molecules remained after preprocessing.")

    # Drop conflicting (smiles, strain, s9) triplets with both 0 and 1 labels.
    key_cols = ["smiles", "strain", "s9"]
    label_counts = valid_df.groupby(key_cols)["label"].nunique()
    conflicting_keys = label_counts[label_counts > 1].index
    if len(conflicting_keys) > 0:
        conflict_mask = valid_df.set_index(key_cols).index.isin(conflicting_keys)
        conflicts_dropped = int(conflict_mask.sum())
        valid_df = valid_df.loc[~conflict_mask].copy()
    else:
        conflicts_dropped = 0

    before_dedup = len(valid_df)
    valid_df = valid_df.drop_duplicates(subset=key_cols, keep="first").reset_index(drop=True)
    duplicates_dropped = before_dedup - len(valid_df)

    if "split" not in valid_df.columns or len(valid_df["split"].dropna()) != len(valid_df):
        split_map = _scaffold_split(valid_df["smiles"].tolist())
        valid_df["split"] = valid_df["smiles"].map(split_map)

    stats = DatasetStats(
        raw_rows=raw_rows,
        valid_in_domain_rows=valid_count,
        conflicts_dropped=conflicts_dropped,
        duplicates_dropped=duplicates_dropped,
        final_rows=len(valid_df),
        unique_molecules=int(valid_df["smiles"].nunique()),
        train_rows=int((valid_df["split"] == "train").sum()),
        val_rows=int((valid_df["split"] == "val").sum()),
        test_rows=int((valid_df["split"] == "test").sum()),
        positive_rate=round(float(valid_df["label"].mean()), 4),
    )
    return valid_df, stats


def prepare_dataset(data_dir: Path) -> tuple[str, pd.DataFrame, DatasetStats]:
    """Detect data mode (per_strain vs overall), load/download, clean, and save CSV."""
    per_strain_path = data_dir / "ames_per_strain.csv"
    if per_strain_path.exists():
        mode = "per_strain"
        raw_df = pd.read_csv(per_strain_path)
        clean_df, stats = clean_and_split_dataframe(raw_df, mode="per_strain")
        clean_df.to_csv(data_dir / "ames_per_strain_clean.csv", index=False)
        return mode, clean_df, stats

    mode = "overall"
    clean_path = data_dir / "ames_overall_clean.csv"
    if clean_path.exists():
        clean_df = pd.read_csv(clean_path)
        raw_count = len(pd.read_csv(data_dir / "ames_overall.csv")) if (data_dir / "ames_overall.csv").exists() else len(clean_df)
        stats = DatasetStats(
            raw_rows=raw_count,
            valid_in_domain_rows=len(clean_df),
            conflicts_dropped=0,
            duplicates_dropped=0,
            final_rows=len(clean_df),
            unique_molecules=int(clean_df["smiles"].nunique()),
            train_rows=int((clean_df["split"] == "train").sum()),
            val_rows=int((clean_df["split"] == "val").sum()),
            test_rows=int((clean_df["split"] == "test").sum()),
            positive_rate=round(float(clean_df["label"].mean()), 4),
        )
        return mode, clean_df, stats

    raw_df = _download_tdc_ames(data_dir)
    clean_df, stats = clean_and_split_dataframe(raw_df, mode="overall")
    clean_df.to_csv(clean_path, index=False)
    return mode, clean_df, stats


def print_dataset_stats(mode: str, stats: DatasetStats) -> None:
    """Print summary statistics for the prepared dataset."""
    print(f"Dataset mode: {mode}")
    print(f"  Raw rows:              {stats.raw_rows}")
    print(f"  Valid (MW 100-1000):   {stats.valid_in_domain_rows}")
    print(f"  Conflicts dropped:     {stats.conflicts_dropped}")
    print(f"  Duplicates dropped:    {stats.duplicates_dropped}")
    print(f"  Final cleaned rows:    {stats.final_rows} ({stats.unique_molecules} unique molecules)")
    print(f"  Split (train/val/test): {stats.train_rows} / {stats.val_rows} / {stats.test_rows}")
    print(f"  Positive class rate:   {stats.positive_rate:.2%}")
