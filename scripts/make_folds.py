"""
Generate the fixed cross-validation folds ONCE and save them to CSV.

StratifiedGroupKFold: patients (groups) never cross folds, and each fold's
malignant/benign ratio is kept as close to the overall ratio as the patient
grouping allows. The output CSV is the single source of truth for folds:
commit it and reuse it for every model and every run. Do not regenerate it
(fold assignment can differ across machines / scikit-learn versions).

Usage:
    python scripts/make_folds.py [--labels data/processed/labels_v2.csv]
                                 [--out data/processed/folds_v2_stratified.csv]
                                 [--folds 10] [--seed 42]
"""
import argparse
from pathlib import Path

import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedGroupKFold


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="data/processed/labels_v2.csv")
    ap.add_argument("--out", default="data/processed/folds_v2_stratified.csv")
    ap.add_argument("--folds", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force", action="store_true", help="overwrite an existing folds file")
    a = ap.parse_args()

    out = Path(a.out)
    if out.exists() and not a.force:
        raise SystemExit(f"{out} already exists; folds are generated once. Use --force to overwrite.")

    df = pd.read_csv(a.labels)
    sgkf = StratifiedGroupKFold(n_splits=a.folds, shuffle=True, random_state=a.seed)
    df["fold"] = -1
    for k, (_, val_idx) in enumerate(sgkf.split(df, df["label"], df["patient_id"]), start=1):
        df.loc[df.index[val_idx], "fold"] = k
    assert (df["fold"] > 0).all()

    # Invariant: every patient sits in exactly one fold
    assert (df.groupby("patient_id")["fold"].nunique() == 1).all(), "patient split across folds"

    df[["patient_id", "nodule_id", "label", "fold"]].to_csv(out, index=False)

    overall = df["label"].mean()
    print(f"scikit-learn {sklearn.__version__}, seed {a.seed}; overall malignant fraction {overall:.3f}")
    print("fold  nodules  patients  malignant  benign  malignant_frac")
    for k, g in df.groupby("fold"):
        print(f"{k:>4}  {len(g):>7}  {g['patient_id'].nunique():>8}  {int(g['label'].sum()):>9}  "
              f"{int((g['label'] == 0).sum()):>6}  {g['label'].mean():>14.3f}")
    print(f"saved → {out}")


if __name__ == "__main__":
    main()
