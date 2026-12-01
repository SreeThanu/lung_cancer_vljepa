"""
Statistical summary of pooled out-of-fold (OOF) predictions.

  python scripts/oof_stats.py checkpoints/densenet/oof_predictions.csv
  python scripts/oof_stats.py A_oof.csv --compare B_oof.csv   # paired DeLong test

Reports, at threshold 0.5:
  - point estimates (AUC, accuracy, balanced accuracy, sensitivity, specificity, MCC)
  - 95% CIs from a PATIENT-level bootstrap (patients resampled with replacement,
    so nodules of the same patient stay together)
  - Wilson CIs for accuracy / sensitivity / specificity (nodule-level, for reference)
  - DeLong 95% CI for AUC and one-sided binomial test of accuracy vs. majority class
  - with --compare: paired DeLong test for the AUC difference (same nodules required)
"""
import argparse

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             matthews_corrcoef, roc_auc_score)


def point(y, p):
    yp = (p >= 0.5).astype(int)
    tp = int(((yp == 1) & (y == 1)).sum()); tn = int(((yp == 0) & (y == 0)).sum())
    fp = int(((yp == 1) & (y == 0)).sum()); fn = int(((yp == 0) & (y == 1)).sum())
    return dict(auc=roc_auc_score(y, p), accuracy=accuracy_score(y, yp),
                balanced_accuracy=balanced_accuracy_score(y, yp),
                sensitivity=tp / (tp + fn), specificity=tn / (tn + fp),
                mcc=matthews_corrcoef(y, yp)), (tp, tn, fp, fn)


def wilson(k, n, z=1.959964):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def delong_components(y, p):
    pos, neg = p[y == 1], p[y == 0]
    # psi(x, y) = 1 if x > y, 0.5 if equal
    cmp = (pos[:, None] > neg[None, :]).astype(float) + 0.5 * (pos[:, None] == neg[None, :])
    return cmp.mean(), cmp.mean(axis=1), cmp.mean(axis=0)  # auc, V10 (per pos), V01 (per neg)


def delong_ci(y, p):
    auc, v10, v01 = delong_components(y, p)
    var = v10.var(ddof=1) / len(v10) + v01.var(ddof=1) / len(v01)
    se = np.sqrt(var)
    return auc, se, (auc - 1.959964 * se, auc + 1.959964 * se)


def delong_paired(y, pa, pb):
    a, a10, a01 = delong_components(y, pa)
    b, b10, b01 = delong_components(y, pb)
    s10 = np.cov(np.vstack([a10, b10])); s01 = np.cov(np.vstack([a01, b01]))
    var = (s10[0, 0] + s10[1, 1] - 2 * s10[0, 1]) / len(a10) + \
          (s01[0, 0] + s01[1, 1] - 2 * s01[0, 1]) / len(a01)
    z = (a - b) / np.sqrt(var)
    return a, b, z, 2 * stats.norm.sf(abs(z))


def patient_bootstrap(df, n_boot, seed):
    rng = np.random.default_rng(seed)
    groups = [g.index.values for _, g in df.groupby("patient_id")]
    y = df["label"].values; p = df["prob_malignant"].values
    out = []
    for _ in range(n_boot):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        if y[idx].min() == y[idx].max():
            continue
        out.append(point(y[idx], p[idx])[0])
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("oof")
    ap.add_argument("--compare")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    df = pd.read_csv(a.oof).reset_index(drop=True)
    y = df["label"].values.astype(int); p = df["prob_malignant"].values
    n = len(y); n_pos = int(y.sum()); n_neg = n - n_pos
    print(f"{a.oof}: {n} nodules, {df['patient_id'].nunique()} patients, "
          f"{n_pos} malignant / {n_neg} benign")

    est, (tp, tn, fp, fn) = point(y, p)
    print(f"Confusion matrix @0.5: TP={tp} TN={tn} FP={fp} FN={fn}")

    boot = patient_bootstrap(df, a.n_boot, a.seed)
    print(f"\nPatient-level bootstrap ({len(boot)} resamples), 95% percentile CIs:")
    for k, v in est.items():
        lo, hi = np.percentile(boot[k], [2.5, 97.5])
        print(f"  {k:<18} {v:.4f}  [{lo:.4f}, {hi:.4f}]")

    auc, se, (lo, hi) = delong_ci(y, p)
    print(f"\nDeLong AUC {auc:.4f}, SE {se:.4f}, 95% CI [{lo:.4f}, {hi:.4f}] (nodule-level)")
    for name, k, m in [("accuracy", tp + tn, n), ("sensitivity", tp, n_pos), ("specificity", tn, n_neg)]:
        l, h = wilson(k, m)
        print(f"Wilson {name:<12} {k / m:.4f} [{l:.4f}, {h:.4f}] (nodule-level)")
    maj = max(n_pos, n_neg) / n
    pv = stats.binomtest(tp + tn, n, maj, alternative="greater").pvalue
    print(f"Accuracy vs majority-class baseline {maj:.4f}: one-sided binomial p = {pv:.3g}")

    if a.compare:
        db = pd.read_csv(a.compare)
        m = df.merge(db[["nodule_id", "label", "prob_malignant"]], on="nodule_id",
                     suffixes=("", "_b"), validate="one_to_one")
        assert len(m) == n and (m["label"] == m["label_b"]).all(), "files must cover the same nodules/labels"
        A, B, z, pv = delong_paired(m["label"].values.astype(int), m["prob_malignant"].values,
                                    m["prob_malignant_b"].values)
        print(f"\nPaired DeLong: AUC {A:.4f} ({a.oof}) vs {B:.4f} ({a.compare}); "
              f"z = {z:.2f}, two-sided p = {pv:.3g}")


if __name__ == "__main__":
    main()
