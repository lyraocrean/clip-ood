"""
OOD detection evaluation metrics: AUROC and FPR@95TPR.

Convention used throughout:
  - ID scores are HIGH  (model predicts "this looks in-distribution")
  - OOD scores are LOW

sklearn's roc_auc_score expects binary labels where 1 = positive class.
We label ID=1, OOD=0 and pass scores directly.
"""

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def compute_auroc(id_scores: np.ndarray, ood_scores: np.ndarray) -> float:
    """AUROC: probability that a random ID sample scores higher than a random OOD sample."""
    labels = np.concatenate([np.ones(len(id_scores)), np.zeros(len(ood_scores))])
    scores = np.concatenate([id_scores, ood_scores])
    return float(roc_auc_score(labels, scores))


def compute_fpr95(id_scores: np.ndarray, ood_scores: np.ndarray) -> float:
    """FPR at 95% TPR: fraction of OOD samples incorrectly accepted when 95% of ID are accepted."""
    labels = np.concatenate([np.ones(len(id_scores)), np.zeros(len(ood_scores))])
    scores = np.concatenate([id_scores, ood_scores])

    fpr, tpr, _ = roc_curve(labels, scores)
    # find the threshold where TPR >= 0.95 for the first time
    idx = np.searchsorted(tpr, 0.95)
    if idx >= len(fpr):
        return float(fpr[-1])
    return float(fpr[idx])


def print_results(auroc: float, fpr95: float) -> None:
    print("\n" + "=" * 40)
    print("  OOD Detection Results")
    print("=" * 40)
    print(f"  AUROC  : {auroc * 100:.2f}%")
    print(f"  FPR@95 : {fpr95 * 100:.2f}%")
    print("=" * 40 + "\n")
