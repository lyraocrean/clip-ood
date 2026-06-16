"""
Plot the MCM score distributions for ID (CIFAR-10) and OOD (SVHN) samples.
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def plot_score_distributions(id_scores: np.ndarray, ood_scores: np.ndarray,
                             auroc: float, fpr95: float,
                             save_path: str = "results/score_distribution.png") -> None:
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 5))

    all_scores = np.concatenate([id_scores, ood_scores])
    lo, hi = all_scores.min(), all_scores.max()
    margin = (hi - lo) * 0.05
    bins = np.linspace(lo - margin, hi + margin, 80)

    ax.hist(ood_scores, bins=bins, alpha=0.65, color="#e74c3c",
            label="OOD (SVHN)", density=True)
    ax.hist(id_scores,  bins=bins, alpha=0.65, color="#2ecc71",
            label="ID (CIFAR-10)", density=True)

    ax.set_xlabel("MCM Score (max softmax probability)", fontsize=12)
    ax.set_ylabel("Density", fontsize=12)
    ax.set_title(
        f"MCM Score Distribution — CLIP ViT-B/32\n"
        f"AUROC: {auroc * 100:.2f}%  |  FPR@95: {fpr95 * 100:.2f}%",
        fontsize=13,
    )
    ax.legend(fontsize=11)
    ax.set_xlim(lo - margin, hi + margin)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[plot] saved → {save_path}")
