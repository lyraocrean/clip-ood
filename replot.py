import numpy as np
from plot import plot_score_distributions
from eval import compute_auroc, compute_fpr95

id_scores  = np.load("results/id_scores_full.npy")
ood_scores = np.load("results/ood_scores_full.npy")
auroc = compute_auroc(id_scores, ood_scores)
fpr95 = compute_fpr95(id_scores, ood_scores)
plot_score_distributions(id_scores, ood_scores, auroc, fpr95,
                         save_path="results/score_distribution_full.png")
