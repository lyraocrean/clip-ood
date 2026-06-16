"""
Main entry point for MCM zero-shot OOD detection.

Usage:
  # quick smoke-test with 1000 samples each
  python main.py --smoke-test

  # full evaluation
  python main.py

  # tune temperature
  python main.py --temperature 0.01
"""

import argparse
import numpy as np
import torch
from pathlib import Path
from torch.utils.data import DataLoader, Subset
import torchvision.transforms as T
import torchvision.datasets as datasets

from clip_ood import (
    load_clip_model,
    encode_text_prompts,
    compute_mcm_scores,
    CIFAR10_CLASSES,
    PROMPT_TEMPLATE,
)
from eval import compute_auroc, compute_fpr95, print_results
from plot import plot_score_distributions


def parse_args():
    p = argparse.ArgumentParser(description="MCM zero-shot OOD detection with CLIP")
    p.add_argument("--model",       default="ViT-B-32",  help="open_clip model name")
    p.add_argument("--pretrained",  default="openai",    help="open_clip pretrained weights")
    p.add_argument("--temperature", type=float, default=1.0, help="softmax temperature")
    p.add_argument("--batch-size",  type=int,   default=256,  help="inference batch size")
    p.add_argument("--data-root",   default="data",           help="dataset download directory")
    p.add_argument("--results-dir", default="results",        help="output directory for plot/npy")
    p.add_argument("--smoke-test",  action="store_true",
                   help="use only 1000 samples per dataset for a quick check")
    p.add_argument("--num-workers", type=int, default=2)
    return p.parse_args()


def build_dataloader(dataset, batch_size: int, num_workers: int,
                     max_samples: int | None = None) -> DataLoader:
    if max_samples is not None and max_samples < len(dataset):
        indices = torch.randperm(len(dataset))[:max_samples].tolist()
        dataset = Subset(dataset, indices)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False,
                      num_workers=num_workers, pin_memory=True)


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[device] {device}")

    # ── 1. Load CLIP ──────────────────────────────────────────────────────────
    print(f"[model] loading {args.model} ({args.pretrained}) …")
    model, preprocess, tokenizer = load_clip_model(args.model, args.pretrained, device)

    # ── 2. Encode text prompts ────────────────────────────────────────────────
    print(f"[text] encoding {len(CIFAR10_CLASSES)} CIFAR-10 class prompts …")
    text_features = encode_text_prompts(
        model, tokenizer, CIFAR10_CLASSES, PROMPT_TEMPLATE, device
    )

    # ── 3. SVHN preprocessing ─────────────────────────────────────────────────
    # SVHN images are 32×32 RGB — same spatial resolution as CIFAR-10.
    # open_clip's preprocess already handles resize + normalize, so reuse it.
    svhn_transform = preprocess

    # ── 4. Load datasets ──────────────────────────────────────────────────────
    data_root = args.data_root
    max_n = 1000 if args.smoke_test else None

    print(f"[data] loading CIFAR-10 test set …")
    cifar10 = datasets.CIFAR10(root=data_root, train=False,
                                download=True, transform=preprocess)

    print(f"[data] loading SVHN test set …")
    svhn = datasets.SVHN(root=data_root, split="test",
                         download=True, transform=svhn_transform)

    id_loader  = build_dataloader(cifar10, args.batch_size, args.num_workers, max_n)
    ood_loader = build_dataloader(svhn,    args.batch_size, args.num_workers, max_n)

    n_id  = len(id_loader.dataset)
    n_ood = len(ood_loader.dataset)
    print(f"[data] ID samples: {n_id} | OOD samples: {n_ood}")

    # ── 5. Compute MCM scores ─────────────────────────────────────────────────
    print(f"[score] computing ID scores (T={args.temperature}) …")
    id_scores = compute_mcm_scores(
        model, id_loader, text_features, args.temperature, device
    ).numpy()

    print(f"[score] computing OOD scores …")
    ood_scores = compute_mcm_scores(
        model, ood_loader, text_features, args.temperature, device
    ).numpy()

    # ── 6. Evaluate ───────────────────────────────────────────────────────────
    auroc = compute_auroc(id_scores, ood_scores)
    fpr95 = compute_fpr95(id_scores, ood_scores)
    print_results(auroc, fpr95)

    # ── 7. Save scores & plot ─────────────────────────────────────────────────
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    tag = "smoke" if args.smoke_test else "full"
    np.save(results_dir / f"id_scores_{tag}.npy",  id_scores)
    np.save(results_dir / f"ood_scores_{tag}.npy", ood_scores)
    print(f"[save] scores → {results_dir}/{{id,ood}}_scores_{tag}.npy")

    plot_score_distributions(
        id_scores, ood_scores, auroc, fpr95,
        save_path=str(results_dir / f"score_distribution_{tag}.png"),
    )

    if args.smoke_test:
        print("[note] smoke-test done. Run without --smoke-test for full evaluation.")


if __name__ == "__main__":
    main()
