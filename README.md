# CLIP Zero-Shot OOD Detection — MCM

Reproduces the **MCM (Maximum Concept Matching)** method for zero-shot out-of-distribution detection using CLIP.

> Ming et al., *"Delving into Out-of-Distribution Detection with Vision-Language Representations"*, NeurIPS 2022.

---

## Method

For each image, CLIP computes cosine similarity against `N` text prompts
`"a photo of a {class}"` for every in-distribution class.
The similarities are scaled by a temperature `T` and passed through softmax;
the **maximum softmax probability** is the MCM score.

```
score(x) = max_k  softmax( sim(x, t_k) / T )
```

- **High score** → image looks like some known class → predicted **ID**  
- **Low score**  → image matches no known class well → predicted **OOD**

---

## Setup

```bash
conda create -n clip_ood python=3.10 -y
conda activate clip_ood
pip install -r requirements.txt
```

CLIP weights (`ViT-B/32`, OpenAI) are downloaded automatically on first run (~350 MB).  
CIFAR-10 and SVHN test sets are downloaded automatically to `data/`.

---

## Usage

```bash
# Quick smoke-test (1 000 samples each, ~1 min on GPU)
python main.py --smoke-test

# Full evaluation (~10 000 ID + ~26 000 OOD)
python main.py

# Tune temperature (MCM paper uses T=1/100 for some settings)
python main.py --temperature 0.01
```

Results are printed to stdout and saved under `results/`.

---

## Results

| Setting | AUROC | FPR@95 |
|---------|-------|--------|
| CIFAR-10 (ID) vs SVHN (OOD), T=1.0 | **99.38%** | **0.81%** |

![Score Distribution](results/score_distribution_full.png)

SVHN scores (OOD) collapse to a sharp spike near 0.1 — CLIP sees nothing recognisable,
so probability is split evenly across all 10 classes.
CIFAR-10 scores (ID) spread rightward as CLIP confidently matches each image to a class.
The two distributions are nearly non-overlapping, producing near-perfect separation.

---

## File Structure

```
.
├── clip_ood.py   # model loading, text encoding, MCM score computation
├── eval.py       # AUROC and FPR@95 metrics
├── plot.py       # score distribution histogram
├── main.py       # end-to-end pipeline entry point
├── requirements.txt
├── data/         # auto-downloaded datasets
└── results/      # scores (.npy) and plots (.png)
```

---

## Hardware

Tested on RTX 4060 8 GB. Default batch size 256 uses ~2 GB VRAM.
Reduce `--batch-size` if you hit OOM.
