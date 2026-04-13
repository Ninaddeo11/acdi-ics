"""
experiments/certify.py
-----------------------
Certified robustness via Randomized Smoothing.
Computes per-sample ℓ₂ certified radius using the abstain-based method.

Reference:
  Salman et al., "Provably Robust Deep Learning via Adversarially Trained
  Smoothed Classifiers", NeurIPS 2020

Usage:
  python experiments/certify.py \
      --checkpoint checkpoints/pdm_acdi_ics.pt \
      --data data/processed/swat/test.pt \
      --sigma 0.12 --n 10000 \
      --output results/metrics/swat_certified.json
"""

import argparse
import json
import math
import torch
import numpy as np
from pathlib import Path
from scipy.stats import norm as sp_norm
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.lstm_pdm import LSTMPdM
from torch.utils.data import DataLoader, TensorDataset


def smooth_predict(
    model: LSTMPdM,
    x: torch.Tensor,
    sigma: float,
    n: int,
    batch_size: int,
    device: str,
) -> tuple[int, float]:
    """
    Monte Carlo estimate of the smoothed classifier's top class and
    its lower confidence bound.

    Returns:
        (predicted_class, p_lower_bound)
        predicted_class = -1  if abstaining
    """
    counts = torch.zeros(2, device=device)
    remaining = n

    while remaining > 0:
        bs = min(batch_size, remaining)
        noise = torch.randn(bs, *x.shape, device=device) * sigma
        x_batch = (x.unsqueeze(0) + noise)             # (bs, T, D)
        x_batch = x_batch.view(bs, *x.shape)

        with torch.no_grad():
            logits, _ = model(x_batch)
            preds = logits.argmax(dim=1)
        counts += torch.bincount(preds, minlength=2).float()
        remaining -= bs

    top_class = int(counts.argmax())
    n_top = int(counts[top_class])

    # Clopper–Pearson lower confidence bound at alpha=0.001
    from scipy.stats import binom
    p_lower = binom.ppf(0.001, n, n_top / n)

    if p_lower < 0.5:
        return -1, 0.0   # abstain

    # ℓ₂ certified radius = σ · Φ⁻¹(p_lower)
    radius = float(sigma * sp_norm.ppf(p_lower))
    return top_class, radius


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Certifying on {device} | σ={args.sigma} | N={args.n}")

    # Load model
    ckpt = torch.load(args.checkpoint, map_location=device)
    cfg  = ckpt.get("model_config", {})
    model = LSTMPdM(
        input_dim=cfg.get("input_dim", 51),
        hidden_dim=cfg.get("hidden_dim", 256),
        num_layers=cfg.get("num_layers", 3),
        n_classes=2,
    ).to(device)
    model.load_state_dict(ckpt.get("model", ckpt))
    model.eval()

    # Load data
    test_data = torch.load(args.data)
    windows   = test_data["windows"]   # (N, D, T)
    labels    = test_data["labels"]

    results = {
        "sigma": args.sigma,
        "n_samples": args.n,
        "per_sample": [],
    }

    correct = certified_correct = abstained = 0

    for i in tqdm(range(min(args.max_samples, len(windows))), desc="Certifying"):
        x = windows[i].permute(1, 0).to(device)   # (T, D)
        y = int(labels[i])

        pred_class, radius = smooth_predict(
            model, x, args.sigma, args.n, batch_size=64, device=device
        )

        is_correct  = (pred_class == y)
        is_certified = (radius > 0.0 and is_correct)

        results["per_sample"].append({
            "idx": i,
            "label": y,
            "pred": pred_class,
            "radius": radius,
            "correct": bool(is_correct),
            "certified": bool(is_certified),
        })

        if pred_class == -1:
            abstained += 1
        elif is_correct:
            correct += 1
            if is_certified:
                certified_correct += 1

    n_eval = len(results["per_sample"])
    summary = {
        "clean_accuracy":    correct / n_eval,
        "certified_accuracy": certified_correct / n_eval,
        "abstain_rate":      abstained / n_eval,
        "mean_radius":       float(np.mean([s["radius"] for s in results["per_sample"]])),
        "median_radius":     float(np.median([s["radius"] for s in results["per_sample"]])),
    }
    results["summary"] = summary

    print("\n── Certification Summary ──────────────────────────────────")
    for k, v in summary.items():
        print(f"  {k:25s}: {v:.4f}")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nCertification results saved → {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint",  required=True)
    parser.add_argument("--data",        required=True)
    parser.add_argument("--sigma",       type=float, default=0.12)
    parser.add_argument("--n",           type=int,   default=10000)
    parser.add_argument("--max_samples", type=int,   default=500,
                        help="Limit samples for speed (full test set is slow)")
    parser.add_argument("--output",      default="results/metrics/certified.json")
    main(parser.parse_args())
