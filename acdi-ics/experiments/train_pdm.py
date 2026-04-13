"""
experiments/train_pdm.py
--------------------------
Train LSTM-based Predictive Maintenance models.
Supports three modes:
  baseline  → M1: real data only
  synth     → M2: real + synthetic natural failures
  acdi_ics  → M3: real + adversarial synthetic + TRADES

Usage:
  python experiments/train_pdm.py --config configs/ddpm_swat.yaml --mode baseline
  python experiments/train_pdm.py --config configs/ddpm_swat.yaml --mode synth \
      --synthetic data/synthetic/swat_synth.pt
  python experiments/train_pdm.py --config configs/ddpm_swat.yaml --mode acdi_ics \
      --synthetic data/synthetic/swat_synth.pt
"""

import argparse
import yaml
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from pathlib import Path
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, f1_score
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.lstm_pdm import LSTMPdM
from src.data.dataset import ICSWindowDataset, AugmentedICSDataset
from src.utils.trades import trades_loss
from src.utils.logging import get_logger

logger = get_logger()


def get_dataset(cfg, mode, synth_pt):
    data_dir = Path(cfg["dataset"]["path"])
    train_pt = str(data_dir / "train.pt")
    val_pt   = str(data_dir / "val.pt")

    if mode == "baseline":
        train_ds = ICSWindowDataset(train_pt)
    else:
        adv_ratio = cfg["robust_training"]["adv_ratio"] if mode == "acdi_ics" else 0.0
        train_ds  = AugmentedICSDataset(train_pt, synth_pt, adv_ratio=adv_ratio)

    val_ds = ICSWindowDataset(val_pt)
    return train_ds, val_ds


def make_loader(dataset, batch_size, shuffle=True, balanced=True):
    if balanced and hasattr(dataset, "class_weights"):
        weights  = dataset.class_weights()
        sampler  = WeightedRandomSampler(weights, len(weights), replacement=True)
        return DataLoader(dataset, batch_size=batch_size, sampler=sampler,
                          num_workers=4, pin_memory=True)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      num_workers=4, pin_memory=True)


def evaluate(model, loader, device):
    model.eval()
    all_probs, all_labels = [], []
    total_mae = 0.0
    n = 0

    with torch.no_grad():
        for batch in loader:
            x, y = batch[0].to(device), batch[1].to(device)
            x_t = x.permute(0, 2, 1)   # (B, T, D)
            logits, rul = model(x_t)
            probs = F.softmax(logits, dim=1)[:, 1]
            all_probs.append(probs.cpu().numpy())
            all_labels.append(y.cpu().numpy())
            total_mae += (rul.squeeze() - y.float()).abs().sum().item()
            n += len(y)

    probs  = np.concatenate(all_probs)
    labels = np.concatenate(all_labels)
    preds  = (probs >= 0.5).astype(int)
    return {
        "auroc": float(roc_auc_score(labels, probs)),
        "f1":    float(f1_score(labels, preds, zero_division=0)),
        "mae":   total_mae / n,
    }


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Training PdM [{args.mode}] on {device}")

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    train_ds, val_ds = get_dataset(cfg, args.mode, args.synthetic)
    train_loader = make_loader(train_ds, cfg["training"]["batch_size"])
    val_loader   = make_loader(val_ds,   cfg["training"]["batch_size"], shuffle=False)

    model = LSTMPdM(
        input_dim=cfg["dataset"]["n_sensors"],
        hidden_dim=256,
        num_layers=3,
        n_classes=2,
        dropout=0.3,
    ).to(device)

    optimizer = AdamW(model.parameters(), lr=cfg["training"]["lr"])
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg["training"]["epochs"])

    ckpt_dir = Path(cfg["training"]["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    best_auroc = 0.0
    history = []

    for epoch in range(cfg["training"]["epochs"]):
        model.train()
        total_loss = 0.0

        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}", leave=False):
            x, y = batch[0].to(device), batch[1].to(device)
            x_t = x.permute(0, 2, 1)   # (B, T, D)

            if args.mode == "acdi_ics":
                # TRADES robust training
                loss = trades_loss(
                    model=model,
                    x_nat=x_t,
                    y=y,
                    optimizer=optimizer,
                    epsilon=cfg["adversarial_guidance"]["epsilon"],
                    alpha=cfg["adversarial_guidance"]["alpha"],
                    steps=cfg["adversarial_guidance"]["pgd_steps"],
                    beta=1.0 / cfg["robust_training"]["alpha"],
                )
            else:
                optimizer.zero_grad()
                logits, rul = model(x_t)
                loss = F.cross_entropy(logits, y)

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg["training"]["grad_clip"])
            optimizer.step()
            total_loss += loss.item()

        scheduler.step()
        val_metrics = evaluate(model, val_loader, device)
        avg_loss = total_loss / len(train_loader)

        logger.info(
            f"Epoch {epoch+1:03d} | loss={avg_loss:.4f} | "
            f"AUROC={val_metrics['auroc']:.4f} | F1={val_metrics['f1']:.4f}"
        )
        history.append({"epoch": epoch+1, "loss": avg_loss, **val_metrics})

        if val_metrics["auroc"] > best_auroc:
            best_auroc = val_metrics["auroc"]
            torch.save(
                {
                    "model": model.state_dict(),
                    "model_config": {
                        "input_dim": cfg["dataset"]["n_sensors"],
                        "hidden_dim": 256, "num_layers": 3, "n_classes": 2,
                    },
                    "epoch": epoch,
                    "val_metrics": val_metrics,
                },
                args.checkpoint_out,
            )
            logger.info(f"  ✓ Best model saved (AUROC={best_auroc:.4f})")

    # Save training history
    hist_path = Path(args.checkpoint_out).parent / f"history_{args.mode}.json"
    with open(hist_path, "w") as f:
        json.dump(history, f, indent=2)
    logger.info(f"Training history saved → {hist_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",          required=True)
    parser.add_argument("--mode",            choices=["baseline", "synth", "acdi_ics"],
                        default="baseline")
    parser.add_argument("--synthetic",       default=None)
    parser.add_argument("--checkpoint_out",  default="checkpoints/pdm_best.pt")
    main(parser.parse_args())
