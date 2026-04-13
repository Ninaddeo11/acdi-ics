"""
experiments/train_ddpm.py
--------------------------
Train the ACDI-ICS Conditional DDPM on SWaT or WADI.

Usage:
  python experiments/train_ddpm.py --config configs/ddpm_swat.yaml
  python experiments/train_ddpm.py --config configs/ddpm_wadi.yaml --resume checkpoints/ddpm_epoch50.pt
"""

import os
import argparse
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from pathlib import Path
from copy import deepcopy
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.ddpm import ConditionalDDPM, UNet1D
from src.utils.physics import ICSConstraintProjector
from src.utils.logging import get_logger


# ─── EMA helper ──────────────────────────────────────────────────────────────

class EMA:
    def __init__(self, model: nn.Module, decay: float = 0.9999):
        self.decay = decay
        self.shadow = deepcopy(model).eval()

    @torch.no_grad()
    def update(self, model: nn.Module):
        for s, m in zip(self.shadow.parameters(), model.parameters()):
            s.data = self.decay * s.data + (1 - self.decay) * m.data


# ─── Conditioning vector builder ─────────────────────────────────────────────

def build_condition(modes, labels, n_modes, n_classes, cond_dim, device):
    """One-hot encode mode + label, project to cond_dim."""
    B = modes.shape[0]
    mode_oh  = torch.zeros(B, n_modes,   device=device).scatter_(1, modes.view(-1,1), 1)
    label_oh = torch.zeros(B, n_classes, device=device).scatter_(1, labels.view(-1,1), 1)
    raw = torch.cat([mode_oh, label_oh], dim=1)   # (B, n_modes+n_classes)
    # Pad / truncate to cond_dim
    if raw.shape[1] < cond_dim:
        raw = torch.cat([raw, torch.zeros(B, cond_dim - raw.shape[1], device=device)], dim=1)
    return raw[:, :cond_dim]


# ─── Main training loop ───────────────────────────────────────────────────────

def train(cfg: dict, resume: str = None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")

    # ── Data ─────────────────────────────────────────────────────────────────
    data_dir = Path(cfg["dataset"]["path"])
    train_data = torch.load(data_dir / "train.pt")
    val_data   = torch.load(data_dir / "val.pt")

    train_ds = TensorDataset(
        train_data["windows"], train_data["labels"], train_data["modes"]
    )
    val_ds = TensorDataset(
        val_data["windows"], val_data["labels"], val_data["modes"]
    )

    train_loader = DataLoader(train_ds, batch_size=cfg["training"]["batch_size"],
                              shuffle=True, num_workers=4, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=cfg["training"]["batch_size"],
                              shuffle=False, num_workers=2)

    # ── Model ─────────────────────────────────────────────────────────────────
    unet = UNet1D(
        in_channels=cfg["dataset"]["n_sensors"],
        model_channels=cfg["unet"]["model_channels"],
        channel_mult=tuple(cfg["unet"]["channel_mult"]),
        num_res_blocks=cfg["unet"]["num_res_blocks"],
        attn_resolutions=tuple(cfg["unet"]["attention_resolutions"]),
        dropout=cfg["unet"]["dropout"],
        condition_dim=cfg["ddpm"]["condition_dim"],
    ).to(device)

    ddpm = ConditionalDDPM(
        model=unet,
        T=cfg["ddpm"]["T"],
        schedule=cfg["ddpm"]["schedule"],
    ).to(device)

    ema = EMA(ddpm, decay=cfg["training"]["ema_decay"])

    # ── Physics ───────────────────────────────────────────────────────────────
    projector = None
    if cfg["physics_constraints"]["enabled"]:
        ranges_file = cfg["physics_constraints"].get("sensor_ranges_file")
        if ranges_file and os.path.exists(ranges_file):
            projector = ICSConstraintProjector.from_yaml(
                ranges_file, n_sensors=cfg["dataset"]["n_sensors"]
            )
        else:
            print("Warning: sensor_ranges_file not found; physics projection disabled.")

    # ── Optimiser ─────────────────────────────────────────────────────────────
    optimizer = AdamW(ddpm.parameters(), lr=cfg["training"]["lr"])
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg["training"]["epochs"])

    ckpt_dir = Path(cfg["training"]["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    start_epoch = 0
    if resume:
        ckpt = torch.load(resume, map_location=device)
        ddpm.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt["epoch"] + 1
        print(f"Resumed from epoch {start_epoch}")

    # ── Training ──────────────────────────────────────────────────────────────
    cond_dim = cfg["ddpm"]["condition_dim"]
    n_modes  = cfg["clustering"]["n_clusters"]
    n_classes = 2

    best_val_loss = float("inf")

    for epoch in range(start_epoch, cfg["training"]["epochs"]):
        ddpm.train()
        total_loss = 0.0

        for windows, labels, modes in tqdm(train_loader, desc=f"Epoch {epoch+1}", leave=False):
            windows = windows.to(device)
            labels  = labels.to(device)
            modes   = modes.to(device)

            c = build_condition(modes, labels, n_modes, n_classes, cond_dim, device)
            loss = ddpm.loss(windows, c)

            # Physics penalty
            if projector is not None:
                loss = loss + projector.physics_penalty(windows)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(ddpm.parameters(), cfg["training"]["grad_clip"])
            optimizer.step()
            ema.update(ddpm)
            total_loss += loss.item()

        scheduler.step()
        avg_loss = total_loss / len(train_loader)

        # Validation
        ddpm.eval()
        val_loss = 0.0
        with torch.no_grad():
            for windows, labels, modes in val_loader:
                windows = windows.to(device)
                labels  = labels.to(device)
                modes   = modes.to(device)
                c = build_condition(modes, labels, n_modes, n_classes, cond_dim, device)
                val_loss += ddpm.loss(windows, c).item()
        val_loss /= len(val_loader)

        print(f"Epoch {epoch+1:03d} | Train Loss: {avg_loss:.4f} | Val Loss: {val_loss:.4f}")

        # Save checkpoint
        if (epoch + 1) % cfg["training"]["save_every"] == 0:
            torch.save(
                {"model": ddpm.state_dict(), "ema": ema.shadow.state_dict(),
                 "optimizer": optimizer.state_dict(), "epoch": epoch},
                ckpt_dir / f"ddpm_epoch{epoch+1}.pt",
            )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                {"model": ddpm.state_dict(), "ema": ema.shadow.state_dict(),
                 "optimizer": optimizer.state_dict(), "epoch": epoch},
                ckpt_dir / f"ddpm_{cfg['dataset']['name']}_best.pt",
            )
            print(f"  ✓ Best model saved (val_loss={best_val_loss:.4f})")

    print("DDPM training complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument("--resume", default=None,  help="Checkpoint to resume from")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    train(cfg, resume=args.resume)
