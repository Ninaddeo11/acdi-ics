"""
experiments/generate_synthetic.py
-----------------------------------
Generate synthetic failure sequences using the trained ACDI-ICS DDPM.
Outputs a .pt file ready for use in AugmentedICSDataset.

Usage:
  python experiments/generate_synthetic.py \
      --checkpoint checkpoints/ddpm_swat_best.pt \
      --config configs/ddpm_swat.yaml \
      --n_samples 5000 \
      --output data/synthetic/swat_synth.pt
"""

import argparse
import yaml
import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.ddpm import ConditionalDDPM, UNet1D
from src.models.lstm_pdm import LSTMPdM
from src.utils.physics import ICSConstraintProjector


def build_condition(mode, failure, n_modes, n_classes, cond_dim, device):
    B = 1
    mode_oh  = torch.zeros(B, n_modes,   device=device)
    label_oh = torch.zeros(B, n_classes, device=device)
    mode_oh[0, mode] = 1.0
    label_oh[0, failure] = 1.0
    raw = torch.cat([mode_oh, label_oh], dim=1)
    if raw.shape[1] < cond_dim:
        raw = torch.cat([raw, torch.zeros(B, cond_dim - raw.shape[1], device=device)], dim=1)
    return raw[:, :cond_dim]


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Generating on {device}")

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    # Load DDPM
    unet = UNet1D(
        in_channels=cfg["dataset"]["n_sensors"],
        model_channels=cfg["unet"]["model_channels"],
        channel_mult=tuple(cfg["unet"]["channel_mult"]),
        num_res_blocks=cfg["unet"]["num_res_blocks"],
        attn_resolutions=tuple(cfg["unet"]["attention_resolutions"]),
        dropout=cfg["unet"]["dropout"],
        condition_dim=cfg["ddpm"]["condition_dim"],
    ).to(device)

    ddpm = ConditionalDDPM(unet, T=cfg["ddpm"]["T"], schedule=cfg["ddpm"]["schedule"]).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    # Prefer EMA weights if available
    state = ckpt.get("ema", ckpt.get("model", ckpt))
    ddpm.load_state_dict(state)
    ddpm.eval()

    # Optional downstream PdM model for adversarial guidance
    pdm_model = None
    if args.pdm_checkpoint:
        pdm_ckpt = torch.load(args.pdm_checkpoint, map_location=device)
        pdm_cfg  = pdm_ckpt.get("model_config", {})
        pdm_model = LSTMPdM(
            input_dim=cfg["dataset"]["n_sensors"],
            hidden_dim=pdm_cfg.get("hidden_dim", 256),
        ).to(device)
        pdm_model.load_state_dict(pdm_ckpt.get("model", pdm_ckpt))
        pdm_model.eval()
        print("PdM model loaded for adversarial guidance.")

    # Physics projector
    projector = None
    ranges_file = cfg["physics_constraints"].get("sensor_ranges_file", "")
    if cfg["physics_constraints"]["enabled"] and Path(ranges_file).exists():
        projector = ICSConstraintProjector.from_yaml(
            ranges_file, n_sensors=cfg["dataset"]["n_sensors"]
        )

    n_modes   = cfg["clustering"]["n_clusters"]
    n_classes = 2
    cond_dim  = cfg["ddpm"]["condition_dim"]
    D = cfg["dataset"]["n_sensors"]
    T = cfg["dataset"]["window_size"]

    all_windows, all_labels, all_modes = [], [], []

    # Generate equal amounts of each failure mode per operating regime
    per_combo = args.n_samples // (n_modes * (n_classes - 1))
    print(f"Generating {per_combo} samples per (mode, failure_type) combination...")

    for mode_id in range(n_modes):
        for fault_id in range(1, n_classes):   # only fault classes (not healthy)
            c = build_condition(mode_id, fault_id, n_modes, n_classes, cond_dim, device)

            for _ in tqdm(range(per_combo), desc=f"Mode {mode_id} / Fault {fault_id}", leave=False):
                with torch.no_grad():
                    sample = ddpm.sample(
                        shape=(1, D, T),
                        c=c,
                        guidance_scale=cfg["ddpm"]["guidance_scale"],
                        pdm_model=pdm_model,
                        target_label=0,        # evade healthy detection
                        physics_projector=projector,
                        device=device,
                    )
                all_windows.append(sample.cpu())
                all_labels.append(fault_id)
                all_modes.append(mode_id)

    windows_tensor = torch.cat(all_windows, dim=0)         # (N, D, T)
    labels_tensor  = torch.tensor(all_labels, dtype=torch.long)
    modes_tensor   = torch.tensor(all_modes,  dtype=torch.long)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"windows": windows_tensor, "labels": labels_tensor, "modes": modes_tensor},
        out,
    )
    print(f"\nSaved {len(windows_tensor)} synthetic sequences → {out}")
    print(f"  Shape:  {windows_tensor.shape}")
    print(f"  Faults: {labels_tensor.sum().item()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint",     required=True, help="Trained DDPM checkpoint")
    parser.add_argument("--config",         required=True, help="YAML config path")
    parser.add_argument("--n_samples",      type=int, default=5000)
    parser.add_argument("--output",         default="data/synthetic/synth.pt")
    parser.add_argument("--pdm_checkpoint", default=None,
                        help="Optional PdM checkpoint for adversarial guidance")
    main(parser.parse_args())
