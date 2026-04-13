"""
experiments/evaluate_robustness.py
------------------------------------
Full adversarial robustness evaluation suite for ACDI-ICS.
Measures AUROC, F1, Attack Success Rate (ASR) across FGSM, PGD, CW, NES.

Usage:
  python experiments/evaluate_robustness.py \
      --checkpoint checkpoints/pdm_acdi_ics.pt \
      --data data/processed/swat/test.pt \
      --attacks fgsm pgd cw \
      --epsilons 0.01569 0.03137 \
      --output results/metrics/swat_robustness.json
"""

import argparse
import json
import torch
import numpy as np
from pathlib import Path
from sklearn.metrics import roc_auc_score, f1_score, classification_report
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.lstm_pdm import LSTMPdM
from src.attacks.pgd import PGDAttack, FGSMAttack


def load_model(ckpt_path: str, device) -> LSTMPdM:
    ckpt = torch.load(ckpt_path, map_location=device)
    cfg = ckpt.get("model_config", {})
    model = LSTMPdM(
        input_dim=cfg.get("input_dim", 51),
        hidden_dim=cfg.get("hidden_dim", 256),
        num_layers=cfg.get("num_layers", 3),
        n_classes=cfg.get("n_classes", 2),
    ).to(device)
    state = ckpt["model"] if "model" in ckpt else ckpt
    model.load_state_dict(state)
    model.eval()
    return model


def evaluate_clean(model, loader, device):
    all_probs, all_labels = [], []
    with torch.no_grad():
        for x, y, _ in loader:
            x, y = x.to(device), y.to(device)
            # (B, D, T) → (B, T, D)
            probs, _ = model.predict(x.permute(0, 2, 1))
            all_probs.append(probs[:, 1].cpu().numpy())
            all_labels.append(y.cpu().numpy())
    probs  = np.concatenate(all_probs)
    labels = np.concatenate(all_labels)
    preds  = (probs >= 0.5).astype(int)
    return {
        "auroc": float(roc_auc_score(labels, probs)),
        "f1":    float(f1_score(labels, preds, zero_division=0)),
        "report": classification_report(labels, preds, output_dict=True),
    }


def evaluate_attacked(model, attack, loader, device, epsilon):
    all_probs_clean, all_probs_adv, all_labels = [], [], []

    for x, y, _ in tqdm(loader, desc=f"Attack ε={epsilon:.4f}", leave=False):
        x, y = x.to(device), y.to(device)
        x_t = x.permute(0, 2, 1)   # (B, T, D)

        # Adversarial examples
        x_adv = attack.perturb(x_t, y)

        with torch.no_grad():
            p_clean, _ = model.predict(x_t)
            p_adv,   _ = model.predict(x_adv)

        all_probs_clean.append(p_clean[:, 1].cpu().numpy())
        all_probs_adv.append(p_adv[:, 1].cpu().numpy())
        all_labels.append(y.cpu().numpy())

    labels = np.concatenate(all_labels)
    p_c    = np.concatenate(all_probs_clean)
    p_a    = np.concatenate(all_probs_adv)

    # Attack Success Rate: fraction of originally-detected faults now misclassified
    fault_idx = labels == 1
    asr = float(((p_c[fault_idx] >= 0.5) & (p_a[fault_idx] < 0.5)).mean()) \
          if fault_idx.sum() > 0 else 0.0

    return {
        "auroc_clean":    float(roc_auc_score(labels, p_c)),
        "auroc_attacked": float(roc_auc_score(labels, p_a)),
        "f1_clean":       float(f1_score(labels, (p_c>=0.5).astype(int), zero_division=0)),
        "f1_attacked":    float(f1_score(labels, (p_a>=0.5).astype(int), zero_division=0)),
        "asr":            asr,
        "robustness_drop_auroc": float(roc_auc_score(labels, p_c) - roc_auc_score(labels, p_a)),
    }


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluating on {device}")

    model = load_model(args.checkpoint, device)

    test_data = torch.load(args.data)
    from torch.utils.data import DataLoader, TensorDataset
    dataset = TensorDataset(test_data["windows"], test_data["labels"], test_data["modes"])
    loader  = DataLoader(dataset, batch_size=64, shuffle=False)

    results = {}

    # ── Clean evaluation ──────────────────────────────────────────────────────
    print("Evaluating clean performance...")
    results["clean"] = evaluate_clean(model, loader, device)
    print(f"  Clean AUROC: {results['clean']['auroc']:.4f}  |  F1: {results['clean']['f1']:.4f}")

    # ── Adversarial evaluation ────────────────────────────────────────────────
    attack_registry = {
        "fgsm": lambda eps: FGSMAttack(model, epsilon=eps),
        "pgd":  lambda eps: PGDAttack(model, epsilon=eps, alpha=eps/4, steps=20),
    }

    for attack_name in args.attacks:
        if attack_name not in attack_registry:
            print(f"Warning: attack '{attack_name}' not implemented yet, skipping.")
            continue

        results[attack_name] = {}
        for eps in args.epsilons:
            attack = attack_registry[attack_name](eps)
            print(f"Running {attack_name.upper()} attack (ε={eps:.5f})...")
            res = evaluate_attacked(model, attack, loader, device, eps)
            results[attack_name][str(eps)] = res
            print(
                f"  Attacked AUROC: {res['auroc_attacked']:.4f}  |"
                f"  F1: {res['f1_attacked']:.4f}  |  ASR: {res['asr']:.2%}  |"
                f"  Drop: {res['robustness_drop_auroc']:.4f}"
            )

    # ── Save results ──────────────────────────────────────────────────────────
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved → {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data",       required=True)
    parser.add_argument("--attacks",    nargs="+", default=["fgsm", "pgd"])
    parser.add_argument("--epsilons",   nargs="+", type=float, default=[0.01569, 0.03137])
    parser.add_argument("--output",     default="results/metrics/robustness.json")
    main(parser.parse_args())
