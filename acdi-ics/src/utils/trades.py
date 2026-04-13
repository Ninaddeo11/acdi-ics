"""
src/utils/trades.py
-------------------
TRADES (TRadeoff-inspired Adversarial DEfense via Surrogate-loss minimization)
robust training objective: Equation (8) from the paper.

  min_θ E[ α·L_nat + (1-α)·max_{||δ||_p ≤ ε} L_adv ]

Reference:
  Zhang et al., "Theoretically Principled Trade-off between Robustness
  and Accuracy", ICML 2019
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Optimizer


def trades_loss(
    model: nn.Module,
    x_nat: torch.Tensor,
    y: torch.Tensor,
    optimizer: Optimizer,
    epsilon: float = 0.03137,
    alpha: float = 0.00784,
    steps: int = 10,
    norm: str = "linf",
    beta: float = 6.0,
    distance: str = "kl",
) -> torch.Tensor:
    """
    Compute the TRADES loss for a batch.

    Args:
        model     : PdM classifier
        x_nat     : (B, T, D) natural examples
        y         : (B,) labels
        optimizer : model optimiser (zeroed before call)
        epsilon   : perturbation budget
        alpha     : inner-loop step size
        steps     : inner maximisation steps
        norm      : 'linf' | 'l2'
        beta      : robustness–accuracy trade-off (1/α in paper notation)
        distance  : 'kl' | 'ce' for inner loss

    Returns:
        loss : scalar TRADES loss
    """
    model.eval()

    # ── Inner maximisation: find worst-case δ ────────────────────────────────
    x_adv = x_nat.detach().clone()
    x_adv += torch.empty_like(x_adv).uniform_(-epsilon, epsilon)
    x_adv = x_adv.clamp(0.0, 1.0)   # adjust if not normalised

    with torch.no_grad():
        logits_nat, _ = model(x_nat)
        p_nat = F.softmax(logits_nat, dim=1).detach()

    for _ in range(steps):
        x_adv.requires_grad_(True)
        logits_adv, _ = model(x_adv)

        if distance == "kl":
            loss_inner = F.kl_div(
                F.log_softmax(logits_adv, dim=1),
                p_nat,
                reduction="batchmean",
            )
        else:
            loss_inner = F.cross_entropy(logits_adv, y)

        loss_inner.backward()
        grad = x_adv.grad.detach()

        with torch.no_grad():
            if norm == "linf":
                x_adv = x_adv + alpha * grad.sign()
                delta = (x_adv - x_nat).clamp(-epsilon, epsilon)
                x_adv = (x_nat + delta).clamp(0.0, 1.0)
            elif norm == "l2":
                g_norm = grad.norm(p=2, dim=(1, 2), keepdim=True).clamp(min=1e-8)
                x_adv = x_adv + alpha * grad / g_norm
                delta = x_adv - x_nat
                d_norm = delta.norm(p=2, dim=(1, 2), keepdim=True).clamp(min=1e-8)
                scale = (epsilon / d_norm).clamp(max=1.0)
                x_adv = (x_nat + delta * scale).clamp(0.0, 1.0)

    x_adv = x_adv.detach()

    # ── Outer minimisation ────────────────────────────────────────────────────
    model.train()
    optimizer.zero_grad()

    logits_nat, rul_nat = model(x_nat)
    logits_adv, _ = model(x_adv)

    loss_nat = F.cross_entropy(logits_nat, y)

    if distance == "kl":
        loss_rob = F.kl_div(
            F.log_softmax(logits_adv, dim=1),
            F.softmax(logits_nat, dim=1).detach(),
            reduction="batchmean",
        )
    else:
        loss_rob = F.cross_entropy(logits_adv, y)

    loss = loss_nat + beta * loss_rob
    return loss
