"""
src/attacks/pgd.py
------------------
Projected Gradient Descent (PGD) adversarial attack.
Implements the threat model from Equation (1) of the paper:
  ||δ||_p ≤ ε,  ||∇_t δ|| ≤ τ,  A·X' ∈ B

References:
  Madry et al., "Towards Deep Learning Models Resistant to Adversarial Attacks", ICLR 2018
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class PGDAttack:
    """
    PGD attack with ICS physics constraints.

    Args:
        model       : target PdM model (LSTMPdM or similar)
        epsilon     : Lp-ball radius (e.g. 8/255)
        alpha       : step size (e.g. 2/255)
        steps       : number of PGD iterations
        norm        : 'linf' | 'l2'
        smooth_tau  : max allowed per-timestep change in δ
        targeted    : if True, minimise loss (targeted attack)
    """

    def __init__(
        self,
        model: nn.Module,
        epsilon: float = 0.03137,
        alpha: float = 0.00784,
        steps: int = 20,
        norm: str = "linf",
        smooth_tau: float = 0.02,
        targeted: bool = False,
    ):
        self.model = model
        self.epsilon = epsilon
        self.alpha = alpha
        self.steps = steps
        self.norm = norm
        self.smooth_tau = smooth_tau
        self.targeted = targeted

    def perturb(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        sensor_min: Optional[torch.Tensor] = None,
        sensor_max: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Generate adversarial examples for input batch x.

        Args:
            x          : (B, T, D) clean sensor windows
            y          : (B,) fault labels
            sensor_min : (D,) per-channel lower bounds (physics)
            sensor_max : (D,) per-channel upper bounds (physics)

        Returns:
            x_adv : (B, T, D) adversarial sensor windows
        """
        self.model.eval()
        x_adv = x.clone().detach()

        # Random initialisation within ε-ball
        x_adv = x_adv + torch.empty_like(x_adv).uniform_(-self.epsilon, self.epsilon)
        x_adv = self._project(x_adv, x, sensor_min, sensor_max)

        for _ in range(self.steps):
            x_adv.requires_grad_(True)
            logits, _ = self.model(x_adv)
            loss = F.cross_entropy(logits, y)

            if self.targeted:
                loss = -loss

            self.model.zero_grad()
            loss.backward()
            grad = x_adv.grad.detach()

            with torch.no_grad():
                if self.norm == "linf":
                    x_adv = x_adv + self.alpha * grad.sign()
                elif self.norm == "l2":
                    grad_norm = grad.norm(p=2, dim=(1, 2), keepdim=True).clamp(min=1e-8)
                    x_adv = x_adv + self.alpha * grad / grad_norm

                # Temporal smoothness constraint: ||Δ_t δ|| ≤ τ
                delta = x_adv - x
                delta_diff = torch.diff(delta, dim=1)
                excess = delta_diff.abs() - self.smooth_tau
                excess = excess.clamp(min=0.0)
                delta_diff_clipped = delta_diff - excess * delta_diff.sign()
                delta[:, 1:] = delta[:, :-1] + delta_diff_clipped
                x_adv = x + delta

                x_adv = self._project(x_adv, x, sensor_min, sensor_max)

        return x_adv.detach()

    def _project(
        self,
        x_adv: torch.Tensor,
        x_orig: torch.Tensor,
        sensor_min: Optional[torch.Tensor],
        sensor_max: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Project onto ε-ball ∩ ICS physics bounds."""
        delta = x_adv - x_orig

        if self.norm == "linf":
            delta = delta.clamp(-self.epsilon, self.epsilon)
        elif self.norm == "l2":
            norm = delta.norm(p=2, dim=(1, 2), keepdim=True).clamp(min=1e-8)
            scale = (self.epsilon / norm).clamp(max=1.0)
            delta = delta * scale

        x_adv = x_orig + delta

        # Physics bounds projection
        if sensor_min is not None and sensor_max is not None:
            x_adv = x_adv.clamp(
                sensor_min[None, None, :].to(x_adv.device),
                sensor_max[None, None, :].to(x_adv.device),
            )
        return x_adv


class FGSMAttack:
    """Single-step FGSM attack (fast approximation of PGD with steps=1)."""

    def __init__(self, model: nn.Module, epsilon: float = 0.03137):
        self.pgd = PGDAttack(model, epsilon=epsilon, alpha=epsilon, steps=1)

    def perturb(self, x, y, **kwargs):
        return self.pgd.perturb(x, y, **kwargs)
