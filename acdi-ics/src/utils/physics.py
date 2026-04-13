"""
src/utils/physics.py
--------------------
ICS physics constraint projection for ACDI-ICS.
Implements the Lagrangian projection: x_t ← Π_C(x_t), C = {x : g(x) ≤ 0}
Constraints:
  1. Per-channel sensor range bounds
  2. Rate-of-change limits per timestep
  3. Inter-sensor correlation (A·x ≈ 0, soft via penalty)
"""

import torch
import torch.nn as nn
import numpy as np
import yaml
from typing import Optional


class ICSConstraintProjector:
    """
    Projects a batch of sensor windows onto the ICS admissible set C.

    Args:
        sensor_ranges  : dict mapping sensor_index -> (min, max)
        max_rate       : max allowed change per normalised timestep
        physics_matrix : optional (M, D) matrix A for inter-sensor constraints
        lambda_ics     : Lagrangian multiplier for physics penalty
    """

    def __init__(
        self,
        sensor_ranges: dict,
        max_rate: float = 0.05,
        physics_matrix: Optional[torch.Tensor] = None,
        lambda_ics: float = 1.0,
        n_sensors: int = 51,
    ):
        self.max_rate = max_rate
        self.physics_matrix = physics_matrix
        self.lambda_ics = lambda_ics

        lo = torch.full((n_sensors,), -1.0)
        hi = torch.full((n_sensors,), 1.0)
        for idx, (mn, mx) in sensor_ranges.items():
            lo[idx] = mn
            hi[idx] = mx
        self.register_bounds(lo, hi)

    def register_bounds(self, lo: torch.Tensor, hi: torch.Tensor):
        self.lo = lo
        self.hi = hi

    @classmethod
    def from_yaml(cls, path: str, n_sensors: int = 51) -> "ICSConstraintProjector":
        with open(path) as f:
            cfg = yaml.safe_load(f)
        ranges = {int(k): tuple(v) for k, v in cfg["sensor_ranges"].items()}
        return cls(
            sensor_ranges=ranges,
            max_rate=cfg.get("max_rate_of_change", 0.05),
            n_sensors=n_sensors,
        )

    def project(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (B, D, T)  — channels first (DDPM convention)
        Returns projected tensor on same device.
        """
        device = x.device
        lo = self.lo.to(device)[None, :, None]   # (1, D, 1)
        hi = self.hi.to(device)[None, :, None]

        # 1. Sensor range clamp
        x = x.clamp(lo, hi)

        # 2. Rate-of-change smoothing
        diff = x[:, :, 1:] - x[:, :, :-1]
        diff = diff.clamp(-self.max_rate, self.max_rate)
        x_smooth = torch.cat([x[:, :, :1], x[:, :, :1] + diff.cumsum(dim=-1)], dim=-1)
        x_smooth = x_smooth.clamp(lo, hi)

        return x_smooth

    def physics_penalty(self, x: torch.Tensor) -> torch.Tensor:
        """
        Soft inter-sensor constraint penalty: λ * ||A·x||^2  (averaged over B, T)
        x : (B, D, T)
        """
        if self.physics_matrix is None:
            return torch.tensor(0.0, device=x.device)
        A = self.physics_matrix.to(x.device)   # (M, D)
        violation = torch.einsum("md,bdt->bmt", A, x)
        return self.lambda_ics * (violation ** 2).mean()
