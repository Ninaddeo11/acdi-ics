"""
tests/test_attacks.py + tests/test_physics.py (combined)
"""

import pytest
import torch
from src.attacks.pgd import PGDAttack, FGSMAttack
from src.models.lstm_pdm import LSTMPdM
from src.utils.physics import ICSConstraintProjector


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def small_pdm():
    return LSTMPdM(input_dim=8, hidden_dim=32, num_layers=1, n_classes=2, dropout=0.0)


@pytest.fixture
def simple_projector():
    ranges = {i: (-1.0, 1.0) for i in range(8)}
    return ICSConstraintProjector(sensor_ranges=ranges, max_rate=0.1, n_sensors=8)


# ── PGD Attack ────────────────────────────────────────────────────────────────

class TestPGDAttack:
    def test_output_shape(self, small_pdm):
        attack = PGDAttack(small_pdm, epsilon=0.03, alpha=0.01, steps=3)
        x = torch.randn(4, 32, 8)    # (B, T, D)
        y = torch.zeros(4, dtype=torch.long)
        x_adv = attack.perturb(x, y)
        assert x_adv.shape == x.shape

    def test_epsilon_constraint(self, small_pdm):
        eps = 0.05
        attack = PGDAttack(small_pdm, epsilon=eps, alpha=0.01, steps=5, norm="linf")
        x = torch.randn(2, 16, 8)
        y = torch.zeros(2, dtype=torch.long)
        x_adv = attack.perturb(x, y)
        delta = (x_adv - x).abs().max().item()
        assert delta <= eps + 1e-4, f"δ={delta:.5f} exceeds ε={eps}"

    def test_no_nan(self, small_pdm):
        attack = PGDAttack(small_pdm, epsilon=0.03, alpha=0.01, steps=3)
        x = torch.randn(2, 16, 8)
        y = torch.zeros(2, dtype=torch.long)
        x_adv = attack.perturb(x, y)
        assert not torch.isnan(x_adv).any()

    def test_l2_norm(self, small_pdm):
        eps = 0.5
        attack = PGDAttack(small_pdm, epsilon=eps, alpha=0.1, steps=5, norm="l2")
        x = torch.randn(2, 16, 8)
        y = torch.zeros(2, dtype=torch.long)
        x_adv = attack.perturb(x, y)
        delta = (x_adv - x).view(2, -1).norm(p=2, dim=1).max().item()
        assert delta <= eps + 1e-3


class TestFGSMAttack:
    def test_single_step(self, small_pdm):
        attack = FGSMAttack(small_pdm, epsilon=0.03)
        x = torch.randn(2, 16, 8)
        y = torch.zeros(2, dtype=torch.long)
        x_adv = attack.perturb(x, y)
        assert x_adv.shape == x.shape


# ── LSTMPdM ───────────────────────────────────────────────────────────────────

class TestLSTMPdM:
    def test_forward_shapes(self, small_pdm):
        x = torch.randn(4, 32, 8)   # (B, T, D)
        logits, rul = small_pdm(x)
        assert logits.shape == (4, 2)
        assert rul.shape    == (4, 1)

    def test_predict(self, small_pdm):
        x = torch.randn(2, 16, 8)
        probs, rul = small_pdm.predict(x)
        assert probs.shape == (2, 2)
        assert (probs >= 0).all() and (probs <= 1).all()
        assert abs(probs.sum(dim=1).mean().item() - 1.0) < 1e-5


# ── Physics Projector ─────────────────────────────────────────────────────────

class TestICSConstraintProjector:
    def test_range_projection(self, simple_projector):
        x = torch.randn(2, 8, 64) * 5.0    # values well outside [-1, 1]
        x_proj = simple_projector.project(x)
        assert x_proj.abs().max().item() <= 1.0 + 1e-5

    def test_rate_of_change(self, simple_projector):
        x = torch.randn(2, 8, 64)
        x_proj = simple_projector.project(x)
        diff = (x_proj[:, :, 1:] - x_proj[:, :, :-1]).abs().max().item()
        assert diff <= simple_projector.max_rate + 1e-5

    def test_no_nan(self, simple_projector):
        x = torch.randn(2, 8, 32)
        x_proj = simple_projector.project(x)
        assert not torch.isnan(x_proj).any()
