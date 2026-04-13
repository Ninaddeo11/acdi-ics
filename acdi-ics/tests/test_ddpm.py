"""
tests/test_ddpm.py
------------------
Unit tests for the ACDI-ICS DDPM backbone.
"""

import pytest
import torch
from src.models.ddpm import ConditionalDDPM, UNet1D, SinusoidalPosEmb


BATCH      = 4
N_SENSORS  = 8    # small for fast tests
T_WINDOW   = 32
COND_DIM   = 16
DIFF_STEPS = 10


@pytest.fixture
def small_ddpm():
    unet = UNet1D(
        in_channels=N_SENSORS,
        model_channels=16,
        channel_mult=(1, 2),
        num_res_blocks=1,
        attn_resolutions=(4,),
        dropout=0.0,
        condition_dim=COND_DIM,
    )
    return ConditionalDDPM(unet, T=DIFF_STEPS, schedule="linear")


def test_sinusoidal_emb():
    emb = SinusoidalPosEmb(32)
    t   = torch.arange(4).float()
    out = emb(t)
    assert out.shape == (4, 32)
    assert not torch.isnan(out).any()


def test_unet_forward(small_ddpm):
    x = torch.randn(BATCH, N_SENSORS, T_WINDOW)
    t = torch.zeros(BATCH)
    c = torch.randn(BATCH, COND_DIM)
    out = small_ddpm.model(x, t, c)
    assert out.shape == x.shape, f"Expected {x.shape}, got {out.shape}"


def test_q_sample(small_ddpm):
    x0 = torch.randn(BATCH, N_SENSORS, T_WINDOW)
    t  = torch.randint(0, DIFF_STEPS, (BATCH,))
    xt, noise = small_ddpm.q_sample(x0, t)
    assert xt.shape == x0.shape
    assert noise.shape == x0.shape


def test_loss(small_ddpm):
    x0 = torch.randn(BATCH, N_SENSORS, T_WINDOW)
    c  = torch.randn(BATCH, COND_DIM)
    loss = small_ddpm.loss(x0, c)
    assert loss.item() > 0
    assert not torch.isnan(loss)


def test_sample_shape(small_ddpm):
    shape = (2, N_SENSORS, T_WINDOW)
    c     = torch.randn(2, COND_DIM)
    sample = small_ddpm.sample(shape, c, guidance_scale=1.0)
    assert sample.shape == shape


def test_cosine_schedule():
    ddpm = ConditionalDDPM(
        UNet1D(N_SENSORS, 16, (1,), 1, (), 0.0, COND_DIM),
        T=100, schedule="cosine"
    )
    assert (ddpm.betas > 0).all()
    assert (ddpm.betas < 1).all()
    # alpha_bar should be monotonically decreasing
    assert (ddpm.alpha_bar[:-1] >= ddpm.alpha_bar[1:]).all()
