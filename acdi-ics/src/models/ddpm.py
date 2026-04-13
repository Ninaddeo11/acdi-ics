"""
src/models/ddpm.py
------------------
Conditional Denoising Diffusion Probabilistic Model (DDPM) for ICS failure synthesis.
Implements the ACDI-ICS backbone: Equations (1)-(4) from the paper.

References:
  Ho et al., "Denoising Diffusion Probabilistic Models", NeurIPS 2020
  Ho & Salimans, "Classifier-Free Diffusion Guidance", NeurIPS Workshop 2022
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


# ─── Sinusoidal Timestep Embedding ───────────────────────────────────────────

class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000) * torch.arange(half, device=t.device) / (half - 1)
        )
        emb = t[:, None] * freqs[None, :]
        return torch.cat([emb.sin(), emb.cos()], dim=-1)


# ─── Residual 1-D Conv Block ─────────────────────────────────────────────────

class ResBlock1D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, time_emb_dim: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_ch)
        self.conv1 = nn.Conv1d(in_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, 3, padding=1)
        self.time_proj = nn.Linear(time_emb_dim, out_ch * 2)
        self.dropout = nn.Dropout(dropout)
        self.skip = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.time_proj(F.silu(t_emb)).chunk(2, dim=-1)
        h = h * (1 + scale[..., None]) + shift[..., None]
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return h + self.skip(x)


# ─── Attention Block ─────────────────────────────────────────────────────────

class AttnBlock1D(nn.Module):
    def __init__(self, channels: int, heads: int = 4):
        super().__init__()
        self.norm = nn.GroupNorm(8, channels)
        self.attn = nn.MultiheadAttention(channels, heads, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, L = x.shape
        h = self.norm(x).permute(0, 2, 1)   # (B, L, C)
        h, _ = self.attn(h, h, h)
        return x + h.permute(0, 2, 1)


# ─── Conditional U-Net (1-D) ─────────────────────────────────────────────────

class UNet1D(nn.Module):
    """
    1-D U-Net noise predictor.
    Conditions on time embedding + context vector c = [mode, failure_type, physics].
    """

    def __init__(
        self,
        in_channels: int = 51,
        model_channels: int = 128,
        channel_mult: tuple = (1, 2, 4, 4),
        num_res_blocks: int = 2,
        attn_resolutions: tuple = (16, 8),
        dropout: float = 0.1,
        condition_dim: int = 64,
    ):
        super().__init__()
        time_dim = model_channels * 4

        # Timestep MLP
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(model_channels),
            nn.Linear(model_channels, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )

        # Condition projection  c = [mode(K) | failure(F) | physics(P)]
        self.cond_proj = nn.Linear(condition_dim, time_dim)

        channels = [model_channels * m for m in channel_mult]
        self.input_proj = nn.Conv1d(in_channels, channels[0], 1)

        # Encoder
        self.down_blocks = nn.ModuleList()
        self.down_samples = nn.ModuleList()
        ch = channels[0]
        for i, out_ch in enumerate(channels):
            blocks = nn.ModuleList()
            for _ in range(num_res_blocks):
                blocks.append(ResBlock1D(ch, out_ch, time_dim, dropout))
                if out_ch // model_channels in attn_resolutions:
                    blocks.append(AttnBlock1D(out_ch))
                ch = out_ch
            self.down_blocks.append(blocks)
            self.down_samples.append(
                nn.Conv1d(ch, ch, 3, stride=2, padding=1)
                if i < len(channels) - 1 else nn.Identity()
            )

        # Bottleneck
        self.mid_block1 = ResBlock1D(ch, ch, time_dim, dropout)
        self.mid_attn = AttnBlock1D(ch)
        self.mid_block2 = ResBlock1D(ch, ch, time_dim, dropout)

        # Decoder
        self.up_blocks = nn.ModuleList()
        self.up_samples = nn.ModuleList()
        for i, out_ch in enumerate(reversed(channels)):
            blocks = nn.ModuleList()
            skip_ch = channels[-(i + 1)]
            for _ in range(num_res_blocks + 1):
                blocks.append(ResBlock1D(ch + skip_ch, out_ch, time_dim, dropout))
                if out_ch // model_channels in attn_resolutions:
                    blocks.append(AttnBlock1D(out_ch))
                ch = out_ch
                skip_ch = 0
            self.up_blocks.append(blocks)
            self.up_samples.append(
                nn.ConvTranspose1d(ch, ch, 4, stride=2, padding=1)
                if i < len(channels) - 1 else nn.Identity()
            )

        self.out_norm = nn.GroupNorm(8, ch)
        self.out_conv = nn.Conv1d(ch, in_channels, 1)

    def forward(
        self,
        x: torch.Tensor,      # (B, D, T)
        t: torch.Tensor,      # (B,)
        c: torch.Tensor,      # (B, condition_dim)
    ) -> torch.Tensor:
        t_emb = self.time_mlp(t) + self.cond_proj(c)
        h = self.input_proj(x)

        skips = []
        for blocks, downsample in zip(self.down_blocks, self.down_samples):
            for block in blocks:
                h = block(h, t_emb) if isinstance(block, ResBlock1D) else block(h)
            skips.append(h)
            h = downsample(h)

        h = self.mid_block1(h, t_emb)
        h = self.mid_attn(h)
        h = self.mid_block2(h, t_emb)

        for blocks, upsample, skip in zip(self.up_blocks, self.up_samples, reversed(skips)):
            h = upsample(h)
            # Pad if needed due to odd lengths
            if h.shape[-1] != skip.shape[-1]:
                h = F.pad(h, (0, skip.shape[-1] - h.shape[-1]))
            for block in blocks:
                if isinstance(block, ResBlock1D):
                    h = torch.cat([h, skip], dim=1) if skip is not None else h
                    h = block(h, t_emb)
                    skip = None
                else:
                    h = block(h)

        return self.out_conv(F.silu(self.out_norm(h)))


# ─── ACDI-ICS Conditional DDPM ───────────────────────────────────────────────

class ConditionalDDPM(nn.Module):
    """
    ACDI-ICS Conditional DDPM with adversarial guidance.

    Args:
        model       : UNet1D noise predictor
        T           : number of diffusion timesteps
        beta_start  : starting noise variance
        beta_end    : ending noise variance
        schedule    : 'linear' | 'cosine'
    """

    def __init__(
        self,
        model: UNet1D,
        T: int = 1000,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        schedule: str = "cosine",
    ):
        super().__init__()
        self.model = model
        self.T = T

        # Noise schedule
        if schedule == "cosine":
            betas = self._cosine_schedule(T)
        else:
            betas = torch.linspace(beta_start, beta_end, T)

        alphas = 1.0 - betas
        alpha_bar = torch.cumprod(alphas, dim=0)

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_bar", alpha_bar)
        self.register_buffer("sqrt_alpha_bar", alpha_bar.sqrt())
        self.register_buffer("sqrt_one_minus_alpha_bar", (1 - alpha_bar).sqrt())

    @staticmethod
    def _cosine_schedule(T: int) -> torch.Tensor:
        s = 0.008
        steps = torch.arange(T + 1) / T
        f = torch.cos((steps + s) / (1 + s) * math.pi / 2) ** 2
        f = f / f[0]
        betas = 1 - f[1:] / f[:-1]
        return betas.clamp(0.0001, 0.9999)

    def q_sample(
        self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor = None
    ) -> torch.Tensor:
        """Forward diffusion: Equation (1) — sample x_t from x_0."""
        if noise is None:
            noise = torch.randn_like(x0)
        sqrt_ab = self.sqrt_alpha_bar[t][:, None, None]
        sqrt_1mab = self.sqrt_one_minus_alpha_bar[t][:, None, None]
        return sqrt_ab * x0 + sqrt_1mab * noise, noise

    def loss(
        self, x0: torch.Tensor, c: torch.Tensor
    ) -> torch.Tensor:
        """Variational lower bound loss: Equation (3)."""
        B = x0.shape[0]
        t = torch.randint(0, self.T, (B,), device=x0.device)
        xt, noise = self.q_sample(x0, t)
        pred_noise = self.model(xt, t.float(), c)
        return F.mse_loss(pred_noise, noise)

    @torch.no_grad()
    def p_sample(
        self,
        xt: torch.Tensor,
        t: int,
        c: torch.Tensor,
        guidance_scale: float = 1.0,
        adv_grad: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        One reverse diffusion step with optional adversarial guidance.
        Implements Equation (4) — guided noise prediction.
        """
        t_batch = torch.full((xt.shape[0],), t, device=xt.device, dtype=torch.float32)
        eps = self.model(xt, t_batch, c)

        if adv_grad is not None:
            eps = eps + guidance_scale * adv_grad

        alpha_t = self.alphas[t]
        alpha_bar_t = self.alpha_bar[t]
        beta_t = self.betas[t]

        # Mean (reverse step)
        coef1 = 1.0 / alpha_t.sqrt()
        coef2 = beta_t / (1 - alpha_bar_t).sqrt()
        mean = coef1 * (xt - coef2 * eps)

        if t == 0:
            return mean
        noise = torch.randn_like(xt)
        return mean + beta_t.sqrt() * noise

    @torch.no_grad()
    def sample(
        self,
        shape: tuple,
        c: torch.Tensor,
        guidance_scale: float = 3.0,
        pdm_model=None,
        target_label: int = 0,
        physics_projector=None,
        device: str = "cpu",
    ) -> torch.Tensor:
        """
        Full reverse diffusion sampling with adversarial guidance & physics projection.

        Args:
            shape            : (B, D, T) output shape
            c                : conditioning vector (B, condition_dim)
            guidance_scale   : adversarial guidance strength s
            pdm_model        : downstream PdM model for adversarial loss (optional)
            target_label     : label to evade (0=healthy)
            physics_projector: ICSConstraintProjector instance (optional)
        """
        xt = torch.randn(shape, device=device)

        for t in reversed(range(self.T)):
            adv_grad = None
            if pdm_model is not None:
                adv_grad = self._compute_adv_guidance(
                    xt, t, c, pdm_model, target_label
                )
            xt = self.p_sample(xt, t, c, guidance_scale, adv_grad)
            if physics_projector is not None:
                xt = physics_projector.project(xt)

        return xt

    def _compute_adv_guidance(
        self,
        xt: torch.Tensor,
        t: int,
        c: torch.Tensor,
        pdm_model: nn.Module,
        target_label: int,
    ) -> torch.Tensor:
        """
        Compute adversarial gradient for reverse-diffusion guidance (Eq. 4).
        Estimates x_0 from current x_t, then backpropagates through PdM loss.
        """
        xt_detach = xt.detach().requires_grad_(True)
        t_batch = torch.full((xt.shape[0],), t, device=xt.device, dtype=torch.float32)

        with torch.enable_grad():
            eps_pred = self.model(xt_detach, t_batch, c)
            # Estimate clean signal x_0_hat
            sqrt_ab = self.sqrt_alpha_bar[t]
            sqrt_1mab = self.sqrt_one_minus_alpha_bar[t]
            x0_hat = (xt_detach - sqrt_1mab * eps_pred) / sqrt_ab

            # PdM adversarial loss (cross-entropy to evade fault detection)
            logits = pdm_model(x0_hat.permute(0, 2, 1))
            labels = torch.full(
                (xt.shape[0],), target_label,
                dtype=torch.long, device=xt.device
            )
            adv_loss = F.cross_entropy(logits, labels)
            adv_loss.backward()

        return xt_detach.grad.detach()
