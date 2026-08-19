"""From-scratch tiny latent-diffusion + LoRA, for an offline CPU smoke.

The real headline of this repo is LoRA fine-tuning of Stable Diffusion 1.5
(see src/train.py, src/sample.py). That needs diffusers, the multi-GB SD
checkpoint and a GPU. None of that is required to prove the *mechanism*.

This module reimplements the moving parts in miniature, with nothing but
torch, so the whole thing runs on CPU in a second and downloads nothing:

  * DDPMSchedule - the real DDPM noise schedule (linear betas, alpha bars),
    q_sample (add_noise) and a DDIM sampling step.
  * TinyUNet     - a small conv UNet that predicts the noise epsilon from a
    noisy latent + a timestep embedding.
  * LoRAConv2d / LoRALinear - from-scratch low-rank adapters (A/B factors)
    that wrap a frozen base layer: out = base(x) + scaling * B(A(x)).
  * wrap_unet_with_lora - freeze the base UNet and inject LoRA into its conv
    and linear layers, so only the adapter factors train.

It mirrors the full pipeline one-to-one: freeze base, train only the low-rank
adapters on a denoising MSE loss, then sample latents back out.
"""
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------
# noise schedule (the real DDPM one, just small T for a fast smoke)
# --------------------------------------------------------------------------
class DDPMSchedule:
    """Standard DDPM linear-beta schedule.

    Identical math to diffusers' DDPMScheduler: betas linear in
    [beta_start, beta_end], alpha_bar = cumprod(1 - beta).
    """

    def __init__(self, num_train_timesteps: int = 1000,
                 beta_start: float = 1e-4, beta_end: float = 2e-2):
        self.num_train_timesteps = num_train_timesteps
        self.betas = torch.linspace(beta_start, beta_end, num_train_timesteps)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)

    def add_noise(self, x0: torch.Tensor, noise: torch.Tensor,
                  t: torch.Tensor) -> torch.Tensor:
        """q(x_t | x_0) = sqrt(a_bar) x0 + sqrt(1 - a_bar) noise."""
        ac = self.alphas_cumprod.to(x0.device)[t].view(-1, 1, 1, 1)
        return ac.sqrt() * x0 + (1.0 - ac).sqrt() * noise

    @torch.no_grad()
    def ddim_step(self, model, x_t: torch.Tensor, t: int, t_prev: int) -> torch.Tensor:
        """One deterministic DDIM update from timestep t to t_prev."""
        device = x_t.device
        ac_t = self.alphas_cumprod.to(device)[t]
        ac_prev = self.alphas_cumprod.to(device)[t_prev] if t_prev >= 0 \
            else torch.tensor(1.0, device=device)
        tb = torch.full((x_t.shape[0],), t, device=device, dtype=torch.long)
        eps = model(x_t, tb)
        x0 = (x_t - (1.0 - ac_t).sqrt() * eps) / ac_t.sqrt()
        return ac_prev.sqrt() * x0 + (1.0 - ac_prev).sqrt() * eps


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal timestep embedding (same idea as the SD UNet)."""
    half = dim // 2
    freqs = torch.exp(
        -torch.arange(half, dtype=torch.float32, device=t.device)
        * (torch.log(torch.tensor(10000.0)) / max(half - 1, 1))
    )
    args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


# --------------------------------------------------------------------------
# tiny UNet (epsilon predictor)
# --------------------------------------------------------------------------
class TinyUNet(nn.Module):
    """A minimal conv UNet: down 1x, bottleneck, up 1x, with a skip.

    Operates at a fixed tiny latent resolution and predicts noise. Time is
    injected as an additive per-channel bias in each block.
    """

    def __init__(self, in_ch: int = 4, base: int = 16, t_dim: int = 32):
        super().__init__()
        self.t_dim = t_dim
        self.t_mlp = nn.Sequential(nn.Linear(t_dim, base), nn.SiLU(),
                                   nn.Linear(base, base))
        self.in_conv = nn.Conv2d(in_ch, base, 3, padding=1)
        self.down = nn.Conv2d(base, base * 2, 3, stride=2, padding=1)  # H -> H/2
        self.mid = nn.Conv2d(base * 2, base * 2, 3, padding=1)
        self.up = nn.ConvTranspose2d(base * 2, base, 4, stride=2, padding=1)  # H/2 -> H
        self.out_conv = nn.Conv2d(base * 2, in_ch, 3, padding=1)  # takes concat skip
        self.t_to_down = nn.Linear(base, base * 2)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        temb = self.t_mlp(timestep_embedding(t, self.t_dim))       # (B, base)
        h = self.act(self.in_conv(x) + temb.unsqueeze(-1).unsqueeze(-1))
        skip = h
        d = self.act(self.down(h) + self.t_to_down(temb).unsqueeze(-1).unsqueeze(-1))
        m = self.act(self.mid(d))
        u = self.act(self.up(m))
        return self.out_conv(torch.cat([u, skip], dim=1))


# --------------------------------------------------------------------------
# from-scratch LoRA adapters
# --------------------------------------------------------------------------
class LoRAConv2d(nn.Module):
    """Wrap a frozen Conv2d with a low-rank A/B correction.

    out = base(x) + scaling * up(down(x)); B (up) is zero-init so the wrapped
    layer starts out identical to the base.
    """

    def __init__(self, base: nn.Conv2d, rank: int = 4, alpha: int = None):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        r = rank
        self.scaling = (alpha or rank) / rank
        transpose = isinstance(base, nn.ConvTranspose2d)
        if transpose:
            self.lora_down = nn.ConvTranspose2d(
                base.in_channels, r, base.kernel_size, stride=base.stride,
                padding=base.padding, bias=False)
            self.lora_up = nn.Conv2d(r, base.out_channels, 1, bias=False)
        else:
            self.lora_down = nn.Conv2d(
                base.in_channels, r, base.kernel_size, stride=base.stride,
                padding=base.padding, bias=False)
            self.lora_up = nn.Conv2d(r, base.out_channels, 1, bias=False)
        nn.init.normal_(self.lora_down.weight, std=1.0 / r)
        nn.init.zeros_(self.lora_up.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.scaling * self.lora_up(self.lora_down(x))


class LoRALinear(nn.Module):
    """Wrap a frozen Linear with a low-rank A/B correction."""

    def __init__(self, base: nn.Linear, rank: int = 4, alpha: int = None):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        r = rank
        self.scaling = (alpha or rank) / rank
        self.lora_down = nn.Linear(base.in_features, r, bias=False)
        self.lora_up = nn.Linear(r, base.out_features, bias=False)
        nn.init.normal_(self.lora_down.weight, std=1.0 / r)
        nn.init.zeros_(self.lora_up.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.scaling * self.lora_up(self.lora_down(x))


_TARGET_TYPES = (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)


def wrap_unet_with_lora(model: nn.Module, rank: int = 4, alpha: int = None) -> int:
    """Freeze all base params, replace target conv/linear layers with LoRA.

    Returns the number of trainable (LoRA) parameters.
    """
    for p in model.parameters():
        p.requires_grad_(False)

    for parent_name, parent in list(model.named_modules()):
        for child_name, child in list(parent.named_children()):
            if isinstance(child, nn.Linear):
                setattr(parent, child_name, LoRALinear(child, rank, alpha))
            elif isinstance(child, (nn.Conv2d, nn.ConvTranspose2d)):
                setattr(parent, child_name, LoRAConv2d(child, rank, alpha))

    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def lora_state_dict(model: nn.Module) -> dict:
    """Just the trainable (LoRA) tensors - the tiny adapter checkpoint."""
    return {k: v.detach().clone() for k, v in model.state_dict().items()
            if "lora_" in k}


def base_param_snapshot(model: nn.Module) -> dict:
    """Clone every frozen base parameter, keyed by name, for a freeze check."""
    return {n: p.detach().clone() for n, p in model.named_parameters()
            if not p.requires_grad}
