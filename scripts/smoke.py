"""Offline CPU smoke for stable-diffusion-lora-finetune.

Proves the LoRA-fine-tuning mechanism end to end without diffusers, without
the Stable Diffusion checkpoint, without a GPU and without any download:

  1. build a tiny UNet + the real DDPM noise schedule on tiny synthetic latents
  2. freeze the base UNet, inject from-scratch LoRA adapters (low-rank A/B)
  3. train a handful of steps and check the denoising loss goes DOWN
  4. assert the LoRA factors are the ONLY params that moved (base stays frozen)
  5. run a few DDIM sampling steps and check the output latent shape

Run:
    python scripts/smoke.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.tiny_ldm import (  # noqa: E402
    DDPMSchedule,
    TinyUNet,
    base_param_snapshot,
    lora_state_dict,
    wrap_unet_with_lora,
)
from src.lora import count_params  # noqa: E402


def main() -> int:
    torch.manual_seed(0)
    device = "cpu"

    # ---- tiny synthetic "dataset" of latents -----------------------------
    # A small fixed set of 4-channel 8x8 latents standing in for VAE-encoded
    # images of a custom style. Structured (not pure noise) so there is a
    # signal for the denoiser to learn.
    n_latents, ch, hw = 8, 4, 8
    base_signal = torch.randn(n_latents, ch, hw, hw)
    latents = base_signal + 0.1 * torch.randn(n_latents, ch, hw, hw)

    schedule = DDPMSchedule(num_train_timesteps=1000)

    # ---- build + freeze base, inject LoRA --------------------------------
    unet = TinyUNet(in_ch=ch, base=16, t_dim=32)
    total_before, _ = count_params(unet)
    n_lora = wrap_unet_with_lora(unet, rank=4, alpha=8)
    total_after, trainable = count_params(unet)

    assert trainable == n_lora, "trainable count mismatch"
    frozen = total_after - trainable
    pct = 100.0 * trainable / total_after
    print(f"[params] base UNet params (pre-wrap): {total_before:,}")
    print(f"[params] frozen base: {frozen:,}  trainable LoRA: {trainable:,} "
          f"({pct:.2f}% of {total_after:,})")
    assert trainable < frozen, "LoRA should be a small fraction of the model"

    base_before = base_param_snapshot(unet)
    lora_before = lora_state_dict(unet)

    # ---- train only the LoRA factors on a denoising MSE loss -------------
    opt = torch.optim.Adam((p for p in unet.parameters() if p.requires_grad),
                           lr=5e-3)
    n_steps = 60
    losses = []
    unet.train()
    for step in range(n_steps):
        t = torch.randint(0, schedule.num_train_timesteps, (n_latents,))
        noise = torch.randn_like(latents)
        noisy = schedule.add_noise(latents, noise, t)
        pred = unet(noisy, t)
        loss = torch.nn.functional.mse_loss(pred, noise)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
        if step == 0 or (step + 1) % 15 == 0:
            print(f"[train] step {step + 1:3d}/{n_steps}  loss {loss.item():.4f}")

    first = sum(losses[:5]) / 5.0
    last = sum(losses[-5:]) / 5.0
    print(f"[train] mean loss first-5 {first:.4f} -> last-5 {last:.4f}")
    assert last < first, f"denoising loss did not decrease ({first} -> {last})"

    # ---- freeze check: base untouched, LoRA moved ------------------------
    base_after = base_param_snapshot(unet)
    moved_base = [n for n in base_before
                  if not torch.equal(base_before[n], base_after[n])]
    assert not moved_base, f"base params changed during training: {moved_base}"

    lora_after = lora_state_dict(unet)
    moved_lora = [k for k in lora_before
                  if not torch.equal(lora_before[k], lora_after[k])]
    print(f"[freeze] base params changed: {len(moved_base)} (want 0)  |  "
          f"LoRA tensors changed: {len(moved_lora)}/{len(lora_before)}")
    assert moved_lora, "no LoRA params updated - training did nothing"

    # ---- sample a latent back out ----------------------------------------
    unet.eval()
    steps = [999, 749, 499, 249, 0]
    x = torch.randn(2, ch, hw, hw)
    for t, t_prev in zip(steps, steps[1:] + [-1]):
        x = schedule.ddim_step(unet, x, t, t_prev)
    print(f"[sample] {len(steps)} DDIM steps -> latent {tuple(x.shape)}")
    assert x.shape == (2, ch, hw, hw), "sampled latent has wrong shape"
    assert torch.isfinite(x).all(), "sampled latent has non-finite values"

    print("\nSMOKE OK: base frozen, LoRA trained, loss down, latent sampled.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
