"""Tests for the from-scratch tiny latent-diffusion + LoRA smoke pieces.

These run on CPU with only torch - no diffusers, no SD checkpoint, no network.
They mirror what the real SD LoRA pipeline does, in miniature.
"""
import torch

from src.tiny_ldm import (
    DDPMSchedule,
    LoRAConv2d,
    LoRALinear,
    TinyUNet,
    base_param_snapshot,
    lora_state_dict,
    wrap_unet_with_lora,
)


def test_schedule_alpha_bar_is_decreasing():
    sched = DDPMSchedule(num_train_timesteps=1000)
    ac = sched.alphas_cumprod
    assert ac.shape == (1000,)
    # alpha_bar starts near 1 and decreases monotonically toward 0
    assert ac[0] > 0.99
    assert ac[-1] < ac[0]
    assert torch.all(ac[1:] <= ac[:-1] + 1e-8)


def test_add_noise_endpoints():
    sched = DDPMSchedule(num_train_timesteps=1000)
    x0 = torch.randn(2, 4, 8, 8)
    noise = torch.randn_like(x0)
    # at t=0 the noisy latent is essentially x0 (only ~0.01-scale noise added)
    t0 = torch.zeros(2, dtype=torch.long)
    near_x0 = sched.add_noise(x0, noise, t0)
    assert (near_x0 - x0).abs().mean() < 0.02
    # at the last timestep it is dominated by noise, far from x0
    tT = torch.full((2,), 999, dtype=torch.long)
    far = sched.add_noise(x0, noise, tT)
    assert (far - x0).abs().mean() > (near_x0 - x0).abs().mean()


def test_tiny_unet_shape_preserved():
    unet = TinyUNet(in_ch=4, base=16)
    x = torch.randn(3, 4, 8, 8)
    t = torch.randint(0, 1000, (3,))
    out = unet(x, t)
    assert out.shape == x.shape


def test_lora_conv_starts_as_identity():
    base = torch.nn.Conv2d(4, 8, 3, padding=1)
    wrapped = LoRAConv2d(base, rank=4)
    x = torch.randn(2, 4, 8, 8)
    # B (up) is zero-init -> wrapped output equals the base output initially
    assert torch.allclose(wrapped(x), base(x), atol=1e-6)


def test_lora_linear_starts_as_identity():
    base = torch.nn.Linear(6, 5)
    wrapped = LoRALinear(base, rank=2)
    x = torch.randn(4, 6)
    assert torch.allclose(wrapped(x), base(x), atol=1e-6)


def test_wrap_freezes_base_and_only_lora_trains():
    unet = TinyUNet(in_ch=4, base=16)
    n_lora = wrap_unet_with_lora(unet, rank=4, alpha=8)
    trainable = [n for n, p in unet.named_parameters() if p.requires_grad]
    assert trainable, "expected some trainable params"
    # every trainable param is a LoRA factor
    assert all("lora_" in n for n in trainable)
    assert n_lora == sum(p.numel() for p in unet.parameters() if p.requires_grad)


def test_train_step_updates_only_lora():
    torch.manual_seed(0)
    sched = DDPMSchedule(num_train_timesteps=1000)
    latents = torch.randn(4, 4, 8, 8)
    unet = TinyUNet(in_ch=4, base=16)
    wrap_unet_with_lora(unet, rank=4, alpha=8)

    base_before = base_param_snapshot(unet)
    lora_before = lora_state_dict(unet)

    opt = torch.optim.Adam((p for p in unet.parameters() if p.requires_grad), lr=1e-2)
    losses = []
    for _ in range(20):
        t = torch.randint(0, sched.num_train_timesteps, (4,))
        noise = torch.randn_like(latents)
        noisy = sched.add_noise(latents, noise, t)
        loss = torch.nn.functional.mse_loss(unet(noisy, t), noise)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())

    assert losses[-1] < losses[0], "loss should decrease"

    base_after = base_param_snapshot(unet)
    for n in base_before:
        assert torch.equal(base_before[n], base_after[n]), f"base moved: {n}"

    lora_after = lora_state_dict(unet)
    moved = [k for k in lora_before if not torch.equal(lora_before[k], lora_after[k])]
    assert moved, "LoRA params should have moved"


def test_ddim_sampling_shape():
    torch.manual_seed(0)
    sched = DDPMSchedule(num_train_timesteps=1000)
    unet = TinyUNet(in_ch=4, base=16)
    wrap_unet_with_lora(unet, rank=4)
    unet.eval()
    steps = [999, 666, 333, 0]
    x = torch.randn(2, 4, 8, 8)
    for t, t_prev in zip(steps, steps[1:] + [-1]):
        x = sched.ddim_step(unet, x, t, t_prev)
    assert x.shape == (2, 4, 8, 8)
    assert torch.isfinite(x).all()
