"""LoRA fine-tuning of Stable Diffusion 1.5.

Loosely follows the diffusers train_text_to_image_lora.py example but
trimmed down for our small custom set + peft 0.4 wrapping.

Usage:
    accelerate launch src/train.py --config configs/default.yaml
"""
import argparse
import math
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from accelerate import Accelerator
from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
from diffusers.optimization import get_scheduler
from torch.utils.data import DataLoader
from transformers import CLIPTextModel, CLIPTokenizer

from src.data import ImageCaptionDataset, collate_fn
from src.ema import EMA
from src.lora import wrap_unet_with_lora, save_lora, trainable_param_summary
from src.utils import ensure_dir, get_logger, load_config, set_seed


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    out_dir = Path(cfg["training"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    log = get_logger("train", log_file=str(out_dir / "train.log"))
    set_seed(cfg["training"]["seed"])

    accelerator = Accelerator(
        gradient_accumulation_steps=cfg["training"]["gradient_accumulation_steps"],
        mixed_precision=cfg["training"]["mixed_precision"],
    )

    base = cfg["model"]["base_model"]
    log.info("loading base components from %s", base)
    tokenizer = CLIPTokenizer.from_pretrained(base, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(base, subfolder="text_encoder")
    vae = AutoencoderKL.from_pretrained(base, subfolder="vae")
    unet = UNet2DConditionModel.from_pretrained(base, subfolder="unet")
    noise_scheduler = DDPMScheduler.from_pretrained(base, subfolder="scheduler")

    # freeze base model, only train LoRA params
    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    unet.requires_grad_(False)

    unet, n_trainable = wrap_unet_with_lora(
        unet,
        rank=cfg["lora"]["rank"],
        alpha=cfg["lora"]["alpha"],
        dropout=cfg["lora"]["dropout"],
        target_modules=cfg["lora"]["target_modules"],
    )
    log.info("LoRA wrapped UNet: %s", trainable_param_summary(unet))

    # build optimizer (8bit Adam if requested)
    trainable_params = [p for p in unet.parameters() if p.requires_grad]
    if cfg["training"]["use_8bit_adam"]:
        try:
            import bitsandbytes as bnb
            optimizer_cls = bnb.optim.AdamW8bit
            log.info("using 8bit AdamW")
        except ImportError:
            log.warning("bitsandbytes not available, falling back to fp32 AdamW")
            optimizer_cls = torch.optim.AdamW
    else:
        optimizer_cls = torch.optim.AdamW
    optimizer = optimizer_cls(trainable_params, lr=cfg["training"]["learning_rate"])

    # dataset + dataloader
    ds = ImageCaptionDataset(
        root=cfg["data"]["train_dir"],
        tokenizer=tokenizer,
        metadata_file=cfg["data"]["metadata_file"],
        resolution=cfg["data"]["resolution"],
        center_crop=cfg["data"]["center_crop"],
        random_flip=cfg["data"]["random_flip"],
    )
    dl = DataLoader(
        ds,
        batch_size=cfg["training"]["train_batch_size"],
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0,
    )

    # lr scheduler
    n_epochs = cfg["training"]["num_train_epochs"]
    accum = cfg["training"]["gradient_accumulation_steps"]
    steps_per_epoch = math.ceil(len(dl) / accum)
    max_train_steps = n_epochs * steps_per_epoch
    lr_sched = get_scheduler(
        cfg["training"]["lr_scheduler"],
        optimizer=optimizer,
        num_warmup_steps=cfg["training"]["lr_warmup_steps"],
        num_training_steps=max_train_steps,
    )

    unet, optimizer, dl, lr_sched = accelerator.prepare(
        unet, optimizer, dl, lr_sched
    )

    # cast frozen models to fp16 for memory and put on accelerator device
    weight_dtype = torch.float16 if cfg["training"]["mixed_precision"] == "fp16" else torch.float32
    vae.to(accelerator.device, dtype=weight_dtype)
    text_encoder.to(accelerator.device, dtype=weight_dtype)

    output_dir = ensure_dir(cfg["training"]["output_dir"])
    log_every = cfg["training"]["log_every"]
    save_every = cfg["training"]["save_every"]
    max_grad_norm = cfg["training"]["max_grad_norm"]

    use_ema = cfg["training"].get("use_ema", False)
    ema = None
    if use_ema:
        ema = EMA(trainable_params, decay=cfg["training"].get("ema_decay", 0.9999))
        log.info("EMA enabled (decay=%.4f)", ema.decay)

    log.info("starting training: %d epochs, %d steps/epoch, %d total steps",
             n_epochs, steps_per_epoch, max_train_steps)
    global_step = 0
    for epoch in range(n_epochs):
        unet.train()
        for batch in dl:
            with accelerator.accumulate(unet):
                # encode image to latent
                with torch.no_grad():
                    latents = vae.encode(batch["pixel_values"].to(weight_dtype)).latent_dist.sample()
                    latents = latents * vae.config.scaling_factor

                # add noise
                noise = torch.randn_like(latents)
                bsz = latents.shape[0]
                timesteps = torch.randint(
                    0, noise_scheduler.config.num_train_timesteps,
                    (bsz,), device=latents.device,
                ).long()
                noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

                # text cond
                with torch.no_grad():
                    text_emb = text_encoder(batch["input_ids"])[0]

                # predict noise
                model_pred = unet(noisy_latents, timesteps, text_emb).sample
                loss = F.mse_loss(model_pred.float(), noise.float(), reduction="mean")

                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(trainable_params, max_grad_norm)
                optimizer.step()
                lr_sched.step()
                optimizer.zero_grad(set_to_none=True)

            if accelerator.sync_gradients:
                global_step += 1
                if ema is not None:
                    ema.update(trainable_params)
                if global_step % log_every == 0:
                    log.info("step %d / %d  loss %.4f  lr %.2e",
                             global_step, max_train_steps, loss.item(),
                             lr_sched.get_last_lr()[0])
                if global_step % save_every == 0:
                    if accelerator.is_main_process:
                        ckpt_dir = output_dir / f"step_{global_step}"
                        save_lora(accelerator.unwrap_model(unet), str(ckpt_dir))
                        log.info("saved adapter -> %s", ckpt_dir)

    if accelerator.is_main_process:
        save_lora(accelerator.unwrap_model(unet), str(output_dir / "final"))
        log.info("training done. final adapter -> %s", output_dir / "final")


if __name__ == "__main__":
    main()
