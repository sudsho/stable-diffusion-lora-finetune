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
from torch.utils.data import DataLoader
from transformers import CLIPTextModel, CLIPTokenizer

from src.data import ImageCaptionDataset, collate_fn
from src.lora import wrap_unet_with_lora, save_lora, trainable_param_summary
from src.utils import get_logger, load_config, set_seed


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    log = get_logger("train")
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

    # TODO: scheduler, dataloader, loop
    raise NotImplementedError("training loop coming next")


if __name__ == "__main__":
    main()
