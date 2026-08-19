"""Inference: load base SD + LoRA adapter, generate images.

Usage:
    python -m src.sample --adapter lora_out/final --prompt "a sks cat in a spacesuit" \
        --out samples_out/
"""
import argparse
from pathlib import Path
from typing import List, Optional

import torch

from src.lora import load_lora
from src.utils import ensure_dir, get_device, get_logger, load_config


def build_pipeline(base_model: str, adapter_dir: Optional[str], device: str,
                   dtype=torch.float16, scheduler: str = "dpmpp"):
    # Imported lazily so the module (and the API that imports it) can load
    # without diffusers installed - only the real SD path needs it.
    from diffusers import StableDiffusionPipeline

    pipe = StableDiffusionPipeline.from_pretrained(base_model, torch_dtype=dtype)
    if adapter_dir is not None:
        # peft 0.4 way: wrap unet then reattach
        pipe.unet = load_lora(pipe.unet, adapter_dir)
    if scheduler == "dpmpp":
        # DPM-Solver++ is much faster at low step counts than the default
        from diffusers import DPMSolverMultistepScheduler
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            pipe.scheduler.config, use_karras_sigmas=True
        )
    pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    if device == "cuda":
        try:
            pipe.enable_xformers_memory_efficient_attention()
        except Exception:
            # xformers not installed, fall back silently
            pass
    return pipe


def generate(
    pipe,
    prompts: List[str],
    negative_prompt: str = "",
    num_inference_steps: int = 30,
    guidance_scale: float = 7.5,
    height: int = 512,
    width: int = 512,
    num_images_per_prompt: int = 1,
    seed: Optional[int] = None,
):
    generator = None
    if seed is not None:
        generator = torch.Generator(device=pipe.device).manual_seed(seed)
    out = pipe(
        prompt=prompts,
        negative_prompt=[negative_prompt] * len(prompts) if negative_prompt else None,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        height=height,
        width=width,
        num_images_per_prompt=num_images_per_prompt,
        generator=generator,
    )
    return out.images


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--adapter", default=None, help="path to LoRA adapter dir")
    p.add_argument("--prompt", action="append", help="override prompts (repeatable)")
    p.add_argument("--out", default="samples_out")
    p.add_argument("--seed", type=int, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    log = get_logger("sample")
    device = get_device()
    log.info("device=%s", device)

    pipe = build_pipeline(cfg["model"]["base_model"], args.adapter, device)

    prompts = args.prompt if args.prompt else cfg["prompts"]
    out_dir = ensure_dir(args.out)
    images = generate(
        pipe,
        prompts=prompts,
        negative_prompt=cfg["sampling"]["negative_prompt"],
        num_inference_steps=cfg["sampling"]["num_inference_steps"],
        guidance_scale=cfg["sampling"]["guidance_scale"],
        height=cfg["sampling"]["height"],
        width=cfg["sampling"]["width"],
        num_images_per_prompt=cfg["sampling"]["num_images_per_prompt"],
        seed=args.seed,
    )
    n_per = cfg["sampling"]["num_images_per_prompt"]
    for i, img in enumerate(images):
        prompt_idx = i // n_per
        var_idx = i % n_per
        path = out_dir / f"prompt{prompt_idx:02d}_v{var_idx}.png"
        img.save(path)
        log.info("saved %s", path)


if __name__ == "__main__":
    main()
