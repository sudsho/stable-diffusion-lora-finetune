"""Run a prompt sweep against a trained adapter.

Loads the adapter once, iterates over a list of prompts (either from a
template name in src.prompt_templates or a text file), and writes a grid
of images per prompt to the output directory.

Usage:
    python scripts/prompt_sweep.py --adapter lora_out/final --templates cat
    python scripts/prompt_sweep.py --adapter lora_out/final --prompts_file prompts.txt
"""
import argparse
from pathlib import Path

from src.prompt_templates import category, render_all
from src.sample import build_pipeline, generate
from src.utils import ensure_dir, get_device, get_logger, load_config


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--adapter", required=True)
    p.add_argument("--templates", default=None,
                   help="prompt template category, e.g. 'cat'")
    p.add_argument("--prompts_file", default=None)
    p.add_argument("--token", default="sks")
    p.add_argument("--subject", default="cat")
    p.add_argument("--out", default="sweep_out")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def load_prompts(args) -> list:
    if args.templates:
        templates = category(args.templates)
        return render_all(templates, args.token, args.subject)
    if args.prompts_file:
        with open(args.prompts_file, "r", encoding="utf-8") as f:
            return [ln.strip() for ln in f if ln.strip()]
    raise SystemExit("must pass --templates or --prompts_file")


def main():
    args = parse_args()
    cfg = load_config(args.config)
    log = get_logger("sweep")
    device = get_device()

    prompts = load_prompts(args)
    log.info("running %d prompts", len(prompts))

    pipe = build_pipeline(cfg["model"]["base_model"], args.adapter, device)
    out_dir = ensure_dir(args.out)

    n_per = cfg["sampling"]["num_images_per_prompt"]
    images = generate(
        pipe,
        prompts=prompts,
        negative_prompt=cfg["sampling"]["negative_prompt"],
        num_inference_steps=cfg["sampling"]["num_inference_steps"],
        guidance_scale=cfg["sampling"]["guidance_scale"],
        height=cfg["sampling"]["height"],
        width=cfg["sampling"]["width"],
        num_images_per_prompt=n_per,
        seed=args.seed,
    )
    for i, img in enumerate(images):
        prompt_idx = i // n_per
        var_idx = i % n_per
        img.save(out_dir / f"p{prompt_idx:02d}_v{var_idx}.png")
    log.info("wrote %d images to %s", len(images), out_dir)


if __name__ == "__main__":
    main()
