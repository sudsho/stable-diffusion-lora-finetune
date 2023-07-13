"""Quick sanity check on the dataset / dataloader.

Walks the first batch through ImageCaptionDataset and prints the shapes
and decoded captions. Catches obvious things like wrong image folder or
missing tokenizer before kicking off a full training run.

Usage:
    python scripts/sanity_dataloader.py --config configs/default.yaml
"""
import argparse

from torch.utils.data import DataLoader
from transformers import CLIPTokenizer

from src.data import ImageCaptionDataset, collate_fn
from src.utils import load_config


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--n", type=int, default=2)
    return p.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    tok = CLIPTokenizer.from_pretrained(cfg["model"]["base_model"], subfolder="tokenizer")
    ds = ImageCaptionDataset(
        root=cfg["data"]["train_dir"],
        tokenizer=tok,
        metadata_file=cfg["data"]["metadata_file"],
        resolution=cfg["data"]["resolution"],
    )
    print(f"dataset has {len(ds)} samples")
    dl = DataLoader(ds, batch_size=args.n, shuffle=False, collate_fn=collate_fn)
    batch = next(iter(dl))
    print("pixel_values:", batch["pixel_values"].shape, batch["pixel_values"].dtype)
    print("input_ids:   ", batch["input_ids"].shape, batch["input_ids"].dtype)
    print("captions:    ", batch["captions"])


if __name__ == "__main__":
    main()
