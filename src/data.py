"""Image-caption dataset for LoRA training.

Reads a folder of images plus a metadata.jsonl describing
file_name -> caption. Returns image tensors normalized to [-1, 1] (the
range SD's VAE expects) and tokenized prompts.
"""
import json
from pathlib import Path
from typing import Dict, List, Optional

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


def build_image_transforms(resolution: int = 512, center_crop: bool = True,
                           random_flip: bool = True):
    ops = [
        transforms.Resize(resolution, interpolation=transforms.InterpolationMode.BILINEAR),
    ]
    if center_crop:
        ops.append(transforms.CenterCrop(resolution))
    if random_flip:
        ops.append(transforms.RandomHorizontalFlip())
    ops += [
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),  # -> [-1, 1]
    ]
    return transforms.Compose(ops)


class ImageCaptionDataset(Dataset):
    def __init__(
        self,
        root: str,
        tokenizer=None,
        metadata_file: str = "metadata.jsonl",
        resolution: int = 512,
        center_crop: bool = True,
        random_flip: bool = True,
    ):
        self.root = Path(root)
        self.tokenizer = tokenizer
        self.records: List[Dict] = []
        meta_path = self.root / metadata_file
        if not meta_path.exists():
            raise FileNotFoundError(f"missing metadata: {meta_path}")
        with open(meta_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                self.records.append(json.loads(line))
        self.transform = build_image_transforms(resolution, center_crop, random_flip)

    def __len__(self) -> int:
        return len(self.records)

    def _tokenize(self, text: str) -> torch.Tensor:
        if self.tokenizer is None:
            return torch.zeros(1, dtype=torch.long)
        out = self.tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=self.tokenizer.model_max_length,
            return_tensors="pt",
        )
        return out.input_ids[0]

    def __getitem__(self, idx: int) -> Dict:
        rec = self.records[idx]
        img_path = self.root / rec["file_name"]
        if not img_path.exists():
            raise FileNotFoundError(f"image listed in metadata not found: {img_path}")
        with Image.open(img_path) as raw:
            img = raw.convert("RGB")
        pixel_values = self.transform(img)
        input_ids = self._tokenize(rec["caption"])
        return {
            "pixel_values": pixel_values,
            "input_ids": input_ids,
            "caption": rec["caption"],
        }


def collate_fn(batch: List[Dict]) -> Dict:
    pixel_values = torch.stack([b["pixel_values"] for b in batch])
    pixel_values = pixel_values.to(memory_format=torch.contiguous_format).float()
    input_ids = torch.stack([b["input_ids"] for b in batch])
    captions = [b["caption"] for b in batch]
    return {
        "pixel_values": pixel_values,
        "input_ids": input_ids,
        "captions": captions,
    }
