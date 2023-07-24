"""Tests for ImageCaptionDataset + collate_fn.

Uses a tiny in-memory tokenizer stub and a few synthetic JPEGs so we
don't hit the network or HF cache.
"""
import json
from pathlib import Path

import pytest
import torch
from PIL import Image

from src.data import ImageCaptionDataset, build_image_transforms, collate_fn


class FakeTokenizer:
    model_max_length = 16

    def __call__(self, text, padding="max_length", truncation=True,
                 max_length=16, return_tensors="pt"):
        # turn the string into bytes, pad/truncate to max_length
        ids = list(text.encode("utf-8"))[:max_length]
        ids = ids + [0] * (max_length - len(ids))
        out = type("O", (), {})()
        out.input_ids = torch.tensor([ids], dtype=torch.long)
        return out


@pytest.fixture
def tiny_dataset_dir(tmp_path: Path) -> Path:
    # 3 fake images
    records = []
    for i in range(3):
        fname = f"img_{i:03d}.jpg"
        img = Image.new("RGB", (520, 480), color=(i * 30, 100, 200))
        img.save(tmp_path / fname, "JPEG")
        records.append({"file_name": fname, "caption": f"a photo of a sks subject {i}"})
    with open(tmp_path / "metadata.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    return tmp_path


def test_transforms_output_in_minus_one_one_range():
    t = build_image_transforms(resolution=64)
    img = Image.new("RGB", (100, 100), color=(255, 0, 0))
    out = t(img)
    assert out.shape == (3, 64, 64)
    assert out.min() >= -1.0001 and out.max() <= 1.0001


def test_dataset_len_and_item(tiny_dataset_dir):
    ds = ImageCaptionDataset(
        root=str(tiny_dataset_dir),
        tokenizer=FakeTokenizer(),
        resolution=32,
        random_flip=False,  # determinism for the test
    )
    assert len(ds) == 3
    item = ds[0]
    assert item["pixel_values"].shape == (3, 32, 32)
    assert item["input_ids"].shape == (16,)
    assert "caption" in item


def test_collate_fn_stacks(tiny_dataset_dir):
    ds = ImageCaptionDataset(
        root=str(tiny_dataset_dir),
        tokenizer=FakeTokenizer(),
        resolution=32,
        random_flip=False,
    )
    batch = collate_fn([ds[0], ds[1], ds[2]])
    assert batch["pixel_values"].shape == (3, 3, 32, 32)
    assert batch["input_ids"].shape == (3, 16)
    assert len(batch["captions"]) == 3


def test_dataset_missing_metadata_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        ImageCaptionDataset(root=str(tmp_path))
