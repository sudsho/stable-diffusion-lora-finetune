"""Tests for the small utility helpers."""
from pathlib import Path

import yaml

from src.utils import ensure_dir, get_device, load_config, set_seed


def test_load_config_roundtrip(tmp_path: Path):
    cfg = {"a": 1, "b": [1, 2, 3], "c": {"d": "x"}}
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(cfg))
    out = load_config(str(p))
    assert out == cfg


def test_set_seed_is_deterministic():
    import random
    set_seed(123)
    a = random.random()
    set_seed(123)
    b = random.random()
    assert a == b


def test_ensure_dir_creates(tmp_path: Path):
    target = tmp_path / "a" / "b" / "c"
    out = ensure_dir(str(target))
    assert out.exists() and out.is_dir()


def test_get_device_returns_string():
    d = get_device()
    assert d in {"cuda", "mps", "cpu"}
