"""Tests for the lora helpers that don't need the full SD checkpoint."""
import torch
from torch import nn

from src.lora import count_params, trainable_param_summary


def test_count_params_basic():
    m = nn.Sequential(nn.Linear(4, 8), nn.Linear(8, 2))
    total, trainable = count_params(m)
    assert total == trainable
    assert total == (4 * 8 + 8) + (8 * 2 + 2)


def test_count_params_with_frozen():
    m = nn.Sequential(nn.Linear(4, 8), nn.Linear(8, 2))
    for p in m[0].parameters():
        p.requires_grad_(False)
    total, trainable = count_params(m)
    assert total > trainable
    assert trainable == (8 * 2 + 2)


def test_summary_format():
    m = nn.Linear(2, 2)
    s = trainable_param_summary(m)
    assert "trainable" in s and "total" in s and "%" in s
