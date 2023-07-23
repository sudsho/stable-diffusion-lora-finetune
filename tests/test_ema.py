"""Tests for the EMA helper."""
import torch

from src.ema import EMA


def make_param(val: float) -> torch.nn.Parameter:
    return torch.nn.Parameter(torch.tensor([val]))


def test_initial_shadow_matches():
    p = make_param(1.0)
    ema = EMA([p], decay=0.9)
    assert ema.shadow[id(p)].item() == 1.0


def test_update_moves_toward_new_value():
    p = make_param(0.0)
    ema = EMA([p], decay=0.9)
    p.data.fill_(1.0)
    ema.update([p])
    # shadow = 0.9*0 + 0.1*1 = 0.1
    assert abs(ema.shadow[id(p)].item() - 0.1) < 1e-6


def test_copy_to_overwrites_param():
    p = make_param(2.0)
    ema = EMA([p], decay=0.5)
    # shadow stays at 2.0; mutate p, then copy_to should restore to ema state
    p.data.fill_(99.0)
    ema.copy_to([p])
    assert p.data.item() == 2.0


def test_skips_non_trainable():
    p = make_param(1.0)
    p.requires_grad_(False)
    ema = EMA([p], decay=0.9)
    assert id(p) not in ema.shadow
