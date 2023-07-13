"""Tiny EMA helper for the LoRA params.

Diffusers ships a heavier EMAModel, but ours only needs to track the
trainable LoRA weights, so this lightweight version is enough.
"""
from typing import Dict, Iterable

import torch


class EMA:
    def __init__(self, params: Iterable[torch.nn.Parameter], decay: float = 0.9999):
        self.decay = decay
        self.shadow: Dict[int, torch.Tensor] = {}
        for p in params:
            if p.requires_grad:
                self.shadow[id(p)] = p.data.detach().clone()

    @torch.no_grad()
    def update(self, params: Iterable[torch.nn.Parameter]) -> None:
        d = self.decay
        for p in params:
            if not p.requires_grad:
                continue
            shadow = self.shadow.get(id(p))
            if shadow is None:
                self.shadow[id(p)] = p.data.detach().clone()
                continue
            shadow.mul_(d).add_(p.data, alpha=1.0 - d)

    @torch.no_grad()
    def copy_to(self, params: Iterable[torch.nn.Parameter]) -> None:
        for p in params:
            if not p.requires_grad:
                continue
            shadow = self.shadow.get(id(p))
            if shadow is not None:
                p.data.copy_(shadow)
