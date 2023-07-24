"""LoRA wrapping for the SD UNet using peft.

Targets the cross-attention projections in every UNet attention block:
to_q, to_k, to_v, to_out.0. With rank=4 this gives ~800k trainable
params on SD 1.5 versus ~860M for full fine-tune.
"""
from typing import List

from peft import LoraConfig, get_peft_model

DEFAULT_TARGETS: List[str] = ["to_q", "to_k", "to_v", "to_out.0"]


def wrap_unet_with_lora(
    unet,
    rank: int = 4,
    alpha: int = 4,
    dropout: float = 0.0,
    target_modules: List[str] = None,
):
    """Inject LoRA adapters into the UNet's attention projections.

    Returns the wrapped UNet (a PeftModel) and a count of trainable params.
    """
    if target_modules is None:
        target_modules = DEFAULT_TARGETS

    lora_cfg = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        target_modules=target_modules,
    )
    unet = get_peft_model(unet, lora_cfg)
    n_trainable = sum(p.numel() for p in unet.parameters() if p.requires_grad)
    return unet, n_trainable


def trainable_param_summary(model) -> str:
    total, trainable = count_params(model)
    pct = 100.0 * trainable / max(total, 1)
    return f"trainable {trainable:,} / total {total:,} ({pct:.3f}%)"


def count_params(model):
    """Return (total_params, trainable_params)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def save_lora(unet, output_dir: str) -> None:
    """Save just the LoRA adapter weights (not the full UNet)."""
    unet.save_pretrained(output_dir)


def load_lora(unet, adapter_dir: str):
    """Load a saved adapter into a fresh UNet (already loaded from base ckpt)."""
    from peft import PeftModel
    return PeftModel.from_pretrained(unet, adapter_dir)
