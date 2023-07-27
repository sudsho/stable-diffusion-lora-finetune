"""Crude CLIP-score evaluator for the trained adapter.

For each (prompt, generated image) pair, compute the cosine similarity
between CLIP image and CLIP text embeddings. Higher means the image
better matches the prompt.

Not as fancy as fid/dinov2 evaluation but it's a fast feedback loop and
catches "the model totally ignores the prompt" failure mode.
"""
from pathlib import Path
from typing import List, Tuple

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor


CLIP_MODEL_ID = "openai/clip-vit-base-patch32"


class CLIPScorer:
    def __init__(self, model_id: str = CLIP_MODEL_ID, device: str = None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.model = CLIPModel.from_pretrained(model_id).to(device).eval()
        self.processor = CLIPProcessor.from_pretrained(model_id)

    @torch.no_grad()
    def score(self, image: Image.Image, prompt: str) -> float:
        inputs = self.processor(
            text=[prompt],
            images=[image],
            return_tensors="pt",
            padding=True,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        out = self.model(**inputs)
        img_feat = out.image_embeds
        txt_feat = out.text_embeds
        img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
        txt_feat = txt_feat / txt_feat.norm(dim=-1, keepdim=True)
        sim = (img_feat * txt_feat).sum(dim=-1).item()
        return float(sim)

    @torch.no_grad()
    def score_pairs(self, pairs: List[Tuple[Path, str]]) -> List[float]:
        out = []
        for p, prompt in pairs:
            with Image.open(p) as raw:
                img = raw.convert("RGB")
            out.append(self.score(img, prompt))
        return out
