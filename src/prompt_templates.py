"""A few prompt templates for sampling.

Useful when sweeping a trained adapter to see what it learned without
retyping prompts each time.
"""
from typing import Dict, List

CAT_TEMPLATES: List[str] = [
    "a photo of a {token} {subject} sitting on a windowsill",
    "a photo of a {token} {subject} in a tiny astronaut suit",
    "a photo of a {token} {subject} on the moon, photorealistic",
    "a watercolor painting of a {token} {subject}",
    "a {token} {subject} wearing a red bowtie, studio lighting",
    "a closeup portrait of a {token} {subject}, 50mm lens",
    "a {token} {subject} in oil painting style by van gogh",
    "a {token} {subject} as a pencil sketch, white background",
]

NEGATIVE_DEFAULT = (
    "blurry, low quality, deformed, mangled, extra limbs, text, watermark, "
    "out of focus, cartoon, ugly, oversaturated"
)


def render(template: str, token: str = "sks", subject: str = "cat") -> str:
    return template.format(token=token, subject=subject)


def render_all(templates: List[str], token: str = "sks", subject: str = "cat") -> List[str]:
    return [render(t, token, subject) for t in templates]


def category(name: str) -> List[str]:
    if name == "cat":
        return CAT_TEMPLATES
    raise KeyError(f"unknown prompt category: {name}")
