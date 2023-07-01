# stable-diffusion-lora-finetune

LoRA fine-tuning of Stable Diffusion 1.5 on a small custom image set.

The idea: take a pre-trained SD 1.5 checkpoint, freeze its weights, and only
train tiny low-rank adapter matrices injected into the UNet attention layers.
This makes it possible to "teach" the model a new concept (a particular cat
breed, an art style, a specific subject) on a single GPU with maybe 20-30
training images, without melting your wallet on full-model fine-tuning.

Status: WIP. Goal is an end-to-end pipeline:
data prep -> LoRA train -> sample / inference -> small FastAPI + Streamlit demo.

## Why LoRA

Full SD fine-tuning is ~860M params. LoRA with rank=4 on attention modules
is closer to 800k trainable params (~0.1%). Training fits on a single 16GB GPU
with 8bit Adam + mixed precision. Adapter checkpoints are tiny (~3MB) so you
can ship many of them per base model.

Reference: Hu et al, "LoRA: Low-Rank Adaptation of Large Language Models", 2021.
PEFT support for diffusers landed mid-2023 which is what this repo uses.

## Planned layout

```
stable-diffusion-lora-finetune/
  src/
    data.py        image-caption dataset
    lora.py        peft LoraConfig wrapping UNet attention
    train.py       accelerate-based training loop
    sample.py      load base + LoRA, generate from prompts
    api/main.py    FastAPI /generate endpoint
  streamlit_app.py UI demo
  configs/default.yaml
  tests/
  scripts/
  notebooks/
  data/
```

More to come.
