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

## Dataset

For the demo I'm using a small public cats subset (~25 images), each with a
short caption like "a photo of a sks cat sitting on a windowsill". The
captions live in `data/train/metadata.jsonl`, one JSON object per line:

```
{"file_name": "img_0001.jpg", "caption": "a photo of a sks cat sitting on a windowsill"}
{"file_name": "img_0002.jpg", "caption": "a photo of a sks cat looking at the camera"}
...
```

The tag `sks` is just a rare token used as the unique identifier (Dreambooth
trick). It avoids drift in the model's existing concept of "cat".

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

## Quick start

```
pip install -r requirements.txt
# put images in data/raw/, captions.txt next to them
python scripts/prepare_data.py --src data/raw --dst data/train --size 512
bash scripts/train.sh configs/default.yaml
bash scripts/infer.sh lora_out/final samples_out/
```

More to come.
