# stable-diffusion-lora-finetune

LoRA fine-tuning of Stable Diffusion 1.5 on a small custom image set, with a
FastAPI server and a Streamlit demo on top.

The idea: take a pre-trained SD 1.5 checkpoint, freeze its weights, and only
train tiny low-rank adapter matrices injected into the UNet attention layers.
That makes it possible to "teach" the model a new concept (a particular cat,
an art style, a specific subject) on a single GPU with 20-30 training images,
without paying for a full-model fine-tune.

## Why LoRA

Full SD fine-tuning is ~860M params. LoRA with rank=4 on attention modules
is closer to 800k trainable params (~0.1%). Training fits on a single 16GB GPU
with 8bit Adam + mixed precision. Adapter checkpoints are tiny (~3MB) so you
can ship many of them per base model.

Reference: Hu et al, "LoRA: Low-Rank Adaptation of Large Language Models", 2021.
PEFT support for diffusers landed mid-2023 which is what this repo uses.

## Architecture

```
            +------------------+         +-----------------+
   user --> | Streamlit UI     | -- POST | FastAPI server  |
            | (streamlit_app)  | /gen    | (src.api.main)  |
            +------------------+         +--------+--------+
                                                  |
                                          loads once at startup
                                                  v
                                         +----------------+
                                         | SD 1.5 + LoRA  |
                                         | (peft adapter) |
                                         +--------+-------+
                                                  |
                                                  v
                                         PNG bytes -> base64
```

Training is offline:

```
data/raw/* + captions.txt  ->  scripts/prepare_data.py  ->  data/train/
data/train/                ->  src/train.py (accelerate) ->  lora_out/final/
```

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

## Layout

```
stable-diffusion-lora-finetune/
  src/
    data.py            image-caption dataset
    lora.py            peft LoraConfig wrapping UNet attention
    ema.py             tiny EMA helper for adapter weights
    train.py           accelerate-based training loop
    sample.py          load base + LoRA, generate from prompts
    eval.py            CLIP-score evaluator
    prompt_templates.py
    api/main.py        FastAPI /generate endpoint
    utils.py
  streamlit_app.py     UI demo
  configs/
    default.yaml       rank 4, the working default
    rank8_long.yaml    rank 8, 100 epochs, EMA on
  scripts/
    prepare_data.py    resize + write metadata.jsonl
    sanity_dataloader.py
    prompt_sweep.py
    train.sh
    infer.sh
  deploy/
    Dockerfile
    docker-compose.yml
  ci/
    test.yml.example   GitHub Actions config
  tests/
  notebooks/
  data/
```

## Quick start (runs offline, no GPU, no download)

The real headline (LoRA on Stable Diffusion 1.5) needs the multi-GB SD
checkpoint, `diffusers`, and a GPU. To prove the *mechanism* without any of
that, there is a from-scratch tiny latent-diffusion smoke: a small UNet on the
real DDPM noise schedule over tiny synthetic latents, wrapped with a
from-scratch LoRA adapter (low-rank A/B factors on the conv/linear layers). It
runs on CPU in a couple of seconds with only `torch` installed and downloads
nothing.

```
python scripts/smoke.py      # or: make smoke
```

Real output:

```
[params] base UNet params (pre-wrap): 25,188
[params] frozen base: 25,188  trainable LoRA: 5,984 (19.20% of 31,172)
[train] step   1/60  loss 1.0225
[train] step  15/60  loss 0.7564
[train] step  30/60  loss 0.5731
[train] step  45/60  loss 0.5518
[train] step  60/60  loss 0.4779
[train] mean loss first-5 0.9854 -> last-5 0.3839
[freeze] base params changed: 0 (want 0)  |  LoRA tensors changed: 16/16
[sample] 5 DDIM steps -> latent (2, 4, 8, 8)

SMOKE OK: base frozen, LoRA trained, loss down, latent sampled.
```

What it checks: the base UNet is frozen and only the LoRA factors train, the
denoising MSE loss goes down, no base parameter moves during training, and a
few DDIM steps produce a latent of the right shape. The math (linear-beta
schedule, `sqrt(a_bar) x0 + sqrt(1-a_bar) noise`, epsilon prediction, LoRA
`out = base(x) + scale * B(A(x))` with B zero-init) is the same as the real SD
path in `src/train.py` and `src/sample.py`, just miniature. See
`src/tiny_ldm.py`.

Tests (also offline, no checkpoint):

```
python -m pytest -q
# 33 passed
```

## Full pipeline (real Stable Diffusion, needs a GPU + the checkpoint)

```
pip install -r requirements.txt
# put images in data/raw/, captions.txt next to them (filename<TAB>caption)
python scripts/prepare_data.py --src data/raw --dst data/train --size 512

# kick off training
bash scripts/train.sh configs/default.yaml

# sample
bash scripts/infer.sh lora_out/final samples_out/

# OR run the API + UI
docker compose -f deploy/docker-compose.yml up --build
# then open http://localhost:8501 for Streamlit, http://localhost:8000/docs for API
```

## Results

Rank-4 adapter on the 25-image cat set, 50 epochs, ~12 minutes on a 16GB GPU:

- training loss: 0.18 -> 0.07-0.09 by epoch 30
- adapter size: ~3 MB
- avg CLIP score across 8 prompt-style sweep: 0.27 (base SD 1.5: 0.21 on the same prompts)

Going past 50 epochs starts overfitting (samples lose variation, prompts get
ignored). See `notebooks/01_training_run.ipynb` for the loss curve, and
`notebooks/02_rank_comparison.ipynb` for rank 4 vs rank 8.

## API

`POST /generate`:

```json
{
  "prompt": "a photo of a sks cat in a tiny astronaut suit",
  "num_images": 2,
  "num_inference_steps": 25,
  "guidance_scale": 6.5,
  "seed": 42
}
```

Returns `{"images_b64": [...], "prompt": "..."}`.

## Tests

```
pytest -q
```

The tests don't need the SD checkpoint - they fake the pipeline and exercise
data loading, EMA math, lora helpers, prompt rendering, and the API schema.

## Deploy

The Dockerfile assumes an NVIDIA GPU host (CUDA 11.8). If you only need to
test the API surface without a real model, set `SD_LORA_ADAPTER` to a no-op
path and the server will fall back to the unmodified base model.

For CI without a GPU, use the CPU torch wheel: see `ci/test.yml.example`.
