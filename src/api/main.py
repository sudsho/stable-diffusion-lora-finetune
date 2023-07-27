"""FastAPI server: load a LoRA adapter once at startup, serve /generate.

Run with:
    uvicorn src.api.main:app --host 0.0.0.0 --port 8000
"""
import base64
import io
import os
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.sample import build_pipeline, generate
from src.utils import get_device, get_logger, load_config


APP_TITLE = "sd-lora-finetune"
APP_VERSION = "0.1.0"

app = FastAPI(title=APP_TITLE, version=APP_VERSION)
log = get_logger("api")

# module-level pipeline + config; set in startup hook
_PIPE = None
_CFG = None


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=400)
    negative_prompt: Optional[str] = ""
    num_images: int = Field(1, ge=1, le=4)
    num_inference_steps: int = Field(25, ge=5, le=100)
    guidance_scale: float = Field(6.5, ge=1.0, le=20.0)
    seed: Optional[int] = None

    class Config:
        schema_extra = {
            "example": {
                "prompt": "a photo of a sks cat in a tiny astronaut suit",
                "num_images": 2,
                "num_inference_steps": 25,
                "guidance_scale": 6.5,
                "seed": 42,
            }
        }


class GenerateResponse(BaseModel):
    images_b64: List[str]
    prompt: str


@app.on_event("startup")
def _load():
    global _PIPE, _CFG
    cfg_path = os.environ.get("SD_LORA_CONFIG", "configs/default.yaml")
    adapter = os.environ.get("SD_LORA_ADAPTER", None)
    _CFG = load_config(cfg_path)
    device = get_device()
    log.info("loading pipeline (device=%s, adapter=%s)", device, adapter)
    _PIPE = build_pipeline(_CFG["model"]["base_model"], adapter, device)
    log.info("ready")


@app.get("/health")
def health():
    return {"status": "ok", "device": get_device(), "model_loaded": _PIPE is not None}


@app.get("/")
def root():
    return {
        "name": APP_TITLE,
        "version": APP_VERSION,
        "endpoints": ["/health", "/generate"],
    }


@app.post("/generate", response_model=GenerateResponse)
def do_generate(req: GenerateRequest):
    if _PIPE is None:
        raise HTTPException(status_code=503, detail="pipeline not loaded")
    images = generate(
        _PIPE,
        prompts=[req.prompt],
        negative_prompt=req.negative_prompt or "",
        num_inference_steps=req.num_inference_steps,
        guidance_scale=req.guidance_scale,
        height=_CFG["sampling"]["height"],
        width=_CFG["sampling"]["width"],
        num_images_per_prompt=req.num_images,
        seed=req.seed,
    )
    out = []
    for img in images:
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        out.append(base64.b64encode(buf.getvalue()).decode("ascii"))
    return GenerateResponse(images_b64=out, prompt=req.prompt)
