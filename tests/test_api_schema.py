"""Schema-level tests for the FastAPI app.

We avoid loading the heavy pipeline (would download multi-GB SD weights).
Instead we monkeypatch _PIPE/_CFG and only test request validation,
the /health endpoint shape, and the /generate response model.
"""
import base64
import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image


@pytest.fixture
def client(monkeypatch):
    from src.api import main as api_main

    def fake_generate(_pipe, prompts, **kwargs):
        # return one tiny PIL image per prompt times num_images_per_prompt
        n = kwargs.get("num_images_per_prompt", 1)
        out = []
        for _ in prompts:
            for _ in range(n):
                out.append(Image.new("RGB", (8, 8), color=(255, 0, 0)))
        return out

    monkeypatch.setattr(api_main, "generate", fake_generate)
    monkeypatch.setattr(api_main, "_PIPE", object())
    monkeypatch.setattr(api_main, "_CFG", {
        "model": {"base_model": "fake"},
        "sampling": {"height": 8, "width": 8},
    })
    return TestClient(api_main.app)


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_root(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "endpoints" in r.json()


def test_generate_happy_path(client):
    r = client.post("/generate", json={"prompt": "a sks cat", "num_images": 2})
    assert r.status_code == 200
    body = r.json()
    assert body["prompt"] == "a sks cat"
    assert len(body["images_b64"]) == 2
    raw = base64.b64decode(body["images_b64"][0])
    img = Image.open(io.BytesIO(raw))
    assert img.size == (8, 8)


def test_generate_rejects_empty_prompt(client):
    r = client.post("/generate", json={"prompt": ""})
    assert r.status_code == 422


def test_generate_rejects_too_many_images(client):
    r = client.post("/generate", json={"prompt": "x", "num_images": 99})
    assert r.status_code == 422
