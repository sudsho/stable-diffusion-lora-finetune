.PHONY: smoke test

# Offline CPU smoke: tiny latent-diffusion + from-scratch LoRA, no download.
smoke:
	python scripts/smoke.py

# Full test suite (also offline).
test:
	python -m pytest -q
