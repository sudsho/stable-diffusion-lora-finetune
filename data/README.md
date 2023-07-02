# Training data

Drop your training images (jpg/png) into `data/train/` and write captions
into `data/train/metadata.jsonl`. One JSON object per line:

```
{"file_name": "img_0001.jpg", "caption": "a photo of a sks cat sitting on a windowsill"}
```

The dataset loader (`src/data.py`) reads this file and yields (PIL image,
caption) pairs. The actual `.jpg` files are gitignored under `data/raw/` and
must be downloaded separately. For development I used a small public cats
subset I curated by hand.

A `prepare_data.py` helper under `scripts/` resizes everything to 512x512 and
re-writes a clean `metadata.jsonl`.
