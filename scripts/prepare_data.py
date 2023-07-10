"""Light-weight data prep: resize images to NxN, write a clean metadata.jsonl.

Drop raw images into data/raw/ along with a captions.txt
(line `<filename>\\t<caption>`) and run:

    python scripts/prepare_data.py --src data/raw --dst data/train --size 512
"""
import argparse
import json
from pathlib import Path

from PIL import Image

VALID_EXT = {".jpg", ".jpeg", ".png", ".webp"}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True)
    p.add_argument("--dst", required=True)
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--captions_file", default="captions.txt")
    return p.parse_args()


def load_captions(path: Path):
    if not path.exists():
        return {}
    out = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or "\t" not in line:
                continue
            fname, cap = line.split("\t", 1)
            out[fname] = cap
    return out


def main():
    args = parse_args()
    src = Path(args.src)
    dst = Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)

    captions = load_captions(src / args.captions_file)
    metadata = []
    for img_path in sorted(src.iterdir()):
        if img_path.suffix.lower() not in VALID_EXT:
            continue
        out_path = dst / img_path.name
        img = Image.open(img_path).convert("RGB")
        # square crop then resize
        w, h = img.size
        side = min(w, h)
        left = (w - side) // 2
        top = (h - side) // 2
        img = img.crop((left, top, left + side, top + side))
        img = img.resize((args.size, args.size), Image.LANCZOS)
        img.save(out_path, "JPEG", quality=92)

        cap = captions.get(img_path.name, f"a photo of a sks subject")
        metadata.append({"file_name": img_path.name, "caption": cap})

    with open(dst / "metadata.jsonl", "w", encoding="utf-8") as f:
        for rec in metadata:
            f.write(json.dumps(rec) + "\n")
    print(f"wrote {len(metadata)} records -> {dst/'metadata.jsonl'}")


if __name__ == "__main__":
    main()
