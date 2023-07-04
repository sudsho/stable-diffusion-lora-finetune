"""Image-caption dataset for LoRA training.

Reads a folder of images plus a metadata.jsonl describing
file_name -> caption. Yields tensors ready for SD training.
"""
import json
from pathlib import Path
from typing import Dict, List, Optional

from PIL import Image
from torch.utils.data import Dataset


class ImageCaptionDataset(Dataset):
    def __init__(self, root: str, metadata_file: str = "metadata.jsonl"):
        self.root = Path(root)
        self.records: List[Dict] = []
        meta_path = self.root / metadata_file
        if not meta_path.exists():
            raise FileNotFoundError(f"missing metadata: {meta_path}")
        with open(meta_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                self.records.append(json.loads(line))

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict:
        rec = self.records[idx]
        img_path = self.root / rec["file_name"]
        # placeholder: just return the path + caption for now,
        # tensor conversion comes later when we wire up the tokenizer.
        return {
            "image_path": str(img_path),
            "caption": rec["caption"],
        }
