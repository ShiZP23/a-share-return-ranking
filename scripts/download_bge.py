"""Download BAAI/bge-small-zh-v1.5 weights locally into project/outputs/cache/hf_models/."""
from __future__ import annotations

import os
import sys
from pathlib import Path

# Use fast HF mirror when accessible in China
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import CACHE_DIR

from transformers import AutoModel, AutoTokenizer


def main() -> None:
    model_id = "BAAI/bge-small-zh-v1.5"
    local_dir = CACHE_DIR / "hf_models" / "bge-small-zh-v1.5"
    local_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {model_id} -> {local_dir} ...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    mod = AutoModel.from_pretrained(model_id)
    tok.save_pretrained(local_dir)
    mod.save_pretrained(local_dir)
    print("Saved tokenizer & model weights successfully!", flush=True)


if __name__ == "__main__":
    main()
