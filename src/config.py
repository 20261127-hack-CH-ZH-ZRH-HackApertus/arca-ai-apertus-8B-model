from dataclasses import dataclass, field
import hashlib
import os
from pathlib import Path

MODEL_ID = "swiss-ai/Apertus-v1.5-8B"
REVISION = "3b9f74b85572c52584f53c8bc56639d4516fcc12"
CONFIG_BLOB = "fdcbe475bee4d022f73ba09586c6dc3ed99b46c2"
WEIGHT_INDEX_BLOB = "4926955360c415d5d97d17973269179278c3092f"


@dataclass(frozen=True)
class Config:
    api_key: str = field(repr=False)
    checkpoint: Path
    host: str
    port: int
    device: str

    @classmethod
    def from_env(cls):
        key = os.environ.get("APERTUS_API_KEY", "")
        if len(key) < 32 or not key.isascii() or any(c.isspace() for c in key):
            raise ValueError("Set APERTUS_API_KEY to a private random ASCII token of at least 32 characters.")
        checkpoint = os.environ.get("APERTUS_CHECKPOINT", "")
        if not checkpoint:
            raise ValueError("Set APERTUS_CHECKPOINT to the staged native checkpoint directory.")
        path = Path(checkpoint).resolve(strict=True)
        for name, expected in (("config.json", CONFIG_BLOB), ("model.safetensors.index.json", WEIGHT_INDEX_BLOB)):
            content = (path / name).read_bytes()
            header = f"blob {len(content)}\0".encode("ascii")
            if hashlib.sha1(header + content, usedforsecurity=False).hexdigest() != expected:
                raise ValueError(f"{name} differs from Swiss AI's native checkpoint {MODEL_ID}@{REVISION}.")
        return cls(key, path, os.environ.get("APERTUS_HOST", "127.0.0.1"),
                   int(os.environ.get("APERTUS_PORT", "8008")), os.environ.get("APERTUS_DEVICE", "cuda:0"))
