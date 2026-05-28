from __future__ import annotations

import os
from dataclasses import dataclass

DEFAULT_LLAMA_CPP_URL = "http://localhost:8080"
DEFAULT_MODEL_NAME = "your-vision-model"


@dataclass(frozen=True)
class Config:
    llama_cpp_url: str
    model_name: str
    max_image_size_mb: float
    max_dimension: int
    request_timeout: float
    default_max_tokens: int


def load_config() -> Config:
    return Config(
        llama_cpp_url=os.environ.get("LLAMA_CPP_URL", DEFAULT_LLAMA_CPP_URL).rstrip("/"),
        model_name=os.environ.get("MODEL_NAME", DEFAULT_MODEL_NAME),
        max_image_size_mb=float(os.environ.get("MAX_IMAGE_SIZE_MB", "20")),
        max_dimension=int(os.environ.get("MAX_DIMENSION", "4096")),
        request_timeout=float(os.environ.get("REQUEST_TIMEOUT", "120")),
        default_max_tokens=int(os.environ.get("DEFAULT_MAX_TOKENS", "4096")),
    )
