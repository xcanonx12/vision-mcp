from __future__ import annotations

from pydantic import BaseModel


class OcrResponse(BaseModel):
    success: bool
    markdown: str


class ImageOpResponse(BaseModel):
    success: bool
    image_base64: str
    format: str
    width: int
    height: int


class ErrorResponse(BaseModel):
    success: bool
    error: dict
