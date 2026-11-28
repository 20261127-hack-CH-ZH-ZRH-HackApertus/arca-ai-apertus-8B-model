"""Validate supported Chat Completions fields before handing content to the processor."""
import base64
import binascii
from dataclasses import dataclass
from io import BytesIO

from PIL import Image, ImageOps, UnidentifiedImageError

from .config import MODEL_ID

MAX_BODY = 8 * 1024 * 1024
MAX_IMAGE_PIXELS = 12_000_000
MIMES = {"data:image/png;base64,": "PNG", "data:image/jpeg;base64,": "JPEG",
         "data:image/webp;base64,": "WEBP"}


def image_from_data_url(value):
    if not isinstance(value, dict) or not isinstance(value.get("url"), str):
        raise ValueError("image_url requires an inline data URL.")
    url = value["url"]
    prefix, separator, encoded = url.partition(",")
    fmt = MIMES.get(prefix + separator)
    if not fmt:
        raise ValueError("Use an inline PNG, JPEG or WebP data URL.")
    try:
        raw = base64.b64decode(encoded, validate=True)
        with Image.open(BytesIO(raw), formats=[fmt]) as img:
            if img.width * img.height > MAX_IMAGE_PIXELS or getattr(img, "n_frames", 1) != 1:
                raise ValueError("Use a single frame of at most 12 megapixels.")
            rgba = ImageOps.exif_transpose(img).convert("RGBA")
            canvas = Image.new("RGBA", rgba.size, "white")
            canvas.alpha_composite(rgba)
            return canvas.convert("RGB")
    except (binascii.Error, OSError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        raise ValueError("Invalid inline image.") from exc


@dataclass
class Chat:
    messages: list
    stream: bool
    max_tokens: int
    temperature: float

    @classmethod
    def parse(cls, body):
        allowed = {"model", "messages", "stream", "max_tokens", "max_completion_tokens", "temperature"}
        if not isinstance(body, dict) or body.keys() - allowed:
            raise ValueError("Unsupported request fields.")
        if body.get("model") != MODEL_ID:
            raise ValueError(f"Use model {MODEL_ID}.")
        limit = body.get("max_completion_tokens", body.get("max_tokens", 256))
        if type(limit) is not int or not 1 <= limit <= 1024:
            raise ValueError("max_tokens must be an integer between 1 and 1024.")
        if "max_completion_tokens" in body and "max_tokens" in body:
            raise ValueError("Supply only one completion limit.")
        stream = body.get("stream", False)
        temp = body.get("temperature", 0)
        if type(stream) is not bool or type(temp) not in (float, int) or not 0 <= temp <= 2:
            raise ValueError("Invalid stream or temperature.")
        rows = body.get("messages")
        if not isinstance(rows, list) or not 1 <= len(rows) <= 64:
            raise ValueError("Supply 1–64 chat messages.")
        messages = []
        images = chars = 0
        for row in rows:
            if not isinstance(row, dict) or row.get("role") not in ("system", "assistant", "user"):
                raise ValueError("Unknown message role.")
            parts = row.get("content")
            if isinstance(parts, str):
                parts = [{"type": "text", "text": parts}]
            if not isinstance(parts, list) or not 1 <= len(parts) <= 8:
                raise ValueError("Supply text or a nonempty list of content parts.")
            content = []
            for part in parts:
                if not isinstance(part, dict):
                    raise ValueError("Invalid content part.")
                if part.get("type") == "text" and isinstance(part.get("text"), str):
                    chars += len(part["text"])
                    if chars > 48000:
                        raise ValueError("Text exceeds the input limit.")
                    content.append({"type": "text", "text": part["text"]})
                elif part.get("type") == "image_url" and row["role"] == "user":
                    images += 1
                    if images > 2:
                        raise ValueError("Supply at most two images.")
                    content.append({"type": "image", "image": image_from_data_url(part.get("image_url"))})
                else:
                    raise ValueError("Use text or a user-supplied inline image.")
            messages.append({"role": row["role"], "content": content})
        return cls(messages, stream, limit, temp)
