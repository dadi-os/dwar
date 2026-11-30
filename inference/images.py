"""Image normalization for providers with image limits (Anthropic), applied to chat images."""

from __future__ import annotations

import base64
import io
from functools import lru_cache

from PIL import Image, ImageOps, UnidentifiedImageError

from config import get_config
from errors import DwarError

_FORMATS = {"image/jpeg": "JPEG", "image/png": "PNG", "image/webp": "WEBP", "image/gif": "GIF"}
_EXIF_ORIENTATION = 0x0112


@lru_cache(maxsize=8)
def normalize_for_anthropic(data: bytes, media_type: str) -> tuple[bytes, str]:
    """normalize_for_anthropic returns the bytes and media type to send Anthropic for one image.

    An image within the limits (long edge at most `provider_max_edge`, decoded size at most
    `provider_max_bytes`, no EXIF rotation, content matching its media type) passes through byte
    for byte. Any other is re-encoded: EXIF orientation applied, first frame only, downscaled with
    Lanczos so the long edge fits, then PNG when it has transparency or the source was PNG and the
    result stays under the size limit, else JPEG at the configured quality. Output depends only on
    the input bytes, so the rendered prompt prefix is stable across requests and the prompt cache
    keeps hitting. The newest few results are cached, since a wake sends its history again on every
    step. Undecodable data is `invalid_image` (422).
    """
    limits = get_config().image.chat
    try:
        with Image.open(io.BytesIO(data)) as source:
            source.load()
            image = source.copy()
            image_format = source.format
            rotated = source.getexif().get(_EXIF_ORIENTATION, 1) != 1
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
        raise DwarError(422, "invalid_image", f"image data cannot be decoded: {exc}") from exc

    within_size = len(data) <= limits.provider_max_bytes
    within_edge = max(image.size) <= limits.provider_max_edge
    if within_size and within_edge and not rotated and image_format == _FORMATS[media_type]:
        return data, media_type

    image = ImageOps.exif_transpose(image)
    if max(image.size) > limits.provider_max_edge:
        scale = limits.provider_max_edge / max(image.size)
        size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
        image = image.resize(size, Image.Resampling.LANCZOS)

    has_alpha = image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info
    if has_alpha:
        return _encode(image.convert("RGBA"), "PNG"), "image/png"
    if image_format == "PNG":
        png = _encode(image.convert("RGB"), "PNG")
        if len(png) <= limits.provider_max_bytes:
            return png, "image/png"
    return _encode(image.convert("RGB"), "JPEG", quality=limits.jpeg_quality), "image/jpeg"


def _encode(image: Image.Image, image_format: str, **options: int) -> bytes:
    """_encode serializes one image with fixed options so equal pixels give equal bytes."""
    out = io.BytesIO()
    image.save(out, image_format, **options)
    return out.getvalue()


def decoded_size(data: str) -> int:
    """decoded_size is the byte length of base64 `data` without decoding it."""
    return len(data) * 3 // 4 - data.count("=", -2)


def image_placeholder(media_type: str, data: str) -> str:
    """image_placeholder is the labelled-text stand-in for an image a provider cannot receive."""
    kilobytes = -(-decoded_size(data) // 1024)
    return f"[image: {media_type}, {kilobytes} KB]"


def b64(data: bytes) -> str:
    """b64 is the base64 text of `data`, with no data-URL prefix."""
    return base64.b64encode(data).decode("ascii")
