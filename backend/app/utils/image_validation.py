import io
import re
from dataclasses import dataclass
from pathlib import Path
from PIL import Image, UnidentifiedImageError
from app.core.exceptions import InvalidImageError, PayloadTooLargeError


_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_FORMAT_TO_EXT = {"JPEG": ".jpg", "PNG": ".png"}


@dataclass(frozen=True)
class ValidatedImage:
    safe_filename: str
    image_format: str
    extension: str
    width: int
    height: int
    size_bytes: int


def sanitize_filename(filename: str | None) -> str:
    base = Path(filename or "upload").name
    cleaned = _SAFE_NAME_RE.sub("_", base).strip("._")
    return cleaned[:100] or "upload"


def validate_image_bytes(
    data: bytes,
    filename: str | None,
    max_bytes: int,
    allowed_formats: set[str],
) -> ValidatedImage:
    size_bytes = len(data)
    if size_bytes == 0:
        raise InvalidImageError("Uploaded file is empty.")
    if size_bytes > max_bytes:
        raise PayloadTooLargeError(f"File exceeds maximum allowed size of {max_bytes // (1024 * 1024)} MB.")

    try:
        with Image.open(io.BytesIO(data)) as img:
            img.verify()
        with Image.open(io.BytesIO(data)) as img:
            fmt = (img.format or "").upper()
            width, height = img.size
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InvalidImageError("File is corrupted or not a valid image.") from exc

    if fmt not in allowed_formats:
        raise InvalidImageError(f"Unsupported image format '{fmt or 'unknown'}'. Allowed: JPEG, PNG.")

    return ValidatedImage(
        safe_filename=sanitize_filename(filename),
        image_format=fmt,
        extension=_FORMAT_TO_EXT[fmt],
        width=width,
        height=height,
        size_bytes=size_bytes,
    )
