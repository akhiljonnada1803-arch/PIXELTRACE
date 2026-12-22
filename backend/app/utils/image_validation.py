import io
from dataclasses import dataclass
from PIL import Image, UnidentifiedImageError
from app.core.exceptions import InvalidImageError, PayloadTooLargeError
from app.core.security import sanitize_filename


_FORMAT_TO_EXT = {"JPEG": ".jpg", "PNG": ".png"}


@dataclass(frozen=True)
class ValidatedImage:
    safe_filename: str
    image_format: str
    extension: str
    width: int
    height: int
    size_bytes: int


def validate_image_bytes(
    data: bytes,
    filename: str | None,
    max_bytes: int,
    allowed_formats: set[str],
    max_pixels: int = 25_000_000,
) -> ValidatedImage:
    size_bytes = len(data)
    if size_bytes == 0:
        raise InvalidImageError("Uploaded file is empty.")
    if size_bytes > max_bytes:
        raise PayloadTooLargeError(f"File exceeds maximum allowed size of {max_bytes // (1024 * 1024)} MB.")

    prev_max_pixels = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = max_pixels
    try:
        with Image.open(io.BytesIO(data)) as img:
            width, height = img.size
            if width * height > max_pixels or width <= 0 or height <= 0:
                raise InvalidImageError(
                    f"Image dimensions ({width}x{height}) exceed safe pixel limit ({max_pixels} pixels)."
                )
            img.verify()
        with Image.open(io.BytesIO(data)) as img:
            fmt = (img.format or "").upper()
            width, height = img.size
            img.load()
    except Image.DecompressionBombError as exc:
        raise InvalidImageError("Image exceeds decompression bomb pixel safety limit.") from exc
    except InvalidImageError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InvalidImageError("File is corrupted or not a valid image.") from exc
    finally:
        Image.MAX_IMAGE_PIXELS = prev_max_pixels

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
