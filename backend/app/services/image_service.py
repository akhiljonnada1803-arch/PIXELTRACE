from dataclasses import dataclass
from pathlib import Path
from app.core.config import Settings
from app.schemas.analysis import ImageInfo
from app.storage.file_store import FileStore, StoredImagePaths
from app.utils.hashing import sha256_bytes
from app.utils.image_validation import validate_image_bytes


@dataclass(frozen=True)
class PreparedImage:
    info: ImageInfo
    paths: StoredImagePaths


class ImageService:
    def __init__(self, settings: Settings, file_store: FileStore) -> None:
        self.settings = settings
        self.file_store = file_store

    def ingest(self, analysis_id: str, filename: str | None, data: bytes) -> PreparedImage:
        validated = validate_image_bytes(
            data=data,
            filename=filename,
            max_bytes=self.settings.max_upload_bytes,
            allowed_formats=self.settings.ALLOWED_IMAGE_FORMATS,
        )
        digest = sha256_bytes(data)
        paths = self.file_store.save_upload(analysis_id=analysis_id, data=data, extension=validated.extension)
        info = ImageInfo(
            original_filename=validated.safe_filename,
            stored_format=validated.image_format,
            size_bytes=validated.size_bytes,
            width=validated.width,
            height=validated.height,
            sha256=digest,
        )
        return PreparedImage(info=info, paths=paths)
