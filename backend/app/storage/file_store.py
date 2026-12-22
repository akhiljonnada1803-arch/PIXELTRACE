from dataclasses import dataclass
from pathlib import Path
import shutil
from app.core.security import validate_analysis_id


@dataclass(frozen=True)
class StoredImagePaths:
    original_path: Path
    working_path: Path


class FileStore:
    def __init__(self, base_dir: Path) -> None:
        self.uploads_dir = base_dir / "uploads"
        self.uploads_dir.mkdir(parents=True, exist_ok=True)

    def save_upload(self, analysis_id: str, data: bytes, extension: str) -> StoredImagePaths:
        validate_analysis_id(analysis_id)
        target_dir = (self.uploads_dir / analysis_id).resolve()
        if self.uploads_dir.resolve() not in target_dir.parents:
            raise ValueError("Invalid analysis directory.")
        target_dir.mkdir(parents=True, exist_ok=True)

        original_path = target_dir / f"original{extension}"
        working_path = target_dir / f"working{extension}"
        original_path.write_bytes(data)
        shutil.copyfile(original_path, working_path)
        return StoredImagePaths(original_path=original_path, working_path=working_path)

    def cleanup_working_copy(self, paths: StoredImagePaths) -> None:
        """Remove temporary working copy after analysis while preserving original evidence."""
        if paths.working_path.is_file():
            paths.working_path.unlink(missing_ok=True)
