from dataclasses import dataclass
from pathlib import Path
import shutil


@dataclass(frozen=True)
class StoredImagePaths:
    original_path: Path
    working_path: Path


class FileStore:
    def __init__(self, base_dir: Path) -> None:
        self.uploads_dir = base_dir / "uploads"
        self.uploads_dir.mkdir(parents=True, exist_ok=True)

    def save_upload(self, analysis_id: str, data: bytes, extension: str) -> StoredImagePaths:
        target_dir = (self.uploads_dir / analysis_id).resolve()
        # Ensure target stays strictly inside uploads_dir.
        if self.uploads_dir.resolve() not in target_dir.parents:
            raise ValueError("Invalid analysis directory.")
        target_dir.mkdir(parents=True, exist_ok=True)

        original_path = target_dir / f"original{extension}"
        working_path = target_dir / f"working{extension}"
        original_path.write_bytes(data)
        shutil.copyfile(original_path, working_path)
        return StoredImagePaths(original_path=original_path, working_path=working_path)
