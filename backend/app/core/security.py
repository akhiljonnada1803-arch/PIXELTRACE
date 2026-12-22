import re
from pathlib import Path
from app.core.exceptions import InvalidImageError


_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")


def sanitize_filename(filename: str | None) -> str:
    """Strip directory components and unsafe characters from uploaded filenames."""
    base = Path(filename or "upload").name
    cleaned = _SAFE_NAME_RE.sub("_", base).strip("._")
    return cleaned[:100] or "upload"


def validate_analysis_id(analysis_id: str) -> str:
    """Ensure analysis_id contains only safe characters to prevent path traversal."""
    if not _SAFE_ID_RE.match(analysis_id):
        raise InvalidImageError("Invalid analysis identifier format.")
    return analysis_id


def resolve_safe_path(base_dir: Path, relative_path: str) -> Path:
    """Resolve a relative path strictly inside base_dir, rejecting traversal attempts."""
    base_resolved = base_dir.resolve()
    candidate = (base_resolved / relative_path).resolve()
    if base_resolved not in candidate.parents and candidate != base_resolved:
        raise InvalidImageError("Access outside managed storage directory is forbidden.")
    return candidate
