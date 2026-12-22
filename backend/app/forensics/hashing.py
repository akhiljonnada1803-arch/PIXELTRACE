import hashlib
from pathlib import Path
from app.models.schemas import ForensicFinding, SeverityLevel


def sha256_bytes(data: bytes) -> str:
    """Compute SHA-256 hex digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file on disk."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def analyze_hash(data_or_path: bytes | Path) -> tuple[str, ForensicFinding]:
    """Compute SHA-256 and return a structured forensic integrity finding."""
    digest = sha256_bytes(data_or_path) if isinstance(data_or_path, bytes) else sha256_file(data_or_path)
    finding = ForensicFinding(
        module="hashing",
        indicator_name="SHA-256 Cryptographic Hash",
        observed_result=digest,
        interpretation="Unique cryptographic fingerprint recorded for chain-of-custody and reproducibility.",
        severity=SeverityLevel.info,
        limitations="A hash verifies file integrity after acquisition; it does not indicate authenticity prior to upload.",
        details={"algorithm": "SHA-256", "sha256": digest},
    )
    return digest, finding
