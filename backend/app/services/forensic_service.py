from dataclasses import dataclass
from pathlib import Path
from typing import Any
from app.core.config import Settings
from app.forensics.compression import analyze_compression
from app.forensics.ela import analyze_ela
from app.forensics.hashing import analyze_hash
from app.forensics.metadata import extract_metadata
from app.forensics.noise import analyze_noise
from app.models.schemas import ForensicFinding


@dataclass
class ForensicBundle:
    metadata: dict[str, Any]
    findings: list[ForensicFinding]
    artifacts: dict[str, str]


class ForensicService:
    """Runs all traditional digital forensic modules independently."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def analyze(self, image_path: Path, analysis_id: str) -> ForensicBundle:
        findings: list[ForensicFinding] = []
        artifacts: dict[str, str] = {}

        _, hash_finding = analyze_hash(image_path)
        findings.append(hash_finding)

        metadata_payload, metadata_findings = extract_metadata(image_path)
        findings.extend(metadata_findings)

        ela_finding = analyze_ela(
            image_path=image_path,
            analysis_id=analysis_id,
            outputs_dir=self.settings.OUTPUTS_DIR,
        )
        findings.append(ela_finding)
        if ela_finding.artifact_path:
            artifacts["ela"] = ela_finding.artifact_path

        noise_finding = analyze_noise(
            image_path=image_path,
            analysis_id=analysis_id,
            outputs_dir=self.settings.OUTPUTS_DIR,
        )
        findings.append(noise_finding)
        if noise_finding.artifact_path:
            artifacts["noise"] = noise_finding.artifact_path
        extra_noise_artifacts = noise_finding.details.get("artifacts")
        if isinstance(extra_noise_artifacts, dict):
            for key, rel in extra_noise_artifacts.items():
                if isinstance(key, str) and isinstance(rel, str):
                    artifacts[key] = rel

        compression_finding = analyze_compression(image_path)
        findings.append(compression_finding)

        return ForensicBundle(metadata=metadata_payload, findings=findings, artifacts=artifacts)
