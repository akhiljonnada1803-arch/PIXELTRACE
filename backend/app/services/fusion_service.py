from typing import Any
from app.schemas.common import AssessmentCategory
from app.schemas.models import ModelOutput


class FusionService:
    """Combines detector and forensic outputs without averaging uncalibrated scores."""

    def fuse(
        self,
        ai_result: ModelOutput,
        manipulation_result: ModelOutput,
        evidence_summary: dict[str, Any],
    ) -> tuple[AssessmentCategory, dict[str, Any]]:
        # shortcut: Phase 1 fusion handles unavailable models; calibration & conflict rules land in Phase 3.
        reasons: list[str] = []
        if ai_result.status != "success":
            reasons.append("AI-generation detector unavailable.")
        if manipulation_result.status != "success":
            reasons.append("Manipulation detector unavailable.")

        if ai_result.status != "success" and manipulation_result.status != "success":
            assessment = AssessmentCategory.inconclusive
        else:
            assessment = AssessmentCategory.inconclusive
            reasons.append("Full fusion calibration pending Phase 3.")

        return assessment, {
            **evidence_summary,
            "fusion_reasoning": reasons,
        }
