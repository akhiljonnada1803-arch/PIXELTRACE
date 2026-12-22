from typing import Any
from app.models.schemas import (
    AssessmentCategory,
    EvidenceFusionSummary,
    ForensicFinding,
    ModelOutput,
    SeverityLevel,
    UncertaintyLevel,
)


_AI_POSITIVE_LABELS = {"ai_generated", "ai", "synthetic", "fake"}
_REAL_LABELS = {"real", "authentic", "natural"}
_MANIP_POSITIVE_LABELS = {"manipulated", "tampered", "spliced", "forged", "fake"}


def _normalize_label(label: str | None) -> str:
    return (label or "").strip().lower()


class EvidenceFusionEngine:
    """Central PIXELTRACE evidence fusion engine.

    Combines independent ML detector outputs with traditional forensic indicators
    without blindly averaging scores or double-counting correlated evidence.
    """

    def fuse(
        self,
        ai_result: ModelOutput,
        manipulation_result: ModelOutput,
        forensic_findings: list[ForensicFinding],
    ) -> EvidenceFusionSummary:
        supporting: list[str] = []
        contradictory: list[str] = []
        limitations: list[str] = []
        reasoning: list[str] = []

        # 1. Evaluate AI-generation detector independently
        ai_assessment = self._assess_ai(ai_result, supporting, contradictory, limitations, reasoning)

        # 2. Evaluate manipulation detector independently
        manip_assessment = self._assess_manipulation(
            manipulation_result, supporting, contradictory, limitations, reasoning
        )

        # 3. Group traditional forensic indicators (avoiding double-counting correlated signals)
        compression_group_flagged = False
        forensic_anomaly_groups: set[str] = set()

        for finding in forensic_findings:
            if finding.severity in (SeverityLevel.medium, SeverityLevel.high):
                if finding.module in ("ela", "compression"):
                    if not compression_group_flagged:
                        compression_group_flagged = True
                        forensic_anomaly_groups.add("compression_history")
                        supporting.append(
                            f"[Forensics:compression_history] {finding.indicator_name}: {finding.observed_result}"
                        )
                    else:
                        reasoning.append(
                            f"Correlated indicator '{finding.indicator_name}' grouped under compression_history "
                            "to avoid double-counting."
                        )
                else:
                    forensic_anomaly_groups.add(finding.module)
                    supporting.append(f"[Forensics:{finding.module}] {finding.indicator_name}: {finding.observed_result}")
            elif finding.severity == SeverityLevel.low:
                supporting.append(f"[Forensics:{finding.module}] {finding.indicator_name}: {finding.observed_result}")

        if forensic_anomaly_groups and ai_assessment == AssessmentCategory.inconclusive and manip_assessment == AssessmentCategory.inconclusive:
            reasoning.append(
                "Traditional forensic anomalies were observed, but single or non-ML forensic indicators alone "
                "cannot definitively classify an image as manipulated or AI-generated."
            )

        # 4. Combine into overall assessment & uncertainty
        ai_ok = ai_result.status == "success" and ai_assessment != AssessmentCategory.inconclusive
        manip_ok = manipulation_result.status == "success" and manip_assessment != AssessmentCategory.inconclusive

        if not ai_ok and not manip_ok:
            overall = AssessmentCategory.inconclusive
            uncertainty = UncertaintyLevel.high
            limitations.append("Neither ML detector produced a conclusive prediction.")
            reasoning.append("Overall assessment set to INCONCLUSIVE because ML detection evidence is unavailable or inconclusive.")
        elif ai_assessment == AssessmentCategory.likely_ai_generated and manip_assessment == AssessmentCategory.likely_manipulated:
            overall = AssessmentCategory.likely_ai_generated
            uncertainty = UncertaintyLevel.moderate
            contradictory.append(
                "Both AI-generation and localized manipulation detectors flagged the image; "
                "fully synthetic images may trigger manipulation artifacts."
            )
            reasoning.append("Both detectors flagged anomalies; AI-generation prioritized with moderate uncertainty due to overlap.")
        elif ai_assessment == AssessmentCategory.likely_ai_generated:
            overall = AssessmentCategory.likely_ai_generated
            uncertainty = self._confidence_to_uncertainty(ai_result.confidence, has_conflict=bool(contradictory))
            reasoning.append("AI-generation detector indicates synthetic origin.")
        elif manip_assessment == AssessmentCategory.likely_manipulated:
            overall = AssessmentCategory.likely_manipulated
            uncertainty = self._confidence_to_uncertainty(manipulation_result.confidence, has_conflict=bool(contradictory))
            reasoning.append("Manipulation detector indicates localized tampering.")
        elif ai_assessment == AssessmentCategory.likely_authentic and manip_assessment == AssessmentCategory.likely_authentic:
            if forensic_anomaly_groups:
                overall = AssessmentCategory.inconclusive
                uncertainty = UncertaintyLevel.moderate
                contradictory.append(
                    "ML detectors predict authentic, but traditional forensic modules flagged anomalies."
                )
                reasoning.append("Conflict between authentic ML predictions and forensic anomalies yields INCONCLUSIVE.")
            else:
                overall = AssessmentCategory.likely_authentic
                uncertainty = UncertaintyLevel.low
                reasoning.append("Both ML detectors and traditional forensic checks align with an authentic image.")
        else:
            # One model returned authentic while the other was unavailable/inconclusive
            overall = AssessmentCategory.inconclusive
            uncertainty = UncertaintyLevel.moderate
            limitations.append("Only one of the two detection pipelines produced a definitive result.")
            reasoning.append("Single-pipeline authentic result without the complementary detector yields INCONCLUSIVE.")

        limitations.append(
            "PIXELTRACE assessments are probabilistic forensic indicators and do not constitute definitive legal proof."
        )

        evidence_summary: dict[str, Any] = {
            "ai_detector_status": ai_result.status,
            "manipulation_detector_status": manipulation_result.status,
            "forensic_modules_executed": sorted({f.module for f in forensic_findings}),
            "independent_forensic_anomaly_groups": sorted(forensic_anomaly_groups),
        }

        return EvidenceFusionSummary(
            overall_assessment=overall,
            ai_assessment=ai_assessment,
            manipulation_assessment=manip_assessment,
            uncertainty_level=uncertainty,
            supporting_indicators=supporting,
            contradictory_indicators=contradictory,
            investigation_limitations=limitations,
            reasoning=reasoning,
            evidence_summary=evidence_summary,
        )

    @staticmethod
    def _assess_ai(
        res: ModelOutput,
        supporting: list[str],
        contradictory: list[str],
        limitations: list[str],
        reasoning: list[str],
    ) -> AssessmentCategory:
        if res.status != "success":
            limitations.append(f"AI-generation detector unavailable ({res.error or res.status}).")
            return AssessmentCategory.inconclusive
        label = _normalize_label(res.prediction)
        conf_str = f" (confidence={res.confidence:.2f})" if res.confidence is not None else ""
        if label in _AI_POSITIVE_LABELS:
            if res.confidence is not None and res.confidence < 0.55:
                reasoning.append(f"AI detector score{conf_str} is below decision threshold; marked inconclusive.")
                return AssessmentCategory.inconclusive
            supporting.append(f"[ML:ai_detector] Predicted {res.prediction}{conf_str}")
            return AssessmentCategory.likely_ai_generated
        if label in _REAL_LABELS:
            if res.confidence is not None and res.confidence < 0.55:
                reasoning.append(f"AI detector authentic score{conf_str} is below decision threshold; marked inconclusive.")
                return AssessmentCategory.inconclusive
            supporting.append(f"[ML:ai_detector] Predicted {res.prediction}{conf_str}")
            return AssessmentCategory.likely_authentic
        contradictory.append(f"[ML:ai_detector] Unrecognized or inconclusive prediction '{res.prediction}'.")
        return AssessmentCategory.inconclusive

    @staticmethod
    def _assess_manipulation(
        res: ModelOutput,
        supporting: list[str],
        contradictory: list[str],
        limitations: list[str],
        reasoning: list[str],
    ) -> AssessmentCategory:
        if res.status != "success":
            limitations.append(f"Manipulation detector unavailable ({res.error or res.status}).")
            return AssessmentCategory.inconclusive
        label = _normalize_label(res.prediction)
        conf_str = f" (confidence={res.confidence:.2f})" if res.confidence is not None else ""
        if label in _MANIP_POSITIVE_LABELS:
            if res.confidence is not None and res.confidence < 0.55:
                reasoning.append(f"Manipulation detector score{conf_str} is below decision threshold; marked inconclusive.")
                return AssessmentCategory.inconclusive
            supporting.append(f"[ML:manipulation_detector] Predicted {res.prediction}{conf_str}")
            return AssessmentCategory.likely_manipulated
        if label in _REAL_LABELS:
            if res.confidence is not None and res.confidence < 0.55:
                reasoning.append(
                    f"Manipulation detector authentic score{conf_str} is below decision threshold; marked inconclusive."
                )
                return AssessmentCategory.inconclusive
            supporting.append(f"[ML:manipulation_detector] Predicted {res.prediction}{conf_str}")
            return AssessmentCategory.likely_authentic
        contradictory.append(f"[ML:manipulation_detector] Unrecognized or inconclusive prediction '{res.prediction}'.")
        return AssessmentCategory.inconclusive

    @staticmethod
    def _confidence_to_uncertainty(confidence: float | None, has_conflict: bool) -> UncertaintyLevel:
        if has_conflict or confidence is None:
            return UncertaintyLevel.moderate
        if confidence >= 0.80:
            return UncertaintyLevel.low
        return UncertaintyLevel.moderate
