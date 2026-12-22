from app.core.exceptions import ResourceUnavailableError
from app.schemas.analysis import AnalysisResponse


class ReportService:
    """Generates PDF investigation reports (Phase 4)."""

    def generate_pdf(self, analysis: AnalysisResponse) -> bytes:
        raise ResourceUnavailableError("PDF report generation is not yet implemented (Phase 4).", status_code=501)
