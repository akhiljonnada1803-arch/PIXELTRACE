from fastapi import APIRouter, Depends, Response
from app.api.dependencies import get_analysis_store, get_report_service
from app.core.exceptions import AnalysisNotFoundError
from app.services.report_service import ReportService
from app.storage.analysis_store import AnalysisStore

router = APIRouter(tags=["reports"])


@router.get("/results/{analysis_id}/report")
def get_analysis_report(
    analysis_id: str,
    analysis_store: AnalysisStore = Depends(get_analysis_store),
    report_service: ReportService = Depends(get_report_service),
) -> Response:
    result = analysis_store.get(analysis_id)
    if not result:
        raise AnalysisNotFoundError(analysis_id)
    pdf_bytes = report_service.generate_pdf(result)
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="veritas-{analysis_id}.pdf"'},
    )
