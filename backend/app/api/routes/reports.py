from fastapi import APIRouter, Depends, Response
from app.api.dependencies import get_analysis_store, get_report_service
from app.core.exceptions import AnalysisNotFoundError, ResourceUnavailableError
from app.core.security import validate_analysis_id
from app.models.schemas import AnalysisStatus
from app.services.report_service import ReportService
from app.storage.analysis_store import AnalysisStore

router = APIRouter(tags=["reports"])


@router.get("/analysis/{analysis_id}/report")
@router.get("/results/{analysis_id}/report", include_in_schema=False)
def get_analysis_report(
    analysis_id: str,
    analysis_store: AnalysisStore = Depends(get_analysis_store),
    report_service: ReportService = Depends(get_report_service),
) -> Response:
    validate_analysis_id(analysis_id)
    result = analysis_store.get(analysis_id)
    if not result:
        raise AnalysisNotFoundError(analysis_id)
    if result.status == AnalysisStatus.processing:
        raise ResourceUnavailableError("Analysis is still in progress; report is not ready yet.", status_code=409)
    report_path, pdf_bytes = report_service.generate_pdf(result)
    analysis_store.record_report(
        analysis_id=analysis_id,
        report_path=report_path.name,
        file_size_bytes=len(pdf_bytes),
    )
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="pixeltrace-{analysis_id}.pdf"'},
    )
