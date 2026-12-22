from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse


class VeritasError(Exception):
    def __init__(self, message: str, status_code: int = 400, code: str = "veritas_error") -> None:
        self.message = message
        self.status_code = status_code
        self.code = code
        super().__init__(message)


class InvalidImageError(VeritasError):
    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=400, code="invalid_image")


class PayloadTooLargeError(VeritasError):
    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=413, code="payload_too_large")


class AnalysisNotFoundError(VeritasError):
    def __init__(self, analysis_id: str) -> None:
        super().__init__(f"Analysis '{analysis_id}' not found.", status_code=404, code="analysis_not_found")


class ResourceUnavailableError(VeritasError):
    def __init__(self, message: str, status_code: int = 501) -> None:
        super().__init__(message, status_code=status_code, code="resource_unavailable")


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(VeritasError)
    async def _veritas_error_handler(_: Request, exc: VeritasError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": {"code": exc.code, "message": exc.message}},
        )
