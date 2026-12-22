from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse


class PixelTraceError(Exception):
    def __init__(self, message: str, status_code: int = 400, code: str = "pixeltrace_error") -> None:
        self.message = message
        self.status_code = status_code
        self.code = code
        super().__init__(message)


# Backwards-compatible alias
VeritasError = PixelTraceError


class InvalidImageError(PixelTraceError):
    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=400, code="invalid_image")


class PayloadTooLargeError(PixelTraceError):
    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=413, code="payload_too_large")


class AnalysisNotFoundError(PixelTraceError):
    def __init__(self, analysis_id: str) -> None:
        super().__init__(f"Analysis '{analysis_id}' not found.", status_code=404, code="analysis_not_found")


class ResourceUnavailableError(PixelTraceError):
    def __init__(self, message: str, status_code: int = 501) -> None:
        super().__init__(message, status_code=status_code, code="resource_unavailable")


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(PixelTraceError)
    async def _pixeltrace_error_handler(_: Request, exc: PixelTraceError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": {"code": exc.code, "message": exc.message}},
        )

    @app.exception_handler(Exception)
    async def _unhandled_error_handler(_: Request, __: Exception) -> JSONResponse:
        # Never leak internal stack traces or server paths in API responses.
        return JSONResponse(
            status_code=500,
            content={"error": {"code": "internal_error", "message": "An internal processing error occurred."}},
        )
