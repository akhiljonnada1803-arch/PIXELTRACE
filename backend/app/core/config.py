from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


BACKEND_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT = BACKEND_DIR.parent


class Settings(BaseSettings):
    APP_NAME: str = "PIXELTRACE"
    APP_VERSION: str = "1.0.0"
    API_PREFIX: str = "/api"
    MAX_UPLOAD_SIZE_MB: int = 15
    MAX_IMAGE_PIXELS: int = 25_000_000
    RETENTION_DAYS: int = 30  # 0 disables automatic expiration
    MODEL_DEVICE: str = "auto"  # "auto", "cpu", or "cuda"
    ALLOWED_IMAGE_FORMATS: set[str] = {"JPEG", "PNG"}
    CORS_ORIGINS: list[str] = [
        "http://localhost:3000",
        "http://localhost:5173",
        "http://127.0.0.1:3000",
        "http://127.0.0.1:5173",
    ]
    # Optional comma-separated production frontend origin(s), e.g. https://your-app.vercel.app
    FRONTEND_ORIGIN: str | None = None
    # Optional regex for preview deployments, e.g. ^https://your-app-[a-z0-9-]+\.vercel\.app$
    CORS_ORIGIN_REGEX: str | None = None
    DATA_DIR: Path = REPO_ROOT / "data"
    OUTPUTS_DIR: Path = REPO_ROOT / "outputs"
    REPORTS_DIR: Path = REPO_ROOT / "reports"
    MODELS_DIR: Path = REPO_ROOT / "models"
    LOG_LEVEL: str = "INFO"

    model_config = SettingsConfigDict(env_file=BACKEND_DIR / ".env", extra="ignore")

    @property
    def cors_origins_list(self) -> list[str]:
        origins: list[str] = []
        for raw in self.CORS_ORIGINS:
            cleaned = raw.strip().rstrip("/")
            if cleaned and cleaned not in origins:
                origins.append(cleaned)
        if self.FRONTEND_ORIGIN:
            for item in self.FRONTEND_ORIGIN.split(","):
                cleaned = item.strip().rstrip("/")
                if cleaned and cleaned not in origins:
                    origins.append(cleaned)
        return origins

    @property
    def max_upload_bytes(self) -> int:
        return self.MAX_UPLOAD_SIZE_MB * 1024 * 1024

    @property
    def db_path(self) -> Path:
        return self.DATA_DIR / "pixeltrace.db"

    @property
    def database_url(self) -> str:
        return f"sqlite:///{self.db_path.as_posix()}"


settings = Settings()
