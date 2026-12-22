from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


BACKEND_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT = BACKEND_DIR.parent


class Settings(BaseSettings):
    APP_NAME: str = "VERITAS"
    APP_VERSION: str = "0.1.0"
    API_PREFIX: str = "/api"
    MAX_UPLOAD_SIZE_MB: int = 10
    ALLOWED_IMAGE_FORMATS: set[str] = {"JPEG", "PNG"}
    DATA_DIR: Path = REPO_ROOT / "data"
    OUTPUTS_DIR: Path = REPO_ROOT / "outputs"
    REPORTS_DIR: Path = REPO_ROOT / "reports"
    LOG_LEVEL: str = "INFO"

    model_config = SettingsConfigDict(env_file=BACKEND_DIR / ".env", extra="ignore")

    @property
    def max_upload_bytes(self) -> int:
        return self.MAX_UPLOAD_SIZE_MB * 1024 * 1024

    @property
    def db_path(self) -> Path:
        return self.DATA_DIR / "veritas.db"


settings = Settings()
