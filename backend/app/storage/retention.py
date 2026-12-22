from datetime import datetime, timedelta, timezone
from pathlib import Path
import shutil
from sqlalchemy import select
from app.core.config import Settings
from app.core.security import resolve_safe_path, validate_analysis_id
from app.models.database import InvestigationRecord
from app.models.schemas import AnalysisStatus
from app.storage.analysis_store import AnalysisStore


class RetentionService:
    """Safely purges expired, non-active investigations and their stored files."""

    def __init__(self, settings: Settings, analysis_store: AnalysisStore) -> None:
        self.settings = settings
        self.analysis_store = analysis_store

    def purge_expired(self, retention_days: int | None = None) -> int:
        days = self.settings.RETENTION_DAYS if retention_days is None else retention_days
        if days <= 0:
            return 0

        cutoff = datetime.now(timezone.utc) - timedelta(days=days)
        purged = 0

        with self.analysis_store.SessionLocal() as session:
            stmt = select(InvestigationRecord).where(
                InvestigationRecord.status != AnalysisStatus.processing.value,
                InvestigationRecord.created_at < cutoff,
            )
            expired = session.execute(stmt).scalars().all()
            for inv in expired:
                aid = inv.analysis_id
                self._delete_artifacts(aid)
                session.delete(inv)
                purged += 1
            session.commit()
        return purged

    def _delete_artifacts(self, analysis_id: str) -> None:
        validate_analysis_id(analysis_id)
        for base_dir in (self.settings.DATA_DIR / "uploads", self.settings.OUTPUTS_DIR):
            if base_dir.exists():
                target = resolve_safe_path(base_dir, analysis_id)
                if target.is_dir():
                    shutil.rmtree(target, ignore_errors=True)

        if self.settings.REPORTS_DIR.exists():
            pdf_target = resolve_safe_path(self.settings.REPORTS_DIR, f"pixeltrace-{analysis_id}.pdf")
            if pdf_target.is_file():
                pdf_target.unlink(missing_ok=True)
