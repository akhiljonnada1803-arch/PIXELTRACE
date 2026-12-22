import sqlite3
from pathlib import Path
from typing import Optional
from app.schemas.analysis import AnalysisResponse


class AnalysisStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS analyses (
                    analysis_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    result_json TEXT NOT NULL
                )
                """
            )

    def save(self, result: AnalysisResponse) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO analyses (analysis_id, created_at, result_json) VALUES (?, ?, ?)",
                (result.analysis_id, result.created_at, result.model_dump_json()),
            )

    def get(self, analysis_id: str) -> Optional[AnalysisResponse]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT result_json FROM analyses WHERE analysis_id = ?",
                (analysis_id,),
            ).fetchone()
        if not row:
            return None
        return AnalysisResponse.model_validate_json(row[0])
