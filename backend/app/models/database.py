from datetime import datetime, timezone
from pathlib import Path
from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, Text, create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship, sessionmaker


class Base(DeclarativeBase):
    pass


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class InvestigationRecord(Base):
    __tablename__ = "investigations"

    analysis_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    overall_assessment: Mapped[str] = mapped_column(String(32), nullable=False)
    ai_assessment: Mapped[str] = mapped_column(String(32), nullable=False)
    manipulation_assessment: Mapped[str] = mapped_column(String(32), nullable=False)
    uncertainty_level: Mapped[str] = mapped_column(String(16), nullable=False)
    progress_percent: Mapped[int] = mapped_column(Integer, default=100)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)

    image_metadata: Mapped["ImageMetadataRecord | None"] = relationship(
        back_populates="investigation", cascade="all, delete-orphan", uselist=False
    )
    model_predictions: Mapped[list["ModelPredictionRecord"]] = relationship(
        back_populates="investigation", cascade="all, delete-orphan"
    )
    forensic_findings: Mapped[list["ForensicFindingRecord"]] = relationship(
        back_populates="investigation", cascade="all, delete-orphan"
    )
    fusion_result: Mapped["EvidenceFusionRecord | None"] = relationship(
        back_populates="investigation", cascade="all, delete-orphan", uselist=False
    )
    reports: Mapped[list["ReportRecord"]] = relationship(
        back_populates="investigation", cascade="all, delete-orphan"
    )


class ImageMetadataRecord(Base):
    __tablename__ = "image_metadata"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    analysis_id: Mapped[str] = mapped_column(ForeignKey("investigations.analysis_id", ondelete="CASCADE"), unique=True)
    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    stored_format: Mapped[str] = mapped_column(String(16), nullable=False)
    size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    width: Mapped[int] = mapped_column(Integer, nullable=False)
    height: Mapped[int] = mapped_column(Integer, nullable=False)
    color_mode: Mapped[str] = mapped_column(String(32), nullable=False)
    color_profile: Mapped[str | None] = mapped_column(String(128), nullable=True)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    exif_json: Mapped[str] = mapped_column(Text, default="{}")

    investigation: Mapped["InvestigationRecord"] = relationship(back_populates="image_metadata")


class ModelPredictionRecord(Base):
    __tablename__ = "model_predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    analysis_id: Mapped[str] = mapped_column(ForeignKey("investigations.analysis_id", ondelete="CASCADE"), index=True)
    task: Mapped[str] = mapped_column(String(64), nullable=False)
    model_name: Mapped[str] = mapped_column(String(128), nullable=False)
    model_version: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    prediction: Mapped[str | None] = mapped_column(String(64), nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    processing_time_ms: Mapped[int] = mapped_column(Integer, default=0)
    localization_available: Mapped[bool] = mapped_column(Boolean, default=False)
    mask_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    heatmap_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    modification_regions_json: Mapped[str] = mapped_column(Text, default="[]")
    error: Mapped[str | None] = mapped_column(Text, nullable=True)

    investigation: Mapped["InvestigationRecord"] = relationship(back_populates="model_predictions")


class ForensicFindingRecord(Base):
    __tablename__ = "forensic_findings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    analysis_id: Mapped[str] = mapped_column(ForeignKey("investigations.analysis_id", ondelete="CASCADE"), index=True)
    module: Mapped[str] = mapped_column(String(64), nullable=False)
    indicator_name: Mapped[str] = mapped_column(String(128), nullable=False)
    observed_result: Mapped[str] = mapped_column(Text, nullable=False)
    interpretation: Mapped[str] = mapped_column(Text, nullable=False)
    severity: Mapped[str] = mapped_column(String(16), nullable=False)
    limitations: Mapped[str] = mapped_column(Text, nullable=False)
    artifact_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    details_json: Mapped[str] = mapped_column(Text, default="{}")

    investigation: Mapped["InvestigationRecord"] = relationship(back_populates="forensic_findings")


class EvidenceFusionRecord(Base):
    __tablename__ = "evidence_fusion_results"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    analysis_id: Mapped[str] = mapped_column(ForeignKey("investigations.analysis_id", ondelete="CASCADE"), unique=True)
    overall_assessment: Mapped[str] = mapped_column(String(32), nullable=False)
    ai_assessment: Mapped[str] = mapped_column(String(32), nullable=False)
    manipulation_assessment: Mapped[str] = mapped_column(String(32), nullable=False)
    uncertainty_level: Mapped[str] = mapped_column(String(16), nullable=False)
    evidence_summary_json: Mapped[str] = mapped_column(Text, default="{}")
    supporting_indicators_json: Mapped[str] = mapped_column(Text, default="[]")
    contradictory_indicators_json: Mapped[str] = mapped_column(Text, default="[]")
    limitations_json: Mapped[str] = mapped_column(Text, default="[]")
    reasoning_json: Mapped[str] = mapped_column(Text, default="[]")

    investigation: Mapped["InvestigationRecord"] = relationship(back_populates="fusion_result")


class ReportRecord(Base):
    __tablename__ = "report_records"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    analysis_id: Mapped[str] = mapped_column(ForeignKey("investigations.analysis_id", ondelete="CASCADE"), index=True)
    report_path: Mapped[str] = mapped_column(String(512), nullable=False)
    generated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    file_size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)

    investigation: Mapped["InvestigationRecord"] = relationship(back_populates="reports")


def create_db_engine(db_path: Path) -> Engine:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(
        f"sqlite:///{db_path.as_posix()}",
        connect_args={"check_same_thread": False, "timeout": 30.0},
    )

    @event.listens_for(engine, "connect")
    def _set_sqlite_pragmas(dbapi_conn, _connection_record) -> None:
        cursor = dbapi_conn.cursor()
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(engine)
    # Safe lightweight migration for existing SQLite files lacking modification_regions_json.
    with engine.begin() as conn:
        cols = [row[1] for row in conn.exec_driver_sql("PRAGMA table_info(model_predictions)").fetchall()]
        if "modification_regions_json" not in cols:
            conn.exec_driver_sql(
                "ALTER TABLE model_predictions ADD COLUMN modification_regions_json TEXT DEFAULT '[]'"
            )
    return engine


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
