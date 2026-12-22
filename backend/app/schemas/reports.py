from typing import Optional
from pydantic import BaseModel


class ReportMetadata(BaseModel):
    analysis_id: str
    report_path: Optional[str] = None
    generated: bool = False
    disclaimer: str = (
        "VERITAS outputs are probabilistic forensic indicators and do not constitute definitive legal proof."
    )
