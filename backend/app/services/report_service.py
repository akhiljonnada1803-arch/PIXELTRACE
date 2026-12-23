import io
import os
from pathlib import Path
import threading
from xml.sax.saxutils import escape as xml_escape
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image as RLImage, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from app.core.config import Settings
from app.models.schemas import AnalysisResponse

_PDF_MAX_IMAGE_SIDE = 1000


class ReportService:
    """Generates downloadable PDF digital forensic investigation reports using ReportLab."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.settings.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    @staticmethod
    def _embed_image(img_path: Path) -> io.BytesIO:
        """Resize oversized visualization PNGs to print resolution JPEG for fast, compact PDFs."""
        with PILImage.open(img_path) as im:
            rgb = im.convert("RGB")
            if max(rgb.size) > _PDF_MAX_IMAGE_SIDE:
                rgb.thumbnail((_PDF_MAX_IMAGE_SIDE, _PDF_MAX_IMAGE_SIDE), PILImage.Resampling.LANCZOS)
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=85, optimize=True)
        buf.seek(0)
        return buf

    def generate_pdf(self, analysis: AnalysisResponse) -> tuple[Path, bytes]:
        report_path = self.settings.REPORTS_DIR / f"pixeltrace-{analysis.analysis_id}.pdf"
        with self._lock:
            if report_path.is_file() and report_path.stat().st_size > 0:
                return report_path, report_path.read_bytes()

            styles = getSampleStyleSheet()
            title_style = ParagraphStyle(
                "PixelTraceTitle",
                parent=styles["Heading1"],
                fontSize=18,
                textColor=colors.HexColor("#0F172A"),
                spaceAfter=6,
            )
            section_style = ParagraphStyle(
                "PixelTraceSection",
                parent=styles["Heading2"],
                fontSize=12,
                textColor=colors.HexColor("#1E3A8A"),
                spaceBefore=12,
                spaceAfter=6,
            )
            body_style = styles["BodyText"]
            small_style = ParagraphStyle("Small", parent=body_style, fontSize=8.5, leading=11)

            story = []
            story.append(Paragraph("PIXELTRACE — Digital Image Forensic Investigation Report", title_style))
            story.append(
                Paragraph(
                    f"<b>Investigation ID:</b> {xml_escape(analysis.analysis_id)} &nbsp;|&nbsp; "
                    f"<b>Created:</b> {xml_escape(analysis.created_at)} &nbsp;|&nbsp; "
                    f"<b>Status:</b> {xml_escape(analysis.status.value.upper())}",
                    small_style,
                )
            )
            story.append(Spacer(1, 10))

            # Executive Assessment
            story.append(Paragraph("1. Evidence Fusion Assessment &amp; Conclusion", section_style))
            fusion_data = [
                ["Overall Assessment", analysis.overall_assessment.value.upper()],
                ["AI-Generation Assessment", analysis.ai_assessment.value.upper()],
                ["Manipulation Assessment", analysis.manipulation_assessment.value.upper()],
                ["Uncertainty Level", analysis.uncertainty_level.value.upper()],
            ]
            story.append(self._styled_table(fusion_data, [2.2 * inch, 4.3 * inch]))
            story.append(Spacer(1, 6))
            for reason in analysis.evidence_fusion.reasoning:
                story.append(Paragraph(f"• {xml_escape(reason)}", body_style))

            # Image Information
            story.append(Paragraph("2. Image Information &amp; Cryptographic Integrity", section_style))
            if analysis.image_info:
                info = analysis.image_info
                img_rows = [
                    ["Original Filename", info.original_filename],
                    ["Format / Dimensions", f"{info.stored_format} — {info.width} x {info.height} px"],
                    ["File Size", f"{info.size_bytes} bytes"],
                    ["Color Mode / Profile", f"{info.color_mode} / {info.color_profile or 'None'}"],
                    ["SHA-256 Hash", info.sha256],
                ]
                story.append(self._styled_table(img_rows, [2.2 * inch, 4.3 * inch]))

            # Model Detection Results
            story.append(Paragraph("3. AI &amp; Manipulation Model Results", section_style))
            model_rows = [
                ["Pipeline", "Model", "Status", "Prediction", "Confidence", "Time (ms)"],
                [
                    "AI Generation",
                    f"{analysis.ai_detection.model_name} ({analysis.ai_detection.model_version})",
                    analysis.ai_detection.status,
                    analysis.ai_detection.prediction or "N/A",
                    f"{analysis.ai_detection.confidence:.3f}" if analysis.ai_detection.confidence is not None else "N/A",
                    str(analysis.ai_detection.processing_time_ms),
                ],
                [
                    "Manipulation",
                    f"{analysis.manipulation_detection.model_name} ({analysis.manipulation_detection.model_version})",
                    analysis.manipulation_detection.status,
                    analysis.manipulation_detection.prediction or "N/A",
                    (
                        f"{analysis.manipulation_detection.confidence:.3f}"
                        if analysis.manipulation_detection.confidence is not None
                        else "N/A"
                    ),
                    str(analysis.manipulation_detection.processing_time_ms),
                ],
            ]
            story.append(
                self._styled_table(
                    model_rows,
                    [1.0 * inch, 1.8 * inch, 0.85 * inch, 1.0 * inch, 0.9 * inch, 0.95 * inch],
                    header=True,
                )
            )

            # Traditional Forensic Findings
            story.append(Paragraph("4. Traditional Digital Forensic Findings", section_style))
            forensic_rows = [["Indicator", "Observed Result", "Severity", "Interpretation"]]
            for f in analysis.forensic_findings:
                forensic_rows.append(
                    [
                        Paragraph(xml_escape(f.indicator_name), small_style),
                        Paragraph(xml_escape(f.observed_result), small_style),
                        f.severity.value.upper(),
                        Paragraph(xml_escape(f.interpretation), small_style),
                    ]
                )
            story.append(self._styled_table(forensic_rows, [1.4 * inch, 2.0 * inch, 0.7 * inch, 2.4 * inch], header=True))

            # Visualizations
            visual_items: list[tuple[str, Path]] = []
            for label, key in (
                ("Highlighted Suspicious Regions", "manipulation_highlight"),
                ("Manipulation Localization Heatmap", "manipulation_heatmap"),
                ("Error Level Analysis (ELA) Map", "ela"),
                ("Noise Residual Map", "noise"),
            ):
                rel = analysis.artifacts.get(key)
                if rel:
                    candidate = (self.settings.OUTPUTS_DIR / rel).resolve()
                    if candidate.is_file():
                        visual_items.append((label, candidate))

            if visual_items:
                story.append(Paragraph("5. Forensic Visualizations", section_style))
                for label, img_path in visual_items:
                    story.append(Paragraph(f"<b>{xml_escape(label)}</b>", small_style))
                    story.append(
                        RLImage(self._embed_image(img_path), width=3.5 * inch, height=2.2 * inch, kind="proportional")
                    )
                    story.append(Spacer(1, 6))

            # Limitations & Disclaimer
            story.append(Paragraph("6. Investigation Limitations &amp; Disclaimer", section_style))
            for lim in analysis.evidence_fusion.investigation_limitations:
                story.append(Paragraph(f"• {xml_escape(lim)}", small_style))
            story.append(Spacer(1, 6))
            story.append(
                Paragraph(
                    "<b>Disclaimer:</b> This report is generated by PIXELTRACE for investigative triage and technical "
                    "support only. Automated forensic indicators and machine learning outputs are probabilistic and do not "
                    "constitute legal certification or definitive proof of authenticity or tampering.",
                    small_style,
                )
            )

            tmp_path = self.settings.REPORTS_DIR / f".pixeltrace-{analysis.analysis_id}.{threading.get_ident()}.tmp.pdf"
            try:
                doc = SimpleDocTemplate(str(tmp_path), pagesize=A4, title=f"PIXELTRACE Report {analysis.analysis_id}")
                doc.build(story)
                os.replace(tmp_path, report_path)
            finally:
                if tmp_path.exists():
                    tmp_path.unlink(missing_ok=True)
            return report_path, report_path.read_bytes()

    @staticmethod
    def _styled_table(data: list[list], col_widths: list[float], header: bool = False) -> Table:
        table = Table(data, colWidths=col_widths, repeatRows=1 if header else 0)
        style_cmds = [
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("FONTSIZE", (0, 0), (-1, -1), 8.5),
            ("LEFTPADDING", (0, 0), (-1, -1), 5),
            ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]
        if header:
            style_cmds.extend(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ]
            )
        else:
            style_cmds.append(("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F1F5F9")))
        table.setStyle(TableStyle(style_cmds))
        return table
