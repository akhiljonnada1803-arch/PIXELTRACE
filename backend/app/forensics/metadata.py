from pathlib import Path
from typing import Any
from PIL import ExifTags, Image
from app.models.schemas import ForensicFinding, SeverityLevel


_EDITING_SOFTWARE_KEYWORDS = (
    "photoshop",
    "gimp",
    "lightroom",
    "affinity",
    "snapseed",
    "picsart",
    "canva",
    "pixelmator",
    "midjourney",
    "stable diffusion",
    "dall-e",
    "firefly",
)


def _safe_exif_value(value: Any) -> Any:
    if isinstance(value, bytes):
        try:
            return value.decode("utf-8", errors="replace").strip("\x00")
        except Exception:
            return f"<bytes:{len(value)}>"
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def extract_metadata(image_path: Path) -> tuple[dict[str, Any], list[ForensicFinding]]:
    """Extract EXIF, dimensions, color mode, and ICC profile with structured forensic findings."""
    findings: list[ForensicFinding] = []
    with Image.open(image_path) as img:
        fmt = (img.format or "UNKNOWN").upper()
        width, height = img.size
        color_mode = img.mode
        icc_profile = img.info.get("icc_profile")
        color_profile = f"ICC profile present ({len(icc_profile)} bytes)" if icc_profile else "No embedded ICC profile"

        raw_exif = img.getexif()
        exif_dict: dict[str, Any] = {}
        for tag_id, val in raw_exif.items():
            tag_name = str(ExifTags.TAGS.get(tag_id, tag_id))
            exif_dict[tag_name] = _safe_exif_value(val)

        # Check GPS IFD presence without exposing sensitive coordinates unnecessarily
        has_gps = False
        try:
            gps_ifd = raw_exif.get_ifd(0x8825)
            has_gps = bool(gps_ifd)
        except Exception:
            has_gps = False

    camera_make = exif_dict.get("Make")
    camera_model = exif_dict.get("Model")
    software = exif_dict.get("Software")
    datetime_orig = exif_dict.get("DateTimeOriginal") or exif_dict.get("DateTime")

    metadata_payload: dict[str, Any] = {
        "format": fmt,
        "width": width,
        "height": height,
        "megapixels": round((width * height) / 1_000_000, 3),
        "color_mode": color_mode,
        "color_profile": color_profile,
        "has_exif": bool(exif_dict),
        "exif_tag_count": len(exif_dict),
        "camera_make": camera_make,
        "camera_model": camera_model,
        "software": software,
        "datetime": datetime_orig,
        "has_gps": has_gps,
        "exif_tags": exif_dict,
    }

    # Finding 1: Dimensions & Color Profile
    findings.append(
        ForensicFinding(
            module="metadata",
            indicator_name="Image Dimensions & Color Profile",
            observed_result=f"{width}x{height} ({fmt}), mode={color_mode}, {color_profile}",
            interpretation="Baseline container geometry and color space characteristics extracted.",
            severity=SeverityLevel.info,
            limitations="Standard dimensions or color profiles alone do not distinguish authentic from synthetic images.",
            details={
                "width": width,
                "height": height,
                "format": fmt,
                "color_mode": color_mode,
                "color_profile": color_profile,
            },
        )
    )

    # Finding 2: EXIF Presence & Camera Provenance
    if not exif_dict:
        findings.append(
            ForensicFinding(
                module="metadata",
                indicator_name="EXIF Metadata Presence",
                observed_result="No EXIF metadata tags found.",
                interpretation="Missing EXIF metadata is common in AI-generated images, screenshots, and web-recompressed uploads.",
                severity=SeverityLevel.low,
                limitations="Social media platforms, messaging apps, and privacy tools routinely strip EXIF from authentic photos.",
                details={"has_exif": False},
            )
        )
    else:
        cam_desc = f"{camera_make or 'Unknown'} {camera_model or ''}".strip()
        findings.append(
            ForensicFinding(
                module="metadata",
                indicator_name="EXIF Metadata & Camera Provenance",
                observed_result=f"{len(exif_dict)} EXIF tags present; Camera={cam_desc}; Timestamp={datetime_orig or 'N/A'}",
                interpretation="Embedded camera metadata is present, which provides supporting provenance context.",
                severity=SeverityLevel.info,
                limitations="EXIF tags can be forged, copied, or altered using metadata editors and must not be treated as proof.",
                details={"camera": cam_desc, "datetime": datetime_orig, "has_gps": has_gps},
            )
        )

    # Finding 3: Editing / Generation Software Tag
    if software:
        sw_lower = str(software).lower()
        is_editor = any(kw in sw_lower for kw in _EDITING_SOFTWARE_KEYWORDS)
        findings.append(
            ForensicFinding(
                module="metadata",
                indicator_name="Software Signature in Metadata",
                observed_result=f"Software tag: {software}",
                interpretation=(
                    "Known image-editing or generative software signature detected in metadata."
                    if is_editor
                    else "Software tag present in metadata."
                ),
                severity=SeverityLevel.medium if is_editor else SeverityLevel.info,
                limitations="Software tags may reflect benign post-processing (resizing/color grading) or can be stripped/spoofed.",
                details={"software": str(software), "editing_keyword_match": is_editor},
            )
        )

    return metadata_payload, findings
