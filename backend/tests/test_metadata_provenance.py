"""Dedicated unit & fusion tests for C2PA, XMP, and PNG chunk metadata provenance."""

import io
from pathlib import Path
from PIL import Image, PngImagePlugin
import pytest

from app.forensics.metadata import extract_metadata
from app.models.schemas import AssessmentCategory, ModelOutput, UncertaintyLevel
from app.services.evidence_fusion import EvidenceFusionEngine

REPO_ROOT = Path(__file__).resolve().parents[2]


def _build_jpeg_with_xmp(xmp_xml: str) -> bytes:
    """Create a minimal JPEG containing an APP1 XMP segment."""
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), (100, 120, 140)).save(buf, format="JPEG", quality=90)
    raw = buf.getvalue()
    payload = b"http://ns.adobe.com/xap/1.0/\x00" + xmp_xml.encode("utf-8")
    seg_len = len(payload) + 2
    app1 = b"\xff\xe1" + seg_len.to_bytes(2, "big") + payload
    return raw[:2] + app1 + raw[2:]


def test_png_text_chunk_ai_provenance_detected(tmp_path: Path) -> None:
    png_path = tmp_path / "sd_sample.png"
    meta = PngImagePlugin.PngInfo()
    meta.add_text("parameters", "portrait photo\nSteps: 20, Model: sdxl_base, ComfyUI")
    Image.new("RGB", (32, 32), (80, 90, 100)).save(png_path, format="PNG", pnginfo=meta)

    payload, findings = extract_metadata(png_path)
    cm = payload["container_metadata"]
    assert cm["present"] is True
    assert "parameters" in cm["text_keys"]
    assert "comfyui" in cm["ai_generator_hints"]
    assert "sdxl" in cm["ai_generator_hints"]

    xmp_findings = [f for f in findings if f.indicator_name == "XMP & Container Metadata Provenance"]
    assert len(xmp_findings) == 1
    assert xmp_findings[0].severity.value == "medium"


def test_jpeg_app1_xmp_digital_source_type_detected(tmp_path: Path) -> None:
    xmp = (
        '<x:xmpmeta xmlns:x="adobe:ns:meta/">'
        '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        '<rdf:Description xmlns:Iptc4xmpExt="http://iptc.org/std/Iptc4xmpExt/2008-02-29/">'
        "<Iptc4xmpExt:DigitalSourceType>"
        "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia"
        "</Iptc4xmpExt:DigitalSourceType>"
        "</rdf:Description></rdf:RDF></x:xmpmeta>"
    )
    jpg_path = tmp_path / "xmp_ai.jpg"
    jpg_path.write_bytes(_build_jpeg_with_xmp(xmp))

    payload, findings = extract_metadata(jpg_path)
    cm = payload["container_metadata"]
    assert cm["present"] is True
    assert cm["has_ai_source_type"] is True
    assert "trainedAlgorithmicMedia" in cm["digital_source_types"]
    xmp_findings = [f for f in findings if f.indicator_name == "XMP & Container Metadata Provenance"]
    assert len(xmp_findings) == 1
    assert xmp_findings[0].severity.value == "medium"


def test_clean_jpeg_has_no_c2pa_or_xmp_finding(tmp_path: Path) -> None:
    jpg_path = tmp_path / "clean.jpg"
    Image.new("RGB", (32, 32), (120, 120, 120)).save(jpg_path, format="JPEG", quality=92)

    payload, findings = extract_metadata(jpg_path)
    assert payload["c2pa"]["present"] is False
    assert payload["container_metadata"]["present"] is False
    assert not any(f.indicator_name == "C2PA Content Credentials" for f in findings)
    assert not any(f.indicator_name == "XMP & Container Metadata Provenance" for f in findings)


def test_c2pa_real_openai_rose_portrait_and_fusion() -> None:
    rose = REPO_ROOT / "data" / "uploads" / "3918a66d1b5740649bd37882dfd219d4" / "original.png"
    if not rose.is_file():
        pytest.skip("Local rose portrait upload not present.")

    payload, findings = extract_metadata(rose)
    c2pa_info = payload["c2pa"]
    assert c2pa_info["present"] is True
    assert c2pa_info["validation_state"] == "Valid"
    assert c2pa_info["signature_trusted"] is False
    assert c2pa_info["issuer"] == "OpenAI OpCo, LLC"
    assert c2pa_info["has_ai_trained_media"] is True

    c2pa_findings = [f for f in findings if f.indicator_name == "C2PA Content Credentials"]
    assert len(c2pa_findings) == 1
    assert c2pa_findings[0].severity.value == "medium"

    # Even if both ML models miss (real + authentic), C2PA AI claim prevents likely_authentic.
    ai_real = ModelOutput(model_name="ai", model_version="1", task="ai_generation", status="success", prediction="real", confidence=0.90)
    manip_auth = ModelOutput(model_name="m", model_version="1", task="manipulation", status="success", prediction="authentic", confidence=0.88)
    fusion = EvidenceFusionEngine().fuse(ai_real, manip_auth, findings)
    assert fusion.overall_assessment == AssessmentCategory.inconclusive
    assert fusion.uncertainty_level == UncertaintyLevel.moderate
    assert any("[Forensics:c2pa]" in s for s in fusion.supporting_indicators)
    assert any("C2PA provenance metadata" in r for r in fusion.reasoning)
    assert fusion.manipulation_assessment == AssessmentCategory.likely_authentic
    assert fusion.evidence_summary["c2pa_provenance"]["has_ai_trained_media"] is True
    assert fusion.evidence_summary["c2pa_provenance"]["has_ai_composite"] is False


def _make_c2pa_finding(
    validation_state: str,
    signature_trusted: bool,
    source_types: list[str],
    severity: str = "medium",
):
    from app.models.schemas import ForensicFinding, SeverityLevel

    return ForensicFinding(
        module="metadata",
        indicator_name="C2PA Content Credentials",
        observed_result=f"state={validation_state}; source_types={','.join(source_types)}",
        interpretation="test c2pa finding",
        severity=SeverityLevel(severity),
        limitations="test",
        details={
            "present": True,
            "validation_state": validation_state,
            "signature_trusted": signature_trusted,
            "issuer": "Test Issuer",
            "claim_generator": "TestGen",
            "software_agents": [],
            "manifest_count": 2,
            "digital_source_types": source_types,
            "has_ai_trained_media": any(s.lower() == "trainedalgorithmicmedia" for s in source_types),
            "has_ai_composite": any(s.lower() == "compositewithtrainedalgorithmicmedia" for s in source_types),
        },
    )


def test_c2pa_composite_provenance_decision_matrix() -> None:
    from app.models.schemas import ForensicFinding, SeverityLevel

    engine = EvidenceFusionEngine()
    ai_inc = ModelOutput(model_name="ai", model_version="1", task="ai_generation", status="success", prediction="real", confidence=0.51)
    manip_auth = ModelOutput(
        model_name="trufor",
        model_version="1",
        task="manipulation",
        status="success",
        prediction="authentic",
        confidence=0.89,
        localization_available=True,
        mask_path="x/mask.png",
        heatmap_path="x/hm.png",
        modification_regions=[
            {"x_min": 0, "y_min": 0, "x_max": 100, "y_max": 100, "area_pixels": 10000, "area_ratio": 0.035, "mean_score": 0.657}
        ],
    )
    manip_auth_clean = manip_auth.model_copy(update={"modification_regions": [], "localization_available": False, "mask_path": None, "heatmap_path": None})
    noise_med = ForensicFinding(
        module="noise",
        indicator_name="Spatial Noise Residual & Frequency Analysis",
        observed_result="regions=1",
        interpretation="noise diff",
        severity=SeverityLevel.medium,
        limitations="test",
        details={"unusual_regions": [{"area_ratio": 0.05}]},
    )

    # 1. Valid composite + corroborating localized evidence -> likely_manipulated (moderate), TruFor preserved
    f_corrob = engine.fuse(
        ai_inc,
        manip_auth,
        [_make_c2pa_finding("Valid", False, ["trainedAlgorithmicMedia", "compositeWithTrainedAlgorithmicMedia"]), noise_med],
    )
    assert f_corrob.manipulation_assessment == AssessmentCategory.likely_manipulated
    assert f_corrob.overall_assessment == AssessmentCategory.likely_manipulated
    assert f_corrob.uncertainty_level == UncertaintyLevel.moderate
    assert manip_auth.prediction == "authentic"
    assert manip_auth.confidence == pytest.approx(0.89)
    assert f_corrob.evidence_summary["ml_predictions"]["manipulation"]["prediction"] == "authentic"
    assert f_corrob.evidence_summary["c2pa_provenance"]["digital_source_labels"] == ["AI-Generated", "AI-Edited / Composite"]
    assert any("untrusted" in lim.lower() for lim in f_corrob.investigation_limitations)

    # 2. Valid composite + NO pixel corroboration -> inconclusive (moderate)
    f_no_corrob = engine.fuse(
        ai_inc,
        manip_auth_clean,
        [_make_c2pa_finding("Valid", True, ["compositeWithTrainedAlgorithmicMedia"])],
    )
    assert f_no_corrob.manipulation_assessment == AssessmentCategory.inconclusive
    assert f_no_corrob.overall_assessment == AssessmentCategory.inconclusive
    assert f_no_corrob.uncertainty_level == UncertaintyLevel.moderate

    # 3. Invalid C2PA composite + noise -> must NOT promote to likely_manipulated
    f_invalid = engine.fuse(
        ai_inc,
        manip_auth,
        [_make_c2pa_finding("Invalid", False, ["compositeWithTrainedAlgorithmicMedia"]), noise_med],
    )
    assert f_invalid.manipulation_assessment == AssessmentCategory.likely_authentic
    assert any("Invalid" in c for c in f_invalid.contradictory_indicators)

    # 4. digitalCapture only -> remains likely_authentic with camera label preserved
    ai_real = ai_inc.model_copy(update={"confidence": 0.92})
    f_cap = engine.fuse(
        ai_real,
        manip_auth_clean,
        [_make_c2pa_finding("Trusted", True, ["digitalCapture"], severity="info")],
    )
    assert f_cap.overall_assessment == AssessmentCategory.likely_authentic
    assert f_cap.evidence_summary["c2pa_provenance"]["digital_source_labels"] == ["Camera Captured"]
