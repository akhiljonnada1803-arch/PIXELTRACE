# PIXELTRACE
## Product Requirements Document (PRD)

**Product:** PIXELTRACE — Digital Image Forensics & Authenticity Intelligence  
**Version:** 1.0  
**Date:** 22 December 2026  
**Status:** Initial Development Specification  
**Team Size:** 4 Members

---

# 1. Executive Summary

PIXELTRACE is an AI-powered digital image forensics platform designed to help digital forensic investigators examine the authenticity and integrity of digital images.

The platform independently analyzes whether an image is AI-generated and whether it contains signs of manipulation. It combines machine-learning predictions with traditional forensic indicators, such as metadata inconsistencies, Error Level Analysis (ELA), compression characteristics and noise patterns.

Where supported by the manipulation detection model, PIXELTRACE generates suspicious-region masks and heatmaps to visually identify potentially altered areas.

The platform combines these findings through an evidence fusion engine and produces a structured investigation report.

PIXELTRACE is designed to provide explainable forensic assessments rather than simply returning a binary fake-or-real prediction.

# 2. Problem Statement

The increasing accessibility of generative AI and image-editing technologies has made it increasingly difficult to distinguish authentic images from synthetic or manipulated images.

Existing basic detection solutions often have limitations:

- They focus on either AI-generated content or image manipulation.
- They provide only a classification result without explaining the findings.
- They may not identify the suspicious region within an image.
- They often fail to combine multiple forensic indicators.
- They may not provide structured investigation reports.

Investigators need a platform that combines multiple detection approaches and presents the findings in a clear, understandable and visually supported manner.

# 3. Proposed Solution

PIXELTRACE provides a unified image investigation workflow consisting of:

1. AI-generated image detection.
2. Image manipulation detection.
3. Suspicious-region localization.
4. Metadata extraction and analysis.
5. Traditional forensic analysis.
6. Multi-evidence fusion.
7. Structured forensic report generation.

The platform preserves the individual results of each detection component while producing an overall assessment.

# 4. Product Objectives

## Primary objectives

- Identify images that are likely AI-generated.
- Detect supported forms of image manipulation.
- Localize suspicious regions where supported.
- Extract available image metadata.
- Generate traditional forensic indicators.
- Combine findings into an explainable assessment.
- Provide downloadable investigation reports.

## Secondary objectives

- Provide a user-friendly investigation interface.
- Support independent model integration.
- Maintain modular backend architecture.
- Allow future addition of detection models.
- Maintain reproducible analysis results.

# 5. Target Users

**Primary user:** Digital forensic investigators.

**Secondary users:**
- Cybersecurity researchers.
- Digital investigation teams.
- Academic researchers.
- Image authenticity analysts.

# 6. Functional Requirements

## FR-01: Image Upload and Validation

The system must allow investigators to upload images for analysis.

Supported initial formats:
- JPEG
- JPG
- PNG

Requirements:
- Validate file contents, not just file extensions.
- Enforce configurable upload-size limits.
- Reject corrupted and unsupported files.
- Generate a unique analysis ID.
- Preserve the original uploaded file.
- Store a cryptographic hash of the original file.
- Prevent unsafe filenames and path traversal.
- Create controlled working copies for analysis.

## FR-02: AI-Generated Image Detection

The system must integrate an AI-generated image detection model.

Responsible member: Member 1.

Initial proposed model: EfficientNet-B0.

Initial dataset: GenImage.

Expected classifications:
- Real image.
- AI-generated image.
- Inconclusive or unavailable when the model cannot provide a reliable result.

The system must retain:
- Model identifier.
- Prediction.
- Model score.
- Processing time.
- Model execution status.

## FR-03: Image Manipulation Detection

The system must integrate a separate image manipulation detection model.

Responsible member: Member 2.

The model should support detection of applicable manipulation types, such as:
- Face swapping.
- Copy-move forgery.
- Image splicing.
- Other supported image alterations.

The system must not claim detection capabilities that have not been validated.

## FR-04: Manipulation Localization

The system should generate:
- Manipulation mask.
- Suspicious-region heatmap.
- Original-image overlay.

Localization must be marked unavailable when the selected model cannot generate a valid localization output.

A fully AI-generated image does not necessarily contain a localized manipulation region.

## FR-05: Metadata Analysis

The backend must extract available metadata, including:

- File format.
- File size.
- Image dimensions.
- EXIF metadata.
- Camera make and model.
- Available creation timestamps.
- Available editing software information.

Metadata findings must be treated as supporting indicators rather than definitive proof.

## FR-06: Traditional Forensic Analysis

The backend should support:

- Error Level Analysis.
- JPEG compression inspection.
- Basic image noise analysis.
- Image artifact inspection.

Each analysis must return structured findings and relevant visual outputs where applicable.

## FR-07: Evidence Fusion Engine

The evidence fusion engine combines:

- AI-generation detection results.
- Manipulation detection results.
- Localization information.
- Metadata findings.
- Traditional forensic indicators.

Requirements:
- Preserve individual detector outputs.
- Handle missing model outputs.
- Handle conflicting findings.
- Account for model reliability and calibration.
- Avoid double-counting correlated evidence.
- Record the reasoning behind the final assessment.

The system must not simply average uncalibrated model confidence scores.

## FR-08: Final Assessment

The platform must support four overall assessment categories:

1. Likely authentic.
2. Likely AI-generated.
3. Likely manipulated.
4. Inconclusive.

The AI-generation and manipulation predictions must remain separate fields in the analysis result.

## FR-09: Forensic Report Generation

The platform must generate a downloadable PDF report containing:

- Analysis ID.
- Original image information.
- Original image SHA-256 hash.
- AI-generation detection results.
- Manipulation detection results.
- Localization visualization, if available.
- Metadata findings.
- Traditional forensic findings.
- Evidence fusion assessment.
- Model identifiers and versions.
- Analysis timestamp.
- Known limitations and disclaimer.

Reports must not describe model predictions as definitive legal proof.

# 7. System Architecture

The initial architecture follows a modular service-based backend.

Image upload and analysis flow:

Client Application
    |
    v
FastAPI Gateway
    |
    v
Image Validation and Storage
    |
    +--------------------------+
    |                          |
    v                          v
AI Generation Detector    Manipulation Detector
    |                          |
    v                          v
AI Detection Results      Manipulation Results
    |                          |
    +------------+-------------+
                 |
                 v
        Metadata Analysis
                 |
                 v
      Traditional Forensics
                 |
                 v
          Evidence Fusion
                 |
                 v
       Final Assessment
                 |
                 v
       Report Generation
                 |
                 v
          Client Response

# 8. Proposed Technology Stack

| Layer | Technology |
|---|---|
| Backend | Python |
| API framework | FastAPI |
| Validation | Pydantic |
| ML framework | PyTorch |
| Image processing | OpenCV |
| Image handling | Pillow |
| Metadata extraction | ExifTool or Pillow |
| PDF reports | ReportLab |
| API testing | Postman / pytest |
| Version control | Git and GitHub |
| Frontend | React |
| Database | SQLite initially, PostgreSQL as future option |

# 9. Backend Architecture

Proposed repository structure:

pixeltrace/
│
├── backend/
│   ├── app/
│   │   ├── main.py
│   │   │
│   │   ├── api/
│   │   │   ├── routes/
│   │   │   │   ├── health.py
│   │   │   │   ├── analysis.py
│   │   │   │   └── reports.py
│   │   │   └── dependencies.py
│   │   │
│   │   ├── core/
│   │   │   ├── config.py
│   │   │   ├── logging.py
│   │   │   └── exceptions.py
│   │   │
│   │   ├── schemas/
│   │   │   ├── common.py
│   │   │   ├── analysis.py
│   │   │   ├── models.py
│   │   │   └── reports.py
│   │   │
│   │   ├── services/
│   │   │   ├── image_service.py
│   │   │   ├── ai_detector.py
│   │   │   ├── manipulation_detector.py
│   │   │   ├── metadata_service.py
│   │   │   ├── ela_service.py
│   │   │   ├── noise_service.py
│   │   │   ├── evidence_service.py
│   │   │   ├── fusion_service.py
│   │   │   └── report_service.py
│   │   │
│   │   ├── storage/
│   │   │   ├── file_store.py
│   │   │   └── analysis_store.py
│   │   │
│   │   └── utils/
│   │       ├── hashing.py
│   │       └── image_validation.py
│   │
│   ├── tests/
│   ├── requirements.txt
│   └── .env.example
│
├── models/
│   ├── ai_detector/
│   └── manipulation_detector/
│
├── frontend/
│
├── data/
│   └── .gitkeep
│
├── outputs/
│   └── .gitkeep
│
├── reports/
│   └── .gitkeep
│
├── docs/
│   ├── PRD.md
│   ├── architecture.md
│   └── integration_contract.md
│
├── .gitignore
├── README.md
└── LICENSE

# 10. API Requirements

## GET /api/health

Purpose: Check backend health and model availability.

## POST /api/analyze

Purpose: Upload an image and initiate analysis.

Input: Multipart image file.

Expected response:

{
  "analysis_id": "unique-id",
  "status": "completed",
  "overall_assessment": "inconclusive",
  "ai_detection": {},
  "manipulation_detection": {},
  "metadata": {},
  "forensic_analysis": {},
  "evidence_summary": {}
}

The API may initially return a processing response if analysis is asynchronous.

## GET /api/results/{analysis_id}

Purpose: Retrieve a completed or partially completed analysis.

## GET /api/results/{analysis_id}/heatmap

Purpose: Retrieve the manipulation heatmap if available.

## GET /api/results/{analysis_id}/report

Purpose: Generate or retrieve the PDF investigation report.

# 11. Shared Model Integration Contract

All model developers must follow a common input and output specification.

Common model output:

{
  "model_name": "model_identifier",
  "model_version": "version",
  "task": "detection_task",
  "status": "success",
  "prediction": "prediction_label",
  "confidence": null,
  "processing_time_ms": 0,
  "localization_available": false,
  "mask_path": null,
  "heatmap_path": null,
  "error": null
}

Requirements:

- Confidence may be null when unavailable.
- Scores must have documented meanings.
- Localization fields must be null when unavailable.
- Paths must be controlled application-relative paths or managed storage identifiers.
- Failed inference must return a structured error.
- Models must not return fabricated scores.

Member 4 maintains this contract.

Members 1 and 2 implement their respective model interfaces.

Member 3 integrates the interfaces into the backend.

# 12. Non-Functional Requirements

## Performance
- Keep model inference as efficient as practical.
- Avoid loading model weights repeatedly for every request.
- Handle concurrent requests safely.
- Provide processing-time measurements.
- Use configurable file-size and processing limits.

## Security
- Validate uploaded files.
- Prevent unsafe file paths.
- Avoid executing uploaded content.
- Restrict access to stored analysis artifacts.
- Keep secrets outside source control.
- Avoid logging sensitive image contents.

## Reliability
- A failure in one model should not automatically prevent other available analysis services from returning results.
- Record model execution status.
- Handle corrupted images gracefully.
- Preserve original image integrity.

## Maintainability
- Modular service architecture.
- Shared Pydantic schemas.
- Consistent error handling.
- Documented model interfaces.
- Git-based collaboration.

## Explainability
- Present evidence behind assessments.
- Preserve individual model outputs.
- Distinguish observed indicators from inferred conclusions.
- Communicate uncertainty and model limitations.

# 13. Team Responsibilities

## Member 1 — AI Generation Detection Engineer

- GenImage dataset preparation.
- EfficientNet-B0 development.
- Model training and evaluation.
- AI-generated image inference.
- Model weights and documentation.

## Member 2 — Manipulation Detection and Localization Engineer

- Research manipulation detection models.
- Pretrained model integration.
- Manipulation detection.
- Heatmap and mask generation.
- Localization evaluation.

## Member 3 — Backend and System Architecture Lead

- FastAPI foundation.
- Image upload and validation.
- Model orchestration.
- Metadata extraction.
- ELA and forensic indicators.
- Evidence fusion.
- API development.
- PDF reports.
- End-to-end integration.

## Member 4 — R&D and Integration Coordinator

- Technical research.
- Model and dataset comparison.
- Shared integration contract.
- Licensing verification.
- Integration coordination.
- Quality assurance.
- Technical documentation.
- Presentation and novelty analysis.

# 14. Development Phases

## Phase 1 — Foundation

- Initialize Git repository.
- Create backend architecture.
- Configure FastAPI.
- Establish Pydantic schemas.
- Implement health endpoint.
- Implement upload and validation.
- Publish integration contract.

## Phase 2 — Independent Model Development

- Member 1 develops AI detector.
- Member 2 develops manipulation detector.
- Member 4 coordinates model specifications and research.
- Member 3 builds the remaining backend services.

## Phase 3 — Integration

- Integrate AI detector.
- Integrate manipulation detector.
- Connect localization outputs.
- Implement evidence fusion.
- Validate model outputs.

## Phase 4 — Complete Application

- Implement metadata analysis.
- Implement ELA and other forensic indicators.
- Connect frontend.
- Implement PDF reports.

## Phase 5 — Testing and Demonstration

- Test genuine images.
- Test AI-generated images.
- Test manipulated images.
- Test conflicting results.
- Test unavailable models.
- Validate outputs.
- Prepare demonstration and documentation.

# 15. MVP Acceptance Criteria

The hackathon MVP is considered complete when:

1. Users can upload supported image formats.
2. The backend validates uploaded files.
3. The AI detector can independently analyze an image.
4. The manipulation detector can independently analyze an image.
5. Localization results are displayed when supported.
6. Metadata findings are available.
7. Traditional forensic indicators are available.
8. The evidence fusion engine returns an assessment.
9. Conflicting or missing model outputs are handled.
10. The user can retrieve an analysis result.
11. A structured PDF report can be generated.
12. The complete workflow can be demonstrated successfully.

# 16. Out of Scope for Initial MVP

The following are not mandatory for the first hackathon version:

- Video deepfake detection.
- Audio deepfake detection.
- Blockchain-based evidence storage.
- Distributed forensic investigation.
- Large-scale cloud deployment.
- Mobile applications.
- Legal certification of image authenticity.
- Universal detection of every AI image generator.
- Guaranteed identification of every manipulation technique.

# 17. Risks and Mitigation

| Risk | Mitigation |
|---|---|
| Dataset download delays | Prepare a small verified sample |
| GPU limitations | Use compact models and pretrained weights |
| Model integration conflicts | Maintain shared contract |
| Model licensing restrictions | Verify before integration |
| Poor generalization | Test on unseen generators |
| False positives | Include inconclusive assessments |
| Localization failure | Mark localization unavailable |
| Conflicting evidence | Preserve separate findings and explain conflicts |
| Time constraints | Prioritize core MVP features |

# 18. Product Success Criteria

PIXELTRACE will be evaluated based on:

- Successful integration of both detection pipelines.
- Quality of manipulation localization.
- Reliability of model evaluation.
- Quality of forensic evidence presentation.
- Robustness of evidence fusion.
- Clarity of the investigator interface.
- Completeness of the generated report.
- Reproducibility and transparency of findings.

# 19. Product Vision

PIXELTRACE aims to move beyond conventional fake-image classification and establish an investigator-oriented digital image forensics platform.

Its central principle is:

"Don't just detect suspicious images. Investigate them, identify potential manipulation, and present the evidence behind the findings."

**End of Document — PIXELTRACE PRD v1.0**