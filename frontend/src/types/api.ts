export type AnalysisStatus = "pending" | "processing" | "completed" | "failed";

export type AssessmentCategory =
  | "likely_authentic"
  | "likely_ai_generated"
  | "likely_manipulated"
  | "inconclusive";

export type SeverityLevel = "info" | "low" | "medium" | "high";

export type UncertaintyLevel = "low" | "moderate" | "high";

export interface ModificationRegion {
  x_min: number;
  y_min: number;
  x_max: number;
  y_max: number;
  area_pixels: number;
  area_ratio: number;
  mean_score: number;
}

export interface ModelOutput {
  model_name: string;
  model_version: string;
  task: string;
  status: "success" | "unavailable" | "failed";
  prediction: string | null;
  confidence: number | null;
  processing_time_ms: number;
  localization_available: boolean;
  modification_regions?: ModificationRegion[];
  mask_path: string | null;
  heatmap_path: string | null;
  overlay_path?: string | null;
  error: string | null;
}

export interface C2PAAction {
  action: string;
  digital_source_type?: string;
  description?: string;
}

export interface C2PAInfo {
  present: boolean;
  sdk_available?: boolean;
  validation_state?: string;
  signature_trusted?: boolean;
  validation_codes?: string[];
  manifest_count?: number;
  issuer?: string | null;
  common_name?: string | null;
  claim_generator?: string | null;
  signed_at?: string | null;
  software_agents?: string[];
  digital_source_types?: string[];
  has_ai_trained_media?: boolean;
  has_ai_composite?: boolean;
  actions?: C2PAAction[];
  error?: string;
}

export interface ForensicFinding {
  module: string;
  indicator_name: string;
  observed_result: string;
  interpretation: string;
  severity: SeverityLevel;
  limitations: string;
  artifact_path: string | null;
  details: Record<string, unknown>;
}

export interface ImageInfo {
  original_filename: string;
  stored_format: string;
  size_bytes: number;
  width: number;
  height: number;
  color_mode: string;
  color_profile: string | null;
  sha256: string;
}

export interface EvidenceFusionSummary {
  overall_assessment: AssessmentCategory;
  ai_assessment: AssessmentCategory;
  manipulation_assessment: AssessmentCategory;
  uncertainty_level: UncertaintyLevel;
  supporting_indicators: string[];
  contradictory_indicators: string[];
  investigation_limitations: string[];
  reasoning: string[];
  evidence_summary: Record<string, unknown>;
}

export interface AnalysisResponse {
  analysis_id: string;
  status: AnalysisStatus;
  progress_percent: number;
  overall_assessment: AssessmentCategory;
  ai_assessment: AssessmentCategory;
  manipulation_assessment: AssessmentCategory;
  uncertainty_level: UncertaintyLevel;
  image_info: ImageInfo | null;
  ai_detection: ModelOutput;
  manipulation_detection: ModelOutput;
  metadata: Record<string, unknown>;
  forensic_findings: ForensicFinding[];
  artifacts: Record<string, string>;
  evidence_fusion: EvidenceFusionSummary;
  created_at: string;
  completed_at: string | null;
  error_message: string | null;
}

export interface AnalysisSummaryItem {
  analysis_id: string;
  status: AnalysisStatus;
  overall_assessment: AssessmentCategory;
  uncertainty_level: UncertaintyLevel;
  original_filename: string | null;
  sha256: string | null;
  created_at: string;
}

export interface AnalysisListResponse {
  items: AnalysisSummaryItem[];
  total: number;
  limit: number;
  offset: number;
}

export interface ModelStatusDetail {
  task: string;
  model_name: string;
  model_version: string;
  available: boolean;
  weights_dir: string;
  expected_files: string[];
  notes: string;
}

export interface ModelsStatusResponse {
  ai_detector: ModelStatusDetail;
  manipulation_detector: ModelStatusDetail;
}

export interface HealthResponse {
  status: string;
  app_name: string;
  version: string;
  database: string;
  models: Record<string, boolean>;
}
