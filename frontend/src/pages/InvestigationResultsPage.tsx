import { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import {
  AlertCircle,
  AlertTriangle,
  CheckCircle2,
  Download,
  FileText,
  Hash,
  Info,
  Layers,
} from "lucide-react";
import { AssessmentBadge, StatusBadge, UncertaintyBadge } from "../components/Badges";
import { ForensicCard } from "../components/ForensicCard";
import { extractApiError, getAnalysis, getArtifactUrl, getReportUrl } from "../services/api";
import type { AnalysisResponse, ModelOutput } from "../types/api";

function DetectorPanel({ title, output }: { title: string; output: ModelOutput }) {
  return (
    <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs space-y-3">
      <div className="flex items-center justify-between">
        <h3 className="text-sm font-bold text-slate-900">{title}</h3>
        <StatusBadge value={output.status} />
      </div>

      {output.status === "success" ? (
        <dl className="grid grid-cols-2 gap-3 text-xs">
          <div>
            <dt className="text-slate-500">Prediction</dt>
            <dd className="font-semibold text-slate-900 capitalize">{output.prediction ?? "N/A"}</dd>
          </div>
          <div>
            <dt className="text-slate-500">Confidence</dt>
            <dd className="font-mono font-semibold text-slate-900">
              {output.confidence !== null ? `${(output.confidence * 100).toFixed(1)}%` : "Unavailable"}
            </dd>
          </div>
          <div>
            <dt className="text-slate-500">Model</dt>
            <dd className="font-mono text-slate-700">{output.model_name}</dd>
          </div>
          <div>
            <dt className="text-slate-500">Inference Time</dt>
            <dd className="font-mono text-slate-700">{output.processing_time_ms} ms</dd>
          </div>
        </dl>
      ) : (
        <div className="rounded-lg border border-slate-200 bg-slate-50 p-3 text-xs text-slate-600">
          <div className="font-semibold text-slate-800">
            {output.status === "unavailable" ? "Model Unavailable" : "Inference Failed"}
          </div>
          <p className="mt-1">{output.error ?? "No model prediction produced."}</p>
        </div>
      )}
    </div>
  );
}

export function InvestigationResultsPage() {
  const { analysisId } = useParams<{ analysisId: string }>();
  const [data, setData] = useState<AnalysisResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [showExif, setShowExif] = useState(false);

  useEffect(() => {
    let active = true;
    async function load() {
      if (!analysisId) return;
      try {
        setLoading(true);
        setError(null);
        const res = await getAnalysis(analysisId);
        if (active) setData(res);
      } catch (err) {
        if (active) setError(extractApiError(err));
      } finally {
        if (active) setLoading(false);
      }
    }
    load();
    return () => {
      active = false;
    };
  }, [analysisId]);

  if (loading) return <div className="text-sm text-slate-500">Loading forensic investigation…</div>;
  if (error || !data) {
    return (
      <div className="rounded-xl border border-rose-200 bg-rose-50 p-5 text-sm text-rose-800 flex items-center gap-2">
        <AlertCircle className="h-5 w-5" />
        <span>{error ?? "Investigation not found."}</span>
      </div>
    );
  }

  const exifTags = (data.metadata?.exif_tags as Record<string, unknown> | undefined) ?? {};
  const hasHeatmap = Boolean(data.artifacts?.manipulation_heatmap);
  const hasMask = Boolean(data.artifacts?.manipulation_mask);

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4 rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
        <div className="space-y-1">
          <div className="flex flex-wrap items-center gap-2">
            <h2 className="text-lg font-bold text-slate-900">
              {data.image_info?.original_filename ?? "Forensic Investigation"}
            </h2>
            <AssessmentBadge value={data.overall_assessment} />
            <UncertaintyBadge value={data.uncertainty_level} />
            <StatusBadge value={data.status} />
          </div>
          <p className="text-xs font-mono text-slate-500">
            ID: {data.analysis_id} · Created: {new Date(data.created_at).toLocaleString()}
          </p>
        </div>

        <div className="flex items-center gap-2.5 shrink-0">
          <Link
            to={`/analysis/${data.analysis_id}/report`}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-xs font-semibold text-slate-800 hover:bg-slate-50"
          >
            <FileText className="h-4 w-4" />
            View Report
          </Link>
          <a
            href={getReportUrl(data.analysis_id)}
            className="inline-flex items-center gap-1.5 rounded-lg bg-slate-900 px-3.5 py-2 text-xs font-semibold text-white hover:bg-blue-900"
          >
            <Download className="h-4 w-4" />
            Download PDF
          </a>
        </div>
      </div>

      {/* Image Information */}
      {data.image_info && (
        <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs space-y-3">
          <h3 className="text-sm font-bold text-slate-900 flex items-center gap-2">
            <Hash className="h-4 w-4 text-blue-800" /> Image Information &amp; Cryptographic Integrity
          </h3>
          <dl className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4 text-xs">
            <div className="rounded-lg bg-slate-50 p-3">
              <dt className="text-slate-500">Filename</dt>
              <dd className="font-semibold text-slate-900 truncate">{data.image_info.original_filename}</dd>
            </div>
            <div className="rounded-lg bg-slate-50 p-3">
              <dt className="text-slate-500">Dimensions &amp; Format</dt>
              <dd className="font-semibold text-slate-900">
                {data.image_info.width} × {data.image_info.height} ({data.image_info.stored_format})
              </dd>
            </div>
            <div className="rounded-lg bg-slate-50 p-3">
              <dt className="text-slate-500">Color Mode / Profile</dt>
              <dd className="font-semibold text-slate-900">
                {data.image_info.color_mode} · {data.image_info.color_profile ?? "None"}
              </dd>
            </div>
            <div className="rounded-lg bg-slate-50 p-3">
              <dt className="text-slate-500">File Size</dt>
              <dd className="font-semibold text-slate-900">{data.image_info.size_bytes.toLocaleString()} bytes</dd>
            </div>
          </dl>
          <div className="rounded-lg bg-slate-50 p-3 text-xs">
            <span className="text-slate-500 font-semibold">SHA-256: </span>
            <span className="font-mono text-slate-900 break-all">{data.image_info.sha256}</span>
          </div>

          <div>
            <button
              type="button"
              onClick={() => setShowExif((v) => !v)}
              className="text-xs font-semibold text-blue-800 hover:underline"
            >
              {showExif ? "Hide raw EXIF metadata" : `Show raw EXIF metadata (${Object.keys(exifTags).length} tags)`}
            </button>
            {showExif && (
              <pre className="mt-2 max-h-56 overflow-auto rounded-lg bg-slate-900 p-3 text-[11px] text-slate-100">
                {Object.keys(exifTags).length > 0
                  ? JSON.stringify(exifTags, null, 2)
                  : "No EXIF metadata tags present."}
              </pre>
            )}
          </div>
        </section>
      )}

      {/* AI & Manipulation Detection */}
      <div className="grid gap-5 md:grid-cols-2">
        <DetectorPanel title="AI-Generated Image Detection" output={data.ai_detection} />
        <div className="space-y-3">
          <DetectorPanel title="Manipulation Detection & Localization" output={data.manipulation_detection} />
          <div className="rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
            <span className="font-semibold text-slate-800">Localization Status: </span>
            {data.manipulation_detection.localization_available
              ? "Suspicious-region localization available."
              : "Localization unavailable for this analysis."}
          </div>
        </div>
      </div>

      {/* Localization Heatmaps if available */}
      {(hasHeatmap || hasMask) && (
        <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs space-y-3">
          <h3 className="text-sm font-bold text-slate-900">Manipulation Localization Outputs</h3>
          <div className="grid gap-4 sm:grid-cols-2">
            {hasHeatmap && (
              <div className="space-y-1.5">
                <div className="text-xs font-semibold text-slate-700">Suspicious-Region Heatmap</div>
                <img
                  src={getArtifactUrl(data.analysis_id, "manipulation_heatmap")}
                  alt="Manipulation heatmap"
                  className="w-full max-h-72 object-contain rounded-lg border border-slate-200 bg-slate-50"
                />
              </div>
            )}
            {hasMask && (
              <div className="space-y-1.5">
                <div className="text-xs font-semibold text-slate-700">Manipulation Mask</div>
                <img
                  src={getArtifactUrl(data.analysis_id, "manipulation_mask")}
                  alt="Manipulation mask"
                  className="w-full max-h-72 object-contain rounded-lg border border-slate-200 bg-slate-50"
                />
              </div>
            )}
          </div>
        </section>
      )}

      {/* Evidence Fusion */}
      <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3">
          <h3 className="text-sm font-bold text-slate-900 flex items-center gap-2">
            <Layers className="h-4 w-4 text-blue-800" /> Evidence Fusion Assessment
          </h3>
          <div className="flex items-center gap-2">
            <AssessmentBadge value={data.evidence_fusion.overall_assessment} />
            <UncertaintyBadge value={data.evidence_fusion.uncertainty_level} />
          </div>
        </div>

        <div className="grid gap-4 md:grid-cols-2 text-xs">
          <div className="rounded-lg border border-slate-200 bg-slate-50 p-3.5 space-y-1.5">
            <div className="font-semibold text-slate-800 flex items-center gap-1.5">
              <CheckCircle2 className="h-4 w-4 text-blue-700" /> Supporting Indicators
            </div>
            {data.evidence_fusion.supporting_indicators.length > 0 ? (
              <ul className="list-disc pl-4 space-y-1 text-slate-700">
                {data.evidence_fusion.supporting_indicators.map((s, i) => (
                  <li key={i}>{s}</li>
                ))}
              </ul>
            ) : (
              <p className="text-slate-500">None recorded.</p>
            )}
          </div>

          <div className="rounded-lg border border-slate-200 bg-slate-50 p-3.5 space-y-1.5">
            <div className="font-semibold text-slate-800 flex items-center gap-1.5">
              <AlertTriangle className="h-4 w-4 text-amber-600" /> Contradictory Indicators
            </div>
            {data.evidence_fusion.contradictory_indicators.length > 0 ? (
              <ul className="list-disc pl-4 space-y-1 text-slate-700">
                {data.evidence_fusion.contradictory_indicators.map((c, i) => (
                  <li key={i}>{c}</li>
                ))}
              </ul>
            ) : (
              <p className="text-slate-500">No conflicting evidence detected.</p>
            )}
          </div>
        </div>

        <div className="space-y-1.5 text-xs">
          <div className="font-semibold text-slate-800">Fusion Reasoning</div>
          <ul className="list-disc pl-5 space-y-1 text-slate-700">
            {data.evidence_fusion.reasoning.map((r, i) => (
              <li key={i}>{r}</li>
            ))}
          </ul>
        </div>

        <div className="rounded-lg border border-blue-100 bg-blue-50/60 p-3.5 text-xs text-slate-700 space-y-1">
          <div className="font-semibold text-blue-950 flex items-center gap-1.5">
            <Info className="h-4 w-4 text-blue-800" /> Investigation Limitations
          </div>
          <ul className="list-disc pl-5 space-y-0.5">
            {data.evidence_fusion.investigation_limitations.map((lim, i) => (
              <li key={i}>{lim}</li>
            ))}
          </ul>
        </div>
      </section>

      {/* Traditional Forensic Visualizations & Findings */}
      <section className="space-y-4">
        <h3 className="text-sm font-bold text-slate-900">Traditional Digital Forensics</h3>
        {(data.artifacts?.ela || data.artifacts?.noise) && (
          <div className="grid gap-4 sm:grid-cols-2">
            {data.artifacts.ela && (
              <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs space-y-2">
                <div className="text-xs font-bold text-slate-800">Error Level Analysis (ELA) Map</div>
                <img
                  src={getArtifactUrl(data.analysis_id, "ela")}
                  alt="Error Level Analysis visualization"
                  className="w-full max-h-64 object-contain rounded border border-slate-200 bg-slate-950"
                />
              </div>
            )}
            {data.artifacts.noise && (
              <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs space-y-2">
                <div className="text-xs font-bold text-slate-800">Spatial Noise Residual Map</div>
                <img
                  src={getArtifactUrl(data.analysis_id, "noise")}
                  alt="Spatial noise residual visualization"
                  className="w-full max-h-64 object-contain rounded border border-slate-200 bg-slate-950"
                />
              </div>
            )}
          </div>
        )}

        <div className="grid gap-4 md:grid-cols-2">
          {data.forensic_findings.map((finding, idx) => (
            <ForensicCard key={`${finding.module}-${idx}`} finding={finding} />
          ))}
        </div>
      </section>
    </div>
  );
}
