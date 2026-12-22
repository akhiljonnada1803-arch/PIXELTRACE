import { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import {
  AlertCircle,
  AlertTriangle,
  Box,
  CheckCircle2,
  Download,
  FileText,
  Hash,
  Info,
  Layers,
  Microscope,
  ShieldCheck,
} from "lucide-react";
import { AssessmentBadge, StatusBadge, UncertaintyBadge } from "../components/Badges";
import { ForensicCard } from "../components/ForensicCard";
import { ForensicSurface3D, type ForensicLayerOption } from "../components/ForensicSurface3D";
import { extractApiError, getAnalysis, getArtifactUrl, getReportUrl } from "../services/api";
import type { AnalysisResponse, ModelOutput } from "../types/api";

type ResultTab = "overview" | "visuals" | "indicators" | "metadata";

function DetectorPanel({ title, output }: { title: string; output: ModelOutput }) {
  return (
    <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs space-y-3">
      <div className="flex items-center justify-between">
        <h3 className="text-sm font-bold text-slate-900">{title}</h3>
        <StatusBadge value={output.status} />
      </div>

      {output.status === "success" ? (
        <div className="space-y-3">
          <div className="flex items-baseline justify-between rounded-lg bg-slate-50 px-3.5 py-2.5">
            <span className="text-xs font-medium text-slate-500">Prediction</span>
            <span className="text-sm font-bold text-slate-900 capitalize">{output.prediction ?? "N/A"}</span>
          </div>
          {output.confidence !== null && (
            <div className="space-y-1">
              <div className="flex justify-between text-xs">
                <span className="text-slate-500">Model Confidence</span>
                <span className="font-mono font-semibold text-slate-900">
                  {(output.confidence * 100).toFixed(1)}%
                </span>
              </div>
              <div className="h-2 w-full overflow-hidden rounded-full bg-slate-100">
                <div
                  className="h-full bg-blue-800 transition-all"
                  style={{ width: `${Math.round(output.confidence * 100)}%` }}
                />
              </div>
            </div>
          )}
          <div className="flex justify-between text-[11px] text-slate-500 pt-1">
            <span className="font-mono">{output.model_name}</span>
            <span className="font-mono">{output.processing_time_ms} ms</span>
          </div>
        </div>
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
  const [activeTab, setActiveTab] = useState<ResultTab>("overview");
  const [moduleFilter, setModuleFilter] = useState<string>("all");
  const [showRawExif, setShowRawExif] = useState(false);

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
  const hasOverlay = Boolean(data.artifacts?.manipulation_overlay);
  const hasHighlight = Boolean(data.artifacts?.manipulation_highlight);
  const regions = data.manipulation_detection.modification_regions ?? [];
  const totalFlaggedRatio = Math.min(
    1,
    regions.reduce((sum, r) => sum + (r.area_ratio ?? 0), 0)
  );
  const totalFlaggedPixels = regions.reduce((sum, r) => sum + (r.area_pixels ?? 0), 0);
  const significantRegionCount = regions.filter((r) => (r.area_ratio ?? 0) >= 0.002).length;

  const layers3D: ForensicLayerOption[] = [
    ...(data.artifacts?.ela
      ? [{ key: "ela", label: "Error Level Analysis (ELA)", url: getArtifactUrl(data.analysis_id, "ela") }]
      : []),
    ...(data.artifacts?.noise
      ? [{ key: "noise", label: "Spatial Noise Residual", url: getArtifactUrl(data.analysis_id, "noise") }]
      : []),
    ...(hasHeatmap
      ? [
          {
            key: "manipulation_heatmap",
            label: "Manipulation Heatmap",
            url: getArtifactUrl(data.analysis_id, "manipulation_heatmap"),
          },
        ]
      : []),
  ];

  const modules = ["all", ...Array.from(new Set(data.forensic_findings.map((f) => f.module)))];
  const filteredFindings =
    moduleFilter === "all"
      ? data.forensic_findings
      : data.forensic_findings.filter((f) => f.module === moduleFilter);

  const tabs: { id: ResultTab; label: string; icon: typeof Layers }[] = [
    { id: "overview", label: "Overview & Fusion", icon: Layers },
    { id: "visuals", label: "Visual & 3D Forensics", icon: Box },
    { id: "indicators", label: `Forensic Indicators (${data.forensic_findings.length})`, icon: Microscope },
    { id: "metadata", label: "Image & EXIF", icon: Hash },
  ];

  return (
    <div className="space-y-5">
      {/* Executive Verdict Banner */}
      <section className="rounded-xl border border-slate-200 bg-white shadow-xs overflow-hidden">
        <div className="bg-slate-900 px-5 py-4 text-white flex flex-col md:flex-row md:items-center md:justify-between gap-4">
          <div className="space-y-1">
            <div className="flex items-center gap-2 text-xs text-blue-300 font-semibold uppercase tracking-wider">
              <ShieldCheck className="h-4 w-4" />
              Forensic Investigation Case
            </div>
            <h2 className="text-lg font-bold tracking-tight">
              {data.image_info?.original_filename ?? "Forensic Investigation"}
            </h2>
            <p className="text-xs font-mono text-slate-400">
              ID: {data.analysis_id} · {new Date(data.created_at).toLocaleString()}
            </p>
          </div>

          <div className="flex items-center gap-2.5 shrink-0">
            <Link
              to={`/analysis/${data.analysis_id}/report`}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-3.5 py-2 text-xs font-semibold text-white hover:bg-slate-700"
            >
              <FileText className="h-4 w-4" />
              View Report
            </Link>
            <a
              href={getReportUrl(data.analysis_id)}
              className="inline-flex items-center gap-1.5 rounded-lg bg-blue-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-blue-500"
            >
              <Download className="h-4 w-4" />
              Download PDF
            </a>
          </div>
        </div>

        <div className="grid grid-cols-2 lg:grid-cols-4 divide-y sm:divide-y-0 sm:divide-x divide-slate-100 bg-white text-xs">
          <div className="p-4 space-y-1">
            <div className="text-slate-500 font-medium">Overall Assessment</div>
            <div>
              <AssessmentBadge value={data.overall_assessment} />
            </div>
          </div>
          <div className="p-4 space-y-1">
            <div className="text-slate-500 font-medium">AI Generation</div>
            <div>
              <AssessmentBadge value={data.ai_assessment} />
            </div>
          </div>
          <div className="p-4 space-y-1">
            <div className="text-slate-500 font-medium">Manipulation</div>
            <div>
              <AssessmentBadge value={data.manipulation_assessment} />
            </div>
          </div>
          <div className="p-4 space-y-1">
            <div className="text-slate-500 font-medium">Uncertainty &amp; Status</div>
            <div className="flex flex-wrap items-center gap-1.5">
              <UncertaintyBadge value={data.uncertainty_level} />
              <StatusBadge value={data.status} />
            </div>
          </div>
        </div>
      </section>

      {/* Workspace Tabs */}
      <div className="border-b border-slate-200 flex overflow-x-auto gap-1" role="tablist">
        {tabs.map(({ id, label, icon: Icon }) => {
          const active = activeTab === id;
          return (
            <button
              key={id}
              type="button"
              role="tab"
              aria-selected={active}
              onClick={() => setActiveTab(id)}
              className={`inline-flex items-center gap-2 whitespace-nowrap border-b-2 px-4 py-2.5 text-xs font-semibold transition-colors ${
                active
                  ? "border-blue-800 text-blue-900 bg-white rounded-t-lg"
                  : "border-transparent text-slate-600 hover:text-slate-900 hover:bg-slate-100/70"
              }`}
            >
              <Icon className="h-3.5 w-3.5" />
              {label}
            </button>
          );
        })}
      </div>

      {/* Tab 1: Overview & Fusion */}
      {activeTab === "overview" && (
        <div className="space-y-5">
          <div className="grid gap-5 md:grid-cols-2">
            <DetectorPanel title="AI-Generated Image Detection" output={data.ai_detection} />
            <DetectorPanel title="Manipulation Detection & Localization" output={data.manipulation_detection} />
          </div>

          {hasHighlight && regions.length > 0 && (
            <section className="rounded-xl border border-rose-200 bg-white p-5 shadow-xs space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h3 className="text-sm font-bold text-slate-900">Highlighted Suspicious Regions (TruFor)</h3>
                  <p className="text-xs text-slate-500">
                    Probability-tiered contours (amber 50–75%, orange-red 75–90%, crimson core ≥90% with peak crosshair), ignoring specks below 0.2% of image area.
                  </p>
                  <p className="text-[11px] text-amber-800 mt-1">
                    <strong>Forensic note:</strong> TruFor detects <em>inconsistency boundaries</em> between noise/compression domains — when a large background is replaced, it may highlight the smaller subject (or face) instead of the background.
                  </p>
                </div>
                <span className="rounded-md border border-rose-200 bg-rose-50 px-2.5 py-1 text-xs font-semibold text-rose-800">
                  {significantRegionCount || regions.length} significant region{(significantRegionCount || regions.length) === 1 ? "" : "s"}
                </span>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 text-xs">
                <div className="rounded-lg border border-rose-100 bg-rose-50/60 p-3 space-y-1.5">
                  <div className="text-slate-600 font-medium">Flagged Anomaly Area</div>
                  <div className="text-lg font-bold font-mono text-rose-800">
                    {(totalFlaggedRatio * 100).toFixed(2)}%
                  </div>
                  <div className="h-1.5 w-full overflow-hidden rounded-full bg-rose-200/70">
                    <div
                      className="h-full bg-rose-600"
                      style={{ width: `${Math.min(100, totalFlaggedRatio * 100)}%` }}
                    />
                  </div>
                </div>
                <div className="rounded-lg border border-slate-200 bg-slate-50 p-3 space-y-1">
                  <div className="text-slate-500 font-medium">Flagged Pixels</div>
                  <div className="text-lg font-bold font-mono text-slate-900">
                    {totalFlaggedPixels.toLocaleString()} px
                  </div>
                  <div className="text-[11px] text-slate-500">
                    {data.image_info
                      ? `of ${(data.image_info.width * data.image_info.height).toLocaleString()} total px`
                      : "Above 50% anomaly mask"}
                  </div>
                </div>
                <div className="rounded-lg border border-slate-200 bg-slate-50 p-3 space-y-1">
                  <div className="text-slate-500 font-medium">Largest Region Share</div>
                  <div className="text-lg font-bold font-mono text-slate-900">
                    {(regions[0].area_ratio * 100).toFixed(2)}%
                  </div>
                  <div className="text-[11px] text-slate-500">
                    Mean score: {(regions[0].mean_score * 100).toFixed(1)}%
                  </div>
                </div>
              </div>
              <img
                src={getArtifactUrl(data.analysis_id, "manipulation_highlight")}
                alt="Highlighted likely manipulated regions"
                className="w-full max-h-96 object-contain rounded-lg border border-slate-200 bg-slate-950"
              />
              <div className="overflow-x-auto rounded-lg border border-slate-200">
                <table className="w-full text-left text-xs">
                  <thead className="bg-slate-50 text-slate-600 uppercase tracking-wider">
                    <tr>
                      <th className="px-3 py-2 font-semibold">Region</th>
                      <th className="px-3 py-2 font-semibold">Box [x1, y1, x2, y2]</th>
                      <th className="px-3 py-2 font-semibold">Area</th>
                      <th className="px-3 py-2 font-semibold">Mean Anomaly Score</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {regions.slice(0, 10).map((r, i) => (
                      <tr key={i}>
                        <td className="px-3 py-2 font-semibold text-rose-700">#{i + 1}</td>
                        <td className="px-3 py-2 font-mono text-slate-800">
                          [{r.x_min}, {r.y_min}, {r.x_max}, {r.y_max}]
                        </td>
                        <td className="px-3 py-2 text-slate-700">
                          {(r.area_ratio * 100).toFixed(2)}% ({r.area_pixels.toLocaleString()} px)
                        </td>
                        <td className="px-3 py-2 font-mono font-semibold text-slate-900">
                          {(r.mean_score * 100).toFixed(1)}%
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          )}

          <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs space-y-4">
            <h3 className="text-sm font-bold text-slate-900">Evidence Fusion Breakdown</h3>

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
        </div>
      )}

      {/* Tab 2: Visual & 3D Forensics */}
      {activeTab === "visuals" && (
        <div className="space-y-5">
          <ForensicSurface3D layers={layers3D} />

          <div className="grid gap-4 sm:grid-cols-2">
            {hasHighlight && (
              <div className="rounded-xl border border-rose-200 bg-white p-4 shadow-xs space-y-2 sm:col-span-2">
                <div className="text-xs font-bold text-slate-800">
                  Highlighted Suspicious Regions (Contours &amp; Bounding Boxes)
                </div>
                <img
                  src={getArtifactUrl(data.analysis_id, "manipulation_highlight")}
                  alt="Highlighted likely manipulated regions"
                  className="w-full max-h-80 object-contain rounded border border-slate-200 bg-slate-950"
                />
              </div>
            )}
            {data.artifacts?.ela && (
              <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs space-y-2">
                <div className="text-xs font-bold text-slate-800">Error Level Analysis (ELA) Map</div>
                <img
                  src={getArtifactUrl(data.analysis_id, "ela")}
                  alt="Error Level Analysis visualization"
                  className="w-full max-h-64 object-contain rounded border border-slate-200 bg-slate-950"
                />
              </div>
            )}
            {data.artifacts?.noise && (
              <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs space-y-2">
                <div className="text-xs font-bold text-slate-800">Spatial Noise Residual Map</div>
                <img
                  src={getArtifactUrl(data.analysis_id, "noise")}
                  alt="Spatial noise residual visualization"
                  className="w-full max-h-64 object-contain rounded border border-slate-200 bg-slate-950"
                />
              </div>
            )}
            {hasOverlay && (
              <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs space-y-2 sm:col-span-2">
                <div className="text-xs font-bold text-slate-800">
                  Manipulation Overlay (Original Image + TruFor Heatmap)
                </div>
                <img
                  src={getArtifactUrl(data.analysis_id, "manipulation_overlay")}
                  alt="Manipulation overlay"
                  className="w-full max-h-80 object-contain rounded border border-slate-200 bg-slate-50"
                />
              </div>
            )}
            {hasHeatmap && (
              <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs space-y-2">
                <div className="text-xs font-bold text-slate-800">Manipulation Localization Heatmap</div>
                <img
                  src={getArtifactUrl(data.analysis_id, "manipulation_heatmap")}
                  alt="Manipulation heatmap"
                  className="w-full max-h-64 object-contain rounded border border-slate-200 bg-slate-50"
                />
              </div>
            )}
            {hasMask && (
              <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs space-y-2">
                <div className="text-xs font-bold text-slate-800">Manipulation Binary Mask</div>
                <img
                  src={getArtifactUrl(data.analysis_id, "manipulation_mask")}
                  alt="Manipulation mask"
                  className="w-full max-h-64 object-contain rounded border border-slate-200 bg-slate-50"
                />
              </div>
            )}
          </div>
        </div>
      )}

      {/* Tab 3: Forensic Indicators */}
      {activeTab === "indicators" && (
        <div className="space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200 bg-white px-4 py-3 text-xs">
            <div className="text-slate-700">
              <span className="font-bold text-slate-900">{data.forensic_findings.length}</span> forensic checks
              completed ·{" "}
              <span className="font-semibold text-amber-700">
                {data.forensic_findings.filter((f) => f.severity === "medium" || f.severity === "high").length}{" "}
                elevated notice(s)
              </span>
            </div>
            <div className="flex flex-wrap gap-1.5">
              {modules.map((mod) => (
                <button
                  key={mod}
                  type="button"
                  onClick={() => setModuleFilter(mod)}
                  className={`rounded-md border px-3 py-1 text-xs font-semibold capitalize transition-colors ${
                    moduleFilter === mod
                      ? "border-blue-800 bg-blue-900 text-white"
                      : "border-slate-300 bg-white text-slate-700 hover:bg-slate-50"
                  }`}
                >
                  {mod}
                </button>
              ))}
            </div>
          </div>
          <div className="grid gap-4 md:grid-cols-2">
            {filteredFindings.map((finding, idx) => (
              <ForensicCard key={`${finding.module}-${idx}`} finding={finding} />
            ))}
          </div>
        </div>
      )}

      {/* Tab 4: Image & EXIF Metadata */}
      {activeTab === "metadata" && data.image_info && (
        <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs space-y-4">
          <h3 className="text-sm font-bold text-slate-900">Image Properties &amp; Integrity</h3>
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

          <div className="space-y-2">
            <div className="flex items-center justify-between">
              <h4 className="text-xs font-bold text-slate-800">
                EXIF Tags ({Object.keys(exifTags).length})
              </h4>
              <button
                type="button"
                onClick={() => setShowRawExif((v) => !v)}
                className="text-xs font-semibold text-blue-800 hover:underline"
              >
                {showRawExif ? "Show table view" : "Show raw JSON"}
              </button>
            </div>

            {showRawExif ? (
              <pre className="max-h-64 overflow-auto rounded-lg bg-slate-900 p-3 text-[11px] text-slate-100">
                {Object.keys(exifTags).length > 0 ? JSON.stringify(exifTags, null, 2) : "No EXIF tags."}
              </pre>
            ) : Object.keys(exifTags).length > 0 ? (
              <div className="overflow-x-auto rounded-lg border border-slate-200">
                <table className="w-full text-left text-xs">
                  <thead className="bg-slate-50 text-slate-600">
                    <tr>
                      <th className="px-3 py-2 font-semibold">Tag</th>
                      <th className="px-3 py-2 font-semibold">Value</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {Object.entries(exifTags).map(([k, v]) => (
                      <tr key={k}>
                        <td className="px-3 py-2 font-mono font-medium text-slate-800">{k}</td>
                        <td className="px-3 py-2 text-slate-600 break-all">{String(v)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <p className="text-xs text-slate-500">No EXIF metadata tags present in this image.</p>
            )}
          </div>
        </section>
      )}
    </div>
  );
}
