import { useState } from "react";
import { ChevronDown, ChevronUp, Info } from "lucide-react";
import type { ForensicFinding, SeverityLevel } from "../types/api";
import { SeverityBadge } from "./Badges";

const MODULE_INFO: Record<string, { label: string; purpose: string }> = {
  hashing: {
    label: "Cryptographic Integrity",
    purpose: "Creates a unique SHA-256 fingerprint to verify the file is not altered after upload.",
  },
  metadata: {
    label: "Metadata & Provenance",
    purpose: "Checks embedded EXIF camera tags, dimensions, color profile, and editing software traces.",
  },
  ela: {
    label: "Error Level Analysis (ELA)",
    purpose: "Re-saves the image at 90% JPEG quality to spot regions with different compression histories.",
  },
  noise: {
    label: "Spatial Noise Consistency",
    purpose: "Measures high-frequency sensor/pixel noise across a 4×4 grid to spot unnatural smoothing or splicing.",
  },
  compression: {
    label: "Compression & Block Artifacts",
    purpose: "Inspects JPEG quantization tables and 8×8 DCT block edges for signs of heavy or repeated saving.",
  },
};

const SEVERITY_ACCENT: Record<SeverityLevel, string> = {
  info: "border-l-slate-300",
  low: "border-l-blue-500",
  medium: "border-l-amber-500",
  high: "border-l-rose-600",
};

function formatDetailKey(key: string): string {
  return key
    .replace(/_/g, " ")
    .replace(/\b\w/g, (c) => c.toUpperCase());
}

function formatDetailValue(key: string, val: unknown): string {
  if (val === null || val === undefined) return "N/A";
  if (typeof val === "boolean") return val ? "Yes" : "No";
  if (typeof val === "number") {
    if (key.includes("ratio") && val <= 1) return `${(val * 100).toFixed(2)}%`;
    return Number.isInteger(val) ? String(val) : val.toFixed(2);
  }
  return String(val);
}

export function ForensicCard({ finding }: { finding: ForensicFinding }) {
  const [showTechnical, setShowTechnical] = useState(false);
  const modMeta = MODULE_INFO[finding.module] ?? {
    label: finding.module,
    purpose: "Automated digital forensic check.",
  };

  const detailEntries = Object.entries(finding.details ?? {}).filter(
    ([k, v]) => k !== "sha256" && v !== null && v !== undefined && typeof v !== "object"
  );

  return (
    <div
      className={`rounded-xl border border-slate-200 border-l-4 ${SEVERITY_ACCENT[finding.severity]} bg-white p-5 shadow-xs flex flex-col justify-between gap-3`}
    >
      <div className="space-y-3">
        {/* Header */}
        <div className="flex items-start justify-between gap-3">
          <div>
            <span className="text-[11px] font-semibold uppercase tracking-wider text-blue-800">
              {modMeta.label}
            </span>
            <h4 className="text-sm font-bold text-slate-900 mt-0.5">{finding.indicator_name}</h4>
            <p className="text-xs text-slate-500 mt-0.5">{modMeta.purpose}</p>
          </div>
          <SeverityBadge value={finding.severity} />
        </div>

        {/* Plain-English Interpretation */}
        <div className="rounded-lg bg-slate-50 border border-slate-100 p-3 text-xs text-slate-800 leading-relaxed">
          <span className="font-semibold text-slate-900">Finding: </span>
          {finding.interpretation}
        </div>

        {/* Clean Metric Chips */}
        {detailEntries.length > 0 ? (
          <div className="grid grid-cols-2 sm:grid-cols-3 gap-2">
            {detailEntries.slice(0, 6).map(([k, v]) => (
              <div key={k} className="rounded-md border border-slate-200 bg-white px-2.5 py-1.5">
                <div className="text-[10px] font-medium text-slate-500 truncate">{formatDetailKey(k)}</div>
                <div className="text-xs font-semibold text-slate-900 font-mono truncate">
                  {formatDetailValue(k, v)}
                </div>
              </div>
            ))}
          </div>
        ) : (
          <div className="rounded-md bg-slate-50 px-2.5 py-1.5 font-mono text-[11px] text-slate-700 break-all">
            {finding.observed_result}
          </div>
        )}
      </div>

      {/* Limitations + Raw Toggle */}
      <div className="border-t border-slate-100 pt-2.5 space-y-2 text-xs">
        <div className="flex items-start gap-1.5 text-slate-500">
          <Info className="h-3.5 w-3.5 shrink-0 mt-0.5 text-slate-400" />
          <span>
            <strong className="text-slate-600">Caveat:</strong> {finding.limitations}
          </span>
        </div>

        <button
          type="button"
          onClick={() => setShowTechnical((s) => !s)}
          className="inline-flex items-center gap-1 text-[11px] font-semibold text-blue-800 hover:underline"
        >
          {showTechnical ? (
            <>
              <ChevronUp className="h-3 w-3" /> Hide raw measurement
            </>
          ) : (
            <>
              <ChevronDown className="h-3 w-3" /> View raw measurement
            </>
          )}
        </button>

        {showTechnical && (
          <div className="rounded bg-slate-900 px-3 py-2 font-mono text-[11px] text-slate-100 break-all">
            {finding.observed_result}
          </div>
        )}
      </div>
    </div>
  );
}
