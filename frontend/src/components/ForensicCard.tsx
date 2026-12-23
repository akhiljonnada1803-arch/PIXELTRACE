import { useState } from "react";
import { ChevronDown, ChevronUp, Info } from "lucide-react";
import type { ForensicFinding, SeverityLevel } from "../types/api";

const MODULE_INFO: Record<string, { label: string; purpose: string }> = {
  hashing: {
    label: "File Fingerprint",
    purpose: "Confirms the uploaded file has not been altered during analysis.",
  },
  metadata: {
    label: "Hidden File Info",
    purpose: "Checks camera details, editing apps, and embedded AI origin labels.",
  },
  ela: {
    label: "Compression Check (ELA)",
    purpose: "Looks for patches saved at different quality levels.",
  },
  noise: {
    label: "Noise & Texture Check",
    purpose: "Checks whether image grain looks consistent across the picture.",
  },
  compression: {
    label: "Saving History",
    purpose: "Looks for signs of heavy or repeated saving, common in shared images.",
  },
};

const SEVERITY_ACCENT: Record<SeverityLevel, string> = {
  info: "border-l-slate-300",
  low: "border-l-blue-500",
  medium: "border-l-amber-500",
  high: "border-l-rose-600",
};

const SEVERITY_PILL: Record<SeverityLevel, { label: string; cls: string }> = {
  info: { label: "Normal", cls: "bg-slate-100 text-slate-700 border-slate-200" },
  low: { label: "Minor Note", cls: "bg-blue-50 text-blue-700 border-blue-200" },
  medium: { label: "Needs Review", cls: "bg-amber-50 text-amber-800 border-amber-200" },
  high: { label: "Strong Flag", cls: "bg-rose-50 text-rose-800 border-rose-200" },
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

function friendlyText(text: string): string {
  return text
    .replaceAll("compositeWithTrainedAlgorithmicMedia", "AI-Edited / Composite")
    .replaceAll("trainedAlgorithmicMedia", "AI-Generated")
    .replaceAll("digitalCapture", "Camera Captured")
    .replaceAll("signingCredential.untrusted", "unverified certificate");
}

export function ForensicCard({ finding }: { finding: ForensicFinding }) {
  const [showTechnical, setShowTechnical] = useState(false);
  const modMeta = MODULE_INFO[finding.module] ?? {
    label: finding.module,
    purpose: "Automated image check.",
  };
  const pill = SEVERITY_PILL[finding.severity];

  const detailEntries = Object.entries(finding.details ?? {}).filter(
    ([k, v]) => k !== "sha256" && v !== null && v !== undefined && typeof v !== "object"
  );

  return (
    <div
      className={`rounded-xl border border-slate-200 border-l-4 ${SEVERITY_ACCENT[finding.severity]} bg-white p-5 shadow-xs flex flex-col justify-between gap-3`}
    >
      <div className="space-y-3">
        <div className="flex items-start justify-between gap-3">
          <div>
            <span className="text-[11px] font-semibold uppercase tracking-wider text-blue-800">
              {modMeta.label}
            </span>
            <h4 className="text-sm font-bold text-slate-900 mt-0.5">{finding.indicator_name}</h4>
            <p className="text-xs text-slate-500 mt-0.5">{modMeta.purpose}</p>
          </div>
          <span
            className={`inline-flex shrink-0 items-center rounded-md border px-2 py-0.5 text-[11px] font-semibold ${pill.cls}`}
          >
            {pill.label}
          </span>
        </div>

        <div className="rounded-lg bg-slate-50 border border-slate-100 p-3 text-xs text-slate-800 leading-relaxed">
          {friendlyText(finding.interpretation)}
        </div>
      </div>

      <div className="border-t border-slate-100 pt-2.5 space-y-2 text-xs">
        <div className="flex items-start gap-1.5 text-slate-500">
          <Info className="h-3.5 w-3.5 shrink-0 mt-0.5 text-slate-400" />
          <span>{finding.limitations}</span>
        </div>

        <button
          type="button"
          onClick={() => setShowTechnical((s) => !s)}
          className="inline-flex items-center gap-1 text-[11px] font-semibold text-blue-800 hover:underline"
        >
          {showTechnical ? (
            <>
              <ChevronUp className="h-3 w-3" /> Hide technical details
            </>
          ) : (
            <>
              <ChevronDown className="h-3 w-3" /> Show technical details
            </>
          )}
        </button>

        {showTechnical && (
          <div className="space-y-2 pt-1">
            {detailEntries.length > 0 && (
              <div className="grid grid-cols-2 sm:grid-cols-3 gap-2">
                {detailEntries.slice(0, 9).map(([k, v]) => (
                  <div key={k} className="rounded-md border border-slate-200 bg-slate-50 px-2.5 py-1.5">
                    <div className="text-[10px] font-medium text-slate-500 truncate">{formatDetailKey(k)}</div>
                    <div className="text-xs font-semibold text-slate-900 font-mono truncate">
                      {formatDetailValue(k, v)}
                    </div>
                  </div>
                ))}
              </div>
            )}
            <div className="rounded bg-slate-900 px-3 py-2 font-mono text-[11px] text-slate-100 break-all">
              {finding.observed_result}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
