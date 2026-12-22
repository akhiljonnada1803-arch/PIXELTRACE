import type {
  AnalysisStatus,
  AssessmentCategory,
  SeverityLevel,
  UncertaintyLevel,
} from "../types/api";

const ASSESSMENT_STYLES: Record<AssessmentCategory, { label: string; cls: string }> = {
  likely_authentic: {
    label: "Likely Authentic",
    cls: "bg-emerald-50 text-emerald-800 border-emerald-200",
  },
  likely_ai_generated: {
    label: "Likely AI-Generated",
    cls: "bg-amber-50 text-amber-800 border-amber-200",
  },
  likely_manipulated: {
    label: "Likely Manipulated",
    cls: "bg-rose-50 text-rose-800 border-rose-200",
  },
  inconclusive: {
    label: "Inconclusive",
    cls: "bg-slate-100 text-slate-700 border-slate-300",
  },
};

export function AssessmentBadge({ value }: { value: AssessmentCategory }) {
  const cfg = ASSESSMENT_STYLES[value] ?? ASSESSMENT_STYLES.inconclusive;
  return (
    <span className={`inline-flex items-center rounded-md border px-2.5 py-0.5 text-xs font-semibold ${cfg.cls}`}>
      {cfg.label}
    </span>
  );
}

export function StatusBadge({ value }: { value: AnalysisStatus | "success" | "unavailable" | "failed" }) {
  const map: Record<string, string> = {
    completed: "bg-blue-50 text-blue-800 border-blue-200",
    success: "bg-emerald-50 text-emerald-800 border-emerald-200",
    processing: "bg-sky-50 text-sky-800 border-sky-200",
    pending: "bg-slate-100 text-slate-700 border-slate-300",
    unavailable: "bg-slate-100 text-slate-700 border-slate-300",
    failed: "bg-rose-50 text-rose-800 border-rose-200",
  };
  return (
    <span
      className={`inline-flex items-center rounded-md border px-2 py-0.5 text-xs font-medium capitalize ${map[value] ?? "bg-slate-100 text-slate-700 border-slate-300"}`}
    >
      {value}
    </span>
  );
}

export function SeverityBadge({ value }: { value: SeverityLevel }) {
  const map: Record<SeverityLevel, string> = {
    info: "bg-slate-100 text-slate-700 border-slate-200",
    low: "bg-blue-50 text-blue-700 border-blue-200",
    medium: "bg-amber-50 text-amber-800 border-amber-200",
    high: "bg-rose-50 text-rose-800 border-rose-200",
  };
  return (
    <span className={`inline-flex items-center rounded border px-2 py-0.5 text-xs font-semibold uppercase ${map[value]}`}>
      {value}
    </span>
  );
}

export function UncertaintyBadge({ value }: { value: UncertaintyLevel }) {
  const map: Record<UncertaintyLevel, string> = {
    low: "bg-emerald-50 text-emerald-800 border-emerald-200",
    moderate: "bg-amber-50 text-amber-800 border-amber-200",
    high: "bg-slate-100 text-slate-800 border-slate-300",
  };
  return (
    <span className={`inline-flex items-center rounded-md border px-2.5 py-0.5 text-xs font-semibold capitalize ${map[value]}`}>
      {value} Uncertainty
    </span>
  );
}
