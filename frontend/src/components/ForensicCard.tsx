import type { ForensicFinding } from "../types/api";
import { SeverityBadge } from "./Badges";

export function ForensicCard({ finding }: { finding: ForensicFinding }) {
  return (
    <div className="rounded-lg border border-slate-200 bg-white p-4 shadow-xs">
      <div className="flex items-start justify-between gap-3">
        <div>
          <span className="text-[11px] font-semibold uppercase tracking-wider text-blue-700">
            {finding.module}
          </span>
          <h4 className="text-sm font-semibold text-slate-900">{finding.indicator_name}</h4>
        </div>
        <SeverityBadge value={finding.severity} />
      </div>
      <div className="mt-2.5 space-y-2 text-xs">
        <div className="rounded bg-slate-50 px-2.5 py-1.5 font-mono text-slate-800 break-all">
          {finding.observed_result}
        </div>
        <p className="text-slate-700 leading-relaxed">{finding.interpretation}</p>
        <p className="text-slate-500 border-t border-slate-100 pt-2">
          <span className="font-semibold text-slate-600">Limitations:</span> {finding.limitations}
        </p>
      </div>
    </div>
  );
}
