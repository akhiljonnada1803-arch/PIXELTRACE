import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { AlertCircle, ChevronLeft, ChevronRight, FileText } from "lucide-react";
import { AssessmentBadge, StatusBadge } from "../components/Badges";
import { extractApiError, getReportUrl, listAnalyses } from "../services/api";
import type { AnalysisListResponse } from "../types/api";

const PAGE_SIZE = 10;

export function HistoryPage() {
  const [data, setData] = useState<AnalysisListResponse | null>(null);
  const [offset, setOffset] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    async function load() {
      try {
        setLoading(true);
        setError(null);
        const res = await listAnalyses(PAGE_SIZE, offset);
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
  }, [offset]);

  const total = data?.total ?? 0;
  const currentPage = Math.floor(offset / PAGE_SIZE) + 1;
  const totalPages = Math.max(1, Math.ceil(total / PAGE_SIZE));

  return (
    <div className="space-y-5">
      <div>
        <h2 className="text-xl font-bold text-slate-900">Investigation History</h2>
        <p className="text-sm text-slate-600">Browse persisted forensic investigations and download reports.</p>
      </div>

      {error && (
        <div className="flex items-start gap-2.5 rounded-lg border border-rose-200 bg-rose-50 p-4 text-sm text-rose-800">
          <AlertCircle className="h-5 w-5 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      <div className="rounded-xl border border-slate-200 bg-white shadow-xs overflow-hidden">
        {loading ? (
          <div className="p-8 text-center text-sm text-slate-500">Loading investigation history…</div>
        ) : data && data.items.length > 0 ? (
          <>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-50 text-slate-600 uppercase tracking-wider border-b border-slate-200">
                  <tr>
                    <th className="px-5 py-3 font-semibold">Investigation ID</th>
                    <th className="px-5 py-3 font-semibold">Image Name</th>
                    <th className="px-5 py-3 font-semibold">Analysis Date</th>
                    <th className="px-5 py-3 font-semibold">Assessment</th>
                    <th className="px-5 py-3 font-semibold">Status</th>
                    <th className="px-5 py-3 font-semibold text-right">Actions</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {data.items.map((item) => (
                    <tr key={item.analysis_id} className="hover:bg-slate-50">
                      <td className="px-5 py-3 font-mono text-slate-700">
                        <Link to={`/analysis/${item.analysis_id}`} className="text-blue-900 hover:underline">
                          {item.analysis_id}
                        </Link>
                      </td>
                      <td className="px-5 py-3 font-medium text-slate-900">
                        {item.original_filename ?? "Unnamed"}
                      </td>
                      <td className="px-5 py-3 text-slate-500">
                        {new Date(item.created_at).toLocaleString()}
                      </td>
                      <td className="px-5 py-3">
                        <AssessmentBadge value={item.overall_assessment} />
                      </td>
                      <td className="px-5 py-3">
                        <StatusBadge value={item.status} />
                      </td>
                      <td className="px-5 py-3 text-right space-x-3">
                        <Link
                          to={`/analysis/${item.analysis_id}`}
                          className="font-semibold text-blue-800 hover:underline"
                        >
                          Details
                        </Link>
                        <a
                          href={getReportUrl(item.analysis_id)}
                          className="inline-flex items-center gap-1 font-semibold text-slate-700 hover:text-slate-900"
                        >
                          <FileText className="h-3.5 w-3.5" />
                          PDF
                        </a>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="flex items-center justify-between border-t border-slate-200 bg-slate-50 px-5 py-3 text-xs text-slate-600">
              <span>
                Page {currentPage} of {totalPages} ({total} total)
              </span>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  disabled={offset === 0}
                  onClick={() => setOffset((o) => Math.max(0, o - PAGE_SIZE))}
                  className="inline-flex items-center gap-1 rounded border border-slate-300 bg-white px-2.5 py-1 font-medium hover:bg-slate-100 disabled:opacity-40"
                >
                  <ChevronLeft className="h-3.5 w-3.5" /> Previous
                </button>
                <button
                  type="button"
                  disabled={offset + PAGE_SIZE >= total}
                  onClick={() => setOffset((o) => o + PAGE_SIZE)}
                  className="inline-flex items-center gap-1 rounded border border-slate-300 bg-white px-2.5 py-1 font-medium hover:bg-slate-100 disabled:opacity-40"
                >
                  Next <ChevronRight className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>
          </>
        ) : (
          <div className="p-8 text-center text-sm text-slate-500">
            No investigations found.{" "}
            <Link to="/new" className="font-semibold text-blue-800 hover:underline">
              Start an investigation
            </Link>
            .
          </div>
        )}
      </div>
    </div>
  );
}
