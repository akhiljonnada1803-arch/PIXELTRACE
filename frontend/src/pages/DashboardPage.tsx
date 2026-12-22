import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { AlertCircle, ArrowRight, Cpu, FileCheck2, FolderSearch, Upload } from "lucide-react";
import { AssessmentBadge, StatusBadge, UncertaintyBadge } from "../components/Badges";
import { extractApiError, getAnalysis, getModelsStatus, listAnalyses } from "../services/api";
import type { AnalysisListResponse, AnalysisResponse, ModelsStatusResponse } from "../types/api";

export function DashboardPage() {
  const [history, setHistory] = useState<AnalysisListResponse | null>(null);
  const [models, setModels] = useState<ModelsStatusResponse | null>(null);
  const [latest, setLatest] = useState<AnalysisResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    async function load() {
      try {
        setLoading(true);
        setError(null);
        const [histRes, modRes] = await Promise.all([listAnalyses(5, 0), getModelsStatus()]);
        if (!active) return;
        setHistory(histRes);
        setModels(modRes);
        if (histRes.items.length > 0) {
          const latestDetail = await getAnalysis(histRes.items[0].analysis_id);
          if (active) setLatest(latestDetail);
        }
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
  }, []);

  if (loading) {
    return (
      <div className="space-y-4">
        <div className="h-8 w-56 animate-pulse rounded bg-slate-200" />
        <div className="grid gap-4 sm:grid-cols-3">
          {[1, 2, 3].map((i) => (
            <div key={i} className="h-28 animate-pulse rounded-xl bg-slate-200" />
          ))}
        </div>
      </div>
    );
  }

  const aiReady = models?.ai_detector.available ?? false;
  const manipReady = models?.manipulation_detector.available ?? false;
  const activeModels = Number(aiReady) + Number(manipReady);

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
        <div>
          <h2 className="text-xl font-bold text-slate-900">Forensic Operations Dashboard</h2>
          <p className="text-sm text-slate-600">
            Live investigation summary, detector availability, and recent case activity.
          </p>
        </div>
        <Link
          to="/new"
          className="inline-flex items-center justify-center gap-2 rounded-lg bg-blue-900 px-4 py-2.5 text-sm font-semibold text-white hover:bg-blue-800 transition-colors"
        >
          <Upload className="h-4 w-4" />
          Start New Investigation
        </Link>
      </div>

      {error && (
        <div className="flex items-start gap-3 rounded-lg border border-rose-200 bg-rose-50 p-4 text-sm text-rose-800">
          <AlertCircle className="h-5 w-5 shrink-0 mt-0.5" />
          <div>{error}</div>
        </div>
      )}

      {/* KPI Summary Cards */}
      <div className="grid gap-4 sm:grid-cols-3">
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <div className="flex items-center justify-between text-xs font-semibold uppercase tracking-wider text-slate-500">
            <span>Total Investigations</span>
            <FolderSearch className="h-4 w-4 text-blue-700" />
          </div>
          <div className="mt-2 text-3xl font-bold text-slate-900">{history?.total ?? 0}</div>
          <p className="mt-1 text-xs text-slate-500">Persisted in SQLite forensic store</p>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <div className="flex items-center justify-between text-xs font-semibold uppercase tracking-wider text-slate-500">
            <span>ML Models Ready</span>
            <Cpu className="h-4 w-4 text-blue-700" />
          </div>
          <div className="mt-2 text-3xl font-bold text-slate-900">{activeModels} / 2</div>
          <p className="mt-1 text-xs text-slate-500">
            AI: {aiReady ? "Available" : "Unavailable"} · Manipulation: {manipReady ? "Available" : "Unavailable"}
          </p>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <div className="flex items-center justify-between text-xs font-semibold uppercase tracking-wider text-slate-500">
            <span>Latest Assessment</span>
            <FileCheck2 className="h-4 w-4 text-blue-700" />
          </div>
          <div className="mt-2">
            {latest ? (
              <div className="space-y-1.5">
                <AssessmentBadge value={latest.overall_assessment} />
                <div className="text-xs text-slate-500 truncate">{latest.image_info?.original_filename ?? latest.analysis_id}</div>
              </div>
            ) : (
              <span className="text-sm text-slate-500">No investigations yet</span>
            )}
          </div>
        </div>
      </div>

      {/* Latest Analysis Overview */}
      {latest && (
        <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3">
            <div>
              <h3 className="text-sm font-bold text-slate-900">Latest Investigation Result</h3>
              <p className="text-xs text-slate-500 font-mono">ID: {latest.analysis_id}</p>
            </div>
            <div className="flex items-center gap-2">
              <AssessmentBadge value={latest.overall_assessment} />
              <UncertaintyBadge value={latest.uncertainty_level} />
              <Link
                to={`/analysis/${latest.analysis_id}`}
                className="inline-flex items-center gap-1 text-xs font-semibold text-blue-800 hover:underline ml-2"
              >
                Open Workspace <ArrowRight className="h-3.5 w-3.5" />
              </Link>
            </div>
          </div>
          <div className="mt-4 grid gap-4 sm:grid-cols-3 text-xs">
            <div className="rounded-lg bg-slate-50 p-3">
              <div className="font-semibold text-slate-600">Image</div>
              <div className="mt-1 font-medium text-slate-900 truncate">
                {latest.image_info?.original_filename ?? "N/A"}
              </div>
              <div className="text-slate-500">
                {latest.image_info ? `${latest.image_info.width}×${latest.image_info.height} (${latest.image_info.stored_format})` : ""}
              </div>
            </div>
            <div className="rounded-lg bg-slate-50 p-3">
              <div className="font-semibold text-slate-600">AI Detector</div>
              <div className="mt-1 flex items-center gap-2">
                <StatusBadge value={latest.ai_detection.status} />
                <span className="text-slate-700">{latest.ai_detection.prediction ?? "No prediction"}</span>
              </div>
            </div>
            <div className="rounded-lg bg-slate-50 p-3">
              <div className="font-semibold text-slate-600">Manipulation Detector</div>
              <div className="mt-1 flex items-center gap-2">
                <StatusBadge value={latest.manipulation_detection.status} />
                <span className="text-slate-700">{latest.manipulation_detection.prediction ?? "No prediction"}</span>
              </div>
            </div>
          </div>
        </section>
      )}

      {/* Recent Investigations */}
      <section className="rounded-xl border border-slate-200 bg-white shadow-xs overflow-hidden">
        <div className="flex items-center justify-between border-b border-slate-200 px-5 py-3.5">
          <h3 className="text-sm font-bold text-slate-900">Recent Investigations</h3>
          <Link to="/history" className="text-xs font-semibold text-blue-800 hover:underline">
            View all
          </Link>
        </div>
        {history && history.items.length > 0 ? (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-50 text-slate-600 uppercase tracking-wider">
                <tr>
                  <th className="px-5 py-3 font-semibold">Image</th>
                  <th className="px-5 py-3 font-semibold">Investigation ID</th>
                  <th className="px-5 py-3 font-semibold">Assessment</th>
                  <th className="px-5 py-3 font-semibold">Status</th>
                  <th className="px-5 py-3 font-semibold">Created</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {history.items.map((item) => (
                  <tr key={item.analysis_id} className="hover:bg-slate-50/80">
                    <td className="px-5 py-3 font-medium text-slate-900">
                      <Link to={`/analysis/${item.analysis_id}`} className="text-blue-900 hover:underline">
                        {item.original_filename ?? "Unnamed"}
                      </Link>
                    </td>
                    <td className="px-5 py-3 font-mono text-slate-600">{item.analysis_id.slice(0, 12)}…</td>
                    <td className="px-5 py-3">
                      <AssessmentBadge value={item.overall_assessment} />
                    </td>
                    <td className="px-5 py-3">
                      <StatusBadge value={item.status} />
                    </td>
                    <td className="px-5 py-3 text-slate-500">
                      {new Date(item.created_at).toLocaleString()}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <div className="p-8 text-center text-sm text-slate-500">
            No investigations recorded yet. Upload an image to begin forensic analysis.
          </div>
        )}
      </section>
    </div>
  );
}
