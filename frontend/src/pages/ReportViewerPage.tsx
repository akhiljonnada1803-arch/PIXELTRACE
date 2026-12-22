import { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { AlertCircle, ArrowLeft, Download, Loader2 } from "lucide-react";
import { extractApiError, fetchReportBlob, getReportUrl } from "../services/api";

export function ReportViewerPage() {
  const { analysisId } = useParams<{ analysisId: string }>();
  const [pdfUrl, setPdfUrl] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    let objectUrl: string | null = null;

    async function load() {
      if (!analysisId) return;
      try {
        setLoading(true);
        setError(null);
        const blob = await fetchReportBlob(analysisId);
        objectUrl = URL.createObjectURL(blob);
        if (active) setPdfUrl(objectUrl);
      } catch (err) {
        if (active) setError(extractApiError(err));
      } finally {
        if (active) setLoading(false);
      }
    }
    load();
    return () => {
      active = false;
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [analysisId]);

  if (!analysisId) return null;

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <Link
            to={`/analysis/${analysisId}`}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50"
          >
            <ArrowLeft className="h-3.5 w-3.5" /> Back to Investigation
          </Link>
          <div>
            <h2 className="text-lg font-bold text-slate-900">Forensic PDF Report</h2>
            <p className="text-xs font-mono text-slate-500">ID: {analysisId}</p>
          </div>
        </div>

        <a
          href={getReportUrl(analysisId)}
          download={`pixeltrace-${analysisId}.pdf`}
          className="inline-flex items-center gap-1.5 rounded-lg bg-slate-900 px-4 py-2 text-xs font-semibold text-white hover:bg-blue-900"
        >
          <Download className="h-4 w-4" /> Download PDF
        </a>
      </div>

      {loading && (
        <div className="flex items-center justify-center rounded-xl border border-slate-200 bg-white p-12 text-sm text-slate-600 gap-2">
          <Loader2 className="h-4 w-4 animate-spin" /> Generating PDF investigation report…
        </div>
      )}

      {error && (
        <div className="flex items-start gap-2.5 rounded-lg border border-rose-200 bg-rose-50 p-4 text-sm text-rose-800">
          <AlertCircle className="h-5 w-5 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {pdfUrl && !loading && !error && (
        <div className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-xs">
          <iframe
            title={`PIXELTRACE Report ${analysisId}`}
            src={pdfUrl}
            className="h-[78vh] w-full"
          />
        </div>
      )}
    </div>
  );
}
