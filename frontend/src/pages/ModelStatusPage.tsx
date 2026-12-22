import { useEffect, useState } from "react";
import { AlertCircle, CheckCircle2, Cpu, Database, Server, XCircle } from "lucide-react";
import { extractApiError, getHealth, getModelsStatus } from "../services/api";
import type { HealthResponse, ModelStatusDetail, ModelsStatusResponse } from "../types/api";

function ModelCard({ title, detail }: { title: string; detail: ModelStatusDetail }) {
  return (
    <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs space-y-3">
      <div className="flex items-start justify-between gap-3">
        <div>
          <span className="text-[11px] font-semibold uppercase tracking-wider text-blue-700">{detail.task}</span>
          <h3 className="text-base font-bold text-slate-900">{title}</h3>
        </div>
        {detail.available ? (
          <span className="inline-flex items-center gap-1 rounded-md border border-emerald-200 bg-emerald-50 px-2.5 py-1 text-xs font-semibold text-emerald-800">
            <CheckCircle2 className="h-3.5 w-3.5" /> Available
          </span>
        ) : (
          <span className="inline-flex items-center gap-1 rounded-md border border-slate-300 bg-slate-100 px-2.5 py-1 text-xs font-semibold text-slate-700">
            <XCircle className="h-3.5 w-3.5" /> Unavailable
          </span>
        )}
      </div>

      <dl className="grid grid-cols-2 gap-3 text-xs border-t border-slate-100 pt-3">
        <div>
          <dt className="text-slate-500">Model Identifier</dt>
          <dd className="font-mono font-medium text-slate-900">{detail.model_name}</dd>
        </div>
        <div>
          <dt className="text-slate-500">Version</dt>
          <dd className="font-mono font-medium text-slate-900">{detail.model_version}</dd>
        </div>
        <div>
          <dt className="text-slate-500">Weights Directory</dt>
          <dd className="font-mono text-slate-800">models/{detail.weights_dir}/</dd>
        </div>
        <div>
          <dt className="text-slate-500">Expected Weights</dt>
          <dd className="font-mono text-slate-800">{detail.expected_files.join(", ")}</dd>
        </div>
      </dl>

      <div className="rounded-lg bg-slate-50 p-3 text-xs text-slate-600">{detail.notes}</div>
    </div>
  );
}

export function ModelStatusPage() {
  const [models, setModels] = useState<ModelsStatusResponse | null>(null);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    async function load() {
      try {
        setLoading(true);
        const [m, h] = await Promise.all([getModelsStatus(), getHealth()]);
        if (active) {
          setModels(m);
          setHealth(h);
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

  if (loading) return <div className="text-sm text-slate-500">Checking backend and model status…</div>;

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-xl font-bold text-slate-900">Model &amp; System Status</h2>
        <p className="text-sm text-slate-600">
          Real-time availability of AI detection pipelines and backend forensic services.
        </p>
      </div>

      {error && (
        <div className="flex items-start gap-2.5 rounded-lg border border-rose-200 bg-rose-50 p-4 text-sm text-rose-800">
          <AlertCircle className="h-5 w-5 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {health && (
        <div className="grid gap-4 sm:grid-cols-3">
          <div className="rounded-xl border border-slate-200 bg-white p-4 flex items-center gap-3">
            <Server className="h-5 w-5 text-blue-800" />
            <div className="text-xs">
              <div className="text-slate-500">Backend Service</div>
              <div className="font-semibold text-slate-900">
                {health.app_name} v{health.version} ({health.status})
              </div>
            </div>
          </div>
          <div className="rounded-xl border border-slate-200 bg-white p-4 flex items-center gap-3">
            <Database className="h-5 w-5 text-blue-800" />
            <div className="text-xs">
              <div className="text-slate-500">SQLite Persistence</div>
              <div className="font-semibold text-slate-900 capitalize">{health.database}</div>
            </div>
          </div>
          <div className="rounded-xl border border-slate-200 bg-white p-4 flex items-center gap-3">
            <Cpu className="h-5 w-5 text-blue-800" />
            <div className="text-xs">
              <div className="text-slate-500">Device Mode</div>
              <div className="font-semibold text-slate-900">Auto (CUDA if available, else CPU)</div>
            </div>
          </div>
        </div>
      )}

      {models && (
        <div className="grid gap-5 md:grid-cols-2">
          <ModelCard title="Model 1: AI-Generated Image Detector" detail={models.ai_detector} />
          <ModelCard title="Model 2: Manipulation & Localization Detector" detail={models.manipulation_detector} />
        </div>
      )}
    </div>
  );
}
