import { useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { AlertCircle, FileImage, Loader2, ShieldAlert, UploadCloud, X } from "lucide-react";
import { analyzeImage, extractApiError } from "../services/api";

const ALLOWED_TYPES = new Set(["image/jpeg", "image/png"]);
const MAX_SIZE_BYTES = 15 * 1024 * 1024;

export function NewInvestigationPage() {
  const navigate = useNavigate();
  const inputRef = useRef<HTMLInputElement>(null);

  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [dragActive, setDragActive] = useState(false);
  const [uploadPercent, setUploadPercent] = useState(0);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  function selectFile(candidate: File | null) {
    setError(null);
    if (!candidate) return;

    const nameLower = candidate.name.toLowerCase();
    const validExt = nameLower.endsWith(".jpg") || nameLower.endsWith(".jpeg") || nameLower.endsWith(".png");
    if (!ALLOWED_TYPES.has(candidate.type) && !validExt) {
      setError("Unsupported file type. Only JPEG and PNG images are accepted.");
      return;
    }
    if (candidate.size === 0) {
      setError("Selected file is empty.");
      return;
    }
    if (candidate.size > MAX_SIZE_BYTES) {
      setError("File exceeds the 15 MB upload limit.");
      return;
    }

    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setFile(candidate);
    setPreviewUrl(URL.createObjectURL(candidate));
  }

  function clearSelection() {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setFile(null);
    setPreviewUrl(null);
    setUploadPercent(0);
    setError(null);
    if (inputRef.current) inputRef.current.value = "";
  }

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (!file || submitting) return;

    try {
      setSubmitting(true);
      setError(null);
      setUploadPercent(0);
      const result = await analyzeImage(file, (pct) => setUploadPercent(pct));
      navigate(`/analysis/${result.analysis_id}`);
    } catch (err) {
      setError(extractApiError(err));
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div className="max-w-3xl mx-auto space-y-6">
      <div>
        <h2 className="text-xl font-bold text-slate-900">New Forensic Investigation</h2>
        <p className="text-sm text-slate-600">
          Submit a JPEG or PNG image for cryptographic hashing, EXIF inspection, ELA, noise &amp; compression analysis, and model evaluation.
        </p>
      </div>

      <form onSubmit={handleSubmit} className="rounded-xl border border-slate-200 bg-white p-6 shadow-xs space-y-5">
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragActive(true);
          }}
          onDragLeave={() => setDragActive(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragActive(false);
            const dropped = e.dataTransfer.files?.[0] ?? null;
            selectFile(dropped);
          }}
          onClick={() => !submitting && inputRef.current?.click()}
          role="button"
          tabIndex={0}
          onKeyDown={(e) => {
            if ((e.key === "Enter" || e.key === " ") && !submitting) inputRef.current?.click();
          }}
          aria-label="Upload image dropzone"
          className={`flex flex-col items-center justify-center rounded-xl border-2 border-dashed p-8 text-center cursor-pointer transition-colors ${
            dragActive
              ? "border-blue-700 bg-blue-50/70"
              : "border-slate-300 bg-slate-50/60 hover:border-blue-700 hover:bg-slate-50"
          }`}
        >
          <input
            ref={inputRef}
            type="file"
            accept=".jpg,.jpeg,.png,image/jpeg,image/png"
            className="hidden"
            onChange={(e) => selectFile(e.target.files?.[0] ?? null)}
          />
          <UploadCloud className="h-10 w-10 text-blue-800 mb-3" />
          <p className="text-sm font-semibold text-slate-800">
            Drag and drop an image here, or click to browse
          </p>
          <p className="mt-1 text-xs text-slate-500">Supported formats: JPEG, JPG, PNG · Maximum size: 15 MB</p>
        </div>

        {file && previewUrl && (
          <div className="flex items-center justify-between gap-4 rounded-lg border border-slate-200 bg-slate-50 p-3">
            <div className="flex items-center gap-3 min-w-0">
              <img
                src={previewUrl}
                alt="Selected preview"
                className="h-14 w-14 rounded object-cover border border-slate-200 bg-white shrink-0"
              />
              <div className="min-w-0">
                <div className="flex items-center gap-1.5 text-sm font-semibold text-slate-900 truncate">
                  <FileImage className="h-4 w-4 text-blue-700 shrink-0" />
                  <span className="truncate">{file.name}</span>
                </div>
                <div className="text-xs text-slate-500">
                  {(file.size / 1024).toFixed(1)} KB · {file.type || "image"}
                </div>
              </div>
            </div>
            {!submitting && (
              <button
                type="button"
                onClick={clearSelection}
                className="rounded-md p-1.5 text-slate-500 hover:bg-slate-200 hover:text-slate-800"
                aria-label="Remove selected file"
              >
                <X className="h-4 w-4" />
              </button>
            )}
          </div>
        )}

        {submitting && (
          <div className="space-y-2 rounded-lg border border-blue-200 bg-blue-50/70 p-4">
            <div className="flex items-center justify-between text-xs font-semibold text-blue-900">
              <span className="flex items-center gap-2">
                <Loader2 className="h-4 w-4 animate-spin" />
                {uploadPercent < 100
                  ? `Uploading image (${uploadPercent}%)…`
                  : "Running forensic pipeline & evidence fusion…"}
              </span>
              <span>{uploadPercent}%</span>
            </div>
            <div className="h-2 w-full overflow-hidden rounded-full bg-blue-200">
              <div
                className="h-full bg-blue-800 transition-all duration-200"
                style={{ width: `${uploadPercent}%` }}
              />
            </div>
          </div>
        )}

        {error && (
          <div className="flex items-start gap-2.5 rounded-lg border border-rose-200 bg-rose-50 p-3.5 text-xs text-rose-800">
            <AlertCircle className="h-4 w-4 shrink-0 mt-0.5" />
            <span>{error}</span>
          </div>
        )}

        <div className="flex items-center justify-between pt-2">
          <div className="flex items-center gap-1.5 text-xs text-slate-500">
            <ShieldAlert className="h-4 w-4 text-slate-400" />
            <span>Original image is hashed (SHA-256) and never executed.</span>
          </div>
          <button
            type="submit"
            disabled={!file || submitting}
            className="inline-flex items-center gap-2 rounded-lg bg-slate-900 px-5 py-2.5 text-sm font-semibold text-white hover:bg-blue-900 disabled:opacity-50 disabled:cursor-not-allowed transition-colors"
          >
            {submitting ? "Analyzing…" : "Run Investigation"}
          </button>
        </div>
      </form>
    </div>
  );
}
