"""VERITAS Automated Test Runner (stdlib-only core).

Runs available VERITAS detector interfaces (in-process services) or a live HTTP
API endpoint over a configurable dataset directory/manifest, records actual
predictions and inference timing to JSON or CSV, and handles missing models
gracefully without ever fabricating predictions.
"""

from __future__ import annotations

import argparse
import csv
import json
import mimetypes
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional
from uuid import uuid4

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png"}


@dataclass
class SampleCase:
    image_path: Path
    ground_truth: Optional[str] = None
    category: Optional[str] = None


@dataclass
class RunnerResult:
    analysis_id: str
    task: str
    image_path: str
    category: Optional[str]
    ground_truth: Optional[str]
    model_name: Optional[str]
    model_version: Optional[str]
    status: str
    prediction: Optional[str]
    confidence: Optional[float]
    localization_available: bool
    processing_time_ms: Optional[int]
    wall_time_ms: int
    error: Optional[str]


def discover_samples(dataset_dir: Path, manifest_path: Optional[Path] = None) -> list[SampleCase]:
    """Load labeled samples from a CSV/JSON manifest or infer labels from subfolders."""
    if manifest_path is not None:
        return _load_manifest(manifest_path, dataset_dir)

    if not dataset_dir.exists():
        return []

    samples: list[SampleCase] = []
    for path in sorted(dataset_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        rel = path.relative_to(dataset_dir)
        inferred_label = rel.parts[0] if len(rel.parts) > 1 else None
        samples.append(SampleCase(image_path=path, ground_truth=inferred_label, category=inferred_label))
    return samples


def _load_manifest(manifest_path: Path, dataset_dir: Path) -> list[SampleCase]:
    samples: list[SampleCase] = []
    suffix = manifest_path.suffix.lower()
    if suffix == ".csv":
        with manifest_path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
    elif suffix == ".json":
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        rows = payload["samples"] if isinstance(payload, dict) and "samples" in payload else list(payload)
    else:
        raise ValueError(f"Unsupported manifest format '{suffix}'. Use .csv or .json.")

    for row in rows:
        raw_path = Path(row["image_path"])
        resolved = raw_path if raw_path.is_absolute() else (dataset_dir / raw_path)
        gt = row.get("label") or row.get("ground_truth")
        category = row.get("category") or gt
        samples.append(SampleCase(image_path=resolved, ground_truth=gt, category=category))
    return samples


def _load_backend_service(task: str) -> tuple[Optional[Any], Optional[str]]:
    if str(BACKEND_DIR) not in sys.path:
        sys.path.insert(0, str(BACKEND_DIR))
    try:
        if task == "ai_generation":
            from app.services.ai_detector import AIDetectorService

            return AIDetectorService(), None
        if task == "manipulation":
            from app.services.manipulation_detector import ManipulationDetectorService

            return ManipulationDetectorService(), None
        return None, f"Unsupported task '{task}'."
    except Exception as exc:  # pragma: no cover - defensive import isolation
        return None, f"{type(exc).__name__}: {exc}"


def run_service_mode(samples: list[SampleCase], tasks: list[str]) -> list[RunnerResult]:
    results: list[RunnerResult] = []
    for task in tasks:
        service, load_err = _load_backend_service(task)
        available = False
        if service is not None:
            try:
                available = bool(service.is_available())
            except Exception as exc:
                load_err = f"is_available() failed: {type(exc).__name__}: {exc}"

        for sample in samples:
            analysis_id = uuid4().hex
            start = time.perf_counter()
            if service is None:
                results.append(
                    RunnerResult(
                        analysis_id=analysis_id,
                        task=task,
                        image_path=str(sample.image_path),
                        category=sample.category,
                        ground_truth=sample.ground_truth,
                        model_name=None,
                        model_version=None,
                        status="unavailable",
                        prediction=None,
                        confidence=None,
                        localization_available=False,
                        processing_time_ms=None,
                        wall_time_ms=int((time.perf_counter() - start) * 1000),
                        error=load_err or "Detector service could not be imported.",
                    )
                )
                continue

            if not sample.image_path.is_file():
                results.append(
                    RunnerResult(
                        analysis_id=analysis_id,
                        task=task,
                        image_path=str(sample.image_path),
                        category=sample.category,
                        ground_truth=sample.ground_truth,
                        model_name=getattr(service, "model_name", None),
                        model_version=getattr(service, "model_version", None),
                        status="failed",
                        prediction=None,
                        confidence=None,
                        localization_available=False,
                        processing_time_ms=None,
                        wall_time_ms=int((time.perf_counter() - start) * 1000),
                        error="Sample file not found.",
                    )
                )
                continue

            if not available:
                # Call predict() when safe so stub metadata/error messages match production.
                try:
                    output = service.predict(sample.image_path, analysis_id)
                    results.append(
                        RunnerResult(
                            analysis_id=analysis_id,
                            task=task,
                            image_path=str(sample.image_path),
                            category=sample.category,
                            ground_truth=sample.ground_truth,
                            model_name=output.model_name,
                            model_version=output.model_version,
                            status=output.status,
                            prediction=output.prediction,
                            confidence=output.confidence,
                            localization_available=bool(output.localization_available),
                            processing_time_ms=output.processing_time_ms,
                            wall_time_ms=int((time.perf_counter() - start) * 1000),
                            error=output.error or "Model reported unavailable.",
                        )
                    )
                except Exception as exc:
                    results.append(
                        RunnerResult(
                            analysis_id=analysis_id,
                            task=task,
                            image_path=str(sample.image_path),
                            category=sample.category,
                            ground_truth=sample.ground_truth,
                            model_name=getattr(service, "model_name", None),
                            model_version=getattr(service, "model_version", None),
                            status="unavailable",
                            prediction=None,
                            confidence=None,
                            localization_available=False,
                            processing_time_ms=None,
                            wall_time_ms=int((time.perf_counter() - start) * 1000),
                            error=f"Model unavailable ({type(exc).__name__}: {exc})",
                        )
                    )
                continue

            try:
                output = service.predict(sample.image_path, analysis_id)
                results.append(
                    RunnerResult(
                        analysis_id=analysis_id,
                        task=output.task,
                        image_path=str(sample.image_path),
                        category=sample.category,
                        ground_truth=sample.ground_truth,
                        model_name=output.model_name,
                        model_version=output.model_version,
                        status=output.status,
                        prediction=output.prediction,
                        confidence=output.confidence,
                        localization_available=bool(output.localization_available),
                        processing_time_ms=output.processing_time_ms,
                        wall_time_ms=int((time.perf_counter() - start) * 1000),
                        error=output.error,
                    )
                )
            except Exception as exc:
                results.append(
                    RunnerResult(
                        analysis_id=analysis_id,
                        task=task,
                        image_path=str(sample.image_path),
                        category=sample.category,
                        ground_truth=sample.ground_truth,
                        model_name=getattr(service, "model_name", None),
                        model_version=getattr(service, "model_version", None),
                        status="failed",
                        prediction=None,
                        confidence=None,
                        localization_available=False,
                        processing_time_ms=None,
                        wall_time_ms=int((time.perf_counter() - start) * 1000),
                        error=f"{type(exc).__name__}: {exc}",
                    )
                )
    return results


def _post_multipart(url: str, image_path: Path, timeout_sec: float) -> tuple[int, str]:
    boundary = f"----VeritasBoundary{uuid4().hex}"
    mime_type = mimetypes.guess_type(image_path.name)[0] or "application/octet-stream"
    file_bytes = image_path.read_bytes()
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{image_path.name}"\r\n'
        f"Content-Type: {mime_type}\r\n\r\n"
    ).encode("utf-8") + file_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")

    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            return resp.status, resp.read().decode("utf-8")
    except urllib.error.HTTPError as err:
        return err.code, err.read().decode("utf-8", errors="replace")


def run_api_mode(samples: list[SampleCase], base_url: str, timeout_sec: float) -> list[RunnerResult]:
    endpoint = base_url.rstrip("/") + "/api/analyze"
    results: list[RunnerResult] = []
    for sample in samples:
        start = time.perf_counter()
        if not sample.image_path.is_file():
            results.append(
                RunnerResult(
                    analysis_id="",
                    task="api_analyze",
                    image_path=str(sample.image_path),
                    category=sample.category,
                    ground_truth=sample.ground_truth,
                    model_name=None,
                    model_version=None,
                    status="failed",
                    prediction=None,
                    confidence=None,
                    localization_available=False,
                    processing_time_ms=None,
                    wall_time_ms=int((time.perf_counter() - start) * 1000),
                    error="Sample file not found.",
                )
            )
            continue

        try:
            http_status, raw = _post_multipart(endpoint, sample.image_path, timeout_sec)
            wall_ms = int((time.perf_counter() - start) * 1000)
            payload = json.loads(raw)
        except Exception as exc:
            results.append(
                RunnerResult(
                    analysis_id="",
                    task="api_analyze",
                    image_path=str(sample.image_path),
                    category=sample.category,
                    ground_truth=sample.ground_truth,
                    model_name=None,
                    model_version=None,
                    status="failed",
                    prediction=None,
                    confidence=None,
                    localization_available=False,
                    processing_time_ms=None,
                    wall_time_ms=int((time.perf_counter() - start) * 1000),
                    error=f"HTTP/parse error: {type(exc).__name__}: {exc}",
                )
            )
            continue

        if http_status != 200:
            err_msg = payload.get("error", {}).get("message", f"HTTP {http_status}")
            results.append(
                RunnerResult(
                    analysis_id="",
                    task="api_analyze",
                    image_path=str(sample.image_path),
                    category=sample.category,
                    ground_truth=sample.ground_truth,
                    model_name=None,
                    model_version=None,
                    status="failed",
                    prediction=None,
                    confidence=None,
                    localization_available=False,
                    processing_time_ms=None,
                    wall_time_ms=wall_ms,
                    error=f"HTTP {http_status}: {err_msg}",
                )
            )
            continue

        analysis_id = payload.get("analysis_id", "")
        for field in ("ai_detection", "manipulation_detection"):
            det = payload.get(field) or {}
            results.append(
                RunnerResult(
                    analysis_id=analysis_id,
                    task=det.get("task", field),
                    image_path=str(sample.image_path),
                    category=sample.category,
                    ground_truth=sample.ground_truth,
                    model_name=det.get("model_name"),
                    model_version=det.get("model_version"),
                    status=det.get("status", "unavailable"),
                    prediction=det.get("prediction"),
                    confidence=det.get("confidence"),
                    localization_available=bool(det.get("localization_available", False)),
                    processing_time_ms=det.get("processing_time_ms"),
                    wall_time_ms=wall_ms,
                    error=det.get("error"),
                )
            )
    return results


def write_results(results: list[RunnerResult], output_path: Path, fmt: str, extra: dict[str, Any]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = [asdict(r) for r in results]
    if fmt == "csv":
        fieldnames = list(RunnerResult.__dataclass_fields__.keys())
        with output_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        return

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        **extra,
        "result_count": len(rows),
        "results": rows,
    }
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="VERITAS automated forensic test runner.")
    parser.add_argument("--dataset-dir", type=Path, default=REPO_ROOT / "data" / "eval")
    parser.add_argument("--manifest", type=Path, default=None, help="Optional CSV/JSON manifest file.")
    parser.add_argument("--mode", choices=("service", "api"), default="service")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=["ai_generation", "manipulation"],
        choices=("ai_generation", "manipulation"),
    )
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "testing" / "last_run.json")
    parser.add_argument("--format", choices=("json", "csv"), default="json")
    parser.add_argument("--compute-metrics", action="store_true")
    args = parser.parse_args()

    samples = discover_samples(args.dataset_dir, manifest_path=args.manifest)
    if args.mode == "service":
        results = run_service_mode(samples, tasks=args.tasks)
    else:
        results = run_api_mode(samples, base_url=args.base_url, timeout_sec=args.timeout)

    metrics_by_task: dict[str, Any] = {}
    if args.compute_metrics:
        from evaluation_metrics import evaluate_records

        for task in sorted({r.task for r in results}):
            task_rows = [asdict(r) for r in results if r.task == task]
            metrics_by_task[task] = evaluate_records(task_rows)

    extra = {
        "mode": args.mode,
        "dataset_dir": str(args.dataset_dir),
        "sample_count": len(samples),
        "metrics_by_task": metrics_by_task if args.compute_metrics else None,
    }
    write_results(results, args.output, args.format, extra)

    summary = {
        "samples_discovered": len(samples),
        "records_written": len(results),
        "output": str(args.output),
        "status_counts": {},
    }
    for r in results:
        summary["status_counts"][r.status] = summary["status_counts"].get(r.status, 0) + 1
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
