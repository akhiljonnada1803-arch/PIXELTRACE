"""VERITAS Evaluation Metrics (stdlib-only).

Computes classification evaluation metrics strictly from actual ground-truth labels
and non-null model predictions. Denominators of zero return ``None`` rather than
fabricated values.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence


def _safe_div(numerator: float, denominator: float) -> Optional[float]:
    if denominator == 0:
        return None
    return numerator / denominator


def _mean_defined(values: Iterable[Optional[float]]) -> Optional[float]:
    defined = [v for v in values if v is not None]
    if not defined:
        return None
    return sum(defined) / len(defined)


def compute_confusion_matrix(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Optional[Sequence[str]] = None,
) -> tuple[list[str], list[list[int]]]:
    """Build confusion matrix where rows are true labels and columns are predicted labels."""
    if len(y_true) != len(y_pred):
        raise ValueError(f"Length mismatch: len(y_true)={len(y_true)} vs len(y_pred)={len(y_pred)}")

    if labels is None:
        ordered_labels = sorted(set(y_true) | set(y_pred))
    else:
        ordered_labels = list(dict.fromkeys(labels))
        extra = sorted((set(y_true) | set(y_pred)) - set(ordered_labels))
        ordered_labels.extend(extra)

    index = {label: i for i, label in enumerate(ordered_labels)}
    size = len(ordered_labels)
    matrix = [[0 for _ in range(size)] for _ in range(size)]

    for true_label, pred_label in zip(y_true, y_pred):
        matrix[index[true_label]][index[pred_label]] += 1

    return ordered_labels, matrix


def compute_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Optional[Sequence[str]] = None,
    positive_label: Optional[str] = None,
) -> dict[str, Any]:
    """Compute accuracy, precision, recall, F1, FPR, FNR, confusion matrix, and per-class stats.

    Returns ``status="insufficient_data"`` when no labeled/predicted pairs exist.
    """
    if len(y_true) != len(y_pred):
        raise ValueError(f"Length mismatch: len(y_true)={len(y_true)} vs len(y_pred)={len(y_pred)}")

    total = len(y_true)
    if total == 0:
        return {
            "status": "insufficient_data",
            "reason": "No valid ground-truth/prediction pairs available.",
            "sample_count": 0,
            "labels": list(labels) if labels else [],
            "confusion_matrix": [],
            "accuracy": None,
            "precision_macro": None,
            "recall_macro": None,
            "f1_macro": None,
            "precision_weighted": None,
            "recall_weighted": None,
            "f1_weighted": None,
            "micro_precision": None,
            "micro_recall": None,
            "micro_f1": None,
            "per_class": {},
            "binary": None,
        }

    ordered_labels, matrix = compute_confusion_matrix(y_true, y_pred, labels=labels)
    correct = sum(matrix[i][i] for i in range(len(ordered_labels)))
    accuracy = _safe_div(correct, total)

    per_class: dict[str, dict[str, Any]] = {}
    weighted_p_num = 0.0
    weighted_r_num = 0.0
    weighted_f1_num = 0.0
    support_sum_p = 0
    support_sum_r = 0
    support_sum_f1 = 0
    total_tp = 0
    total_fp = 0
    total_fn = 0

    for i, label in enumerate(ordered_labels):
        tp = matrix[i][i]
        row_sum = sum(matrix[i])  # actual positives for class i
        col_sum = sum(matrix[r][i] for r in range(len(ordered_labels)))  # predicted positives
        fn = row_sum - tp
        fp = col_sum - tp
        tn = total - tp - fp - fn

        precision = _safe_div(tp, tp + fp)
        recall = _safe_div(tp, tp + fn)
        f1 = (
            _safe_div(2 * precision * recall, precision + recall)
            if (precision is not None and recall is not None and (precision + recall) > 0)
            else (0.0 if (precision is not None and recall is not None) else None)
        )
        fpr = _safe_div(fp, fp + tn)
        fnr = _safe_div(fn, fn + tp)

        per_class[label] = {
            "support": row_sum,
            "predicted_count": col_sum,
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "false_positive_rate": fpr,
            "false_negative_rate": fnr,
        }

        total_tp += tp
        total_fp += fp
        total_fn += fn

        if row_sum > 0:
            if precision is not None:
                weighted_p_num += precision * row_sum
                support_sum_p += row_sum
            if recall is not None:
                weighted_r_num += recall * row_sum
                support_sum_r += row_sum
            if f1 is not None:
                weighted_f1_num += f1 * row_sum
                support_sum_f1 += row_sum

    micro_precision = _safe_div(total_tp, total_tp + total_fp)
    micro_recall = _safe_div(total_tp, total_tp + total_fn)
    micro_f1 = (
        _safe_div(2 * micro_precision * micro_recall, micro_precision + micro_recall)
        if (micro_precision is not None and micro_recall is not None and (micro_precision + micro_recall) > 0)
        else None
    )

    binary_summary: Optional[dict[str, Any]] = None
    target_pos = positive_label
    if target_pos is None and len(ordered_labels) == 2:
        target_pos = ordered_labels[1]
    if target_pos is not None and target_pos in per_class:
        stats = per_class[target_pos]
        binary_summary = {
            "positive_label": target_pos,
            "precision": stats["precision"],
            "recall": stats["recall"],
            "f1": stats["f1"],
            "false_positive_rate": stats["false_positive_rate"],
            "false_negative_rate": stats["false_negative_rate"],
        }

    return {
        "status": "ok",
        "sample_count": total,
        "labels": ordered_labels,
        "confusion_matrix": matrix,
        "accuracy": accuracy,
        "precision_macro": _mean_defined(v["precision"] for v in per_class.values()),
        "recall_macro": _mean_defined(v["recall"] for v in per_class.values()),
        "f1_macro": _mean_defined(v["f1"] for v in per_class.values()),
        "precision_weighted": _safe_div(weighted_p_num, support_sum_p),
        "recall_weighted": _safe_div(weighted_r_num, support_sum_r),
        "f1_weighted": _safe_div(weighted_f1_num, support_sum_f1),
        "micro_precision": micro_precision,
        "micro_recall": micro_recall,
        "micro_f1": micro_f1,
        "per_class": per_class,
        "binary": binary_summary,
    }


def evaluate_records(
    records: Sequence[dict[str, Any]],
    true_key: str = "ground_truth",
    pred_key: str = "prediction",
    status_key: str = "status",
    positive_label: Optional[str] = None,
    labels: Optional[Sequence[str]] = None,
) -> dict[str, Any]:
    """Filter to valid labeled/predicted records and compute metrics with coverage counts."""
    y_true: list[str] = []
    y_pred: list[str] = []
    skipped_unavailable = 0
    skipped_failed = 0
    skipped_missing_label = 0
    skipped_missing_pred = 0

    for row in records:
        status = row.get(status_key)
        gt = row.get(true_key)
        pred = row.get(pred_key)
        if status == "unavailable":
            skipped_unavailable += 1
            continue
        if status == "failed":
            skipped_failed += 1
            continue
        if gt is None or str(gt).strip() == "":
            skipped_missing_label += 1
            continue
        if pred is None or str(pred).strip() == "":
            skipped_missing_pred += 1
            continue
        y_true.append(str(gt).strip())
        y_pred.append(str(pred).strip())

    metrics = compute_metrics(y_true, y_pred, labels=labels, positive_label=positive_label)
    metrics["total_records"] = len(records)
    metrics["skipped_unavailable"] = skipped_unavailable
    metrics["skipped_failed"] = skipped_failed
    metrics["skipped_missing_ground_truth"] = skipped_missing_label
    metrics["skipped_missing_prediction"] = skipped_missing_pred
    return metrics


def _load_records(path: Path) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "results" in data:
            return list(data["results"])
        if isinstance(data, list):
            return list(data)
        raise ValueError("JSON input must be a list of records or an object with a 'results' list.")
    if suffix == ".csv":
        with path.open("r", encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))
    raise ValueError(f"Unsupported input file type '{suffix}'. Use .json or .csv.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Compute VERITAS forensic evaluation metrics.")
    parser.add_argument("input_file", type=Path, help="Path to results JSON or CSV file.")
    parser.add_argument("--true-key", default="ground_truth")
    parser.add_argument("--pred-key", default="prediction")
    parser.add_argument("--positive-label", default=None)
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output file.")
    args = parser.parse_args()

    records = _load_records(args.input_file)
    report = evaluate_records(
        records,
        true_key=args.true_key,
        pred_key=args.pred_key,
        positive_label=args.positive_label,
    )
    rendered = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
