"""Generate the lightweight run catalogue used by the static metrics dashboard."""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import math
import os
import stat
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


CATALOGUE_FILENAME = "metrics-catalogue.json"
CATALOGUE_VERSION = 2

# These are the inputs to normalizeRun, the comparison views, and price
# calculation in web/. Full metrics remain available through the run's file.
SUMMARY_FIELDS = {
    "task_name", "task_description", "tags", "provider", "model",
    "model_requested", "model_details", "first_prompt_timestamp",
    "last_prompt_timestamp", "accuracy", "cohen_kappa", "macro_precision",
    "macro_recall", "macro_f1", "calibration_metrics", "total_examples",
    "evaluated_example_count", "prediction_count", "usage_metadata_summary",
    "token_usage_totals", "request_control_summary",
    "mean_request_duration_seconds", "mean_request_duration_source",
    "request_duration_estimate_threads_assumed", "overall_time_seconds",
    "overall_time_human", "truth_label_count", "label_metrics_available",
    "label_metrics_reason", "run_config", "stop_reason", "temperature",
    "source_input_csv",
}

RUN_CONFIG_FIELDS = {
    "task_name", "task_description", "tags", "provider", "service_tier",
    "temperature", "reasoning_effort", "thinking_level", "effort", "top_p",
    "top_k", "verbosity", "prompt_layout", "enable_cot", "no_explanation",
    "few_shot_examples", "prompt_batch_size", "input", "system_prompt",
}


def normalize_run_model_name(model: str) -> str:
    """Use a shared run identity while retaining provider request identifiers."""
    name = str(model or "").strip()
    if name in {"claude-haiku-5.5", "anthropic/claude-haiku-5.5", "anthropic/claude-haiku-5-5"}:
        return "claude-haiku-5-5"
    return name


def compact_metrics_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Keep the saved values needed to reproduce dashboard comparisons."""
    summary = {key: value for key, value in payload.items() if key in SUMMARY_FIELDS}
    details = payload.get("model_details")
    details = details if isinstance(details, dict) else {}
    model = normalize_run_model_name(
        payload.get("model") or details.get("model_requested")
        or details.get("model_for_requests") or payload.get("model_requested")
    )
    if model == "claude-haiku-5-5":
        summary["model"] = model

    config = summary.get("run_config")
    if isinstance(config, dict):
        compact_config = {
            key: value for key, value in config.items() if key in RUN_CONFIG_FIELDS
        }
        # Custom rankings compare the exact system prompts for repeated runs.
        # A stable digest preserves that comparison without sending the text
        # for every run during dashboard startup.
        prompt = config.get("system_prompt")
        if isinstance(prompt, str) and prompt:
            compact_config.pop("system_prompt", None)
            compact_config["system_prompt_id"] = hashlib.sha256(
                prompt.encode("utf-8", errors="surrogatepass")
            ).hexdigest()
        summary["run_config"] = compact_config

    controls = summary.get("request_control_summary")
    if isinstance(controls, dict):
        compact_controls = {
            key: value for key, value in controls.items()
            if key in {"attempts_total", "configured"}
        }
        per_control = controls.get("per_control")
        if isinstance(per_control, dict) and isinstance(per_control.get("temperature"), dict):
            compact_controls["per_control"] = {"temperature": {
                "configured_value": per_control["temperature"].get("configured_value")
            }}
        summary["request_control_summary"] = compact_controls

    # Older metrics sometimes require the dashboard to derive Cohen's kappa
    # from the saved confusion matrix. Keep its original inputs in those cases.
    kappa = payload.get("cohen_kappa")
    if type(kappa) not in (int, float) or not math.isfinite(kappa):
        for key in ("labels", "confusion_matrix", "confusion_matrix_sparse"):
            if key in payload:
                summary[key] = payload[key]

    return summary


def _metrics_snapshot(directory: Path) -> list[tuple[Path, int, int]]:
    files = []
    for path in sorted(directory.iterdir()):
        if not path.name.lower().endswith("_metrics.json"):
            continue
        try:
            info = path.stat()
        except FileNotFoundError:
            continue
        if stat.S_ISREG(info.st_mode):
            files.append((path, info.st_size, info.st_mtime_ns))
    return files


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"Invalid JSON constant {value}")


def _atomic_write_if_changed(path: Path, content: bytes) -> None:
    try:
        if path.read_bytes() == content:
            return
    except FileNotFoundError:
        pass

    temporary_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    # Use the caller's umask, just as when writing individual metrics files.
    descriptor = os.open(temporary_path, flags, 0o666)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(content)
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def generate_metrics_catalogue(metrics_dir: str | Path) -> Path:
    """Write reusable JSON and gzip snapshots beside the individual metrics."""
    directory = Path(metrics_dir)
    # Metrics can be written by another benchmark while a snapshot is being
    # built. Retry if the source filenames or their file metadata changed.
    for _ in range(3):
        snapshot = _metrics_snapshot(directory)
        runs = []
        for path, _, _ in snapshot:
            try:
                payload = json.loads(
                    path.read_text(encoding="utf-8-sig"), parse_constant=_reject_json_constant
                )
                if not isinstance(payload, dict):
                    raise ValueError("Expected a JSON object")
                summary = compact_metrics_payload(payload)
                json.dumps(summary, allow_nan=False)
                runs.append({"file": path.name, "metrics": summary})
            except (OSError, ValueError, OverflowError) as exc:
                # The dashboard compares the valid catalogue entries against
                # the source filenames and falls back if a run was skipped.
                logging.warning("Unable to include %s in the metrics catalogue: %s", path, exc)
        newest_mtime = max((mtime for _, _, mtime in snapshot), default=None)
        payload = {
            "version": CATALOGUE_VERSION,
            "source_updated_at": (
                datetime.fromtimestamp(newest_mtime / 1e9, timezone.utc).isoformat()
                if newest_mtime is not None else None
            ),
            "file_count": len(snapshot),
            "runs": runs,
        }
        content = json.dumps(
            payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).encode("utf-8", errors="backslashreplace")
        compressed = gzip.compress(content, compresslevel=6, mtime=0)
        if snapshot != _metrics_snapshot(directory):
            continue
        destination = directory / CATALOGUE_FILENAME
        _atomic_write_if_changed(destination, content)
        _atomic_write_if_changed(directory / f"{CATALOGUE_FILENAME}.gz", compressed)
        if snapshot == _metrics_snapshot(directory):
            logging.info(
                "Refreshed metrics catalogue at %s (%d/%d runs, %d bytes, %d gzip bytes).",
                destination, len(runs), len(snapshot), len(content), len(compressed),
            )
            return destination
    raise RuntimeError("Metrics files changed while the catalogue was being generated.")
