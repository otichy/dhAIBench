#!/usr/bin/env python3
"""LLM Linguistic Classification Benchmark Agent.

This script loads a semicolon-delimited dataset of classification examples,
queries a large language model, and evaluates the model's
predictions against ground-truth labels. The tool also supports optional label
files, calibration plots, and command generation via a companion HTML/JS GUI.
"""

from __future__ import annotations

import argparse
import base64
import copy
import csv
import hashlib
import importlib
import json
import logging
import math
import os
import re
import shlex
import shutil
import sys
import time
import subprocess
import threading
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Protocol, TextIO, Tuple, Union

from antigravity_provider import (
    PROVIDER as ANTIGRAVITY_PROVIDER,
    AntigravityInstallation,
    AntigravityRunStopped,
    AntigravitySetupError,
    fetch_antigravity_model_catalog,
    is_antigravity_model_id,
    prepare_antigravity,
    run_antigravity,
)
from claude_code_provider import (
    PROVIDER as CLAUDE_CODE_PROVIDER,
    ClaudeCodeInstallation,
    ClaudeCodeRunStopped,
    ClaudeCodeSetupError,
    fetch_claude_code_model_catalog,
    is_full_claude_model_id,
    prepare_claude_code,
    run_claude_code,
)
from codex_provider import (
    PROVIDER as CODEX_PROVIDER,
    REASONING_EFFORTS as CODEX_REASONING_EFFORTS,
    CodexInstallation,
    CodexRunStopped,
    CodexSetupError,
    CodexToolActivityError,
    fetch_codex_model_catalog,
    is_codex_model_id,
    prepare_codex,
    run_codex,
)
from metrics_catalogue import CATALOGUE_FILENAME, generate_metrics_catalogue, normalize_run_model_name
from validator_client import ValidatorClient, ValidatorError, ValidatorRunInfo


SUBSCRIPTION_PROVIDERS = {
    CLAUDE_CODE_PROVIDER: "Claude Code",
    CODEX_PROVIDER: "Codex",
    ANTIGRAVITY_PROVIDER: "Antigravity CLI",
}
SUBSCRIPTION_VERSION_KEYS = {
    CLAUDE_CODE_PROVIDER: "claude_code_version",
    CODEX_PROVIDER: "codex_version",
    ANTIGRAVITY_PROVIDER: "antigravity_version",
}
SUBSCRIPTION_STOPS = (ClaudeCodeRunStopped, CodexRunStopped, AntigravityRunStopped)
SUBSCRIPTION_SETUP_ERRORS = (ClaudeCodeSetupError, CodexSetupError, AntigravitySetupError)
SubscriptionInstallation = Union[ClaudeCodeInstallation, CodexInstallation, AntigravityInstallation]


NODE_MARKER_LEFT = "\u27E6"
NODE_MARKER_RIGHT = "\u27E7"
# Backward compatibility for legacy mojibake marker text that may still appear in older CSVs.
LEGACY_NODE_MARKER_LEFT = "\u00E2\u017A\u00A6"
LEGACY_NODE_MARKER_RIGHT = "\u00E2\u017A\u00A7"
NODE_MARKER_VARIANTS: Tuple[Tuple[str, str], ...] = (
    (NODE_MARKER_LEFT, NODE_MARKER_RIGHT),
    (LEGACY_NODE_MARKER_LEFT, LEGACY_NODE_MARKER_RIGHT),
)
SPAN_SOURCE_NODE = "node"
SPAN_SOURCE_MARKED_SUBSPAN = "marked_subspan"
MANDATORY_SYSTEM_APPEND = (
    f"Classify ONLY the text that is explicitly wrapped inside {NODE_MARKER_LEFT} {NODE_MARKER_RIGHT} "
    "(the 'node' or its marked sub-span). "
    "Use the surrounding context as supporting evidence, but never change the focus away from the highlighted text. "
    'If you cannot determine the class/label for the node, return "unclassified".'
)
EMPTY_RESPONSE_RETRY_DELAY_SECONDS = 120.0
RESOURCE_EXHAUSTED_RETRY_DELAYS_SECONDS: Tuple[float, ...] = (5.0, 15.0, 30.0, 60.0, 120.0)
DEFAULT_REQUEST_TIMEOUT_SECONDS = 30.0
DEFAULT_CACHE_WARMUP_DELAY_SECONDS = 5.0
GEMINI_CACHE_HTTP_FALLBACK_TIMEOUT_SECONDS = 60.0
GEMINI_CACHE_CREATE_MAX_ATTEMPTS = 3
GEMINI_CACHE_CREATE_RETRY_BASE_DELAY_SECONDS = 2.0
GEMINI_CACHE_CREATE_RETRY_MAX_DELAY_SECONDS = 15.0
GEMINI_CACHE_TTL_AUTOUPDATE_LEAD_SECONDS = 3600
GEMINI_CACHE_TTL_AUTOUPDATE_MIN_INTERVAL_SECONDS = 300
MAX_CACHE_PADDING_TOKENS = 200_000
TOKEN_CHAR_ESTIMATE_RATIO = 4.0
CACHE_PADDING_PREFIX = "Cache-normalization filler block. Ignore this block for classification.\nCACHE_PAD_BEGIN"
CACHE_PADDING_TOKEN = " cachepad"
CACHE_PADDING_SUFFIX = "\nCACHE_PAD_END"
VERTEX_DEFAULT_ACCESS_TOKEN_COMMAND = "gcloud auth application-default print-access-token"
VERTEX_DEFAULT_ACCESS_TOKEN_REFRESH_SECONDS = 3300
VERTEX_ACCESS_TOKEN_REFRESH_SKEW_SECONDS = 300
VERTEX_DEFAULT_ADC_LOGIN_COMMAND = "gcloud auth application-default login"
PROMPT_LOG_DETAIL_FULL = "full"
PROMPT_LOG_DETAIL_COMPACT = "compact"
DEFAULT_PROMPT_LOG_DETAIL = PROMPT_LOG_DETAIL_FULL
DEFAULT_FLUSH_ROWS = 100
DEFAULT_FLUSH_SECONDS = 2.0
MAX_PROMPT_LOG_RECORD_BYTES = 10_000_000
MAX_STORED_SYSTEM_PROMPT_CHARS = 100_000
LEGACY_DATA_ROOT_DIR = "/data"
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def resolve_gcloud_shell_command(command: Optional[str]) -> Optional[str]:
    """Expand a leading 'gcloud' token to a concrete executable path when possible."""
    normalized = (command or "").strip()
    if not normalized:
        return command
    match = re.match(r"(?i)gcloud(?=\s|$)", normalized)
    if not match:
        return command

    gcloud_executable = shutil.which("gcloud") or shutil.which("gcloud.cmd")
    if not gcloud_executable and os.name == "nt":
        candidates = (
            os.path.join(
                os.environ.get("LOCALAPPDATA", ""),
                "Google",
                "Cloud SDK",
                "google-cloud-sdk",
                "bin",
                "gcloud.cmd",
            ),
            os.path.join(
                os.environ.get("ProgramFiles", ""),
                "Google",
                "Cloud SDK",
                "google-cloud-sdk",
                "bin",
                "gcloud.cmd",
            ),
            os.path.join(
                os.environ.get("USERPROFILE", ""),
                "AppData",
                "Local",
                "Google",
                "Cloud SDK",
                "google-cloud-sdk",
                "bin",
                "gcloud.cmd",
            ),
        )
        for candidate in candidates:
            if candidate and os.path.isfile(candidate):
                gcloud_executable = candidate
                break
    if not gcloud_executable:
        return command
    return f'"{gcloud_executable}"{normalized[match.end():]}'


def detect_data_root_dir() -> str:
    """Resolve the data root directory for this environment."""
    configured_root = os.environ.get("DHAIBENCH_DATA_ROOT", "").strip()
    if configured_root:
        return os.path.abspath(os.path.expanduser(configured_root))
    if os.name != "nt" and os.path.isdir(LEGACY_DATA_ROOT_DIR):
        return LEGACY_DATA_ROOT_DIR
    return os.path.join(SCRIPT_DIR, "data")


DATA_ROOT_DIR = detect_data_root_dir()
DEFAULT_INPUT_DIR = os.path.join(DATA_ROOT_DIR, "input")
DEFAULT_OUTPUT_DIR = os.path.join(DATA_ROOT_DIR, "output")
DEFAULT_METRICS_DIR = os.path.join(DATA_ROOT_DIR, "metrics")
DEFAULT_LOGS_DIR = os.path.join(DATA_ROOT_DIR, "logs")
DEFAULT_TIMEOUT_PROBE_OUTPUT_DIR = os.path.join(DEFAULT_OUTPUT_DIR, "timeout_probe")
DEFAULT_TIMEOUT_PROBE_SAMPLE_SIZE = 60
DEFAULT_TIMEOUT_PROBE_REPEATS = 2
TIMEOUT_PROBE_RELAXED_TIMEOUT_SECONDS = 120.0
AGREEMENT_SUMMARY_FILENAME = "agreement_summary.json"
AGREEMENT_CLUSTERS_FILENAME = "agreement_clusters.json"
AGREEMENT_SUMMARY_VERSION = 1
AGREEMENT_CROSS_MODEL_POLICIES: Tuple[str, ...] = ("latest", "best_accuracy")
AGREEMENT_IGNORED_COMPARISON_TAGS: Tuple[str, ...] = ("open source",)
# Recognize the former implicit default when loading older run artifacts.
LEGACY_DEFAULT_SYSTEM_PROMPT = "You are a linguistic classifier that excels at semantic disambiguation."
RUN_TIMESTAMP_PATTERN = r"\d{4}-\d{2}-\d{2}-\d{2}-\d{2}"
OLD_RUN_BASENAME_RE = re.compile(
    rf"^(?P<task>.+?)_out_(?P<tail>.+?)_(?P<timestamp>{RUN_TIMESTAMP_PATTERN})(?P<extra>(?:__.+)?)$"
)
NEW_RUN_BASENAME_RE = re.compile(
    rf"^(?P<task>.+?)__(?P<provider>.*?)__(?P<model>.*?)__(?P<timestamp>{RUN_TIMESTAMP_PATTERN})(?P<extra>(?:__.+)?)$"
)
RESUME_RECOVERABLE_ARG_DESTS: Tuple[str, ...] = (
    "input",
    "labels",
    "task_name",
    "task_description",
    "tags",
    "model",
    "temperature",
    "top_p",
    "top_k",
    "service_tier",
    "verbosity",
    "reasoning_effort",
    "thinking_level",
    "effort",
    "strict_control_acceptance",
    "provider",
    "system_prompt",
    "system_prompt_b64",
    "decision_criteria_b64",
    "few_shot_examples",
    "prompt_layout",
    "prompt_batch_size",
    "cache_pad_target_tokens",
    "prompt_cache_key",
    "openai_cache_breakpoint",
    "openrouter_cache_control",
    "cache_warmup_delay_seconds",
    "gemini_cached_content",
    "requesty_auto_cache",
    "vertex_auto_adc_login",
    "vertex_access_token_refresh_seconds",
    "create_gemini_cache",
    "gemini_cache_ttl",
    "gemini_cache_ttl_autoupdate",
    "keep_gemini_cache",
    "enable_cot",
    "no_explanation",
    "logprobs",
    "calibration",
    "confusion_heatmap",
    "repeat_unclassified",
    "api_key_var",
    "api_base_var",
    "max_retries",
    "retry_delay",
    "request_interval_ms",
    "request_timeout_seconds",
    "threads",
    "prompt_log_detail",
    "flush_rows",
    "flush_seconds",
    "validator_cmd",
    "validator_args",
    "validator_timeout",
    "validator_prompt_max_candidates",
    "validator_prompt_max_chars",
    "validator_exhausted_policy",
    "validator_debug",
    "log_level",
)
METRICS_RUN_CONFIG_METADATA_FIELDS: Tuple[str, ...] = (
    "task_name",
    "prompt_layout",
    "task_description",
    "tags",
)


def default_session_logs_dir() -> str:
    """Return the session-log directory under the current logs root."""
    return os.path.join(DEFAULT_LOGS_DIR, "sessions")


def ensure_data_layout() -> None:
    """Create standard data directories when missing."""
    for path in (
        DEFAULT_INPUT_DIR,
        DEFAULT_OUTPUT_DIR,
        DEFAULT_METRICS_DIR,
        DEFAULT_LOGS_DIR,
        default_session_logs_dir(),
    ):
        os.makedirs(path, exist_ok=True)


def resolve_user_path(path: str) -> str:
    """Resolve CLI/user paths, including legacy /data aliases."""
    resolved = os.path.expanduser(path)
    normalized = resolved.replace("\\", "/")
    if normalized == LEGACY_DATA_ROOT_DIR or normalized.startswith(f"{LEGACY_DATA_ROOT_DIR}/"):
        data_root_norm = os.path.normcase(os.path.normpath(DATA_ROOT_DIR))
        legacy_root_norm = os.path.normcase(os.path.normpath(LEGACY_DATA_ROOT_DIR))
        if data_root_norm != legacy_root_norm:
            suffix = normalized[len(LEGACY_DATA_ROOT_DIR) :].lstrip("/")
            mapped = os.path.join(DATA_ROOT_DIR, suffix) if suffix else DATA_ROOT_DIR
            return os.path.normpath(mapped)
    if resolved and not os.path.isabs(resolved):
        cwd_candidate = os.path.abspath(resolved)
        if os.path.exists(cwd_candidate):
            return os.path.normpath(cwd_candidate)
        script_candidate = os.path.normpath(os.path.join(SCRIPT_DIR, resolved))
        if os.path.exists(script_candidate):
            return script_candidate
    return resolved


def relativize_project_path(path: str) -> str:
    """Return a normalized path relative to the project root (SCRIPT_DIR)."""
    normalized = os.path.normpath(path)
    try:
        return os.path.relpath(normalized, SCRIPT_DIR).replace("\\", "/")
    except ValueError:
        return normalized.replace("\\", "/")


def normalize_metrics_path_reference(path: Any, preferred_dir: Optional[str] = None) -> str:
    """Store metrics-local file references as project-relative paths whenever possible."""
    raw = str(path or "").strip()
    if not raw:
        return ""
    if re.match(r"^[A-Za-z][A-Za-z0-9+.-]*://", raw):
        return raw

    resolved = resolve_user_path(raw)
    preferred_candidate = ""
    base_name = os.path.basename(str(resolved or raw))
    if preferred_dir and base_name:
        preferred_candidate = os.path.normpath(os.path.join(preferred_dir, base_name))
        if os.path.exists(preferred_candidate):
            return relativize_project_path(preferred_candidate)

    if resolved and os.path.isabs(resolved):
        normalized_absolute = os.path.normpath(resolved)
        if os.path.exists(normalized_absolute):
            return relativize_project_path(normalized_absolute)
        return relativize_project_path(normalized_absolute)

    relative_candidate = os.path.normpath(resolved)
    script_candidate = os.path.normpath(os.path.join(SCRIPT_DIR, relative_candidate))
    if os.path.exists(script_candidate):
        return relativize_project_path(script_candidate)

    cwd_candidate = os.path.abspath(relative_candidate)
    if os.path.exists(cwd_candidate):
        return relativize_project_path(cwd_candidate)

    return relative_candidate.replace("\\", "/")


def build_artifact_path(output_csv_path: str, suffix: str, target_dir: str) -> str:
    """Build a stable artifact path in a dedicated target directory."""
    base_name = os.path.splitext(os.path.basename(output_csv_path))[0]
    normalized_base = normalize_run_basename_for_artifacts(base_name)
    suffix_map = {
        "_metrics.json": "__metrics.json",
        "_calibration.png": "__calibration.png",
        "_confusion_heatmap.png": "__heatmap.png",
    }
    normalized_suffix = suffix_map.get(suffix, suffix)
    return os.path.join(target_dir, f"{normalized_base}{normalized_suffix}")


def resolve_prompt_log_path_for_output(output_csv_path: str) -> str:
    """Resolve the prompt-log path for an output CSV, with legacy sidecar fallback."""
    current_path = build_artifact_path(output_csv_path, ".log", DEFAULT_LOGS_DIR)
    legacy_path = os.path.splitext(output_csv_path)[0] + ".log"
    if os.path.exists(current_path):
        return current_path
    if os.path.exists(legacy_path):
        return legacy_path
    return current_path


def resolve_metrics_artifact_path_for_output(output_csv_path: str) -> str:
    """Resolve the metrics artifact path for an output CSV, with legacy sidecar fallback."""
    current_path = build_artifact_path(output_csv_path, "_metrics.json", DEFAULT_METRICS_DIR)
    legacy_path = os.path.splitext(output_csv_path)[0] + "_metrics.json"
    if os.path.exists(current_path):
        return current_path
    if os.path.exists(legacy_path):
        return legacy_path
    return current_path


# --------------------------- Utilities ------------------------------------- #


def parse_env_file(path: str) -> Dict[str, str]:
    """Parse KEY=VALUE entries and inline comments from a .env-style file."""
    values: Dict[str, str] = {}
    if not path:
        return values

    if not os.path.exists(path):
        logging.debug("Env file %s does not exist; skipping.", path)
        return values

    with open(path, "r", encoding="utf-8") as env_file:
        for line in env_file:
            striped = line.strip()
            if not striped or striped.startswith("#"):
                continue
            if "=" not in striped:
                logging.warning("Skipping malformed env line: %s", striped)
                continue
            key, value = striped.split("=", 1)
            key = key.strip()
            quoted_value = re.match(
                r"""(?:"(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*')(?=\s*(?:#|$))""",
                value.lstrip(),
            )
            if quoted_value:
                value = quoted_value.group()[1:-1]
            else:
                value = re.split(r"\s+#", value, maxsplit=1)[0].strip().strip('"').strip("'")
            if key:
                values[key] = value
    return values


def resolve_env_value(key: Optional[str], env_map: Dict[str, str]) -> Optional[str]:
    """Resolve an env var from .env values first, then process environment."""
    if not key:
        return None
    if key in env_map:
        return env_map[key]
    return os.environ.get(key)


def utc_timestamp() -> str:
    """Return an ISO-8601 UTC timestamp with a trailing Z."""
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def parse_utc_timestamp(value: Any) -> Optional[datetime]:
    """Parse an ISO-8601 timestamp into a timezone-aware UTC datetime."""
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    normalized = f"{text[:-1]}+00:00" if text.endswith("Z") else text
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def format_duration_human(total_seconds: float) -> str:
    """Format duration in a compact human-readable form like '2h 03m 04s'."""
    seconds_int = int(round(max(0.0, total_seconds)))
    days, remainder = divmod(seconds_int, 86400)
    hours, remainder = divmod(remainder, 3600)
    minutes, seconds = divmod(remainder, 60)
    if days:
        return f"{days}d {hours:02d}h {minutes:02d}m {seconds:02d}s"
    if hours:
        return f"{hours}h {minutes:02d}m {seconds:02d}s"
    if minutes:
        return f"{minutes}m {seconds:02d}s"
    return f"{seconds}s"


def compute_gemini_cache_ttl_refresh_interval_seconds(ttl_seconds: int) -> int:
    """Compute when to refresh Gemini cache TTL next.

    For TTL values above one hour, refresh one hour before expiration.
    For shorter TTL values, refresh at half-life (but no more often than every 5 minutes).
    """
    ttl = max(1, int(ttl_seconds))
    if ttl > GEMINI_CACHE_TTL_AUTOUPDATE_LEAD_SECONDS:
        return ttl - GEMINI_CACHE_TTL_AUTOUPDATE_LEAD_SECONDS
    return max(GEMINI_CACHE_TTL_AUTOUPDATE_MIN_INTERVAL_SECONDS, ttl // 2)


def compute_prompt_time_window(log_records: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute prompt timestamps and active elapsed time across run sessions.

    Each ``run_metadata`` record starts a new invocation, including resumed runs.
    Summing the first-to-last prompt window within each invocation avoids counting
    the idle time between an interrupted run and a later resume. Older logs without
    run metadata remain a single session for backwards compatibility.
    """
    first_prompt: Optional[datetime] = None
    last_prompt: Optional[datetime] = None
    session_first_prompt: Optional[datetime] = None
    session_last_prompt: Optional[datetime] = None
    elapsed_seconds = 0.0

    def finish_session() -> None:
        nonlocal elapsed_seconds
        nonlocal session_first_prompt
        nonlocal session_last_prompt
        if session_first_prompt is not None and session_last_prompt is not None:
            elapsed_seconds += max(
                0.0,
                (session_last_prompt - session_first_prompt).total_seconds(),
            )
        session_first_prompt = None
        session_last_prompt = None

    for record in log_records:
        if not isinstance(record, dict):
            continue
        if str(record.get("record_type", "")).strip() == "run_metadata":
            finish_session()
        attempts = record.get("attempts")
        if not isinstance(attempts, list):
            continue
        for attempt in attempts:
            if not isinstance(attempt, dict):
                continue
            attempt_time = parse_utc_timestamp(attempt.get("timestamp"))
            if attempt_time is None:
                continue
            if first_prompt is None or attempt_time < first_prompt:
                first_prompt = attempt_time
            if last_prompt is None or attempt_time > last_prompt:
                last_prompt = attempt_time
            if session_first_prompt is None or attempt_time < session_first_prompt:
                session_first_prompt = attempt_time
            if session_last_prompt is None or attempt_time > session_last_prompt:
                session_last_prompt = attempt_time

    finish_session()

    if first_prompt is None or last_prompt is None:
        return {
            "first_prompt_timestamp": None,
            "last_prompt_timestamp": None,
            "overall_time_seconds": None,
            "overall_time_human": None,
        }

    return {
        "first_prompt_timestamp": first_prompt.isoformat().replace("+00:00", "Z"),
        "last_prompt_timestamp": last_prompt.isoformat().replace("+00:00", "Z"),
        "overall_time_seconds": elapsed_seconds,
        "overall_time_human": format_duration_human(elapsed_seconds),
    }


def compute_mean_request_duration(
    log_records: Iterable[Dict[str, Any]],
    metrics: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Mean latency of successful physical requests, independent of concurrency.

    Failed/validator-retry attempts, retry sleeps, and gaps between invocations
    are excluded. A batch counts as one request, not once per member. If only
    some successful requests have durations, use those samples and report coverage.
    Only when no samples exist, estimate elapsed/predictions * configured threads.
    That explicitly marked estimate can still include retry/scheduling overhead.
    """
    metrics = metrics or {}
    successful_statuses = {
        "success", "partial_success", "accepted_after_validation", "accepted_after_validator",
    }
    durations: List[float] = []
    missing_count = 0
    excluded_count = 0
    recovered_threads: Optional[float] = None

    def scan() -> Iterable[Dict[str, Any]]:
        nonlocal missing_count, excluded_count, recovered_threads
        for record in log_records:
            if not isinstance(record, dict):
                continue
            config = record.get("run_config")
            if isinstance(config, dict):
                threads = parse_optional_float(config.get("threads"))
                if threads is not None and math.isfinite(threads) and threads > 0:
                    recovered_threads = threads
            if record.get("record_type") == "run_command":
                argv = record.get("argv") or []
                for index, token in enumerate(argv):
                    value = None
                    if token == "--threads" and index + 1 < len(argv):
                        value = argv[index + 1]
                    elif str(token).startswith("--threads="):
                        value = str(token).split("=", 1)[1]
                    threads = parse_optional_float(value)
                    if threads is not None and math.isfinite(threads) and threads > 0:
                        recovered_threads = threads
            attempts = record.get("attempts")
            if isinstance(attempts, list):
                for attempt in attempts:
                    if not isinstance(attempt, dict):
                        continue
                    if str(attempt.get("status", "")).strip().lower() not in successful_statuses:
                        excluded_count += 1
                        continue
                    duration = parse_optional_float(attempt.get("duration_seconds"))
                    if duration is not None and math.isfinite(duration) and duration >= 0:
                        durations.append(duration)
                    else:
                        missing_count += 1
            yield record

    timing = compute_prompt_time_window(scan())
    result: Dict[str, Any] = {
        "mean_request_duration_seconds": None,
        "mean_request_duration_source": "unavailable",
        "request_duration_sample_count": len(durations),
        "request_duration_missing_count": missing_count,
        "request_duration_excluded_attempt_count": excluded_count,
        "request_duration_estimate_threads": None,
        "request_duration_estimate_threads_assumed": False,
    }
    if durations:
        result["mean_request_duration_seconds"] = math.fsum(durations) / len(durations)
        result["mean_request_duration_source"] = "logs_partial" if missing_count else "logs"
        return result

    config = metrics.get("run_config") or {}
    threads = recovered_threads or parse_optional_float(config.get("threads"))
    if threads is None or not math.isfinite(threads) or threads <= 0:
        threads = 1.0
        result["request_duration_estimate_threads_assumed"] = True
    seconds = timing["overall_time_seconds"]
    if seconds is None:
        seconds = parse_optional_float(metrics.get("overall_time_seconds"))
    predictions = parse_optional_float(metrics.get("prediction_count"))
    # A single timestamp gives a zero window, not a recoverable zero latency.
    if (seconds is not None and math.isfinite(seconds) and seconds > 0
            and predictions is not None and math.isfinite(predictions) and predictions > 0):
        result["mean_request_duration_seconds"] = seconds / predictions * threads
        result["mean_request_duration_source"] = "estimated_elapsed_threads"
        result["request_duration_estimate_threads"] = threads
    return result


def compute_request_control_summary(
    log_records: Iterable[Dict[str, Any]],
    configured_controls: Dict[str, Any],
) -> Dict[str, Any]:
    """Aggregate request-control acceptance telemetry from prompt logs."""
    control_keys = (
        "reasoning_effort",
        "thinking_level",
        "effort",
        "verbosity",
        "prompt_cache_key",
        "openai_cache_breakpoint",
        "openrouter_cache_control",
        "gemini_cached_content",
        "requesty_auto_cache",
    )
    per_control: Dict[str, Dict[str, Any]] = {
        key: {
            "configured_value": configured_controls.get(key),
            "requested_attempts": 0,
            "sent_attempts": 0,
            "accepted_attempts": 0,
            "rejected_attempts": 0,
            "missing_from_final_request_attempts": 0,
            "acceptance_rate": None,
            "rejected_reasons": {},
            "rejected_example_ids": [],
        }
        for key in control_keys
    }

    attempts_total = 0
    attempts_with_telemetry = 0

    for record in log_records:
        if not isinstance(record, dict):
            continue
        example_id = str(record.get("example_id", "")).strip()
        attempts = record.get("attempts")
        if not isinstance(attempts, list):
            continue

        for attempt in attempts:
            if not isinstance(attempt, dict):
                continue
            attempts_total += 1

            request_controls = attempt.get("request_controls")
            if not isinstance(request_controls, dict):
                continue
            attempts_with_telemetry += 1

            requested = request_controls.get("requested")
            sent = request_controls.get("sent")
            rejected = request_controls.get("rejected")
            requested_map = requested if isinstance(requested, dict) else {}
            sent_map = sent if isinstance(sent, dict) else {}
            rejected_map = rejected if isinstance(rejected, dict) else {}

            for key in control_keys:
                control_stats = per_control[key]
                requested_flag = key in requested_map and requested_map.get(key) not in (None, "")
                sent_flag = key in sent_map and sent_map.get(key) not in (None, "")
                rejected_reason = rejected_map.get(key)

                if requested_flag:
                    control_stats["requested_attempts"] += 1
                if sent_flag:
                    control_stats["sent_attempts"] += 1
                if requested_flag and not sent_flag:
                    control_stats["missing_from_final_request_attempts"] += 1

                if rejected_reason is not None:
                    control_stats["rejected_attempts"] += 1
                    reason_text = str(rejected_reason).strip() or "unknown"
                    reasons = control_stats["rejected_reasons"]
                    reasons[reason_text] = int(reasons.get(reason_text, 0)) + 1
                    rejected_examples = control_stats["rejected_example_ids"]
                    if (
                        example_id
                        and example_id not in rejected_examples
                        and len(rejected_examples) < 50
                    ):
                        rejected_examples.append(example_id)

                if requested_flag and sent_flag and rejected_reason is None:
                    control_stats["accepted_attempts"] += 1

    for key in control_keys:
        control_stats = per_control[key]
        requested_attempts = int(control_stats["requested_attempts"])
        if requested_attempts > 0:
            control_stats["acceptance_rate"] = (
                control_stats["accepted_attempts"] / requested_attempts
            )

    configured_non_null = {
        key: value for key, value in configured_controls.items() if value is not None
    }
    return {
        "configured": configured_non_null,
        "attempts_total": attempts_total,
        "attempts_with_control_telemetry": attempts_with_telemetry,
        "per_control": per_control,
    }


def _flatten_numeric_metrics(
    value: Any,
    prefix: str = "",
    out: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """Flatten nested numeric values into a dot-path map."""
    if out is None:
        out = {}
    if isinstance(value, dict):
        for raw_key, nested in value.items():
            key = str(raw_key)
            next_prefix = f"{prefix}.{key}" if prefix else key
            _flatten_numeric_metrics(nested, next_prefix, out)
        return out
    if isinstance(value, list):
        for nested in value:
            next_prefix = f"{prefix}[]" if prefix else "[]"
            _flatten_numeric_metrics(nested, next_prefix, out)
        return out
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        number = float(value)
        if math.isfinite(number):
            out[prefix or "value"] = out.get(prefix or "value", 0.0) + number
    return out


def _normalize_metric_number(value: float) -> Any:
    """Render whole-number floats as ints in metrics output."""
    rounded = round(value)
    if math.isfinite(value) and abs(value - rounded) < 1e-9:
        return int(rounded)
    return value


def cache_write_tokens_from_attempt_logs(attempt_logs: Any) -> float:
    """Return cache-write/create tokens reported by a set of request attempts."""
    total = 0.0
    if not isinstance(attempt_logs, list):
        return total
    for attempt in attempt_logs:
        if not isinstance(attempt, dict):
            continue
        response_payload = attempt.get("response")
        if not isinstance(response_payload, dict):
            continue
        usage_metadata = response_payload.get("usage_metadata")
        if not isinstance(usage_metadata, dict):
            continue
        for field_path, value in _flatten_numeric_metrics(usage_metadata).items():
            lowered = field_path.lower()
            if (
                ("cache" in lowered or "cached" in lowered)
                and "token" in lowered
                and any(marker in lowered for marker in ("write", "creation", "create"))
            ):
                total += value
    return total


def compute_usage_metadata_summary(log_records: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate usage-metadata/caching signals from prompt logs."""
    attempts_total = 0
    attempts_with_usage_metadata = 0
    attempts_with_cached_token_signals = 0
    cached_tokens_total_estimate = 0.0
    cache_read_tokens_total = 0.0
    cache_write_tokens_total = 0.0
    cache_token_fields_totals: Dict[str, float] = {}
    attempts_with_gemini_cached_content_token_signals = 0
    gemini_cached_content_token_count_total = 0.0
    gemini_cached_content_token_fields_totals: Dict[str, float] = {}

    for record in log_records:
        if not isinstance(record, dict):
            continue
        attempts = record.get("attempts")
        if not isinstance(attempts, list):
            continue
        for attempt in attempts:
            if not isinstance(attempt, dict):
                continue
            attempts_total += 1
            response_payload = attempt.get("response")
            if not isinstance(response_payload, dict):
                continue
            usage_metadata = response_payload.get("usage_metadata")
            if not isinstance(usage_metadata, dict):
                continue
            attempts_with_usage_metadata += 1

            flattened = _flatten_numeric_metrics(usage_metadata)
            attempt_cache_values: List[float] = []
            attempt_has_gemini_cached_content_tokens = False
            for field_path, value in flattened.items():
                lowered = field_path.lower()
                if ("cache" in lowered or "cached" in lowered) and "token" in lowered:
                    cache_token_fields_totals[field_path] = (
                        cache_token_fields_totals.get(field_path, 0.0) + value
                    )
                    attempt_cache_values.append(value)
                    if "read" in lowered or "hit" in lowered:
                        cache_read_tokens_total += value
                    elif "cached" in lowered and "write" not in lowered and "creation" not in lowered and "create" not in lowered:
                        # Fields like prompt_tokens_details.cached_tokens (OpenAI) and
                        # usageMetadata.cachedContentTokenCount (Gemini) represent cache reads
                        # but don't contain "read" or "hit" in their name.
                        cache_read_tokens_total += value
                    if "write" in lowered or "creation" in lowered or "create" in lowered:
                        cache_write_tokens_total += value
                canonical = re.sub(r"[^a-z0-9]", "", lowered)
                if "cachedcontenttokencount" in canonical:
                    gemini_cached_content_token_fields_totals[field_path] = (
                        gemini_cached_content_token_fields_totals.get(field_path, 0.0) + value
                    )
                    gemini_cached_content_token_count_total += value
                    attempt_has_gemini_cached_content_tokens = True

            if attempt_cache_values:
                attempts_with_cached_token_signals += 1
                cached_tokens_total_estimate += max(attempt_cache_values)
            if attempt_has_gemini_cached_content_tokens:
                attempts_with_gemini_cached_content_token_signals += 1

    normalized_fields = {
        field_path: _normalize_metric_number(value)
        for field_path, value in sorted(cache_token_fields_totals.items())
    }
    normalized_gemini_fields = {
        field_path: _normalize_metric_number(value)
        for field_path, value in sorted(gemini_cached_content_token_fields_totals.items())
    }
    return {
        "attempts_total": attempts_total,
        "attempts_with_usage_metadata": attempts_with_usage_metadata,
        "attempts_with_cached_token_signals": attempts_with_cached_token_signals,
        "cached_tokens_total_estimate": _normalize_metric_number(cached_tokens_total_estimate),
        "cache_read_tokens_total": _normalize_metric_number(cache_read_tokens_total),
        "cache_write_tokens_total": _normalize_metric_number(cache_write_tokens_total),
        "cache_token_fields_totals": normalized_fields,
        "attempts_with_gemini_cached_content_token_signals": attempts_with_gemini_cached_content_token_signals,
        "gemini_cached_content_token_count_total": _normalize_metric_number(
            gemini_cached_content_token_count_total
        ),
        "gemini_cached_content_token_fields_totals": normalized_gemini_fields,
    }


def _as_finite_number(value: Any) -> Optional[float]:
    """Convert numeric-like values to finite floats."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        if math.isfinite(number):
            return number
    return None


def compute_token_usage_totals(log_records: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate input/cached/output/thinking token totals across prompt-log attempts."""
    attempts_total = 0
    attempts_with_token_usage = 0
    attempts_with_cached_input_tokens = 0
    attempts_with_thinking_tokens = 0
    attempts_with_output_tokens = 0

    input_tokens_total = 0.0
    cached_input_tokens_total = 0.0
    output_tokens_total = 0.0
    thinking_tokens_total = 0.0

    for record in log_records:
        if not isinstance(record, dict):
            continue
        attempts = record.get("attempts")
        if not isinstance(attempts, list):
            continue

        for attempt in attempts:
            if not isinstance(attempt, dict):
                continue
            attempts_total += 1
            response_payload = attempt.get("response")
            if not isinstance(response_payload, dict):
                continue

            usage_metadata = response_payload.get("usage_metadata")
            usage_payload: Dict[str, Any] = {}
            if isinstance(usage_metadata, dict):
                usage_obj = usage_metadata.get("usage")
                if isinstance(usage_obj, dict):
                    usage_payload = usage_obj

            prompt_tokens = None
            completion_tokens = None
            total_tokens = None
            cached_input_tokens = None

            if usage_payload:
                prompt_tokens = _as_finite_number(usage_payload.get("prompt_tokens"))
                if prompt_tokens is None:
                    prompt_tokens = _as_finite_number(usage_payload.get("input_tokens"))
                completion_tokens = _as_finite_number(usage_payload.get("completion_tokens"))
                if completion_tokens is None:
                    completion_tokens = _as_finite_number(usage_payload.get("output_tokens"))
                total_tokens = _as_finite_number(usage_payload.get("total_tokens"))

                prompt_details = usage_payload.get("prompt_tokens_details")
                if isinstance(prompt_details, dict):
                    cached_input_tokens = _as_finite_number(prompt_details.get("cached_tokens"))

            # Fallback to response-level token counters when usage payload is absent/incomplete.
            if prompt_tokens is None:
                prompt_tokens = _as_finite_number(response_payload.get("prompt_tokens"))
            if completion_tokens is None:
                completion_tokens = _as_finite_number(response_payload.get("completion_tokens"))
            if total_tokens is None:
                total_tokens = _as_finite_number(response_payload.get("total_tokens"))

            # Scan flattened metadata for token fields not covered by standard keys.
            flattened = _flatten_numeric_metrics(usage_metadata) if isinstance(usage_metadata, dict) else {}
            prompt_candidates: List[float] = []
            completion_candidates: List[float] = []
            total_candidates: List[float] = []
            cached_candidates: List[float] = []
            thinking_candidates: List[float] = []

            for field_path, value in flattened.items():
                lowered = field_path.lower()
                canonical = re.sub(r"[^a-z0-9]", "", lowered)

                if canonical.endswith("prompttokens") or canonical.endswith("inputtokens"):
                    prompt_candidates.append(value)
                if canonical.endswith("completiontokens") or canonical.endswith("outputtokens"):
                    completion_candidates.append(value)
                if canonical.endswith("totaltokens"):
                    total_candidates.append(value)

                if ("cached" in lowered or "cache" in lowered) and "token" in lowered:
                    if "write" not in lowered and "creation" not in lowered and "create" not in lowered:
                        cached_candidates.append(value)

                if (
                    "reasoningtoken" in canonical
                    or "thinkingtoken" in canonical
                    or "thoughtstoken" in canonical
                ):
                    thinking_candidates.append(value)

            if prompt_tokens is None and prompt_candidates:
                prompt_tokens = max(prompt_candidates)
            if completion_tokens is None and completion_candidates:
                completion_tokens = max(completion_candidates)
            if total_tokens is None and total_candidates:
                total_tokens = max(total_candidates)
            if cached_input_tokens is None and cached_candidates:
                cached_input_tokens = max(cached_candidates)

            thinking_tokens = max(thinking_candidates) if thinking_candidates else None

            output_tokens = None
            if total_tokens is not None and prompt_tokens is not None:
                output_tokens = max(total_tokens - prompt_tokens, 0.0)
            elif completion_tokens is not None:
                output_tokens = completion_tokens + (thinking_tokens or 0.0)

            has_any_tokens = False

            if prompt_tokens is not None:
                input_tokens_total += prompt_tokens
                has_any_tokens = True

            if cached_input_tokens is not None:
                cached_input_tokens_total += cached_input_tokens
                has_any_tokens = True
                if cached_input_tokens > 0:
                    attempts_with_cached_input_tokens += 1

            if output_tokens is not None:
                output_tokens_total += output_tokens
                has_any_tokens = True
                if output_tokens > 0:
                    attempts_with_output_tokens += 1

            if thinking_tokens is not None:
                thinking_tokens_total += thinking_tokens
                has_any_tokens = True
                if thinking_tokens > 0:
                    attempts_with_thinking_tokens += 1

            if has_any_tokens:
                attempts_with_token_usage += 1

    non_cached_input_tokens_total = max(input_tokens_total - cached_input_tokens_total, 0.0)

    return {
        "attempts_total": attempts_total,
        "attempts_with_token_usage": attempts_with_token_usage,
        "attempts_with_output_tokens": attempts_with_output_tokens,
        "attempts_with_cached_input_tokens": attempts_with_cached_input_tokens,
        "attempts_with_thinking_tokens": attempts_with_thinking_tokens,
        "input_tokens_total": _normalize_metric_number(input_tokens_total),
        "cached_input_tokens_total": _normalize_metric_number(cached_input_tokens_total),
        "non_cached_input_tokens_total": _normalize_metric_number(non_cached_input_tokens_total),
        "output_tokens_total": _normalize_metric_number(output_tokens_total),
        "thinking_tokens_total": _normalize_metric_number(thinking_tokens_total),
        "output_tokens_definition": "total_tokens - prompt_tokens (or completion_tokens + thinking_tokens fallback)",
    }


def is_placeholder_value(value: Optional[str]) -> bool:
    """Return True if a value looks like an unresolved placeholder token."""
    if value is None:
        return True
    normalized = str(value).strip().lower()
    if not normalized:
        return True
    placeholder_prefixes = ("your-", "replace-", "changeme", "<")
    if normalized.startswith(placeholder_prefixes):
        return True
    if "your-" in normalized and "api-key" in normalized:
        return True
    return False


def decode_cli_system_prompt(raw_prompt: Optional[str]) -> Optional[str]:
    """Decode GUI-escaped newline/tab/backslash sequences back into the original text."""
    if raw_prompt is None or "\\" not in raw_prompt:
        return raw_prompt
    replacements = {
        "\\r\\n": "\n",
        "\\n": "\n",
        "\\r": "\r",
        "\\t": "\t",
        "\\\\": "\\",
    }
    decoded = raw_prompt
    for pattern, replacement in replacements.items():
        decoded = decoded.replace(pattern, replacement)
    return decoded


def decode_system_prompt_b64(encoded_prompt: Optional[str]) -> Optional[str]:
    """Decode a base64-encoded system prompt produced by the GUI."""
    if not encoded_prompt:
        return None
    try:
        decoded_bytes = base64.b64decode(encoded_prompt, validate=True)
        return decoded_bytes.decode("utf-8")
    except Exception:
        logging.error("Unable to decode system prompt from base64 as UTF-8.")
        return None


def safe_float(value: Any, default: float = float("nan")) -> float:
    """Convert a value to float, returning default on failure."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def is_quota_or_rate_limit_error(exc: BaseException) -> bool:
    """Best-effort detection for provider quota/rate-limit failures."""
    for attr_name in ("status_code", "status", "http_status"):
        status_value = getattr(exc, attr_name, None)
        if status_value is None:
            continue
        status_text = str(status_value).strip()
        if status_text in {"402", "429"}:
            return True

    text = str(exc).strip().lower()
    indicators = (
        "429",
        "too many requests",
        "rate limit",
        "resource has been exhausted",
        "resource exhausted",
        "insufficient balance",
        "insufficient_quota",
        "exceeded your current quota",
        "quota",
    )
    return any(marker in text for marker in indicators)


def is_permanent_provider_billing_error(exc: BaseException) -> bool:
    """Detect payment failures that cannot succeed by retrying this run."""
    for attr_name in ("status_code", "status", "http_status"):
        status_value = getattr(exc, attr_name, None)
        if str(status_value).strip() == "402":
            return True

    text = str(exc).strip().lower()
    return "insufficient balance" in text or "payment required" in text


def is_retryable_resource_exhausted_error(exc: BaseException) -> bool:
    """Detect transient provider-side resource exhaustion worth retrying with long backoff."""
    status_code: Optional[int] = None
    for attr_name in ("status_code", "status", "http_status", "code"):
        raw_value = getattr(exc, attr_name, None)
        if raw_value is None:
            continue
        try:
            status_code = int(str(raw_value).strip())
            break
        except (TypeError, ValueError):
            continue

    text = str(exc).strip().lower()
    if not text:
        return status_code == 429

    if "resource exhausted" in text or "resource has been exhausted" in text:
        return True
    if "resource_exhausted" in text:
        return True

    if status_code == 429 and (
        "too many requests" in text or "rate limit" in text or "try again later" in text
    ):
        return True
    return False


def is_empty_model_response_error(exc: BaseException) -> bool:
    """Best-effort detection for empty textual model responses."""
    text = str(exc).strip().lower()
    if not text:
        return False
    markers = (
        "empty model response",
        "empty response",
        "response was empty",
        "no output text",
    )
    return any(marker in text for marker in markers)


def is_request_timeout_error(exc: BaseException) -> bool:
    """Best-effort detection for transport/request timeout failures."""
    class_name = exc.__class__.__name__.strip().lower()
    if "timeout" in class_name:
        return True
    text = str(exc).strip().lower()
    if not text:
        return False
    markers = (
        "timed out",
        "timeout",
        "readtimeout",
        "connecttimeout",
    )
    return any(marker in text for marker in markers)


def is_retryable_provider_cancellation_error(exc: BaseException) -> bool:
    """Detect transient provider-side cancellations (for example HTTP 499/CANCELLED)."""
    status_code: Optional[int] = None
    for attr_name in ("status_code", "status", "http_status", "code"):
        raw_value = getattr(exc, attr_name, None)
        if raw_value is None:
            continue
        try:
            status_code = int(str(raw_value).strip())
            break
        except (TypeError, ValueError):
            continue

    if status_code == 499:
        return True

    text = str(exc).strip().lower()
    if not text:
        return False
    markers = (
        "operation was cancelled",
        "operation was canceled",
        "request cancelled",
        "request canceled",
        "status': 'cancelled'",
        '"status": "cancelled"',
        " status cancelled",
        " code: 499",
        "http/1.1 499",
    )
    return any(marker in text for marker in markers)


def is_retryable_provider_server_error(exc: BaseException) -> bool:
    """Best-effort detection for transient provider-side 5xx/server failures."""
    status_code: Optional[int] = None
    for attr_name in ("status_code", "status", "http_status", "code"):
        raw_value = getattr(exc, attr_name, None)
        if raw_value is None:
            continue
        try:
            status_code = int(str(raw_value).strip())
            break
        except (TypeError, ValueError):
            continue

    if status_code is not None and 500 <= status_code <= 599:
        return True

    class_name = exc.__class__.__name__.strip().lower()
    if "internalservererror" in class_name:
        return True

    text = str(exc).strip().lower()
    if not text:
        return False
    markers = (
        "service unavailable",
        "internal server error",
        "bad gateway",
        "gateway timeout",
        "upstream connect error",
        "connection termination",
        "temporarily unavailable",
    )
    return any(marker in text for marker in markers)


def is_malformed_model_response_error(exc: BaseException) -> bool:
    """Best-effort detection for malformed provider completion payloads."""
    text = str(exc).strip().lower()
    if not text:
        return False
    markers = (
        "malformed chat completion response",
        "nonetype' object has no attribute 'content'",
    )
    return any(marker in text for marker in markers)


def ensure_directory(path: str) -> None:
    """Create the directory for path if it does not yet exist."""
    directory = os.path.dirname(os.path.abspath(path))
    if directory and not os.path.exists(directory):
        os.makedirs(directory, exist_ok=True)


def parse_optional_int(value: Any) -> Optional[int]:
    """Parse an optional integer-like CSV value."""
    text = "" if value is None else str(value).strip()
    if not text:
        return None
    try:
        return int(text)
    except ValueError:
        try:
            number = float(text)
        except ValueError:
            return None
        if math.isfinite(number) and number.is_integer():
            return int(number)
    return None


def parse_optional_float(value: Any) -> Optional[float]:
    """Parse an optional floating-point CSV value."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    text = "" if value is None else str(value).strip()
    if not text or "*" in text:
        return None
    try:
        number = float(text)
    except ValueError:
        return None
    if not math.isfinite(number):
        return None
    return number


def parse_optional_bool(value: Any) -> Optional[bool]:
    """Parse an optional boolean-like value."""
    text = "" if value is None else str(value).strip().lower()
    if not text:
        return None
    if text in {"1", "true", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "no", "n", "off"}:
        return False
    return None


def normalize_column_name(name: Any) -> str:
    """Normalize a CSV column name for case-insensitive comparisons."""
    return "" if name is None else str(name).strip().casefold()


def build_case_insensitive_column_lookup(fieldnames: Iterable[Any], path: str) -> Dict[str, str]:
    """Return normalized->original CSV header mapping, keeping first duplicate match."""
    lookup: Dict[str, str] = {}
    for raw_name in fieldnames:
        column_name = "" if raw_name is None else str(raw_name).strip()
        if not column_name:
            continue
        normalized = normalize_column_name(column_name)
        existing = lookup.get(normalized)
        if existing is not None and existing != column_name:
            logging.warning(
                "Column %r in %s duplicates %r when matched case-insensitively; using %r.",
                column_name,
                path,
                existing,
                existing,
            )
            continue
        if existing is None:
            lookup[normalized] = column_name
    return lookup


def resolve_column_name(column_lookup: Dict[str, str], expected_name: str) -> Optional[str]:
    """Resolve a desired logical column name to its actual CSV header."""
    return column_lookup.get(normalize_column_name(expected_name))


def row_text_value(row: Dict[str, Any], column_name: Optional[str], default: str = "") -> str:
    """Read a trimmed text value from row[column_name], returning default when missing."""
    if not column_name:
        return default
    value = row.get(column_name)
    if value is None:
        return default
    return str(value).strip()


def row_raw_value(row: Dict[str, Any], column_name: Optional[str]) -> Any:
    """Read the raw row[column_name] value, returning None when column is unavailable."""
    if not column_name:
        return None
    return row.get(column_name)


class AccessTokenProvider(Protocol):
    """Protocol for providers capable of returning short-lived auth tokens."""

    def get_token(self, force_refresh: bool = False) -> str:
        ...


class VertexAccessTokenProvider:
    """Refresh Vertex OAuth access tokens via a shell command."""

    def __init__(
        self,
        initial_token: Optional[str],
        refresh_command: Optional[str] = None,
        refresh_interval_seconds: int = VERTEX_DEFAULT_ACCESS_TOKEN_REFRESH_SECONDS,
        auto_adc_login: bool = True,
        adc_login_command: Optional[str] = None,
    ) -> None:
        normalized_initial = (initial_token or "").strip()
        self._token: Optional[str] = normalized_initial or None
        # Unknown age for externally supplied token: force an early refresh attempt.
        self._expires_at_epoch: Optional[float] = 0.0 if self._token else None
        self._refresh_command = (
            (refresh_command or VERTEX_DEFAULT_ACCESS_TOKEN_COMMAND).strip()
            or VERTEX_DEFAULT_ACCESS_TOKEN_COMMAND
        )
        self._refresh_command = resolve_gcloud_shell_command(self._refresh_command) or self._refresh_command
        self._refresh_interval_seconds = max(60, int(refresh_interval_seconds))
        self._auto_adc_login = bool(auto_adc_login)
        self._adc_login_command = (
            (adc_login_command or VERTEX_DEFAULT_ADC_LOGIN_COMMAND).strip()
            or VERTEX_DEFAULT_ADC_LOGIN_COMMAND
        )
        self._adc_login_command = resolve_gcloud_shell_command(self._adc_login_command) or self._adc_login_command
        self._attempted_adc_login = False
        self._warned_static_fallback = False
        self._lock = threading.Lock()

    def _extract_subprocess_error_text(self, exc: subprocess.CalledProcessError) -> str:
        stdout = str(exc.stdout or "").strip()
        stderr = str(exc.stderr or "").strip()
        pieces = [piece for piece in (stderr, stdout, str(exc)) if piece]
        return " | ".join(pieces).lower()

    def _looks_like_missing_adc(self, exc: subprocess.CalledProcessError) -> bool:
        text = self._extract_subprocess_error_text(exc)
        indicators = (
            "default credentials were not found",
            "application default credentials",
            "run `gcloud auth application-default login`",
            "run 'gcloud auth application-default login'",
            "gcloud.auth.application-default.print-access-token",
        )
        return any(marker in text for marker in indicators)

    def _can_attempt_interactive_adc_login(self) -> bool:
        return bool(self._auto_adc_login and sys.stdin.isatty() and sys.stdout.isatty())

    def _attempt_adc_login(self) -> bool:
        if self._attempted_adc_login:
            return False
        if not self._can_attempt_interactive_adc_login():
            return False
        self._attempted_adc_login = True
        logging.warning(
            "Vertex Application Default Credentials are missing. Launching interactive login: %s",
            self._adc_login_command,
        )
        try:
            subprocess.run(self._adc_login_command, shell=True, check=True)
            logging.info("Vertex ADC login completed. Retrying access-token refresh.")
            return True
        except Exception as login_exc:  # noqa: BLE001
            logging.error("Vertex ADC interactive login failed: %s", login_exc)
            return False

    def _refresh_from_command(self) -> str:
        completed = subprocess.run(
            self._refresh_command,
            shell=True,
            capture_output=True,
            text=True,
            check=True,
        )
        stdout = (completed.stdout or "").strip()
        if not stdout:
            stderr = (completed.stderr or "").strip()
            raise RuntimeError(
                "Vertex token refresh command returned no token output."
                + (f" stderr: {stderr}" if stderr else "")
            )
        token = stdout.splitlines()[-1].strip()
        if not token:
            raise RuntimeError("Vertex token refresh command returned an empty token line.")
        self._token = token
        self._expires_at_epoch = time.time() + self._refresh_interval_seconds
        return token

    def get_token(self, force_refresh: bool = False) -> str:
        with self._lock:
            now = time.time()
            if not force_refresh and self._token:
                if self._expires_at_epoch is None:
                    return self._token
                if now < (self._expires_at_epoch - VERTEX_ACCESS_TOKEN_REFRESH_SKEW_SECONDS):
                    return self._token

            try:
                return self._refresh_from_command()
            except subprocess.CalledProcessError as exc:
                if self._looks_like_missing_adc(exc) and self._attempt_adc_login():
                    try:
                        return self._refresh_from_command()
                    except Exception:  # noqa: BLE001
                        pass
                if self._token:
                    self._expires_at_epoch = None
                    if not self._warned_static_fallback:
                        logging.warning(
                            "Unable to refresh Vertex access token automatically (%s). "
                            "Continuing with the currently configured token.",
                            exc,
                        )
                        self._warned_static_fallback = True
                    return self._token
                raise RuntimeError(
                    "Unable to obtain a Vertex access token. "
                    "Run `gcloud auth application-default login` and ensure the refresh "
                    f"command works: {self._refresh_command}"
                ) from exc
            except Exception as exc:  # noqa: BLE001
                if self._token:
                    self._expires_at_epoch = None
                    if not self._warned_static_fallback:
                        logging.warning(
                            "Unable to refresh Vertex access token automatically (%s). "
                            "Continuing with the currently configured token.",
                            exc,
                        )
                        self._warned_static_fallback = True
                    return self._token
                raise RuntimeError(
                    "Unable to obtain a Vertex access token. "
                    "Run `gcloud auth application-default login` and ensure the refresh "
                    f"command works: {self._refresh_command}"
                ) from exc


def extract_json_object(text: str) -> Dict[str, Any]:
    """Extract and parse the first JSON object from a string."""
    text = text.strip()
    if not text:
        raise ValueError("Empty model response")

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            raise
        return json.loads(match.group(0))


def sanitize_model_identifier(model: str) -> str:
    """Return a filesystem-friendly model identifier."""
    slug = re.sub(r"[^0-9A-Za-z]+", "", model.lower())
    return slug or "model"


def _split_old_run_tail(tail: str) -> Tuple[str, str]:
    """Split legacy '<provider>_<model>' (or '<model>') tail into provider/model hints."""
    normalized = str(tail or "").strip("_")
    if not normalized:
        return "", ""
    tokens = [token for token in normalized.split("_") if token]
    if not tokens:
        return "", ""
    if len(tokens) == 1:
        return "", tokens[0]

    known_providers = {
        "openai",
        "anthropic",
        "cohere",
        "google",
        "huggingface",
        "einfra",
        "requesty",
        "vertex",
    }
    first = tokens[0].lower()
    if first in known_providers:
        return tokens[0], "_".join(tokens[1:])
    return "", "_".join(tokens)


def parse_run_basename(base_name: str) -> Optional[Dict[str, str]]:
    """Parse either legacy or canonical run basename into normalized parts."""
    candidate = str(base_name or "").strip()
    if not candidate:
        return None

    new_match = NEW_RUN_BASENAME_RE.match(candidate)
    if new_match:
        return {
            "task": new_match.group("task"),
            "provider": new_match.group("provider"),
            "model": new_match.group("model"),
            "timestamp": new_match.group("timestamp"),
            "extra": new_match.group("extra") or "",
        }

    legacy_match = OLD_RUN_BASENAME_RE.match(candidate)
    if not legacy_match:
        return None
    provider_hint, model_hint = _split_old_run_tail(legacy_match.group("tail"))
    return {
        "task": legacy_match.group("task"),
        "provider": provider_hint,
        "model": model_hint,
        "timestamp": legacy_match.group("timestamp"),
        "extra": legacy_match.group("extra") or "",
    }


def format_run_basename(
    task: str,
    provider: str,
    model: str,
    timestamp_tag: str,
    extra_suffix: str = "",
) -> str:
    """Format run basename using the canonical double-underscore naming scheme."""
    safe_task = str(task or "").strip()
    safe_provider = str(provider or "").strip()
    safe_model = str(model or "").strip()
    safe_timestamp = str(timestamp_tag or "").strip()
    safe_extra = str(extra_suffix or "").strip()
    if safe_extra and not safe_extra.startswith("__"):
        safe_extra = f"__{safe_extra}"
    return f"{safe_task}__{safe_provider}__{safe_model}__{safe_timestamp}{safe_extra}"


def normalize_run_basename_for_artifacts(base_name: str) -> str:
    """Normalize legacy output basenames so artifacts always use canonical names."""
    parsed = parse_run_basename(base_name)
    if not parsed:
        return str(base_name or "").strip()
    return format_run_basename(
        task=parsed.get("task", ""),
        provider=parsed.get("provider", ""),
        model=parsed.get("model", ""),
        timestamp_tag=parsed.get("timestamp", ""),
        extra_suffix=parsed.get("extra", ""),
    )


def split_validator_args(raw_args: Optional[str]) -> List[str]:
    """Split a validator args string into argv tokens (supports quoting)."""
    if not raw_args:
        return []
    raw = str(raw_args).strip()
    if not raw:
        return []
    try:
        return shlex.split(raw, posix=(os.name != "nt"))
    except ValueError as exc:
        raise ValueError(f"Unable to parse --validator_args: {exc}") from exc


def render_cli_command(tokens: List[str]) -> str:
    """Render argv tokens as a shell-ready command string."""
    cleaned = [str(token) for token in tokens if str(token) != ""]
    if not cleaned:
        return ""
    if os.name == "nt":
        return subprocess.list2cmdline(cleaned)
    return shlex.join(cleaned)


def resolve_invocation_tokens(argv: Optional[List[str]]) -> List[str]:
    """Resolve the command tokens used to invoke this run."""
    if argv is None:
        return [str(token) for token in sys.argv]
    script_token = sys.argv[0] if sys.argv else "benchmark_agent.py"
    return [str(script_token), *[str(token) for token in argv]]


def collect_explicit_cli_dests(
    parser: argparse.ArgumentParser,
    argv: Optional[List[str]],
) -> set[str]:
    """Return argparse dest names that were explicitly present in the CLI argv."""
    raw_tokens = sys.argv[1:] if argv is None else argv
    option_actions = getattr(parser, "_option_string_actions", {})
    explicit: set[str] = set()
    for token in raw_tokens:
        action = option_actions.get(str(token).split("=", 1)[0])
        if action is None:
            continue
        dest = getattr(action, "dest", None)
        if dest and dest is not argparse.SUPPRESS:
            explicit.add(str(dest))
    if "system_prompt" in explicit or "system_prompt_b64" in explicit:
        explicit.add("system_prompt")
        explicit.add("system_prompt_b64")
    return explicit


def extract_load_params_path(argv: Optional[List[str]]) -> Optional[str]:
    """Return the last metrics path supplied through --load_params/--load-params."""
    raw_tokens = list(sys.argv[1:] if argv is None else argv)
    selected: Optional[str] = None
    index = 0
    while index < len(raw_tokens):
        token = str(raw_tokens[index])
        if token in {"--load_params", "--load-params"}:
            if index + 1 >= len(raw_tokens):
                return ""
            selected = str(raw_tokens[index + 1])
            index += 2
            continue
        for option in ("--load_params=", "--load-params="):
            if token.startswith(option):
                selected = token[len(option):]
                break
        index += 1
    return selected


def validate_loaded_parameter_value(
    parser: argparse.ArgumentParser,
    dest: str,
    value: Any,
) -> Any:
    """Validate and normalize one stored run_config value for an argparse action."""
    action = next((item for item in parser._actions if item.dest == dest), None)
    if action is None:
        raise ValueError(f"unsupported parameter {dest!r}")

    normalized = normalize_resume_value(dest, value)
    if isinstance(action, argparse.BooleanOptionalAction) and normalized is None:
        return None
    if isinstance(action, (argparse._StoreTrueAction, argparse._StoreFalseAction)) or isinstance(
        action, argparse.BooleanOptionalAction
    ):
        if not isinstance(normalized, bool):
            raise ValueError(f"{dest!r} must be a boolean")
        return normalized

    values = normalized if isinstance(normalized, list) else [normalized]
    if isinstance(normalized, list) and action.nargs not in ("+", "*"):
        raise ValueError(f"{dest!r} must not be a list")
    converted: List[Any] = []
    for item in values:
        converted_item = item
        if item is not None and action.type is not None:
            try:
                converted_item = action.type(item)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"invalid value for {dest!r}: {item!r}") from exc
        if converted_item is not None and action.choices is not None and converted_item not in action.choices:
            choices = ", ".join(str(choice) for choice in action.choices)
            raise ValueError(f"invalid value for {dest!r}: {converted_item!r} (choose from {choices})")
        converted.append(converted_item)
    return converted if isinstance(normalized, list) else converted[0]


def apply_metrics_parameter_defaults(
    parser: argparse.ArgumentParser,
    argv: Optional[List[str]],
) -> Optional[str]:
    """Load run_config from a metrics artifact and install it as parser defaults."""
    raw_path = extract_load_params_path(argv)
    if raw_path is None:
        return None
    if not str(raw_path).strip():
        parser.error("--load_params requires a metrics JSON path.")

    resolved = resolve_user_path(raw_path)
    if not os.path.isfile(resolved):
        parser.error(f"--load_params file not found: {resolved}")
    try:
        with open(resolved, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        parser.error(f"Could not load --load_params file {resolved}: {exc}")
    if not isinstance(payload, dict):
        parser.error("--load_params metrics JSON must contain an object.")
    run_config = payload.get("run_config")
    if not isinstance(run_config, dict):
        parser.error("--load_params metrics JSON must contain a run_config object.")

    explicit_dests = collect_explicit_cli_dests(parser, argv)
    provider_changed = False
    if "provider" in explicit_dests:
        cli_args, _ = parser.parse_known_args(argv)
        provider_changed = (
            str(cli_args.provider or "openai").strip().lower()
            != str(run_config.get("provider") or "openai").strip().lower()
        )

    defaults: Dict[str, Any] = {}
    for dest in RESUME_RECOVERABLE_ARG_DESTS:
        if dest not in run_config:
            continue
        if dest in {"system_prompt", "system_prompt_b64"} and dest in explicit_dests:
            continue
        # Credential mappings belong to the saved provider. Let the new provider
        # resolve its own defaults; explicit CLI mappings still win during parsing.
        if provider_changed and dest in {"api_key_var", "api_base_var"}:
            continue
        try:
            defaults[dest] = validate_loaded_parameter_value(parser, dest, run_config[dest])
        except ValueError as exc:
            parser.error(f"Invalid --load_params run_config: {exc}")
    parser.set_defaults(**defaults)
    return resolved


def normalize_recorded_argv_for_parser(recorded_argv: Optional[List[Any]]) -> List[str]:
    """Normalize stored run-command argv into parser-ready tokens."""
    if not recorded_argv:
        return []
    tokens = [str(token) for token in recorded_argv if str(token).strip()]
    if tokens and not tokens[0].startswith("-"):
        return tokens[1:]
    return tokens


def normalize_resume_value(dest: str, value: Any) -> Any:
    """Normalize a recovered resume value into the current argparse shape."""
    if dest == "input":
        if value is None:
            return []
        if isinstance(value, str):
            cleaned = value.strip()
            return [cleaned] if cleaned else []
        if isinstance(value, (list, tuple)):
            return [str(item).strip() for item in value if str(item).strip()]
        cleaned = str(value).strip()
        return [cleaned] if cleaned else []
    if isinstance(value, str):
        return value
    if isinstance(value, (bool, int, float)) or value is None:
        return value
    return copy.deepcopy(value)


def is_missing_resume_value(value: Any) -> bool:
    """Return True when a recovered resume value should be treated as absent."""
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, (list, tuple)):
        return len(value) == 0
    return False


def is_unsafe_stored_system_prompt(value: Any) -> bool:
    """Return True when a stored prompt is too large to recover or log safely."""
    if not isinstance(value, str):
        return False
    return len(value) > MAX_STORED_SYSTEM_PROMPT_CHARS


def normalize_resume_run_config(config: Any) -> Dict[str, Any]:
    """Normalize a stored run-config payload to the known resume-recoverable keys."""
    if not isinstance(config, dict):
        return {}
    normalized: Dict[str, Any] = {}
    for dest in RESUME_RECOVERABLE_ARG_DESTS:
        if dest not in config:
            continue
        normalized_value = normalize_resume_value(dest, config.get(dest))
        if dest == "system_prompt" and is_unsafe_stored_system_prompt(normalized_value):
            logging.warning(
                "Ignoring recovered system prompt because it is too large for safe resume metadata (%d chars).",
                len(normalized_value),
            )
            continue
        normalized[dest] = normalized_value
    return normalized


def merge_resume_defaults(target: Dict[str, Any], source: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Fill missing resume defaults in target from source."""
    if not source:
        return target
    for dest, raw_value in source.items():
        if dest not in RESUME_RECOVERABLE_ARG_DESTS:
            continue
        normalized_value = normalize_resume_value(dest, raw_value)
        if is_missing_resume_value(normalized_value):
            continue
        if dest in target and not is_missing_resume_value(target[dest]):
            continue
        target[dest] = normalized_value
    return target


def build_run_config_snapshot(args: argparse.Namespace) -> Dict[str, Any]:
    """Capture a canonical run-config snapshot for later resume recovery."""
    snapshot: Dict[str, Any] = {}
    for dest in RESUME_RECOVERABLE_ARG_DESTS:
        if not hasattr(args, dest):
            continue
        if dest == "system_prompt_b64":
            snapshot[dest] = None
            continue
        normalized_value = normalize_resume_value(dest, getattr(args, dest))
        if dest == "input":
            snapshot[dest] = [
                normalized_path
                for item in normalized_value
                if (normalized_path := normalize_metrics_path_reference(item, DEFAULT_INPUT_DIR))
            ]
            continue
        if dest == "labels":
            snapshot[dest] = normalize_metrics_path_reference(normalized_value, DEFAULT_INPUT_DIR)
            continue
        snapshot[dest] = normalized_value
    load_params_value = str(getattr(args, "load_params", "") or "").strip()
    if load_params_value:
        snapshot["load_params"] = normalize_metrics_path_reference(
            load_params_value,
            DEFAULT_METRICS_DIR,
        )
    raw_system_prompt = getattr(args, "system_prompt", None)
    encoded_system_prompt = getattr(args, "system_prompt_b64", None)
    if encoded_system_prompt is not None:
        decoded_system_prompt = decode_system_prompt_b64(encoded_system_prompt)
    else:
        decoded_system_prompt = decode_cli_system_prompt(raw_system_prompt)
    system_prompt_for_snapshot = str(decoded_system_prompt or "")
    if is_unsafe_stored_system_prompt(system_prompt_for_snapshot):
        logging.warning(
            "System prompt is %d chars; omitting it from run metadata to avoid oversized resume logs.",
            len(system_prompt_for_snapshot),
        )
        snapshot["system_prompt"] = ""
    else:
        snapshot["system_prompt"] = system_prompt_for_snapshot
    snapshot["system_prompt_b64"] = None
    if decision_model_name(getattr(args, "model", None)):
        snapshot["confidence_source"] = "choice_probability"
        snapshot["span_verification"] = "unavailable"
    return snapshot


def apply_resume_artifact_defaults(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
    argv: Optional[List[str]],
) -> argparse.Namespace:
    """Apply prompt-log / metrics-derived defaults for an explicit --resume run."""
    if not getattr(args, "resume", False):
        return args

    output_value = str(getattr(args, "output", "") or "").strip()
    if not output_value:
        parser.error("--resume requires --output pointing to an existing output CSV.")
    resolved_output = resolve_user_path(output_value)
    if not os.path.isfile(resolved_output):
        parser.error(
            f"--resume requires an existing output CSV file. Not found: {resolved_output}"
        )

    explicit_dests = collect_explicit_cli_dests(parser, argv)
    recovered_defaults = recover_resume_defaults_from_artifacts(parser, resolved_output)
    saved_provider = str(recovered_defaults.get("provider") or "").strip().lower()
    selected_provider = str(args.provider or "").strip().lower()
    subscription = SUBSCRIPTION_PROVIDERS.get(saved_provider) or SUBSCRIPTION_PROVIDERS.get(selected_provider)
    if "provider" in explicit_dests and saved_provider and selected_provider != saved_provider:
        if subscription:
            parser.error(f"Use a new --output when switching to or from the {subscription} provider.")
    if saved_provider in SUBSCRIPTION_PROVIDERS and "model" in explicit_dests:
        saved_model = recovered_defaults.get("model")
        if saved_model and str(args.model or "").strip() != saved_model:
            parser.error(f"Use a new --output when changing the model for a {subscription} run.")
    for dest in RESUME_RECOVERABLE_ARG_DESTS:
        if dest in explicit_dests or not hasattr(args, dest):
            continue
        if dest not in recovered_defaults:
            continue
        setattr(args, dest, copy.deepcopy(recovered_defaults[dest]))
    args.output = resolved_output
    return args


def build_validator_command(validator_cmd: str, raw_validator_args: Optional[str]) -> List[str]:
    """Build argv for the validator process, using sys.executable for .py scripts."""
    cmd = (validator_cmd or "").strip()
    if not cmd:
        raise ValueError("validator_cmd is empty")
    extra = split_validator_args(raw_validator_args)
    if cmd.lower().endswith(".py"):
        return [sys.executable, cmd, *extra]
    return [cmd, *extra]


def render_validator_retry_message(
    allowed_labels: Iterable[Any],
    instruction: str,
    max_candidates: int,
    max_chars: int,
    retry_message: str = "",
) -> str:
    """Build a deterministic retry instruction appended as an extra user message."""
    cleaned: List[str] = []
    seen: set[str] = set()
    for item in allowed_labels or []:
        value = str(item).strip()
        if not value or value in seen:
            continue
        cleaned.append(value)
        seen.add(value)

    if max_candidates > 0:
        cleaned = cleaned[:max_candidates]

    base_instruction = (instruction or "").strip() or "Choose the correct label from allowed_labels."
    custom_retry_message = (retry_message or "").strip()

    def build_preamble() -> str:
        if custom_retry_message:
            return custom_retry_message
        return "External validator rejected the previous label.\n\n" + base_instruction

    def build_text(labels: List[str], truncated_from: Optional[int] = None) -> str:
        note = ""
        if truncated_from is not None and truncated_from > len(labels):
            note = f"\n\n(Note: allowed_labels truncated from {truncated_from} to {len(labels)} item(s) to fit limits.)"
        serialized = json.dumps(labels, ensure_ascii=False, indent=2)
        return (
            f"{build_preamble()}\n\n"
            'You MUST set "label" to exactly one item in allowed_labels (case-sensitive). '
            'If none fit, return "unclassified".\n\n'
            f"allowed_labels:\n{serialized}{note}"
        )

    if max_chars <= 0:
        return build_text(cleaned)

    full = build_text(cleaned)
    if len(full) <= max_chars:
        return full

    original_count = len(cleaned)
    labels = cleaned
    while len(labels) > 1:
        labels = labels[: max(1, len(labels) // 2)]
        candidate = build_text(labels, truncated_from=original_count)
        if len(candidate) <= max_chars:
            return candidate

    # Fall back to a compact format (no indentation) if still too large.
    compact = (
        f"{build_preamble()}\n\n"
        'You MUST set "label" to exactly one item in allowed_labels (case-sensitive). '
        'If none fit, return "unclassified".\n\n'
        f"allowed_labels: {json.dumps(labels, ensure_ascii=False)}"
    )
    if len(compact) <= max_chars:
        return compact

    return compact[: max_chars].rstrip()


def build_default_output_filename(
    input_path: str,
    provider: str,
    model: str,
    timestamp_tag: str,
) -> str:
    """Construct the default output filename for an input dataset."""
    base_name = os.path.splitext(os.path.basename(input_path))[0]
    provider_slug = provider if provider in SUBSCRIPTION_PROVIDERS else sanitize_model_identifier(provider)
    model_slug = sanitize_model_identifier(model)
    return f"{format_run_basename(base_name, provider_slug, model_slug, timestamp_tag)}.csv"


def resolve_output_path(
    input_path: str,
    provider: str,
    model: str,
    output_argument: Optional[str],
    timestamp_tag: str,
    multiple_inputs: bool,
) -> str:
    """Determine the output path for an input file."""
    filename = build_default_output_filename(input_path, provider, model, timestamp_tag)
    if output_argument:
        resolved_argument = resolve_user_path(output_argument)
        treat_as_directory = (
            multiple_inputs
            or resolved_argument.endswith(os.sep)
            or os.path.isdir(resolved_argument)
            or not os.path.splitext(resolved_argument)[1]
        )
        if treat_as_directory:
            os.makedirs(resolved_argument, exist_ok=True)
            return os.path.join(os.path.abspath(resolved_argument), filename)
        return resolved_argument
    ensure_data_layout()
    return os.path.join(DEFAULT_OUTPUT_DIR, filename)


def mark_node_in_context(left: str, node: str, right: str) -> str:
    """Return the combined context, adding node markers only when needed."""
    left_part = left.rstrip()
    right_part = right.lstrip()

    left_sep = "" if not left_part else " " if not left.endswith((" ", "\n")) else ""
    right_sep = "" if not right_part else " " if not right.startswith((" ", "\n")) else ""

    # Allow users to pre-mark parts of the node; if the input already contains markers,
    # keep it as-is instead of adding another pair.
    has_existing_marker = any(
        marker_left in node or marker_right in node
        for marker_left, marker_right in NODE_MARKER_VARIANTS
    )
    if has_existing_marker:
        marked_node = node
    else:
        marked_node = f"{NODE_MARKER_LEFT}{node}{NODE_MARKER_RIGHT}"

    combined = f"{left_part}{left_sep}{marked_node}{right_sep}{right_part}"
    return combined.strip()


def _extract_marked_spans_for_pair(node: str, marker_left: str, marker_right: str) -> List[str]:
    """Return all substrings wrapped in one specific marker pair."""
    spans: List[str] = []
    search_start = 0
    while True:
        left_idx = node.find(marker_left, search_start)
        if left_idx == -1:
            break
        span_start = left_idx + len(marker_left)
        right_idx = node.find(marker_right, span_start)
        if right_idx == -1:
            break
        span = node[span_start:right_idx].strip()
        if span:
            spans.append(span)
        search_start = right_idx + len(marker_right)
    return spans


def extract_marked_spans(node: str) -> List[str]:
    """Return all substrings that have been explicitly wrapped in marker glyphs."""
    for marker_left, marker_right in NODE_MARKER_VARIANTS:
        spans = _extract_marked_spans_for_pair(node, marker_left, marker_right)
        if spans:
            return spans
    return []


def resolve_span_contract(node: str) -> Tuple[str, str]:
    """Derive the node_echo text and expected span_source for validation."""
    spans = extract_marked_spans(node)
    if spans:
        expected = " ".join(spans)
        return expected, SPAN_SOURCE_MARKED_SUBSPAN
    return node.strip(), SPAN_SOURCE_NODE


def estimate_token_count_from_chars(char_count: int) -> int:
    """Estimate token count from character count using a fixed heuristic."""
    safe_chars = max(0, int(char_count))
    if safe_chars <= 0:
        return 0
    return max(1, int(round(safe_chars / TOKEN_CHAR_ESTIMATE_RATIO)))


def estimate_token_count_from_text(text: str) -> int:
    """Estimate token count for free-form text."""
    return estimate_token_count_from_chars(len(text or ""))


def estimate_cache_padding_tokens(padding_tokens: int) -> int:
    """Estimate token contribution of a cache padding block."""
    safe_tokens = max(0, min(int(padding_tokens), MAX_CACHE_PADDING_TOKENS))
    if safe_tokens <= 0:
        return 0
    char_count = (
        len(CACHE_PADDING_PREFIX)
        + (len(CACHE_PADDING_TOKEN) * safe_tokens)
        + len(CACHE_PADDING_SUFFIX)
    )
    return estimate_token_count_from_chars(char_count)


def estimate_required_cache_padding_tokens(
    shared_prefix_tokens: int, target_shared_prefix_tokens: int
) -> int:
    """Return the minimum cache-padding units required to reach target shared-prefix length."""
    target = max(0, int(target_shared_prefix_tokens))
    baseline = max(0, int(shared_prefix_tokens))
    if target <= 0 or baseline >= target:
        return 0

    low = 0
    high = 1
    while high < MAX_CACHE_PADDING_TOKENS and (
        baseline + estimate_cache_padding_tokens(high)
    ) < target:
        high *= 2
    high = min(high, MAX_CACHE_PADDING_TOKENS)
    if (baseline + estimate_cache_padding_tokens(high)) < target:
        return MAX_CACHE_PADDING_TOKENS

    while low < high:
        mid = (low + high) // 2
        if baseline + estimate_cache_padding_tokens(mid) >= target:
            high = mid
        else:
            low = mid + 1
    return low


def build_cache_padding_text(padding_tokens: int) -> str:
    """Build deterministic filler text to increase prompt length for cache thresholds."""
    safe_tokens = max(0, int(padding_tokens))
    if safe_tokens <= 0:
        return ""
    if safe_tokens > MAX_CACHE_PADDING_TOKENS:
        logging.warning(
            "Requested cache padding tokens (%d) exceed safe cap (%d); truncating.",
            safe_tokens,
            MAX_CACHE_PADDING_TOKENS,
        )
        safe_tokens = MAX_CACHE_PADDING_TOKENS
    filler = CACHE_PADDING_TOKEN * safe_tokens
    return f"{CACHE_PADDING_PREFIX}{filler}{CACHE_PADDING_SUFFIX}"


# --------------------------- Data Loading ---------------------------------- #


@dataclass
class Example:
    example_id: str
    left_context: str
    node: str
    right_context: str
    info: str = ""
    truth: Optional[str] = None
    extras: Dict[str, str] = field(default_factory=dict)


@dataclass
class CompletionResult:
    text: str
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    token_logprobs: Optional[List[Dict[str, Any]]] = None
    usage_metadata: Optional[Dict[str, Any]] = None
    request_controls_requested: Dict[str, str] = field(default_factory=dict)
    request_controls_sent: Dict[str, str] = field(default_factory=dict)
    request_controls_rejected: Dict[str, str] = field(default_factory=dict)
    model_observed: Optional[str] = None


@dataclass
class PromptBuildArtifacts:
    messages: List[Dict[str, Any]]
    shared_prefix_text: str
    variable_payload_text: str
    shared_prefix_tokens_estimate: int
    variable_payload_tokens_estimate: int


@dataclass
class BatchClassificationResult:
    batch_id: str
    predictions: Dict[str, "Prediction"]
    fallback_reasons: Dict[str, str]
    attempt_logs: List[Dict[str, Any]]
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    shared_prefix_tokens_estimate: Optional[int] = None
    variable_prompt_tokens_estimate: Optional[int] = None


@dataclass
class TimeoutProbeScenario:
    name: str
    threads: int
    request_timeout_seconds: Optional[float]
    max_retries: int
    retry_delay: float
    request_interval_ms: int


@dataclass
class TimeoutProbeRunResult:
    scenario: str
    repeat_index: int
    output_path: str
    log_path: str
    elapsed_seconds: float
    total_examples: int
    successful_examples: int
    error_attempts: int
    timeout_attempts: int
    timeout_examples: int
    non_timeout_error_attempts: int
    near_limit_timeout_attempts: int
    timeout_duration_median: Optional[float]
    timeout_duration_p95: Optional[float]
    timed_out_example_ids: List[str]


PROVIDER_DEFAULTS: Dict[str, Dict[str, str]] = {
    "openai": {"api_key_var": "OPENAI_API_KEY", "api_base_var": "OPENAI_BASE_URL"},
    "anthropic": {"api_key_var": "ANTHROPIC_API_KEY", "api_base_var": "ANTHROPIC_BASE_URL"},
    "cohere": {"api_key_var": "COHERE_API_KEY", "api_base_var": "COHERE_BASE_URL"},
    "google": {"api_key_var": "GOOGLE_API_KEY", "api_base_var": "GOOGLE_BASE_URL"},
    "huggingface": {"api_key_var": "HF_API_KEY", "api_base_var": "HF_BASE_URL"},
    "e-infra": {"api_key_var": "E-INFRA_API_KEY", "api_base_var": "E-INFRA_BASE_URL"},
    "openrouter": {
        "api_key_var": "OPENROUTER_API_KEY",
        "api_base_var": "OPENROUTER_BASE_URL",
    },
    "requesty": {"api_key_var": "REQUESTY_API_KEY", "api_base_var": "REQUESTY_BASE_URL"},
    "vertex": {"api_key_var": "VERTEX_ACCESS_TOKEN", "api_base_var": "VERTEX_BASE_URL"},
}

PROVIDER_BASE_FALLBACKS: Dict[str, str] = {
    "openai": "https://api.openai.com/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "requesty": "https://router.requesty.ai/v1",
}


def provider_slug_to_env_prefix(provider_slug: str) -> str:
    """Convert provider slug to an env-var prefix."""
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", (provider_slug or "").strip()).strip("_")
    upper = cleaned.upper()
    return upper or "PROVIDER"


def infer_provider_defaults(provider_slug: str) -> Dict[str, str]:
    """Infer API key/base env-var names from provider slug."""
    prefix = provider_slug_to_env_prefix(provider_slug)
    return {
        "api_key_var": f"{prefix}_API_KEY",
        "api_base_var": f"{prefix}_BASE_URL",
    }


def discover_provider_defaults(env_map: Dict[str, str]) -> Dict[str, Dict[str, str]]:
    """Discover provider env-var mappings from known defaults plus *_API_KEY/*_ACCESS_TOKEN keys."""
    discovered: Dict[str, Dict[str, str]] = {
        slug: dict(defaults) for slug, defaults in PROVIDER_DEFAULTS.items()
    }

    key_pattern = re.compile(r"^([A-Z0-9][A-Z0-9_-]*)_(API_KEY|ACCESS_TOKEN)$")
    candidate_keys = set(env_map.keys()) | set(os.environ.keys())
    for key in candidate_keys:
        match = key_pattern.match(str(key))
        if not match:
            continue
        prefix = match.group(1)
        slug = re.sub(r"[^a-z0-9]+", "-", prefix.lower()).strip("-")
        if not slug or slug in SUBSCRIPTION_PROVIDERS:
            continue
        discovered.setdefault(
            slug,
            {"api_key_var": key, "api_base_var": f"{prefix}_BASE_URL"},
        )

    return discovered


def resolve_vertex_bootstrap_token(
    api_key_var: Optional[str],
    env_map: Dict[str, str],
) -> Optional[str]:
    """Resolve Vertex token value from configured var, then legacy fallback vars."""
    primary = resolve_env_value(api_key_var, env_map)
    if not is_placeholder_value(primary):
        return primary
    legacy = resolve_env_value("VERTEX_API_KEY", env_map)
    if not is_placeholder_value(legacy):
        logging.info(
            "Using legacy VERTEX_API_KEY value as Vertex access token bootstrap."
        )
        return legacy
    alternate = resolve_env_value("VERTEX_ACCESS_TOKEN", env_map)
    if not is_placeholder_value(alternate):
        return alternate
    return None


def resolve_vertex_token_refresh_interval_seconds(
    env_map: Dict[str, str],
    override_seconds: Optional[int] = None,
) -> int:
    """Resolve Vertex token refresh interval from env with sane defaults."""
    if override_seconds is not None:
        return max(60, int(override_seconds))
    raw_value = (
        resolve_env_value("VERTEX_ACCESS_TOKEN_REFRESH_SECONDS", env_map)
        or resolve_env_value("VERTEX_TOKEN_REFRESH_SECONDS", env_map)
        or resolve_env_value("VERTEX_ACCESS_TOKEN_TTL_SECONDS", env_map)
    )
    parsed = parse_optional_int(raw_value)
    if parsed is None or parsed <= 0:
        return VERTEX_DEFAULT_ACCESS_TOKEN_REFRESH_SECONDS
    return parsed


def resolve_vertex_auto_adc_login(
    env_map: Dict[str, str],
    override_value: Optional[bool] = None,
) -> bool:
    """Resolve whether missing ADC should trigger interactive gcloud login."""
    if override_value is not None:
        return bool(override_value)
    raw_value = resolve_env_value("VERTEX_AUTO_ADC_LOGIN", env_map)
    parsed = parse_optional_bool(raw_value)
    if parsed is None:
        return True
    return parsed


def build_vertex_access_token_provider(
    env_map: Dict[str, str],
    initial_token: Optional[str],
    auto_adc_login_override: Optional[bool] = None,
    refresh_interval_seconds_override: Optional[int] = None,
) -> VertexAccessTokenProvider:
    """Create a Vertex token provider configured via env vars."""
    refresh_command = resolve_env_value("VERTEX_ACCESS_TOKEN_COMMAND", env_map)
    if is_placeholder_value(refresh_command):
        refresh_command = None
    adc_login_command = resolve_env_value("VERTEX_ADC_LOGIN_COMMAND", env_map)
    if is_placeholder_value(adc_login_command):
        adc_login_command = None
    refresh_interval_seconds = resolve_vertex_token_refresh_interval_seconds(
        env_map,
        override_seconds=refresh_interval_seconds_override,
    )
    auto_adc_login = resolve_vertex_auto_adc_login(
        env_map,
        override_value=auto_adc_login_override,
    )
    return VertexAccessTokenProvider(
        initial_token=initial_token,
        refresh_command=refresh_command,
        refresh_interval_seconds=refresh_interval_seconds,
        auto_adc_login=auto_adc_login,
        adc_login_command=adc_login_command,
    )


def normalize_api_base(provider: str, api_base: Optional[str]) -> Optional[str]:
    """Ensure the API base ends with a version segment."""
    candidate = (api_base or PROVIDER_BASE_FALLBACKS.get(provider, "")).strip()
    if not candidate:
        return None
    trimmed = candidate.rstrip("/")
    if provider == "vertex":
        if re.search(r"/endpoints/openapi$", trimmed, re.IGNORECASE):
            return trimmed
        if re.search(r"/projects/[^/]+/locations/[^/]+/endpoints$", trimmed, re.IGNORECASE):
            return f"{trimmed}/openapi"
        if re.search(r"/projects/[^/]+/locations/[^/]+$", trimmed, re.IGNORECASE):
            return f"{trimmed}/endpoints/openapi"
        return trimmed
    if provider == "google":
        if re.search(r"/openai$", trimmed, re.IGNORECASE):
            return trimmed
        if re.search(r"/v\d+(?:beta\d*)?$", trimmed, re.IGNORECASE):
            return f"{trimmed}/openai"
        return f"{trimmed}/v1beta/openai"
    if trimmed.endswith("/openapi"):
        return trimmed
    if not re.search(r"/v\d+(?:beta\d*)?$", trimmed, re.IGNORECASE):
        trimmed = f"{trimmed}/v1"
    return trimmed


def openrouter_decisions_endpoint(api_base: Optional[str]) -> str:
    """Resolve the Decisions endpoint alongside the configured OpenRouter API version."""
    base = (api_base or PROVIDER_BASE_FALLBACKS["openrouter"]).rstrip("/")
    api_root = re.sub(r"/v\d+(?:beta\d*)?$", "", base, flags=re.IGNORECASE)
    return f"{api_root}/alpha/decisions"


def einfra_d3_api_base(api_base: Optional[str]) -> str:
    base = normalize_api_base("e-infra", api_base)
    if not base or base == "https://chat.ai.e-infra.cz/api/v1":
        return "https://llm.ai.e-infra.cz/v1"
    return base


def system_one_endpoint(provider: str, model: Optional[str], api_base: Optional[str]) -> Optional[str]:
    """Find the direct endpoint for providers that accept a System One request body."""
    if provider == "openrouter" and is_jev_model(model):
        return openrouter_decisions_endpoint(api_base)
    if provider == "e-infra" and is_einfra_d3_model(model):
        return f"{einfra_d3_api_base(api_base)}/systemone"
    return None


OPENROUTER_JEV_MODELS_QUERY = {"output_modalities": "decisions", "model_authors": "typesafe"}
MODEL_METADATA_ENV_SUFFIXES = ("MODEL_METADATA_URL", "MODEL_INFO_URL")


def first_present_mapping(*values: Any) -> Dict[str, Any]:
    for value in values:
        if isinstance(value, dict):
            return value
    return {}


def first_present_list(*values: Any) -> Optional[List[Any]]:
    for value in values:
        if isinstance(value, list):
            return list(value)
    return None


def _copy_metadata_field(
    target: Dict[str, Any],
    output_key: str,
    *values: Any,
) -> None:
    for value in values:
        if isinstance(value, str):
            text = value.strip()
            if text and "*" not in text:
                target[output_key] = text
                return
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            parsed = float(value)
            if math.isfinite(parsed):
                target[output_key] = parsed
                return
        elif isinstance(value, list):
            target[output_key] = copy.deepcopy(value)
            return
        elif isinstance(value, dict):
            target[output_key] = copy.deepcopy(value)
            return


def sanitize_provider_model_metadata(item: Dict[str, Any]) -> Dict[str, Any]:
    """Keep non-secret model metadata useful for pricing and run display."""
    model_info = first_present_mapping(item.get("model_info"), item.get("info"))
    litellm_params = first_present_mapping(item.get("litellm_params"))
    pricing = first_present_mapping(item.get("pricing"))
    extra_body = first_present_mapping(litellm_params.get("extra_body"), item.get("extra_body"))

    metadata: Dict[str, Any] = {}
    _copy_metadata_field(metadata, "model_name", item.get("model_name"), item.get("name"), item.get("id"))
    _copy_metadata_field(metadata, "litellm_model", litellm_params.get("model"), item.get("model"))
    _copy_metadata_field(metadata, "key", model_info.get("key"), item.get("canonical_slug"))
    _copy_metadata_field(
        metadata,
        "context_size",
        model_info.get("context_size"),
        item.get("context_size"),
        item.get("context_length"),
        item.get("context_window"),
        item.get("inputTokenLimit"),
        item.get("input_token_limit"),
    )
    _copy_metadata_field(
        metadata,
        "max_output_tokens",
        item.get("max_output_tokens"),
        item.get("max_output_length"),
        item.get("outputTokenLimit"),
        item.get("output_token_limit"),
        extra_body.get("max_completion_tokens"),
        extra_body.get("max_tokens"),
    )
    _copy_metadata_field(metadata, "model_source", model_info.get("model_source"), item.get("model_source"))
    _copy_metadata_field(metadata, "quantization", model_info.get("quantization"), item.get("quantization"))
    _copy_metadata_field(
        metadata,
        "capabilities",
        first_present_list(model_info.get("capabilities"), item.get("capabilities"), item.get("supported_features")),
    )
    _copy_metadata_field(
        metadata,
        "supported_openai_params",
        first_present_list(model_info.get("supported_openai_params"), item.get("supported_openai_params")),
    )
    _copy_metadata_field(
        metadata,
        "supported_generation_methods",
        first_present_list(item.get("supportedGenerationMethods"), item.get("supported_generation_methods")),
    )
    _copy_metadata_field(
        metadata,
        "input_modalities",
        first_present_list(item.get("input_modalities"), item.get("inputModalities")),
    )
    _copy_metadata_field(
        metadata,
        "output_modalities",
        first_present_list(item.get("output_modalities"), item.get("outputModalities")),
    )
    if extra_body:
        safe_extra_body = {
            key: value
            for key, value in extra_body.items()
            if key in {"max_tokens", "max_completion_tokens", "presence_penalty", "model_group", "enable_thinking"}
        }
        if safe_extra_body:
            metadata["extra_body"] = copy.deepcopy(safe_extra_body)

    cost_fields = {
        "input_cost_per_token": (
            model_info.get("input_cost_per_token"),
            item.get("input_cost_per_token"),
            litellm_params.get("input_cost_per_token"),
            pricing.get("prompt"),
            pricing.get("input"),
        ),
        "cached_input_cost_per_token": (
            model_info.get("cached_input_cost_per_token"),
            item.get("cached_input_cost_per_token"),
            pricing.get("cached_input"),
            pricing.get("cache_read"),
        ),
        "output_cost_per_token": (
            model_info.get("output_cost_per_token"),
            item.get("output_cost_per_token"),
            litellm_params.get("output_cost_per_token"),
            pricing.get("completion"),
            pricing.get("output"),
        ),
    }
    for output_key, values in cost_fields.items():
        for value in values:
            parsed = parse_optional_float(value)
            if parsed is not None:
                metadata[output_key] = parsed
                break

    return metadata


def _merge_model_metadata(
    target: Dict[str, Dict[str, Any]],
    model_id: str,
    metadata: Dict[str, Any],
) -> None:
    model_key = str(model_id or "").strip()
    if not model_key or not metadata:
        return
    existing = target.setdefault(model_key, {})
    for key, value in metadata.items():
        if value not in (None, "", [], {}):
            existing[key] = value


def _parse_model_payload(payload: Dict[str, Any], provider: str, endpoint: str) -> Tuple[List[str], Dict[str, Dict[str, Any]], Optional[str]]:
    """Normalize provider model payloads into model IDs plus optional metadata."""
    model_metadata: Dict[str, Dict[str, Any]] = {}
    if provider == "vertex":
        model_items: Any = payload.get("data")
        if not isinstance(model_items, list):
            model_items = payload.get("publisherModels")
        if not isinstance(model_items, list):
            model_items = payload.get("models")
        if isinstance(model_items, list):
            models: List[str] = []
            for item in model_items:
                if isinstance(item, str):
                    candidate = item.strip()
                    if candidate:
                        models.append(candidate)
                    continue
                if not isinstance(item, dict):
                    continue
                identifier = item.get("id")
                if not isinstance(identifier, str) or not identifier.strip():
                    identifier = item.get("name")
                if isinstance(identifier, str) and identifier.strip():
                    normalized = identifier.strip()
                    # Vertex publisher list returns values like
                    # "publishers/google/models/gemini-2.5-pro"; keep the short model id.
                    marker = "/models/"
                    lowered = normalized.lower()
                    marker_index = lowered.rfind(marker)
                    if marker_index >= 0:
                        normalized = normalized[marker_index + len(marker) :]
                    normalized = normalized.strip("/")
                    if normalized:
                        models.append(normalized)
                        _merge_model_metadata(
                            model_metadata,
                            normalized,
                            sanitize_provider_model_metadata(item),
                        )
            models = sorted(set(models))
            if not models:
                logging.warning("Provider %s returned an empty model list.", provider)
            else:
                logging.info("Fetched %d models for provider %s.", len(models), provider)
            return models, model_metadata, None

    items = payload.get("data")
    if not isinstance(items, list):
        items = payload.get("models")
    if isinstance(items, list):
        models: List[str] = []
        for item in items:
            if isinstance(item, str):
                models.append(item)
            elif isinstance(item, dict):
                identifier = item.get("id")
                if not isinstance(identifier, str) or not identifier.strip():
                    identifier = item.get("name")
                if isinstance(identifier, str):
                    normalized = identifier.strip()
                    models.append(normalized)
                    _merge_model_metadata(
                        model_metadata,
                        normalized,
                        sanitize_provider_model_metadata(item),
                    )
        models = sorted(set(models))
        if not models:
            logging.warning("Provider %s returned an empty model list.", provider)
        else:
            logging.info("Fetched %d models for provider %s.", len(models), provider)
        return models, model_metadata, None

    logging.error("Unexpected payload when fetching models for provider %s: %r", provider, payload)
    return [], {}, "Unexpected response schema"


def _parse_litellm_model_info_payload(payload: Dict[str, Any], endpoint: str) -> Tuple[Dict[str, Dict[str, Any]], Optional[str]]:
    """Parse LiteLLM /model/info style metadata payloads."""
    items = payload.get("data")
    if not isinstance(items, list):
        return {}, "Unexpected model metadata response schema"
    metadata_by_model: Dict[str, Dict[str, Any]] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        metadata = sanitize_provider_model_metadata(item)
        candidate_ids = [
            item.get("model_name"),
            first_present_mapping(item.get("litellm_params")).get("model"),
            first_present_mapping(item.get("model_info")).get("key"),
        ]
        for candidate in candidate_ids:
            if not isinstance(candidate, str) or not candidate.strip():
                continue
            model_id = candidate.strip()
            if "/" in model_id and model_id.startswith(("hosted_", "openai/", "anthropic/", "google/")):
                model_id = model_id.rsplit("/", 1)[-1]
            _merge_model_metadata(metadata_by_model, model_id, metadata)
    if not metadata_by_model:
        logging.warning("Provider metadata endpoint returned no usable model metadata: %s", endpoint)
    return metadata_by_model, None


def _provider_metadata_env_var_candidates(provider_slug: str, defaults: Dict[str, str]) -> List[str]:
    candidates: List[str] = []
    api_base_var = defaults.get("api_base_var", "")
    if api_base_var.endswith("_BASE_URL"):
        prefix = api_base_var[: -len("_BASE_URL")]
        for suffix in MODEL_METADATA_ENV_SUFFIXES:
            candidates.append(f"{prefix}_{suffix}")
    inferred_prefix = provider_slug_to_env_prefix(provider_slug)
    for suffix in MODEL_METADATA_ENV_SUFFIXES:
        candidates.append(f"{inferred_prefix}_{suffix}")
    return list(dict.fromkeys(candidates))


def resolve_provider_model_metadata_endpoint(
    provider_slug: str,
    api_base: Optional[str],
    defaults: Dict[str, str],
    env_map: Dict[str, str],
) -> Tuple[Optional[str], Optional[str]]:
    """Resolve an optional model metadata endpoint URL and the var/candidate that supplied it."""
    for env_var in _provider_metadata_env_var_candidates(provider_slug, defaults):
        configured = resolve_env_value(env_var, env_map)
        if configured and not is_placeholder_value(configured):
            return configured.strip(), env_var
    if provider_slug == "e-infra" and api_base:
        return f"{api_base.rstrip('/')}/model/info", "default:/model/info"
    return None, None


def select_model_metadata(
    model_metadata: Dict[str, Dict[str, Any]],
    requested_model: str,
    model_for_requests: str,
) -> Dict[str, Any]:
    """Return metadata for the requested model, accepting common alias keys."""
    candidates = [
        str(requested_model or "").strip(),
        str(model_for_requests or "").strip(),
    ]
    for candidate in list(candidates):
        if "/" in candidate:
            candidates.append(candidate.rsplit("/", 1)[-1])
        slug = sanitize_model_identifier(candidate)
        if slug and slug != candidate:
            candidates.append(slug)
    for candidate in candidates:
        if candidate and isinstance(model_metadata.get(candidate), dict):
            return copy.deepcopy(model_metadata[candidate])
    return {}


def fetch_run_model_metadata(
    provider_slug: str,
    requested_model: str,
    model_for_requests: str,
    api_base_url: Optional[str],
    api_key_var: Optional[str],
    api_base_var: Optional[str],
) -> Dict[str, Any]:
    """Best-effort metadata lookup for a run, without failing the benchmark."""
    if not provider_slug or not api_base_url or not api_key_var:
        return {}
    env_map = parse_env_file(".env")
    api_key = resolve_env_value(api_key_var, env_map)
    if is_placeholder_value(api_key):
        return {}
    defaults = {
        "api_key_var": api_key_var,
        "api_base_var": api_base_var or f"{provider_slug_to_env_prefix(provider_slug)}_BASE_URL",
    }
    endpoint, _source = resolve_provider_model_metadata_endpoint(provider_slug, api_base_url, defaults, env_map)
    model_metadata: Dict[str, Dict[str, Any]] = {}
    if endpoint:
        fetched_metadata, metadata_error = fetch_provider_model_metadata(provider_slug, api_key, endpoint)
        if metadata_error:
            logging.debug("Run model metadata lookup failed for %s via %s: %s", provider_slug, endpoint, metadata_error)
        model_metadata.update(fetched_metadata)

    if not model_metadata and provider_slug in {"requesty", "inception", "openrouter", "ufal"}:
        if provider_slug == "openrouter" and is_jev_model(requested_model):
            models, fetched_metadata, _error = fetch_provider_models(
                provider_slug, api_key, api_base_url, query=OPENROUTER_JEV_MODELS_QUERY
            )
        else:
            models, fetched_metadata, _error = fetch_provider_models(provider_slug, api_key, api_base_url)
        if models:
            model_metadata.update(fetched_metadata)
    return select_model_metadata(model_metadata, requested_model, model_for_requests)


def _extract_vertex_project_id(api_base: str) -> Optional[str]:
    """Extract Vertex project id from api base URL."""
    match = re.search(r"/projects/([^/]+)/", api_base)
    if not match:
        return None
    project_id = match.group(1).strip()
    return project_id or None


def _vertex_publisher_models_endpoint(api_base: str) -> str:
    """Build Vertex publisher models endpoint from current api base."""
    parsed = urllib.parse.urlparse(api_base)
    scheme = parsed.scheme or "https"
    netloc = parsed.netloc or "aiplatform.googleapis.com"
    return f"{scheme}://{netloc}/v1beta1/publishers/google/models"


def _fetch_vertex_publisher_models(
    api_base: str,
    auth_token: str,
) -> Tuple[List[str], Dict[str, Dict[str, Any]], Optional[str]]:
    """Fetch Vertex publisher models via the v1beta1 endpoint."""
    endpoint = _vertex_publisher_models_endpoint(api_base)
    project_id = _extract_vertex_project_id(api_base)
    headers = {
        "Authorization": f"Bearer {auth_token}",
        "Content-Type": "application/json",
    }
    if project_id:
        headers["x-goog-user-project"] = project_id

    models: List[str] = []
    model_metadata: Dict[str, Dict[str, Any]] = {}
    next_page_token: Optional[str] = None
    max_pages = 20
    pages_fetched = 0

    while pages_fetched < max_pages:
        page_endpoint = endpoint
        if next_page_token:
            separator = "&" if "?" in endpoint else "?"
            page_endpoint = f"{endpoint}{separator}pageToken={urllib.parse.quote(next_page_token)}"
        request = urllib.request.Request(page_endpoint, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace") if hasattr(exc, "read") else ""
            message = f"HTTP {exc.code} {exc.reason or ''} {detail}".strip()
            logging.error(
                "Failed Vertex publisher model listing at %s: %s",
                page_endpoint,
                message,
            )
            return [], {}, message
        except urllib.error.URLError as exc:
            message = str(exc)
            logging.error("Connection error for Vertex publisher model listing: %s", message)
            return [], {}, message
        except json.JSONDecodeError as exc:
            logging.error("Malformed JSON from Vertex publisher model listing (%s): %s", page_endpoint, exc)
            return [], {}, "Invalid JSON response"

        page_models, page_metadata, parse_error = _parse_model_payload(payload, "vertex", page_endpoint)
        if parse_error:
            return [], {}, parse_error
        models.extend(page_models)
        for model_id, metadata in page_metadata.items():
            _merge_model_metadata(model_metadata, model_id, metadata)

        token_value = payload.get("nextPageToken") if isinstance(payload, dict) else None
        if isinstance(token_value, str) and token_value.strip():
            next_page_token = token_value.strip()
            pages_fetched += 1
            continue
        break

    return sorted(set(models)), model_metadata, None


def _fetch_models_with_curl(
    endpoint: str,
    api_key: str,
    provider: str,
) -> Tuple[List[str], Dict[str, Dict[str, Any]], Optional[str]]:
    """Fallback to curl when Python lacks SSL support for HTTPS."""
    headers = [
        ("Authorization", f"Bearer {api_key}"),
        ("Content-Type", "application/json"),
    ]
    errors: List[str] = []
    for binary in ("curl", "curl.exe"):
        cmd = [binary, "-sS", "--fail", "--max-time", "60"]
        for name, value in headers:
            cmd.extend(["-H", f"{name}: {value}"])
        cmd.append(endpoint)
        try:
            # Capture bytes so Windows reader threads never use the local code page
            # to decode a UTF-8 API response (which can also lose stdout entirely).
            completed = subprocess.run(cmd, capture_output=True, check=True)
        except FileNotFoundError:
            errors.append(f"{binary} not found")
            continue
        except subprocess.CalledProcessError as exc:
            detail = exc.stderr or exc.stdout or str(exc)
            if isinstance(detail, bytes):
                detail = detail.decode("utf-8", errors="replace")
            detail = detail.strip()
            errors.append(f"{binary} exit {exc.returncode}: {detail}")
            continue

        try:
            payload = json.loads(completed.stdout.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            errors.append(f"{binary} invalid JSON: {exc}")
            continue

        return _parse_model_payload(payload, provider, endpoint)

    combined_error = "; ".join(errors) if errors else "curl unavailable"
    logging.error("Curl fallback failed for provider %s: %s", provider, combined_error)
    return [], {}, combined_error


def fetch_provider_models(
    provider: str,
    api_key: str,
    api_base: str,
    token_provider: Optional[AccessTokenProvider] = None,
    *,
    query: Optional[Dict[str, str]] = None,
) -> Tuple[List[str], Dict[str, Dict[str, Any]], Optional[str]]:
    """Fetch available models for a provider using raw HTTP."""
    endpoint = f"{api_base.rstrip('/')}/models"
    if query:
        endpoint = f"{endpoint}?{urllib.parse.urlencode(query)}"

    def maybe_fetch_vertex_fallback(auth_token: str) -> Optional[Tuple[List[str], Dict[str, Dict[str, Any]], Optional[str]]]:
        if provider != "vertex":
            return None
        logging.info(
            "Falling back to Vertex publisher model listing endpoint (v1beta1/publishers/google/models)."
        )
        return _fetch_vertex_publisher_models(api_base, auth_token)

    max_attempts = 2 if token_provider is not None else 1
    for attempt_index in range(max_attempts):
        auth_token = api_key
        if token_provider is not None:
            auth_token = token_provider.get_token(force_refresh=(attempt_index > 0))
        request = urllib.request.Request(
            endpoint,
            headers={
                "Authorization": f"Bearer {auth_token}",
                "Content-Type": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                payload = json.loads(response.read().decode("utf-8"))
            return _parse_model_payload(payload, provider, endpoint)
        except urllib.error.HTTPError as exc:
            if provider == "vertex" and exc.code == 404:
                fallback_result = maybe_fetch_vertex_fallback(auth_token)
                if fallback_result is not None:
                    return fallback_result
            if token_provider is not None and exc.code in {401, 403} and attempt_index == 0:
                logging.warning(
                    "Authentication failed while fetching models for provider %s; refreshing token and retrying once.",
                    provider,
                )
                continue
            detail = exc.read().decode("utf-8", errors="replace") if hasattr(exc, "read") else ""
            message = f"HTTP {exc.code} {exc.reason or ''} {detail}".strip()
            logging.error("Failed to fetch models for provider %s: %s", provider, message)
            if provider == "vertex" and exc.code == 403 and "quota project" in message.lower():
                logging.error(
                    "Vertex ADC requires a quota project. Run: gcloud auth application-default set-quota-project <PROJECT_ID>"
                )
            return [], {}, message
        except urllib.error.URLError as exc:
            message = str(exc)
            logging.error("Connection error while fetching models for provider %s: %s", provider, message)
            # If Python lacks SSL support, urllib cannot handle HTTPS. Fall back to curl if available.
            if "unknown url type: https" in message.lower():
                logging.warning(
                    "Python SSL support appears to be missing; trying curl fallback for provider %s.", provider
                )
                return _fetch_models_with_curl(endpoint, auth_token, provider)
            return [], {}, message
        except json.JSONDecodeError as exc:
            logging.error("Malformed JSON response from provider %s (%s): %s", provider, endpoint, exc)
            return [], {}, "Invalid JSON response"

    return [], {}, "Unable to fetch models after token refresh retries"


def fetch_provider_model_metadata(
    provider: str,
    api_key: str,
    metadata_endpoint: str,
    token_provider: Optional[AccessTokenProvider] = None,
) -> Tuple[Dict[str, Dict[str, Any]], Optional[str]]:
    """Fetch optional provider model metadata from a configured endpoint."""
    if not metadata_endpoint:
        return {}, None
    max_attempts = 2 if token_provider is not None else 1
    for attempt_index in range(max_attempts):
        auth_token = api_key
        if token_provider is not None:
            auth_token = token_provider.get_token(force_refresh=(attempt_index > 0))
        request = urllib.request.Request(
            metadata_endpoint,
            headers={
                "Authorization": f"Bearer {auth_token}",
                "Content-Type": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                content_type = response.headers.get("Content-Type", "")
                body = response.read().decode("utf-8", errors="replace")
            if "html" in content_type.lower() or body.lstrip().startswith("<"):
                return {}, "Metadata endpoint returned HTML instead of JSON"
            payload = json.loads(body)
            if not isinstance(payload, dict):
                return {}, "Unexpected model metadata response schema"
            if isinstance(payload.get("data"), list) and any(
                isinstance(item, dict) and ("model_info" in item or "litellm_params" in item)
                for item in payload.get("data", [])
            ):
                return _parse_litellm_model_info_payload(payload, metadata_endpoint)
            _, metadata, parse_error = _parse_model_payload(payload, provider, metadata_endpoint)
            return metadata, parse_error
        except urllib.error.HTTPError as exc:
            if token_provider is not None and exc.code in {401, 403} and attempt_index == 0:
                logging.warning(
                    "Authentication failed while fetching model metadata for provider %s; refreshing token and retrying once.",
                    provider,
                )
                continue
            detail = exc.read().decode("utf-8", errors="replace") if hasattr(exc, "read") else ""
            return {}, f"HTTP {exc.code} {exc.reason or ''} {detail}".strip()
        except urllib.error.URLError as exc:
            return {}, str(exc)
        except json.JSONDecodeError:
            return {}, "Invalid JSON response"
    return {}, "Unable to fetch model metadata after token refresh retries"


def _gemini_caching_base_url(api_base_url: Optional[str]) -> str:
    """Derive the Gemini REST caching API base URL from the OpenAI-compat base URL.

    Google AI Studio's OpenAI-compat endpoint is:
        https://generativelanguage.googleapis.com/v1beta/openai
    The caching REST API lives at the parent path:
        https://generativelanguage.googleapis.com/v1beta
    """
    fallback = "https://generativelanguage.googleapis.com/v1beta"
    if not api_base_url:
        return fallback
    trimmed = api_base_url.rstrip("/")
    if trimmed.lower().endswith("/openai"):
        return trimmed[: -len("/openai")]
    return trimmed


def _is_google_ai_studio_caching_target(api_base_url: Optional[str]) -> bool:
    """Return True when api_base_url points to Google AI Studio Gemini endpoints."""
    if not api_base_url:
        return False
    parsed = urllib.parse.urlsplit(api_base_url.rstrip("/"))
    host = (parsed.netloc or "").strip().lower()
    return host.endswith("generativelanguage.googleapis.com")


def _extract_vertex_project_location_prefix(api_base_url: Optional[str]) -> Optional[str]:
    """Extract Vertex project/location prefix from API base."""
    if not api_base_url:
        return None
    trimmed = api_base_url.rstrip("/")
    match = re.search(r"/v\d+(?:beta\d*)?/(projects/[^/]+/locations/[^/]+)", trimmed)
    if match:
        value = match.group(1).strip().strip("/")
        return value or None
    return None


def _is_vertex_gemini_caching_target(api_base_url: Optional[str]) -> bool:
    """Return True when api_base_url looks like a Vertex OpenAI endpoint."""
    if not api_base_url:
        return False
    trimmed = api_base_url.rstrip("/")
    lowered = trimmed.lower()
    if "/endpoints/openapi" in lowered and "/projects/" in lowered and "/locations/" in lowered:
        return True
    return False


def _vertex_gemini_caching_root_url(api_base_url: Optional[str]) -> str:
    """Convert Vertex OpenAI base URL into Vertex Gemini cache root URL."""
    if not api_base_url:
        raise RuntimeError("Vertex cache root URL requires an API base URL.")
    trimmed = api_base_url.rstrip("/")
    lowered = trimmed.lower()
    marker = "/endpoints/openapi"
    marker_index = lowered.rfind(marker)
    if marker_index >= 0:
        return trimmed[:marker_index]
    return trimmed


def _extract_vertex_quota_project(api_base_url: Optional[str]) -> Optional[str]:
    """Extract Vertex project id for x-goog-user-project header."""
    if not api_base_url:
        return None
    match = re.search(r"/projects/([^/]+)/", api_base_url.rstrip("/"))
    if not match:
        return None
    value = match.group(1).strip()
    return value or None


def _normalize_vertex_cache_model(api_base_url: Optional[str], model: str) -> str:
    """Normalize model name for Vertex cache API (expects full resource path)."""
    normalized_model = str(model or "").strip()
    if not normalized_model:
        return normalized_model
    if normalized_model.startswith("projects/"):
        return normalized_model

    prefix = _extract_vertex_project_location_prefix(api_base_url)
    if not prefix:
        return normalized_model

    if normalized_model.startswith("publishers/"):
        return f"{prefix}/{normalized_model}"
    if normalized_model.startswith("models/"):
        return f"{prefix}/publishers/google/{normalized_model}"
    return f"{prefix}/publishers/google/models/{normalized_model}"


def _normalize_google_cache_model(model: str) -> str:
    """Normalize model name for Google Gemini cache API (expects models/*)."""
    normalized_model = str(model or "").strip()
    if not normalized_model:
        return normalized_model
    if normalized_model.startswith(("models/", "tunedModels/")):
        return normalized_model
    if "/" in normalized_model:
        normalized_model = normalized_model.split("/")[-1].strip()
    if not normalized_model:
        return normalized_model
    return f"models/{normalized_model}"


def _safe_endpoint_for_error(endpoint: str) -> str:
    """Return endpoint URL without query params (to avoid leaking API keys)."""
    parsed = urllib.parse.urlsplit(str(endpoint))
    return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, parsed.path, "", ""))


def normalize_model_for_provider(provider: str, model: str) -> str:
    """Normalize provider-specific model aliases into API-accepted identifiers."""
    normalized = str(model or "").strip()
    if not normalized:
        return normalized
    provider_slug = (provider or "").strip().lower()
    if provider_slug == "e-infra" and is_einfra_d3_model(normalized):
        return EINFRA_D3_FLASH_MODEL
    if provider_slug != "vertex":
        return normalized

    # Vertex OpenAPI endpoint expects "<publisher>/<model>".
    if normalized.startswith("projects/"):
        match = re.search(r"/publishers/([^/]+)/models/([^/]+)$", normalized)
        if match:
            return f"{match.group(1)}/{match.group(2)}"
        return normalized
    if "/" not in normalized:
        return f"google/{normalized}"
    return normalized


def parse_run_metadata_from_metrics_path(metrics_output_path: str) -> Tuple[str, str, str]:
    """Infer task/provider/model hints from a metrics filename."""
    base_name = os.path.splitext(os.path.basename(str(metrics_output_path or "")))[0]
    base_without_suffix = re.sub(r"(?:__metrics|_metrics)$", "", base_name, flags=re.IGNORECASE)
    parsed = parse_run_basename(base_without_suffix) or {}
    task_name = str(parsed.get("task") or base_without_suffix).strip()
    provider = str(parsed.get("provider") or "").strip()
    model_requested = str(parsed.get("model") or "").strip()
    return task_name, provider, model_requested


def infer_output_csv_path_from_metrics_path(metrics_output_path: str) -> str:
    """Infer the corresponding output CSV artifact path from a metrics artifact path."""
    base_name = os.path.splitext(os.path.basename(str(metrics_output_path or "")))[0]
    output_base = re.sub(r"(?:__metrics|_metrics)$", "", base_name, flags=re.IGNORECASE)
    return os.path.join(DEFAULT_OUTPUT_DIR, f"{output_base}.csv")


def normalize_metrics_tags_value(raw_tags: Any) -> str:
    """Normalize metrics tags into a semicolon-delimited string."""
    if isinstance(raw_tags, list):
        cleaned = [str(item).strip() for item in raw_tags if str(item).strip()]
        return "; ".join(cleaned)
    if isinstance(raw_tags, str):
        return raw_tags.strip()
    return ""


def normalize_metrics_metadata_value(field_name: str, raw_value: Any) -> Optional[str]:
    """Normalize a single metrics metadata field for storage in run_config."""
    if field_name == "tags":
        normalized_tags = normalize_metrics_tags_value(raw_value)
        return normalized_tags or ""
    if raw_value is None:
        return None if field_name == "prompt_layout" else ""
    if isinstance(raw_value, str):
        cleaned = raw_value.strip()
    else:
        cleaned = str(raw_value).strip()
    if field_name == "prompt_layout":
        return cleaned or None
    return cleaned


def select_metrics_metadata_value(
    field_name: str,
    run_config_value: Any,
    legacy_top_level_value: Any,
) -> Optional[str]:
    """Choose the canonical metadata value when legacy top-level fields still exist."""
    normalized_run_config = normalize_metrics_metadata_value(field_name, run_config_value)
    normalized_legacy = normalize_metrics_metadata_value(field_name, legacy_top_level_value)

    if is_missing_resume_value(normalized_legacy):
        return normalized_run_config
    if is_missing_resume_value(normalized_run_config):
        return normalized_legacy
    if normalized_run_config == normalized_legacy:
        return normalized_run_config
    if len(str(normalized_run_config)) > len(str(normalized_legacy)):
        return normalized_run_config
    return normalized_legacy


def ensure_metrics_metadata_fields(metrics: Dict[str, Any], metrics_output_path: str) -> Dict[str, Any]:
    """Store editable metrics metadata in run_config and drop legacy top-level duplicates."""
    payload = dict(metrics)
    task_name_from_file, provider_from_file, model_from_file = parse_run_metadata_from_metrics_path(
        metrics_output_path
    )

    run_config_raw = payload.get("run_config")
    run_config = copy.deepcopy(run_config_raw) if isinstance(run_config_raw, dict) else {}

    source_input_csv = normalize_metrics_path_reference(payload.get("source_input_csv"), DEFAULT_INPUT_DIR)
    payload["source_input_csv"] = source_input_csv
    if source_input_csv and is_missing_resume_value(normalize_resume_value("input", run_config.get("input"))):
        run_config["input"] = [source_input_csv]
    else:
        normalized_inputs = [
            normalized_path
            for item in normalize_resume_value("input", run_config.get("input"))
            if (normalized_path := normalize_metrics_path_reference(item, DEFAULT_INPUT_DIR))
        ]
        if normalized_inputs:
            run_config["input"] = normalized_inputs

    source_output_csv = normalize_metrics_path_reference(payload.get("source_output_csv"), DEFAULT_OUTPUT_DIR)
    inferred_output_csv = normalize_metrics_path_reference(
        infer_output_csv_path_from_metrics_path(metrics_output_path),
        DEFAULT_OUTPUT_DIR,
    )
    if inferred_output_csv and os.path.exists(os.path.join(SCRIPT_DIR, inferred_output_csv)):
        normalized_output_target = os.path.normpath(os.path.join(SCRIPT_DIR, source_output_csv))
        if not source_output_csv or not os.path.exists(normalized_output_target):
            source_output_csv = inferred_output_csv
    payload["source_output_csv"] = source_output_csv

    source_labels_csv = normalize_metrics_path_reference(payload.get("source_labels_csv"), DEFAULT_INPUT_DIR)
    payload["source_labels_csv"] = source_labels_csv
    if source_labels_csv and is_missing_resume_value(run_config.get("labels")):
        run_config["labels"] = source_labels_csv
    else:
        normalized_labels = normalize_metrics_path_reference(run_config.get("labels"), DEFAULT_INPUT_DIR)
        if normalized_labels:
            run_config["labels"] = normalized_labels

    task_name_value = select_metrics_metadata_value(
        "task_name",
        run_config.get("task_name"),
        payload.get("task_name"),
    )
    if is_missing_resume_value(task_name_value):
        task_name_value = task_name_from_file
    run_config["task_name"] = task_name_value

    run_config["prompt_layout"] = select_metrics_metadata_value(
        "prompt_layout",
        run_config.get("prompt_layout"),
        payload.get("prompt_layout"),
    )
    run_config["task_description"] = (
        select_metrics_metadata_value(
            "task_description",
            run_config.get("task_description"),
            payload.get("task_description"),
        )
        or ""
    )
    run_config["tags"] = (
        select_metrics_metadata_value(
            "tags",
            run_config.get("tags"),
            payload.get("tags"),
        )
        or ""
    )
    payload["run_config"] = run_config
    for field_name in METRICS_RUN_CONFIG_METADATA_FIELDS:
        payload.pop(field_name, None)

    model_details_raw = payload.get("model_details")
    model_details = dict(model_details_raw) if isinstance(model_details_raw, dict) else {}

    provider_value = str(model_details.get("provider") or "").strip() or provider_from_file
    model_requested_value = str(model_details.get("model_requested") or "").strip() or model_from_file
    model_for_requests_value = str(model_details.get("model_for_requests") or "").strip()
    if not model_for_requests_value and model_requested_value:
        model_for_requests_value = normalize_model_for_provider(provider_value, model_requested_value)

    api_base_url_value = model_details.get("api_base_url")
    api_base_url = api_base_url_value.strip() if isinstance(api_base_url_value, str) else ""
    endpoint_value = model_details.get("chat_completions_endpoint")
    chat_completions_endpoint = endpoint_value.strip() if isinstance(endpoint_value, str) else ""
    decision_endpoint = system_one_endpoint(provider_value.lower(), model_requested_value, api_base_url)
    if decision_endpoint:
        model_details["decisions_endpoint"] = model_details.get("decisions_endpoint") or decision_endpoint
        chat_completions_endpoint = ""
    elif not chat_completions_endpoint and api_base_url:
        chat_completions_endpoint = f"{api_base_url.rstrip('/')}/chat/completions"

    model_details["provider"] = provider_value
    model_details["model_requested"] = model_requested_value
    model_details["model_for_requests"] = model_for_requests_value
    model_details["api_base_url"] = api_base_url
    model_details["chat_completions_endpoint"] = chat_completions_endpoint
    payload["model_details"] = model_details
    model = normalize_run_model_name(payload.get("model") or model_requested_value or model_for_requests_value)
    if model == "claude-haiku-5-5":
        payload["model"] = model
    return payload


def build_run_model_details(
    provider: str,
    requested_model: str,
    api_base_url: Optional[str],
    api_key_var: Optional[str],
    api_base_var: Optional[str],
    gemini_cached_content: Optional[str],
) -> Dict[str, Any]:
    """Build run-level model metadata stored in log and metrics outputs."""
    provider_slug = (provider or "").strip().lower()
    normalized_request_model = normalize_model_for_provider(provider_slug, requested_model)
    details: Dict[str, Any] = {
        "provider": provider_slug,
        "model_requested": str(requested_model or "").strip(),
        "model_for_requests": normalized_request_model,
        "api_base_url": api_base_url or "",
    }
    if provider_slug in SUBSCRIPTION_PROVIDERS:
        details["transport"] = "codex-app-server" if provider_slug == CODEX_PROVIDER else provider_slug
        details["authentication"] = "subscription"
        return details
    decision_endpoint = system_one_endpoint(provider_slug, requested_model, api_base_url)
    if decision_endpoint:
        details["decisions_endpoint"] = decision_endpoint
    else:
        details["chat_completions_endpoint"] = (
            f"{api_base_url.rstrip('/')}/chat/completions" if api_base_url else ""
        )
    if provider_slug == "vertex":
        details["vertex_cache_model"] = _normalize_vertex_cache_model(
            api_base_url, requested_model
        )
    if gemini_cached_content:
        details["gemini_cached_content"] = str(gemini_cached_content).strip()
    model_metadata = fetch_run_model_metadata(
        provider_slug=provider_slug,
        requested_model=requested_model,
        model_for_requests=normalized_request_model,
        api_base_url=api_base_url,
        api_key_var=api_key_var,
        api_base_var=api_base_var,
    )
    if model_metadata:
        details["model_metadata"] = model_metadata
        for key in (
            "model_source",
            "quantization",
            "context_size",
            "max_output_tokens",
            "input_cost_per_token",
            "cached_input_cost_per_token",
            "output_cost_per_token",
        ):
            if key in model_metadata:
                details[key] = copy.deepcopy(model_metadata[key])
    return details


def sanitize_model_details_for_metrics(model_details: Dict[str, Any]) -> Dict[str, Any]:
    """Drop config-only fields that should not be persisted in metrics artifacts."""
    sanitized = dict(model_details)
    sanitized.pop("api_key_var", None)
    sanitized.pop("api_base_var", None)
    return sanitized


def build_prompt_log_run_metadata_record(
    model_details: Dict[str, Any],
    run_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build a run-metadata record written to the prompt log."""
    record = {
        "record_type": "run_metadata",
        "timestamp": utc_timestamp(),
        "model_details": model_details,
    }
    if run_config:
        record["run_config"] = copy.deepcopy(run_config)
    return record


def build_run_command_record(
    command_text: Optional[str],
    command_argv: Optional[List[str]],
    resume_mode: bool,
    reason: str,
) -> Dict[str, Any]:
    """Build a run-command record written to the prompt log."""
    return {
        "record_type": "run_command",
        "timestamp": utc_timestamp(),
        "resume_mode": bool(resume_mode),
        "reason": reason,
        "command": str(command_text or "").strip(),
        "argv": [str(token) for token in (command_argv or [])],
    }


def normalize_prompt_log_detail(value: Optional[str]) -> str:
    """Normalize prompt-log detail mode."""
    normalized = str(value or DEFAULT_PROMPT_LOG_DETAIL).strip().lower()
    if normalized not in {PROMPT_LOG_DETAIL_FULL, PROMPT_LOG_DETAIL_COMPACT}:
        return DEFAULT_PROMPT_LOG_DETAIL
    return normalized


class PromptLogWriter:
    """Append-only NDJSON writer for prompt logs with batched flushing."""

    def __init__(
        self,
        path: str,
        flush_rows: int = DEFAULT_FLUSH_ROWS,
        flush_seconds: float = DEFAULT_FLUSH_SECONDS,
    ) -> None:
        self.path = resolve_user_path(path)
        self.flush_rows = max(1, int(flush_rows))
        self.flush_seconds = max(0.0, float(flush_seconds))
        self._rows_since_flush = 0
        self._last_flush_at = time.perf_counter()
        self._handle = open(self.path, "a", encoding="utf-8", newline="\n")

    def write_record(self, record: Dict[str, Any]) -> None:
        line = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
        self._handle.write(line + "\n")
        self._rows_since_flush += 1

    def flush_if_needed(self, force: bool = False) -> bool:
        now = time.perf_counter()
        should_flush = force or self._rows_since_flush >= self.flush_rows
        if not should_flush and self.flush_seconds > 0:
            should_flush = (now - self._last_flush_at) >= self.flush_seconds
        if not should_flush:
            return False
        self._handle.flush()
        self._rows_since_flush = 0
        self._last_flush_at = now
        return True

    def close(self) -> None:
        self.flush_if_needed(force=True)
        self._handle.close()


def _summarize_validator_result(validator_result: Any) -> Optional[Dict[str, Any]]:
    """Produce a compact validator summary for prompt-log compact mode."""
    if not isinstance(validator_result, dict):
        return None
    summary: Dict[str, Any] = {
        "action": str(validator_result.get("action", "")).strip(),
        "reason": str(validator_result.get("reason", "")).strip(),
    }
    normalized = validator_result.get("normalized")
    if isinstance(normalized, dict):
        normalized_label = str(normalized.get("label", "")).strip()
        if normalized_label:
            summary["normalized_label"] = normalized_label
    retry_payload = validator_result.get("retry")
    if isinstance(retry_payload, dict):
        allowed_labels = retry_payload.get("allowed_labels")
        if isinstance(allowed_labels, list):
            summary["retry_allowed_labels_count"] = len(allowed_labels)
        retry_instruction = str(retry_payload.get("instruction", "")).strip()
        if retry_instruction:
            summary["retry_instruction_preview"] = retry_instruction[:200]
        retry_message = str(retry_payload.get("message", "")).strip()
        if retry_message:
            summary["retry_message_preview"] = retry_message[:200]
    return summary


def compact_prompt_attempt_log(attempt: Dict[str, Any]) -> Dict[str, Any]:
    """Return a compact attempt-log payload without heavy prompt/response text."""
    compact: Dict[str, Any] = {}
    for key in (
        "attempt",
        "timestamp",
        "duration_seconds",
        "status",
        "error",
        "error_type",
        "error_category",
        "prompt_padding",
        "prompt_estimate",
        "request_controls",
        "confidence_source",
        "span_verification",
        "parsed_payload",
        "validation_error",
    ):
        if key in attempt:
            compact[key] = attempt.get(key)

    response_payload = attempt.get("response")
    if isinstance(response_payload, dict):
        compact_response = dict(response_payload)
        compact_response.pop("text", None)
        compact["response"] = compact_response

    validator_result = _summarize_validator_result(attempt.get("validator_result"))
    if validator_result is not None:
        compact["validator_result"] = validator_result

    return compact


def prepare_attempt_logs_for_storage(
    attempt_logs: List[Dict[str, Any]],
    prompt_log_detail: str,
) -> List[Dict[str, Any]]:
    """Prepare attempt logs for persistence according to selected detail level."""
    detail = normalize_prompt_log_detail(prompt_log_detail)
    if detail == PROMPT_LOG_DETAIL_FULL:
        return attempt_logs
    return [compact_prompt_attempt_log(attempt) for attempt in attempt_logs if isinstance(attempt, dict)]


def _build_gemini_cache_resource_endpoint_and_headers(
    api_key: str,
    api_base_url: Optional[str],
    cache_name: str,
) -> Tuple[str, Dict[str, str]]:
    """Resolve absolute cache-resource endpoint and auth headers."""
    name_path = cache_name.lstrip("/")
    headers: Dict[str, str] = {}

    if _is_vertex_gemini_caching_target(api_base_url):
        base = _vertex_gemini_caching_root_url(api_base_url)
        if name_path.startswith("projects/"):
            # Build absolute resource URL using the same host/version as base.
            root_match = re.match(r"^(https?://[^/]+)/(v\d+(?:beta\d*)?)/", base.rstrip("/"))
            if root_match:
                endpoint = f"{root_match.group(1)}/{root_match.group(2)}/{name_path}"
            else:
                endpoint = f"{base}/{name_path}"
        else:
            endpoint = f"{base}/{name_path}"
        headers["Authorization"] = f"Bearer {api_key}"
        quota_project = _extract_vertex_quota_project(api_base_url)
        if quota_project:
            headers["x-goog-user-project"] = quota_project
        return endpoint, headers

    base = _gemini_caching_base_url(api_base_url)
    endpoint = f"{base}/{name_path}?key={api_key}"
    return endpoint, headers


def _resolve_gemini_cache_http_timeout_seconds(
    request_timeout_seconds: Optional[float],
) -> float:
    """Normalize timeout used for Gemini cache control REST calls."""
    if request_timeout_seconds is None:
        return GEMINI_CACHE_HTTP_FALLBACK_TIMEOUT_SECONDS
    try:
        parsed = float(request_timeout_seconds)
    except (TypeError, ValueError):
        return GEMINI_CACHE_HTTP_FALLBACK_TIMEOUT_SECONDS
    if not math.isfinite(parsed) or parsed <= 0:
        return GEMINI_CACHE_HTTP_FALLBACK_TIMEOUT_SECONDS
    return parsed


def create_gemini_cached_content(
    api_key: str,
    api_base_url: Optional[str],
    model: str,
    system_prompt: str,
    ttl_seconds: int,
    request_timeout_seconds: Optional[float] = None,
    max_attempts: int = GEMINI_CACHE_CREATE_MAX_ATTEMPTS,
) -> str:
    """Create a Gemini CachedContent resource from a system prompt.

    Uses the Gemini REST API directly (no additional SDK required).
    Returns the resource name, e.g. ``cachedContents/abc123``.
    Raises ``RuntimeError`` on API errors.
    """
    headers: Dict[str, str] = {"Content-Type": "application/json"}
    model_for_request = model
    if _is_vertex_gemini_caching_target(api_base_url):
        base = _vertex_gemini_caching_root_url(api_base_url)
        endpoint = f"{base}/cachedContents"
        headers["Authorization"] = f"Bearer {api_key}"
        quota_project = _extract_vertex_quota_project(api_base_url)
        if quota_project:
            headers["x-goog-user-project"] = quota_project
        model_for_request = _normalize_vertex_cache_model(api_base_url, model)
    else:
        base = _gemini_caching_base_url(api_base_url)
        endpoint = f"{base}/cachedContents?key={api_key}"
        model_for_request = _normalize_google_cache_model(model)
    body = json.dumps(
        {
            "model": model_for_request,
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "ttl": f"{ttl_seconds}s",
        },
        ensure_ascii=False,
    ).encode("utf-8")
    request = urllib.request.Request(
        endpoint,
        data=body,
        headers=headers,
        method="POST",
    )
    request_timeout = _resolve_gemini_cache_http_timeout_seconds(request_timeout_seconds)
    attempts_total = max(1, int(max_attempts))

    for attempt_index in range(1, attempts_total + 1):
        try:
            with urllib.request.urlopen(request, timeout=request_timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
            name = payload.get("name")
            if not name:
                raise RuntimeError(
                    f"Gemini CachedContent creation response did not include a name: {payload}"
                )
            return str(name)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace") if hasattr(exc, "read") else ""
            safe_endpoint = _safe_endpoint_for_error(endpoint)
            hint = ""
            if (
                exc.code == 404
                and not _is_vertex_gemini_caching_target(api_base_url)
                and not _is_google_ai_studio_caching_target(api_base_url)
            ):
                hint = (
                    " The configured API base does not look like a direct Google/Vertex "
                    "Gemini endpoint that supports CachedContent creation."
                )
            runtime_error = RuntimeError(
                (
                    "Gemini CachedContent creation failed at "
                    f"{safe_endpoint}: HTTP {exc.code} {exc.reason or ''} {detail}{hint}"
                ).strip()
            )
            retryable_http = exc.code in {408, 429} or 500 <= int(exc.code) <= 599
            if retryable_http and attempt_index < attempts_total:
                sleep_seconds = min(
                    GEMINI_CACHE_CREATE_RETRY_MAX_DELAY_SECONDS,
                    GEMINI_CACHE_CREATE_RETRY_BASE_DELAY_SECONDS * (2 ** (attempt_index - 1)),
                )
                logging.warning(
                    "Gemini CachedContent creation attempt %d/%d hit HTTP %d; retrying in %.1fs.",
                    attempt_index,
                    attempts_total,
                    exc.code,
                    sleep_seconds,
                )
                time.sleep(sleep_seconds)
                continue
            raise runtime_error from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            runtime_error = RuntimeError(
                "Gemini CachedContent creation failed "
                f"(attempt {attempt_index}/{attempts_total}, timeout={request_timeout:.1f}s): {exc}"
            )
            retryable_transport = is_request_timeout_error(exc) or is_retryable_provider_server_error(exc)
            if retryable_transport and attempt_index < attempts_total:
                sleep_seconds = min(
                    GEMINI_CACHE_CREATE_RETRY_MAX_DELAY_SECONDS,
                    GEMINI_CACHE_CREATE_RETRY_BASE_DELAY_SECONDS * (2 ** (attempt_index - 1)),
                )
                logging.warning(
                    "Gemini CachedContent creation attempt %d/%d failed due to transport timeout/server issue; retrying in %.1fs.",
                    attempt_index,
                    attempts_total,
                    sleep_seconds,
                )
                time.sleep(sleep_seconds)
                continue
            raise runtime_error from exc

    raise RuntimeError("Gemini CachedContent creation failed after all retry attempts.")


def update_gemini_cached_content_ttl(
    api_key: str,
    api_base_url: Optional[str],
    cache_name: str,
    ttl_seconds: int,
    request_timeout_seconds: Optional[float] = None,
) -> bool:
    """Update TTL for an existing Gemini CachedContent resource."""
    normalized_ttl = int(ttl_seconds)
    if normalized_ttl <= 0:
        raise RuntimeError(f"Gemini CachedContent TTL must be > 0, got {ttl_seconds}.")
    request_timeout = _resolve_gemini_cache_http_timeout_seconds(request_timeout_seconds)

    endpoint, headers = _build_gemini_cache_resource_endpoint_and_headers(
        api_key, api_base_url, cache_name
    )
    separator = "&" if "?" in endpoint else "?"
    endpoint_with_mask = f"{endpoint}{separator}updateMask=ttl"

    patch_headers = dict(headers)
    patch_headers["Content-Type"] = "application/json"
    payload_variants = (
        {"ttl": f"{normalized_ttl}s"},
        {"ttl": {"seconds": str(normalized_ttl), "nanos": 0}},
    )
    last_error: Optional[Exception] = None

    for payload in payload_variants:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            endpoint_with_mask,
            data=body,
            headers=patch_headers,
            method="PATCH",
        )
        try:
            with urllib.request.urlopen(request, timeout=request_timeout):
                pass
            return True
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace") if hasattr(exc, "read") else ""
            last_error = RuntimeError(
                "Gemini CachedContent TTL update failed: "
                f"HTTP {exc.code} {exc.reason or ''} {detail}".strip()
            )
            if exc.code in {400, 422}:
                continue
            raise last_error from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Gemini CachedContent TTL update failed: {exc}") from exc

    if last_error is not None:
        raise last_error
    return False


def delete_gemini_cached_content(
    api_key: str,
    api_base_url: Optional[str],
    cache_name: str,
    request_timeout_seconds: Optional[float] = None,
) -> bool:
    """Delete a Gemini CachedContent resource by name.

    ``cache_name`` should be the resource name returned by
    :func:`create_gemini_cached_content`, e.g. ``cachedContents/abc123``.
    Returns ``True`` on success, ``False`` on failure (logs a warning).
    """
    endpoint, headers = _build_gemini_cache_resource_endpoint_and_headers(
        api_key, api_base_url, cache_name
    )
    request = urllib.request.Request(endpoint, headers=headers, method="DELETE")
    request_timeout = _resolve_gemini_cache_http_timeout_seconds(request_timeout_seconds)
    try:
        with urllib.request.urlopen(request, timeout=request_timeout):
            pass
        return True
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace") if hasattr(exc, "read") else ""
        logging.warning(
            "Failed to delete Gemini cache %s: HTTP %s %s %s",
            cache_name,
            exc.code,
            exc.reason or "",
            detail,
        )
        return False
    except urllib.error.URLError as exc:
        logging.warning("Failed to delete Gemini cache %s: %s", cache_name, exc)
        return False


def write_model_catalog_js(catalog: Dict[str, Dict[str, Any]], output_path: str) -> None:
    """Write the catalog as a small JS module consumable by the GUI."""
    ensure_directory(output_path)
    content = (
        "// Auto-generated by benchmark_agent.py --update-models\n"
        "window.MODEL_CATALOG = "
        + json.dumps(catalog, indent=2, ensure_ascii=False)
        + ";\n"
    )
    with open(output_path, "w", encoding="utf-8") as handle:
        handle.write(content)
    logging.info("Wrote model catalog to %s", output_path)


def load_model_catalog_js(path: str) -> Dict[str, Dict[str, Any]]:
    """Load a config_models.js catalog if it exists."""
    if not path or not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as handle:
        text = handle.read()
    match = re.search(r"window\.MODEL_CATALOG\s*=\s*(\{.*\})\s*;\s*$", text, re.DOTALL)
    if not match:
        raise ValueError(f"Could not extract MODEL_CATALOG from {path}")
    payload = json.loads(match.group(1))
    return payload if isinstance(payload, dict) else {}


def update_model_catalog(
    providers: Optional[List[str]],
    output_path: str,
) -> int:
    """Generate model suggestions for API and subscription providers."""
    selected = list(dict.fromkeys(provider.strip().lower() for provider in providers or []))
    subscription_requested = SUBSCRIPTION_PROVIDERS.keys() & selected
    env_map = {} if selected and len(subscription_requested) == len(selected) else parse_env_file(".env")
    available_provider_defaults = discover_provider_defaults(env_map)
    if not providers:
        for provider_slug, defaults in sorted(available_provider_defaults.items()):
            api_base = normalize_api_base(provider_slug, resolve_env_value(defaults["api_base_var"], env_map))
            if not api_base:
                if provider_slug != "vertex":
                    continue
            if provider_slug == "vertex":
                vertex_models_api_base = normalize_api_base(
                    "vertex", resolve_env_value("VERTEX_MODELS_BASE_URL", env_map)
                )
                if not api_base and not vertex_models_api_base:
                    continue
                selected.append(provider_slug)
                continue
            api_key = resolve_env_value(defaults["api_key_var"], env_map)
            if is_placeholder_value(api_key):
                continue
            selected.append(provider_slug)
        selected.extend(SUBSCRIPTION_PROVIDERS)

    logging.info("Updating model catalog for providers: %s", ", ".join(selected))
    try:
        existing_catalog = load_model_catalog_js(output_path)
    except (ValueError, OSError) as exc:
        logging.warning("Could not load existing model catalog %s: %s", output_path, exc)
        existing_catalog = {}
    if providers:
        catalog = existing_catalog
    else:
        catalog = {slug: existing_catalog[slug] for slug in SUBSCRIPTION_PROVIDERS if slug in existing_catalog}
    errors = 0
    subscription_failed = False
    updated_any = False
    subscription_catalog_fetchers = {
        CLAUDE_CODE_PROVIDER: fetch_claude_code_model_catalog,
        CODEX_PROVIDER: fetch_codex_model_catalog,
        ANTIGRAVITY_PROVIDER: fetch_antigravity_model_catalog,
    }

    for provider_slug in selected:
        if provider_slug in SUBSCRIPTION_PROVIDERS:
            provider_name = SUBSCRIPTION_PROVIDERS[provider_slug]
            try:
                subscription_catalog = subscription_catalog_fetchers[provider_slug]()
            except SUBSCRIPTION_SETUP_ERRORS as exc:
                if provider_slug in subscription_requested:
                    logging.error("Unable to refresh %s models. %s", provider_name, exc)
                    subscription_failed = True
                    errors += 1
                else:
                    logging.warning("Unable to refresh %s models. %s", provider_name, exc)
                continue
            subscription_catalog["timestamp"] = utc_timestamp()
            catalog[provider_slug] = subscription_catalog
            updated_any = True
            source = {
                "public_docs": "Anthropic's public catalog",
                "codex_local_catalog": "the local Codex catalog",
                "antigravity_public_docs": "Google's public Antigravity documentation",
            }.get(subscription_catalog["source"], f"the signed-in {provider_name} picker")
            logging.info("Loaded %d %s model IDs from %s.", len(subscription_catalog["models"]), provider_name, source)
            continue
        defaults = available_provider_defaults.get(provider_slug)
        if not defaults:
            defaults = infer_provider_defaults(provider_slug)
            logging.info(
                "Provider %s not in known/discovered defaults; trying inferred env vars %s and %s.",
                provider_slug,
                defaults["api_key_var"],
                defaults["api_base_var"],
            )
        api_key_var = defaults["api_key_var"]
        api_base_var = defaults["api_base_var"]
        api_base = normalize_api_base(provider_slug, resolve_env_value(api_base_var, env_map))
        models_api_base = api_base
        models_api_base_var = api_base_var
        if provider_slug == "vertex":
            vertex_models_api_base = normalize_api_base(
                "vertex", resolve_env_value("VERTEX_MODELS_BASE_URL", env_map)
            )
            if vertex_models_api_base:
                models_api_base = vertex_models_api_base
                models_api_base_var = "VERTEX_MODELS_BASE_URL"
                if api_base and api_base != models_api_base:
                    logging.info(
                        "Using Vertex models base URL from %s for catalog retrieval: %s "
                        "(runtime base in %s remains %s).",
                        models_api_base_var,
                        models_api_base,
                        api_base_var,
                        api_base,
                    )
        if not models_api_base:
            logging.warning(
                "Skipping provider %s; missing API base URL in %s (.env first, env fallback).",
                provider_slug,
                models_api_base_var,
            )
            continue
        token_provider: Optional[AccessTokenProvider] = None
        api_key = resolve_env_value(api_key_var, env_map)
        if provider_slug == "vertex":
            bootstrap_token = resolve_vertex_bootstrap_token(api_key_var, env_map)
            token_provider = build_vertex_access_token_provider(env_map, bootstrap_token)
            try:
                api_key = token_provider.get_token(force_refresh=True)
            except RuntimeError as exc:
                if is_placeholder_value(bootstrap_token):
                    logging.warning(
                        "Skipping provider %s; unable to obtain Vertex access token: %s",
                        provider_slug,
                        exc,
                    )
                    continue
                api_key = bootstrap_token
                logging.warning(
                    "Provider %s will use static bootstrap token because refresh failed: %s",
                    provider_slug,
                    exc,
                )
        if is_placeholder_value(api_key):
            logging.warning("Skipping provider %s; missing API key in %s (.env first, env fallback).", provider_slug, api_key_var)
            continue
        models, model_metadata, error = fetch_provider_models(
            provider_slug, api_key, models_api_base, token_provider=token_provider
        )
        if provider_slug == "openrouter" and not error:
            jev_models, jev_metadata, _jev_error = fetch_provider_models(
                provider_slug, api_key, models_api_base, query=OPENROUTER_JEV_MODELS_QUERY
            )
            for model_id in jev_models:
                if is_jev_model(model_id):
                    if model_id not in models:
                        models.append(model_id)
                    _merge_model_metadata(model_metadata, model_id, jev_metadata.get(model_id, {}))
            models.sort()
        metadata_endpoint, metadata_endpoint_source = resolve_provider_model_metadata_endpoint(
            provider_slug,
            models_api_base,
            defaults,
            env_map,
        )
        metadata_error = None
        if metadata_endpoint:
            fetched_metadata, metadata_error = fetch_provider_model_metadata(
                provider_slug,
                api_key,
                metadata_endpoint,
                token_provider=token_provider,
            )
            for model_id, metadata in fetched_metadata.items():
                _merge_model_metadata(model_metadata, model_id, metadata)
            if metadata_error:
                logging.info(
                    "No additional model metadata for provider %s from %s: %s",
                    provider_slug,
                    metadata_endpoint,
                    metadata_error,
                )

        provider_catalog: Dict[str, Any] = {
            "models": models,
            "api_base": api_base or models_api_base,
            "models_api_base": models_api_base,
            "api_key_var": api_key_var,
            "api_base_var": api_base_var,
            "models_api_base_var": models_api_base_var,
            "error": error,
            "timestamp": utc_timestamp(),
        }
        if model_metadata:
            provider_catalog["model_metadata"] = model_metadata
        if metadata_endpoint:
            provider_catalog["model_metadata_endpoint"] = metadata_endpoint
            provider_catalog["model_metadata_endpoint_source"] = metadata_endpoint_source
            provider_catalog["model_metadata_error"] = metadata_error
        catalog[provider_slug] = provider_catalog
        updated_any = True
        if error or not models:
            errors += 1

    if not catalog or not updated_any:
        logging.error("No providers were updated; aborting catalog write.")
        return 1

    write_model_catalog_js(catalog, output_path)
    http_providers = [provider_slug for provider_slug in selected if provider_slug not in SUBSCRIPTION_PROVIDERS]
    if http_providers:
        prices_path = os.path.join(os.path.dirname(output_path) or ".", "config_prices.js")
        try:
            from scripts.pricing.pricing_catalog import sync_missing_price_entries

            _, added_price_models = sync_missing_price_entries(
                output_path,
                prices_path,
                providers=http_providers,
            )
            if added_price_models:
                logging.warning(
                    "Added %d new placeholder pricing entr%s to %s. Fill in the prices manually.",
                    len(added_price_models),
                    "y" if len(added_price_models) == 1 else "ies",
                    prices_path,
                )
                for provider_slug, model_id in added_price_models[:20]:
                    logging.warning("Manual pricing needed: %s / %s", provider_slug, model_id)
                if len(added_price_models) > 20:
                    logging.warning("... and %d more model(s).", len(added_price_models) - 20)
        except Exception as exc:  # noqa: BLE001
            logging.warning("Could not sync config_prices.js after model update: %s", exc)
    if errors:
        logging.warning(
            "Model catalog generated with %d provider(s) reporting errors. See log for details.",
            errors,
        )
    return int(subscription_failed)



EXAMPLE_CSV_COLUMNS = ("ID", "node")
PREDICTION_CSV_COLUMNS = ("ID", "prediction")


class InputCSVError(ValueError):
    """A missing, unreadable, or invalid CSV file."""


@contextmanager
def open_input_csv(path: str) -> Iterator[TextIO]:
    """Read a CSV and explain file and parsing errors to the user."""
    description = f'CSV file "{path}"'
    if os.path.isdir(path):
        raise InputCSVError(f'"{path}" is a folder. Specify a CSV file.')
    try:
        with open(path, "r", encoding="utf-8-sig", newline="") as handle:
            yield handle
    except (FileNotFoundError, NotADirectoryError) as exc:
        raise InputCSVError(
            f"{description} was not found. Check the filename or supply the full path."
        ) from exc
    except UnicodeDecodeError as exc:
        raise InputCSVError(f"{description} must use UTF-8 encoding. Save it as a UTF-8 CSV.") from exc
    except csv.Error as exc:
        raise InputCSVError(
            f"{description} contains malformed CSV data ({exc}). Check the quotes and semicolon separators."
        ) from exc
    except OSError as exc:
        raise InputCSVError(f"Unable to read {description} ({exc.strerror or exc}).") from exc


def require_csv_columns(
    fieldnames: Iterable[str], path: str, required_columns: Tuple[str, ...]
) -> List[str]:
    columns = [name for name in fieldnames if name]
    required = " and ".join(required_columns)
    if not columns:
        raise InputCSVError(f'CSV file "{path}" has no header. Start with a header containing {required}.')

    column_keys = {normalize_column_name(column) for column in columns}
    missing = [column for column in required_columns if normalize_column_name(column) not in column_keys]
    if missing:
        raise InputCSVError(
            f'Missing required columns in "{path}" ({", ".join(missing)}). '
            f"Use a semicolon-delimited CSV with {required} in the header."
        )
    return columns


def validate_input_csv(path: str, *, metrics_only: bool) -> None:
    """Check the format before setup, without keeping the dataset in memory."""
    required_columns = PREDICTION_CSV_COLUMNS if metrics_only else EXAMPLE_CSV_COLUMNS
    with open_input_csv(path) as handle:
        reader = csv.DictReader(handle, delimiter=";", strict=True)
        fieldnames = require_csv_columns(reader.fieldnames or [], path, required_columns)
        column_lookup = build_case_insensitive_column_lookup(fieldnames, path)
        id_column = resolve_column_name(column_lookup, "ID")
        rows_with_ids = sum(1 for row in reader if row_text_value(row, id_column))
    if rows_with_ids == 0 and not metrics_only:
        raise InputCSVError(f'Input CSV "{path}" has no data rows with an ID. Add at least one example with an ID.')


def read_examples(path: str) -> Tuple[List[Example], List[str]]:
    """Read a semicolon-delimited CSV file into Example records."""
    examples: List[Example] = []
    extra_field_order: List[str] = []
    with open_input_csv(path) as handle:
        reader = csv.DictReader(handle, delimiter=";", strict=True)
        fieldnames = require_csv_columns(reader.fieldnames or [], path, EXAMPLE_CSV_COLUMNS)
        column_lookup = build_case_insensitive_column_lookup(fieldnames, path)

        allowed_fields = {"ID", "leftContext", "node", "rightContext", "truth", "info"}
        allowed_field_keys = {normalize_column_name(name) for name in allowed_fields}
        extra_field_order = [
            name for name in fieldnames if normalize_column_name(name) not in allowed_field_keys
        ]

        id_column = resolve_column_name(column_lookup, "ID")
        left_context_column = resolve_column_name(column_lookup, "leftContext")
        node_column = resolve_column_name(column_lookup, "node")
        right_context_column = resolve_column_name(column_lookup, "rightContext")
        truth_column = resolve_column_name(column_lookup, "truth")
        info_column = resolve_column_name(column_lookup, "info")

        for row in reader:
            extras: Dict[str, str] = {}
            for key, value in row.items():
                if normalize_column_name(key) not in allowed_field_keys:
                    if key is None:
                        continue
                    value_str = "" if value is None else str(value).strip()
                    extras[key] = value_str

            info_text = row_text_value(row, info_column)
            truth_text = row_text_value(row, truth_column)

            example = Example(
                example_id=row_text_value(row, id_column),
                left_context=row_text_value(row, left_context_column),
                node=row_text_value(row, node_column),
                right_context=row_text_value(row, right_context_column),
                info=info_text,
                truth=truth_text or None,
                extras=extras,
            )
            if not example.example_id:
                logging.warning("Skipping row with an empty ID in %s (line %d).", path, reader.line_num)
                continue
            examples.append(example)
    if not examples:
        raise InputCSVError(f'Input CSV "{path}" has no examples with an ID. Add an ID to at least one row.')
    return examples, extra_field_order


def detect_prompt_log_format(path: str) -> str:
    """Detect on-disk prompt-log format."""
    if not os.path.exists(path):
        return "missing"
    try:
        with open(path, "r", encoding="utf-8") as handle:
            while True:
                chunk = handle.read(1)
                if chunk == "":
                    return "empty"
                if chunk.isspace():
                    continue
                if chunk == "[":
                    return "json_array"
                if chunk == "{":
                    return "ndjson"
                return "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def _load_legacy_prompt_log_records_best_effort(path: str) -> Tuple[List[Dict[str, Any]], bool]:
    """Best-effort parser for interrupted legacy JSON-array prompt logs.

    Returns (records, truncated) where truncated=True means malformed tail data
    was encountered and ignored.
    """
    with open(path, "r", encoding="utf-8") as handle:
        content = handle.read()

    if not content.strip():
        return [], False

    length = len(content)
    index = 0
    while index < length and content[index].isspace():
        index += 1
    if index >= length or content[index] != "[":
        raise ValueError(f"Legacy prompt log {path} does not start with '['.")
    index += 1

    decoder = json.JSONDecoder()
    records: List[Dict[str, Any]] = []
    truncated = False

    while index < length:
        while index < length and content[index].isspace():
            index += 1
        if index >= length:
            truncated = True
            break
        if content[index] == "]":
            index += 1
            break
        if content[index] == ",":
            index += 1
            continue

        try:
            parsed, next_index = decoder.raw_decode(content, index)
        except json.JSONDecodeError:
            truncated = True
            break
        index = next_index
        if isinstance(parsed, dict):
            records.append(parsed)

    return records, truncated


def iter_ndjson_prompt_log_lines(path: str) -> Iterator[Tuple[int, str]]:
    """Yield NDJSON lines while skipping records that exceed the safe parse limit."""
    with open(path, "rb") as handle:
        line_number = 0
        chunks: List[bytes] = []
        current_size = 0
        skipping_oversized = False
        while True:
            chunk = handle.readline(1024 * 1024)
            if chunk == b"":
                if chunks and not skipping_oversized:
                    yield line_number, b"".join(chunks).decode("utf-8")
                return

            if not chunks and not skipping_oversized:
                line_number += 1

            current_size += len(chunk)
            if current_size > MAX_PROMPT_LOG_RECORD_BYTES:
                if not skipping_oversized:
                    logging.warning(
                        "Skipping oversized prompt-log record in %s at line %d (> %d bytes).",
                        path,
                        line_number,
                        MAX_PROMPT_LOG_RECORD_BYTES,
                    )
                chunks = []
                skipping_oversized = True

            if not skipping_oversized:
                chunks.append(chunk)

            if chunk.endswith(b"\n"):
                if chunks and not skipping_oversized:
                    yield line_number, b"".join(chunks).decode("utf-8")
                chunks = []
                current_size = 0
                skipping_oversized = False


def iter_prompt_log_records(path: str) -> Iterator[Dict[str, Any]]:
    """Iterate prompt-log records from NDJSON or legacy JSON-array files."""
    resolved = resolve_user_path(path)
    format_name = detect_prompt_log_format(resolved)
    if format_name in {"missing", "empty"}:
        return
    if format_name == "json_array":
        try:
            with open(resolved, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
            if not isinstance(payload, list):
                raise ValueError(f"Prompt log {resolved} is not a JSON list.")
            for entry in payload:
                if isinstance(entry, dict):
                    yield entry
        except json.JSONDecodeError as exc:
            # Corrupted legacy logs can happen on interrupted runs. Recover
            # what we can from valid prefix records.
            recovered_records, truncated = _load_legacy_prompt_log_records_best_effort(resolved)
            if not recovered_records:
                raise ValueError(
                    f"Unable to parse legacy prompt log {resolved}: {exc}"
                ) from exc
            logging.warning(
                "Recovered %d record(s) from malformed legacy prompt log %s; malformed tail was ignored.",
                len(recovered_records),
                resolved,
            )
            for entry in recovered_records:
                yield entry
            if not truncated:
                logging.debug(
                    "Legacy prompt log recovery for %s succeeded without detecting truncation.",
                    resolved,
                )
        return
    if format_name == "ndjson":
        for line_number, line in iter_ndjson_prompt_log_lines(resolved):
            raw = line.strip()
            if not raw:
                continue
            try:
                payload = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid NDJSON record in {resolved} at line {line_number}: {exc}"
                ) from exc
            if isinstance(payload, dict):
                yield payload
        return
    raise ValueError(
        f"Prompt log {resolved} has an unknown format. Expected NDJSON or legacy JSON array."
    )


def load_existing_prompt_log(path: str) -> List[Dict[str, Any]]:
    """Load existing prompt-log entries from NDJSON or legacy JSON-array format."""
    try:
        return list(iter_prompt_log_records(path))
    except Exception as exc:  # noqa: BLE001
        logging.warning("Unable to parse existing prompt log %s; starting fresh log: %s", path, exc)
        return []


def get_last_run_command_from_prompt_log(path: str) -> Optional[str]:
    """Return the latest run-command text stored in prompt log, if available."""
    last_command: Optional[str] = None
    for entry in iter_prompt_log_records(path):
        if not isinstance(entry, dict):
            continue
        if str(entry.get("record_type", "")).strip() != "run_command":
            continue
        command_value = str(entry.get("command", "")).strip()
        if command_value:
            last_command = command_value
    return last_command


def extract_last_run_command_argv_from_log_records(
    log_records: Iterable[Dict[str, Any]],
) -> Optional[List[str]]:
    """Return the latest stored run-command argv from prompt-log records."""
    last_argv: Optional[List[str]] = None
    for record in log_records:
        if not isinstance(record, dict):
            continue
        if str(record.get("record_type", "")).strip() != "run_command":
            continue
        argv_value = record.get("argv")
        if isinstance(argv_value, list):
            tokens = [str(token) for token in argv_value if str(token).strip()]
            if tokens:
                last_argv = tokens
    return last_argv


def extract_run_config_from_log_records(
    log_records: Iterable[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Extract the latest stored run-config snapshot from prompt-log records."""
    latest_run_config: Optional[Dict[str, Any]] = None
    for record in log_records:
        if not isinstance(record, dict):
            continue
        if record.get("record_type") != "run_metadata":
            continue
        run_config = normalize_resume_run_config(record.get("run_config"))
        if run_config:
            latest_run_config = run_config
    return latest_run_config


def extract_run_config_prefix_from_oversized_prompt_log(path: str) -> Optional[Dict[str, Any]]:
    """Recover metadata fields that precede an oversized stored system prompt."""
    resolved = resolve_user_path(path)
    if detect_prompt_log_format(resolved) != "ndjson":
        return None
    try:
        with open(resolved, "rb") as handle:
            prefix_bytes = handle.read(MAX_PROMPT_LOG_RECORD_BYTES)
    except OSError:
        return None
    if b"\n" in prefix_bytes:
        return None
    key_index = prefix_bytes.find(b'"system_prompt"')
    if key_index < 0:
        return None
    try:
        prefix = prefix_bytes[:key_index].decode("utf-8")
    except UnicodeDecodeError:
        return None
    prefix = prefix.rstrip()
    if prefix.endswith(","):
        prefix = prefix[:-1]
    try:
        recovered_record = json.loads(prefix + "}}")
    except json.JSONDecodeError:
        return None
    if not isinstance(recovered_record, dict):
        return None
    recovered_config = normalize_resume_run_config(recovered_record.get("run_config"))
    if recovered_config:
        logging.warning(
            "Recovered partial run configuration from oversized prompt-log metadata in %s; "
            "the stored system prompt was ignored.",
            resolved,
        )
    return recovered_config


def load_metrics_payload(path: str) -> Optional[Dict[str, Any]]:
    """Load a metrics JSON artifact if it exists and contains an object payload."""
    resolved = resolve_user_path(path)
    if not os.path.exists(resolved):
        return None
    try:
        with open(resolved, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except Exception:  # noqa: BLE001
        return None
    return payload if isinstance(payload, dict) else None


def extract_resume_defaults_from_model_details(model_details: Any) -> Dict[str, Any]:
    """Derive resume defaults from stored model-details metadata."""
    if not isinstance(model_details, dict):
        return {}
    recovered: Dict[str, Any] = {}
    provider = str(model_details.get("provider") or "").strip()
    if provider:
        recovered["provider"] = provider
    requested_model = str(model_details.get("model_requested") or "").strip()
    if requested_model:
        recovered["model"] = requested_model
    gemini_cached_content = str(model_details.get("gemini_cached_content") or "").strip()
    if gemini_cached_content:
        recovered["gemini_cached_content"] = gemini_cached_content
    return recovered


def extract_resume_defaults_from_metrics_payload(payload: Any) -> Dict[str, Any]:
    """Derive best-effort resume defaults from a metrics artifact payload."""
    if not isinstance(payload, dict):
        return {}
    derived = normalize_resume_run_config(payload.get("run_config"))
    source_input_csv = str(payload.get("source_input_csv") or "").strip()
    if source_input_csv:
        merge_resume_defaults(derived, {"input": [source_input_csv]})
    source_labels_csv = str(payload.get("source_labels_csv") or "").strip()
    if source_labels_csv:
        merge_resume_defaults(derived, {"labels": source_labels_csv})
    task_name = normalize_metrics_metadata_value("task_name", payload.get("task_name")) or ""
    if task_name:
        merge_resume_defaults(derived, {"task_name": task_name})
    prompt_layout = normalize_metrics_metadata_value("prompt_layout", payload.get("prompt_layout"))
    if prompt_layout:
        merge_resume_defaults(derived, {"prompt_layout": prompt_layout})
    task_description = normalize_metrics_metadata_value("task_description", payload.get("task_description")) or ""
    if task_description:
        merge_resume_defaults(derived, {"task_description": task_description})
    tags = normalize_metrics_tags_value(payload.get("tags"))
    if tags:
        merge_resume_defaults(derived, {"tags": tags})

    cache_padding = payload.get("cache_padding")
    if isinstance(cache_padding, dict):
        target_tokens = cache_padding.get("target_shared_prefix_tokens")
        if isinstance(target_tokens, (int, float)):
            merge_resume_defaults(derived, {"cache_pad_target_tokens": int(target_tokens)})

    request_control_summary = payload.get("request_control_summary")
    if isinstance(request_control_summary, dict):
        configured = request_control_summary.get("configured")
        if isinstance(configured, dict):
            for control_name in (
                "reasoning_effort",
                "thinking_level",
                "effort",
                "verbosity",
                "prompt_cache_key",
                "gemini_cached_content",
                "requesty_auto_cache",
            ):
                control_value = configured.get(control_name)
                if control_value is not None:
                    merge_resume_defaults(derived, {control_name: control_value})

    return merge_resume_defaults(derived, extract_resume_defaults_from_model_details(payload.get("model_details")))


def recover_resume_defaults_from_artifacts(
    parser: argparse.ArgumentParser,
    output_path: str,
) -> Dict[str, Any]:
    """Recover resume defaults from prompt-log and metrics artifacts for an output CSV."""
    recovered: Dict[str, Any] = {}

    log_path = resolve_prompt_log_path_for_output(output_path)
    log_records: List[Dict[str, Any]] = []
    if os.path.exists(log_path):
        merge_resume_defaults(
            recovered,
            extract_run_config_prefix_from_oversized_prompt_log(log_path),
        )
        log_records = load_existing_prompt_log(log_path)
        merge_resume_defaults(recovered, extract_run_config_from_log_records(log_records))
        merge_resume_defaults(
            recovered,
            extract_resume_defaults_from_model_details(extract_model_details_from_log_records(log_records)),
        )
        recorded_argv = extract_last_run_command_argv_from_log_records(log_records)
        if recorded_argv:
            try:
                parsed_args, _ = parser.parse_known_args(
                    normalize_recorded_argv_for_parser(recorded_argv)
                )
            except SystemExit:
                parsed_args = None
            if parsed_args is not None:
                merge_resume_defaults(recovered, build_run_config_snapshot(parsed_args))

    metrics_path = resolve_metrics_artifact_path_for_output(output_path)
    merge_resume_defaults(recovered, extract_resume_defaults_from_metrics_payload(load_metrics_payload(metrics_path)))
    return recovered


def migrate_legacy_prompt_log_to_ndjson(path: str) -> bool:
    """Migrate legacy JSON-array prompt log to NDJSON in place, with backup."""
    resolved = resolve_user_path(path)
    format_name = detect_prompt_log_format(resolved)
    if format_name != "json_array":
        return False

    backup_path = resolved + ".legacy.json"
    if not os.path.exists(backup_path):
        shutil.copy2(resolved, backup_path)

    try:
        with open(resolved, "r", encoding="utf-8") as source_handle:
            payload = json.load(source_handle)
        if not isinstance(payload, list):
            raise RuntimeError(
                f"Legacy prompt log {resolved} is not a JSON list and cannot be migrated."
            )
        records = [entry for entry in payload if isinstance(entry, dict)]
        truncated = False
    except json.JSONDecodeError as exc:
        records, truncated = _load_legacy_prompt_log_records_best_effort(resolved)
        if not records:
            raise RuntimeError(
                f"Legacy prompt log {resolved} is malformed and no recoverable records were found: {exc}"
            ) from exc
        logging.warning(
            "Legacy prompt log %s is malformed (likely interrupted write). "
            "Recovered %d record(s) and will migrate them to NDJSON; malformed tail will be dropped.",
            resolved,
            len(records),
        )

    tmp_path = resolved + ".tmp"
    with open(tmp_path, "w", encoding="utf-8", newline="\n") as target_handle:
        for entry in records:
            target_handle.write(json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n")
    os.replace(tmp_path, resolved)
    logging.info(
        "Migrated legacy prompt log JSON array to NDJSON: %s (backup: %s)",
        resolved,
        backup_path,
    )
    if truncated:
        logging.warning(
            "Migration dropped malformed trailing data from %s after recovering valid records.",
            resolved,
        )
    return True


def summarize_prompt_log_errors(path: str, top_examples: int = 20) -> int:
    """Print a compact error summary for a prompt log file (NDJSON or JSON-array)."""
    log_path = resolve_user_path(path)
    if not os.path.exists(log_path):
        logging.error("Prompt log does not exist: %s", log_path)
        return 1

    try:
        records = list(iter_prompt_log_records(log_path))
    except Exception as exc:  # noqa: BLE001
        logging.error("Unable to parse prompt log %s: %s", log_path, exc)
        return 1

    attempts_total = 0
    error_attempts_total = 0
    examples_with_errors = 0
    error_by_type: Dict[str, int] = defaultdict(int)
    error_by_category: Dict[str, int] = defaultdict(int)
    error_by_message: Dict[str, int] = defaultdict(int)
    per_example_rows: List[Tuple[int, str, int, str]] = []

    def infer_error_type(message: str) -> str:
        lowered = message.lower()
        if "list index out of range" in lowered:
            return "IndexError"
        if "has no attribute 'content'" in lowered:
            return "AttributeError"
        if "json" in lowered and "decode" in lowered:
            return "JSONDecodeError"
        return "unknown"

    for record in records:
        if not isinstance(record, dict):
            continue
        example_id = str(record.get("example_id", "")).strip() or "<missing-id>"
        attempts_obj = record.get("attempts")
        attempts = attempts_obj if isinstance(attempts_obj, list) else []
        attempts_total += len(attempts)

        error_count_for_example = 0
        max_attempt_num = 0
        final_status = "unknown"

        for attempt in attempts:
            if not isinstance(attempt, dict):
                continue
            attempt_num = parse_optional_int(attempt.get("attempt")) or 0
            if attempt_num > max_attempt_num:
                max_attempt_num = attempt_num
                final_status = str(attempt.get("status", "unknown"))

            if str(attempt.get("status", "")).strip().lower() != "error":
                continue

            error_count_for_example += 1
            error_attempts_total += 1
            error_message = str(attempt.get("error", "")).strip() or "<empty>"
            error_type = str(attempt.get("error_type", "")).strip() or infer_error_type(error_message)
            error_category = str(attempt.get("error_category", "")).strip()
            if not error_category:
                # Avoid wrapping in TimeoutError here; its class name would always
                # force timeout categorization even for unrelated messages.
                if is_request_timeout_error(RuntimeError(error_message)):
                    error_category = "request_timeout"
                elif is_retryable_provider_server_error(RuntimeError(error_message)):
                    error_category = "provider_server_error"
                elif is_malformed_model_response_error(ValueError(error_message)):
                    error_category = "malformed_provider_response"
                else:
                    error_category = "uncategorized"
            error_by_type[error_type] += 1
            error_by_category[error_category] += 1
            error_by_message[error_message] += 1

        if error_count_for_example:
            examples_with_errors += 1
            effective_max_attempt = max_attempt_num if max_attempt_num > 0 else len(attempts)
            per_example_rows.append(
                (error_count_for_example, example_id, effective_max_attempt, final_status)
            )

    logging.info("Prompt-log error summary: %s", log_path)
    logging.info("Examples: %d", len(records))
    logging.info("Attempts: %d", attempts_total)
    logging.info("Error attempts: %d", error_attempts_total)
    logging.info("Examples with errors: %d", examples_with_errors)

    if error_attempts_total == 0:
        logging.info("No attempt-level errors found.")
        return 0

    for error_type, count in sorted(error_by_type.items(), key=lambda item: (-item[1], item[0])):
        logging.info("Error type '%s': %d", error_type, count)
    for category, count in sorted(error_by_category.items(), key=lambda item: (-item[1], item[0])):
        logging.info("Error category '%s': %d", category, count)

    top_signatures = sorted(error_by_message.items(), key=lambda item: (-item[1], item[0]))[:5]
    for message, count in top_signatures:
        logging.info("Top error signature (%d): %s", count, message)

    capped_top_examples = max(1, int(top_examples))
    ranked_examples = sorted(per_example_rows, key=lambda row: (-row[0], row[1]))[:capped_top_examples]
    for error_count, example_id, max_attempt, final_status in ranked_examples:
        logging.info(
            "Example %s -> errors=%d, max_attempt=%d, final_status=%s",
            example_id,
            error_count,
            max_attempt,
            final_status,
        )

    return 0


def _percentile_linear(sorted_values: List[float], quantile: float) -> Optional[float]:
    """Compute a percentile using linear interpolation on a pre-sorted list."""
    if not sorted_values:
        return None
    if len(sorted_values) == 1:
        return sorted_values[0]
    q = min(1.0, max(0.0, quantile))
    position = (len(sorted_values) - 1) * q
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return sorted_values[lower]
    weight = position - lower
    return sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight


def _build_timeout_probe_subset(input_path: str, output_path: str, sample_size: int) -> int:
    """Write a deterministic input subset with the first N data rows from the source CSV."""
    safe_size = max(1, int(sample_size))
    with open_input_csv(input_path) as source_handle:
        reader = csv.reader(source_handle, delimiter=";", strict=True)
        header = next(reader, [])
        require_csv_columns(header, input_path, EXAMPLE_CSV_COLUMNS)
        rows: List[List[str]] = []
        for row in reader:
            rows.append(row)
            if len(rows) >= safe_size:
                break

    if not rows:
        raise InputCSVError(f'Input CSV "{input_path}" has no data rows. Add at least one example.')

    ensure_directory(output_path)
    with open(output_path, "w", encoding="utf-8", newline="") as target_handle:
        writer = csv.writer(target_handle, delimiter=";")
        writer.writerow(header)
        writer.writerows(rows)
    return len(rows)


def _collect_timeout_probe_run_stats(
    log_path: str,
    configured_timeout_seconds: Optional[float],
) -> Dict[str, Any]:
    """Extract timeout/error telemetry from one probe run prompt log."""
    examples_total = 0
    successful_examples = 0
    error_attempts = 0
    timeout_attempts = 0
    timeout_examples = 0
    non_timeout_error_attempts = 0
    near_limit_timeout_attempts = 0
    timeout_durations: List[float] = []
    timed_out_example_ids: List[str] = []

    for record in iter_prompt_log_records(log_path):
        if not isinstance(record, dict):
            continue
        attempts_obj = record.get("attempts")
        if not isinstance(attempts_obj, list):
            continue
        example_id = str(record.get("example_id", "")).strip() or "<missing-id>"
        examples_total += 1

        last_status = ""
        last_error_category = ""
        for attempt in attempts_obj:
            if not isinstance(attempt, dict):
                continue
            status = str(attempt.get("status", "")).strip().lower()
            if status:
                last_status = status
            if status != "error":
                continue

            error_attempts += 1
            error_message = str(attempt.get("error", "")).strip()
            error_category = str(attempt.get("error_category", "")).strip().lower()
            if not error_category:
                if is_request_timeout_error(RuntimeError(error_message)):
                    error_category = "request_timeout"
                elif is_retryable_provider_server_error(RuntimeError(error_message)):
                    error_category = "provider_server_error"
                elif is_malformed_model_response_error(ValueError(error_message)):
                    error_category = "malformed_provider_response"
                else:
                    error_category = "uncategorized"

            if error_category == "request_timeout":
                timeout_attempts += 1
                last_error_category = error_category
                duration_seconds = parse_optional_float(attempt.get("duration_seconds"))
                if duration_seconds is not None:
                    timeout_durations.append(duration_seconds)
                    if (
                        configured_timeout_seconds is not None
                        and configured_timeout_seconds > 0
                        and duration_seconds + 0.25 >= configured_timeout_seconds
                    ):
                        near_limit_timeout_attempts += 1
                elif parse_optional_bool(attempt.get("timeout_likely_hit_client_limit")) is True:
                    near_limit_timeout_attempts += 1
            else:
                non_timeout_error_attempts += 1
                last_error_category = error_category

        if last_status and last_status != "error":
            successful_examples += 1

        final_prediction = record.get("final_prediction")
        validator_status = (
            str(final_prediction.get("validator_status", "")).strip()
            if isinstance(final_prediction, dict)
            else ""
        )
        timed_out_final = validator_status == "accepted_after_request_timeout"
        if not timed_out_final and last_status == "error" and last_error_category == "request_timeout":
            timed_out_final = True
        if timed_out_final:
            timeout_examples += 1
            timed_out_example_ids.append(example_id)

    sorted_durations = sorted(timeout_durations)
    return {
        "examples_total": examples_total,
        "successful_examples": successful_examples,
        "error_attempts": error_attempts,
        "timeout_attempts": timeout_attempts,
        "timeout_examples": timeout_examples,
        "non_timeout_error_attempts": non_timeout_error_attempts,
        "near_limit_timeout_attempts": near_limit_timeout_attempts,
        "timeout_duration_median": _percentile_linear(sorted_durations, 0.5),
        "timeout_duration_p95": _percentile_linear(sorted_durations, 0.95),
        "timed_out_example_ids": sorted(set(timed_out_example_ids)),
    }


def _cleanup_timeout_probe_metrics_artifacts(output_path: str) -> None:
    """Delete probe-only metric artifacts to avoid polluting regular leaderboard datasets."""
    probe_artifacts = (
        build_artifact_path(output_path, "_metrics.json", DEFAULT_METRICS_DIR),
        build_artifact_path(output_path, "_confusion_heatmap.png", DEFAULT_METRICS_DIR),
        build_artifact_path(output_path, "_calibration.png", DEFAULT_METRICS_DIR),
    )
    for path in probe_artifacts:
        if os.path.exists(path):
            try:
                os.remove(path)
            except OSError:
                logging.debug("Unable to remove timeout probe artifact: %s", path)


def _compute_timeout_id_stability(results: List[TimeoutProbeRunResult]) -> float:
    """Return overlap ratio between intersection and union of timeout IDs across runs."""
    if not results:
        return 0.0
    id_sets = [set(item.timed_out_example_ids) for item in results]
    union_ids: set[str] = set().union(*id_sets) if id_sets else set()
    if not union_ids:
        return 0.0
    intersection_ids = set(id_sets[0])
    for current in id_sets[1:]:
        intersection_ids &= current
    return len(intersection_ids) / len(union_ids)


def _run_timeout_probe(
    *,
    args: argparse.Namespace,
    input_path: str,
    provider: str,
    api_key: str,
    api_base_url: Optional[str],
    access_token_provider: Optional[AccessTokenProvider],
    include_explanation: bool,
    label_map: Optional[Dict[str, str]],
    invocation_command: str,
    invocation_tokens: List[str],
    subscription_installation: Optional[SubscriptionInstallation] = None,
) -> int:
    """Execute a controlled timeout probe matrix and print a compact diagnosis."""
    if len(args.input) != 1:
        raise ValueError("--timeout_probe currently supports exactly one --input file.")

    probe_output_dir = resolve_user_path(args.timeout_probe_output_dir)
    os.makedirs(probe_output_dir, exist_ok=True)

    probe_timestamp = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    input_stem = os.path.splitext(os.path.basename(input_path))[0]
    model_slug = sanitize_model_identifier(args.model or "model")
    provider_slug = sanitize_model_identifier(provider or "provider")
    subset_path = os.path.join(
        probe_output_dir,
        f"{input_stem}__timeout_probe_input__{probe_timestamp}.csv",
    )
    subset_rows = _build_timeout_probe_subset(input_path, subset_path, args.timeout_probe_size)
    logging.info(
        "Timeout probe subset created: %s (%d rows sampled from %s).",
        subset_path,
        subset_rows,
        input_path,
    )

    current_timeout = args.request_timeout_seconds if args.request_timeout_seconds and args.request_timeout_seconds > 0 else None
    scenarios: List[TimeoutProbeScenario] = [
        TimeoutProbeScenario(
            name="low_pressure",
            threads=1,
            request_timeout_seconds=TIMEOUT_PROBE_RELAXED_TIMEOUT_SECONDS,
            max_retries=1,
            retry_delay=0.0,
            request_interval_ms=300,
        ),
        TimeoutProbeScenario(
            name="current",
            threads=max(1, int(args.threads)),
            request_timeout_seconds=current_timeout,
            max_retries=max(1, int(args.max_retries)),
            retry_delay=max(0.0, float(args.retry_delay)),
            request_interval_ms=max(0, int(args.request_interval_ms)),
        ),
    ]
    if args.timeout_probe_relaxed:
        relaxed_timeout = current_timeout if current_timeout is not None else TIMEOUT_PROBE_RELAXED_TIMEOUT_SECONDS
        relaxed_timeout = max(TIMEOUT_PROBE_RELAXED_TIMEOUT_SECONDS, relaxed_timeout)
        scenarios.append(
            TimeoutProbeScenario(
                name="relaxed_timeout",
                threads=max(1, int(args.threads)),
                request_timeout_seconds=relaxed_timeout,
                max_retries=max(1, int(args.max_retries)),
                retry_delay=max(0.0, float(args.retry_delay)),
                request_interval_ms=max(0, int(args.request_interval_ms)),
            )
        )

    deduped_scenarios: List[TimeoutProbeScenario] = []
    seen_profiles: set[Tuple[int, Optional[float], int, float, int]] = set()
    for scenario in scenarios:
        profile = (
            scenario.threads,
            scenario.request_timeout_seconds,
            scenario.max_retries,
            scenario.retry_delay,
            scenario.request_interval_ms,
        )
        if profile in seen_profiles:
            continue
        seen_profiles.add(profile)
        deduped_scenarios.append(scenario)
    scenarios = deduped_scenarios

    repeats = max(1, int(args.timeout_probe_repeats))
    logging.info(
        "Timeout probe plan: %d scenario(s) x %d repeat(s) on %d sampled row(s).",
        len(scenarios),
        repeats,
        subset_rows,
    )

    all_results: List[TimeoutProbeRunResult] = []
    for scenario in scenarios:
        for repeat_index in range(1, repeats + 1):
            run_stamp = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
            output_path = os.path.join(
                probe_output_dir,
                (
                    f"timeout_probe__{input_stem}__{provider_slug}__{model_slug}"
                    f"__{scenario.name}__r{repeat_index}__{run_stamp}.csv"
                ),
            )
            run_args = argparse.Namespace(**vars(args))
            run_args.threads = scenario.threads
            run_args.request_timeout_seconds = (
                scenario.request_timeout_seconds if scenario.request_timeout_seconds is not None else 0.0
            )
            run_args.max_retries = scenario.max_retries
            run_args.retry_delay = scenario.retry_delay
            run_args.request_interval_ms = scenario.request_interval_ms
            run_args.reprompt_unclassified = False
            run_args.calibration = False

            logging.info(
                "Timeout probe run %s repeat %d/%d -> threads=%d timeout=%s retries=%d retry_delay=%.1fs request_interval_ms=%d",
                scenario.name,
                repeat_index,
                repeats,
                scenario.threads,
                (
                    f"{scenario.request_timeout_seconds:.1f}s"
                    if scenario.request_timeout_seconds is not None
                    else "disabled"
                ),
                scenario.max_retries,
                scenario.retry_delay,
                scenario.request_interval_ms,
            )

            connector = build_model_connector(
                provider=provider,
                api_key=api_key,
                api_base_url=api_base_url,
                request_interval_ms=scenario.request_interval_ms,
                request_timeout_seconds=scenario.request_timeout_seconds,
                access_token_provider=access_token_provider,
                subscription_installation=subscription_installation,
            )

            started_at = time.perf_counter()
            _, _, _, halted_by_quota = process_dataset(
                connector=connector,
                input_path=subset_path,
                output_path=output_path,
                args=run_args,
                include_explanation=include_explanation,
                calibration_enabled=False,
                label_map=label_map,
                resolved_api_base_url=api_base_url,
                validator_client=None,
                before_example_hook=None,
                run_command=(
                    f"{invocation_command}  # timeout_probe scenario={scenario.name} repeat={repeat_index}"
                ),
                run_command_argv=invocation_tokens,
            )
            elapsed_seconds = time.perf_counter() - started_at
            log_path = build_artifact_path(output_path, ".log", DEFAULT_LOGS_DIR)
            run_stats = _collect_timeout_probe_run_stats(log_path, scenario.request_timeout_seconds)
            run_result = TimeoutProbeRunResult(
                scenario=scenario.name,
                repeat_index=repeat_index,
                output_path=output_path,
                log_path=log_path,
                elapsed_seconds=elapsed_seconds,
                total_examples=int(run_stats["examples_total"]),
                successful_examples=int(run_stats["successful_examples"]),
                error_attempts=int(run_stats["error_attempts"]),
                timeout_attempts=int(run_stats["timeout_attempts"]),
                timeout_examples=int(run_stats["timeout_examples"]),
                non_timeout_error_attempts=int(run_stats["non_timeout_error_attempts"]),
                near_limit_timeout_attempts=int(run_stats["near_limit_timeout_attempts"]),
                timeout_duration_median=(
                    float(run_stats["timeout_duration_median"])
                    if run_stats["timeout_duration_median"] is not None
                    else None
                ),
                timeout_duration_p95=(
                    float(run_stats["timeout_duration_p95"])
                    if run_stats["timeout_duration_p95"] is not None
                    else None
                ),
                timed_out_example_ids=list(run_stats["timed_out_example_ids"]),
            )
            all_results.append(run_result)
            _cleanup_timeout_probe_metrics_artifacts(output_path)

            near_limit_ratio = (
                (run_result.near_limit_timeout_attempts / run_result.timeout_attempts)
                if run_result.timeout_attempts > 0
                else 0.0
            )
            logging.info(
                "Timeout probe result %s r%d -> timeout_examples=%d/%d timeout_attempts=%d near_limit=%.1f%% non_timeout_errors=%d runtime=%.2fs",
                run_result.scenario,
                run_result.repeat_index,
                run_result.timeout_examples,
                run_result.total_examples,
                run_result.timeout_attempts,
                near_limit_ratio * 100.0,
                run_result.non_timeout_error_attempts,
                run_result.elapsed_seconds,
            )

            if halted_by_quota:
                logging.error(
                    "Timeout probe stopped early because the provider could not continue."
                )
                return 2

    grouped: Dict[str, List[TimeoutProbeRunResult]] = defaultdict(list)
    for run in all_results:
        grouped[run.scenario].append(run)

    logging.info("Timeout probe diagnosis:")
    scenario_summary: Dict[str, Dict[str, Any]] = {}
    for scenario in scenarios:
        items = grouped.get(scenario.name, [])
        if not items:
            continue
        count = len(items)
        avg_timeout_examples = sum(item.timeout_examples for item in items) / count
        avg_timeout_attempts = sum(item.timeout_attempts for item in items) / count
        avg_non_timeout_errors = sum(item.non_timeout_error_attempts for item in items) / count
        total_timeout_attempts = sum(item.timeout_attempts for item in items)
        total_near_limit = sum(item.near_limit_timeout_attempts for item in items)
        near_limit_ratio = (total_near_limit / total_timeout_attempts) if total_timeout_attempts > 0 else 0.0
        timeout_id_stability = _compute_timeout_id_stability(items)
        scenario_summary[scenario.name] = {
            "runs": count,
            "avg_timeout_examples": avg_timeout_examples,
            "avg_timeout_attempts": avg_timeout_attempts,
            "avg_non_timeout_errors": avg_non_timeout_errors,
            "near_limit_ratio": near_limit_ratio,
            "timeout_id_stability": timeout_id_stability,
            "sample_size": items[0].total_examples if items else 0,
        }
        logging.info(
            "  %s -> runs=%d avg_timeout_examples=%.2f/%d avg_timeout_attempts=%.2f near_limit=%.1f%% timeout_id_stability=%.1f%% avg_non_timeout_errors=%.2f",
            scenario.name,
            count,
            avg_timeout_examples,
            items[0].total_examples if items else 0,
            avg_timeout_attempts,
            near_limit_ratio * 100.0,
            timeout_id_stability * 100.0,
            avg_non_timeout_errors,
        )

    diagnosis_lines: List[str] = []
    low = scenario_summary.get("low_pressure")
    current = scenario_summary.get("current")
    relaxed = scenario_summary.get("relaxed_timeout")

    if low and current:
        if low["avg_timeout_examples"] <= 1.0 and current["avg_timeout_examples"] >= max(2.0, low["avg_timeout_examples"] * 2.0):
            diagnosis_lines.append(
                "Current profile times out much more than low-pressure profile. This points to local request pressure (threads/interval/short timeout) rather than data-specific failures."
            )
        elif low["avg_timeout_examples"] > 0 and low["timeout_id_stability"] >= 0.6:
            diagnosis_lines.append(
                "The same examples time out repeatedly even under low pressure. This points to data/prompt-specific slow cases."
            )
        elif low["avg_timeout_examples"] > 0 and low["timeout_id_stability"] < 0.3:
            diagnosis_lines.append(
                "Timeout IDs vary between low-pressure repeats. This points to transient provider/network slowness."
            )

    if current and relaxed and current["avg_timeout_examples"] >= 1.0:
        if relaxed["avg_timeout_examples"] <= current["avg_timeout_examples"] * 0.5:
            diagnosis_lines.append(
                "Relaxing only the timeout threshold reduces timeouts substantially. Responses are likely arriving, but slower than the current timeout limit."
            )

    near_limit_candidates = [entry for entry in (low, current, relaxed) if entry]
    if near_limit_candidates:
        max_near_limit = max(entry["near_limit_ratio"] for entry in near_limit_candidates)
        if max_near_limit >= 0.7:
            diagnosis_lines.append(
                "Most timeout attempts reached the client timeout limit, indicating slow completions rather than immediate hard provider failures."
            )

    if not diagnosis_lines:
        diagnosis_lines.append(
            "Timeout patterns are mixed. Re-run the probe later; if timeout IDs remain stable across repeats, treat as data/prompt-specific, otherwise treat as transient slowness."
        )

    for line in diagnosis_lines:
        logging.info("  - %s", line)

    summary_path = os.path.join(
        probe_output_dir,
        f"timeout_probe_summary__{input_stem}__{provider_slug}__{model_slug}__{probe_timestamp}.json",
    )
    summary_payload = {
        "probe_subset_path": subset_path,
        "probe_subset_rows": subset_rows,
        "input_path": input_path,
        "provider": provider,
        "model": args.model,
        "scenarios": [scenario.name for scenario in scenarios],
        "repeats": repeats,
        "scenario_summary": scenario_summary,
        "diagnosis": diagnosis_lines,
        "runs": [
            {
                "scenario": item.scenario,
                "repeat_index": item.repeat_index,
                "output_path": item.output_path,
                "log_path": item.log_path,
                "elapsed_seconds": item.elapsed_seconds,
                "total_examples": item.total_examples,
                "successful_examples": item.successful_examples,
                "error_attempts": item.error_attempts,
                "timeout_attempts": item.timeout_attempts,
                "timeout_examples": item.timeout_examples,
                "non_timeout_error_attempts": item.non_timeout_error_attempts,
                "near_limit_timeout_attempts": item.near_limit_timeout_attempts,
                "timeout_duration_median": item.timeout_duration_median,
                "timeout_duration_p95": item.timeout_duration_p95,
                "timed_out_example_ids": item.timed_out_example_ids,
            }
            for item in all_results
        ],
    }
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(summary_payload, handle, indent=2, ensure_ascii=False)
    logging.info("Timeout probe summary saved to %s", summary_path)
    return 0


def load_existing_output_predictions(
    output_path: str,
) -> Tuple[List[str], Dict[str, Prediction], int, int, int]:
    """Load predictions from an existing output CSV to support resume mode."""
    predictions: Dict[str, Prediction] = {}
    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_reported_tokens = 0

    with open_input_csv(output_path) as handle:
        reader = csv.DictReader(handle, delimiter=";", strict=True)
        existing_fieldnames = [name for name in (reader.fieldnames or []) if name]
        if not existing_fieldnames:
            return [], predictions, total_prompt_tokens, total_completion_tokens, total_reported_tokens

        require_csv_columns(existing_fieldnames, output_path, PREDICTION_CSV_COLUMNS)
        column_lookup = build_case_insensitive_column_lookup(existing_fieldnames, output_path)

        id_column = resolve_column_name(column_lookup, "ID")
        prediction_column = resolve_column_name(column_lookup, "prediction")
        confidence_column = resolve_column_name(column_lookup, "confidence")
        prompt_tokens_column = resolve_column_name(column_lookup, "promptTokens")
        completion_tokens_column = resolve_column_name(column_lookup, "completionTokens")
        total_tokens_column = resolve_column_name(column_lookup, "totalTokens")
        label_logprob_column = resolve_column_name(column_lookup, "labelLogProb")
        label_probability_column = resolve_column_name(column_lookup, "labelProbability")
        explanation_column = resolve_column_name(column_lookup, "explanation")
        node_echo_column = resolve_column_name(column_lookup, "nodeEcho")
        span_source_column = resolve_column_name(column_lookup, "spanSource")
        validator_status_column = resolve_column_name(column_lookup, "validatorStatus")
        validator_reason_column = resolve_column_name(column_lookup, "validatorReason")

        for row_index, row in enumerate(reader, start=2):
            example_id = row_text_value(row, id_column)
            if not example_id:
                logging.warning("Ignoring resume row %d in %s because ID is empty.", row_index, output_path)
                continue

            label = row_text_value(row, prediction_column)
            confidence = parse_optional_float(row_raw_value(row, confidence_column))
            prompt_tokens = parse_optional_int(row_raw_value(row, prompt_tokens_column))
            completion_tokens = parse_optional_int(row_raw_value(row, completion_tokens_column))
            total_tokens = parse_optional_int(row_raw_value(row, total_tokens_column))
            label_logprob = parse_optional_float(row_raw_value(row, label_logprob_column))
            label_probability = parse_optional_float(row_raw_value(row, label_probability_column))

            if prompt_tokens is not None:
                total_prompt_tokens += prompt_tokens
            if completion_tokens is not None:
                total_completion_tokens += completion_tokens
            if total_tokens is not None:
                total_reported_tokens += total_tokens

            if example_id in predictions:
                logging.warning(
                    "Duplicate ID %s in existing output %s; keeping last occurrence.",
                    example_id,
                    output_path,
                )

            predictions[example_id] = Prediction(
                label=label,
                explanation=row_text_value(row, explanation_column),
                confidence=confidence,
                raw_response="",
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                label_logprob=label_logprob,
                label_probability=label_probability,
                node_echo=row_text_value(row, node_echo_column) or None,
                span_source=row_text_value(row, span_source_column) or None,
                validator_status=row_text_value(row, validator_status_column) or None,
                validator_reason=row_text_value(row, validator_reason_column) or None,
            )

    return existing_fieldnames, predictions, total_prompt_tokens, total_completion_tokens, total_reported_tokens


@dataclass
class AgreementRunSnapshot:
    """Comparable run data used to build aggregate agreement summaries."""

    run_stem: str
    metrics_file_name: str
    task_name: str
    task_fingerprint: str
    normalized_tag_key: str
    tags_display: str
    provider: str
    model: str
    model_key: str
    timestamp: str
    timestamp_sort_key: float
    accuracy: Optional[float]
    cohen_kappa: Optional[float]
    prediction_by_id: Dict[str, str]
    rated_item_count: int


def metrics_path_to_run_stem(path: str) -> str:
    """Return the canonical run stem for a metrics artifact path."""
    base_name = os.path.splitext(os.path.basename(path))[0]
    if base_name.endswith("__metrics"):
        return base_name[: -len("__metrics")]
    if base_name.endswith("_metrics"):
        return base_name[: -len("_metrics")]
    return base_name


def parse_metrics_timestamp_sort_key(raw_timestamp: Any, run_stem: str) -> float:
    """Convert run timestamps into a sortable numeric key."""
    text = str(raw_timestamp or "").strip()
    if text:
        try:
            return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()
        except ValueError:
            pass

    parsed = parse_run_basename(run_stem)
    timestamp_tag = str((parsed or {}).get("timestamp") or "").strip()
    if timestamp_tag:
        try:
            return datetime.strptime(timestamp_tag, "%Y-%m-%d-%H-%M").replace(
                tzinfo=timezone.utc
            ).timestamp()
        except ValueError:
            pass
    return float("-inf")


def parse_metrics_tags_for_agreement(raw_tags: Any) -> List[str]:
    """Split a metrics tags value into trimmed, deduplicated display tags."""
    normalized = normalize_metrics_tags_value(raw_tags)
    if not normalized:
        return []

    tags: List[str] = []
    seen: set[str] = set()
    for part in normalized.split(";"):
        cleaned = str(part or "").strip()
        if not cleaned:
            continue
        key = cleaned.casefold()
        if key in seen:
            continue
        seen.add(key)
        tags.append(cleaned)
    return tags


def filter_agreement_comparison_tags(tags: Iterable[str]) -> List[str]:
    """Drop tags that should not affect agreement comparability."""
    ignored = {tag.casefold() for tag in AGREEMENT_IGNORED_COMPARISON_TAGS}
    return [tag for tag in tags if tag.casefold() not in ignored]


def build_agreement_normalized_tag_key(raw_tags: Any) -> str:
    """Create a stable comparable tag key for agreement grouping."""
    normalized_tags = sorted(
        tag.casefold()
        for tag in filter_agreement_comparison_tags(parse_metrics_tags_for_agreement(raw_tags))
    )
    return ";".join(normalized_tags)


def is_missing_agreement_label(label: Optional[str]) -> bool:
    """Treat empty and 'unclassified' labels as missing ratings for agreement."""
    cleaned = str(label or "").strip()
    return not cleaned or is_unclassified_prediction_label(cleaned)


def load_output_agreement_snapshot(output_path: str) -> Tuple[str, Dict[str, str], int]:
    """Load privacy-safe agreement inputs from a predictions CSV."""
    with open(output_path, "r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter=";")
        fieldnames = [name for name in (reader.fieldnames or []) if name]
        if not fieldnames:
            raise ValueError(f"Output CSV {output_path} has no header.")

        column_lookup = build_case_insensitive_column_lookup(fieldnames, output_path)
        required_fields = {"ID", "prediction"}
        missing = sorted(
            name for name in required_fields if resolve_column_name(column_lookup, name) is None
        )
        if missing:
            raise ValueError(
                f"Cannot build agreement snapshot from {output_path}: missing required output columns {sorted(missing)}."
            )

        id_column = resolve_column_name(column_lookup, "ID")
        prediction_column = resolve_column_name(column_lookup, "prediction")
        left_context_column = resolve_column_name(column_lookup, "leftContext")
        node_column = resolve_column_name(column_lookup, "node")
        right_context_column = resolve_column_name(column_lookup, "rightContext")
        truth_column = resolve_column_name(column_lookup, "truth")
        info_column = resolve_column_name(column_lookup, "info")

        fingerprint_lines: List[str] = []
        prediction_by_id: Dict[str, str] = {}

        for row_index, row in enumerate(reader, start=2):
            example_id = row_text_value(row, id_column)
            if not example_id:
                logging.warning(
                    "Ignoring agreement row %d in %s because ID is empty.",
                    row_index,
                    output_path,
                )
                continue

            fingerprint_payload = {
                "id": example_id,
                "leftContext": row_text_value(row, left_context_column),
                "node": row_text_value(row, node_column),
                "rightContext": row_text_value(row, right_context_column),
                "truth": row_text_value(row, truth_column),
                "info": row_text_value(row, info_column),
            }
            fingerprint_lines.append(
                json.dumps(
                    fingerprint_payload,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                )
            )

            label = row_text_value(row, prediction_column)
            if is_missing_agreement_label(label):
                continue
            prediction_by_id[example_id] = label

    hasher = hashlib.sha256()
    hasher.update(b"dhaibench-agreement-v1\n")
    for serialized_row in sorted(fingerprint_lines):
        hasher.update(serialized_row.encode("utf-8"))
        hasher.update(b"\n")
    return hasher.hexdigest(), prediction_by_id, len(fingerprint_lines)


def load_agreement_run_snapshot(metrics_path: str) -> Optional[AgreementRunSnapshot]:
    """Load one run's comparable data for the collection-level agreement refresh."""
    payload = load_metrics_payload(metrics_path)
    if not isinstance(payload, dict):
        return None

    normalized_metrics = ensure_metrics_metadata_fields(copy.deepcopy(payload), metrics_path)
    restored_label_metrics = restore_label_metrics_from_existing_payload(normalized_metrics)
    if normalized_metrics.get("accuracy") is None and restored_label_metrics.get("accuracy") is not None:
        normalized_metrics["accuracy"] = restored_label_metrics.get("accuracy")
    if normalized_metrics.get("cohen_kappa") is None and restored_label_metrics.get("cohen_kappa") is not None:
        normalized_metrics["cohen_kappa"] = restored_label_metrics.get("cohen_kappa")
    run_config = normalized_metrics.get("run_config") if isinstance(normalized_metrics.get("run_config"), dict) else {}
    model_details = (
        normalized_metrics.get("model_details")
        if isinstance(normalized_metrics.get("model_details"), dict)
        else {}
    )
    run_stem = metrics_path_to_run_stem(metrics_path)
    source_output_csv = normalize_metrics_path_reference(
        normalized_metrics.get("source_output_csv"),
        DEFAULT_OUTPUT_DIR,
    )
    if not source_output_csv:
        source_output_csv = normalize_metrics_path_reference(
            infer_output_csv_path_from_metrics_path(metrics_path),
            DEFAULT_OUTPUT_DIR,
        )
    if not source_output_csv:
        logging.warning(
            "Skipping agreement refresh input for %s because no output CSV could be inferred.",
            os.path.basename(metrics_path),
        )
        return None

    resolved_output = os.path.normpath(os.path.join(SCRIPT_DIR, source_output_csv))
    if not os.path.exists(resolved_output):
        logging.warning(
            "Skipping agreement refresh input for %s because %s is missing.",
            os.path.basename(metrics_path),
            source_output_csv,
        )
        return None

    task_fingerprint, prediction_by_id, rated_item_count = load_output_agreement_snapshot(resolved_output)
    task_name = str(run_config.get("task_name") or "").strip()
    if not task_name:
        task_name, _, _ = parse_run_metadata_from_metrics_path(metrics_path)
    provider = str(model_details.get("provider") or "").strip()
    model = (
        str(normalized_metrics.get("model") or "").strip()
        or str(model_details.get("model_requested") or "").strip()
        or str(model_details.get("model_for_requests") or "").strip()
    )
    parsed_basename = parse_run_basename(run_stem) or {}
    if not provider:
        provider = str(parsed_basename.get("provider") or "").strip()
    if not model:
        model = str(parsed_basename.get("model") or "").strip()
    tags_display = "; ".join(
        filter_agreement_comparison_tags(parse_metrics_tags_for_agreement(run_config.get("tags")))
    )
    return AgreementRunSnapshot(
        run_stem=run_stem,
        metrics_file_name=os.path.basename(metrics_path),
        task_name=task_name,
        task_fingerprint=task_fingerprint,
        normalized_tag_key=build_agreement_normalized_tag_key(run_config.get("tags")),
        tags_display=tags_display,
        provider=provider,
        model=model,
        model_key=f"{provider}::{model}",
        timestamp=str(normalized_metrics.get("first_prompt_timestamp") or "").strip(),
        timestamp_sort_key=parse_metrics_timestamp_sort_key(
            normalized_metrics.get("first_prompt_timestamp"),
            run_stem,
        ),
        accuracy=parse_optional_float(normalized_metrics.get("accuracy")),
        cohen_kappa=parse_optional_float(normalized_metrics.get("cohen_kappa")),
        prediction_by_id=prediction_by_id,
        rated_item_count=rated_item_count,
    )


def compute_nominal_krippendorff_alpha(
    prediction_maps: Iterable[Dict[str, str]],
) -> Dict[str, Any]:
    """Compute nominal Krippendorff's alpha across runs/models with missing ratings allowed."""
    source = [item for item in prediction_maps if isinstance(item, dict)]
    all_item_ids = sorted({example_id for item in source for example_id in item})
    if not source or not all_item_ids:
        return {
            "alpha": None,
            "pairable_item_count": 0,
            "rated_item_count": 0,
            "fully_shared_item_count": 0,
            "category_count": 0,
        }

    observed_disagreement = 0.0
    total_pairable_ratings = 0
    pairable_item_count = 0
    rated_item_count = 0
    fully_shared_item_count = 0
    category_totals: Dict[str, int] = defaultdict(int)

    for example_id in all_item_ids:
        counts: Dict[str, int] = defaultdict(int)
        raters_for_item = 0
        for prediction_by_id in source:
            label = prediction_by_id.get(example_id)
            if is_missing_agreement_label(label):
                continue
            counts[label] += 1
            raters_for_item += 1
        if raters_for_item <= 0:
            continue
        rated_item_count += 1
        if raters_for_item == len(source):
            fully_shared_item_count += 1
        if raters_for_item < 2:
            continue

        pairable_item_count += 1
        total_pairable_ratings += raters_for_item
        squared_sum = 0
        for label, count in counts.items():
            squared_sum += count * count
            category_totals[label] += count
        observed_disagreement += ((raters_for_item * raters_for_item) - squared_sum) / (
            raters_for_item - 1
        )

    if pairable_item_count <= 0 or total_pairable_ratings <= 1:
        return {
            "alpha": None,
            "pairable_item_count": pairable_item_count,
            "rated_item_count": rated_item_count,
            "fully_shared_item_count": fully_shared_item_count,
            "category_count": len(category_totals),
        }

    expected_squared_sum = sum(count * count for count in category_totals.values())
    expected_disagreement = (
        (total_pairable_ratings * total_pairable_ratings) - expected_squared_sum
    ) / (total_pairable_ratings - 1)

    if math.isclose(expected_disagreement, 0.0, abs_tol=1e-12):
        alpha = 1.0 if math.isclose(observed_disagreement, 0.0, abs_tol=1e-12) else None
    else:
        alpha = 1.0 - (observed_disagreement / expected_disagreement)

    return {
        "alpha": alpha,
        "pairable_item_count": pairable_item_count,
        "rated_item_count": rated_item_count,
        "fully_shared_item_count": fully_shared_item_count,
        "category_count": len(category_totals),
    }


def choose_latest_agreement_run(runs: List[AgreementRunSnapshot]) -> AgreementRunSnapshot:
    """Choose the latest comparable run for a provider/model bucket."""
    return max(
        runs,
        key=lambda item: (
            item.timestamp_sort_key,
            item.timestamp,
            item.run_stem,
        ),
    )


def choose_best_accuracy_agreement_run(runs: List[AgreementRunSnapshot]) -> AgreementRunSnapshot:
    """Choose the highest-accuracy run for a provider/model bucket, falling back to latest."""
    best_accuracy_runs = [item for item in runs if item.accuracy is not None]
    if best_accuracy_runs:
        return max(
            best_accuracy_runs,
            key=lambda item: (
                item.accuracy if item.accuracy is not None else float("-inf"),
                item.timestamp_sort_key,
                item.timestamp,
                item.run_stem,
            ),
        )
    return choose_latest_agreement_run(runs)


def select_cross_model_representatives(
    comparable_runs: List[AgreementRunSnapshot],
    policy: str,
) -> List[AgreementRunSnapshot]:
    """Choose one representative run per provider/model for cross-model comparisons."""
    if policy not in AGREEMENT_CROSS_MODEL_POLICIES:
        return []

    runs_by_model: Dict[str, List[AgreementRunSnapshot]] = defaultdict(list)
    for item in comparable_runs:
        runs_by_model[item.model_key].append(item)

    if len(runs_by_model) < 2:
        return []

    representatives: List[AgreementRunSnapshot] = []
    for model_runs in runs_by_model.values():
        if policy == "best_accuracy":
            representatives.append(choose_best_accuracy_agreement_run(model_runs))
        else:
            representatives.append(choose_latest_agreement_run(model_runs))

    return sorted(
        representatives,
        key=lambda item: (
            item.provider.casefold(),
            item.model.casefold(),
            -item.timestamp_sort_key,
            item.run_stem,
        ),
    )


def get_agreement_group_task_name(runs: List[AgreementRunSnapshot]) -> str:
    """Prefer the newest non-empty task name seen inside a comparable group."""
    candidates = [item for item in runs if item.task_name]
    if not candidates:
        return ""
    return max(
        candidates,
        key=lambda item: (
            item.timestamp_sort_key,
            item.timestamp,
            len(item.task_name),
            item.run_stem,
        ),
    ).task_name


def get_agreement_group_tags_display(runs: List[AgreementRunSnapshot]) -> str:
    """Prefer the newest non-empty display tag string for the comparable group."""
    candidates = [item for item in runs if item.tags_display]
    if not candidates:
        return ""
    return max(
        candidates,
        key=lambda item: (
            item.timestamp_sort_key,
            item.timestamp,
            len(item.tags_display),
            item.run_stem,
        ),
    ).tags_display


def build_repeat_agreement_entry(
    comparable_key: Tuple[str, str],
    model_runs: List[AgreementRunSnapshot],
) -> Optional[Dict[str, Any]]:
    """Build a repeat-run agreement entry for one provider/model inside a comparable task group."""
    if len(model_runs) < 2:
        return None

    alpha_stats = compute_nominal_krippendorff_alpha(
        [item.prediction_by_id for item in model_runs]
    )
    if alpha_stats.get("alpha") is None:
        return None

    task_fingerprint, normalized_tag_key = comparable_key
    ordered_runs = sorted(
        model_runs,
        key=lambda item: (item.timestamp_sort_key, item.timestamp, item.run_stem),
        reverse=True,
    )
    return {
        "group_id": build_repeat_agreement_group_id(comparable_key, ordered_runs),
        "task_fingerprint": task_fingerprint,
        "normalized_tag_key": normalized_tag_key,
        "task_name_display": get_agreement_group_task_name(ordered_runs),
        "task_names_seen": sorted({item.task_name for item in ordered_runs if item.task_name}),
        "tags_display": get_agreement_group_tags_display(ordered_runs),
        "provider": ordered_runs[0].provider,
        "model": ordered_runs[0].model,
        "run_count": len(ordered_runs),
        "alpha_nominal": alpha_stats.get("alpha"),
        "pairable_item_count": alpha_stats.get("pairable_item_count"),
        "rated_item_count": alpha_stats.get("rated_item_count"),
        "fully_shared_item_count": alpha_stats.get("fully_shared_item_count"),
        "category_count": alpha_stats.get("category_count"),
        "run_stems": [item.run_stem for item in ordered_runs],
        "metrics_files": [item.metrics_file_name for item in ordered_runs],
        "timestamps": [item.timestamp for item in ordered_runs],
        "accuracies": [item.accuracy for item in ordered_runs],
    }


def build_repeat_agreement_group_id(
    comparable_key: Tuple[str, str],
    ordered_runs: List[AgreementRunSnapshot],
) -> str:
    """Return the stable repeat-run agreement group identifier."""
    task_fingerprint, normalized_tag_key = comparable_key
    group_id_seed = (
        f"repeat::{task_fingerprint}::{normalized_tag_key}::{ordered_runs[0].provider}::{ordered_runs[0].model}"
    )
    return hashlib.sha256(group_id_seed.encode("utf-8")).hexdigest()[:16]


def serialize_agreement_representative(item: AgreementRunSnapshot) -> Dict[str, Any]:
    """Serialize one run snapshot for agreement summary or clustering payloads."""
    return {
        "provider": item.provider,
        "model": item.model,
        "run_stem": item.run_stem,
        "metrics_file": item.metrics_file_name,
        "timestamp": item.timestamp,
        "accuracy": item.accuracy,
        "cohen_kappa": item.cohen_kappa,
    }


def build_cross_model_agreement_entry(
    comparable_key: Tuple[str, str],
    comparable_runs: List[AgreementRunSnapshot],
    policy: str,
) -> Optional[Dict[str, Any]]:
    """Build a cross-model agreement entry with one representative run per provider/model."""
    ordered_reps = select_cross_model_representatives(comparable_runs, policy)
    if len(ordered_reps) < 2:
        return None

    alpha_stats = compute_nominal_krippendorff_alpha([item.prediction_by_id for item in ordered_reps])
    if alpha_stats.get("alpha") is None:
        return None

    task_fingerprint, normalized_tag_key = comparable_key
    group_id_seed = f"cross::{policy}::{task_fingerprint}::{normalized_tag_key}"
    return {
        "group_id": hashlib.sha256(group_id_seed.encode("utf-8")).hexdigest()[:16],
        "representative_policy": policy,
        "task_fingerprint": task_fingerprint,
        "normalized_tag_key": normalized_tag_key,
        "task_name_display": get_agreement_group_task_name(comparable_runs),
        "task_names_seen": sorted({item.task_name for item in comparable_runs if item.task_name}),
        "tags_display": get_agreement_group_tags_display(comparable_runs),
        "model_count": len(ordered_reps),
        "alpha_nominal": alpha_stats.get("alpha"),
        "pairable_item_count": alpha_stats.get("pairable_item_count"),
        "rated_item_count": alpha_stats.get("rated_item_count"),
        "fully_shared_item_count": alpha_stats.get("fully_shared_item_count"),
        "category_count": alpha_stats.get("category_count"),
        "representative_run_stems": [item.run_stem for item in ordered_reps],
        "representatives": [serialize_agreement_representative(item) for item in ordered_reps],
    }


def compute_pairwise_prediction_distance(
    prediction_a: Dict[str, str],
    prediction_b: Dict[str, str],
) -> Dict[str, Any]:
    """Measure nominal disagreement between two runs over their overlapping rated items."""
    overlap_ids = sorted(set(prediction_a.keys()) & set(prediction_b.keys()))
    overlap_count = len(overlap_ids)
    if overlap_count <= 0:
        return {
            "distance": None,
            "overlap_count": 0,
            "agreement_count": 0,
            "disagreement_count": 0,
        }

    disagreement_count = sum(1 for example_id in overlap_ids if prediction_a[example_id] != prediction_b[example_id])
    agreement_count = overlap_count - disagreement_count
    return {
        "distance": float(disagreement_count) / float(overlap_count),
        "overlap_count": overlap_count,
        "agreement_count": agreement_count,
        "disagreement_count": disagreement_count,
    }


def compute_average_linkage_from_pairwise_distances(
    leaf_count: int,
    pairwise_distances: Dict[Tuple[int, int], float],
) -> Optional[List[List[Any]]]:
    """Build an average-linkage dendrogram from a leaf-distance matrix."""
    if leaf_count < 2:
        return []

    active_cluster_ids: List[int] = list(range(leaf_count))
    cluster_members: Dict[int, List[int]] = {cluster_id: [cluster_id] for cluster_id in active_cluster_ids}
    next_cluster_id = leaf_count
    linkage: List[List[Any]] = []

    def get_cluster_distance(left_cluster_id: int, right_cluster_id: int) -> Optional[float]:
        distances: List[float] = []
        for left_leaf in cluster_members.get(left_cluster_id, []):
            for right_leaf in cluster_members.get(right_cluster_id, []):
                key = (left_leaf, right_leaf) if left_leaf < right_leaf else (right_leaf, left_leaf)
                distance = pairwise_distances.get(key)
                if distance is None:
                    continue
                distances.append(distance)
        if not distances:
            return None
        return sum(distances) / float(len(distances))

    while len(active_cluster_ids) > 1:
        best_pair: Optional[Tuple[int, int]] = None
        best_sort_key: Optional[Tuple[float, int, int]] = None
        for left_index, left_cluster_id in enumerate(active_cluster_ids):
            for right_cluster_id in active_cluster_ids[left_index + 1 :]:
                distance = get_cluster_distance(left_cluster_id, right_cluster_id)
                if distance is None:
                    continue
                sort_key = (distance, min(left_cluster_id, right_cluster_id), max(left_cluster_id, right_cluster_id))
                if best_sort_key is None or sort_key < best_sort_key:
                    best_sort_key = sort_key
                    best_pair = (left_cluster_id, right_cluster_id)

        if best_pair is None or best_sort_key is None:
            return None

        left_cluster_id, right_cluster_id = best_pair
        merged_members = sorted(cluster_members[left_cluster_id] + cluster_members[right_cluster_id])
        linkage.append([left_cluster_id, right_cluster_id, best_sort_key[0], len(merged_members)])
        cluster_members[next_cluster_id] = merged_members
        active_cluster_ids = [
            cluster_id
            for cluster_id in active_cluster_ids
            if cluster_id not in {left_cluster_id, right_cluster_id}
        ]
        active_cluster_ids.append(next_cluster_id)
        next_cluster_id += 1

    return linkage


def build_agreement_pairwise_payload(
    ordered_runs: List[AgreementRunSnapshot],
    pairwise_cache: Optional[Dict[Tuple[str, str], Dict[str, Any]]] = None,
    *,
    cross_model_only: bool = False,
) -> Optional[Dict[str, Any]]:
    """Build privacy-safe pairwise distances for a fixed ordered run list."""
    pairwise_entries: List[Dict[str, Any]] = []
    comparable_pair_count = 0
    for left_index in range(len(ordered_runs)):
        for right_index in range(left_index + 1, len(ordered_runs)):
            left = ordered_runs[left_index]
            right = ordered_runs[right_index]
            if cross_model_only and left.model_key == right.model_key:
                continue
            cache_key = tuple(sorted((left.run_stem, right.run_stem)))
            pairwise_stats = pairwise_cache.get(cache_key) if pairwise_cache is not None else None
            if pairwise_stats is None:
                pairwise_stats = compute_pairwise_prediction_distance(left.prediction_by_id, right.prediction_by_id)
                if pairwise_cache is not None:
                    pairwise_cache[cache_key] = pairwise_stats
            distance = pairwise_stats.get("distance")
            if distance is not None:
                comparable_pair_count += 1
            pairwise_entries.append(
                {
                    "a": left_index,
                    "b": right_index,
                    "distance": distance,
                    "overlap_count": pairwise_stats.get("overlap_count"),
                    "agreement_count": pairwise_stats.get("agreement_count"),
                    "disagreement_count": pairwise_stats.get("disagreement_count"),
                }
            )

    if comparable_pair_count <= 0:
        return None

    return {
        "comparable_pair_count": comparable_pair_count,
        "representatives": [serialize_agreement_representative(item) for item in ordered_runs],
        "pairwise": pairwise_entries,
    }


def build_similarity_cluster_payload(
    ordered_runs: List[AgreementRunSnapshot],
    pairwise_cache: Optional[Dict[Tuple[str, str], Dict[str, Any]]] = None,
) -> Optional[Dict[str, Any]]:
    """Build a pairwise-distance and linkage payload for a fixed ordered run list."""
    payload = build_agreement_pairwise_payload(ordered_runs, pairwise_cache)
    if payload is None:
        return None
    distances = {
        (pair["a"], pair["b"]): float(pair["distance"])
        for pair in payload["pairwise"] if pair["distance"] is not None
    }
    linkage = compute_average_linkage_from_pairwise_distances(len(ordered_runs), distances)
    return {
        **payload,
        "linkage": linkage or [],
        "linkage_complete": bool(linkage) and len(linkage) == max(len(ordered_runs) - 1, 0),
    }


def build_repeat_cluster_entry(
    comparable_key: Tuple[str, str],
    model_runs: List[AgreementRunSnapshot],
    pairwise_cache: Optional[Dict[Tuple[str, str], Dict[str, Any]]] = None,
) -> Optional[Dict[str, Any]]:
    """Build a same-model repeat-run similarity payload for the dashboard."""
    if len(model_runs) < 2:
        return None

    ordered_runs = sorted(
        model_runs,
        key=lambda item: (item.timestamp_sort_key, item.timestamp, item.run_stem),
        reverse=True,
    )
    cluster_payload = build_similarity_cluster_payload(ordered_runs, pairwise_cache)
    if cluster_payload is None:
        return None

    task_fingerprint, normalized_tag_key = comparable_key
    return {
        "group_id": build_repeat_agreement_group_id(comparable_key, ordered_runs),
        "cluster_scope": "repeat",
        "task_fingerprint": task_fingerprint,
        "normalized_tag_key": normalized_tag_key,
        "task_name_display": get_agreement_group_task_name(ordered_runs),
        "task_names_seen": sorted({item.task_name for item in ordered_runs if item.task_name}),
        "tags_display": get_agreement_group_tags_display(ordered_runs),
        "provider": ordered_runs[0].provider,
        "model": ordered_runs[0].model,
        "run_count": len(ordered_runs),
        "run_stems": [item.run_stem for item in ordered_runs],
        "distance_metric": "nominal_disagreement_rate",
        "linkage_method": "average",
        **cluster_payload,
    }


def build_cross_model_cluster_entry(
    comparable_key: Tuple[str, str],
    comparable_runs: List[AgreementRunSnapshot],
    policy: str,
    pairwise_cache: Optional[Dict[Tuple[str, str], Dict[str, Any]]] = None,
) -> Optional[Dict[str, Any]]:
    """Build a cross-model similarity payload with pairwise distances and linkage."""
    ordered_reps = select_cross_model_representatives(comparable_runs, policy)
    if len(ordered_reps) < 2:
        return None

    cluster_payload = build_similarity_cluster_payload(ordered_reps, pairwise_cache)
    if cluster_payload is None:
        return None

    task_fingerprint, normalized_tag_key = comparable_key
    group_id_seed = f"cross::{policy}::{task_fingerprint}::{normalized_tag_key}"
    return {
        "group_id": hashlib.sha256(group_id_seed.encode("utf-8")).hexdigest()[:16],
        "cluster_scope": "cross_model",
        "representative_policy": policy,
        "task_fingerprint": task_fingerprint,
        "normalized_tag_key": normalized_tag_key,
        "task_name_display": get_agreement_group_task_name(comparable_runs),
        "task_names_seen": sorted({item.task_name for item in comparable_runs if item.task_name}),
        "tags_display": get_agreement_group_tags_display(comparable_runs),
        "model_count": len(ordered_reps),
        "distance_metric": "nominal_disagreement_rate",
        "linkage_method": "average",
        "representative_run_stems": [item.run_stem for item in ordered_reps],
        **cluster_payload,
    }


def build_all_run_agreement_entry(
    comparable_key: Tuple[str, str],
    comparable_runs: List[AgreementRunSnapshot],
    pairwise_cache: Optional[Dict[Tuple[str, str], Dict[str, Any]]] = None,
) -> Optional[Dict[str, Any]]:
    """Store cross-model run-pair distances for recomputing overall model similarity."""
    if len({item.model_key for item in comparable_runs}) < 2:
        return None
    ordered_runs = sorted(comparable_runs, key=lambda item: (item.model_key.casefold(), item.run_stem))
    payload = build_agreement_pairwise_payload(ordered_runs, pairwise_cache, cross_model_only=True)
    if payload is None:
        return None

    task_fingerprint, normalized_tag_key = comparable_key
    group_id_seed = f"all_runs::{task_fingerprint}::{normalized_tag_key}"
    return {
        "group_id": hashlib.sha256(group_id_seed.encode("utf-8")).hexdigest()[:16],
        "cluster_scope": "all_runs",
        "task_fingerprint": task_fingerprint,
        "normalized_tag_key": normalized_tag_key,
        "task_name_display": get_agreement_group_task_name(comparable_runs),
        "task_names_seen": sorted({item.task_name for item in comparable_runs if item.task_name}),
        "tags_display": get_agreement_group_tags_display(comparable_runs),
        "run_count": len(ordered_runs),
        "distance_metric": "nominal_disagreement_rate",
        **payload,
    }


def build_agreement_summary_payload(runs: List[AgreementRunSnapshot]) -> Dict[str, Any]:
    """Aggregate repeat-run and cross-model agreement summaries for the dashboard."""
    comparable_groups: Dict[Tuple[str, str], List[AgreementRunSnapshot]] = defaultdict(list)
    for item in runs:
        comparable_groups[(item.task_fingerprint, item.normalized_tag_key)].append(item)

    repeat_groups: List[Dict[str, Any]] = []
    cross_model_groups: Dict[str, List[Dict[str, Any]]] = {
        policy: [] for policy in AGREEMENT_CROSS_MODEL_POLICIES
    }

    for comparable_key, comparable_runs in comparable_groups.items():
        runs_by_model: Dict[str, List[AgreementRunSnapshot]] = defaultdict(list)
        for item in comparable_runs:
            runs_by_model[item.model_key].append(item)

        for model_runs in runs_by_model.values():
            repeat_entry = build_repeat_agreement_entry(comparable_key, model_runs)
            if repeat_entry is not None:
                repeat_groups.append(repeat_entry)

        for policy in AGREEMENT_CROSS_MODEL_POLICIES:
            cross_entry = build_cross_model_agreement_entry(comparable_key, comparable_runs, policy)
            if cross_entry is not None:
                cross_model_groups[policy].append(cross_entry)

    repeat_groups.sort(
        key=lambda item: (
            -(
                item.get("alpha_nominal")
                if item.get("alpha_nominal") is not None
                else float("-inf")
            ),
            str(item.get("task_name_display") or "").casefold(),
            str(item.get("provider") or "").casefold(),
            str(item.get("model") or "").casefold(),
        )
    )
    for policy in AGREEMENT_CROSS_MODEL_POLICIES:
        cross_model_groups[policy].sort(
            key=lambda item: (
                -(
                    item.get("alpha_nominal")
                    if item.get("alpha_nominal") is not None
                    else float("-inf")
                ),
                str(item.get("task_name_display") or "").casefold(),
                str(item.get("tags_display") or "").casefold(),
            )
        )

    return {
        "version": AGREEMENT_SUMMARY_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "run_count": len(runs),
        "repeat_groups": repeat_groups,
        "cross_model": cross_model_groups,
    }


def build_agreement_clusters_payload(runs: List[AgreementRunSnapshot]) -> Dict[str, Any]:
    """Aggregate repeat-run and cross-model similarity trees for the dashboard."""
    comparable_groups: Dict[Tuple[str, str], List[AgreementRunSnapshot]] = defaultdict(list)
    for item in runs:
        comparable_groups[(item.task_fingerprint, item.normalized_tag_key)].append(item)

    repeat_groups: List[Dict[str, Any]] = []
    cross_model_groups: Dict[str, List[Dict[str, Any]]] = {
        policy: [] for policy in AGREEMENT_CROSS_MODEL_POLICIES
    }
    all_run_groups: List[Dict[str, Any]] = []

    for comparable_key, comparable_runs in comparable_groups.items():
        pairwise_cache: Dict[Tuple[str, str], Dict[str, Any]] = {}
        runs_by_model: Dict[str, List[AgreementRunSnapshot]] = defaultdict(list)
        for item in comparable_runs:
            runs_by_model[item.model_key].append(item)

        for model_runs in runs_by_model.values():
            cluster_entry = build_repeat_cluster_entry(comparable_key, model_runs, pairwise_cache)
            if cluster_entry is not None:
                repeat_groups.append(cluster_entry)

        for policy in AGREEMENT_CROSS_MODEL_POLICIES:
            cluster_entry = build_cross_model_cluster_entry(comparable_key, comparable_runs, policy, pairwise_cache)
            if cluster_entry is not None:
                cross_model_groups[policy].append(cluster_entry)
        all_run_entry = build_all_run_agreement_entry(comparable_key, comparable_runs, pairwise_cache)
        if all_run_entry is not None:
            all_run_groups.append(all_run_entry)

    repeat_groups.sort(
        key=lambda item: (
            str(item.get("task_name_display") or "").casefold(),
            str(item.get("tags_display") or "").casefold(),
            str(item.get("provider") or "").casefold(),
            str(item.get("model") or "").casefold(),
            -int(item.get("run_count") or 0),
        )
    )
    for policy in AGREEMENT_CROSS_MODEL_POLICIES:
        cross_model_groups[policy].sort(
            key=lambda item: (
                str(item.get("task_name_display") or "").casefold(),
                str(item.get("tags_display") or "").casefold(),
                -int(item.get("model_count") or 0),
            )
        )
    all_run_groups.sort(key=lambda item: (item["task_name_display"].casefold(), item["normalized_tag_key"], item["group_id"]))

    return {
        "version": AGREEMENT_SUMMARY_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "run_count": len(runs),
        "repeat_groups": repeat_groups,
        "cross_model": cross_model_groups,
        "all_runs": all_run_groups,
    }


def refresh_agreement_summary() -> str:
    """Rebuild the published agreement summary from all available metrics/output artifacts."""
    ensure_data_layout()
    snapshots: List[AgreementRunSnapshot] = []
    for entry in sorted(os.listdir(DEFAULT_METRICS_DIR)):
        if not entry.lower().endswith("_metrics.json"):
            continue
        metrics_path = os.path.join(DEFAULT_METRICS_DIR, entry)
        snapshot = load_agreement_run_snapshot(metrics_path)
        if snapshot is not None:
            snapshots.append(snapshot)

    summary_payload = build_agreement_summary_payload(snapshots)
    clusters_payload = build_agreement_clusters_payload(snapshots)
    summary_path = os.path.join(DEFAULT_METRICS_DIR, AGREEMENT_SUMMARY_FILENAME)
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(summary_payload, handle, indent=2, ensure_ascii=False)
    clusters_path = os.path.join(DEFAULT_METRICS_DIR, AGREEMENT_CLUSTERS_FILENAME)
    with open(clusters_path, "w", encoding="utf-8") as handle:
        json.dump(clusters_payload, handle, indent=2, ensure_ascii=False)

    logging.info(
        "Refreshed agreement summary at %s and clustering at %s (%d repeat groups, %d repeat trees, %d latest cross-model groups, %d best-accuracy cross-model groups, %d latest trees, %d best-accuracy trees).",
        summary_path,
        clusters_path,
        len(summary_payload.get("repeat_groups", [])),
        len(clusters_payload.get("repeat_groups", [])),
        len(((summary_payload.get("cross_model") or {}).get("latest") or [])),
        len(((summary_payload.get("cross_model") or {}).get("best_accuracy") or [])),
        len(((clusters_payload.get("cross_model") or {}).get("latest") or [])),
        len(((clusters_payload.get("cross_model") or {}).get("best_accuracy") or [])),
    )
    return summary_path


def refresh_agreement_summary_best_effort(reason: str) -> None:
    """Update collection-level dashboard artifacts without failing the run."""
    try:
        refresh_agreement_summary()
    except Exception as exc:
        logging.warning("Unable to refresh agreement summary after %s: %s", reason, exc)
    try:
        generate_metrics_catalogue(DEFAULT_METRICS_DIR)
    except Exception as exc:
        logging.warning("Unable to refresh metrics catalogue after %s: %s", reason, exc)


def is_unclassified_prediction_label(label: Optional[str]) -> bool:
    """Return True when a prediction label should be treated as unclassified."""
    return str(label or "").strip().casefold() == "unclassified"


def log_unclassified_resume_hint(
    output_path: str,
    predictions: Dict[str, Prediction],
    reprompt_unclassified: bool = False,
) -> None:
    """Warn when an output still contains unclassified predictions and suggest a resume command."""
    total_predictions = len(predictions)
    if total_predictions <= 0:
        return
    unclassified_count = sum(
        1 for prediction in predictions.values() if is_unclassified_prediction_label(prediction.label)
    )
    if unclassified_count <= 0:
        return

    resume_command = render_cli_command(
        [
            "python",
            "benchmark_agent.py",
            "--resume",
            "--output",
            output_path,
            "--repeat_unclassified",
        ]
    )
    unclassified_share = (float(unclassified_count) / float(total_predictions)) * 100.0
    if reprompt_unclassified:
        logging.warning(
            "Run finished with %d/%d prediction(s) still labeled 'unclassified' (%.1f%%). "
            "If you want the script to keep retrying those rows automatically, rerun: %s",
            unclassified_count,
            total_predictions,
            unclassified_share,
            resume_command,
        )
    else:
        logging.warning(
            "Run finished with %d/%d prediction(s) labeled 'unclassified' (%.1f%%). "
            "To automatically retry those rows until they resolve or stabilize, rerun: %s",
            unclassified_count,
            total_predictions,
            unclassified_share,
            resume_command,
        )


def remove_output_rows_by_id(output_path: str, ids_to_remove: set[str]) -> int:
    """Remove rows whose ID is in ids_to_remove from an output CSV in-place."""
    if not ids_to_remove:
        return 0

    temp_path = f"{output_path}.tmp"
    removed_rows = 0
    try:
        with open(output_path, "r", encoding="utf-8-sig", newline="") as source_handle:
            reader = csv.DictReader(source_handle, delimiter=";")
            fieldnames = [name for name in (reader.fieldnames or []) if name]
            if not fieldnames:
                return 0
            id_column = resolve_column_name(build_case_insensitive_column_lookup(fieldnames, output_path), "ID")
            if not id_column:
                return 0

            with open(temp_path, "w", encoding="utf-8", newline="") as target_handle:
                writer = csv.DictWriter(target_handle, fieldnames=fieldnames, delimiter=";")
                writer.writeheader()
                for row in reader:
                    example_id = row_text_value(row, id_column)
                    if example_id and example_id in ids_to_remove:
                        removed_rows += 1
                        continue
                    writer.writerow({name: row.get(name, "") for name in fieldnames})

        os.replace(temp_path, output_path)
        return removed_rows
    finally:
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass


def read_truth_labels_from_output(path: str) -> Tuple[Dict[str, Optional[str]], bool]:
    """Load truth labels from an existing output CSV keyed by ID."""
    labels: Dict[str, Optional[str]] = {}
    with open_input_csv(path) as handle:
        reader = csv.DictReader(handle, delimiter=";", strict=True)
        fieldnames = [name for name in (reader.fieldnames or []) if name]
        if not fieldnames:
            return labels, False
        require_csv_columns(fieldnames, path, ("ID",))
        column_lookup = build_case_insensitive_column_lookup(fieldnames, path)

        id_column = resolve_column_name(column_lookup, "ID")

        truth_column = resolve_column_name(column_lookup, "truth")
        has_truth_column = truth_column is not None
        for row_index, row in enumerate(reader, start=2):
            example_id = row_text_value(row, id_column)
            if not example_id:
                logging.warning("Ignoring truth row %d in %s because ID is empty.", row_index, path)
                continue

            truth_text = row_text_value(row, truth_column) if has_truth_column else ""
            if example_id in labels:
                logging.warning(
                    "Duplicate ID %s in truth column of %s; keeping last occurrence.",
                    example_id,
                    path,
                )
            labels[example_id] = truth_text or None
    return labels, has_truth_column


def collect_unclassified_output_state(output_path: str) -> Tuple[set[str], bool]:
    """Return remaining unclassified IDs and whether all of them match truth='unclassified'."""
    _, predictions, _, _, _ = load_existing_output_predictions(output_path)
    unclassified_ids = {
        example_id
        for example_id, prediction in predictions.items()
        if is_unclassified_prediction_label(prediction.label)
    }
    if not unclassified_ids:
        return set(), False

    truth_by_id, has_truth_column = read_truth_labels_from_output(output_path)
    if not has_truth_column:
        return unclassified_ids, False

    return unclassified_ids, all(
        is_unclassified_prediction_label(truth_by_id.get(example_id))
        for example_id in unclassified_ids
    )


def read_label_file(path: str) -> Dict[str, str]:
    """Load labels from a semicolon-delimited CSV file keyed by ID."""
    labels: Dict[str, str] = {}
    with open_input_csv(path) as handle:
        reader = csv.DictReader(handle, delimiter=";", strict=True)
        fieldnames = require_csv_columns(reader.fieldnames or [], path, ("ID", "truth"))
        column_lookup = build_case_insensitive_column_lookup(fieldnames, path)

        id_column = resolve_column_name(column_lookup, "ID")
        truth_column = resolve_column_name(column_lookup, "truth")
        for row in reader:
            example_id = row_text_value(row, id_column)
            truth = row_text_value(row, truth_column)
            if not example_id:
                logging.warning("Skipping label row with empty ID.")
                continue
            labels[example_id] = truth
    return labels


def merge_labels(examples: List[Example], labels: Optional[Dict[str, str]]) -> None:
    """Attach labels from a dictionary to the examples in-place."""
    if not labels:
        return
    missing = []
    for example in examples:
        if example.example_id in labels:
            example.truth = labels[example.example_id]
        else:
            missing.append(example.example_id)
    if missing:
        logging.warning("No label found for %d example(s): %s", len(missing), missing[:5])


def extract_model_details_from_log_records(
    log_records: Iterable[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Extract run-level model metadata from prompt-log records when available."""
    latest_model_details: Optional[Dict[str, Any]] = None
    versions_by_key: Dict[str, set[str]] = defaultdict(set)
    observed_models: set[str] = set()
    codex_applied_efforts: set[str] = set()
    for record in log_records:
        if not isinstance(record, dict):
            continue
        if record.get("record_type") == "run_metadata":
            model_details = record.get("model_details")
            if isinstance(model_details, dict):
                latest_model_details = sanitize_model_details_for_metrics(model_details)
                version_key = SUBSCRIPTION_VERSION_KEYS.get(model_details.get("provider"))
                version = model_details.get(version_key) if version_key else None
                if isinstance(version, str) and version:
                    versions_by_key[version_key].add(version)
        attempts = record.get("attempts")
        if (
            latest_model_details
            and latest_model_details.get("provider") in SUBSCRIPTION_PROVIDERS
            and isinstance(attempts, list)
        ):
            for attempt in attempts:
                response = attempt.get("response") if isinstance(attempt, dict) else None
                if not isinstance(response, dict):
                    continue
                observed = response.get("model_observed")
                if isinstance(observed, str) and observed:
                    observed_models.add(observed)
                if latest_model_details["provider"] == CODEX_PROVIDER:
                    usage = response.get("usage_metadata")
                    codex_usage = usage.get("codex") if isinstance(usage, dict) else None
                    effort = codex_usage.get("reasoning_effort") if isinstance(codex_usage, dict) else None
                    if effort in CODEX_REASONING_EFFORTS:
                        codex_applied_efforts.add(effort)
    if latest_model_details:
        version_key = SUBSCRIPTION_VERSION_KEYS.get(latest_model_details.get("provider"))
        if version_key:
            latest_model_details[f"{version_key}s"] = sorted(versions_by_key[version_key])
            if len(observed_models) == 1:
                latest_model_details["model_observed"] = next(iter(observed_models))
            elif observed_models:
                latest_model_details["models_observed"] = sorted(observed_models)
        if codex_applied_efforts:
            latest_model_details["codex_reasoning_efforts"] = sorted(codex_applied_efforts)
    return latest_model_details


def select_few_shot_examples(
    examples: List[Example],
    target_id: str,
    count: int,
) -> List[Example]:
    """Return up to `count` labeled examples excluding the current target."""
    if count <= 0:
        return []
    context: List[Example] = []
    for example in examples:
        if example.truth is None or example.example_id == target_id:
            continue
        context.append(example)
        if len(context) >= count:
            break
    return context


def select_few_shot_examples_for_batch(
    examples: List[Example],
    target_ids: Iterable[str],
    count: int,
) -> List[Example]:
    """Return labeled demonstrations without leaking any batched target."""
    if count <= 0:
        return []
    excluded = set(target_ids)
    context: List[Example] = []
    for example in examples:
        if example.truth is None or example.example_id in excluded:
            continue
        context.append(example)
        if len(context) >= count:
            break
    return context


# --------------------------- OpenAI Client --------------------------------- #


def prepare_openai_explicit_cache_messages(
    messages: List[Dict[str, Any]],
    *,
    content_type: str = "text",
) -> Tuple[List[Dict[str, Any]], bool]:
    """Mark the end of the static system/developer prefix for explicit caching."""
    prepared = copy.deepcopy(messages)
    for message in reversed(prepared):
        if str(message.get("role") or "").strip().lower() not in {"system", "developer"}:
            continue
        content = message.get("content")
        if isinstance(content, str):
            message["content"] = [
                {
                    "type": content_type,
                    "text": content,
                    "prompt_cache_breakpoint": {"mode": "explicit"},
                }
            ]
            return prepared, True
        if isinstance(content, list):
            for block in reversed(content):
                if not isinstance(block, dict) or not isinstance(block.get("text"), str):
                    continue
                block["prompt_cache_breakpoint"] = {"mode": "explicit"}
                if not block.get("type"):
                    block["type"] = content_type
                return prepared, True
        break
    return prepared, False


def _messages_have_openai_cache_breakpoint(messages: Any) -> bool:
    if not isinstance(messages, list):
        return False
    for message in messages:
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if (
                isinstance(block, dict)
                and isinstance(block.get("prompt_cache_breakpoint"), dict)
                and block["prompt_cache_breakpoint"].get("mode") == "explicit"
            ):
                return True
    return False


def _strip_openai_cache_breakpoints(messages: Any) -> bool:
    removed = False
    if not isinstance(messages, list):
        return removed
    for message in messages:
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if isinstance(block, dict) and "prompt_cache_breakpoint" in block:
                block.pop("prompt_cache_breakpoint", None)
                removed = True
    return removed


def prepare_openrouter_cache_control_messages(
    messages: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], bool]:
    """Mark the stable system/developer prefix for OpenRouter explicit caching."""
    prepared = copy.deepcopy(messages)
    for message in reversed(prepared):
        if str(message.get("role") or "").strip().lower() not in {"system", "developer"}:
            continue
        content = message.get("content")
        if isinstance(content, str):
            message["content"] = [
                {
                    "type": "text",
                    "text": content,
                    "cache_control": {"type": "ephemeral"},
                }
            ]
            return prepared, True
        if isinstance(content, list):
            for block in reversed(content):
                if not isinstance(block, dict) or not isinstance(block.get("text"), str):
                    continue
                block["cache_control"] = {"type": "ephemeral"}
                if not block.get("type"):
                    block["type"] = "text"
                return prepared, True
        break
    return prepared, False


def _messages_have_openrouter_cache_control(messages: Any) -> bool:
    if not isinstance(messages, list):
        return False
    return any(
        isinstance(block, dict)
        and isinstance(block.get("cache_control"), dict)
        and block["cache_control"].get("type") == "ephemeral"
        for message in messages
        if isinstance(message, dict) and isinstance(message.get("content"), list)
        for block in message["content"]
    )


def _strip_openrouter_cache_controls(messages: Any) -> bool:
    removed = False
    if not isinstance(messages, list):
        return removed
    for message in messages:
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, list):
            continue
        for block in content:
            if isinstance(block, dict) and "cache_control" in block:
                block.pop("cache_control", None)
                removed = True
    return removed


JEV_PROVIDERS = frozenset({"requesty", "openrouter"})
EINFRA_D3_FLASH_MODEL = "vllm-sr-d3-flash"
EINFRA_D3_MAX_CHOICES = 255


def is_jev_model(model: Optional[str]) -> bool:
    model_id = str(model or "").strip().lower()
    return model_id.startswith("typesafe/jev-") or model_id == "~typesafe/jev-latest"


def is_einfra_d3_model(model: Optional[str]) -> bool:
    return str(model or "").strip().lower() == EINFRA_D3_FLASH_MODEL


def decision_model_name(model: Optional[str]) -> Optional[str]:
    if is_jev_model(model):
        return "Jev"
    if is_einfra_d3_model(model):
        return EINFRA_D3_FLASH_MODEL
    return None


def validate_decision_provider(model_name: Optional[str], provider: str) -> None:
    if model_name is None:
        raise ValueError("Choice questions require a supported decision model.")
    if model_name == "Jev" and provider not in JEV_PROVIDERS:
        raise ValueError("Jev requires --provider requesty or --provider openrouter.")
    if model_name == EINFRA_D3_FLASH_MODEL and provider != "e-infra":
        raise ValueError(f"{model_name} requires --provider e-infra.")


def decode_decision_criteria(encoded: str) -> Dict[str, str]:
    """Decode an explicit choice inventory without consulting evaluation labels."""
    if not encoded:
        raise ValueError("Supply --decision_criteria_b64 with at least two choices.")

    def unique_pairs(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
        result: Dict[str, Any] = {}
        for key, value in pairs:
            key = key.strip()
            if key in result:
                raise ValueError(f"Duplicate choice label: {key!r}")
            result[key] = value
        return result

    try:
        criteria = json.loads(base64.b64decode(encoded, validate=True).decode("utf-8"),
                              object_pairs_hook=unique_pairs)
    except (ValueError, UnicodeError) as exc:
        raise ValueError(f"Invalid decision criteria: {exc}") from exc
    if not isinstance(criteria, dict) or len(criteria) < 2:
        raise ValueError("Decision criteria must contain at least two choices.")
    if any(not key or not isinstance(value, str) or not value.strip()
           for key, value in criteria.items()):
        raise ValueError("Each choice needs a nonempty label and description.")
    return {key: value.strip() for key, value in criteria.items()}


class DecisionAnswerValidationError(ValueError):
    """An invalid answer to a configured choice question."""


class JevAnswerValidationError(DecisionAnswerValidationError):
    """A Jev response does not satisfy the configured choice contract."""


def parse_decision_answer(raw: str, criteria: Dict[str, str], model_name: str) -> Dict[str, Any]:
    error_type = JevAnswerValidationError if model_name == "Jev" else DecisionAnswerValidationError
    response = extract_json_object(raw)
    answers = response.get("answers", response)
    answer = answers.get("classification") if isinstance(answers, dict) else None
    if not isinstance(answer, dict) or answer.get("type") != "choice":
        raise error_type(f"Malformed {model_name} classification answer.")
    label = answer.get("choice")
    probabilities = answer.get("probabilities")
    if not isinstance(label, str) or label not in criteria or not isinstance(probabilities, dict):
        raise error_type(f"{model_name} returned an unknown choice or missing probabilities.")
    if set(probabilities) != set(criteria) or any(
        isinstance(value, bool) or not isinstance(value, (int, float))
        or not math.isfinite(value) or not 0 <= value <= 1
        for value in probabilities.values()
    ):
        raise error_type(f"{model_name} returned an invalid probability distribution.")
    total = math.fsum(probabilities.values())
    # Include the 0.99/1.01 boundaries despite binary floating-point rounding.
    if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=0.01 + 1e-12):
        raise error_type(
            f"{model_name} returned an invalid probability distribution (sum={total:.12g}; expected 1 +/- 0.01)."
        )
    return {"label": label, "confidence": probabilities[label], "explanation": "",
            "decision": answer}


def parse_jev_answer(raw: str, criteria: Dict[str, str]) -> Dict[str, Any]:
    return parse_decision_answer(raw, criteria, "Jev")


def build_system_one_request(
    model: str, state: str, decision_format: Dict[str, Any]
) -> Dict[str, Any]:
    return {"model": model.strip(), "state": state, "questions": decision_format["questions"]}


class RequestPacing:
    """Space request starts across the workers sharing a connector."""

    def __init__(self, request_interval_ms: int) -> None:
        self._min_request_interval_seconds = max(0, request_interval_ms) / 1000.0
        self._pacing_lock = threading.Lock()
        self._last_request_started_at: Optional[float] = None

    def _throttle_request_if_needed(self) -> None:
        if self._min_request_interval_seconds <= 0:
            return
        with self._pacing_lock:
            if self._last_request_started_at is not None:
                elapsed = time.perf_counter() - self._last_request_started_at
                remaining = self._min_request_interval_seconds - elapsed
                if remaining > 0:
                    logging.debug("Request pacing active; sleeping %.3fs.", remaining)
                    time.sleep(remaining)
            self._last_request_started_at = time.perf_counter()


class ClaudeCodeConnector(RequestPacing):
    """Adapt Claude Code replies to the benchmark's completion contract."""

    def __init__(
        self,
        installation: ClaudeCodeInstallation,
        request_interval_ms: int,
        request_timeout_seconds: Optional[float],
    ) -> None:
        super().__init__(request_interval_ms)
        self.installation = installation
        self.request_timeout_seconds = (
            request_timeout_seconds if request_timeout_seconds and request_timeout_seconds > 0 else None
        )
        self._stop_error: Optional[Tuple[str, str]] = None

    def complete(
        self,
        *,
        model: str,
        messages: List[Dict[str, Any]],
        effort: Optional[str],
        **_other_controls: Any,
    ) -> CompletionResult:
        if len(messages) < 2 or messages[0].get("role") != "system" or any(
            item.get("role") != "user" for item in messages[1:]
        ):
            raise ClaudeCodeRunStopped(
                "claude_code_request_rejected", "Claude Code needs a system prompt followed by user text."
            )
        if self._stop_error is None:
            self._throttle_request_if_needed()
        stop_error = self._stop_error
        if stop_error is not None:
            raise ClaudeCodeRunStopped(*stop_error)

        try:
            reply = run_claude_code(
                self.installation,
                model,
                messages[0]["content"],
                "\n\n".join(item["content"] for item in messages[1:]),
                effort,
                self.request_timeout_seconds,
            )
        except ClaudeCodeRunStopped as exc:
            self._stop_error = (exc.reason, str(exc))
            raise

        usage = dict(reply.usage)
        prompt_tokens = usage.get("input_tokens")
        if prompt_tokens is not None:
            prompt_tokens += (
                usage.get("cache_read_input_tokens", 0) + usage.get("cache_creation_input_tokens", 0)
            )
            usage["prompt_tokens"] = prompt_tokens
        completion_tokens = usage.get("output_tokens")
        total_tokens = None
        if prompt_tokens is not None and completion_tokens is not None:
            total_tokens = prompt_tokens + completion_tokens
            usage["total_tokens"] = total_tokens
        effort_control = {"effort": effort} if effort else {}
        return CompletionResult(
            text=reply.text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            usage_metadata={"usage": usage} if usage else None,
            request_controls_requested=effort_control,
            request_controls_sent=dict(effort_control),
            model_observed=reply.model,
        )


class CodexConnector(RequestPacing):
    """Run each classification in a new local Codex thread."""

    def __init__(
        self, installation: CodexInstallation, request_interval_ms: int,
        request_timeout_seconds: Optional[float],
    ) -> None:
        super().__init__(request_interval_ms)
        self.installation = installation
        self.request_timeout_seconds = (
            request_timeout_seconds if request_timeout_seconds and request_timeout_seconds > 0 else None
        )
        self._stop_error: Optional[Tuple[str, str]] = None

    def complete(
        self,
        *,
        model: str,
        messages: List[Dict[str, Any]],
        reasoning_effort: Optional[str],
        output_schema: Dict[str, Any],
        **_other_controls: Any,
    ) -> CompletionResult:
        if len(messages) < 2 or messages[0].get("role") != "system" or any(
            item.get("role") != "user" for item in messages[1:]
        ):
            raise CodexRunStopped("codex_request_rejected", "Codex needs a system prompt followed by user text.")
        if self._stop_error is None:
            self._throttle_request_if_needed()
        if self._stop_error is not None:
            raise CodexRunStopped(*self._stop_error)
        try:
            reply = run_codex(
                self.installation, model, messages[0]["content"],
                "\n\n".join(item["content"] for item in messages[1:]),
                reasoning_effort, output_schema, self.request_timeout_seconds,
            )
        except CodexRunStopped as exc:
            self._stop_error = (exc.reason, str(exc))
            raise
        control = {"reasoning_effort": reasoning_effort} if reasoning_effort else {}
        return CompletionResult(
            text=reply.text,
            prompt_tokens=reply.usage.get("prompt_tokens"),
            completion_tokens=reply.usage.get("completion_tokens"),
            total_tokens=reply.usage.get("total_tokens"),
            usage_metadata={"usage": reply.usage, "codex": {"reasoning_effort": reply.reasoning_effort}},
            request_controls_requested=control,
            request_controls_sent=dict(control),
            model_observed=reply.model,
        )


class AntigravityConnector(RequestPacing):
    """Run each classification in a new Antigravity CLI conversation."""

    def __init__(
        self, installation: AntigravityInstallation, request_interval_ms: int,
        request_timeout_seconds: Optional[float],
    ) -> None:
        super().__init__(request_interval_ms)
        self.installation = installation
        self.request_timeout_seconds = (
            request_timeout_seconds if request_timeout_seconds and request_timeout_seconds > 0 else None
        )
        self._stop_error: Optional[Tuple[str, str]] = None

    def complete(
        self,
        *,
        model: str,
        messages: List[Dict[str, Any]],
        effort: Optional[str],
        output_schema: Dict[str, Any],
        **_other_controls: Any,
    ) -> CompletionResult:
        if len(messages) < 2 or messages[0].get("role") != "system" or any(
            item.get("role") != "user" for item in messages[1:]
        ):
            raise AntigravityRunStopped(
                "antigravity_request_rejected", "Antigravity needs a system prompt followed by user text."
            )
        if self._stop_error is None:
            self._throttle_request_if_needed()
        if self._stop_error is not None:
            raise AntigravityRunStopped(*self._stop_error)
        try:
            reply = run_antigravity(
                self.installation, model, messages[0]["content"],
                "\n\n".join(item["content"] for item in messages[1:]),
                effort, output_schema, self.request_timeout_seconds,
            )
        except AntigravityRunStopped as exc:
            self._stop_error = (exc.reason, str(exc))
            raise
        controls = {"effort": effort} if effort else {}
        return CompletionResult(
            text=reply.text,
            prompt_tokens=reply.usage.get("input_tokens"),
            completion_tokens=reply.usage.get("output_tokens"),
            total_tokens=reply.usage.get("total_tokens"),
            usage_metadata={"usage": reply.usage} if reply.usage else None,
            request_controls_requested=controls,
            request_controls_sent=dict(controls),
            model_observed=reply.model,
        )


class OpenAIConnector(RequestPacing):
    """Thin wrapper supporting both legacy and modern OpenAI Python SDKs."""

    def __init__(
        self,
        api_key: str,
        base_url: Optional[str] = None,
        provider: str = "openai",
        request_interval_ms: int = 0,
        request_timeout_seconds: Optional[float] = DEFAULT_REQUEST_TIMEOUT_SECONDS,
        access_token_provider: Optional[AccessTokenProvider] = None,
    ) -> None:
        super().__init__(request_interval_ms)
        self.client_type: str
        self._provider = (provider or "openai").strip().lower()
        self._api_base = base_url
        self.decision_criteria: Optional[Dict[str, str]] = None
        self._chat_incompatible_models: set[str] = set()
        self._chat_unsupported_params: Dict[str, set[str]] = {}
        self._responses_unsupported_params: Dict[str, set[str]] = {}
        self._logged_vertex_model_normalizations: set[str] = set()
        self._state_lock = threading.RLock()
        self._auth_lock = threading.Lock()
        parsed_timeout: Optional[float] = None
        if request_timeout_seconds is not None:
            try:
                parsed_timeout = float(request_timeout_seconds)
            except (TypeError, ValueError):
                parsed_timeout = DEFAULT_REQUEST_TIMEOUT_SECONDS
            if parsed_timeout <= 0:
                parsed_timeout = None
        self._request_timeout_seconds = parsed_timeout
        self._access_token_provider = access_token_provider
        self._current_api_key = api_key
        try:
            from openai import OpenAI

            # Newer SDK (>= 1.0)
            kwargs: Dict[str, Any] = {"api_key": self._current_api_key}
            if base_url:
                kwargs["base_url"] = base_url
            if self._request_timeout_seconds is not None:
                kwargs["timeout"] = self._request_timeout_seconds
            # Keep retry policy centralized in classify_example so backoff behavior
            # is deterministic across providers (not SDK-version dependent).
            kwargs["max_retries"] = 0
            self._client = OpenAI(**kwargs)
            if hasattr(self._client, "chat") and hasattr(self._client.chat, "completions"):
                self.client_type = "chat_v1"
            elif hasattr(self._client, "responses"):
                self.client_type = "responses_v1"
            else:
                raise RuntimeError("Unsupported OpenAI client configuration.")
        except ImportError:
            try:
                import openai  # type: ignore

                openai.api_key = self._current_api_key
                if base_url:
                    if hasattr(openai, "base_url"):
                        openai.base_url = base_url  # type: ignore[attr-defined]
                    openai.api_base = base_url  # type: ignore[attr-defined]
                self._client = openai
                self.client_type = "legacy"
            except ImportError as exc:
                raise RuntimeError(
                    "OpenAI Python SDK not installed. Install `openai` package."
                ) from exc

    def _apply_api_key_to_client(self, api_key: str) -> None:
        self._current_api_key = api_key
        if self.client_type in {"chat_v1", "responses_v1"}:
            try:
                setattr(self._client, "api_key", api_key)
            except Exception:  # noqa: BLE001
                logging.debug("Unable to set api_key dynamically on OpenAI client instance.")
        elif self.client_type == "legacy":
            self._client.api_key = api_key

    @property
    def request_timeout_seconds(self) -> Optional[float]:
        """Configured per-request timeout in seconds, or None when disabled."""
        return self._request_timeout_seconds

    def _refresh_access_token_if_needed(self, force_refresh: bool = False) -> None:
        if self._access_token_provider is None:
            return
        with self._auth_lock:
            token = self._access_token_provider.get_token(force_refresh=force_refresh)
            if token != self._current_api_key:
                self._apply_api_key_to_client(token)

    def _normalize_model_for_provider(self, model: str) -> str:
        """Normalize provider-specific model aliases into API-accepted identifiers."""
        return normalize_model_for_provider(self._provider, model)

    def _complete_system_one(self, endpoint: str, request: Dict[str, Any]) -> CompletionResult:
        if self.client_type == "legacy":
            raise ValueError(f"Decision requests on {self._provider} require a current OpenAI Python SDK.")
        # The SDK's response decoder needs key/value types for dictionaries.
        response = self._client.post(endpoint, cast_to=Dict[str, Any], body=request)
        if not isinstance(response, dict):
            if self._provider == "openrouter":
                raise JevAnswerValidationError("Malformed OpenRouter Decisions response.")
            raise DecisionAnswerValidationError("Malformed e-INFRA System One response.")
        usage = response.get("usage")
        usage = usage if isinstance(usage, dict) else {}
        input_tokens = parse_optional_int(usage.get("input_tokens"))
        output_tokens = parse_optional_int(usage.get("output_tokens"))
        observed_model = response.get("model")
        return CompletionResult(
            text=json.dumps(response, ensure_ascii=False),
            prompt_tokens=input_tokens,
            completion_tokens=output_tokens,
            total_tokens=(
                input_tokens + output_tokens
                if input_tokens is not None and output_tokens is not None else None
            ),
            usage_metadata={"usage": usage} if usage else None,
            model_observed=observed_model if isinstance(observed_model, str) else None,
        )

    def complete(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        temperature: Optional[float],
        top_p: Optional[float],
        top_k: Optional[int],
        verbosity: Optional[str],
        service_tier: Optional[str],
        include_logprobs: bool,
        reasoning_effort: Optional[str],
        thinking_level: Optional[str],
        effort: Optional[str],
        prompt_cache_key: Optional[str],
        gemini_cached_content: Optional[str],
        requesty_auto_cache: Optional[bool],
        openai_cache_breakpoint: bool = False,
        openrouter_cache_control: bool = False,
        decision_format: Optional[Dict[str, Any]] = None,
    ) -> CompletionResult:
        """Dispatch a completion or decision request and return the result."""
        if decision_format is not None:
            validate_decision_provider(decision_model_name(model), self._provider)
            if self._provider == "requesty" and self.client_type != "chat_v1":
                raise ValueError("Jev requires a current SDK with Chat Completions support.")
            self._refresh_access_token_if_needed()
            self._throttle_request_if_needed()
            endpoint = system_one_endpoint(self._provider, model, getattr(self, "_api_base", None))
            if endpoint:
                request = build_system_one_request(
                    self._normalize_model_for_provider(model), messages[0]["content"], decision_format
                )
                return self._complete_system_one(endpoint, request)
            request = {"model": model, "messages": messages, "response_format": decision_format}
            if self._request_timeout_seconds is not None:
                request["timeout"] = self._request_timeout_seconds
            response = self._client.chat.completions.create(**request)
            if not response.choices or not response.choices[0].message.content:
                raise ValueError("Malformed Jev completion: missing answer.")
            usage = response.usage
            return CompletionResult(
                text=response.choices[0].message.content,
                prompt_tokens=getattr(usage, "prompt_tokens", None),
                completion_tokens=getattr(usage, "completion_tokens", None),
                total_tokens=getattr(usage, "total_tokens", None),
                usage_metadata={"usage": usage.model_dump()} if usage is not None else None,
            )
        # Top-k is not currently supported in OpenAI Chat API; we log and ignore.
        if top_k is not None:
            logging.debug("top_k is not supported by OpenAI Chat API; ignoring value %s.", top_k)
        request_model = self._normalize_model_for_provider(model)
        if self._provider == "vertex" and request_model != str(model or "").strip():
            normalization_key = f"{model}=>{request_model}"
            with self._state_lock:
                if normalization_key not in self._logged_vertex_model_normalizations:
                    logging.info(
                        "Vertex model alias normalized from %s to %s for OpenAPI requests.",
                        model,
                        request_model,
                    )
                    self._logged_vertex_model_normalizations.add(normalization_key)
        model_key = request_model.strip().lower()
        normalized_prompt_cache_key = (
            str(prompt_cache_key).strip() if prompt_cache_key is not None else ""
        ) or None
        normalized_gemini_cached_content = (
            str(gemini_cached_content).strip() if gemini_cached_content is not None else ""
        ) or None
        normalized_requesty_auto_cache: Optional[bool] = None
        if isinstance(requesty_auto_cache, bool):
            normalized_requesty_auto_cache = requesty_auto_cache
        elif requesty_auto_cache is not None:
            normalized_requesty_auto_cache = str(requesty_auto_cache).strip().lower() in {
                "1",
                "true",
                "yes",
                "on",
            }
        is_gemini_target = self._provider == "google" or "gemini" in model_key
        is_requesty_target = self._provider == "requesty"
        requested_controls: Dict[str, str] = {}
        rejected_controls: Dict[str, str] = {}

        if reasoning_effort:
            requested_controls["reasoning_effort"] = reasoning_effort
        if thinking_level:
            requested_controls["thinking_level"] = thinking_level
        if effort:
            requested_controls["effort"] = effort
        if verbosity:
            requested_controls["verbosity"] = verbosity
        if service_tier and service_tier != "standard":
            requested_controls["service_tier"] = service_tier
        if normalized_prompt_cache_key:
            requested_controls["prompt_cache_key"] = normalized_prompt_cache_key
        if openai_cache_breakpoint:
            requested_controls["openai_cache_breakpoint"] = "explicit"
        if openrouter_cache_control:
            requested_controls["openrouter_cache_control"] = "ephemeral"
        if normalized_gemini_cached_content and is_gemini_target:
            requested_controls["gemini_cached_content"] = normalized_gemini_cached_content
        if normalized_requesty_auto_cache is not None and is_requesty_target:
            requested_controls["requesty_auto_cache"] = (
                "true" if normalized_requesty_auto_cache else "false"
            )

        def control_key_for_param(param_name: str) -> Optional[str]:
            mapping = {
                "reasoning": "reasoning_effort",
                "reasoning_effort": "reasoning_effort",
                "thinkingLevel": "thinking_level",
                "thinking_level": "thinking_level",
                "thinking_config": "thinking_level",
                "google_thinking_config": "thinking_level",
                "effort": "effort",
                "verbosity": "verbosity",
                "service_tier": "service_tier",
                "prompt_cache_key": "prompt_cache_key",
                "prompt_cache_options": "openai_cache_breakpoint",
                "prompt_cache_breakpoint": "openai_cache_breakpoint",
                "cache_control": "openrouter_cache_control",
                "cached_content": "gemini_cached_content",
                "gemini_cached_content": "gemini_cached_content",
                "google_cached_content": "gemini_cached_content",
                "requesty_auto_cache": "requesty_auto_cache",
                "requesty.autocache": "requesty_auto_cache",
                "requesty.auto_cache": "requesty_auto_cache",
                "text_verbosity": "verbosity",
            }
            return mapping.get(param_name)

        def mark_control_rejected(param_name: str, reason: str) -> None:
            control_key = control_key_for_param(param_name)
            if not control_key:
                return
            if control_key in requested_controls:
                rejected_controls[control_key] = reason

        def normalize_unsupported_parameter(name: Optional[str]) -> Optional[str]:
            if not isinstance(name, str):
                return None
            normalized = name.strip().lower().replace("-", "_").replace(".", "_")
            alias_map = {
                "servicetier": "service_tier",
                "service_tier": "service_tier",
                "topp": "top_p",
                "top_p": "top_p",
                "temperature": "temperature",
                "verbosity": "verbosity",
                "text_verbosity": "verbosity",
                "reasoning": "reasoning",
                "reasoning_effort": "reasoning_effort",
                "thinkinglevel": "thinkingLevel",
                "thinking_level": "thinkingLevel",
                "thinkingconfig": "thinkingLevel",
                "thinking_config": "thinkingLevel",
                "google_thinking_config": "thinkingLevel",
                "effort": "effort",
                "toplogprobs": "top_logprobs",
                "top_logprobs": "top_logprobs",
                "logprobs": "logprobs",
                "promptcachekey": "prompt_cache_key",
                "prompt_cache_key": "prompt_cache_key",
                "promptcacheoptions": "prompt_cache_options",
                "prompt_cache_options": "prompt_cache_options",
                "promptcachebreakpoint": "prompt_cache_breakpoint",
                "prompt_cache_breakpoint": "prompt_cache_breakpoint",
                "cachecontrol": "cache_control",
                "cache_control": "cache_control",
                "cachedcontent": "cached_content",
                "cached_content": "cached_content",
                "google_cached_content": "cached_content",
                "requestyautocache": "requesty_auto_cache",
                "requesty_auto_cache": "requesty_auto_cache",
                "requesty_autocache": "requesty_auto_cache",
            }
            if normalized in alias_map:
                return alias_map[normalized]
            if "thinking" in normalized and "level" in normalized:
                return "thinkingLevel"
            if "reasoning" in normalized and "effort" in normalized:
                return "reasoning_effort"
            return normalized or None

        def extract_error_text(exc: Exception) -> str:
            error_message = getattr(exc, "message", None)
            if error_message is None and hasattr(exc, "error"):
                error_payload = getattr(exc, "error")
                if isinstance(error_payload, dict):
                    error_message = error_payload.get("message")
                else:
                    error_message = getattr(error_payload, "message", None)
            return str(error_message or exc)

        def warn_logprob_retry(exc: Exception) -> None:
            status_code = getattr(exc, "status_code", None) or getattr(exc, "http_status", None) or getattr(exc, "status", None)
            text = extract_error_text(exc)
            if isinstance(status_code, str) and status_code.isdigit():
                status_code = int(status_code)
            if status_code == 403 or "403" in text:
                logging.warning(
                    "The API rejected the logprobs request with HTTP 403. This model or service tier likely does not support token log probabilities; retrying without logprobs. Details: %s",
                    text,
                )
            else:
                logging.debug("Logprobs unavailable for this client (%s); retrying without logprobs.", exc)

        def should_retry_with_responses(exc: Exception) -> bool:
            text = extract_error_text(exc).lower()
            return any(
                marker in text
                for marker in (
                    "not a chat model",
                    "not supported in the v1/chat/completions endpoint",
                    "did you mean to use v1/completions",
                    "use v1/completions",
                    "use the responses api",
                )
            )

        def extract_unsupported_parameter(exc: Exception) -> Optional[str]:
            param = getattr(exc, "param", None)
            error_message = getattr(exc, "message", None)
            body = getattr(exc, "body", None)

            payload_items: List[Dict[str, Any]] = []
            if isinstance(body, dict):
                payload_items.append(body)
            elif isinstance(body, list):
                payload_items.extend(item for item in body if isinstance(item, dict))

            for payload_item in payload_items:
                error_payload = payload_item.get("error")
                if isinstance(error_payload, dict):
                    if error_message is None:
                        error_message = error_payload.get("message")
                    if not param:
                        param = error_payload.get("param")

            if error_message is None and hasattr(exc, "error"):
                error_payload = getattr(exc, "error")
                if isinstance(error_payload, dict):
                    error_message = error_payload.get("message")
                    if not param:
                        param = error_payload.get("param")
                else:
                    error_message = getattr(error_payload, "message", None)
                    if not param:
                        param = getattr(error_payload, "param", None)

            if isinstance(param, str):
                normalized = normalize_unsupported_parameter(param)
                if normalized:
                    return normalized

            text = str(error_message or exc)
            patterns = (
                r"unsupported parameter:\s*['`\"]?([a-zA-Z0-9_.-]+)['`\"]?",
                r"unknown name\s*['`\"]([a-zA-Z0-9_.-]+)['`\"]\s*:\s*cannot find field",
                r"unrecognized request argument supplied:\s*['`\"]?([a-zA-Z0-9_.-]+)['`\"]?",
                r"unexpected keyword argument\s*['`\"]([a-zA-Z0-9_.-]+)['`\"]",
            )
            for pattern in patterns:
                match = re.search(pattern, text, flags=re.IGNORECASE)
                if match:
                    return normalize_unsupported_parameter(match.group(1))
            return None

        def infer_known_unsupported_parameter(exc: Exception) -> Optional[str]:
            text = extract_error_text(exc).lower()
            if "service_tier" in text or "service tier" in text or "service-tier" in text:
                if any(marker in text for marker in ("unsupported", "unknown", "unrecognized", "invalid")):
                    return "service_tier"
            if "top_p" in text or "top p" in text or "top-p" in text:
                if any(marker in text for marker in ("unsupported", "unknown", "unrecognized", "invalid", "not supported", "not allowed")):
                    return "top_p"
            if "temperature" in text:
                if any(marker in text for marker in ("unsupported", "unknown", "unrecognized", "invalid", "not supported", "not allowed")):
                    return "temperature"
            if "verbosity" in text:
                if any(marker in text for marker in ("unsupported", "unknown", "unrecognized", "invalid", "not supported", "not allowed")):
                    return "verbosity"
            if "reasoning_effort" in text or "reasoning effort" in text:
                if any(marker in text for marker in ("unsupported", "unknown", "unrecognized", "invalid", "not supported", "not allowed")):
                    return "reasoning_effort"
            if "reasoning" in text:
                if any(marker in text for marker in ("unsupported", "unknown", "unrecognized", "invalid", "not supported", "not allowed")):
                    return "reasoning"
            if (
                "thinkinglevel" in text
                or "thinking level" in text
                or "thinking_level" in text
                or "thinking_config" in text
            ):
                if any(marker in text for marker in ("unsupported", "unknown", "unrecognized", "invalid", "not supported", "not allowed")):
                    return "thinkingLevel"
            if "effort" in text:
                if any(marker in text for marker in ("unsupported", "unknown", "unrecognized", "invalid", "not supported", "not allowed")):
                    return "effort"
            if "top_logprobs" in text or "top logprobs" in text:
                if any(marker in text for marker in ("unsupported", "unknown", "unrecognized", "invalid")):
                    return "top_logprobs"
            if "logprobs" in text:
                if any(marker in text for marker in ("unsupported", "unknown", "unrecognized", "invalid", "not allowed")):
                    return "logprobs"
            if "prompt_cache_key" in text or "prompt cache key" in text:
                if any(marker in text for marker in ("unsupported", "unknown", "unrecognized", "invalid", "not allowed")):
                    return "prompt_cache_key"
            if (
                "prompt_cache_options" in text
                or "prompt cache options" in text
                or "prompt_cache_breakpoint" in text
                or "prompt cache breakpoint" in text
            ):
                if any(marker in text for marker in ("unsupported", "unknown", "unrecognized", "invalid", "not allowed")):
                    return (
                        "prompt_cache_breakpoint"
                        if "breakpoint" in text
                        else "prompt_cache_options"
                    )
            if "cache_control" in text or "cache control" in text:
                if any(marker in text for marker in ("unsupported", "unknown", "unrecognized", "invalid", "not allowed")):
                    return "cache_control"
            if "cached_content" in text or "cached content" in text:
                if any(marker in text for marker in ("unsupported", "unknown", "unrecognized", "invalid", "not allowed")):
                    return "cached_content"
            if ("requesty" in text and ("auto_cache" in text or "auto cache" in text or "autocache" in text)):
                if any(marker in text for marker in ("unsupported", "unknown", "unrecognized", "invalid", "not allowed")):
                    return "requesty_auto_cache"
            return None

        def apply_reasoning_controls(request_args: Dict[str, Any]) -> None:
            extra_body: Dict[str, Any] = {}
            existing_extra = request_args.get("extra_body")
            if isinstance(existing_extra, dict):
                extra_body.update(existing_extra)
            if reasoning_effort:
                if is_gemini_target:
                    request_args["reasoning_effort"] = reasoning_effort
                else:
                    extra_body["reasoning"] = {"effort": reasoning_effort}
            if thinking_level:
                if is_gemini_target:
                    # Google-specific params must be nested under extra_body["extra_body"]["google"]
                    # so they appear as {"extra_body": {"google": {...}}} in the HTTP request body.
                    # thinking_level should be expressed via google.thinking_config, not reasoning_effort.
                    gemini_inner = extra_body.get("extra_body")
                    if not isinstance(gemini_inner, dict):
                        gemini_inner = {}
                    google_payload = gemini_inner.get("google")
                    if not isinstance(google_payload, dict):
                        google_payload = {}
                    thinking_config = google_payload.get("thinking_config")
                    if not isinstance(thinking_config, dict):
                        thinking_config = {}
                    thinking_config["thinking_level"] = thinking_level
                    google_payload["thinking_config"] = thinking_config
                    gemini_inner["google"] = google_payload
                    extra_body["extra_body"] = gemini_inner
                else:
                    extra_body["thinkingLevel"] = thinking_level
            if effort:
                extra_body["effort"] = effort
            if normalized_gemini_cached_content and is_gemini_target:
                # Google-specific params must be nested under extra_body["extra_body"]["google"]
                # so they appear as {"extra_body": {"google": {...}}} in the HTTP request body.
                gemini_inner = extra_body.get("extra_body")
                if not isinstance(gemini_inner, dict):
                    gemini_inner = {}
                google_payload = gemini_inner.get("google")
                if not isinstance(google_payload, dict):
                    google_payload = {}
                google_payload["cached_content"] = normalized_gemini_cached_content
                gemini_inner["google"] = google_payload
                extra_body["extra_body"] = gemini_inner
            if extra_body:
                request_args["extra_body"] = extra_body

        def apply_requesty_controls(request_args: Dict[str, Any]) -> None:
            if not is_requesty_target or normalized_requesty_auto_cache is None:
                return
            extra_body: Dict[str, Any] = {}
            existing_extra = request_args.get("extra_body")
            if isinstance(existing_extra, dict):
                extra_body.update(existing_extra)
            requesty_payload = extra_body.get("requesty")
            if not isinstance(requesty_payload, dict):
                requesty_payload = {}
            requesty_payload["auto_cache"] = bool(normalized_requesty_auto_cache)
            extra_body["requesty"] = requesty_payload
            request_args["extra_body"] = extra_body

        def apply_openai_cache_controls(request_args: Dict[str, Any]) -> None:
            if not openai_cache_breakpoint:
                return
            request_messages = request_args.get("messages", request_args.get("input"))
            if not _messages_have_openai_cache_breakpoint(request_messages):
                rejected_controls["openai_cache_breakpoint"] = "missing_system_or_developer_prefix"
                return
            extra_body: Dict[str, Any] = {}
            existing_extra = request_args.get("extra_body")
            if isinstance(existing_extra, dict):
                extra_body.update(existing_extra)
            extra_body["prompt_cache_options"] = {
                "mode": "explicit",
                "ttl": "30m",
            }
            request_args["extra_body"] = extra_body

        def validate_openrouter_cache_control(request_args: Dict[str, Any]) -> None:
            if not openrouter_cache_control:
                return
            request_messages = request_args.get("messages", request_args.get("input"))
            if not _messages_have_openrouter_cache_control(request_messages):
                rejected_controls["openrouter_cache_control"] = (
                    "missing_system_or_developer_prefix"
                )

        def remove_request_parameter(request_args: Dict[str, Any], param_name: str) -> bool:
            removed = False
            if param_name == "reasoning":
                if "reasoning_effort" in request_args:
                    request_args.pop("reasoning_effort", None)
                    removed = True
            if param_name == "reasoning_effort":
                if "reasoning" in request_args:
                    request_args.pop("reasoning", None)
                    removed = True
            if param_name == "verbosity":
                if "verbosity" in request_args:
                    request_args.pop("verbosity", None)
                    removed = True
            if param_name in request_args:
                request_args.pop(param_name, None)
                removed = True
            extra_body = request_args.get("extra_body")
            if isinstance(extra_body, dict) and param_name in extra_body:
                extra_body.pop(param_name, None)
                removed = True
            if isinstance(extra_body, dict):
                if param_name in {"prompt_cache_options", "prompt_cache_breakpoint"}:
                    if "prompt_cache_options" in extra_body:
                        extra_body.pop("prompt_cache_options", None)
                        removed = True
                    for message_key in ("messages", "input"):
                        if _strip_openai_cache_breakpoints(request_args.get(message_key)):
                            removed = True
                if param_name in {"thinkingLevel", "thinking_level", "thinking_config", "google_thinking_config"}:
                    gemini_inner = extra_body.get("extra_body")
                    if isinstance(gemini_inner, dict):
                        google_payload = gemini_inner.get("google")
                        if isinstance(google_payload, dict):
                            thinking_cfg = google_payload.get("thinking_config")
                            if isinstance(thinking_cfg, dict) and "thinking_level" in thinking_cfg:
                                thinking_cfg.pop("thinking_level", None)
                                removed = True
                                if not thinking_cfg:
                                    google_payload.pop("thinking_config", None)
                                if not google_payload:
                                    gemini_inner.pop("google", None)
                                if not gemini_inner:
                                    extra_body.pop("extra_body", None)
                if param_name in {"cached_content", "gemini_cached_content", "google_cached_content"}:
                    gemini_inner = extra_body.get("extra_body")
                    if isinstance(gemini_inner, dict):
                        google_payload = gemini_inner.get("google")
                        if isinstance(google_payload, dict) and "cached_content" in google_payload:
                            google_payload.pop("cached_content", None)
                            removed = True
                            if not google_payload:
                                gemini_inner.pop("google", None)
                            if not gemini_inner:
                                extra_body.pop("extra_body", None)
                if param_name in {"reasoning", "reasoning_effort"}:
                    if "reasoning" in extra_body:
                        extra_body.pop("reasoning", None)
                        removed = True
                if param_name in {"requesty_auto_cache", "requesty.autocache", "requesty.auto_cache"}:
                    requesty_payload = extra_body.get("requesty")
                    if isinstance(requesty_payload, dict) and "auto_cache" in requesty_payload:
                        requesty_payload.pop("auto_cache", None)
                        removed = True
                        if not requesty_payload:
                            extra_body.pop("requesty", None)
                if not extra_body:
                    request_args.pop("extra_body", None)
            if param_name == "cache_control":
                for message_key in ("messages", "input"):
                    if _strip_openrouter_cache_controls(request_args.get(message_key)):
                        removed = True
            text_payload = request_args.get("text")
            if isinstance(text_payload, dict):
                if param_name in {"verbosity", "text", "text_verbosity"}:
                    if "verbosity" in text_payload:
                        text_payload.pop("verbosity", None)
                        removed = True
                    if not text_payload:
                        request_args.pop("text", None)
            elif param_name == "text" and "text" in request_args:
                request_args.pop("text", None)
                removed = True
            return removed

        def collect_sent_controls(request_args: Dict[str, Any]) -> Dict[str, str]:
            sent: Dict[str, str] = {}

            if request_args.get("reasoning_effort") is not None:
                sent["reasoning_effort"] = str(request_args["reasoning_effort"])

            reasoning_payload = request_args.get("reasoning")
            if isinstance(reasoning_payload, dict):
                effort_value = reasoning_payload.get("effort")
                if effort_value is not None:
                    sent["reasoning_effort"] = str(effort_value)
            elif reasoning_payload is not None:
                sent["reasoning_effort"] = str(reasoning_payload)

            if request_args.get("thinkingLevel") is not None:
                sent["thinking_level"] = str(request_args["thinkingLevel"])

            if request_args.get("effort") is not None:
                sent["effort"] = str(request_args["effort"])

            if request_args.get("verbosity") is not None:
                sent["verbosity"] = str(request_args["verbosity"])
            if request_args.get("service_tier") is not None:
                sent["service_tier"] = str(request_args["service_tier"])
            if request_args.get("prompt_cache_key") is not None:
                sent["prompt_cache_key"] = str(request_args["prompt_cache_key"])
            if request_args.get("cached_content") is not None:
                sent["gemini_cached_content"] = str(request_args["cached_content"])
            request_messages = request_args.get("messages", request_args.get("input"))
            if _messages_have_openrouter_cache_control(request_messages):
                sent["openrouter_cache_control"] = "ephemeral"

            extra_body = request_args.get("extra_body")
            if isinstance(extra_body, dict):
                prompt_cache_options = extra_body.get("prompt_cache_options")
                request_messages = request_args.get("messages", request_args.get("input"))
                if (
                    isinstance(prompt_cache_options, dict)
                    and prompt_cache_options.get("mode") == "explicit"
                    and _messages_have_openai_cache_breakpoint(request_messages)
                ):
                    sent["openai_cache_breakpoint"] = "explicit"
                extra_reasoning = extra_body.get("reasoning")
                if isinstance(extra_reasoning, dict):
                    effort_value = extra_reasoning.get("effort")
                    if effort_value is not None:
                        sent["reasoning_effort"] = str(effort_value)
                elif extra_reasoning is not None:
                    sent["reasoning_effort"] = str(extra_reasoning)

                if extra_body.get("thinkingLevel") is not None:
                    sent["thinking_level"] = str(extra_body["thinkingLevel"])
                top_level_thinking_cfg = extra_body.get("thinking_config")
                if isinstance(top_level_thinking_cfg, dict) and top_level_thinking_cfg.get("thinking_level") is not None:
                    sent["thinking_level"] = str(top_level_thinking_cfg["thinking_level"])
                if extra_body.get("cached_content") is not None:
                    sent["gemini_cached_content"] = str(extra_body["cached_content"])
                requesty_payload = extra_body.get("requesty")
                if isinstance(requesty_payload, dict) and requesty_payload.get("auto_cache") is not None:
                    sent["requesty_auto_cache"] = (
                        "true" if bool(requesty_payload["auto_cache"]) else "false"
                    )

                gemini_inner = extra_body.get("extra_body")
                if isinstance(gemini_inner, dict):
                    google_payload = gemini_inner.get("google")
                    if isinstance(google_payload, dict):
                        thinking_cfg = google_payload.get("thinking_config")
                        if isinstance(thinking_cfg, dict) and thinking_cfg.get("thinking_level") is not None:
                            sent["thinking_level"] = str(thinking_cfg["thinking_level"])
                        if google_payload.get("cached_content") is not None:
                            sent["gemini_cached_content"] = str(google_payload["cached_content"])

                if extra_body.get("effort") is not None:
                    sent["effort"] = str(extra_body["effort"])

            text_payload = request_args.get("text")
            if isinstance(text_payload, dict):
                if text_payload.get("verbosity") is not None:
                    sent["verbosity"] = str(text_payload["verbosity"])

            return sent

        def finalize_control_state(
            request_args: Dict[str, Any],
        ) -> Tuple[Dict[str, str], Dict[str, str]]:
            sent_controls = collect_sent_controls(request_args)
            # Rejections can be recorded on an earlier failed attempt and then recovered
            # by retrying with an alternate representation. Strict acceptance should apply
            # to the final successful payload only.
            final_rejected_controls = {
                key: reason
                for key, reason in rejected_controls.items()
                if key not in sent_controls
            }
            return sent_controls, final_rejected_controls

        def collect_logprobs(logprobs_obj: Any) -> Optional[List[Dict[str, Any]]]:
            entries: List[Dict[str, Any]] = []
            if not logprobs_obj:
                return None
            content_attr = getattr(logprobs_obj, "content", None)
            if content_attr:
                for item in content_attr:
                    entries.append(
                        {
                            "token": getattr(item, "token", None),
                            "logprob": getattr(item, "logprob", None),
                            "top_logprobs": [
                                {
                                    "token": getattr(candidate, "token", None),
                                    "logprob": getattr(candidate, "logprob", None),
                                }
                                for candidate in getattr(item, "top_logprobs", []) or []
                            ],
                        }
                    )
                return entries
            if isinstance(logprobs_obj, dict):
                content = logprobs_obj.get("content") or logprobs_obj.get("tokens")
                if content:
                    for item in content:
                        if isinstance(item, dict):
                            entries.append(
                                {
                                    "token": item.get("token") or item.get("text"),
                                    "logprob": item.get("logprob"),
                                    "top_logprobs": item.get("top_logprobs"),
                                }
                            )
                    return entries
            return None

        def usage_metric(usage_obj: Any, key: str) -> Optional[int]:
            if not usage_obj:
                return None
            candidate_keys = [key]
            if key == "prompt_tokens":
                candidate_keys.append("input_tokens")
            elif key == "completion_tokens":
                candidate_keys.append("output_tokens")

            for candidate_key in candidate_keys:
                if isinstance(usage_obj, dict):
                    value = usage_obj.get(candidate_key)
                else:
                    value = getattr(usage_obj, candidate_key, None)
                if isinstance(value, int) and not isinstance(value, bool):
                    return int(value)
            return None

        def serialize_usage_payload(value: Any) -> Any:
            if value is None or isinstance(value, (str, int, float, bool)):
                return value
            if isinstance(value, dict):
                serialized: Dict[str, Any] = {}
                for raw_key, raw_value in value.items():
                    if raw_value is None:
                        continue
                    serialized[str(raw_key)] = serialize_usage_payload(raw_value)
                return serialized
            if isinstance(value, (list, tuple)):
                serialized_items = [
                    serialize_usage_payload(item) for item in value if item is not None
                ]
                return serialized_items
            for method_name in ("model_dump", "to_dict", "dict"):
                method = getattr(value, method_name, None)
                if callable(method):
                    try:
                        dumped = method()
                    except TypeError:
                        continue
                    except Exception:
                        continue
                    return serialize_usage_payload(dumped)
            value_dict = getattr(value, "__dict__", None)
            if isinstance(value_dict, dict):
                return serialize_usage_payload(value_dict)
            return str(value)

        def collect_usage_metadata(response_obj: Any, usage_obj: Any) -> Optional[Dict[str, Any]]:
            usage_payload = serialize_usage_payload(usage_obj)
            usage_metadata_obj: Any = None

            def read_field(value: Any, *keys: str) -> Any:
                if value is None:
                    return None
                for key in keys:
                    if isinstance(value, dict):
                        if key in value and value.get(key) is not None:
                            return value.get(key)
                        continue
                    attr_value = getattr(value, key, None)
                    if attr_value is not None:
                        return attr_value
                    model_extra = getattr(value, "model_extra", None)
                    if isinstance(model_extra, dict) and model_extra.get(key) is not None:
                        return model_extra.get(key)
                return None

            usage_metadata_obj = read_field(response_obj, "usage_metadata", "usageMetadata")
            if usage_metadata_obj is None:
                usage_metadata_obj = read_field(usage_payload, "usage_metadata", "usageMetadata")
            usage_metadata_payload = serialize_usage_payload(usage_metadata_obj)

            metadata: Dict[str, Any] = {}
            if isinstance(usage_payload, dict) and usage_payload:
                metadata["usage"] = usage_payload
            if isinstance(usage_metadata_payload, dict) and usage_metadata_payload:
                metadata["usage_metadata"] = usage_metadata_payload

            served_service_tier = read_field(response_obj, "service_tier", "serviceTier")
            if served_service_tier is None:
                served_service_tier = read_field(
                    usage_payload,
                    "service_tier",
                    "serviceTier",
                )
            if served_service_tier is not None:
                metadata["service_tier"] = str(served_service_tier)

            cache_discount = read_field(response_obj, "cache_discount", "cacheDiscount")
            if cache_discount is not None:
                metadata["cache_discount"] = serialize_usage_payload(cache_discount)

            # Capture any remaining model_extra fields from the response that were not
            # already extracted as usage_metadata above.  This ensures provider-specific
            # extensions (e.g. Gemini's usageMetadata, thoughtsTokenCount, etc.) are
            # preserved in the log even if their key names differ from what read_field
            # searches for, making the data available for compute_usage_metadata_summary.
            response_model_extra = getattr(response_obj, "model_extra", None)
            if isinstance(response_model_extra, dict):
                already_used = {
                    "usage_metadata",
                    "usageMetadata",
                    "service_tier",
                    "serviceTier",
                    "cache_discount",
                    "cacheDiscount",
                }
                extra_fields: Dict[str, Any] = {}
                for key, val in response_model_extra.items():
                    if key in already_used or val is None:
                        continue
                    serialized = serialize_usage_payload(val)
                    if serialized is not None and serialized != {} and serialized != []:
                        extra_fields[key] = serialized
                if extra_fields:
                    metadata["response_extra"] = extra_fields

            return metadata or None

        def read_api_field(value: Any, key: str) -> Any:
            if value is None:
                return None
            if isinstance(value, dict):
                return value.get(key)
            attr_value = getattr(value, key, None)
            if attr_value is not None:
                return attr_value
            model_extra = getattr(value, "model_extra", None)
            if isinstance(model_extra, dict):
                return model_extra.get(key)
            return None

        def extract_text_content(content_obj: Any) -> str:
            if content_obj is None:
                return ""
            if isinstance(content_obj, str):
                return content_obj
            if isinstance(content_obj, list):
                chunks: List[str] = []
                for item in content_obj:
                    segment_text = read_api_field(item, "text")
                    if segment_text is None:
                        segment_text = read_api_field(item, "output_text")
                    if segment_text is None and isinstance(item, str):
                        segment_text = item
                    if segment_text is not None:
                        chunks.append(str(segment_text))
                return "".join(chunks)
            return str(content_obj)

        def format_chat_response_diagnostic(
            response_obj: Any,
            first_choice_obj: Any = None,
            choices_count: Optional[int] = None,
        ) -> str:
            if choices_count is None:
                raw_choices = read_api_field(response_obj, "choices")
                if isinstance(raw_choices, list):
                    choices_count = len(raw_choices)
            return (
                f"id={read_api_field(response_obj, 'id')!r}, "
                f"model={read_api_field(response_obj, 'model')!r}, "
                f"choices_count={choices_count if choices_count is not None else 'unknown'}, "
                f"finish_reason={read_api_field(first_choice_obj, 'finish_reason')!r}"
            )

        def extract_chat_completion_text_and_logprobs(
            response_obj: Any,
        ) -> Tuple[str, Optional[List[Dict[str, Any]]]]:
            choices_obj = read_api_field(response_obj, "choices")
            if not isinstance(choices_obj, list):
                raise ValueError(
                    "Malformed chat completion response: 'choices' is missing or not a list "
                    f"({format_chat_response_diagnostic(response_obj)})."
                )
            if not choices_obj:
                raise ValueError(
                    "Malformed chat completion response: 'choices' is empty "
                    f"({format_chat_response_diagnostic(response_obj, choices_count=0)})."
                )

            first_choice = choices_obj[0]
            message_obj = read_api_field(first_choice, "message")
            message_content_obj = (
                read_api_field(message_obj, "content") if message_obj is not None else None
            )
            if message_content_obj is None:
                message_content_obj = read_api_field(first_choice, "text")
            message_text = extract_text_content(message_content_obj)
            if not message_text.strip():
                raise ValueError(
                    "Malformed chat completion response: first choice contains no textual content "
                    f"({format_chat_response_diagnostic(response_obj, first_choice, len(choices_obj))})."
                )

            token_logprobs = collect_logprobs(read_api_field(first_choice, "logprobs"))
            return message_text, token_logprobs

        def complete_with_responses_api() -> CompletionResult:
            response_messages = messages
            if openai_cache_breakpoint:
                response_messages = copy.deepcopy(messages)
                for message in response_messages:
                    content = message.get("content") if isinstance(message, dict) else None
                    if not isinstance(content, list):
                        continue
                    for block in content:
                        if (
                            isinstance(block, dict)
                            and "prompt_cache_breakpoint" in block
                            and block.get("type") == "text"
                        ):
                            block["type"] = "input_text"
            request_args = {
                "model": request_model,
                "input": response_messages,
            }
            if self._request_timeout_seconds is not None:
                request_args["timeout"] = self._request_timeout_seconds
            if include_logprobs:
                request_args["logprobs"] = True
            if temperature is not None:
                request_args["temperature"] = temperature
            if top_p is not None:
                request_args["top_p"] = top_p
            if verbosity:
                text_payload = request_args.get("text")
                if not isinstance(text_payload, dict):
                    text_payload = {}
                text_payload["verbosity"] = verbosity
                request_args["text"] = text_payload
            if service_tier and service_tier != "standard":
                request_args["service_tier"] = service_tier
            if normalized_prompt_cache_key:
                request_args["prompt_cache_key"] = normalized_prompt_cache_key
            apply_reasoning_controls(request_args)
            apply_requesty_controls(request_args)
            apply_openai_cache_controls(request_args)
            validate_openrouter_cache_control(request_args)
            with self._state_lock:
                known_responses_unsupported = set(
                    self._responses_unsupported_params.get(model_key, set())
                )
            for unsupported in known_responses_unsupported:
                if remove_request_parameter(request_args, unsupported):
                    mark_control_rejected(unsupported, "previously_rejected")

            while True:
                try:
                    self._refresh_access_token_if_needed()
                    self._throttle_request_if_needed()
                    response = self._client.responses.create(**request_args)
                    break
                except Exception as exc:  # noqa: BLE001
                    unsupported_param = extract_unsupported_parameter(exc) or infer_known_unsupported_parameter(exc)
                    if unsupported_param in {"model", "input", "messages"}:
                        raise
                    if unsupported_param and remove_request_parameter(request_args, unsupported_param):
                        with self._state_lock:
                            self._responses_unsupported_params.setdefault(model_key, set()).add(
                                unsupported_param
                            )
                        mark_control_rejected(unsupported_param, "api_rejected")
                        logging.info(
                            "Responses API rejected parameter '%s' for model %s; retrying without it.",
                            unsupported_param,
                            request_model,
                        )
                        continue
                    if "logprobs" in request_args:
                        with self._state_lock:
                            self._responses_unsupported_params.setdefault(model_key, set()).add("logprobs")
                        warn_logprob_retry(exc)
                        request_args.pop("logprobs", None)
                        continue
                    raise
            usage = getattr(response, "usage", None)
            prompt_tokens = usage_metric(usage, "prompt_tokens")
            completion_tokens = usage_metric(usage, "completion_tokens")
            total_tokens = usage_metric(usage, "total_tokens")
            if total_tokens is None and (
                prompt_tokens is not None or completion_tokens is not None
            ):
                total_tokens = (prompt_tokens or 0) + (completion_tokens or 0)

            texts: List[str] = []
            token_logprobs: List[Dict[str, Any]] = []
            output_items = getattr(response, "output", None) or []
            if isinstance(output_items, list):
                for item in output_items:
                    content_segments = (
                        item.get("content")
                        if isinstance(item, dict)
                        else getattr(item, "content", None)
                    ) or []
                    for segment in content_segments:
                        segment_type = (
                            segment.get("type")
                            if isinstance(segment, dict)
                            else getattr(segment, "type", None)
                        )
                        segment_text = (
                            (segment.get("text") if isinstance(segment, dict) else getattr(segment, "text", None))
                            or (
                                segment.get("output_text")
                                if isinstance(segment, dict)
                                else getattr(segment, "output_text", None)
                            )
                            or ""
                        )
                        if segment_type == "output_text" and segment_text:
                            texts.append(segment_text)
                            segment_logprobs = collect_logprobs(
                                segment.get("logprobs")
                                if isinstance(segment, dict)
                                else getattr(segment, "logprobs", None)
                            )
                            if segment_logprobs:
                                token_logprobs.extend(segment_logprobs)

            if not texts:
                fallback_text = getattr(response, "output_text", None)
                if isinstance(fallback_text, list):
                    fallback_text = "".join(str(chunk) for chunk in fallback_text if chunk is not None)
                if isinstance(fallback_text, str) and fallback_text:
                    texts.append(fallback_text)

            usage_metadata = collect_usage_metadata(response, usage)

            sent_controls, final_rejected_controls = finalize_control_state(request_args)
            return CompletionResult(
                text="".join(texts),
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                token_logprobs=token_logprobs or None,
                usage_metadata=usage_metadata,
                request_controls_requested=dict(requested_controls),
                request_controls_sent=sent_controls,
                request_controls_rejected=final_rejected_controls,
            )

        if self.client_type == "chat_v1":
            with self._state_lock:
                chat_incompatible = model_key in self._chat_incompatible_models
            if hasattr(self._client, "responses") and chat_incompatible:
                return complete_with_responses_api()
            request_args = {
                "model": request_model,
                "messages": messages,
            }
            if self._request_timeout_seconds is not None:
                request_args["timeout"] = self._request_timeout_seconds
            if include_logprobs:
                request_args["logprobs"] = True
                request_args["top_logprobs"] = 1
            if temperature is not None:
                request_args["temperature"] = temperature
            if top_p is not None:
                request_args["top_p"] = top_p
            if verbosity:
                request_args["verbosity"] = verbosity
            if service_tier and service_tier != "standard":
                request_args["service_tier"] = service_tier
            if normalized_prompt_cache_key:
                request_args["prompt_cache_key"] = normalized_prompt_cache_key
            apply_reasoning_controls(request_args)
            apply_requesty_controls(request_args)
            apply_openai_cache_controls(request_args)
            validate_openrouter_cache_control(request_args)
            with self._state_lock:
                known_chat_unsupported = set(self._chat_unsupported_params.get(model_key, set()))
            for unsupported in known_chat_unsupported:
                if remove_request_parameter(request_args, unsupported):
                    mark_control_rejected(unsupported, "previously_rejected")

            while True:
                try:
                    self._refresh_access_token_if_needed()
                    self._throttle_request_if_needed()
                    response = self._client.chat.completions.create(**request_args)
                    break
                except Exception as exc:  # noqa: BLE001
                    if hasattr(self._client, "responses") and should_retry_with_responses(exc):
                        with self._state_lock:
                            self._chat_incompatible_models.add(model_key)
                        logging.info(
                            "Model %s is not chat-completions compatible; retrying with Responses API.",
                            request_model,
                        )
                        return complete_with_responses_api()
                    unsupported_param = extract_unsupported_parameter(exc) or infer_known_unsupported_parameter(exc)
                    if unsupported_param in {"model", "input", "messages"}:
                        raise
                    if unsupported_param and remove_request_parameter(request_args, unsupported_param):
                        with self._state_lock:
                            unsupported_params = self._chat_unsupported_params.setdefault(model_key, set())
                            unsupported_params.add(unsupported_param)
                            if unsupported_param == "logprobs":
                                unsupported_params.add("top_logprobs")
                        mark_control_rejected(unsupported_param, "api_rejected")
                        logging.info(
                            "Chat Completions rejected parameter '%s' for model %s; retrying without it.",
                            unsupported_param,
                            request_model,
                        )
                        if unsupported_param == "logprobs":
                            request_args.pop("top_logprobs", None)
                        continue
                    if "logprobs" in request_args or "top_logprobs" in request_args:
                        with self._state_lock:
                            unsupported_params = self._chat_unsupported_params.setdefault(model_key, set())
                            unsupported_params.add("logprobs")
                            unsupported_params.add("top_logprobs")
                        warn_logprob_retry(exc)
                        request_args.pop("logprobs", None)
                        request_args.pop("top_logprobs", None)
                        continue
                    raise
            message, token_logprobs = extract_chat_completion_text_and_logprobs(response)
            usage = getattr(response, "usage", None)
            prompt_tokens = getattr(usage, "prompt_tokens", None) if usage else None
            completion_tokens = getattr(usage, "completion_tokens", None) if usage else None
            total_tokens = getattr(usage, "total_tokens", None) if usage else None
            usage_metadata = collect_usage_metadata(response, usage)
            sent_controls, final_rejected_controls = finalize_control_state(request_args)
            return CompletionResult(
                text=message,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                token_logprobs=token_logprobs,
                usage_metadata=usage_metadata,
                request_controls_requested=dict(requested_controls),
                request_controls_sent=sent_controls,
                request_controls_rejected=final_rejected_controls,
            )
        if self.client_type == "responses_v1":
            return complete_with_responses_api()
        # Legacy SDK path
        try:
            request_args = {
                "model": request_model,
                "messages": messages,
            }
            if self._request_timeout_seconds is not None:
                request_args["request_timeout"] = self._request_timeout_seconds
            if include_logprobs:
                request_args["logprobs"] = True
                request_args["top_logprobs"] = 1
            if temperature is not None:
                request_args["temperature"] = temperature
            if top_p is not None:
                request_args["top_p"] = top_p
            if verbosity:
                mark_control_rejected("verbosity", "legacy_sdk_ignored")
                logging.debug("Verbosity control is ignored in legacy OpenAI SDK mode.")
            if service_tier and service_tier != "standard":
                request_args["service_tier"] = service_tier
            if normalized_prompt_cache_key:
                request_args["prompt_cache_key"] = normalized_prompt_cache_key
            if openai_cache_breakpoint:
                mark_control_rejected("prompt_cache_breakpoint", "legacy_sdk_ignored")
                _strip_openai_cache_breakpoints(request_args["messages"])
            if openrouter_cache_control:
                mark_control_rejected("cache_control", "legacy_sdk_ignored")
                _strip_openrouter_cache_controls(request_args["messages"])
            if normalized_gemini_cached_content:
                mark_control_rejected("cached_content", "legacy_sdk_ignored")
            if normalized_requesty_auto_cache is not None and is_requesty_target:
                mark_control_rejected("requesty_auto_cache", "legacy_sdk_ignored")
            if reasoning_effort or thinking_level or effort:
                mark_control_rejected("reasoning", "legacy_sdk_ignored")
                mark_control_rejected("thinkingLevel", "legacy_sdk_ignored")
                mark_control_rejected("effort", "legacy_sdk_ignored")
                logging.debug(
                    "Reasoning/thinking effort controls are ignored in legacy OpenAI SDK mode."
                )
            self._refresh_access_token_if_needed()
            self._throttle_request_if_needed()
            response = self._client.ChatCompletion.create(**request_args)
        except Exception as exc:  # noqa: BLE001
            if include_logprobs and (
                "logprobs" in request_args or "top_logprobs" in request_args
            ):
                warn_logprob_retry(exc)
                request_args.pop("logprobs", None)
                request_args.pop("top_logprobs", None)
                self._refresh_access_token_if_needed()
                self._throttle_request_if_needed()
                response = self._client.ChatCompletion.create(**request_args)
            else:
                raise
        content, token_logprobs = extract_chat_completion_text_and_logprobs(response)
        usage = response.get("usage", {}) if isinstance(response, dict) else {}
        prompt_tokens = usage.get("prompt_tokens")
        completion_tokens = usage.get("completion_tokens")
        total_tokens = usage.get("total_tokens")
        usage_metadata = collect_usage_metadata(response, usage)
        sent_controls, final_rejected_controls = finalize_control_state(request_args)
        return CompletionResult(
            text=content or "",
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            token_logprobs=token_logprobs,
            usage_metadata=usage_metadata,
            request_controls_requested=dict(requested_controls),
            request_controls_sent=sent_controls,
            request_controls_rejected=final_rejected_controls,
        )


ModelConnector = Union[OpenAIConnector, ClaudeCodeConnector, CodexConnector, AntigravityConnector]
SCHEMA_CONNECTORS = (CodexConnector, AntigravityConnector)


def classification_output_schema(include_explanation: bool, *, batch: bool = False) -> Dict[str, Any]:
    properties = {
        "label": {"type": "string"},
        "confidence": {"type": "number"},
        "node_echo": {"type": "string"},
        "span_source": {"type": "string", "enum": ["node", "marked_subspan"]},
    }
    if include_explanation:
        properties["explanation"] = {"type": "string"}
    if batch:
        properties["example_id"] = {"type": "string"}
    row_schema = {
        "type": "object", "properties": properties,
        "required": list(properties), "additionalProperties": False,
    }
    if not batch:
        return row_schema
    return {
        "type": "object",
        "properties": {"results": {"type": "array", "items": row_schema}},
        "required": ["results"],
        "additionalProperties": False,
    }


def build_model_connector(
    *,
    provider: str,
    api_key: str,
    api_base_url: Optional[str],
    request_interval_ms: int,
    request_timeout_seconds: Optional[float],
    access_token_provider: Optional[AccessTokenProvider],
    subscription_installation: Optional[SubscriptionInstallation],
) -> ModelConnector:
    if isinstance(subscription_installation, ClaudeCodeInstallation):
        return ClaudeCodeConnector(subscription_installation, request_interval_ms, request_timeout_seconds)
    if isinstance(subscription_installation, CodexInstallation):
        return CodexConnector(subscription_installation, request_interval_ms, request_timeout_seconds)
    if isinstance(subscription_installation, AntigravityInstallation):
        return AntigravityConnector(subscription_installation, request_interval_ms, request_timeout_seconds)
    if provider in SUBSCRIPTION_PROVIDERS:
        raise RuntimeError(f"{SUBSCRIPTION_PROVIDERS[provider]} setup is required to run this provider.")
    return OpenAIConnector(
        api_key=api_key, base_url=api_base_url, provider=provider,
        request_interval_ms=request_interval_ms, request_timeout_seconds=request_timeout_seconds,
        access_token_provider=access_token_provider,
    )


# --------------------------- Prompt Builder -------------------------------- #


def build_user_instruction_lines(
    layout: str,
    enable_cot: bool,
    include_explanation: bool,
) -> List[str]:
    """Build the shared user-instruction lines used in prompt payloads."""
    marker_pair = f"{NODE_MARKER_LEFT}...{NODE_MARKER_RIGHT}"
    if layout == "standard":
        user_instructions = [
            (
                "You will receive a text excerpt with separate left/right context fields and a marked "
                f"example where the node is wrapped as {NODE_MARKER_LEFT}node{NODE_MARKER_RIGHT}."
            ),
            (
                f"When the node itself contains inner {marker_pair} spans, those marked passages are the "
                "classification target; the rest of the node and the contexts remain useful evidence only."
            ),
            "Identify the label that best matches the required span according to the task definition.",
            "The payload includes a classification_target helper indicating exactly which text must be classified.",
        ]
    else:
        user_instructions = [
            "You will receive left_context, node, and right_context fields for a text excerpt.",
            (
                f"If the node contains inner {marker_pair} spans, classify only those marked spans; "
                "otherwise classify the full node."
            ),
            "Identify the label that best matches the required span according to the task definition.",
            "The payload includes a classification_target helper indicating exactly which text must be classified.",
        ]

    if enable_cot:
        user_instructions.insert(
            2,
            "Think through the linguistic evidence step-by-step before committing to the label.",
        )

    if include_explanation:
        json_instruction = (
            "Return a JSON object with keys: label (string), explanation (string), confidence (float in [0,1]), "
            "node_echo (string), span_source (string)."
        )
    else:
        json_instruction = (
            "Return a JSON object with keys: label (string), confidence (float in [0,1]), node_echo (string), "
            'span_source (string). Do not include an explanation field.'
        )
    user_instructions.append(json_instruction)
    user_instructions.append(
        'Set span_source to "node" when the entire node is being classified. '
        f'If any inner {marker_pair} spans exist, set span_source to "marked_subspan" and set node_echo '
        "to exactly the marked text (join multiple marked spans with a single space, in order)."
    )
    user_instructions.append(
        "An additional field named 'info' may provide guidance or metadata relevant to the label; factor it into your decision."
    )
    user_instructions.append(
        "Contract: if node_echo or span_source fail to meet these requirements, the response will be rejected."
    )
    user_instructions.append("Do not include any text outside the JSON object.")
    return user_instructions


def normalize_prompt_layout_value(prompt_layout: str) -> str:
    """Normalize prompt-layout aliases shared by single and batch prompts."""
    layout = (prompt_layout or "standard").strip().lower()
    alias_map = {
        "legacy": "standard",
        "minimal": "compact",
        "aggressive": "compact",
    }
    normalized_layout = alias_map.get(layout, layout)
    if normalized_layout != layout:
        logging.warning(
            "Prompt layout %r is deprecated; using %r instead.",
            layout,
            normalized_layout,
        )
    if normalized_layout not in {"standard", "compact"}:
        logging.warning(
            "Unknown prompt layout %r; falling back to 'standard'.", prompt_layout
        )
        return "standard"
    return normalized_layout


def serialize_prompt_payload(payload: Any, layout: str) -> str:
    if layout == "standard":
        return json.dumps(payload, ensure_ascii=False, indent=2)
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def build_example_prompt_payload(
    target: Example,
    layout: str,
    include_label: bool,
    include_example_id: bool = False,
) -> Dict[str, Any]:
    span_text, span_focus = resolve_span_contract(target.node)
    marked_example = mark_node_in_context(
        target.left_context, target.node, target.right_context
    )
    classification_target = {
        "focus": span_focus,
        "text": span_text,
    }
    if layout == "compact":
        payload: Dict[str, Any] = {
            "left_context": target.left_context,
            "node": target.node,
            "right_context": target.right_context,
            "classification_target": classification_target,
        }
        if target.info:
            payload["info"] = target.info
    else:
        classification_note = (
            "Classify only the marked sub-span; use the rest of the node plus contexts as supporting evidence."
            if span_focus == SPAN_SOURCE_MARKED_SUBSPAN
            else "Classify the entire node; left/right contexts simply provide supporting evidence."
        )
        payload = {
            "left_context": target.left_context,
            "node": target.node,
            "right_context": target.right_context,
            "info": target.info,
            "marked_example": marked_example,
            "classification_target": {
                "focus": span_focus,
                "text": span_text,
                "note": classification_note,
            },
        }
    if include_example_id:
        payload = {"example_id": target.example_id, **payload}
    if include_label:
        payload["label"] = target.truth
    return payload


def build_batch_prompt_artifacts(
    examples: List[Example],
    system_prompt: Optional[str],
    enable_cot: bool,
    include_explanation: bool,
    prompt_layout: str = "standard",
    few_shot_context: Optional[List[Example]] = None,
    cache_padding_text: Optional[str] = None,
    suppress_system_message: bool = False,
) -> PromptBuildArtifacts:
    """Construct one prompt that classifies several examples independently."""
    if len(examples) < 2:
        raise ValueError("Batch prompt construction requires at least two examples.")
    layout = normalize_prompt_layout_value(prompt_layout)
    if system_prompt:
        system_msg = system_prompt.strip()
    else:
        system_msg = (
            "You are a meticulous linguistic classifier. "
            "Classify the highlighted node word according to the task instructions."
        )
    system_msg = f"{system_msg.rstrip()}\n\n{MANDATORY_SYSTEM_APPEND}"

    marker_pair = f"{NODE_MARKER_LEFT}...{NODE_MARKER_RIGHT}"
    user_instructions = [
        "You will receive a JSON array of independent classification examples.",
        (
            f"For each example, classify only its full node unless the node contains inner {marker_pair} "
            "spans; in that case classify only those marked spans."
        ),
        "Use each example's left_context and right_context only as supporting evidence for that example.",
    ]
    if enable_cot:
        user_instructions.append(
            "Think through the linguistic evidence for each example before committing to its label."
        )
    result_fields = (
        "example_id, label, explanation, confidence, node_echo, span_source"
        if include_explanation
        else "example_id, label, confidence, node_echo, span_source"
    )
    user_instructions.extend(
        [
            'Return one JSON object with exactly one top-level key named "results".',
            f'"results" must be an array containing exactly one object per input example with fields: {result_fields}.',
            "Copy every example_id exactly and return every input example exactly once; do not add unknown IDs.",
            (
                'Set span_source to "node" for a full-node target. For inner marked spans, set it to '
                '"marked_subspan" and set node_echo to exactly the marked text, joining multiple spans '
                "with one space in source order."
            ),
            "Confidence must be a number in [0,1].",
            "Do not include text outside the JSON object.",
        ]
    )
    if not include_explanation:
        user_instructions.insert(-2, "Do not include an explanation field.")
    user_content_prefix = "\n".join(user_instructions)

    if few_shot_context:
        samples = [
            build_example_prompt_payload(
                sample,
                layout=layout,
                include_label=True,
                include_example_id=True,
            )
            for sample in few_shot_context
        ]
        user_content_prefix += (
            f"\n\nHere are {len(samples)} labeled example(s) you should mimic when classifying:\n"
            + serialize_prompt_payload(samples, layout)
        )

    normalized_cache_padding = (cache_padding_text or "").strip()
    if normalized_cache_padding:
        system_msg = system_msg.rstrip() + "\n\n" + normalized_cache_padding

    targets = [
        build_example_prompt_payload(
            example,
            layout=layout,
            include_label=False,
            include_example_id=True,
        )
        for example in examples
    ]
    user_content_prefix += "\n\nNow classify these examples:\n"
    variable_payload_text = serialize_prompt_payload(targets, layout)
    user_content = user_content_prefix + variable_payload_text
    if suppress_system_message:
        messages = [{"role": "user", "content": user_content}]
    else:
        messages = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_content},
        ]
    shared_prefix_text = f"{system_msg}\n\n{user_content_prefix}"
    return PromptBuildArtifacts(
        messages=messages,
        shared_prefix_text=shared_prefix_text,
        variable_payload_text=variable_payload_text,
        shared_prefix_tokens_estimate=estimate_token_count_from_text(shared_prefix_text),
        variable_payload_tokens_estimate=estimate_token_count_from_text(variable_payload_text),
    )


def build_prompt_artifacts(
    example: Example,
    system_prompt: Optional[str],
    enable_cot: bool,
    include_explanation: bool,
    prompt_layout: str = "standard",
    few_shot_context: Optional[List[Example]] = None,
    cache_padding_text: Optional[str] = None,
    suppress_system_message: bool = False,
) -> PromptBuildArtifacts:
    """Construct chat messages and shared-prefix metadata for cache targeting."""
    layout = normalize_prompt_layout_value(prompt_layout)

    if system_prompt:
        system_msg = system_prompt.strip()
    else:
        system_msg = (
            "You are a meticulous linguistic classifier. "
            "Classify the highlighted node word according to the task instructions."
        )
    system_msg = f"{system_msg.rstrip()}\n\n{MANDATORY_SYSTEM_APPEND}"

    user_instructions = build_user_instruction_lines(
        layout=layout,
        enable_cot=enable_cot,
        include_explanation=include_explanation,
    )

    user_content_prefix = "\n".join(user_instructions)

    if few_shot_context:
        samples = [
            build_example_prompt_payload(sample, layout=layout, include_label=True)
            for sample in few_shot_context
        ]
        user_content_prefix += (
            f"\n\nHere are {len(samples)} labeled example(s) you should mimic when classifying:\n"
            + serialize_prompt_payload(samples, layout)
        )

    normalized_cache_padding = (cache_padding_text or "").strip()
    if normalized_cache_padding:
        system_msg = system_msg.rstrip() + "\n\n" + normalized_cache_padding

    target_payload = build_example_prompt_payload(
        example, layout=layout, include_label=False
    )
    user_content_prefix += "\n\nNow classify this example:\n"
    variable_payload_text = serialize_prompt_payload(target_payload, layout)
    user_content = user_content_prefix + variable_payload_text

    if suppress_system_message:
        messages = [{"role": "user", "content": user_content}]
    else:
        messages = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_content},
        ]
    shared_prefix_text = f"{system_msg}\n\n{user_content_prefix}"
    shared_prefix_tokens_estimate = estimate_token_count_from_text(shared_prefix_text)
    variable_payload_tokens_estimate = estimate_token_count_from_text(variable_payload_text)
    return PromptBuildArtifacts(
        messages=messages,
        shared_prefix_text=shared_prefix_text,
        variable_payload_text=variable_payload_text,
        shared_prefix_tokens_estimate=shared_prefix_tokens_estimate,
        variable_payload_tokens_estimate=variable_payload_tokens_estimate,
    )


def build_messages(
    example: Example,
    system_prompt: Optional[str],
    enable_cot: bool,
    include_explanation: bool,
    prompt_layout: str = "standard",
    few_shot_context: Optional[List[Example]] = None,
    cache_padding_text: Optional[str] = None,
) -> List[Dict[str, str]]:
    """Construct chat messages for the classification prompt."""
    return build_prompt_artifacts(
        example=example,
        system_prompt=system_prompt,
        enable_cot=enable_cot,
        include_explanation=include_explanation,
        prompt_layout=prompt_layout,
        few_shot_context=few_shot_context,
        cache_padding_text=cache_padding_text,
    ).messages


# --------------------------- Evaluation ------------------------------------ #


@dataclass
class Prediction:
    label: str
    explanation: str
    confidence: Optional[float]
    raw_response: str
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    label_logprob: Optional[float] = None
    label_probability: Optional[float] = None
    node_echo: Optional[str] = None
    span_source: Optional[str] = None
    validator_status: Optional[str] = None
    validator_reason: Optional[str] = None
    shared_prefix_tokens_estimate: Optional[int] = None
    variable_prompt_tokens_estimate: Optional[int] = None


class ProviderQuotaExceededError(RuntimeError):
    """Raised when a provider quota, rate-limit, or billing failure stops a run."""


class ProviderEmptyResponseError(RuntimeError):
    """Raised when provider repeatedly returns empty model responses."""


class EmptyModelLabelError(ValueError):
    """Raised when a parseable model response omits the required label value."""


class RequestedControlRejectedError(RuntimeError):
    """Raised when requested controls are rejected by the endpoint."""


CONFUSION_MATRIX_DENSE_MAX_SIZE = 15
CONFUSION_HEATMAP_SUMMARY_LABEL_LIMIT = 12
CONFUSION_HEATMAP_SUPPORT_LABEL_LIMIT = 6
CONFUSION_HEATMAP_ERROR_LABEL_LIMIT = 6
CONFUSION_HEATMAP_OTHER_LABEL = "OTHER"


def build_sparse_confusion_triplets(
    truths: Iterable[str],
    preds: Iterable[str],
    labels: List[str],
) -> Tuple[List[List[int]], List[int], List[int], List[int], int]:
    """Build sparse confusion triplets and supporting per-label totals."""
    label_to_index = {label: index for index, label in enumerate(labels)}
    sparse_counts: Dict[Tuple[int, int], int] = defaultdict(int)
    row_totals = [0 for _ in labels]
    col_totals = [0 for _ in labels]
    true_positives = [0 for _ in labels]
    correct = 0

    for y_true, y_pred in zip(truths, preds):
        true_index = label_to_index[y_true]
        pred_index = label_to_index[y_pred]
        sparse_counts[(true_index, pred_index)] += 1
        row_totals[true_index] += 1
        col_totals[pred_index] += 1
        if true_index == pred_index:
            true_positives[true_index] += 1
            correct += 1

    sparse_triplets = [
        [true_index, pred_index, count]
        for (true_index, pred_index), count in sorted(sparse_counts.items())
        if count > 0
    ]
    return sparse_triplets, row_totals, col_totals, true_positives, correct


def build_dense_confusion_matrix(
    labels: List[str],
    sparse_triplets: Iterable[Iterable[int]],
) -> Dict[str, Dict[str, int]]:
    """Materialize a dense label-keyed confusion matrix from sparse triplets."""
    confusion: Dict[str, Dict[str, int]] = {
        true_label: {pred_label: 0 for pred_label in labels}
        for true_label in labels
    }
    for triplet in sparse_triplets:
        if not isinstance(triplet, (list, tuple)) or len(triplet) != 3:
            continue
        true_index, pred_index, count = triplet
        if (
            not isinstance(true_index, int)
            or not isinstance(pred_index, int)
            or not isinstance(count, int)
            or count <= 0
            or true_index < 0
            or pred_index < 0
            or true_index >= len(labels)
            or pred_index >= len(labels)
        ):
            continue
        confusion[labels[true_index]][labels[pred_index]] = count
    return confusion


def compute_cohen_kappa_from_marginals(
    row_totals: List[int],
    col_totals: List[int],
    correct: int,
    total: int,
) -> float:
    """Compute Cohen's kappa from observed agreement and per-label marginals."""
    accuracy = correct / total if total else 0.0
    expected_agreement = (
        sum(row_totals[index] * col_totals[index] for index in range(min(len(row_totals), len(col_totals))))
        / (total * total)
        if total
        else 0.0
    )
    if math.isclose(1.0 - expected_agreement, 0.0, abs_tol=1e-12):
        return 1.0 if math.isclose(accuracy, 1.0, abs_tol=1e-12) else 0.0
    return (accuracy - expected_agreement) / (1.0 - expected_agreement)


def derive_cohen_kappa_from_metrics_payload(payload: Any) -> Optional[float]:
    """Best-effort Cohen's kappa recovery from persisted confusion artifacts."""
    if not isinstance(payload, dict):
        return None

    labels = payload.get("labels")
    if not isinstance(labels, list) or not labels:
        return None
    label_count = len(labels)
    row_totals = [0] * label_count
    col_totals = [0] * label_count
    correct = 0
    total = 0

    sparse_triplets = payload.get("confusion_matrix_sparse")
    if isinstance(sparse_triplets, list) and sparse_triplets:
        for triplet in sparse_triplets:
            if (
                not isinstance(triplet, list)
                or len(triplet) != 3
                or not all(isinstance(value, int) for value in triplet)
            ):
                return None
            true_index, pred_index, count = triplet
            if (
                true_index < 0
                or pred_index < 0
                or true_index >= label_count
                or pred_index >= label_count
                or count < 0
            ):
                return None
            row_totals[true_index] += count
            col_totals[pred_index] += count
            total += count
            if true_index == pred_index:
                correct += count
        return compute_cohen_kappa_from_marginals(row_totals, col_totals, correct, total)

    confusion = payload.get("confusion_matrix")
    if not isinstance(confusion, dict):
        return None
    label_to_index = {label: index for index, label in enumerate(labels)}
    for true_label, row in confusion.items():
        true_index = label_to_index.get(true_label)
        if true_index is None or not isinstance(row, dict):
            continue
        for pred_label, raw_count in row.items():
            pred_index = label_to_index.get(pred_label)
            if pred_index is None or not isinstance(raw_count, int) or raw_count < 0:
                continue
            row_totals[true_index] += raw_count
            col_totals[pred_index] += raw_count
            total += raw_count
            if true_index == pred_index:
                correct += raw_count
    if total <= 0:
        return None
    return compute_cohen_kappa_from_marginals(row_totals, col_totals, correct, total)


def restore_label_metrics_from_existing_payload(payload: Any) -> Dict[str, Any]:
    """Recover persisted label metrics and backfill Cohen's kappa when possible."""
    if not isinstance(payload, dict) or payload.get("label_metrics_available") is False:
        return {}

    restored: Dict[str, Any] = {}
    for field_name in (
        "accuracy",
        "cohen_kappa",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "per_label",
        "labels",
        "label_count",
        "total_examples",
        "confusion_matrix",
        "confusion_matrix_sparse",
        "confusion_matrix_format",
        "confusion_matrix_nonzero_cells",
    ):
        if field_name in payload:
            restored[field_name] = copy.deepcopy(payload[field_name])

    if "cohen_kappa" not in restored:
        derived_kappa = derive_cohen_kappa_from_metrics_payload(payload)
        if derived_kappa is not None:
            restored["cohen_kappa"] = derived_kappa
    return restored


def compute_metrics(
    truths: Iterable[str],
    preds: Iterable[str],
) -> Dict[str, Any]:
    """Compute accuracy, Cohen's kappa, macro metrics, per-label stats, and confusion matrix artifacts."""
    truths = list(truths)
    preds = list(preds)
    if len(truths) != len(preds):
        raise ValueError("Length mismatch between truths and predictions.")

    labels = sorted(set(truths) | set(preds))
    total = len(truths)
    sparse_triplets, row_totals, col_totals, true_positives, correct = build_sparse_confusion_triplets(
        truths,
        preds,
        labels,
    )

    per_label: Dict[str, Dict[str, float]] = {}
    precision_sum = 0.0
    recall_sum = 0.0
    f1_sum = 0.0

    for index, label in enumerate(labels):
        tp = true_positives[index]
        fp = col_totals[index] - tp
        fn = row_totals[index] - tp

        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

        precision_sum += precision
        recall_sum += recall
        f1_sum += f1

        per_label[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": row_totals[index],
        }

    label_count = len(labels)
    accuracy = correct / total if total else 0.0
    cohen_kappa = compute_cohen_kappa_from_marginals(row_totals, col_totals, correct, total)

    metrics = {
        "accuracy": accuracy,
        "cohen_kappa": cohen_kappa,
        "macro_precision": precision_sum / (label_count if label_count else 1),
        "macro_recall": recall_sum / (label_count if label_count else 1),
        "macro_f1": f1_sum / (label_count if label_count else 1),
        "per_label": per_label,
        "labels": labels,
        "label_count": label_count,
        "total_examples": total,
    }

    if label_count <= CONFUSION_MATRIX_DENSE_MAX_SIZE:
        metrics["confusion_matrix"] = build_dense_confusion_matrix(labels, sparse_triplets)
    else:
        metrics["confusion_matrix_sparse"] = sparse_triplets
        metrics["confusion_matrix_format"] = "sparse_triplets"
        metrics["confusion_matrix_nonzero_cells"] = len(sparse_triplets)
    return metrics


PLOTTING_DEPS_AVAILABLE: Optional[bool] = None


def _offer_dependency_install(packages: List[str], purpose: str) -> bool:
    message = (
        f"The following packages are required for {purpose} but missing: {', '.join(packages)}.\n"
        "Install them now? [y/N]: "
    )
    try:
        user_reply = input(message)
    except EOFError:
        user_reply = ""

    if user_reply.strip().lower() not in {"y", "yes"}:
        return False

    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", *packages])
    except (subprocess.CalledProcessError, OSError) as exc:
        logging.error("Failed to install required packages: %s", exc)
        return False

    importlib.invalidate_caches()
    return True


def ensure_openai_dependency() -> bool:
    """Offer to install the SDK if it is absent from the current environment."""
    try:
        importlib.import_module("openai")
        return True
    except ImportError as exc:
        if not isinstance(exc, ModuleNotFoundError) or exc.name != "openai":
            logging.error("Unable to import the OpenAI Python SDK: %s", exc)
            return False

    if not _offer_dependency_install(["openai"], "model API requests"):
        return False

    try:
        importlib.import_module("openai")
    except ImportError as exc:
        logging.error("Unable to import the OpenAI Python SDK after installation: %s", exc)
        return False

    logging.info("Successfully installed the OpenAI Python SDK.")
    return True


def ensure_calibration_dependencies(purpose: str = "plotting") -> bool:
    """Verify plotting dependencies are installed, installing if user agrees."""
    global PLOTTING_DEPS_AVAILABLE
    if PLOTTING_DEPS_AVAILABLE is not None:
        return PLOTTING_DEPS_AVAILABLE

    required_packages = ["matplotlib"]
    missing: List[str] = []

    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing.append(package)

    if not missing:
        PLOTTING_DEPS_AVAILABLE = True
        return PLOTTING_DEPS_AVAILABLE

    if not _offer_dependency_install(missing, purpose):
        logging.info("Calibration plots will be disabled.")
        return False

    # Verify installation succeeded.
    for package in missing:
        try:
            __import__(package)
        except ImportError:
            logging.error("Package %s remains unavailable after installation.", package)
            PLOTTING_DEPS_AVAILABLE = False
            return False

    logging.info("Successfully installed %s dependencies.", purpose)
    PLOTTING_DEPS_AVAILABLE = True
    return PLOTTING_DEPS_AVAILABLE


def configure_matplotlib_backend(purpose: str = "plotting") -> bool:
    """Use a non-interactive backend so plots work in headless/low-memory environments."""
    if not ensure_calibration_dependencies(purpose):
        logging.warning("matplotlib not installed; skipping %s.", purpose)
        return False

    try:
        import matplotlib

        matplotlib.use("Agg")
        return True
    except Exception as exc:  # Defensive: backend selection failed.
        logging.warning("Unable to configure matplotlib backend for %s: %s; skipping plotting.", purpose, exc)
        return False


def generate_calibration_plot(
    confidences: List[float],
    correctness: List[bool],
    output_path: str,
    bin_count: int = 10,
) -> None:
    """Generate a rolling-window calibration chart with decile anchors."""
    if not configure_matplotlib_backend("calibration plots"):
        return
    import matplotlib.pyplot as plt

    if not confidences or not correctness:
        logging.warning("No confidence data available; skipping calibration plot.")
        return

    sample_pairs = sorted(
        (min(1.0, max(0.0, conf)), 1.0 if corr else 0.0)
        for conf, corr in zip(confidences, correctness)
    )
    if not sample_pairs:
        logging.warning("No confidence data available after filtering; skipping calibration plot.")
        return

    sorted_confidences = [pair[0] for pair in sample_pairs]
    sorted_correctness = [pair[1] for pair in sample_pairs]
    sample_count = len(sample_pairs)
    rolling_window = min(75, sample_count)
    rolling_step = 10 if sample_count > 75 else 1
    wilson_z = 1.959963984540054

    def wilson_interval(successes: float, total: int) -> Tuple[float, float]:
        if total <= 0:
            return (0.0, 0.0)
        p_hat = successes / total
        denominator = 1.0 + (wilson_z * wilson_z) / total
        center = (p_hat + (wilson_z * wilson_z) / (2.0 * total)) / denominator
        margin = (wilson_z / denominator) * math.sqrt(
            (p_hat * (1.0 - p_hat) / total) + ((wilson_z * wilson_z) / (4.0 * total * total))
        )
        return (max(0.0, center - margin), min(1.0, center + margin))

    rolling_x: List[float] = []
    rolling_y: List[float] = []
    rolling_lower: List[float] = []
    rolling_upper: List[float] = []
    for start in range(0, sample_count - rolling_window + 1, rolling_step):
        end = start + rolling_window
        window_confidences = sorted_confidences[start:end]
        window_correctness = sorted_correctness[start:end]
        successes = sum(window_correctness)
        lower, upper = wilson_interval(successes, rolling_window)
        rolling_x.append(sum(window_confidences) / rolling_window)
        rolling_y.append(successes / rolling_window)
        rolling_lower.append(lower)
        rolling_upper.append(upper)

    final_window_start = sample_count - rolling_window
    if rolling_window > 0 and (not rolling_x or final_window_start % rolling_step != 0):
        window_confidences = sorted_confidences[final_window_start:sample_count]
        window_correctness = sorted_correctness[final_window_start:sample_count]
        successes = sum(window_correctness)
        lower, upper = wilson_interval(successes, rolling_window)
        final_x = sum(window_confidences) / rolling_window
        if not rolling_x or abs(rolling_x[-1] - final_x) > 1e-12:
            rolling_x.append(final_x)
            rolling_y.append(successes / rolling_window)
            rolling_lower.append(lower)
            rolling_upper.append(upper)

    bins = [i / bin_count for i in range(bin_count + 1)]
    decile_x: List[float] = []
    decile_y: List[float] = []
    decile_sizes: List[float] = []
    for index in range(bin_count):
        left = bins[index]
        right = bins[index + 1]
        bucket = [
            pair
            for pair in sample_pairs
            if (left <= pair[0] < right) or (index == bin_count - 1 and left <= pair[0] <= right)
        ]
        if not bucket:
            continue
        bucket_confidences = [pair[0] for pair in bucket]
        bucket_correctness = [pair[1] for pair in bucket]
        decile_x.append(sum(bucket_confidences) / len(bucket))
        decile_y.append(sum(bucket_correctness) / len(bucket))
        decile_sizes.append(24.0 + 3.0 * math.sqrt(len(bucket)))

    histogram_bins = max(20, bin_count * 2)
    fig = plt.figure(figsize=(7.4, 7.8), constrained_layout=True)
    grid = fig.add_gridspec(2, 1, height_ratios=[5.7, 1.15], hspace=0.06)
    ax = fig.add_subplot(grid[0])
    ax_hist = fig.add_subplot(grid[1], sharex=ax)

    ax.plot([0, 1], [0, 1], linestyle="--", color="#777777", linewidth=1.4, label="Perfect calibration")
    ax.fill_between(
        rolling_x,
        rolling_lower,
        rolling_upper,
        color="#7db7ff",
        alpha=0.28,
        label="95% Wilson band",
    )
    ax.plot(
        rolling_x,
        rolling_y,
        color="#1f5fbf",
        linewidth=2.3,
        label=f"Rolling accuracy (window={rolling_window})",
    )
    if decile_x:
        ax.scatter(
            decile_x,
            decile_y,
            s=decile_sizes,
            color="#d97706",
            edgecolors="white",
            linewidths=0.8,
            alpha=0.98,
            zorder=3,
            label="Decile summaries",
        )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Observed accuracy")
    ax.set_title("Calibration Plot")
    ax.grid(True, alpha=0.18)
    ax.legend(loc="lower right")
    plt.setp(ax.get_xticklabels(), visible=False)

    ax_hist.hist(
        sorted_confidences,
        bins=histogram_bins,
        range=(0, 1),
        color="#9db5d5",
        edgecolor="white",
        linewidth=0.5,
    )
    ax_hist.set_xlim(0, 1)
    ax_hist.set_xlabel("Predicted confidence")
    ax_hist.set_ylabel("Count")
    ax_hist.grid(True, axis="y", alpha=0.14)

    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    logging.info("Saved calibration plot to %s", output_path)


def compute_calibration_metrics(
    confidences: List[float],
    correctness: List[bool],
    bin_count: int = 10,
) -> Dict[str, Any]:
    """Compute scalar calibration metrics from confidence/correctness pairs."""
    if len(confidences) != len(correctness):
        raise ValueError("Length mismatch between confidences and correctness.")

    sample_count = len(confidences)
    safe_bins = max(1, int(bin_count))
    if sample_count == 0:
        return {
            "available": False,
            "sample_count": 0,
            "bin_count": safe_bins,
            "ece": None,
            "mce": None,
            "brier_score": None,
        }

    capped_conf = [min(1.0, max(0.0, float(value))) for value in confidences]
    numeric_correct = [1.0 if bool(flag) else 0.0 for flag in correctness]

    # Brier score: mean squared error between confidence and outcome.
    brier_score = sum((c - y) ** 2 for c, y in zip(capped_conf, numeric_correct)) / sample_count

    bin_totals = [0] * safe_bins
    bin_correct = [0.0] * safe_bins
    bin_conf_sum = [0.0] * safe_bins
    for conf, corr in zip(capped_conf, numeric_correct):
        index = min(safe_bins - 1, int(conf * safe_bins))
        bin_totals[index] += 1
        bin_correct[index] += corr
        bin_conf_sum[index] += conf

    ece = 0.0
    mce = 0.0
    for idx in range(safe_bins):
        total = bin_totals[idx]
        if total <= 0:
            continue
        avg_acc = bin_correct[idx] / total
        avg_conf = bin_conf_sum[idx] / total
        gap = abs(avg_acc - avg_conf)
        ece += (total / sample_count) * gap
        mce = max(mce, gap)

    return {
        "available": True,
        "sample_count": sample_count,
        "bin_count": safe_bins,
        "ece": ece,
        "mce": mce,
        "brier_score": brier_score,
    }


def generate_confusion_heatmap(
    metrics: Dict[str, Any],
    output_path: str,
) -> None:
    """Render a dual-panel confusion matrix heatmap (counts + row percentages)."""
    if not configure_matplotlib_backend("confusion heatmap"):
        return
    import matplotlib.pyplot as plt

    labels = metrics.get("labels", [])
    if not isinstance(labels, list) or not labels:
        logging.warning("Confusion matrix or label list empty; skipping heatmap.")
        return

    sparse_triplets: List[Tuple[int, int, int]] = []
    raw_sparse = metrics.get("confusion_matrix_sparse")
    if isinstance(raw_sparse, list):
        for triplet in raw_sparse:
            if not isinstance(triplet, (list, tuple)) or len(triplet) != 3:
                continue
            true_index, pred_index, count = triplet
            if (
                not isinstance(true_index, int)
                or not isinstance(pred_index, int)
                or not isinstance(count, int)
                or count <= 0
                or true_index < 0
                or pred_index < 0
                or true_index >= len(labels)
                or pred_index >= len(labels)
            ):
                continue
            sparse_triplets.append((true_index, pred_index, count))
    else:
        confusion = metrics.get("confusion_matrix")
        if isinstance(confusion, dict):
            for true_index, true_label in enumerate(labels):
                row = confusion.get(true_label, {})
                if not isinstance(row, dict):
                    continue
                for pred_index, pred_label in enumerate(labels):
                    raw_count = row.get(pred_label, 0)
                    try:
                        count = int(raw_count)
                    except (TypeError, ValueError):
                        continue
                    if count > 0:
                        sparse_triplets.append((true_index, pred_index, count))

    if not sparse_triplets:
        logging.warning("Confusion matrix contains no non-zero cells; skipping heatmap.")
        return

    def build_matrix_from_sparse(
        label_count: int,
        triplets: Iterable[Tuple[int, int, int]],
    ) -> List[List[float]]:
        matrix = [[0.0 for _ in range(label_count)] for _ in range(label_count)]
        for true_index, pred_index, count in triplets:
            matrix[true_index][pred_index] += float(count)
        return matrix

    def summarize_matrix(
        source_labels: List[str],
        triplets: List[Tuple[int, int, int]],
    ) -> Tuple[List[str], List[List[float]]]:
        row_totals = [0 for _ in source_labels]
        col_totals = [0 for _ in source_labels]
        true_positives = [0 for _ in source_labels]
        for true_index, pred_index, count in triplets:
            row_totals[true_index] += count
            col_totals[pred_index] += count
            if true_index == pred_index:
                true_positives[true_index] += count

        support_ranking = sorted(
            range(len(source_labels)),
            key=lambda index: (-row_totals[index], source_labels[index]),
        )
        error_ranking = sorted(
            range(len(source_labels)),
            key=lambda index: (
                -((row_totals[index] - true_positives[index]) + (col_totals[index] - true_positives[index])),
                -row_totals[index],
                source_labels[index],
            ),
        )

        explicit_limit = min(CONFUSION_HEATMAP_SUMMARY_LABEL_LIMIT, len(source_labels))
        support_limit = min(CONFUSION_HEATMAP_SUPPORT_LABEL_LIMIT, explicit_limit)
        selected_indices: List[int] = []

        for index in support_ranking:
            if len(selected_indices) >= support_limit:
                break
            selected_indices.append(index)

        for index in error_ranking:
            if len(selected_indices) >= explicit_limit:
                break
            if index in selected_indices:
                continue
            selected_indices.append(index)

        explicit_index_map = {label_index: display_index for display_index, label_index in enumerate(selected_indices)}
        omitted_exists = len(selected_indices) < len(source_labels)
        other_index = len(selected_indices) if omitted_exists else None
        display_size = len(selected_indices) + (1 if omitted_exists else 0)
        summarized = [[0.0 for _ in range(display_size)] for _ in range(display_size)]

        for true_index, pred_index, count in triplets:
            display_true = explicit_index_map.get(true_index, other_index)
            display_pred = explicit_index_map.get(pred_index, other_index)
            if display_true is None or display_pred is None:
                continue
            summarized[display_true][display_pred] += float(count)

        display_labels = [source_labels[index] for index in selected_indices]
        if omitted_exists:
            display_labels.append(CONFUSION_HEATMAP_OTHER_LABEL)
        return display_labels, summarized

    full_size = len(labels)
    if full_size > CONFUSION_MATRIX_DENSE_MAX_SIZE:
        heatmap_labels, matrix = summarize_matrix(labels, sparse_triplets)
        overview_title = "Summarized Confusion Matrix Overview (top labels + OTHER)"
        panel_prefix = "Summarized Confusion Matrix"
    else:
        heatmap_labels = labels
        matrix = build_matrix_from_sparse(full_size, sparse_triplets)
        overview_title = "Confusion Matrix Overview"
        panel_prefix = "Confusion Matrix"

    size = len(heatmap_labels)
    row_totals = [sum(row) for row in matrix]
    percentage_matrix: List[List[float]] = []
    for total, row in zip(row_totals, matrix):
        if total > 0:
            percentage_row = [(value / total) * 100.0 for value in row]
        else:
            percentage_row = [0.0 for _ in row]
        percentage_matrix.append(percentage_row)

    fig_width = max(8, size * 2.2)
    fig_height = max(4.5, size * 0.8)
    fig, axes = plt.subplots(1, 2, figsize=(fig_width, fig_height), constrained_layout=True)

    specs = [
        (f"{panel_prefix} (counts)", matrix, lambda v: f"{int(round(v))}"),
        (f"{panel_prefix} (row %)", percentage_matrix, lambda v: f"{v:.1f}%"),
    ]

    for ax, (title, data, formatter) in zip(axes, specs):
        im = ax.imshow(data, cmap="Blues")
        ax.set_title(title)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_xticks(range(size))
        ax.set_xticklabels(heatmap_labels, rotation=45, ha="right")
        ax.set_yticks(range(size))
        ax.set_yticklabels(heatmap_labels)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        data_max = max((max(row) for row in data), default=0) or 1.0
        for i in range(size):
            for j in range(size):
                value = data[i][j]
                display = formatter(value)
                ax.text(
                    j,
                    i,
                    display,
                    ha="center",
                    va="center",
                    color="white" if value > (data_max * 0.6) else "black",
                    fontsize=9,
                )

    fig.suptitle(overview_title, fontsize=14)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    logging.info("Saved confusion heatmap to %s", output_path)


# --------------------------- Logprob Utilities ----------------------------- #


def _extract_target_logprob(
    response_text: str,
    target: str,
    token_logprobs: Optional[List[Dict[str, Any]]],
) -> Tuple[Optional[float], Optional[float]]:
    """Estimate log probability/probability for a target substring in response text."""
    if not token_logprobs or not target:
        return None, None

    if response_text.find(target) == -1:
        return None, None

    combined = "".join(str(entry.get("token", "")) for entry in token_logprobs)
    substring_index = combined.find(target)
    if substring_index == -1:
        # Attempt a whitespace-insensitive match.
        normalized_combined = re.sub(r"\s+", "", combined)
        normalized_target = re.sub(r"\s+", "", target)
        substring_index = normalized_combined.find(normalized_target)
        if substring_index == -1:
            return None, None
        # Unable to map back accurately; fall back to tokens containing pieces of target.
        matching_tokens = [
            entry for entry in token_logprobs if str(entry.get("token", "")) and str(entry.get("token", "")) in target
        ]
    else:
        end_index = substring_index + len(target)
        cumulative = 0
        matching_tokens = []
        for entry in token_logprobs:
            token_text = str(entry.get("token", ""))
            start = cumulative
            end = start + len(token_text)
            cumulative = end
            if end <= substring_index:
                continue
            if start >= end_index:
                break
            matching_tokens.append(entry)

    logprob_sum = 0.0
    valid = False
    for entry in matching_tokens:
        logprob = entry.get("logprob")
        if isinstance(logprob, (int, float)):
            logprob_sum += logprob
            valid = True
        else:
            return None, None

    if not valid:
        return None, None

    probability = math.exp(logprob_sum)
    return logprob_sum, probability


def extract_label_logprob(
    response_text: str,
    label: str,
    token_logprobs: Optional[List[Dict[str, Any]]],
) -> Tuple[Optional[float], Optional[float]]:
    """Estimate the log probability and probability for the label token sequence."""
    if not token_logprobs or not label:
        return None, None

    target = f'"label": "{label}"'
    logprob, probability = _extract_target_logprob(response_text, target, token_logprobs)
    if logprob is not None and probability is not None:
        return logprob, probability
    # Fallback to matching the label string alone (including surrounding quotes).
    fallback_target = f'"{label}"'
    return _extract_target_logprob(response_text, fallback_target, token_logprobs)


def extract_node_echo_logprob(
    response_text: str,
    node_echo: str,
    token_logprobs: Optional[List[Dict[str, Any]]],
) -> Tuple[Optional[float], Optional[float]]:
    """Estimate the log probability/probability for node_echo value in model JSON output."""
    if not token_logprobs or not node_echo:
        return None, None
    target = f'"node_echo": "{node_echo}"'
    return _extract_target_logprob(response_text, target, token_logprobs)


# --------------------------- Main Benchmarking ----------------------------- #


def classify_example(
    connector: ModelConnector,
    example: Example,
    model: str,
    temperature: Optional[float],
    top_p: Optional[float],
    top_k: Optional[int],
    verbosity: Optional[str],
    service_tier: Optional[str],
    include_logprobs: bool,
    reasoning_effort: Optional[str],
    thinking_level: Optional[str],
    effort: Optional[str],
    system_prompt: Optional[str],
    enable_cot: bool,
    include_explanation: bool,
    prompt_layout: str,
    few_shot_context: Optional[List[Example]],
    max_retries: int,
    retry_delay: float,
    validator_client: Optional[ValidatorClient] = None,
    validator_prompt_max_candidates: int = 50,
    validator_prompt_max_chars: int = 8000,
    validator_exhausted_policy: str = "accept_blank_confidence",
    strict_control_acceptance: bool = False,
    cache_padding_text: Optional[str] = None,
    cache_padding_tokens_estimate: int = 0,
    prompt_cache_key: Optional[str] = None,
    gemini_cached_content: Optional[str] = None,
    requesty_auto_cache: Optional[bool] = None,
    openai_cache_breakpoint: bool = False,
    openrouter_cache_control: bool = False,
    prompt_log_detail: str = DEFAULT_PROMPT_LOG_DETAIL,
) -> Tuple[Prediction, List[Dict[str, Any]]]:
    """Query the model and parse the prediction, returning attempt logs."""
    prompt_artifacts = build_prompt_artifacts(
        example=example,
        system_prompt=system_prompt,
        enable_cot=enable_cot,
        include_explanation=include_explanation,
        prompt_layout=prompt_layout,
        few_shot_context=few_shot_context,
        cache_padding_text=cache_padding_text,
        # When using a Gemini CachedContent the system instruction is already stored
        # in the cache; sending it again causes a 400 INVALID_ARGUMENT error.
        suppress_system_message=bool(gemini_cached_content),
    )
    base_messages = prompt_artifacts.messages
    schema_options = (
        {"output_schema": classification_output_schema(include_explanation)}
        if isinstance(connector, SCHEMA_CONNECTORS) else {}
    )
    decision_format = None
    criteria = getattr(connector, "decision_criteria", None)
    decision_model = decision_model_name(model)
    if decision_model:
        if not criteria:
            raise ValueError(f"{decision_model} requires decision criteria.")
        if validator_client is not None:
            raise ValueError(f"{decision_model} does not yet support external validators.")
        include_explanation = False
        state = {}
        if few_shot_context:
            state["labeled_examples"] = [
                build_example_prompt_payload(sample, prompt_layout, include_label=True)
                for sample in few_shot_context
            ]
        state["target"] = build_example_prompt_payload(example, prompt_layout, include_label=False)
        state_text = serialize_prompt_payload(state, prompt_layout)
        decision_format = {"type": "questions", "questions": {"classification": {
            "type": "choice", "instructions": system_prompt, "criteria": criteria,
        }}}
        base_messages = [{"role": "user", "content": state_text}]
        question_text = json.dumps(decision_format, ensure_ascii=False)
        prompt_artifacts = PromptBuildArtifacts(
            base_messages, question_text, state_text,
            estimate_token_count_from_text(question_text), estimate_token_count_from_text(state_text),
        )
    if openai_cache_breakpoint:
        content_type = (
            "input_text"
            if getattr(connector, "client_type", "chat_v1") == "responses_v1"
            else "text"
        )
        base_messages, breakpoint_applied = prepare_openai_explicit_cache_messages(
            base_messages,
            content_type=content_type,
        )
        if not breakpoint_applied:
            logging.warning(
                "Explicit cache breakpoint requested for example %s, but the prompt has no "
                "system/developer message to mark.",
                example.example_id,
            )
    if openrouter_cache_control:
        base_messages, breakpoint_applied = prepare_openrouter_cache_control_messages(
            base_messages
        )
        if not breakpoint_applied:
            logging.warning(
                "OpenRouter cache_control requested for example %s, but the prompt has no "
                "system/developer message to mark.",
                example.example_id,
            )
    validator_patch_message: Optional[Dict[str, str]] = None
    validator_status: Optional[str] = None
    validator_reason: Optional[str] = None
    last_error: Optional[Exception] = None
    latest_raw_response = ""
    latest_prompt_tokens: Optional[int] = None
    latest_completion_tokens: Optional[int] = None
    latest_total_tokens: Optional[int] = None
    validation_failures = 0
    interaction_logs: List[Dict[str, Any]] = []
    resource_exhausted_retry_step = 0

    detail_mode = normalize_prompt_log_detail(prompt_log_detail)
    include_full_prompt_log = detail_mode == PROMPT_LOG_DETAIL_FULL
    provider = getattr(connector, "_provider", "")
    direct_decision = decision_format is not None and system_one_endpoint(
        provider, model, getattr(connector, "_api_base", None)
    ) is not None

    attempt = 0
    while True:
        attempt += 1
        attempt_max_for_telemetry = max(max_retries, attempt)
        messages = copy.deepcopy(base_messages)
        if validator_patch_message is not None:
            messages.append(validator_patch_message)

        if logging.getLogger().isEnabledFor(logging.DEBUG):
            prompt_snapshot = json.dumps(messages, ensure_ascii=False, indent=2)
            logging.debug(
                "Prompt for example %s (attempt %d/%d):\n%s",
                example.example_id,
                attempt,
                attempt_max_for_telemetry,
                prompt_snapshot,
            )

        log_entry: Dict[str, Any] = {
            "attempt": attempt,
            "timestamp": utc_timestamp(),
            "prompt_padding": {
                "applied": bool(cache_padding_text),
                "padding_tokens_estimate": int(cache_padding_tokens_estimate)
                if cache_padding_tokens_estimate > 0
                else 0,
            },
            "prompt_estimate": {
                "shared_prefix_tokens_estimate": prompt_artifacts.shared_prefix_tokens_estimate,
                "variable_tokens_estimate": prompt_artifacts.variable_payload_tokens_estimate,
            },
        }
        if include_full_prompt_log:
            if direct_decision:
                log_entry["request"] = build_system_one_request(
                    normalize_model_for_provider(provider, model), messages[0]["content"], decision_format
                )
            else:
                log_entry["request"] = copy.deepcopy(messages)
        if decision_format is not None:
            if not direct_decision:
                log_entry["response_format"] = decision_format
            log_entry["confidence_source"] = "choice_probability"
            log_entry["span_verification"] = "unavailable"
        attempt_started_at = time.perf_counter()
        try:
            result = connector.complete(
                model=model,
                messages=messages,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                verbosity=verbosity,
                service_tier=service_tier,
                include_logprobs=include_logprobs,
                reasoning_effort=reasoning_effort,
                thinking_level=thinking_level,
                effort=effort,
                prompt_cache_key=prompt_cache_key,
                gemini_cached_content=gemini_cached_content,
                requesty_auto_cache=requesty_auto_cache,
                openai_cache_breakpoint=openai_cache_breakpoint,
                openrouter_cache_control=openrouter_cache_control,
                **({"decision_format": decision_format} if decision_format is not None else {}),
                **schema_options,
            )
            raw = result.text
            latest_raw_response = raw
            latest_prompt_tokens = result.prompt_tokens
            latest_completion_tokens = result.completion_tokens
            latest_total_tokens = result.total_tokens
            log_entry["request_controls"] = {
                "requested": result.request_controls_requested,
                "sent": result.request_controls_sent,
                "rejected": result.request_controls_rejected,
            }
            if result.request_controls_rejected:
                rejection_reasons = set(result.request_controls_rejected.values())
                log_message = (
                    "Request controls were rejected for example %s: %s "
                    "(sent=%s)."
                )
                if rejection_reasons <= {"previously_rejected"}:
                    logging.debug(
                        log_message,
                        example.example_id,
                        result.request_controls_rejected,
                        result.request_controls_sent,
                    )
                else:
                    logging.warning(
                        log_message,
                        example.example_id,
                        result.request_controls_rejected,
                        result.request_controls_sent,
                    )
            if strict_control_acceptance and result.request_controls_requested:
                requested_keys = set(result.request_controls_requested.keys())
                sent_keys = set(result.request_controls_sent.keys())
                rejected_keys = set(result.request_controls_rejected.keys())
                missing_keys = sorted((requested_keys - sent_keys) | rejected_keys)
                if missing_keys:
                    raise RequestedControlRejectedError(
                        "Requested controls were not accepted: "
                        f"{missing_keys}; rejected={result.request_controls_rejected}; "
                        f"sent={result.request_controls_sent}."
                    )
            response_log: Dict[str, Any] = {
                "prompt_tokens": result.prompt_tokens,
                "completion_tokens": result.completion_tokens,
                "total_tokens": result.total_tokens,
                "usage_metadata": result.usage_metadata,
            }
            if result.model_observed:
                response_log["model_observed"] = result.model_observed
            log_entry["duration_seconds"] = round(time.perf_counter() - attempt_started_at, 3)
            if include_full_prompt_log:
                response_log["text"] = raw
            log_entry["response"] = response_log
            if decision_model:
                payload = parse_decision_answer(raw, criteria, decision_model)
            else:
                payload = extract_json_object(raw)
            label = str(payload.get("label", "")).strip()
            if include_explanation:
                explanation = str(payload.get("explanation", "")).strip()
                if not explanation:
                    logging.warning(
                        "Model omitted explanation for example %s despite it being requested.",
                        example.example_id,
                    )
            else:
                explanation = str(payload.get("explanation", "")).strip()
                if explanation:
                    logging.debug(
                        "Model returned an explanation for example %s even though it was not requested; ignoring.",
                        example.example_id,
                    )
                explanation = ""
            confidence_raw = payload.get("confidence")
            confidence = safe_float(confidence_raw, default=0.0)
            if label == "":
                raise EmptyModelLabelError("Model returned empty label.")
            if not math.isfinite(confidence):
                logging.debug(
                    "Invalid confidence %r received for example %s; forcing to 0.0.",
                    confidence_raw,
                    example.example_id,
                )
                confidence = 0.0
            elif not (0.0 <= confidence <= 1.0):
                logging.debug(
                    "Clamping out-of-range confidence %.4f for example %s to [0,1].",
                    confidence,
                    example.example_id,
                )
                confidence = min(1.0, max(0.0, confidence))

            node_echo = str(payload.get("node_echo", "")).strip()
            span_source = str(payload.get("span_source", "")).strip()
            expected_node_echo, expected_span_source = resolve_span_contract(example.node)
            span_source_normalized = span_source.lower()
            expected_span_source_normalized = expected_span_source.lower()

            if decision_format is None and (node_echo != expected_node_echo or span_source_normalized != expected_span_source_normalized):
                validation_failures += 1
                logging.warning(
                    "Model referenced an incorrect span for example %s (node_echo=%r, span_source=%r, expected node_echo=%r, expected span_source=%r).",
                    example.example_id,
                    node_echo,
                    span_source,
                    expected_node_echo,
                    expected_span_source,
                )
                log_entry["status"] = "validation_failed"
                log_entry["validation_error"] = {
                    "node_echo": node_echo,
                    "span_source": span_source,
                    "expected_node_echo": expected_node_echo,
                    "expected_span_source": expected_span_source,
                }
                if validation_failures >= 3 or attempt >= max_retries:
                    logging.error(
                        "Validation failed %d time(s) for example %s; accepting last response but withholding confidence.",
                        validation_failures,
                        example.example_id,
                    )
                    confidence = None
                    log_entry["status"] = "accepted_after_validation"
                else:
                    raise ValueError("Model failed node/span contract; retrying.")

            if validator_client is not None:
                request_id = f"{example.example_id}:{attempt}"
                validator_request: Dict[str, Any] = {
                    "type": "validate",
                    "schema_version": 1,
                    "request_id": request_id,
                    "attempt": {"index": attempt, "max": attempt_max_for_telemetry},
                    "example": {
                        "id": example.example_id,
                        "left_context": example.left_context,
                        "node": example.node,
                        "right_context": example.right_context,
                        "info": example.info,
                        "truth": example.truth,
                        "classification_target": {
                            "focus": expected_span_source,
                            "text": expected_node_echo,
                        },
                    },
                    "prediction": {
                        "label": label,
                        "confidence": confidence,
                        "explanation": explanation,
                        "node_echo": node_echo,
                        "span_source": span_source_normalized,
                        "raw_response": raw,
                    },
                }
                if include_full_prompt_log:
                    log_entry["validator_request"] = validator_request

                try:
                    validator_result = validator_client.validate(validator_request)
                except ValidatorError as exc:
                    raise RuntimeError(f"Validator failed for example {example.example_id}: {exc}") from exc

                if include_full_prompt_log:
                    log_entry["validator_result"] = validator_result
                else:
                    compact_validator_result = _summarize_validator_result(validator_result)
                    if compact_validator_result is not None:
                        log_entry["validator_result"] = compact_validator_result

                action = str(validator_result.get("action", "")).strip().lower()
                reason = str(validator_result.get("reason", "")).strip()

                if action == "accept":
                    normalized = validator_result.get("normalized") or {}
                    normalized_label = str(normalized.get("label", "")).strip()
                    if normalized_label:
                        label = normalized_label
                    validator_status = "accept"
                    validator_reason = reason
                elif action == "abort":
                    log_entry["parsed_payload"] = payload
                    log_entry["status"] = "validator_abort"
                    interaction_logs.append(log_entry)
                    raise RuntimeError(
                        f"Validator aborted example {example.example_id}: {reason or 'no reason provided'}"
                    )
                elif action == "retry":
                    retry_payload = validator_result.get("retry") or {}
                    allowed_labels = retry_payload.get("allowed_labels") or []
                    retry_instruction = str(retry_payload.get("instruction", "")).strip()
                    custom_retry_message = str(retry_payload.get("message", "")).strip()
                    if attempt >= max_retries:
                        if validator_exhausted_policy == "accept_blank_confidence":
                            confidence = None
                            validator_status = "accepted_after_validator"
                            validator_reason = reason or "validator_retry_exhausted"
                            log_entry["status"] = "accepted_after_validator"
                        elif validator_exhausted_policy == "unclassified":
                            label = "unclassified"
                            confidence = None
                            validator_status = "accepted_after_validator"
                            validator_reason = reason or "validator_retry_exhausted"
                            log_entry["status"] = "accepted_after_validator"
                        else:
                            log_entry["status"] = "validator_abort"
                            interaction_logs.append(log_entry)
                            raise RuntimeError(
                                f"Validator requested retry but attempts exhausted for example {example.example_id}."
                            )
                    else:
                        retry_message = render_validator_retry_message(
                            allowed_labels=allowed_labels,
                            instruction=retry_instruction,
                            max_candidates=validator_prompt_max_candidates,
                            max_chars=validator_prompt_max_chars,
                            retry_message=custom_retry_message,
                        )
                        validator_patch_message = {"role": "user", "content": retry_message}
                        log_entry["parsed_payload"] = payload
                        log_entry["status"] = "validator_retry"
                        interaction_logs.append(log_entry)
                        time.sleep(retry_delay)
                        continue
                else:
                    raise RuntimeError(
                        f"Validator returned unknown action={action!r} for example {example.example_id}."
                    )

            total_tokens = result.total_tokens
            if total_tokens is None and result.prompt_tokens is not None and result.completion_tokens is not None:
                total_tokens = result.prompt_tokens + result.completion_tokens

            logging.debug("Response for example %s:\n%s", example.example_id, raw)
            if any(value is not None for value in (result.prompt_tokens, result.completion_tokens, total_tokens)):
                logging.info(
                    "Token usage for example %s -> prompt: %s, completion: %s, total: %s",
                    example.example_id,
                    result.prompt_tokens,
                    result.completion_tokens,
                    total_tokens,
                )

            label_logprob, label_probability = extract_label_logprob(
                raw, label, result.token_logprobs
            )
            if label_logprob is not None and label_probability is not None:
                logging.info(
                    "Label probability for example %s -> logprob: %.4f, probability: %.4f",
                    example.example_id,
                    label_logprob,
                    label_probability,
                )
            node_echo_logprob, node_echo_probability = extract_node_echo_logprob(
                raw, node_echo, result.token_logprobs
            )
            if node_echo_logprob is not None and node_echo_probability is not None:
                logging.info(
                    "Node probability for example %s -> logprob: %.4f, probability: %.4f",
                    example.example_id,
                    node_echo_logprob,
                    node_echo_probability,
                )
            response_log = log_entry.get("response")
            if isinstance(response_log, dict):
                response_log["node_echo_logprob"] = (
                    f"{node_echo_logprob:.6f}" if node_echo_logprob is not None else None
                )
                response_log["node_echo_probability"] = (
                    f"{node_echo_probability:.6f}" if node_echo_probability is not None else None
                )

            log_entry["status"] = log_entry.get("status", "success")
            log_entry["parsed_payload"] = payload
            interaction_logs.append(log_entry)
            return Prediction(
                label=label,
                explanation=explanation,
                confidence=confidence,
                raw_response=raw,
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
                total_tokens=total_tokens,
                label_logprob=label_logprob,
                label_probability=label_probability,
                node_echo=node_echo or None,
                span_source=span_source or None,
                validator_status=validator_status,
                validator_reason=validator_reason,
                shared_prefix_tokens_estimate=prompt_artifacts.shared_prefix_tokens_estimate,
                variable_prompt_tokens_estimate=prompt_artifacts.variable_payload_tokens_estimate,
            ), interaction_logs
        except SUBSCRIPTION_STOPS:
            raise
        except Exception as exc:  # noqa: BLE001 - surface API errors to user
            attempt_duration_seconds = time.perf_counter() - attempt_started_at
            log_entry["duration_seconds"] = round(attempt_duration_seconds, 3)
            last_error = exc
            strict_control_error = (
                strict_control_acceptance and isinstance(exc, RequestedControlRejectedError)
            )
            permanent_billing_error = is_permanent_provider_billing_error(exc)
            resource_exhausted_error = is_retryable_resource_exhausted_error(exc)
            empty_response_error = is_empty_model_response_error(exc)
            timeout_error = is_request_timeout_error(exc)
            provider_cancellation_error = is_retryable_provider_cancellation_error(exc)
            provider_server_error = is_retryable_provider_server_error(exc)
            malformed_response_error = is_malformed_model_response_error(exc)
            request_timeout_seconds = connector.request_timeout_seconds
            if request_timeout_seconds is not None:
                log_entry["configured_request_timeout_seconds"] = request_timeout_seconds
                if timeout_error and attempt_duration_seconds + 0.25 >= request_timeout_seconds:
                    log_entry["timeout_likely_hit_client_limit"] = True
            if isinstance(exc, json.JSONDecodeError) and attempt < max_retries:
                # Give the model deterministic feedback about why the previous output was rejected.
                validator_patch_message = {
                    "role": "user",
                    "content": (
                        "Your previous response was not valid JSON and could not be parsed "
                        f"({exc}).\n"
                        "Return ONLY one syntactically valid JSON object, with properly escaped "
                        'strings and no trailing commas. Do not include Markdown/code fences.'
                    ),
                }
            if "status" not in log_entry:
                log_entry["status"] = "error"
            log_entry["error_type"] = exc.__class__.__name__
            if isinstance(exc, CodexToolActivityError):
                log_entry["error_category"] = "codex_tool_activity"
            elif permanent_billing_error:
                log_entry["error_category"] = "provider_billing"
            elif resource_exhausted_error:
                log_entry["error_category"] = "resource_exhausted"
            elif provider_cancellation_error:
                log_entry["error_category"] = "provider_cancellation"
            elif timeout_error:
                log_entry["error_category"] = "request_timeout"
            elif provider_server_error:
                log_entry["error_category"] = "provider_server_error"
            elif malformed_response_error:
                log_entry["error_category"] = "malformed_provider_response"
            elif isinstance(exc, EmptyModelLabelError):
                log_entry["error_category"] = "empty_model_label"
            log_entry["error"] = str(exc)
            interaction_logs.append(log_entry)
            attempt_limit_base = (
                len(RESOURCE_EXHAUSTED_RETRY_DELAYS_SECONDS) + 1
                if resource_exhausted_error
                else max_retries
            )
            attempt_limit = max(attempt, attempt_limit_base)
            logging.warning(
                "Attempt %d/%d failed for example %s after %.2fs: %s",
                attempt,
                attempt_limit,
                example.example_id,
                attempt_duration_seconds,
                exc,
            )
            if strict_control_error:
                break
            if permanent_billing_error:
                logging.error(
                    "Provider reported a billing failure for example %s; stopping without retrying.",
                    example.example_id,
                )
                break
            if resource_exhausted_error:
                if resource_exhausted_retry_step < len(RESOURCE_EXHAUSTED_RETRY_DELAYS_SECONDS):
                    wait_seconds = RESOURCE_EXHAUSTED_RETRY_DELAYS_SECONDS[resource_exhausted_retry_step]
                    resource_exhausted_retry_step += 1
                    logging.warning(
                        "Resource exhausted for example %s; retry %d/%d in %.0f seconds.",
                        example.example_id,
                        resource_exhausted_retry_step,
                        len(RESOURCE_EXHAUSTED_RETRY_DELAYS_SECONDS),
                        wait_seconds,
                    )
                    time.sleep(wait_seconds)
                    continue
                break
            if provider_cancellation_error and attempt < max_retries:
                logging.warning(
                    "Provider cancelled request for example %s; waiting %.0f seconds before retry.",
                    example.example_id,
                    retry_delay,
                )
                time.sleep(retry_delay)
                continue
            if attempt < max_retries:
                if empty_response_error:
                    logging.warning(
                        "Empty model response detected for example %s; waiting %.0f seconds before retry.",
                        example.example_id,
                        EMPTY_RESPONSE_RETRY_DELAY_SECONDS,
                    )
                    time.sleep(EMPTY_RESPONSE_RETRY_DELAY_SECONDS)
                else:
                    time.sleep(retry_delay)
                continue
            break

    assert last_error is not None
    if isinstance(last_error, (json.JSONDecodeError, JevAnswerValidationError)):
        logging.error(
            "Unable to parse or validate model output for example %s after %d attempt(s); "
            "continuing with fallback label='unclassified' and blank confidence.",
            example.example_id,
            max_retries,
        )
        return Prediction(
            label="unclassified",
            explanation="",
            confidence=None,
            raw_response=latest_raw_response,
            prompt_tokens=latest_prompt_tokens,
            completion_tokens=latest_completion_tokens,
            total_tokens=latest_total_tokens,
            label_logprob=None,
            label_probability=None,
            node_echo=None,
            span_source=None,
            validator_status="accepted_after_parse_error",
            validator_reason=str(last_error),
            shared_prefix_tokens_estimate=prompt_artifacts.shared_prefix_tokens_estimate,
            variable_prompt_tokens_estimate=prompt_artifacts.variable_payload_tokens_estimate,
        ), interaction_logs
    if is_quota_or_rate_limit_error(last_error):
        detail = str(last_error).strip() or last_error.__class__.__name__
        raise ProviderQuotaExceededError(
            f"Provider quota/rate limit exhausted for example {example.example_id}: {detail}"
        ) from last_error
    if is_empty_model_response_error(last_error):
        detail = str(last_error).strip() or last_error.__class__.__name__
        raise ProviderEmptyResponseError(
            "Provider returned empty model responses after retries for "
            f"example {example.example_id}: {detail}"
        ) from last_error
    if isinstance(last_error, EmptyModelLabelError):
        detail = str(last_error).strip() or last_error.__class__.__name__
        logging.error(
            "Model returned blank label for example %s after %d attempt(s); "
            "continuing with fallback label='unclassified' and blank confidence. Detail: %s",
            example.example_id,
            max_retries,
            detail,
        )
        return Prediction(
            label="unclassified",
            explanation="",
            confidence=None,
            raw_response=latest_raw_response,
            prompt_tokens=latest_prompt_tokens,
            completion_tokens=latest_completion_tokens,
            total_tokens=latest_total_tokens,
            label_logprob=None,
            label_probability=None,
            node_echo=None,
            span_source=None,
            validator_status="accepted_after_empty_label",
            validator_reason=detail,
            shared_prefix_tokens_estimate=prompt_artifacts.shared_prefix_tokens_estimate,
            variable_prompt_tokens_estimate=prompt_artifacts.variable_payload_tokens_estimate,
        ), interaction_logs
    if is_request_timeout_error(last_error):
        detail = str(last_error).strip() or last_error.__class__.__name__
        logging.error(
            "Provider request timed out for example %s after %d attempt(s); "
            "continuing with fallback label='unclassified' and blank confidence. Detail: %s",
            example.example_id,
            max_retries,
            detail,
        )
        return Prediction(
            label="unclassified",
            explanation="",
            confidence=None,
            raw_response=latest_raw_response,
            prompt_tokens=latest_prompt_tokens,
            completion_tokens=latest_completion_tokens,
            total_tokens=latest_total_tokens,
            label_logprob=None,
            label_probability=None,
            node_echo=None,
            span_source=None,
            validator_status="accepted_after_request_timeout",
            validator_reason=detail,
            shared_prefix_tokens_estimate=prompt_artifacts.shared_prefix_tokens_estimate,
            variable_prompt_tokens_estimate=prompt_artifacts.variable_payload_tokens_estimate,
        ), interaction_logs
    if is_retryable_provider_cancellation_error(last_error):
        detail = str(last_error).strip() or last_error.__class__.__name__
        logging.error(
            "Provider cancelled request for example %s after %d attempt(s); "
            "continuing with fallback label='unclassified' and blank confidence. Detail: %s",
            example.example_id,
            max_retries,
            detail,
        )
        return Prediction(
            label="unclassified",
            explanation="",
            confidence=None,
            raw_response=latest_raw_response,
            prompt_tokens=latest_prompt_tokens,
            completion_tokens=latest_completion_tokens,
            total_tokens=latest_total_tokens,
            label_logprob=None,
            label_probability=None,
            node_echo=None,
            span_source=None,
            validator_status="accepted_after_provider_cancellation",
            validator_reason=detail,
            shared_prefix_tokens_estimate=prompt_artifacts.shared_prefix_tokens_estimate,
            variable_prompt_tokens_estimate=prompt_artifacts.variable_payload_tokens_estimate,
        ), interaction_logs
    if is_retryable_provider_server_error(last_error):
        detail = str(last_error).strip() or last_error.__class__.__name__
        logging.error(
            "Provider transient server error for example %s after %d attempt(s); "
            "continuing with fallback label='unclassified' and blank confidence. Detail: %s",
            example.example_id,
            max_retries,
            detail,
        )
        return Prediction(
            label="unclassified",
            explanation="",
            confidence=None,
            raw_response=latest_raw_response,
            prompt_tokens=latest_prompt_tokens,
            completion_tokens=latest_completion_tokens,
            total_tokens=latest_total_tokens,
            label_logprob=None,
            label_probability=None,
            node_echo=None,
            span_source=None,
            validator_status="accepted_after_provider_server_error",
            validator_reason=detail,
            shared_prefix_tokens_estimate=prompt_artifacts.shared_prefix_tokens_estimate,
            variable_prompt_tokens_estimate=prompt_artifacts.variable_payload_tokens_estimate,
        ), interaction_logs
    codex_tool_activity = isinstance(last_error, CodexToolActivityError)
    if codex_tool_activity or is_malformed_model_response_error(last_error):
        detail = str(last_error).strip() or last_error.__class__.__name__
        problem = (
            "No tool-free Codex response"
            if codex_tool_activity
            else "Provider returned malformed completion payload"
        )
        logging.error(
            "%s for example %s after %d attempt(s). "
            "Continuing with fallback label='unclassified' and blank confidence. %s",
            problem,
            example.example_id,
            max_retries,
            detail,
        )
        return Prediction(
            label="unclassified",
            explanation="",
            confidence=None,
            raw_response=latest_raw_response,
            prompt_tokens=latest_prompt_tokens,
            completion_tokens=latest_completion_tokens,
            total_tokens=latest_total_tokens,
            label_logprob=None,
            label_probability=None,
            node_echo=None,
            span_source=None,
            validator_status=(
                "codex_tool_activity" if codex_tool_activity else "accepted_after_provider_response_error"
            ),
            validator_reason=detail,
            shared_prefix_tokens_estimate=prompt_artifacts.shared_prefix_tokens_estimate,
            variable_prompt_tokens_estimate=prompt_artifacts.variable_payload_tokens_estimate,
        ), interaction_logs
    if isinstance(last_error, RequestedControlRejectedError):
        raise last_error
    raise RuntimeError(f"Failed to classify example {example.example_id}") from last_error


def parse_batch_member_prediction(
    example: Example,
    payload: Dict[str, Any],
    raw_response: str,
    include_explanation: bool,
    shared_prefix_tokens_estimate: int,
    variable_prompt_tokens_estimate: int,
) -> Prediction:
    """Parse and enforce the per-member response contract for a batch."""
    label = str(payload.get("label", "")).strip()
    if not label:
        raise EmptyModelLabelError("Model returned empty label.")
    explanation = str(payload.get("explanation", "")).strip()
    if not include_explanation:
        explanation = ""
    confidence_raw = payload.get("confidence")
    confidence = safe_float(confidence_raw, default=0.0)
    if not math.isfinite(confidence):
        confidence = 0.0
    else:
        confidence = min(1.0, max(0.0, confidence))
    node_echo = str(payload.get("node_echo", "")).strip()
    span_source = str(payload.get("span_source", "")).strip()
    expected_node_echo, expected_span_source = resolve_span_contract(example.node)
    if (
        node_echo != expected_node_echo
        or span_source.lower() != expected_span_source.lower()
    ):
        raise ValueError(
            "Model failed node/span contract "
            f"(node_echo={node_echo!r}, span_source={span_source!r}, "
            f"expected_node_echo={expected_node_echo!r}, "
            f"expected_span_source={expected_span_source!r})."
        )
    return Prediction(
        label=label,
        explanation=explanation,
        confidence=confidence,
        raw_response=raw_response,
        node_echo=node_echo or None,
        span_source=span_source or None,
        shared_prefix_tokens_estimate=shared_prefix_tokens_estimate,
        variable_prompt_tokens_estimate=variable_prompt_tokens_estimate,
    )


def classify_examples_batch(
    connector: ModelConnector,
    examples: List[Example],
    batch_id: str,
    model: str,
    temperature: Optional[float],
    top_p: Optional[float],
    top_k: Optional[int],
    verbosity: Optional[str],
    service_tier: Optional[str],
    reasoning_effort: Optional[str],
    thinking_level: Optional[str],
    effort: Optional[str],
    system_prompt: Optional[str],
    enable_cot: bool,
    include_explanation: bool,
    prompt_layout: str,
    few_shot_context: Optional[List[Example]],
    max_retries: int,
    retry_delay: float,
    validator_client: Optional[ValidatorClient] = None,
    validator_prompt_max_candidates: int = 50,
    validator_prompt_max_chars: int = 8000,
    strict_control_acceptance: bool = False,
    cache_padding_text: Optional[str] = None,
    cache_padding_tokens_estimate: int = 0,
    prompt_cache_key: Optional[str] = None,
    gemini_cached_content: Optional[str] = None,
    requesty_auto_cache: Optional[bool] = None,
    openai_cache_breakpoint: bool = False,
    openrouter_cache_control: bool = False,
    prompt_log_detail: str = DEFAULT_PROMPT_LOG_DETAIL,
) -> BatchClassificationResult:
    """Classify a batch once, returning invalid/missing members for individual fallback."""
    if len(examples) < 2:
        raise ValueError("Batch classification requires at least two examples.")
    prompt_artifacts = build_batch_prompt_artifacts(
        examples=examples,
        system_prompt=system_prompt,
        enable_cot=enable_cot,
        include_explanation=include_explanation,
        prompt_layout=prompt_layout,
        few_shot_context=few_shot_context,
        cache_padding_text=cache_padding_text,
        suppress_system_message=bool(gemini_cached_content),
    )
    base_messages = prompt_artifacts.messages
    schema_options = (
        {"output_schema": classification_output_schema(include_explanation, batch=True)}
        if isinstance(connector, SCHEMA_CONNECTORS) else {}
    )
    if openai_cache_breakpoint:
        content_type = (
            "input_text"
            if getattr(connector, "client_type", "chat_v1") == "responses_v1"
            else "text"
        )
        base_messages, breakpoint_applied = prepare_openai_explicit_cache_messages(
            base_messages,
            content_type=content_type,
        )
        if not breakpoint_applied:
            logging.warning(
                "Explicit cache breakpoint requested for batch %s, but the prompt has no "
                "system/developer message to mark.",
                batch_id,
            )
    if openrouter_cache_control:
        base_messages, breakpoint_applied = prepare_openrouter_cache_control_messages(
            base_messages
        )
        if not breakpoint_applied:
            logging.warning(
                "OpenRouter cache_control requested for batch %s, but the prompt has no "
                "system/developer message to mark.",
                batch_id,
            )
    expected = {example.example_id: example for example in examples}
    detail_mode = normalize_prompt_log_detail(prompt_log_detail)
    include_full_prompt_log = detail_mode == PROMPT_LOG_DETAIL_FULL
    attempt_logs: List[Dict[str, Any]] = []
    latest_prompt_tokens: Optional[int] = None
    latest_completion_tokens: Optional[int] = None
    latest_total_tokens: Optional[int] = None
    last_error: Optional[Exception] = None
    resource_exhausted_retry_step = 0

    attempt = 0
    while attempt < max(1, max_retries):
        attempt += 1
        messages = copy.deepcopy(base_messages)
        log_entry: Dict[str, Any] = {
            "attempt": attempt,
            "timestamp": utc_timestamp(),
            "prompt_padding": {
                "applied": bool(cache_padding_text),
                "padding_tokens_estimate": int(cache_padding_tokens_estimate)
                if cache_padding_tokens_estimate > 0
                else 0,
            },
            "prompt_estimate": {
                "shared_prefix_tokens_estimate": prompt_artifacts.shared_prefix_tokens_estimate,
                "variable_tokens_estimate": prompt_artifacts.variable_payload_tokens_estimate,
            },
        }
        if include_full_prompt_log:
            log_entry["request"] = copy.deepcopy(messages)
        started_at = time.perf_counter()
        try:
            result = connector.complete(
                model=model,
                messages=messages,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                verbosity=verbosity,
                service_tier=service_tier,
                include_logprobs=False,
                reasoning_effort=reasoning_effort,
                thinking_level=thinking_level,
                effort=effort,
                prompt_cache_key=prompt_cache_key,
                gemini_cached_content=gemini_cached_content,
                requesty_auto_cache=requesty_auto_cache,
                openai_cache_breakpoint=openai_cache_breakpoint,
                openrouter_cache_control=openrouter_cache_control,
                **schema_options,
            )
            raw = result.text
            latest_prompt_tokens = result.prompt_tokens
            latest_completion_tokens = result.completion_tokens
            latest_total_tokens = result.total_tokens
            log_entry["request_controls"] = {
                "requested": result.request_controls_requested,
                "sent": result.request_controls_sent,
                "rejected": result.request_controls_rejected,
            }
            if strict_control_acceptance and result.request_controls_requested:
                requested_keys = set(result.request_controls_requested)
                sent_keys = set(result.request_controls_sent)
                rejected_keys = set(result.request_controls_rejected)
                missing_keys = sorted((requested_keys - sent_keys) | rejected_keys)
                if missing_keys:
                    raise RequestedControlRejectedError(
                        "Requested controls were not accepted: "
                        f"{missing_keys}; rejected={result.request_controls_rejected}; "
                        f"sent={result.request_controls_sent}."
                    )
            response_log: Dict[str, Any] = {
                "prompt_tokens": result.prompt_tokens,
                "completion_tokens": result.completion_tokens,
                "total_tokens": result.total_tokens,
                "usage_metadata": result.usage_metadata,
            }
            if result.model_observed:
                response_log["model_observed"] = result.model_observed
            if include_full_prompt_log:
                response_log["text"] = raw
            log_entry["response"] = response_log
            log_entry["duration_seconds"] = round(time.perf_counter() - started_at, 3)

            payload = extract_json_object(raw)
            members = payload.get("results")
            if not isinstance(members, list):
                raise ValueError('Batch response must contain a top-level "results" array.')

            predictions: Dict[str, Prediction] = {}
            fallback_reasons: Dict[str, str] = {}
            seen: set[str] = set()
            unknown_ids: List[str] = []
            validator_results: Dict[str, Any] = {}
            for member in members:
                if not isinstance(member, dict):
                    continue
                example_id = str(
                    member.get("example_id", member.get("id", ""))
                ).strip()
                if example_id not in expected:
                    if example_id:
                        unknown_ids.append(example_id)
                    continue
                if example_id in seen:
                    predictions.pop(example_id, None)
                    fallback_reasons[example_id] = "duplicate example_id in batch response"
                    continue
                seen.add(example_id)
                example = expected[example_id]
                try:
                    prediction = parse_batch_member_prediction(
                        example=example,
                        payload=member,
                        raw_response=raw,
                        include_explanation=include_explanation,
                        shared_prefix_tokens_estimate=prompt_artifacts.shared_prefix_tokens_estimate,
                        variable_prompt_tokens_estimate=max(
                            1,
                            prompt_artifacts.variable_payload_tokens_estimate
                            // len(examples),
                        ),
                    )
                    if validator_client is not None:
                        expected_node_echo, expected_span_source = resolve_span_contract(
                            example.node
                        )
                        validator_request: Dict[str, Any] = {
                            "type": "validate",
                            "schema_version": 1,
                            "request_id": f"{example_id}:batch:{attempt}",
                            "attempt": {"index": 1, "max": max_retries},
                            "example": {
                                "id": example_id,
                                "left_context": example.left_context,
                                "node": example.node,
                                "right_context": example.right_context,
                                "info": example.info,
                                "truth": example.truth,
                                "classification_target": {
                                    "focus": expected_span_source,
                                    "text": expected_node_echo,
                                },
                            },
                            "prediction": {
                                "label": prediction.label,
                                "confidence": prediction.confidence,
                                "explanation": prediction.explanation,
                                "node_echo": prediction.node_echo,
                                "span_source": prediction.span_source,
                                "raw_response": raw,
                            },
                        }
                        validator_result = validator_client.validate(validator_request)
                        validator_results[example_id] = (
                            validator_result
                            if include_full_prompt_log
                            else _summarize_validator_result(validator_result)
                        )
                        action = str(validator_result.get("action", "")).strip().lower()
                        reason = str(validator_result.get("reason", "")).strip()
                        if action == "accept":
                            normalized = validator_result.get("normalized") or {}
                            normalized_label = str(normalized.get("label", "")).strip()
                            if normalized_label:
                                prediction.label = normalized_label
                            prediction.validator_status = "accept"
                            prediction.validator_reason = reason
                        elif action == "retry":
                            fallback_reasons[example_id] = (
                                reason or "validator requested an individual retry"
                            )
                            continue
                        elif action == "abort":
                            raise RuntimeError(
                                f"Validator aborted example {example_id}: {reason or 'no reason provided'}"
                            )
                        else:
                            raise RuntimeError(
                                f"Validator returned unknown action={action!r} for example {example_id}."
                            )
                    predictions[example_id] = prediction
                except (EmptyModelLabelError, ValueError) as exc:
                    fallback_reasons[example_id] = str(exc)

            for example_id in expected:
                if example_id not in predictions and example_id not in fallback_reasons:
                    fallback_reasons[example_id] = "missing from batch response"

            if (
                not predictions
                and not validator_results
                and attempt < max(1, max_retries)
            ):
                raise ValueError("Batch response contained no valid member predictions.")

            log_entry["status"] = "success" if not fallback_reasons else "partial_success"
            log_entry["parsed_result_ids"] = list(predictions)
            if fallback_reasons:
                log_entry["fallback_reasons"] = fallback_reasons
            if unknown_ids:
                log_entry["unknown_result_ids"] = unknown_ids
            if validator_results:
                log_entry["validator_results"] = validator_results
            attempt_logs.append(log_entry)
            total_tokens = result.total_tokens
            if (
                total_tokens is None
                and result.prompt_tokens is not None
                and result.completion_tokens is not None
            ):
                total_tokens = result.prompt_tokens + result.completion_tokens
            return BatchClassificationResult(
                batch_id=batch_id,
                predictions=predictions,
                fallback_reasons=fallback_reasons,
                attempt_logs=attempt_logs,
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
                total_tokens=total_tokens,
                shared_prefix_tokens_estimate=prompt_artifacts.shared_prefix_tokens_estimate,
                variable_prompt_tokens_estimate=prompt_artifacts.variable_payload_tokens_estimate,
            )
        except SUBSCRIPTION_STOPS:
            raise
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            duration = time.perf_counter() - started_at
            log_entry["duration_seconds"] = round(duration, 3)
            log_entry.setdefault("status", "error")
            log_entry["error_type"] = exc.__class__.__name__
            log_entry["error"] = str(exc)
            permanent_billing_error = is_permanent_provider_billing_error(exc)
            resource_exhausted_error = is_retryable_resource_exhausted_error(exc)
            empty_response_error = is_empty_model_response_error(exc)
            if isinstance(exc, CodexToolActivityError):
                log_entry["error_category"] = "codex_tool_activity"
            elif permanent_billing_error:
                log_entry["error_category"] = "provider_billing"
            elif resource_exhausted_error:
                log_entry["error_category"] = "resource_exhausted"
            elif is_request_timeout_error(exc):
                log_entry["error_category"] = "request_timeout"
            elif is_retryable_provider_server_error(exc):
                log_entry["error_category"] = "provider_server_error"
            attempt_logs.append(log_entry)
            logging.warning(
                "Attempt %d/%d failed for prompt batch %s (%d examples) after %.2fs: %s",
                attempt,
                max(1, max_retries),
                batch_id,
                len(examples),
                duration,
                exc,
            )
            if isinstance(exc, RequestedControlRejectedError) and strict_control_acceptance:
                raise
            if permanent_billing_error:
                detail = str(exc).strip() or exc.__class__.__name__
                raise ProviderQuotaExceededError(
                    f"Provider quota/rate limit exhausted for prompt batch {batch_id}: {detail}"
                ) from exc
            if resource_exhausted_error:
                if resource_exhausted_retry_step < len(
                    RESOURCE_EXHAUSTED_RETRY_DELAYS_SECONDS
                ):
                    wait_seconds = RESOURCE_EXHAUSTED_RETRY_DELAYS_SECONDS[
                        resource_exhausted_retry_step
                    ]
                    resource_exhausted_retry_step += 1
                    time.sleep(wait_seconds)
                    attempt -= 1
                    continue
                detail = str(exc).strip() or exc.__class__.__name__
                raise ProviderQuotaExceededError(
                    f"Provider quota/rate limit exhausted for prompt batch {batch_id}: {detail}"
                ) from exc
            if attempt < max(1, max_retries):
                time.sleep(
                    EMPTY_RESPONSE_RETRY_DELAY_SECONDS
                    if empty_response_error
                    else retry_delay
                )
                continue
            if empty_response_error:
                detail = str(exc).strip() or exc.__class__.__name__
                raise ProviderEmptyResponseError(
                    f"Provider returned empty responses for prompt batch {batch_id}: {detail}"
                ) from exc
            break

    if last_error is not None and is_quota_or_rate_limit_error(last_error):
        detail = str(last_error).strip() or last_error.__class__.__name__
        raise ProviderQuotaExceededError(
            f"Provider quota/rate limit exhausted for prompt batch {batch_id}: {detail}"
        ) from last_error
    reason = str(last_error or "batch response could not be parsed")
    return BatchClassificationResult(
        batch_id=batch_id,
        predictions={},
        fallback_reasons={example.example_id: reason for example in examples},
        attempt_logs=attempt_logs,
        prompt_tokens=latest_prompt_tokens,
        completion_tokens=latest_completion_tokens,
        total_tokens=latest_total_tokens,
        shared_prefix_tokens_estimate=prompt_artifacts.shared_prefix_tokens_estimate,
        variable_prompt_tokens_estimate=prompt_artifacts.variable_payload_tokens_estimate,
    )


def missing_label_metrics_diagnostic(prediction_count: int, truth_label_count: int) -> Tuple[str, str]:
    """Explain why no prediction/truth pairs could be evaluated."""
    if not prediction_count:
        return "no_predictions", "No predictions available; accuracy and other label-based metrics cannot be computed."
    if not truth_label_count:
        return "no_ground_truth_labels", "No ground-truth labels available; accuracy and other label-based metrics cannot be computed."
    return "no_evaluable_pairs", "Predictions and ground-truth labels exist, but none match for evaluation; label-based metrics cannot be computed."


def process_dataset(
    connector: ModelConnector,
    input_path: str,
    output_path: str,
    args: argparse.Namespace,
    include_explanation: bool,
    calibration_enabled: bool,
    label_map: Optional[Dict[str, str]],
    resolved_api_base_url: Optional[str],
    validator_client: Optional[ValidatorClient] = None,
    before_example_hook: Optional[Callable[[], None]] = None,
    run_command: Optional[str] = None,
    run_command_argv: Optional[List[str]] = None,
) -> Tuple[int, int, int, bool]:
    """Run the full evaluation pipeline for a single dataset."""
    logging.info("Loading dataset from %s", input_path)
    examples, extra_field_order = read_examples(input_path)
    logging.info("Loaded %d examples.", len(examples))

    if label_map:
        merge_labels(examples, label_map)

    missing_truth = [ex.example_id for ex in examples if ex.truth is None]
    if missing_truth:
        logging.warning(
            "Found %d example(s) without ground-truth labels. Metrics will skip them.",
            len(missing_truth),
        )

    predictions: Dict[str, Prediction] = {}
    halted_by_quota = False
    stop_reason: Optional[str] = None
    few_shot_count = max(0, args.few_shot_examples)
    worker_threads = max(1, int(getattr(args, "threads", 1) or 1))
    prompt_batch_size = int(getattr(args, "prompt_batch_size", 0) or 0)
    prompt_batching_enabled = prompt_batch_size >= 2
    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_reported_tokens = 0
    cache_pad_target_tokens = max(0, int(getattr(args, "cache_pad_target_tokens", 0) or 0))
    cache_padding_tokens_estimate = 0
    cache_padding_text: Optional[str] = None
    cache_padding_calibration_shared_prefix_tokens: Optional[int] = None
    cache_padding_calibration_example_id: Optional[str] = None
    cache_padding_applied_examples = 0
    cache_padding_missing_prefix_warned = False
    openai_cache_breakpoint = bool(getattr(args, "openai_cache_breakpoint", False))
    openrouter_cache_control = bool(getattr(args, "openrouter_cache_control", False))
    cache_warmup_delay_seconds = max(
        0.0,
        float(getattr(args, "cache_warmup_delay_seconds", 0.0) or 0.0),
    )
    cache_controls_enabled = bool(
        openai_cache_breakpoint
        or openrouter_cache_control
        or getattr(args, "prompt_cache_key", None)
        or getattr(args, "gemini_cached_content", None)
        or getattr(args, "requesty_auto_cache", None) is True
        or cache_pad_target_tokens > 0
    )
    cache_warmup_enabled = bool(
        worker_threads > 1
        and cache_controls_enabled
        and cache_warmup_delay_seconds > 0
    )
    cache_warmup_attempted = False
    cache_warmup_wait_applied = False
    cache_warmup_write_tokens = 0.0

    # When --create_gemini_cache pre-computed a fixed padding, use it for every request
    # instead of calibrating at runtime.  This ensures the system message in each request
    # matches the system instruction stored in the Gemini CachedContent resource.
    gemini_cache_preset_padding = getattr(args, "_gemini_cache_preset_padding", None)
    if gemini_cache_preset_padding:
        cache_padding_text = gemini_cache_preset_padding
        cache_padding_tokens_estimate = estimate_token_count_from_chars(len(gemini_cache_preset_padding))
        cache_padding_calibration_shared_prefix_tokens = 0  # sentinel: skip calibration
        logging.info(
            "Using pre-computed cache padding from --create_gemini_cache (%d chars, ~%d tokens).",
            len(gemini_cache_preset_padding),
            cache_padding_tokens_estimate,
        )
    elif cache_pad_target_tokens > 0:
        logging.info(
            "Cache padding target enabled at %d shared-prefix tokens.",
            cache_pad_target_tokens,
        )

    ensure_directory(output_path)
    ensure_data_layout()
    log_path = resolve_prompt_log_path_for_output(output_path)
    ensure_directory(log_path)
    run_config_snapshot = copy.deepcopy(
        getattr(args, "_run_config_snapshot", build_run_config_snapshot(args))
    )
    fieldnames = [
        "ID",
        "leftContext",
        "node",
        "rightContext",
        "info",
        "truth",
    ]
    if extra_field_order:
        fieldnames.extend(extra_field_order)
    fieldnames.extend(
        [
            "prediction",
            "explanation",
            "confidence",
            "nodeEcho",
            "spanSource",
            "promptTokens",
            "completionTokens",
            "totalTokens",
            "labelLogProb",
            "labelProbability",
            "validatorStatus",
            "validatorReason",
        ]
    )

    resume_mode = bool(getattr(args, "resume", False))
    writer_fieldnames = list(fieldnames)
    reprompt_unclassified = bool(getattr(args, "reprompt_unclassified", False))
    if resume_mode:
        if not os.path.isfile(output_path):
            raise FileNotFoundError(
                f"Resume mode requires an existing output CSV file: {output_path}"
            )
        if os.path.getsize(output_path) <= 0:
            raise ValueError(
                f"Resume mode requires a non-empty output CSV file with a header: {output_path}"
            )
        (
            existing_fieldnames,
            existing_predictions,
            existing_prompt_tokens,
            existing_completion_tokens,
            existing_reported_tokens,
        ) = load_existing_output_predictions(output_path)
        if not existing_fieldnames:
            raise ValueError(
                f"Resume mode requires a valid output CSV header in {output_path}."
            )
        if reprompt_unclassified:
            reprompt_ids = sorted(
                example_id
                for example_id, prediction in existing_predictions.items()
                if is_unclassified_prediction_label(prediction.label)
            )
            if reprompt_ids:
                removed_rows = remove_output_rows_by_id(output_path, set(reprompt_ids))
                logging.info(
                    "Reprompt-unclassified mode: removed %d row(s) across %d ID(s) with prediction='unclassified' from %s.",
                    removed_rows,
                    len(reprompt_ids),
                    output_path,
                )
                (
                    existing_fieldnames,
                    existing_predictions,
                    existing_prompt_tokens,
                    existing_completion_tokens,
                    existing_reported_tokens,
                ) = load_existing_output_predictions(output_path)
            else:
                logging.info(
                    "Reprompt-unclassified mode enabled, but no existing rows with prediction='unclassified' were found."
                )

        writer_fieldnames = existing_fieldnames
        predictions.update(existing_predictions)
        total_prompt_tokens += existing_prompt_tokens
        total_completion_tokens += existing_completion_tokens
        total_reported_tokens += existing_reported_tokens

        missing_writer_fields = {"ID", "prediction"} - set(writer_fieldnames)
        if missing_writer_fields:
            raise ValueError(
                f"Cannot resume writing to {output_path}: missing required columns {sorted(missing_writer_fields)}."
            )

        missing_columns = [name for name in fieldnames if name not in writer_fieldnames]
        if missing_columns:
            logging.warning(
                "Resuming into an older output schema; new rows cannot populate columns: %s",
                ", ".join(missing_columns),
            )

    processed_ids = set(predictions.keys())
    processed_in_input = sum(1 for ex in examples if ex.example_id in processed_ids)
    pending_total = len(examples) - processed_in_input
    pending_examples: List[Example] = []
    seen_ids_for_pending = set(processed_ids)
    for example in examples:
        if example.example_id in seen_ids_for_pending:
            continue
        pending_examples.append(example)
        seen_ids_for_pending.add(example.example_id)
    pending_total = len(pending_examples)
    if resume_mode:
        if pending_total <= 0:
            logging.info(
                "Output already contains all %d input IDs; no new examples to classify.",
                len(examples),
            )
        else:
            first_pending = next((ex for ex in examples if ex.example_id not in processed_ids), None)
            if first_pending is not None:
                logging.info(
                    "Resuming from first unprocessed record ID=%s (%d already processed, %d remaining).",
                    first_pending.example_id,
                    processed_in_input,
                    pending_total,
                )
    if (
        worker_threads > 1
        and cache_pad_target_tokens > 0
        and cache_padding_calibration_shared_prefix_tokens is None
        and pending_examples
    ):
        calibration_example = pending_examples[0]
        calibration_few_shot = select_few_shot_examples(
            examples, calibration_example.example_id, few_shot_count
        )
        calibration_artifacts = build_prompt_artifacts(
            example=calibration_example,
            system_prompt=args.system_prompt,
            enable_cot=args.enable_cot,
            include_explanation=include_explanation,
            prompt_layout=args.prompt_layout,
            few_shot_context=calibration_few_shot,
            cache_padding_text=cache_padding_text,
            suppress_system_message=bool(args.gemini_cached_content),
        )
        shared_prefix_tokens = calibration_artifacts.shared_prefix_tokens_estimate
        if shared_prefix_tokens is None:
            if not cache_padding_missing_prefix_warned:
                logging.warning(
                    "Shared-prefix token estimate unavailable; unable to pre-calibrate cache padding."
                )
                cache_padding_missing_prefix_warned = True
        else:
            cache_padding_missing_prefix_warned = False
            cache_padding_calibration_shared_prefix_tokens = shared_prefix_tokens
            cache_padding_calibration_example_id = calibration_example.example_id
            required_padding_tokens = estimate_required_cache_padding_tokens(
                shared_prefix_tokens,
                cache_pad_target_tokens,
            )
            if required_padding_tokens > 0:
                cache_padding_tokens_estimate = required_padding_tokens
                cache_padding_text = build_cache_padding_text(required_padding_tokens)
                logging.info(
                    "Pre-calibrated cache padding from example %s for multithreaded run: shared_prefix_tokens~%d, target=%d, applying +%d padding units.",
                    calibration_example.example_id,
                    shared_prefix_tokens,
                    cache_pad_target_tokens,
                    cache_padding_tokens_estimate,
                )
            else:
                cache_padding_tokens_estimate = 0
                cache_padding_text = None
                logging.info(
                    "Cache padding target already met on calibration example %s (shared_prefix_tokens~%d, target=%d); no padding will be applied.",
                    calibration_example.example_id,
                    shared_prefix_tokens,
                    cache_pad_target_tokens,
                )

    if resume_mode:
        logging.info("Resuming predictions in %s", output_path)
    else:
        logging.info("Writing predictions to %s", output_path)
    logging.info("Saving prompt/response log to %s", log_path)

    prompt_log_detail = normalize_prompt_log_detail(
        str(getattr(args, "prompt_log_detail", DEFAULT_PROMPT_LOG_DETAIL) or DEFAULT_PROMPT_LOG_DETAIL)
    )
    flush_rows = max(1, int(getattr(args, "flush_rows", DEFAULT_FLUSH_ROWS) or DEFAULT_FLUSH_ROWS))
    flush_seconds = max(
        0.0,
        float(getattr(args, "flush_seconds", DEFAULT_FLUSH_SECONDS) or DEFAULT_FLUSH_SECONDS),
    )

    if not resume_mode and os.path.exists(log_path):
        os.remove(log_path)
    elif resume_mode and os.path.exists(log_path):
        try:
            migrate_legacy_prompt_log_to_ndjson(log_path)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                "Unable to migrate legacy prompt log to NDJSON for resume mode. "
                f"Backup (if created) is kept next to the log. Path: {log_path}. Error: {exc}"
            ) from exc

    run_model_details = build_run_model_details(
        provider=args.provider,
        requested_model=args.model,
        api_base_url=resolved_api_base_url,
        api_key_var=args.api_key_var,
        api_base_var=args.api_base_var,
        gemini_cached_content=args.gemini_cached_content,
    )
    if isinstance(connector, (ClaudeCodeConnector, CodexConnector, AntigravityConnector)):
        run_model_details[SUBSCRIPTION_VERSION_KEYS[run_model_details["provider"]]] = connector.installation.version
    run_metadata_record = build_prompt_log_run_metadata_record(
        run_model_details,
        run_config=run_config_snapshot,
    )
    normalized_command = str(run_command or "").strip()
    command_logged = False
    command_reason = "initial_run"
    if normalized_command:
        if not resume_mode:
            command_logged = True
            command_reason = "initial_run"
        else:
            try:
                last_logged_command = get_last_run_command_from_prompt_log(log_path)
            except Exception as exc:  # noqa: BLE001
                raise RuntimeError(
                    "Unable to read existing prompt log run_command entries for resume mode. "
                    f"Path: {log_path}. Error: {exc}"
                ) from exc
            if not last_logged_command:
                command_logged = True
                command_reason = "initial_run"
            elif last_logged_command != normalized_command:
                command_logged = True
                command_reason = "resume_command_changed"

    log_writer = PromptLogWriter(
        log_path,
        flush_rows=flush_rows,
        flush_seconds=flush_seconds,
    )
    try:
        log_writer.write_record(run_metadata_record)
        if command_logged:
            log_writer.write_record(
                build_run_command_record(
                    command_text=normalized_command,
                    command_argv=run_command_argv,
                    resume_mode=resume_mode,
                    reason=command_reason,
                )
            )
            logging.info(
                "Recorded run command in prompt log%s.",
                " (resume command changed)" if command_reason == "resume_command_changed" else "",
            )
        log_writer.flush_if_needed(force=True)

        file_mode = "a" if resume_mode else "w"
        with open(output_path, file_mode, encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=writer_fieldnames, delimiter=";")
            if not resume_mode:
                writer.writeheader()
            processed_this_run = 0
            rows_since_flush = 0
            last_flush_at = time.perf_counter()

            def flush_outputs(force: bool = False) -> None:
                nonlocal rows_since_flush
                nonlocal last_flush_at
                now = time.perf_counter()
                should_flush = force or rows_since_flush >= flush_rows
                if not should_flush and flush_seconds > 0:
                    should_flush = (now - last_flush_at) >= flush_seconds
                if not should_flush:
                    return
                handle.flush()
                log_writer.flush_if_needed(force=True)
                rows_since_flush = 0
                last_flush_at = now

            def classify_single_example(
                example: Example,
                progress_index: int,
            ) -> Tuple[Prediction, List[Dict[str, Any]], bool]:
                if before_example_hook is not None:
                    before_example_hook()
                logging.info(
                    "Classifying example %s (%d/%d)",
                    example.example_id,
                    progress_index,
                    pending_total,
                )
                few_shot_context = select_few_shot_examples(examples, example.example_id, few_shot_count)
                padding_text_for_example = cache_padding_text
                padding_tokens_for_example = cache_padding_tokens_estimate
                padding_active_for_example = bool(padding_text_for_example)
                prediction, attempt_logs = classify_example(
                    connector=connector,
                    example=example,
                    model=args.model,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    top_k=args.top_k,
                    verbosity=args.verbosity,
                    service_tier=args.service_tier,
                    include_logprobs=args.logprobs,
                    reasoning_effort=args.reasoning_effort,
                    thinking_level=args.thinking_level,
                    effort=args.effort,
                    system_prompt=args.system_prompt,
                    enable_cot=args.enable_cot,
                    include_explanation=include_explanation,
                    prompt_layout=args.prompt_layout,
                    few_shot_context=few_shot_context,
                    max_retries=args.max_retries,
                    retry_delay=args.retry_delay,
                    validator_client=validator_client,
                    validator_prompt_max_candidates=args.validator_prompt_max_candidates,
                    validator_prompt_max_chars=args.validator_prompt_max_chars,
                    validator_exhausted_policy=args.validator_exhausted_policy,
                    strict_control_acceptance=args.strict_control_acceptance,
                    cache_padding_text=padding_text_for_example,
                    cache_padding_tokens_estimate=padding_tokens_for_example,
                    prompt_cache_key=args.prompt_cache_key,
                    gemini_cached_content=args.gemini_cached_content,
                    requesty_auto_cache=args.requesty_auto_cache,
                    openai_cache_breakpoint=openai_cache_breakpoint,
                    openrouter_cache_control=openrouter_cache_control,
                    prompt_log_detail=prompt_log_detail,
                )
                return prediction, attempt_logs, padding_active_for_example

            def merge_prediction_usage(
                prediction: Prediction,
                prompt_tokens: Optional[int],
                completion_tokens: Optional[int],
                total_tokens: Optional[int],
            ) -> None:
                """Attach request usage to exactly one batch member for sum-safe CSV resume."""
                if prompt_tokens is not None:
                    prediction.prompt_tokens = (prediction.prompt_tokens or 0) + prompt_tokens
                if completion_tokens is not None:
                    prediction.completion_tokens = (
                        prediction.completion_tokens or 0
                    ) + completion_tokens
                if total_tokens is not None:
                    prediction.total_tokens = (prediction.total_tokens or 0) + total_tokens

            def classify_prompt_batch(
                batch_examples: List[Example],
                batch_index: int,
                first_progress_index: int,
            ) -> Tuple[
                List[Tuple[Example, Prediction, List[Dict[str, Any]], bool, str]],
                Optional[Dict[str, Any]],
            ]:
                if len(batch_examples) == 1:
                    example = batch_examples[0]
                    prediction, attempt_logs, padding_active = classify_single_example(
                        example,
                        first_progress_index,
                    )
                    return [
                        (
                            example,
                            prediction,
                            attempt_logs,
                            padding_active,
                            "individual_remainder",
                        )
                    ], None
                if before_example_hook is not None:
                    before_example_hook()
                membership_digest = hashlib.sha1(
                    "\0".join(example.example_id for example in batch_examples).encode(
                        "utf-8"
                    )
                ).hexdigest()[:10]
                batch_id = f"batch-{batch_index + 1:06d}-{membership_digest}"
                last_progress_index = first_progress_index + len(batch_examples) - 1
                logging.info(
                    "Classifying prompt batch %s with %d examples (%d-%d/%d)",
                    batch_id,
                    len(batch_examples),
                    first_progress_index,
                    last_progress_index,
                    pending_total,
                )
                batch_ids = [example.example_id for example in batch_examples]
                batch_few_shot = select_few_shot_examples_for_batch(
                    examples,
                    batch_ids,
                    few_shot_count,
                )
                padding_text_for_batch = cache_padding_text
                padding_tokens_for_batch = cache_padding_tokens_estimate
                padding_active_for_batch = bool(padding_text_for_batch)
                result = classify_examples_batch(
                    connector=connector,
                    examples=batch_examples,
                    batch_id=batch_id,
                    model=args.model,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    top_k=args.top_k,
                    verbosity=args.verbosity,
                    service_tier=args.service_tier,
                    reasoning_effort=args.reasoning_effort,
                    thinking_level=args.thinking_level,
                    effort=args.effort,
                    system_prompt=args.system_prompt,
                    enable_cot=args.enable_cot,
                    include_explanation=include_explanation,
                    prompt_layout=args.prompt_layout,
                    few_shot_context=batch_few_shot,
                    max_retries=args.max_retries,
                    retry_delay=args.retry_delay,
                    validator_client=validator_client,
                    validator_prompt_max_candidates=args.validator_prompt_max_candidates,
                    validator_prompt_max_chars=args.validator_prompt_max_chars,
                    strict_control_acceptance=args.strict_control_acceptance,
                    cache_padding_text=padding_text_for_batch,
                    cache_padding_tokens_estimate=padding_tokens_for_batch,
                    prompt_cache_key=args.prompt_cache_key,
                    gemini_cached_content=args.gemini_cached_content,
                    requesty_auto_cache=args.requesty_auto_cache,
                    openai_cache_breakpoint=openai_cache_breakpoint,
                    openrouter_cache_control=openrouter_cache_control,
                    prompt_log_detail=prompt_log_detail,
                )
                member_results: List[
                    Tuple[Example, Prediction, List[Dict[str, Any]], bool, str]
                ] = []
                for offset, example in enumerate(batch_examples):
                    prediction = result.predictions.get(example.example_id)
                    if prediction is not None:
                        member_results.append(
                            (
                                example,
                                prediction,
                                [],
                                padding_active_for_batch,
                                "batch",
                            )
                        )
                        continue
                    reason = result.fallback_reasons.get(
                        example.example_id,
                        "batch result unavailable",
                    )
                    logging.warning(
                        "Falling back to individual classification for example %s from %s: %s",
                        example.example_id,
                        batch_id,
                        reason,
                    )
                    fallback_prediction, fallback_logs, fallback_padding = (
                        classify_single_example(
                            example,
                            first_progress_index + offset,
                        )
                    )
                    member_results.append(
                        (
                            example,
                            fallback_prediction,
                            fallback_logs,
                            fallback_padding,
                            "individual_fallback",
                        )
                    )

                # Batch usage belongs to the request, not to every member. Store it on
                # the first row only so CSV sums and --resume remain exact.
                usage_owner = member_results[0][1]
                merge_prediction_usage(
                    usage_owner,
                    result.prompt_tokens,
                    result.completion_tokens,
                    result.total_tokens,
                )
                if usage_owner.shared_prefix_tokens_estimate is None:
                    usage_owner.shared_prefix_tokens_estimate = (
                        result.shared_prefix_tokens_estimate
                    )
                batch_record = {
                    "record_type": "batch_result",
                    "batch_id": batch_id,
                    "example_ids": batch_ids,
                    "usage_owner_example_id": batch_examples[0].example_id,
                    "attempts": prepare_attempt_logs_for_storage(
                        result.attempt_logs,
                        prompt_log_detail=prompt_log_detail,
                    ),
                    "batch_predictions": list(result.predictions),
                    "individual_fallbacks": result.fallback_reasons,
                }
                return member_results, batch_record

            def commit_prediction(
                example: Example,
                prediction: Prediction,
                attempt_logs: List[Dict[str, Any]],
                padding_active_for_example: bool,
                batch_id: Optional[str] = None,
                batch_source: Optional[str] = None,
            ) -> None:
                nonlocal total_prompt_tokens
                nonlocal total_completion_tokens
                nonlocal total_reported_tokens
                nonlocal cache_padding_applied_examples
                nonlocal cache_padding_text
                nonlocal cache_padding_tokens_estimate
                nonlocal cache_padding_calibration_shared_prefix_tokens
                nonlocal cache_padding_calibration_example_id
                nonlocal cache_padding_missing_prefix_warned
                nonlocal rows_since_flush
                predictions[example.example_id] = prediction
                if padding_active_for_example:
                    cache_padding_applied_examples += 1
                if prediction.prompt_tokens is not None:
                    total_prompt_tokens += prediction.prompt_tokens
                if prediction.completion_tokens is not None:
                    total_completion_tokens += prediction.completion_tokens
                if prediction.total_tokens is not None:
                    total_reported_tokens += prediction.total_tokens

                if cache_pad_target_tokens > 0:
                    if cache_padding_calibration_shared_prefix_tokens is None:
                        shared_prefix_tokens = prediction.shared_prefix_tokens_estimate
                        if shared_prefix_tokens is None:
                            if not cache_padding_missing_prefix_warned:
                                logging.warning(
                                    "Shared-prefix token estimate unavailable; waiting to calibrate cache padding."
                                )
                                cache_padding_missing_prefix_warned = True
                        else:
                            cache_padding_missing_prefix_warned = False
                            cache_padding_calibration_shared_prefix_tokens = shared_prefix_tokens
                            cache_padding_calibration_example_id = example.example_id
                            required_padding_tokens = estimate_required_cache_padding_tokens(
                                shared_prefix_tokens,
                                cache_pad_target_tokens,
                            )
                            if required_padding_tokens > 0:
                                cache_padding_tokens_estimate = required_padding_tokens
                                cache_padding_text = build_cache_padding_text(required_padding_tokens)
                                logging.info(
                                    "Calibrated cache padding from example %s: shared_prefix_tokens~%d, target=%d, applying +%d padding units to subsequent prompts.",
                                    example.example_id,
                                    shared_prefix_tokens,
                                    cache_pad_target_tokens,
                                    cache_padding_tokens_estimate,
                                )
                            else:
                                cache_padding_tokens_estimate = 0
                                cache_padding_text = None
                                logging.info(
                                    "Cache padding target already met on calibration example %s (shared_prefix_tokens~%d, target=%d); no padding will be applied.",
                                    example.example_id,
                                    shared_prefix_tokens,
                                    cache_pad_target_tokens,
                                )

                stored_attempt_logs = prepare_attempt_logs_for_storage(
                    attempt_logs,
                    prompt_log_detail=prompt_log_detail,
                )
                example_record: Dict[str, Any] = {
                    "record_type": "example_result",
                    "example_id": example.example_id,
                    "attempts": stored_attempt_logs,
                    "final_prediction": {
                        "label": prediction.label,
                        "confidence": prediction.confidence,
                        "explanation": prediction.explanation,
                        "truth": example.truth,
                        "validator_status": prediction.validator_status,
                        "validator_reason": prediction.validator_reason,
                    },
                }
                if batch_id:
                    example_record["batch_id"] = batch_id
                    example_record["batch_source"] = batch_source or "batch"
                log_writer.write_record(example_record)

                confidence_str = (
                    f"{prediction.confidence:.4f}" if prediction.confidence is not None else ""
                )
                row = {
                    "ID": example.example_id,
                    "leftContext": example.left_context,
                    "node": example.node,
                    "rightContext": example.right_context,
                    "info": example.info,
                    "truth": example.truth or "",
                    "prediction": prediction.label,
                    "explanation": prediction.explanation,
                    "confidence": confidence_str,
                    "nodeEcho": prediction.node_echo or "",
                    "spanSource": prediction.span_source or "",
                    "promptTokens": prediction.prompt_tokens if prediction.prompt_tokens is not None else "",
                    "completionTokens": prediction.completion_tokens if prediction.completion_tokens is not None else "",
                    "totalTokens": prediction.total_tokens if prediction.total_tokens is not None else "",
                    "labelLogProb": f"{prediction.label_logprob:.6f}" if prediction.label_logprob is not None else "",
                    "labelProbability": f"{prediction.label_probability:.6f}" if prediction.label_probability is not None else "",
                    "validatorStatus": prediction.validator_status or "",
                    "validatorReason": prediction.validator_reason or "",
                }
                for field in extra_field_order:
                    row[field] = example.extras.get(field, "")
                row_to_write = {field: row.get(field, "") for field in writer_fieldnames}
                writer.writerow(row_to_write)
                rows_since_flush += 1
                flush_outputs(force=False)
                processed_ids.add(example.example_id)

            def commit_prompt_batch(
                member_results: List[
                    Tuple[Example, Prediction, List[Dict[str, Any]], bool, str]
                ],
                batch_record: Optional[Dict[str, Any]],
            ) -> None:
                nonlocal processed_this_run
                batch_id = None
                if batch_record is not None:
                    batch_id = str(batch_record.get("batch_id") or "") or None
                    log_writer.write_record(batch_record)
                for (
                    example,
                    prediction,
                    attempt_logs,
                    padding_active,
                    batch_source,
                ) in member_results:
                    processed_this_run += 1
                    commit_prediction(
                        example,
                        prediction,
                        attempt_logs,
                        padding_active,
                        batch_id=batch_id,
                        batch_source=batch_source,
                    )

            def wait_for_cache_propagation(attempt_logs: Any) -> None:
                """Pause before fan-out only when the warm-up request wrote a cache entry."""
                nonlocal cache_warmup_attempted
                nonlocal cache_warmup_wait_applied
                nonlocal cache_warmup_write_tokens
                cache_warmup_attempted = True
                cache_warmup_write_tokens = cache_write_tokens_from_attempt_logs(
                    attempt_logs
                )
                if cache_warmup_write_tokens <= 0:
                    logging.info(
                        "Cache warm-up request reported no cache-write tokens; "
                        "starting the remaining worker threads immediately."
                    )
                    return
                cache_warmup_wait_applied = True
                logging.info(
                    "Cache warm-up request wrote approximately %s token(s); waiting %.1f "
                    "second(s) for cache propagation before starting remaining worker threads.",
                    _normalize_metric_number(cache_warmup_write_tokens),
                    cache_warmup_delay_seconds,
                )
                time.sleep(cache_warmup_delay_seconds)

            if (
                not prompt_batching_enabled
                and cache_warmup_enabled
                and len(pending_examples) > 1
            ):
                logging.info(
                    "Running the first example synchronously to warm the provider cache."
                )
                warm_example = pending_examples[0]
                processed_this_run += 1
                try:
                    (
                        warm_prediction,
                        warm_attempt_logs,
                        warm_padding_active,
                    ) = classify_single_example(warm_example, processed_this_run)
                except (ProviderQuotaExceededError, ProviderEmptyResponseError) as exc:
                    halted_by_quota = True
                    stop_reason = stop_reason or (
                        "repeated_empty_responses" if isinstance(exc, ProviderEmptyResponseError)
                        else "quota_or_rate_limit"
                    )
                    pending_examples = []
                    logging.error("%s", exc)
                    logging.error(
                        "Stopping dataset early during cache warm-up. Partial outputs were "
                        "saved and can be resumed later."
                    )
                else:
                    commit_prediction(
                        warm_example,
                        warm_prediction,
                        warm_attempt_logs,
                        warm_padding_active,
                    )
                    pending_examples = pending_examples[1:]
                    wait_for_cache_propagation(warm_attempt_logs)

            try:
                if prompt_batching_enabled:
                    prompt_batches = [
                        pending_examples[index : index + prompt_batch_size]
                        for index in range(0, len(pending_examples), prompt_batch_size)
                    ]
                    logging.info(
                        "Prompt batching enabled: %d pending example(s) in %d batch(es), maximum %d per request.",
                        len(pending_examples),
                        len(prompt_batches),
                        prompt_batch_size,
                    )
                    warm_batch_completed = False
                    if cache_warmup_enabled and len(prompt_batches) > 1:
                        logging.info(
                            "Running the first prompt batch synchronously to warm the provider cache."
                        )
                        try:
                            warm_member_results, warm_batch_record = classify_prompt_batch(
                                prompt_batches[0],
                                0,
                                1,
                            )
                        except (ProviderQuotaExceededError, ProviderEmptyResponseError) as exc:
                            halted_by_quota = True
                            stop_reason = stop_reason or (
                                "repeated_empty_responses" if isinstance(exc, ProviderEmptyResponseError)
                                else "quota_or_rate_limit"
                            )
                            logging.error("%s", exc)
                            logging.error(
                                "Stopping dataset early during cache warm-up. Partial outputs "
                                "were saved and can be resumed later."
                            )
                        else:
                            commit_prompt_batch(warm_member_results, warm_batch_record)
                            warm_batch_completed = True
                            warm_attempt_logs = (
                                warm_batch_record.get("attempts", [])
                                if isinstance(warm_batch_record, dict)
                                else (
                                    warm_member_results[0][2]
                                    if warm_member_results
                                    else []
                                )
                            )
                            wait_for_cache_propagation(warm_attempt_logs)
                    if halted_by_quota:
                        pass
                    elif worker_threads <= 1 or len(prompt_batches) <= 1:
                        for batch_index, batch_examples in enumerate(prompt_batches):
                            first_progress_index = batch_index * prompt_batch_size + 1
                            try:
                                member_results, batch_record = classify_prompt_batch(
                                    batch_examples,
                                    batch_index,
                                    first_progress_index,
                                )
                            except ProviderQuotaExceededError as exc:
                                halted_by_quota = True
                                stop_reason = stop_reason or "quota_or_rate_limit"
                                logging.error("%s", exc)
                                logging.error(
                                    "Stopping dataset early due to provider quota/rate limit exhaustion. "
                                    "Partial outputs were saved and can be resumed later."
                                )
                                break
                            except ProviderEmptyResponseError as exc:
                                halted_by_quota = True
                                stop_reason = stop_reason or "repeated_empty_responses"
                                logging.error("%s", exc)
                                logging.error(
                                    "Stopping dataset early due to repeated empty model responses. "
                                    "Partial outputs were saved and can be resumed later."
                                )
                                break
                            commit_prompt_batch(member_results, batch_record)
                    else:
                        first_parallel_batch_order = 1 if warm_batch_completed else 0
                        parallel_batch_count = (
                            len(prompt_batches) - first_parallel_batch_order
                        )
                        thread_count = min(worker_threads, parallel_batch_count)
                        max_in_flight = max(thread_count * 2, thread_count)
                        future_to_order: Dict[
                            Future[
                                Tuple[
                                    List[
                                        Tuple[
                                            Example,
                                            Prediction,
                                            List[Dict[str, Any]],
                                            bool,
                                            str,
                                        ]
                                    ],
                                    Optional[Dict[str, Any]],
                                ]
                            ],
                            int,
                        ] = {}
                        buffered_batch_results: Dict[
                            int,
                            Tuple[
                                List[
                                    Tuple[
                                        Example,
                                        Prediction,
                                        List[Dict[str, Any]],
                                        bool,
                                        str,
                                    ]
                                ],
                                Optional[Dict[str, Any]],
                            ],
                        ] = {}
                        next_submit_order = first_parallel_batch_order
                        next_write_order = first_parallel_batch_order
                        terminal_order: Optional[int] = None
                        terminal_exception: Optional[Exception] = None
                        halt_message_logged = False

                        def submit_batch_available(executor: ThreadPoolExecutor) -> None:
                            nonlocal next_submit_order
                            while (
                                terminal_order is None
                                and next_submit_order < len(prompt_batches)
                                and len(future_to_order) < max_in_flight
                            ):
                                order = next_submit_order
                                batch_examples = prompt_batches[order]
                                first_progress_index = order * prompt_batch_size + 1
                                future = executor.submit(
                                    classify_prompt_batch,
                                    batch_examples,
                                    order,
                                    first_progress_index,
                                )
                                future_to_order[future] = order
                                next_submit_order += 1

                        logging.info(
                            "Classifying %d prompt batch(es) using %d worker threads (max in flight: %d).",
                            parallel_batch_count,
                            thread_count,
                            max_in_flight,
                        )
                        with ThreadPoolExecutor(max_workers=thread_count) as executor:
                            submit_batch_available(executor)
                            while future_to_order:
                                done, _ = wait(
                                    list(future_to_order),
                                    return_when=FIRST_COMPLETED,
                                )
                                for completed_future in done:
                                    order = future_to_order.pop(completed_future)
                                    try:
                                        buffered_batch_results[order] = (
                                            completed_future.result()
                                        )
                                    except ProviderQuotaExceededError as exc:
                                        halted_by_quota = True
                                        stop_reason = stop_reason or "quota_or_rate_limit"
                                        if terminal_order is None or order < terminal_order:
                                            terminal_order = order
                                            terminal_exception = exc
                                        if not halt_message_logged:
                                            logging.error("%s", exc)
                                            logging.error(
                                                "Stopping dataset early due to provider quota/rate limit exhaustion. "
                                                "Partial outputs were saved and can be resumed later."
                                            )
                                            halt_message_logged = True
                                    except ProviderEmptyResponseError as exc:
                                        halted_by_quota = True
                                        stop_reason = stop_reason or "repeated_empty_responses"
                                        if terminal_order is None or order < terminal_order:
                                            terminal_order = order
                                            terminal_exception = exc
                                        if not halt_message_logged:
                                            logging.error("%s", exc)
                                            logging.error(
                                                "Stopping dataset early due to repeated empty model responses. "
                                                "Partial outputs were saved and can be resumed later."
                                            )
                                            halt_message_logged = True
                                    except Exception as exc:  # noqa: BLE001
                                        if terminal_order is None or order < terminal_order:
                                            terminal_order = order
                                            terminal_exception = exc

                                if terminal_order is not None:
                                    for future, order in list(future_to_order.items()):
                                        if order >= terminal_order and future.cancel():
                                            future_to_order.pop(future)
                                    for order in list(buffered_batch_results):
                                        if order >= terminal_order:
                                            buffered_batch_results.pop(order, None)

                                while next_write_order in buffered_batch_results:
                                    member_results, batch_record = (
                                        buffered_batch_results.pop(next_write_order)
                                    )
                                    commit_prompt_batch(member_results, batch_record)
                                    next_write_order += 1

                                if terminal_order is None:
                                    submit_batch_available(executor)

                        if terminal_exception is not None and not halted_by_quota:
                            raise terminal_exception
                elif worker_threads <= 1 or len(pending_examples) <= 1:
                    for example in pending_examples:
                        processed_this_run += 1
                        try:
                            prediction, attempt_logs, padding_active_for_example = classify_single_example(
                                example,
                                processed_this_run,
                            )
                        except ProviderQuotaExceededError as exc:
                            halted_by_quota = True
                            stop_reason = stop_reason or "quota_or_rate_limit"
                            logging.error("%s", exc)
                            logging.error(
                                "Stopping dataset early due to provider quota/rate limit exhaustion. "
                                "Partial outputs were saved and can be resumed later."
                            )
                            break
                        except ProviderEmptyResponseError as exc:
                            halted_by_quota = True
                            stop_reason = stop_reason or "repeated_empty_responses"
                            logging.error("%s", exc)
                            logging.error(
                                "Stopping dataset early due to repeated empty model responses. "
                                "Partial outputs were saved and can be resumed later."
                            )
                            break
                        commit_prediction(
                            example,
                            prediction,
                            attempt_logs,
                            padding_active_for_example,
                        )
                else:
                    thread_count = min(worker_threads, len(pending_examples))
                    max_in_flight = max(thread_count * 2, thread_count)
                    logging.info(
                        "Classifying %d pending example(s) using %d worker threads (max in flight: %d).",
                        len(pending_examples),
                        thread_count,
                        max_in_flight,
                    )
                    future_to_order: Dict[
                        Future[Tuple[Prediction, List[Dict[str, Any]], bool]],
                        int,
                    ] = {}
                    buffered_results: Dict[int, Tuple[Prediction, List[Dict[str, Any]], bool]] = {}
                    next_submit_order = 0
                    next_write_order = 0
                    submitted_total = processed_this_run
                    terminal_order: Optional[int] = None
                    terminal_exception: Optional[Exception] = None
                    halt_message_logged = False

                    def submit_available(executor: ThreadPoolExecutor) -> None:
                        nonlocal next_submit_order
                        nonlocal submitted_total
                        while (
                            terminal_order is None
                            and next_submit_order < len(pending_examples)
                            and len(future_to_order) < max_in_flight
                        ):
                            example = pending_examples[next_submit_order]
                            submitted_total += 1
                            future = executor.submit(
                                classify_single_example,
                                example,
                                submitted_total,
                            )
                            future_to_order[future] = next_submit_order
                            next_submit_order += 1

                    with ThreadPoolExecutor(max_workers=thread_count) as executor:
                        submit_available(executor)
                        while future_to_order:
                            done, _ = wait(
                                list(future_to_order.keys()),
                                return_when=FIRST_COMPLETED,
                            )
                            for completed_future in done:
                                order = future_to_order.pop(completed_future)
                                try:
                                    buffered_results[order] = completed_future.result()
                                except ProviderQuotaExceededError as exc:
                                    halted_by_quota = True
                                    stop_reason = stop_reason or "quota_or_rate_limit"
                                    if terminal_order is None or order < terminal_order:
                                        terminal_order = order
                                        terminal_exception = exc
                                    if not halt_message_logged:
                                        logging.error("%s", exc)
                                        logging.error(
                                            "Stopping dataset early due to provider quota/rate limit exhaustion. "
                                            "Partial outputs were saved and can be resumed later."
                                        )
                                        halt_message_logged = True
                                except ProviderEmptyResponseError as exc:
                                    halted_by_quota = True
                                    stop_reason = stop_reason or "repeated_empty_responses"
                                    if terminal_order is None or order < terminal_order:
                                        terminal_order = order
                                        terminal_exception = exc
                                    if not halt_message_logged:
                                        logging.error("%s", exc)
                                        logging.error(
                                            "Stopping dataset early due to repeated empty model responses. "
                                            "Partial outputs were saved and can be resumed later."
                                        )
                                        halt_message_logged = True
                                except Exception as exc:  # noqa: BLE001
                                    if terminal_order is None or order < terminal_order:
                                        terminal_order = order
                                        terminal_exception = exc

                            if terminal_order is not None:
                                for future, order in list(future_to_order.items()):
                                    if order >= terminal_order and future.cancel():
                                        future_to_order.pop(future)
                                for order in list(buffered_results.keys()):
                                    if order >= terminal_order:
                                        buffered_results.pop(order, None)

                            while next_write_order in buffered_results:
                                prediction, attempt_logs, padding_active_for_example = buffered_results.pop(
                                    next_write_order
                                )
                                example = pending_examples[next_write_order]
                                processed_this_run += 1
                                commit_prediction(
                                    example,
                                    prediction,
                                    attempt_logs,
                                    padding_active_for_example,
                                )
                                next_write_order += 1

                            if terminal_order is None:
                                submit_available(executor)

                    if terminal_exception is not None and not halted_by_quota:
                        raise terminal_exception
            finally:
                flush_outputs(force=True)
    except SUBSCRIPTION_STOPS as exc:
        halted_by_quota = True
        stop_reason = exc.reason
        logging.error("%s", exc)
        log_writer.write_record({
            "record_type": "run_error",
            "timestamp": utc_timestamp(),
            "error_category": exc.reason,
            "error": str(exc),
        })
    finally:
        log_writer.close()

    logging.info("Saved prompt log to %s", log_path)

    metrics_output = build_artifact_path(output_path, "_metrics.json", DEFAULT_METRICS_DIR)

    missing_predictions = [
        ex.example_id for ex in examples if ex.example_id not in predictions
    ]
    if missing_predictions:
        if halted_by_quota:
            logging.warning(
                "Stopped with %d unprocessed example(s); first pending IDs: %s",
                len(missing_predictions),
                missing_predictions[:5],
            )
        else:
            raise RuntimeError(
                f"Missing predictions for {len(missing_predictions)} example(s), "
                f"including {missing_predictions[:5]}."
            )

    if bool(getattr(args, "no_metrics", False)):
        logging.info(
            "--no_metrics set; skipping metrics JSON, confusion heatmap, calibration plot, "
            "agreement refresh and compact metrics catalogue."
        )
        if total_prompt_tokens or total_completion_tokens or total_reported_tokens:
            total_token_usage = (
                total_reported_tokens
                if total_reported_tokens
                else total_prompt_tokens + total_completion_tokens
            )
            logging.info(
                "Aggregate token usage -> prompt: %s, completion: %s, total: %s",
                total_prompt_tokens or "N/A",
                total_completion_tokens or "N/A",
                total_token_usage,
            )
        if not bool(getattr(args, "_suppress_unclassified_resume_hint", False)):
            log_unclassified_resume_hint(
                output_path=output_path,
                predictions=predictions,
                reprompt_unclassified=reprompt_unclassified,
            )
        return total_prompt_tokens, total_completion_tokens, total_reported_tokens, halted_by_quota

    evaluated_examples = [
        ex for ex in examples if ex.truth is not None and ex.example_id in predictions
    ]
    evaluated_truths = [ex.truth for ex in evaluated_examples]
    evaluated_preds = [predictions[ex.example_id].label for ex in evaluated_examples]

    confidences: List[float] = []
    correctness: List[bool] = []
    for example in examples:
        prediction = predictions.get(example.example_id)
        if prediction is None or example.truth is None or prediction.confidence is None:
            continue
        correctness.append(prediction.label == example.truth)
        confidences.append(prediction.confidence)

    log_records = load_existing_prompt_log(log_path)
    if run_model_details.get("provider") in SUBSCRIPTION_PROVIDERS:
        run_model_details = extract_model_details_from_log_records(log_records) or run_model_details
    prompt_time_window = compute_prompt_time_window(log_records)
    configured_controls = {
        "reasoning_effort": args.reasoning_effort,
        "thinking_level": args.thinking_level,
        "effort": args.effort,
        "verbosity": args.verbosity,
        "prompt_cache_key": args.prompt_cache_key,
        "openai_cache_breakpoint": (
            "explicit" if openai_cache_breakpoint else None
        ),
        "openrouter_cache_control": (
            "ephemeral" if openrouter_cache_control else None
        ),
        "gemini_cached_content": args.gemini_cached_content,
        "requesty_auto_cache": args.requesty_auto_cache,
    }
    request_control_summary = compute_request_control_summary(log_records, configured_controls)
    usage_metadata_summary = compute_usage_metadata_summary(log_records)
    token_usage_totals = compute_token_usage_totals(log_records)
    cache_padding_summary = {
        "enabled": cache_pad_target_tokens > 0,
        "target_shared_prefix_tokens": cache_pad_target_tokens,
        "calibration_shared_prefix_tokens": cache_padding_calibration_shared_prefix_tokens,
        # Backwards-compatible aliases kept for existing dashboards.
        "target_prompt_tokens": cache_pad_target_tokens,
        "calibration_prompt_tokens": cache_padding_calibration_shared_prefix_tokens,
        "calibration_example_id": cache_padding_calibration_example_id,
        "applied_padding_tokens_estimate": cache_padding_tokens_estimate,
        "examples_with_padding_applied": cache_padding_applied_examples,
    }

    metrics: Dict[str, Any] = {
        "model_details": run_model_details,
        "run_config": copy.deepcopy(run_config_snapshot),
        "source_input_csv": normalize_metrics_path_reference(input_path, DEFAULT_INPUT_DIR),
        "source_output_csv": normalize_metrics_path_reference(output_path, DEFAULT_OUTPUT_DIR),
        "source_labels_csv": (
            normalize_metrics_path_reference(resolve_user_path(args.labels), DEFAULT_INPUT_DIR)
            if getattr(args, "labels", None)
            else ""
        ),
        "task_name": str(getattr(args, "task_name", "") or "").strip(),
        "prompt_layout": args.prompt_layout,
        "task_description": str(getattr(args, "task_description", "") or "").strip(),
        "tags": normalize_metrics_tags_value(getattr(args, "tags", "")),
        "cache_padding": cache_padding_summary,
        "cache_warmup": {
            "enabled": cache_warmup_enabled,
            "delay_seconds": cache_warmup_delay_seconds,
            "attempted": cache_warmup_attempted,
            "wait_applied": cache_warmup_wait_applied,
            "reported_cache_write_tokens": _normalize_metric_number(
                cache_warmup_write_tokens
            ),
        },
        "request_control_summary": request_control_summary,
        "usage_metadata_summary": usage_metadata_summary,
        "token_usage_totals": token_usage_totals,
        "truth_label_count": sum(ex.truth is not None for ex in examples),
        "stop_reason": stop_reason,
        "prediction_count": len(predictions),
        "evaluated_example_count": len(evaluated_truths),
        "calibration_metrics": compute_calibration_metrics(confidences, correctness),
    }
    metrics.update(prompt_time_window)
    metrics.update(compute_mean_request_duration(log_records, metrics))
    if evaluated_truths:
        metrics.update(compute_metrics(evaluated_truths, evaluated_preds))
        metrics["label_metrics_available"] = True
    else:
        metrics["label_metrics_available"] = False
        reason, message = missing_label_metrics_diagnostic(len(predictions), metrics["truth_label_count"])
        metrics["label_metrics_reason"] = reason
        logging.warning("%s", message)

    # Keep an explicitly curated display name when resuming or recalculating.
    display_model = str((load_metrics_payload(metrics_output) or {}).get("model") or "").strip()
    if display_model:
        metrics["model"] = display_model
    metrics = ensure_metrics_metadata_fields(metrics, metrics_output)
    with open(metrics_output, "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, ensure_ascii=False)
    logging.info("Saved metrics to %s", metrics_output)

    if metrics.get("overall_time_seconds") is not None:
        logging.info(
            "Active prompt runtime: %.2f seconds "
            "(first prompt: %s; last prompt: %s; resume gaps excluded)",
            metrics["overall_time_seconds"],
            metrics["first_prompt_timestamp"],
            metrics["last_prompt_timestamp"],
        )
    if getattr(args, "confusion_heatmap", True) and metrics.get("labels"):
        heatmap_path = build_artifact_path(output_path, "_confusion_heatmap.png", DEFAULT_METRICS_DIR)
        generate_confusion_heatmap(metrics, heatmap_path)

    configured_controls_non_null = request_control_summary.get("configured", {})
    if configured_controls_non_null:
        per_control = request_control_summary.get("per_control", {})
        for control_name, configured_value in configured_controls_non_null.items():
            control_stats = per_control.get(control_name, {})
            logging.info(
                "Control '%s=%s' summary -> requested attempts: %s, accepted: %s, rejected: %s.",
                control_name,
                configured_value,
                control_stats.get("requested_attempts", 0),
                control_stats.get("accepted_attempts", 0),
                control_stats.get("rejected_attempts", 0),
            )

    if usage_metadata_summary.get("attempts_with_usage_metadata", 0):
        logging.info(
            "Usage metadata summary -> attempts with metadata: %s, cache-signaled attempts: %s, cached tokens (estimate): %s.",
            usage_metadata_summary.get("attempts_with_usage_metadata", 0),
            usage_metadata_summary.get("attempts_with_cached_token_signals", 0),
            usage_metadata_summary.get("cached_tokens_total_estimate", 0),
        )
        gemini_cached_token_total = usage_metadata_summary.get(
            "gemini_cached_content_token_count_total", 0
        )
        gemini_cached_attempts = usage_metadata_summary.get(
            "attempts_with_gemini_cached_content_token_signals", 0
        )
        if gemini_cached_attempts or gemini_cached_token_total:
            logging.info(
                "Gemini cache metadata -> attempts with cachedContentTokenCount: %s, total cachedContentTokenCount: %s.",
                gemini_cached_attempts,
                gemini_cached_token_total,
            )
        elif (
            str(getattr(args, "provider", "")).strip().lower() == "google"
            or "gemini" in str(getattr(args, "model", "")).strip().lower()
        ):
            if getattr(args, "gemini_cached_content", None):
                logging.warning(
                    "Gemini cached content was configured but usage metadata did not report cachedContentTokenCount."
                )
            elif cache_pad_target_tokens > 0:
                logging.warning(
                    "Cache padding was applied (target %d tokens) but Gemini did not report any cachedContentTokenCount. "
                    "Implicit caching may not be supported for this model or endpoint, or the cache was not yet warm. "
                    "For reliable caching, create a CachedContent resource and pass it via --gemini_cached_content.",
                    cache_pad_target_tokens,
                )

    if cache_pad_target_tokens > 0:
        logging.info(
            "Cache padding summary -> target shared-prefix: %d, calibration shared-prefix tokens: %s, applied padding units: %d, padded examples: %d.",
            cache_pad_target_tokens,
            cache_padding_calibration_shared_prefix_tokens
            if cache_padding_calibration_shared_prefix_tokens is not None
            else "N/A",
            cache_padding_tokens_estimate,
            cache_padding_applied_examples,
        )

    if calibration_enabled and confidences and correctness:
        calibration_path = build_artifact_path(output_path, "_calibration.png", DEFAULT_METRICS_DIR)
        generate_calibration_plot(confidences, correctness, calibration_path)

    if "accuracy" in metrics:
        accuracy = metrics.get("accuracy", 0.0)
        logging.info("Overall accuracy: %.2f%%", accuracy * 100)
        logging.info("Cohen's Kappa: %.3f", metrics.get("cohen_kappa", 0.0))
        logging.info("Macro F1: %.3f", metrics.get("macro_f1", 0.0))
        logging.info("Label breakdown:")
        for label, stats in metrics["per_label"].items():
            logging.info(
                "  %s -> precision: %.3f, recall: %.3f, f1: %.3f, support: %d",
                label,
                stats["precision"],
                stats["recall"],
                stats["f1"],
                stats["support"],
            )

    if total_prompt_tokens or total_completion_tokens or total_reported_tokens:
        total_token_usage = (
            total_reported_tokens
            if total_reported_tokens
            else total_prompt_tokens + total_completion_tokens
        )
        logging.info(
            "Aggregate token usage -> prompt: %s, completion: %s, total: %s",
            total_prompt_tokens or "N/A",
            total_completion_tokens or "N/A",
            total_token_usage,
        )

    if not bool(getattr(args, "_suppress_unclassified_resume_hint", False)):
        log_unclassified_resume_hint(
            output_path=output_path,
            predictions=predictions,
            reprompt_unclassified=reprompt_unclassified,
        )

    refresh_agreement_summary_best_effort(f"writing metrics for {os.path.basename(output_path)}")

    return total_prompt_tokens, total_completion_tokens, total_reported_tokens, halted_by_quota


def process_metrics_only_output(
    output_path: str,
    args: argparse.Namespace,
    calibration_enabled: bool,
    label_map: Optional[Dict[str, str]],
) -> Tuple[int, int, int]:
    """Compute metrics from an already-produced output CSV without model/API calls."""
    resolved_output = resolve_user_path(output_path)

    (
        existing_fieldnames,
        predictions,
        total_prompt_tokens,
        total_completion_tokens,
        total_reported_tokens,
    ) = load_existing_output_predictions(resolved_output)
    if not existing_fieldnames:
        raise InputCSVError(f'CSV file "{resolved_output}" has no header. Supply an existing benchmark output CSV.')

    truth_by_id, has_truth_column = read_truth_labels_from_output(resolved_output)
    if not has_truth_column and not label_map:
        logging.warning(
            "Output CSV %s has no truth column and --labels was not provided; checking existing metrics for recoverable scores.",
            resolved_output,
        )

    if label_map:
        overridden = 0
        labels_not_in_output = 0
        for example_id, truth in label_map.items():
            if example_id in predictions:
                truth_by_id[example_id] = truth
                overridden += 1
            else:
                labels_not_in_output += 1
        logging.info(
            "Applied --labels overrides to %d prediction row(s) in %s.",
            overridden,
            resolved_output,
        )
        if labels_not_in_output:
            logging.warning(
                "Label file contains %d ID(s) not present in %s; they were ignored.",
                labels_not_in_output,
                resolved_output,
            )

    missing_truth = [
        example_id
        for example_id in predictions
        if not str(truth_by_id.get(example_id) or "").strip()
    ]
    if missing_truth:
        logging.warning(
            "Found %d prediction row(s) without ground-truth labels in %s. Metrics will skip them.",
            len(missing_truth),
            resolved_output,
        )

    evaluated_ids = [
        example_id
        for example_id in predictions
        if str(truth_by_id.get(example_id) or "").strip()
    ]
    evaluated_truths = [str(truth_by_id[example_id]).strip() for example_id in evaluated_ids]
    evaluated_preds = [predictions[example_id].label for example_id in evaluated_ids]

    confidences: List[float] = []
    correctness: List[bool] = []
    for example_id in evaluated_ids:
        prediction = predictions.get(example_id)
        truth = str(truth_by_id.get(example_id) or "").strip()
        if prediction is None or not truth or prediction.confidence is None:
            continue
        correctness.append(prediction.label == truth)
        confidences.append(prediction.confidence)

    ensure_data_layout()
    log_path = resolve_prompt_log_path_for_output(resolved_output)
    log_records = load_existing_prompt_log(log_path)
    prompt_time_window = compute_prompt_time_window(log_records)
    configured_controls = {
        "reasoning_effort": None,
        "thinking_level": None,
        "effort": None,
        "verbosity": None,
        "prompt_cache_key": None,
        "openai_cache_breakpoint": None,
        "openrouter_cache_control": None,
        "gemini_cached_content": None,
        "requesty_auto_cache": None,
    }
    request_control_summary = compute_request_control_summary(log_records, configured_controls)
    usage_metadata_summary = compute_usage_metadata_summary(log_records)
    token_usage_totals = compute_token_usage_totals(log_records)
    existing_metrics_payload = load_metrics_payload(resolve_metrics_artifact_path_for_output(resolved_output))
    recovered_run_config = extract_run_config_from_log_records(log_records)
    if not recovered_run_config and existing_metrics_payload is not None:
        recovered_run_config = normalize_resume_run_config(existing_metrics_payload.get("run_config"))
    run_model_details = extract_model_details_from_log_records(log_records)
    if not run_model_details and existing_metrics_payload is not None:
        existing_model_details = existing_metrics_payload.get("model_details")
        if isinstance(existing_model_details, dict):
            run_model_details = copy.deepcopy(existing_model_details)
    if not run_model_details:
        run_model_details = build_run_model_details(
            provider=getattr(args, "provider", "openai"),
            requested_model=str(getattr(args, "model", "") or ""),
            api_base_url=None,
            api_key_var=getattr(args, "api_key_var", None),
            api_base_var=getattr(args, "api_base_var", None),
            gemini_cached_content=None,
        )
    cache_padding_summary = {
        "enabled": False,
        "target_shared_prefix_tokens": 0,
        "calibration_shared_prefix_tokens": None,
        "target_prompt_tokens": 0,
        "calibration_prompt_tokens": None,
        "calibration_example_id": None,
        "applied_padding_tokens_estimate": 0,
        "examples_with_padding_applied": 0,
    }
    existing_cache_padding = (existing_metrics_payload or {}).get("cache_padding")
    if isinstance(existing_cache_padding, dict):
        cache_padding_summary.update(copy.deepcopy(existing_cache_padding))

    metrics_output = build_artifact_path(resolved_output, "_metrics.json", DEFAULT_METRICS_DIR)
    recovered_input_paths = normalize_resume_value(
        "input",
        (recovered_run_config or {}).get("input"),
    )
    recovered_input_path = recovered_input_paths[0] if recovered_input_paths else ""
    existing_task_name = str((existing_metrics_payload or {}).get("task_name") or "").strip()
    existing_prompt_layout = str((existing_metrics_payload or {}).get("prompt_layout") or "").strip()
    existing_task_description = str((existing_metrics_payload or {}).get("task_description") or "").strip()
    existing_tags = normalize_metrics_tags_value((existing_metrics_payload or {}).get("tags"))
    recovered_task_name = str((recovered_run_config or {}).get("task_name") or "").strip()
    recovered_prompt_layout = str((recovered_run_config or {}).get("prompt_layout") or "").strip()
    recovered_task_description = str((recovered_run_config or {}).get("task_description") or "").strip()
    recovered_tags = normalize_metrics_tags_value((recovered_run_config or {}).get("tags"))
    task_name_value = str(getattr(args, "task_name", "") or "").strip() or existing_task_name or recovered_task_name
    prompt_layout_value = existing_prompt_layout or recovered_prompt_layout or None
    task_description_value = (
        str(getattr(args, "task_description", "") or "").strip()
        or existing_task_description
        or recovered_task_description
    )
    tags_value = (
        normalize_metrics_tags_value(getattr(args, "tags", ""))
        or existing_tags
        or recovered_tags
    )
    metrics: Dict[str, Any] = {
        "model_details": run_model_details,
        "run_config": copy.deepcopy(recovered_run_config) if recovered_run_config else {},
        "source_input_csv": normalize_metrics_path_reference(
            (existing_metrics_payload or {}).get("source_input_csv")
            or recovered_input_path
            or "",
            DEFAULT_INPUT_DIR,
        ),
        "source_output_csv": normalize_metrics_path_reference(resolved_output, DEFAULT_OUTPUT_DIR),
        "source_labels_csv": normalize_metrics_path_reference(
            (existing_metrics_payload or {}).get("source_labels_csv")
            or (recovered_run_config or {}).get("labels")
            or "",
            DEFAULT_INPUT_DIR,
        ),
        "task_name": task_name_value,
        "prompt_layout": prompt_layout_value,
        "task_description": task_description_value,
        "tags": tags_value,
        "cache_padding": cache_padding_summary,
        "request_control_summary": request_control_summary,
        "usage_metadata_summary": usage_metadata_summary,
        "token_usage_totals": token_usage_totals,
        "mode": "metrics_only",
        "truth_label_count": sum(
            bool(str(truth or "").strip())
            for truth in {**truth_by_id, **(label_map or {})}.values()
        ),
        "stop_reason": (existing_metrics_payload or {}).get("stop_reason"),
        "prediction_count": len(predictions),
        "evaluated_example_count": len(evaluated_truths),
        "calibration_metrics": compute_calibration_metrics(confidences, correctness),
    }
    if prompt_time_window["overall_time_seconds"] is None:
        # Keep saved timing when the original log is no longer available.
        prompt_time_window = {
            key: (existing_metrics_payload or {}).get(key) for key in prompt_time_window
        }
    metrics.update(prompt_time_window)
    metrics.update(compute_mean_request_duration(log_records, metrics))
    if label_map and has_truth_column:
        metrics["truth_source"] = "labels_csv_override_with_output_fallback"
    elif label_map:
        metrics["truth_source"] = "labels_csv"
    elif has_truth_column:
        metrics["truth_source"] = "output_csv_truth_column"
    else:
        metrics["truth_source"] = "none"

    if evaluated_truths:
        metrics.update(compute_metrics(evaluated_truths, evaluated_preds))
        metrics["label_metrics_available"] = True
    else:
        restored_label_metrics = restore_label_metrics_from_existing_payload(existing_metrics_payload)
        if restored_label_metrics:
            metrics.update(restored_label_metrics)
            metrics["label_metrics_available"] = True
            metrics["truth_source"] = "existing_metrics_artifact"
            metrics.pop("label_metrics_reason", None)
            logging.info(
                "Recovered label metrics from existing metrics artifact for %s because direct truth labels were unavailable.",
                resolved_output,
            )
        else:
            metrics["label_metrics_available"] = False
            reason, message = missing_label_metrics_diagnostic(len(predictions), metrics["truth_label_count"])
            metrics["label_metrics_reason"] = reason
            logging.warning("%s: %s", resolved_output, message)

    # Keep an explicitly curated display name when resuming or recalculating.
    display_model = str((load_metrics_payload(metrics_output) or {}).get("model") or "").strip()
    if display_model:
        metrics["model"] = display_model
    metrics = ensure_metrics_metadata_fields(metrics, metrics_output)
    with open(metrics_output, "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, ensure_ascii=False)
    logging.info("Saved metrics to %s", metrics_output)
    if getattr(args, "confusion_heatmap", True) and metrics.get("labels"):
        heatmap_path = build_artifact_path(resolved_output, "_confusion_heatmap.png", DEFAULT_METRICS_DIR)
        generate_confusion_heatmap(metrics, heatmap_path)

    if calibration_enabled and confidences and correctness:
        calibration_path = build_artifact_path(resolved_output, "_calibration.png", DEFAULT_METRICS_DIR)
        generate_calibration_plot(confidences, correctness, calibration_path)

    if "accuracy" in metrics:
        accuracy = metrics.get("accuracy", 0.0)
        logging.info("Overall accuracy: %.2f%%", accuracy * 100)
        logging.info("Cohen's Kappa: %.3f", metrics.get("cohen_kappa", 0.0))
        logging.info("Macro F1: %.3f", metrics.get("macro_f1", 0.0))

    if total_prompt_tokens or total_completion_tokens or total_reported_tokens:
        total_token_usage = (
            total_reported_tokens
            if total_reported_tokens
            else total_prompt_tokens + total_completion_tokens
        )
        logging.info(
            "Aggregate token usage -> prompt: %s, completion: %s, total: %s",
            total_prompt_tokens or "N/A",
            total_completion_tokens or "N/A",
            total_token_usage,
        )

    refresh_agreement_summary_best_effort(f"metrics-only refresh for {os.path.basename(resolved_output)}")

    return total_prompt_tokens, total_completion_tokens, total_reported_tokens


def process_dataset_with_unclassified_retries(
    *,
    connector: ModelConnector,
    input_path: str,
    output_path: str,
    args: argparse.Namespace,
    include_explanation: bool,
    calibration_enabled: bool,
    label_map: Optional[Dict[str, str]],
    resolved_api_base_url: Optional[str],
    validator_client: Optional[ValidatorClient],
    before_example_hook: Optional[Callable[[], None]],
    run_command: Optional[str] = None,
    run_command_argv: Optional[List[str]] = None,
) -> Tuple[int, int, int, bool]:
    """Run one dataset, optionally auto-retrying remaining unclassified rows."""
    auto_repeat_unclassified = bool(getattr(args, "repeat_unclassified", False))
    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_reported_tokens = 0
    previous_unclassified_ids: Optional[set[str]] = None
    pass_index = 1

    current_run_command = run_command
    current_run_command_argv = copy.deepcopy(run_command_argv)
    current_args = copy.deepcopy(args)

    while True:
        current_args._suppress_unclassified_resume_hint = auto_repeat_unclassified
        current_args._run_config_snapshot = build_run_config_snapshot(current_args)

        if auto_repeat_unclassified and pass_index > 1:
            logging.info(
                "Auto-repeat-unclassified pass %d: resuming %s with --unclassified.",
                pass_index,
                output_path,
            )

        (
            prompt_tokens,
            completion_tokens,
            reported_tokens,
            halted_by_quota,
        ) = process_dataset(
            connector=connector,
            input_path=input_path,
            output_path=output_path,
            args=current_args,
            include_explanation=include_explanation,
            calibration_enabled=calibration_enabled,
            label_map=label_map,
            resolved_api_base_url=resolved_api_base_url,
            validator_client=validator_client,
            before_example_hook=before_example_hook,
            run_command=current_run_command,
            run_command_argv=current_run_command_argv,
        )
        total_prompt_tokens += prompt_tokens
        total_completion_tokens += completion_tokens
        total_reported_tokens += reported_tokens

        if halted_by_quota or not auto_repeat_unclassified:
            return (
                total_prompt_tokens,
                total_completion_tokens,
                total_reported_tokens,
                halted_by_quota,
            )

        remaining_unclassified_ids, all_truths_unclassified = collect_unclassified_output_state(
            output_path
        )
        remaining_count = len(remaining_unclassified_ids)
        if remaining_count <= 0:
            if pass_index > 1:
                logging.info(
                    "Auto-repeat-unclassified resolved all remaining unclassified predictions after %d pass(es).",
                    pass_index,
                )
            return total_prompt_tokens, total_completion_tokens, total_reported_tokens, False

        if all_truths_unclassified:
            logging.info(
                "Auto-repeat-unclassified stopping after pass %d: %d remaining prediction(s) already have truth='unclassified'.",
                pass_index,
                remaining_count,
            )
            return total_prompt_tokens, total_completion_tokens, total_reported_tokens, False

        if (
            previous_unclassified_ids is not None
            and remaining_unclassified_ids == previous_unclassified_ids
        ):
            logging.info(
                "Auto-repeat-unclassified stopping after pass %d: repeated run ended with the same %d unclassified ID(s) as the previous pass.",
                pass_index,
                remaining_count,
            )
            return total_prompt_tokens, total_completion_tokens, total_reported_tokens, False

        logging.info(
            "Auto-repeat-unclassified continuing after pass %d: %d prediction(s) remain unclassified; launching an internal --resume --unclassified pass.",
            pass_index,
            remaining_count,
        )
        previous_unclassified_ids = set(remaining_unclassified_ids)
        pass_index += 1

        current_args = copy.deepcopy(args)
        current_args.resume = True
        current_args.reprompt_unclassified = True
        current_run_command_argv = [
            "python",
            "benchmark_agent.py",
            "--resume",
            "--output",
            output_path,
            "--unclassified",
            "--repeat_unclassified",
        ]
        current_run_command = render_cli_command(current_run_command_argv)


def validate_subscription_args(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
    argv: Optional[List[str]],
) -> None:
    if args.provider == CLAUDE_CODE_PROVIDER:
        if args.model and not is_full_claude_model_id(args.model):
            parser.error("Claude Code requires a full --model ID, such as claude-sonnet-5-5.")
        if args.effort == "xhigh" and re.match(r"claude-(opus|sonnet)-4-6(?:-|$)", args.model or ""):
            parser.error(f"{args.model} does not support --effort xhigh.")
        unsupported_effort = "reasoning_effort"
    elif args.provider == CODEX_PROVIDER:
        if args.model and not is_codex_model_id(args.model):
            parser.error("Codex requires a model ID from its picker, such as gpt-6.2-sol.")
        unsupported_effort = "effort"
    else:
        if args.model and not is_antigravity_model_id(args.model):
            parser.error("Antigravity requires a single-model ID from 'agy models', such as gemini-4-hydrogen-medium.")
        unsupported_effort = "reasoning_effort"

    optional_controls = (
        "temperature", "top_p", "top_k", "verbosity", unsupported_effort, "thinking_level",
        "api_key_var", "api_base_var", "prompt_cache_key", "gemini_cached_content",
        "requesty_auto_cache", "vertex_auto_adc_login", "vertex_access_token_refresh_seconds",
    )
    switch_controls = (
        "logprobs", "openai_cache_breakpoint", "openrouter_cache_control",
        "create_gemini_cache", "keep_gemini_cache",
    )
    unsupported = [f"--{name}" for name in optional_controls if getattr(args, name) is not None]
    unsupported.extend(f"--{name}" for name in switch_controls if getattr(args, name))
    explicit = collect_explicit_cli_dests(parser, argv)
    if args.service_tier not in (None, "standard") or "service_tier" in explicit:
        unsupported.append("--service_tier")
    if unsupported:
        parser.error(f"Unsupported {SUBSCRIPTION_PROVIDERS[args.provider]} controls: " + ", ".join(unsupported))


def main(argv: Optional[List[str]] = None) -> int:
    try:
        return _run_cli(argv)
    except InputCSVError as exc:
        logging.error("%s", exc)
        return 1


def _run_cli(argv: Optional[List[str]]) -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark an OpenAI model on a linguistic classification dataset."
    )

    parser.add_argument("--input", nargs="+", help=f"Path(s) to input CSV file(s) with examples (default location: {DEFAULT_INPUT_DIR}).")
    parser.add_argument(
        "--labels",
        help="Optional path to CSV file that provides ground-truth labels (ID;truth).",
    )
    parser.add_argument(
        "--output",
        default=None,
        help=(
            "Optional output CSV path or directory. When omitted, defaults to "
            "<input>__<provider>__<model>__<timestamp>.csv alongside each input file."
        ),
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Resume a run from an existing --output CSV. The agent reconstructs the prior "
            "run configuration from the corresponding prompt log and/or metrics artifact when "
            "available; any explicitly provided CLI flags take precedence."
        ),
    )
    parser.add_argument(
        "--task_name",
        default="",
        help=(
            "Optional task name stored in metrics metadata. "
            "If omitted, it is inferred from the output filename."
        ),
    )
    parser.add_argument(
        "--task_description",
        default="",
        help="Optional free-text task description stored in metrics metadata.",
    )
    parser.add_argument(
        "--tags",
        default="",
        help=(
            "Optional metrics tags (semicolon-delimited string recommended), "
            "stored in metrics metadata."
        ),
    )
    parser.add_argument(
        "--unclassified",
        "--unlcassified",
        dest="reprompt_unclassified",
        action="store_true",
        help=(
            "Resume helper: with --resume, remove rows whose prediction is "
            "'unclassified' from the existing output and re-prompt only those IDs. "
            "Alias --unlcassified is accepted for compatibility."
        ),
    )
    parser.add_argument(
        "--repeat_unclassified",
        "--repeat-unclassified",
        dest="repeat_unclassified",
        action="store_true",
        help=(
            "After each pass, automatically rerun the remaining 'unclassified' rows in "
            "--resume --unclassified mode until none remain, the same IDs remain "
            "unclassified twice in a row, or every remaining unclassified row also has "
            "truth='unclassified'."
        ),
    )
    parser.add_argument("--model", help="Model name (e.g., gpt-4-turbo).")
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Sampling temperature. Omit to let the provider/model use its default.",
    )
    parser.add_argument(
        "--top_p",
        type=float,
        default=None,
        help="Nucleus sampling parameter. Omit to let the provider/model use its default.",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        help="Top-k sampling (ignored for APIs that do not support it).",
    )
    parser.add_argument(
        "--service_tier",
        choices=["standard", "flex", "priority"],
        default="standard",
        help=(
            "Optional service-tier hint for providers that support differentiated throughput "
            "(OpenAI/OpenRouter/Gemini/Vertex: standard, flex, priority; "
            "Claude: standard, priority)."
        ),
    )
    parser.add_argument(
        "--load_params",
        "--load-params",
        dest="load_params",
        help=(
            "Load command defaults from the run_config object in a previous metrics JSON. "
            "Explicitly supplied CLI arguments take precedence."
        ),
    )
    parser.add_argument(
        "--verbosity",
        choices=["low", "medium", "high"],
        default=None,
        help=(
            "Optional output verbosity control for GPT models. "
            "Sent as verbosity (Chat Completions) or text.verbosity (Responses API)."
        ),
    )
    parser.add_argument(
        "--reasoning_effort",
        choices=CODEX_REASONING_EFFORTS,
        default=None,
        help=(
            "Optional reasoning effort level. API providers accept low, medium, high, or xhigh. "
            "Codex uses the levels supported by the selected model."
        ),
    )
    parser.add_argument(
        "--thinking_level",
        choices=["minimal", "low", "medium", "high"],
        default=None,
        help=(
            "Optional Gemini thinking level (minimal applies to Gemini Flash models). "
            "Sent via extra_body.google.thinking_config for Gemini OpenAI-compatible targets."
        ),
    )
    parser.add_argument(
        "--effort",
        choices=["none", "low", "medium", "high", "xhigh", "max"],
        default=None,
        help=(
            "Optional Claude or Antigravity effort level. Levels depend on the selected model."
        ),
    )
    parser.add_argument(
        "--strict_control_acceptance",
        action="store_true",
        help=(
            "Fail an example when requested controls are rejected "
            "or not present in the final successful request payload."
        ),
    )
    parser.add_argument(
        "--provider",
        default="openai",
        help=(
            "Select claude-code, codex, or antigravity to use a signed-in subscription. "
            "Known providers are preconfigured; custom providers are inferred from "
            "<PROVIDER>_API_KEY (or <PROVIDER>_ACCESS_TOKEN) and <PROVIDER>_BASE_URL."
        ),
    )
    parser.add_argument(
        "--no-claude-code-setup",
        action="store_true",
        help="Check Claude Code installation and sign-in without offering interactive setup.",
    )
    parser.add_argument(
        "--no-codex-setup",
        action="store_true",
        help="Check Codex installation and ChatGPT sign-in without offering interactive setup.",
    )
    parser.add_argument(
        "--no-antigravity-setup",
        action="store_true",
        help="Check Antigravity CLI installation and Google Account sign-in without interactive setup.",
    )
    prompt_group = parser.add_mutually_exclusive_group()
    prompt_group.add_argument(
        "--system_prompt",
        default=None,
        help=(
            "Task-specific system prompt defining the classification task and allowed labels. "
            "Required for model runs unless restored via --resume or --load_params."
        ),
    )
    prompt_group.add_argument(
        "--system_prompt_b64",
        help="Base64-encoded system prompt (used by the GUI to ensure cross-platform commands).",
    )
    parser.add_argument(
        "--decision_criteria_b64",
        help="Base64-encoded JSON mapping of labels to descriptions for Jev or e-INFRA's vllm-sr-d3-flash.",
    )
    parser.add_argument(
        "--few_shot_examples",
        type=int,
        default=0,
        help="Number of labeled examples to prepend as few-shot demonstrations.",
    )
    parser.add_argument(
        "--prompt_layout",
        choices=["standard", "compact"],
        default="standard",
        help=(
            "Prompt payload layout. "
            "standard preserves the current verbose payload; "
            "compact removes duplicated fields to improve cache reuse."
        ),
    )
    parser.add_argument(
        "--prompt-batch-size",
        "--prompt_batch_size",
        dest="prompt_batch_size",
        type=int,
        default=0,
        help=(
            "Maximum nodes to classify in one model request. "
            "Values below 2 disable prompt batching (default: disabled). "
            "Batch mode is incompatible with --logprobs."
        ),
    )
    parser.add_argument(
        "--cache_pad_target_tokens",
        type=int,
        default=0,
        help=(
            "Optional shared-prefix token target for cache padding. "
            "If >0, shared-prefix length is calibrated from early prompt structure; "
            "subsequent prompts are padded toward this shared-prefix target."
        ),
    )
    parser.add_argument(
        "--prompt_cache_key",
        default=None,
        help=(
            "Optional provider cache-routing key (when supported) to improve "
            "prompt-cache hit consistency for stable prompt prefixes. OpenRouter "
            "uses this as the sticky-routing key when session_id is absent."
        ),
    )
    parser.add_argument(
        "--openai_cache_breakpoint",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Mark the end of the static system/developer prompt as an explicit cache "
            "boundary and request a 30-minute explicit prompt cache. Intended for "
            "supporting OpenAI and OpenRouter models (for example GPT-5.6+)."
        ),
    )
    parser.add_argument(
        "--openrouter_cache_control",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Add cache_control={type:ephemeral} to the stable system/developer "
            "content block. Use this for explicit Gemini prompt caching through "
            "OpenRouter; OpenRouter creates and manages the cache."
        ),
    )
    parser.add_argument(
        "--cache_warmup_delay_seconds",
        type=float,
        default=DEFAULT_CACHE_WARMUP_DELAY_SECONDS,
        help=(
            "With multiple threads and user-enabled caching, run the first work item "
            "synchronously and wait this many seconds before fan-out when its usage "
            "metadata reports a cache write (default: 5.0; 0 disables)."
        ),
    )
    parser.add_argument(
        "--gemini_cached_content",
        default=None,
        help=(
            "Optional Gemini context-cache resource name for providers that expose "
            "Gemini OpenAI-compatible caching via extra_body.extra_body.google.cached_content. "
            "Mutually exclusive with --create_gemini_cache."
        ),
    )
    parser.add_argument(
        "--requesty_auto_cache",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Enable/disable Requesty automatic caching by sending "
            "extra_body.requesty.auto_cache. "
            "Only used when --provider requesty."
        ),
    )
    parser.add_argument(
        "--vertex_auto_adc_login",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Enable/disable automatic one-time ADC login for Vertex when credentials "
            "are missing (browser-based gcloud auth flow). "
            "Only used when --provider vertex."
        ),
    )
    parser.add_argument(
        "--vertex_access_token_refresh_seconds",
        type=int,
        default=None,
        help=(
            "Override Vertex access-token refresh interval in seconds. "
            "Only used when --provider vertex."
        ),
    )
    parser.add_argument(
        "--create_gemini_cache",
        action="store_true",
        help=(
            "Auto-create a Gemini CachedContent resource from the system prompt before "
            "the benchmark run and delete it afterward (unless --keep_gemini_cache is set). "
            "Sets --gemini_cached_content automatically. "
            "Mutually exclusive with --gemini_cached_content."
        ),
    )
    parser.add_argument(
        "--gemini_cache_ttl",
        type=int,
        default=3600,
        help=(
            "Time-to-live in seconds for the auto-created Gemini cache "
            "(default: 3600 = 1 hour). Only used when --create_gemini_cache is set."
        ),
    )
    parser.add_argument(
        "--gemini_cache_ttl_autoupdate",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "When enabled, automatically refreshes TTL for auto-created Gemini cache "
            "during long runs to avoid expiration (target: refresh one hour before expiry). "
            "Only used when --create_gemini_cache is set."
        ),
    )
    parser.add_argument(
        "--keep_gemini_cache",
        action="store_true",
        help=(
            "Do not delete the auto-created Gemini cache after the run. "
            "The cache resource name is logged so it can be reused via --gemini_cached_content. "
            "Only meaningful when --create_gemini_cache is set."
        ),
    )
    parser.add_argument(
        "--enable_cot",
        action="store_true",
        help="If set, encourages the model to reason step-by-step before answering.",
    )
    parser.add_argument(
        "--no_explanation",
        action="store_true",
        help="Skip requesting explanations to reduce token usage.",
    )
    parser.add_argument(
        "--logprobs",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Enable token log probabilities when supported. "
            "Disabled by default for better large-run throughput. "
            "Use --logprobs to enable."
        ),
    )
    parser.add_argument(
        "--calibration",
        action="store_true",
        help="Generate a calibration plot using the model's confidences.",
    )
    parser.add_argument(
        "--confusion_heatmap",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Generate a confusion heatmap when label-based metrics are available. "
            "Enabled by default; use --no-confusion_heatmap to disable it."
        ),
    )
    parser.add_argument(
        "--no_metrics",
        "--no-metrics",
        dest="no_metrics",
        action="store_true",
        help=(
            "Skip end-of-run metrics, heatmap/calibration artifacts, and agreement "
            "and compact metrics catalogue refresh. Predictions and prompt logs are still written."
        ),
    )
    parser.add_argument(
        "--api_key_var",
        default=None,
        help="Environment variable name that stores the API key or access token.",
    )
    parser.add_argument(
        "--api_base_var",
        default=None,
        help="Environment variable name that stores the API base URL.",
    )
    parser.add_argument(
        "--max_retries",
        type=int,
        default=3,
        help=(
            "Maximum number of retry attempts per example on API errors. "
            "Vertex/Gemini RESOURCE_EXHAUSTED (HTTP 429) uses a fixed backoff ladder "
            "of 5/15/30/60/120 seconds before the run stops."
        ),
    )
    parser.add_argument(
        "--retry_delay",
        type=float,
        default=5.0,
        help="Delay (seconds) between API retries.",
    )
    parser.add_argument(
        "--request_interval_ms",
        type=int,
        default=0,
        help=(
            "Minimum delay in milliseconds between outgoing API requests. "
            "Use 0 to disable request pacing."
        ),
    )
    parser.add_argument(
        "--request_timeout_seconds",
        type=float,
        default=DEFAULT_REQUEST_TIMEOUT_SECONDS,
        help=(
            "Per-request timeout in seconds for provider API calls. "
            "Use 0 or a negative value to disable timeout."
        ),
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=1,
        help=(
            "Number of concurrent worker threads used to classify examples. "
            "Use 1 to keep sequential processing."
        ),
    )
    parser.add_argument(
        "--prompt_log_detail",
        choices=[PROMPT_LOG_DETAIL_FULL, PROMPT_LOG_DETAIL_COMPACT],
        default=DEFAULT_PROMPT_LOG_DETAIL,
        help=(
            "Prompt-log detail level. "
            "full stores full request/response text; compact omits heavy text fields."
        ),
    )
    parser.add_argument(
        "--flush_rows",
        type=int,
        default=DEFAULT_FLUSH_ROWS,
        help=(
            "Flush CSV and NDJSON prompt log after this many committed rows "
            "(default: 100)."
        ),
    )
    parser.add_argument(
        "--flush_seconds",
        type=float,
        default=DEFAULT_FLUSH_SECONDS,
        help=(
            "Flush CSV and NDJSON prompt log after this many seconds even if "
            "flush_rows was not reached (default: 2.0)."
        ),
    )
    parser.add_argument(
        "--validator_cmd",
        default=None,
        help=(
            "Optional path to an NDJSON validator executable/script. "
            "When provided, the agent will validate each prediction and may retry with extra constraints. "
            "If the path ends with .py it will be run via the current Python interpreter."
        ),
    )
    parser.add_argument(
        "--validator_args",
        default="",
        help=(
            "Optional extra arguments passed to the validator executable/script as a single string "
            "(supports quoting). Example: \"--lexicon data/lemmas.txt --max_distance 2 --max_suggestions 30\". "
            "For the bundled lemmatization validators, validator-side --max_distance 0 disables the distance threshold. "
            "Validator-side --max_suggestions caps how many labels the validator returns; "
            "--validator_prompt_max_candidates caps how many of those returned labels are rendered into the "
            "retry prompt."
        ),
    )
    parser.add_argument(
        "--validator_timeout",
        type=float,
        default=5.0,
        help="Timeout (seconds) for each validator request/response roundtrip.",
    )
    parser.add_argument(
        "--validator_prompt_max_candidates",
        type=int,
        default=50,
        help=(
            "Maximum number of allowed_labels candidates rendered into a validator retry prompt. "
            "This is a benchmark-side cap applied after any validator-side limit such as --max_suggestions."
        ),
    )
    parser.add_argument(
        "--validator_prompt_max_chars",
        type=int,
        default=8000,
        help="Maximum character length of the validator retry instruction appended to the prompt.",
    )
    parser.add_argument(
        "--validator_exhausted_policy",
        choices=["accept_blank_confidence", "unclassified", "error"],
        default="accept_blank_confidence",
        help=(
            "What to do when the validator keeps requesting retry but --max_retries is exhausted. "
            "accept_blank_confidence keeps the last label but blanks confidence; unclassified forces label to "
            "\"unclassified\"; error aborts the run."
        ),
    )
    parser.add_argument(
        "--validator_debug",
        action="store_true",
        help="Log validator NDJSON send/receive payloads at DEBUG level.",
    )
    parser.add_argument(
        "--log_level",
        default="INFO",
        help="Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL).",
    )
    parser.add_argument(
        "--update-models",
        "--update",
        "-updatemodels",
        dest="update_models",
        action="store_true",
        help="Refresh config_models.js from configured API and subscription providers.",
    )
    parser.add_argument(
        "--models-output",
        default="config_models.js",
        help="Output path for generated model catalog JS when --update-models is used.",
    )
    parser.add_argument(
        "--models-providers",
        nargs="+",
        help=(
            "Optional list of provider slugs to update when --update-models is specified. "
            "Select claude-code, codex, or antigravity to refresh subscription model suggestions. "
            "For custom API slugs, env vars are inferred as <SLUG>_API_KEY "
            "(or <SLUG>_ACCESS_TOKEN) and <SLUG>_BASE_URL."
        ),
    )
    parser.add_argument(
        "--summarize-log-errors",
        dest="summarize_log_errors",
        help=(
            "Path to a prompt log file (*.log) produced by this benchmark. "
            "Supports NDJSON and legacy JSON-array logs. "
            "Prints a compact attempt/error summary and exits."
        ),
    )
    parser.add_argument(
        "--summarize-log-errors-top",
        type=int,
        default=20,
        help="Maximum number of per-example error rows shown by --summarize-log-errors.",
    )
    parser.add_argument(
        "--timeout_probe",
        action="store_true",
        help=(
            "Run an automated timeout diagnosis matrix on a fixed subset of the input file "
            "and exit. This mode runs multiple short benchmark passes with different timeout/"
            "concurrency profiles and prints a compact diagnosis."
        ),
    )
    parser.add_argument(
        "--timeout_probe_size",
        type=int,
        default=DEFAULT_TIMEOUT_PROBE_SAMPLE_SIZE,
        help=(
            "Number of input rows sampled for --timeout_probe (default: 60)."
        ),
    )
    parser.add_argument(
        "--timeout_probe_repeats",
        type=int,
        default=DEFAULT_TIMEOUT_PROBE_REPEATS,
        help=(
            "Repetitions per timeout-probe scenario (default: 2)."
        ),
    )
    parser.add_argument(
        "--timeout_probe_output_dir",
        default=DEFAULT_TIMEOUT_PROBE_OUTPUT_DIR,
        help=(
            "Directory for timeout-probe subset/output/log artifacts."
        ),
    )
    parser.add_argument(
        "--timeout_probe_relaxed",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Include a relaxed-timeout scenario in --timeout_probe runs "
            "(default: enabled)."
        ),
    )
    parser.add_argument(
        "--metrics_only",
        "--metrics-only",
        dest="metrics_only",
        action="store_true",
        help=(
            "Skip model/API calls and compute metrics from existing output CSV file(s) "
            "provided via --input. Truth labels are taken from each output truth column "
            "and optionally overridden by --labels. When --input is omitted, only "
            f"{AGREEMENT_SUMMARY_FILENAME}, {AGREEMENT_CLUSTERS_FILENAME} and the "
            "compact metrics catalogue are refreshed."
        ),
    )
    parser.add_argument(
        "--agreement_only",
        "--agreement-only",
        action="store_true",
        help="Refresh the agreement summary, agreement clusters and compact metrics catalogue.",
    )

    apply_metrics_parameter_defaults(parser, argv)
    args = parser.parse_args(argv)
    if args.agreement_only:
        if args.input:
            parser.error("--agreement_only refreshes collection artifacts; omit --input.")
        args.metrics_only = True
    invocation_tokens = resolve_invocation_tokens(argv)
    invocation_command = render_cli_command(invocation_tokens)

    if args.update_models and args.summarize_log_errors:
        parser.error("--summarize-log-errors and --update-models cannot be used together.")
    if args.resume and args.update_models:
        parser.error("--resume and --update-models cannot be used together.")
    if args.resume and args.load_params:
        parser.error("--resume and --load_params cannot be used together.")
    if args.resume and args.summarize_log_errors:
        parser.error("--resume and --summarize-log-errors cannot be used together.")
    if args.metrics_only and args.update_models:
        parser.error("--metrics_only and --update-models cannot be used together.")
    if args.metrics_only and args.summarize_log_errors:
        parser.error("--metrics_only and --summarize-log-errors cannot be used together.")
    if args.metrics_only and args.no_metrics:
        parser.error("--no_metrics cannot be used with --metrics_only.")
    if args.timeout_probe and args.update_models:
        parser.error("--timeout_probe and --update-models cannot be used together.")
    if args.timeout_probe and args.summarize_log_errors:
        parser.error("--timeout_probe and --summarize-log-errors cannot be used together.")
    if args.timeout_probe and args.metrics_only:
        parser.error("--timeout_probe and --metrics_only cannot be used together.")
    if args.resume and args.metrics_only:
        parser.error("--resume and --metrics_only cannot be used together.")
    if args.resume and args.timeout_probe:
        parser.error("--resume and --timeout_probe cannot be used together.")
    if args.reprompt_unclassified and not args.resume:
        parser.error("--unclassified requires --resume.")

    if args.resume:
        args = apply_resume_artifact_defaults(parser, args, argv)

    if int(getattr(args, "prompt_batch_size", 0) or 0) >= 2 and args.logprobs:
        parser.error("--prompt-batch-size >= 2 cannot be used with --logprobs.")

    model_run = not (args.metrics_only or args.update_models or args.summarize_log_errors)
    if args.system_prompt_b64 is not None:
        decoded_prompt = decode_system_prompt_b64(args.system_prompt_b64)
        if decoded_prompt is None and model_run:
            parser.error("--system_prompt_b64 must contain a non-empty, valid base64-encoded UTF-8 task prompt.")
        args.system_prompt = decoded_prompt or ""
    else:
        args.system_prompt = decode_cli_system_prompt(args.system_prompt)
    if model_run and (
        not (args.system_prompt or "").strip()
        or args.system_prompt.strip() == LEGACY_DEFAULT_SYSTEM_PROMPT
    ):
        parser.error(
            "A task-specific system prompt is required. Supply --system_prompt or "
            "--system_prompt_b64 defining the classification task and allowed labels, "
            "or restore one via --resume or --load_params. The former generic default "
            "prompt is not a task definition. No API requests have been sent."
        )
    decision_criteria = None
    decision_model = decision_model_name(args.model)
    if model_run and decision_model:
        try:
            validate_decision_provider(decision_model, str(args.provider).strip().lower())
            decision_criteria = decode_decision_criteria(args.decision_criteria_b64 or "")
        except ValueError as exc:
            parser.error(str(exc))
        if decision_model == EINFRA_D3_FLASH_MODEL and len(decision_criteria) > EINFRA_D3_MAX_CHOICES:
            parser.error(f"{decision_model} accepts up to {EINFRA_D3_MAX_CHOICES} choices per question.")
        if args.prompt_batch_size >= 2 or args.validator_cmd or args.timeout_probe:
            parser.error(f"{decision_model} does not yet support prompt batching, validators, or timeout probes.")
        incompatible = [name for name in (
            "enable_cot", "logprobs", "reasoning_effort",
            "thinking_level", "effort", "verbosity", "prompt_cache_key", "cache_pad_target_tokens",
            "openai_cache_breakpoint", "openrouter_cache_control", "gemini_cached_content",
            "create_gemini_cache", "requesty_auto_cache",
        ) if getattr(args, name, None) is not None and getattr(args, name) is not False
            and getattr(args, name) != 0 and getattr(args, name) != ""]
        incompatible.extend(name for name in ("temperature", "top_p", "top_k")
                            if getattr(args, name, None) is not None)
        if args.service_tier not in (None, "standard"):
            incompatible.append("service_tier")
        if incompatible:
            parser.error(f"Unsupported {decision_model} controls: " + ", ".join(incompatible))
        args.no_explanation = True
    elif model_run and args.decision_criteria_b64:
        parser.error("--decision_criteria_b64 requires a supported decision model.")
    if model_run:
        selected_provider = str(args.provider or "").strip().lower()
        if args.effort == "none" and selected_provider != ANTIGRAVITY_PROVIDER:
            parser.error("--effort none requires --provider antigravity.")
        if selected_provider in SUBSCRIPTION_PROVIDERS:
            args.provider = selected_provider
            args.model = str(args.model or "").strip() or None
            validate_subscription_args(parser, args, argv)
        elif args.effort == "xhigh":
            parser.error("--effort xhigh requires --provider claude-code or antigravity.")
        elif args.reasoning_effort not in {None, "low", "medium", "high", "xhigh"}:
            parser.error(f"--reasoning_effort {args.reasoning_effort} requires --provider codex.")
    args._run_config_snapshot = build_run_config_snapshot(args)

    ensure_data_layout()
    session_log_file = os.path.join(
        default_session_logs_dir(),
        f"benchmark_agent_{datetime.now(timezone.utc).strftime('%Y-%m-%d-%H-%M-%S')}.log",
    )
    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(session_log_file, encoding="utf-8"),
        ],
    )
    logging.info("Session log file: %s", session_log_file)

    if args.update_models:
        return update_model_catalog(args.models_providers, resolve_user_path(args.models_output))
    if args.summarize_log_errors:
        return summarize_prompt_log_errors(
            resolve_user_path(args.summarize_log_errors),
            top_examples=args.summarize_log_errors_top,
        )

    if not args.input and not args.metrics_only:
        parser.error(
            "--input is required unless --update-models or --summarize-log-errors is specified, "
            "or it can be recovered via --resume. In --metrics_only mode, omit --input to "
            "refresh the agreement artifacts and compact metrics catalogue."
        )

    if not args.metrics_only and not args.model:
        parser.error(
            "--model is required unless --metrics_only, --update-models, "
            "or --summarize-log-errors is specified, or it can be recovered via --resume."
        )
    if args.resume and len(args.input) != 1:
        parser.error("--resume currently supports exactly one --input file.")
    if args.cache_pad_target_tokens < 0:
        parser.error("--cache_pad_target_tokens must be >= 0.")
    if args.timeout_probe_size <= 0:
        parser.error("--timeout_probe_size must be > 0.")
    if args.timeout_probe_repeats <= 0:
        parser.error("--timeout_probe_repeats must be > 0.")
    if args.timeout_probe and len(args.input) != 1:
        parser.error("--timeout_probe currently supports exactly one --input file.")
    if args.timeout_probe and args.create_gemini_cache:
        parser.error(
            "--timeout_probe is currently incompatible with --create_gemini_cache. "
            "Use --gemini_cached_content if you need an existing Gemini cache in probe mode."
        )
    if args.gemini_cache_ttl <= 0:
        parser.error("--gemini_cache_ttl must be > 0.")
    if args.request_timeout_seconds is not None and not math.isfinite(args.request_timeout_seconds):
        parser.error("--request_timeout_seconds must be a finite number.")
    if args.threads <= 0:
        parser.error("--threads must be > 0.")
    if (
        not math.isfinite(args.cache_warmup_delay_seconds)
        or args.cache_warmup_delay_seconds < 0
    ):
        parser.error("--cache_warmup_delay_seconds must be a finite number >= 0.")
    if args.flush_rows <= 0:
        parser.error("--flush_rows must be > 0.")
    if args.flush_seconds < 0:
        parser.error("--flush_seconds must be >= 0.")
    if args.create_gemini_cache and args.gemini_cached_content:
        parser.error(
            "--create_gemini_cache and --gemini_cached_content are mutually exclusive. "
            "Use --create_gemini_cache to auto-create a cache, or --gemini_cached_content "
            "to supply an existing cache resource name."
        )

    overall_start = time.perf_counter()
    input_paths = [resolve_user_path(path) for path in (args.input or [])]

    if args.metrics_only and not input_paths:
        if args.output:
            logging.warning("--output is ignored when --metrics_only is run without --input.")
        if args.labels:
            logging.warning("--labels is ignored when --metrics_only is run without --input.")
        logging.info(
            "Refreshing collection artifacts: %s, %s and %s.",
            AGREEMENT_SUMMARY_FILENAME,
            AGREEMENT_CLUSTERS_FILENAME,
            CATALOGUE_FILENAME,
        )
        try:
            refresh_agreement_summary()
        finally:
            generate_metrics_catalogue(DEFAULT_METRICS_DIR)
        elapsed_seconds = time.perf_counter() - overall_start
        logging.info("Total runtime: %.2f seconds", elapsed_seconds)
        return 0

    for input_path in input_paths:
        validate_input_csv(input_path, metrics_only=args.metrics_only)

    label_map: Optional[Dict[str, str]] = None
    if args.labels:
        labels_path = resolve_user_path(args.labels)
        logging.info("Loading labels from %s", labels_path)
        label_map = read_label_file(labels_path)
    elif not args.metrics_only:
        logging.info("Using truth column embedded in the input files.")

    if args.metrics_only:
        if args.output:
            logging.warning(
                "--output is ignored in --metrics_only mode. Metrics are written to %s.",
                DEFAULT_METRICS_DIR,
            )
        if args.reprompt_unclassified:
            logging.warning("--unclassified is ignored in --metrics_only mode.")
        if args.repeat_unclassified:
            logging.warning("--repeat_unclassified is ignored in --metrics_only mode.")
        if args.create_gemini_cache:
            logging.warning("--create_gemini_cache is ignored in --metrics_only mode.")

        calibration_enabled = args.calibration
        if calibration_enabled and not ensure_calibration_dependencies():
            logging.warning(
                "Calibration dependencies unavailable. Calibration plots will be skipped."
            )
            calibration_enabled = False

        aggregate_prompt_tokens = 0
        aggregate_completion_tokens = 0
        aggregate_reported_tokens = 0

        for resolved_output in input_paths:
            prompt_tokens, completion_tokens, reported_tokens = process_metrics_only_output(
                output_path=resolved_output,
                args=args,
                calibration_enabled=calibration_enabled,
                label_map=label_map,
            )
            aggregate_prompt_tokens += prompt_tokens
            aggregate_completion_tokens += completion_tokens
            aggregate_reported_tokens += reported_tokens

        if aggregate_prompt_tokens or aggregate_completion_tokens or aggregate_reported_tokens:
            total_token_usage = (
                aggregate_reported_tokens
                if aggregate_reported_tokens
                else aggregate_prompt_tokens + aggregate_completion_tokens
            )
            logging.info(
                "Total token usage across all inputs -> prompt: %s, completion: %s, total: %s",
                aggregate_prompt_tokens or "N/A",
                aggregate_completion_tokens or "N/A",
                total_token_usage,
            )

        elapsed_seconds = time.perf_counter() - overall_start
        logging.info("Total runtime: %.2f seconds", elapsed_seconds)
        return 0

    provider = (args.provider or "openai").lower()
    subscription_name = SUBSCRIPTION_PROVIDERS.get(provider)
    env_map = {} if subscription_name else parse_env_file(".env")
    if args.openai_cache_breakpoint and provider not in {"openai", "openrouter"}:
        parser.error(
            "--openai_cache_breakpoint is supported only with --provider openai "
            "or --provider openrouter."
        )
    model_lower = str(args.model or "").strip().lower()
    is_openrouter_gemini = provider == "openrouter" and "gemini" in model_lower
    if args.openrouter_cache_control and not is_openrouter_gemini:
        parser.error(
            "--openrouter_cache_control currently requires --provider openrouter "
            "with a Gemini model."
        )
    if args.openai_cache_breakpoint and args.openrouter_cache_control:
        parser.error(
            "--openai_cache_breakpoint and --openrouter_cache_control are mutually exclusive."
        )
    if is_openrouter_gemini and args.openai_cache_breakpoint:
        parser.error(
            "Gemini through OpenRouter uses --openrouter_cache_control, not "
            "--openai_cache_breakpoint."
        )
    if is_openrouter_gemini and (
        args.create_gemini_cache or args.gemini_cached_content
    ):
        parser.error(
            "Gemini CachedContent resources cannot be created or attached through "
            "OpenRouter. Remove --create_gemini_cache/--gemini_cached_content and use "
            "--openrouter_cache_control instead."
        )
    if args.requesty_auto_cache is not None and provider != "requesty":
        logging.warning(
            "--requesty_auto_cache is set but provider is %s; this control is ignored unless --provider requesty.",
            provider,
        )
        args.requesty_auto_cache = None
    if args.vertex_auto_adc_login is not None and provider != "vertex":
        logging.warning(
            "--vertex_auto_adc_login is set but provider is %s; this control is ignored unless --provider vertex.",
            provider,
        )
        args.vertex_auto_adc_login = None
    if args.vertex_access_token_refresh_seconds is not None:
        if args.vertex_access_token_refresh_seconds <= 0:
            parser.error("--vertex_access_token_refresh_seconds must be > 0.")
        if provider != "vertex":
            logging.warning(
                "--vertex_access_token_refresh_seconds is set but provider is %s; this control is ignored unless --provider vertex.",
                provider,
            )
            args.vertex_access_token_refresh_seconds = None
    if not subscription_name:
        discovered_provider_defaults = discover_provider_defaults(env_map)
        provider_defaults = discovered_provider_defaults.get(provider) or infer_provider_defaults(provider)
        if args.api_key_var is None:
            args.api_key_var = provider_defaults["api_key_var"]
        if args.api_base_var is None:
            args.api_base_var = provider_defaults["api_base_var"]
    include_explanation = not args.no_explanation

    requested_control_flags = {
        "reasoning_effort": args.reasoning_effort,
        "thinking_level": args.thinking_level,
        "effort": args.effort,
        "verbosity": args.verbosity,
        "prompt_cache_key": args.prompt_cache_key,
        "openai_cache_breakpoint": (
            "explicit" if args.openai_cache_breakpoint else None
        ),
        "openrouter_cache_control": (
            "ephemeral" if args.openrouter_cache_control else None
        ),
        "gemini_cached_content": args.gemini_cached_content,
        "requesty_auto_cache": args.requesty_auto_cache,
    }
    active_requested_controls = {
        key: value for key, value in requested_control_flags.items() if value is not None
    }
    if active_requested_controls:
        logging.info("Requested controls: %s", active_requested_controls)
        if args.strict_control_acceptance:
            logging.info(
                "Strict control acceptance is enabled; runs will fail if requested controls are rejected."
            )
    if args.reasoning_effort and args.thinking_level and (
        provider == "google" or "gemini" in str(args.model).lower()
    ):
        logging.error(
            "Both --reasoning_effort and --thinking_level were requested for a Gemini target. "
            "Use only one because these controls overlap for Gemini APIs."
        )
        return 1
    if provider == "openai" and args.reasoning_effort:
        model_lower = str(args.model or "").strip().lower()
        allowed_reasoning_for_model: Optional[set[str]] = None
        if model_lower.startswith("gpt-5.2-pro"):
            allowed_reasoning_for_model = {"medium", "high", "xhigh"}
        elif model_lower.startswith("gpt-5-pro"):
            allowed_reasoning_for_model = {"high"}
        if (
            allowed_reasoning_for_model is not None
            and args.reasoning_effort not in allowed_reasoning_for_model
        ):
            logging.error(
                "Model %s does not support --reasoning_effort=%s. Allowed values are: %s.",
                args.model,
                args.reasoning_effort,
                ", ".join(sorted(allowed_reasoning_for_model)),
            )
            return 1

    access_token_provider: Optional[AccessTokenProvider] = None
    api_base_url: Optional[str] = None
    api_key = ""
    if not subscription_name:
        api_key = resolve_env_value(args.api_key_var, env_map) or ""
        if provider == "vertex":
            bootstrap_token = resolve_vertex_bootstrap_token(args.api_key_var, env_map)
            access_token_provider = build_vertex_access_token_provider(
                env_map,
                bootstrap_token,
                auto_adc_login_override=args.vertex_auto_adc_login,
                refresh_interval_seconds_override=args.vertex_access_token_refresh_seconds,
            )
            try:
                api_key = access_token_provider.get_token(force_refresh=True)
                logging.info("Vertex provider auth initialized with auto-refreshing access token.")
            except RuntimeError as exc:
                if is_placeholder_value(bootstrap_token):
                    logging.error("Unable to obtain Vertex access token: %s", exc)
                    return 1
                api_key = bootstrap_token or ""
                logging.warning(
                    "Vertex token refresh is unavailable; continuing with static token from env. Details: %s",
                    exc,
                )
        if is_placeholder_value(api_key):
            logging.error(
                "API credential not found. Ensure %s is defined in .env or the environment.",
                args.api_key_var,
            )
            return 1

        raw_api_base = resolve_env_value(args.api_base_var, env_map) if args.api_base_var else None
        if provider == "e-infra" and decision_model == EINFRA_D3_FLASH_MODEL:
            api_base_url = einfra_d3_api_base(raw_api_base)
        else:
            api_base_url = normalize_api_base(provider, raw_api_base)
        if api_base_url:
            logging.info("Using API base URL: %s", api_base_url)

        decision_endpoint = system_one_endpoint(provider, args.model, api_base_url)
        if decision_endpoint:
            logging.info("Using decision endpoint: %s", decision_endpoint)
        elif provider != "openai":
            logging.info(
                "Provider '%s' selected. Ensure the endpoint at %s is OpenAI-compatible.",
                provider,
                api_base_url or "default base URL",
            )

    multiple_inputs = len(input_paths) > 1
    timestamp_tag = datetime.now().strftime("%Y-%m-%d-%H-%M")

    subscription_installation: Optional[SubscriptionInstallation] = None
    if subscription_name:
        try:
            if provider == CLAUDE_CODE_PROVIDER:
                subscription_installation = prepare_claude_code(allow_setup=not args.no_claude_code_setup)
            elif provider == CODEX_PROVIDER:
                subscription_installation = prepare_codex(allow_setup=not args.no_codex_setup)
            else:
                subscription_installation = prepare_antigravity(allow_setup=not args.no_antigravity_setup)
        except SUBSCRIPTION_SETUP_ERRORS as exc:
            logging.error("%s", exc)
            return 1
        logging.info("Using %s %s with subscription authentication.", subscription_name, subscription_installation.version)
    elif not ensure_openai_dependency():
        logging.error(
            "The OpenAI Python SDK is required for model API requests. "
            "Run `python -m pip install openai` with the same Python interpreter and retry."
        )
        return 1

    if args.timeout_probe:
        if args.output:
            logging.warning(
                "--output is ignored in --timeout_probe mode. Artifacts are written to %s.",
                resolve_user_path(args.timeout_probe_output_dir),
            )
        if args.reprompt_unclassified:
            logging.warning("--unclassified is ignored in --timeout_probe mode.")
        if args.repeat_unclassified:
            logging.warning("--repeat_unclassified is ignored in --timeout_probe mode.")
        if args.calibration:
            logging.warning("--calibration is ignored in --timeout_probe mode.")
        if args.validator_cmd:
            logging.warning("--validator_cmd is ignored in --timeout_probe mode.")
        return _run_timeout_probe(
            args=args,
            input_path=input_paths[0],
            provider=provider,
            api_key=api_key,
            api_base_url=api_base_url,
            access_token_provider=access_token_provider,
            include_explanation=include_explanation,
            label_map=label_map,
            invocation_command=invocation_command,
            invocation_tokens=invocation_tokens,
            subscription_installation=subscription_installation,
        )

    calibration_enabled = args.calibration
    if calibration_enabled and not ensure_calibration_dependencies():
        logging.warning(
            "Calibration dependencies unavailable. Calibration plots will be skipped."
        )
        calibration_enabled = False
    if not include_explanation:
        logging.info("Explanations disabled; model will only return labels and confidences.")
    if not args.logprobs:
        logging.info("Logprobs disabled; token-level probability estimates will be unavailable.")
    if args.request_timeout_seconds is not None and args.request_timeout_seconds > 0:
        logging.info("Per-request timeout set to %.1f seconds.", args.request_timeout_seconds)
    else:
        logging.warning("Per-request timeout is disabled; requests may block for a long time.")
    if args.threads > 1:
        logging.info(
            "Multithreaded mode enabled with %d threads; output rows remain in input order.",
            args.threads,
        )
    if args.prompt_log_detail != DEFAULT_PROMPT_LOG_DETAIL:
        logging.info("Prompt log detail set to '%s'.", args.prompt_log_detail)
    logging.info(
        "Output flush policy: every %d row(s) or %.1f second(s).",
        args.flush_rows,
        args.flush_seconds,
    )
    if args.prompt_layout != "standard":
        logging.info(
            "Prompt layout set to '%s' (cache-optimized payload mode).",
            args.prompt_layout,
        )
    if args.cache_pad_target_tokens > 0:
        logging.info(
            "Cache padding target configured: %d shared-prefix tokens (0 disables padding).",
            args.cache_pad_target_tokens,
        )
        if args.cache_pad_target_tokens < 1024:
            logging.warning(
                "Cache padding target %d is below 1024 shared-prefix tokens; OpenAI prompt caching usually requires at least 1024 shared-prefix tokens.",
                args.cache_pad_target_tokens,
            )
    if args.prompt_cache_key:
        logging.info("Prompt cache key configured: %s", args.prompt_cache_key)
        if args.threads > 1:
            logging.info(
                "Prompt cache key is shared across threads; stable shared prefixes can reuse cache entries."
            )
    if args.openai_cache_breakpoint:
        logging.info(
            "Explicit OpenAI-compatible cache breakpoint enabled at the end of the "
            "system/developer prefix (30-minute cache TTL requested)."
        )
    if args.openrouter_cache_control:
        logging.info(
            "OpenRouter Gemini cache_control breakpoint enabled at the end of the "
            "stable system/developer prefix (OpenRouter-managed cache)."
        )
    cache_controls_enabled_for_run = bool(
        args.openai_cache_breakpoint
        or args.openrouter_cache_control
        or args.prompt_cache_key
        or args.gemini_cached_content
        or args.create_gemini_cache
        or args.requesty_auto_cache is True
        or args.cache_pad_target_tokens > 0
    )
    if args.threads > 1 and cache_controls_enabled_for_run:
        if args.cache_warmup_delay_seconds > 0:
            logging.info(
                "Cache warm-up barrier enabled: the first work item will run synchronously; "
                "a reported cache write triggers a %.1f-second propagation delay before fan-out.",
                args.cache_warmup_delay_seconds,
            )
        else:
            logging.info("Cache warm-up barrier disabled by a 0-second delay.")
    if args.gemini_cached_content:
        logging.info("Gemini cached content configured: %s", args.gemini_cached_content)
        if args.threads > 1:
            logging.info("Gemini cached content resource will be reused across all worker threads.")
        if not (provider == "google" or "gemini" in str(args.model).strip().lower()):
            logging.warning(
                "--gemini_cached_content is set but target does not look like Gemini; this control may be ignored."
            )
    if args.requesty_auto_cache is not None:
        logging.info(
            "Requesty auto cache configured: %s",
            "enabled" if args.requesty_auto_cache else "disabled",
        )
        if args.threads > 1:
            logging.info("Requesty auto-cache setting will be applied consistently across threads.")

    created_cache_name: Optional[str] = None
    before_example_hook: Optional[Callable[[], None]] = None
    cache_ttl_autoupdate_attempts = 0
    cache_ttl_autoupdate_successes = 0
    if args.create_gemini_cache:
        is_gemini_target = provider == "google" or "gemini" in str(args.model).strip().lower()
        if not is_gemini_target:
            logging.error(
                "--create_gemini_cache is set but the target does not look like a Gemini model "
                "(provider=%s, model=%s). Aborting.",
                provider,
                args.model,
            )
            return 1
        direct_cache_backend = _is_vertex_gemini_caching_target(
            api_base_url
        ) or _is_google_ai_studio_caching_target(api_base_url)
        if not direct_cache_backend:
            logging.error(
                "--create_gemini_cache requires a direct Google/Vertex Gemini endpoint for cache "
                "creation, but api_base_url=%s. Use --provider google/vertex (or a direct Gemini "
                "base URL), or disable --create_gemini_cache and rely on provider-specific caching.",
                api_base_url or "<unset>",
            )
            return 1
        system_for_cache = args.system_prompt.rstrip()
        if MANDATORY_SYSTEM_APPEND:
            system_for_cache = system_for_cache.rstrip() + "\n\n" + MANDATORY_SYSTEM_APPEND
        # Gemini requires at least 1024 tokens in the cached content.  Pre-compute padding so
        # the cache content meets that minimum (and the user's --cache_pad_target_tokens target
        # if specified).  The same padding is then applied to every request so the system message
        # in each request matches what was cached.
        _GEMINI_CACHE_MIN_TOKENS = 1024
        cache_system_tokens = estimate_token_count_from_chars(len(system_for_cache))
        effective_cache_target = max(args.cache_pad_target_tokens, _GEMINI_CACHE_MIN_TOKENS)
        preset_padding_units = estimate_required_cache_padding_tokens(
            cache_system_tokens, effective_cache_target
        )
        gemini_cache_preset_padding: Optional[str] = None
        if preset_padding_units > 0:
            gemini_cache_preset_padding = build_cache_padding_text(preset_padding_units)
            system_for_cache = system_for_cache.rstrip() + "\n\n" + gemini_cache_preset_padding
            logging.info(
                "Cache padding pre-computed: system prompt ~%d tokens, target %d tokens, +%d padding units.",
                cache_system_tokens,
                effective_cache_target,
                preset_padding_units,
            )
        logging.info(
            "Creating Gemini CachedContent from system prompt (TTL %ds)...",
            args.gemini_cache_ttl,
        )
        cache_control_timeout = _resolve_gemini_cache_http_timeout_seconds(
            args.request_timeout_seconds
        )
        logging.info(
            "Gemini cache control timeout set to %.1f seconds.",
            cache_control_timeout,
        )
        try:
            created_cache_name = create_gemini_cached_content(
                api_key,
                api_base_url,
                args.model,
                system_for_cache,
                args.gemini_cache_ttl,
                request_timeout_seconds=args.request_timeout_seconds,
            )
        except RuntimeError as exc:
            logging.error("Failed to create Gemini CachedContent: %s", exc)
            return 1
        args.gemini_cached_content = created_cache_name
        logging.info("Gemini CachedContent created: %s", created_cache_name)
        # Store the pre-computed padding so process_dataset applies the same padding to every
        # request (bypassing runtime calibration, which would measure a different prefix length).
        # Also disable the cache_pad_target_tokens calibration since we already have fixed padding.
        if gemini_cache_preset_padding:
            args._gemini_cache_preset_padding = gemini_cache_preset_padding
            args.cache_pad_target_tokens = 0

        if args.gemini_cache_ttl_autoupdate:
            refresh_interval_seconds = compute_gemini_cache_ttl_refresh_interval_seconds(
                args.gemini_cache_ttl
            )
            if args.gemini_cache_ttl <= GEMINI_CACHE_TTL_AUTOUPDATE_LEAD_SECONDS:
                logging.warning(
                    "Gemini cache TTL autoupdate cannot refresh a full hour early when "
                    "--gemini_cache_ttl=%d. Refreshing every %d seconds instead.",
                    args.gemini_cache_ttl,
                    refresh_interval_seconds,
                )
            else:
                logging.info(
                    "Gemini cache TTL autoupdate enabled; refreshing every %d seconds "
                    "(~1 hour before cache expiry).",
                    refresh_interval_seconds,
                )
            next_cache_ttl_refresh_epoch = time.time() + float(refresh_interval_seconds)
            cache_ttl_lock = threading.Lock()

            def maybe_refresh_gemini_cache_ttl() -> None:
                nonlocal next_cache_ttl_refresh_epoch
                nonlocal cache_ttl_autoupdate_attempts
                nonlocal cache_ttl_autoupdate_successes
                with cache_ttl_lock:
                    if created_cache_name is None:
                        return
                    now = time.time()
                    if now < next_cache_ttl_refresh_epoch:
                        return

                    cache_ttl_autoupdate_attempts += 1
                    update_api_key = api_key
                    if access_token_provider is not None and _is_vertex_gemini_caching_target(api_base_url):
                        try:
                            update_api_key = access_token_provider.get_token(force_refresh=False)
                        except Exception as exc:  # noqa: BLE001
                            logging.warning(
                                "Unable to refresh access token for Gemini cache TTL autoupdate; "
                                "using previously configured token. Details: %s",
                                exc,
                            )
                    try:
                        update_gemini_cached_content_ttl(
                            update_api_key,
                            api_base_url,
                            created_cache_name,
                            args.gemini_cache_ttl,
                            request_timeout_seconds=args.request_timeout_seconds,
                        )
                    except RuntimeError as exc:
                        retry_seconds = min(300, max(30, refresh_interval_seconds // 6))
                        next_cache_ttl_refresh_epoch = now + float(retry_seconds)
                        logging.warning(
                            "Failed to auto-refresh Gemini cache TTL for %s: %s. "
                            "Will retry in %d seconds.",
                            created_cache_name,
                            exc,
                            retry_seconds,
                        )
                        return

                    cache_ttl_autoupdate_successes += 1
                    next_cache_ttl_refresh_epoch = time.time() + float(refresh_interval_seconds)
                    logging.info(
                        "Auto-refreshed Gemini cache TTL for %s (update %d).",
                        created_cache_name,
                        cache_ttl_autoupdate_successes,
                    )

            before_example_hook = maybe_refresh_gemini_cache_ttl

    connector = build_model_connector(
        provider=provider,
        api_key=api_key,
        api_base_url=api_base_url,
        request_interval_ms=max(0, args.request_interval_ms),
        request_timeout_seconds=args.request_timeout_seconds,
        access_token_provider=access_token_provider,
        subscription_installation=subscription_installation,
    )
    if decision_criteria is not None:
        connector.decision_criteria = decision_criteria

    validator_client: Optional[ValidatorClient] = None
    if args.validator_cmd:
        try:
            validator_command = build_validator_command(args.validator_cmd, args.validator_args)
        except ValueError as exc:
            logging.error("Unable to build validator path/argv: %s", exc)
            return 1
        validator_client = ValidatorClient(
            command=validator_command,
            timeout=args.validator_timeout,
            debug=args.validator_debug,
        )
        try:
            validator_client.start(
                ValidatorRunInfo(
                    provider=provider,
                    model=args.model,
                    include_explanation=include_explanation,
                    enable_cot=args.enable_cot,
                    prompt_layout=args.prompt_layout,
                    reasoning_effort=args.reasoning_effort,
                    thinking_level=args.thinking_level,
                    effort=args.effort,
                    verbosity=args.verbosity,
                    cache_pad_target_tokens=args.cache_pad_target_tokens,
                    prompt_cache_key=args.prompt_cache_key,
                    openai_cache_breakpoint=args.openai_cache_breakpoint,
                    openrouter_cache_control=args.openrouter_cache_control,
                    cache_warmup_delay_seconds=args.cache_warmup_delay_seconds,
                    gemini_cached_content=args.gemini_cached_content,
                    requesty_auto_cache=args.requesty_auto_cache,
                    max_retries=args.max_retries,
                )
            )
            logging.info("Validator enabled: %s", " ".join(validator_client.command))
        except Exception as exc:  # noqa: BLE001
            logging.error("Failed to initialize validator: %s", exc)
            return 1

    aggregate_prompt_tokens = 0
    aggregate_completion_tokens = 0
    aggregate_reported_tokens = 0
    stopped_by_quota = False

    try:
        for resolved_input in input_paths:
            output_path = resolve_output_path(
                resolved_input,
                provider,
                args.model,
                args.output,
                timestamp_tag,
                multiple_inputs,
            )
            (
                prompt_tokens,
                completion_tokens,
                reported_tokens,
                halted_by_quota,
            ) = process_dataset_with_unclassified_retries(
                connector=connector,
                input_path=resolved_input,
                output_path=output_path,
                args=args,
                include_explanation=include_explanation,
                calibration_enabled=calibration_enabled,
                label_map=label_map,
                resolved_api_base_url=api_base_url,
                validator_client=validator_client,
                before_example_hook=before_example_hook,
                run_command=invocation_command,
                run_command_argv=invocation_tokens,
            )
            aggregate_prompt_tokens += prompt_tokens
            aggregate_completion_tokens += completion_tokens
            aggregate_reported_tokens += reported_tokens
            if halted_by_quota:
                stopped_by_quota = True
                logging.error(
                    "Stopping because the provider could not continue. See the error above."
                )
                break
    except RequestedControlRejectedError as exc:
        logging.error("%s", exc)
        logging.error(
            "Run stopped because requested controls were rejected by the model endpoint."
        )
        return 2
    finally:
        if validator_client is not None:
            validator_client.close()
        if cache_ttl_autoupdate_attempts > 0:
            logging.info(
                "Gemini cache TTL autoupdate summary -> attempts: %d, successes: %d.",
                cache_ttl_autoupdate_attempts,
                cache_ttl_autoupdate_successes,
            )
        if created_cache_name is not None:
            if args.keep_gemini_cache:
                logging.info(
                    "Gemini cache kept for reuse: --gemini_cached_content %s",
                    created_cache_name,
                )
            else:
                logging.info("Deleting auto-created Gemini cache: %s", created_cache_name)
                delete_api_key = api_key
                # Vertex cache deletion requires a valid OAuth access token; refresh at teardown
                # so long runs do not attempt cleanup with an expired startup token.
                if access_token_provider is not None and _is_vertex_gemini_caching_target(api_base_url):
                    try:
                        delete_api_key = access_token_provider.get_token(force_refresh=True)
                    except Exception as exc:  # noqa: BLE001
                        logging.warning(
                            "Unable to refresh access token for Gemini cache deletion; "
                            "falling back to previously configured token. Details: %s",
                            exc,
                        )
                delete_gemini_cached_content(
                    delete_api_key,
                    api_base_url,
                    created_cache_name,
                    request_timeout_seconds=args.request_timeout_seconds,
                )

    if aggregate_prompt_tokens or aggregate_completion_tokens or aggregate_reported_tokens:
        total_token_usage = (
            aggregate_reported_tokens
            if aggregate_reported_tokens
            else aggregate_prompt_tokens + aggregate_completion_tokens
        )
        logging.info(
            "Total token usage across all inputs -> prompt: %s, completion: %s, total: %s",
            aggregate_prompt_tokens or "N/A",
            aggregate_completion_tokens or "N/A",
            total_token_usage,
        )

    elapsed_seconds = time.perf_counter() - overall_start
    logging.info("Total runtime: %.2f seconds", elapsed_seconds)

    if stopped_by_quota:
        logging.error(
            "Run ended early. Use --resume with --output pointing to the partial CSV to continue."
        )
        return 2

    return 0


if __name__ == "__main__":
    sys.exit(main())
