# Outputs And Metrics

## Output Files

A benchmark run can create several artifacts:

- predictions CSV: `data/output/<output_basename>.csv`
- metrics JSON: `data/metrics/<output_basename>__metrics.json`
- agreement summary JSON: `data/metrics/agreement_summary.json`
- agreement clustering JSON: `data/metrics/agreement_clusters.json`
- compact dashboard catalogue: `data/metrics/metrics-catalogue.json` and `metrics-catalogue.json.gz`
- confusion heatmap: `data/metrics/<output_basename>__heatmap.png`
- calibration plot: `data/metrics/<output_basename>__calibration.png`
- prompt log: `data/logs/<output_basename>.log`
- session log: `data/logs/sessions/benchmark_agent_<timestamp>.log`

If `--output` is omitted, the predictions CSV name is inferred from input, provider, model, and timestamp.

## Predictions CSV

The output CSV contains:

- original context columns
- prediction
- explanation, unless `--no_explanation` is used
- confidence when the model returns a valid value
- token usage fields
- preserved pass-through columns from the original dataset

When `--resume` is used, existing rows are reused by `ID`.

## Metrics JSON

The metrics JSON includes:

- accuracy
- Cohen's Kappa
- macro F1
- per-label precision, recall, and F1
- confusion matrix
- `task_name`
- `task_description`
- `tags`

An optional top-level `model` field supplies a curated display name for the
dashboard and agreement exports (for example, `gpt-6-luna`). It takes precedence
over request identifiers for display. The original API identifiers remain in
`model_details.model_requested` and `model_details.model_for_requests`; pricing
and resume defaults continue to use those identifiers. An existing display name
is preserved when the same run is resumed or its metrics are recomputed.

The stored `run_config` can be reused as command defaults with
`--load_params path/to/run__metrics.json`. Explicit command-line arguments override
loaded values. `--load_params` and `--resume` are intentionally mutually exclusive:
the former starts a new run from a configuration template, while the latter continues
an existing output artifact. The new `run_config` records the normalized `load_params`
path for troubleshooting and provenance, but that field is not imported if the new
metrics file is later used as another `--load_params` source.

It also includes summaries for request-control acceptance and provider-reported
cache metadata when those features are used. OpenRouter
`usage.prompt_tokens_details.cached_tokens` and `cache_write_tokens` contribute
to the cache-read/write totals; its per-response `cache_discount` is preserved
in the prompt log.

`overall_time_seconds` and `overall_time_human` sum the active first-to-last prompt
window of each invocation. If a run is resumed later, idle time between the previous
invocation and the resume is excluded. `first_prompt_timestamp` and
`last_prompt_timestamp` still identify the full run's earliest and latest prompts.

`mean_request_duration_seconds` is the arithmetic mean of logged successful request
attempts (`success`, `partial_success`, `accepted_after_validation`, and
`accepted_after_validator`). Failed attempts, validation retries, retry delays,
and resume gaps are excluded. Each batch request contributes once; its member
predictions do not duplicate its duration. Successful requests from all invocations
contribute equally, regardless of thread count. Compact logs preserve durations.

`mean_request_duration_source` is `logs`, `logs_partial` (some successful requests
lack durations), `estimated_elapsed_threads`, or `unavailable`.
`request_duration_sample_count`, `request_duration_missing_count`, and
`request_duration_excluded_attempt_count` record coverage. With no measured
samples, the fallback is active elapsed seconds / prediction count times threads.
`request_duration_estimate_threads` records the multiplier; if thread configuration
cannot be recovered, it defaults to 1 and
`request_duration_estimate_threads_assumed` is true. Estimates may retain retry
or scheduling overhead and legacy resume gaps where session markers are absent;
they are not equivalent to measured request latency. A zero elapsed window does
not produce an estimated zero latency.

The web scatterplot's **Time > Avg speed** view uses this mean in seconds per
request (lower is faster), with estimates and partial coverage identified in its
notes and point tooltips.

Metrics are also written when no prediction/truth pairs can be evaluated. In that
case, `label_metrics_available` is false and `label_metrics_reason` distinguishes:

- `no_predictions`: no predictions were saved (checked first).
- `no_ground_truth_labels`: predictions exist, but no truth labels are available.
- `no_evaluable_pairs`: predictions and truth labels exist, but their IDs do not overlap.

`truth_label_count` counts available labels independently of predictions;
`evaluated_example_count` counts only the prediction/truth pairs used for scoring.
Normal runs count labels in the input after label overrides. Metrics-only runs
count distinct labelled IDs in the output and any supplied labels CSV, including
unmatched labels. Older artifacts used `truth_label_count` for evaluated pairs.

`stop_reason` records the first handled early-stop cause in the current invocation:
`quota_or_rate_limit` (including billing failures) or `repeated_empty_responses`.
It is null if no such stop was recorded; metrics-only processing preserves a
previously recorded value. A stopped run can still have accuracy from partial
results. Existing artifacts are not automatically rewritten, and absent stop
reasons cannot be inferred reliably from zero counts alone.

## Agreement Summary JSON

`data/metrics/agreement_summary.json` is rebuilt after normal runs and `--metrics_only`.

It stores only aggregate statistics, not per-example predictions:

- repeat-run Krippendorff's alpha for repeated runs of the same provider/model on the same comparable task variant
- cross-model Krippendorff's alpha for the same task variant using one representative run per provider/model
- both `latest` and `best_accuracy` representative policies for cross-model agreement
- overlap counts, run/model counts, and run references needed by the dashboard

Comparable task variants are matched automatically from the output rows plus normalized tags, so task renames can still be linked when the underlying data are the same.
The comparison key ignores the `open source` tag so that publication-status variants do not split otherwise comparable runs.

## Agreement Clustering JSON

`data/metrics/agreement_clusters.json` is rebuilt alongside the agreement summary.

It stores privacy-safe similarity data for the Agreement tab:

- repeat-run trees for repeated runs of the same provider/model on the same comparable task variant
- one representative run per provider/model for each comparable task variant and representative policy
- pairwise disagreement distances over overlapping rated items
- average-linkage dendrogram merges for the full visible group
- cross-model distances for all comparable run pairs within each dataset and tag variant (`all_runs`), used to build the overall model similarity tree

The dashboard can use the stored pairwise distances to redraw the dendrogram for a filtered subset of visible runs or models without requiring access to the original output CSVs.

## Compact Metrics Catalogue

The runner refreshes the compact dashboard catalogue alongside the agreement
files after normal runs and metrics-only recalculation. It stores the run
summaries required for comparisons in a single JSON file and a gzip copy.
The dashboard checks the catalogue's filenames against the server directory
listing, then fetches individual complete metrics files for run details as needed.
See [Metrics Dashboard](metrics-dashboard.md) for publication and loading details.

## Charts

- Confusion heatmap generation is on by default. Disable it with `--no-confusion_heatmap`.
- Calibration plots are optional and enabled with `--calibration`.

`matplotlib` is required for both chart types.

## Prompt Logs

Prompt logs are stored in NDJSON format, one JSON object per line.

They capture:

- run metadata
- reconstructed run command
- per-attempt request and response details
- retry and validator metadata

Legacy JSON-array logs are auto-migrated to NDJSON on resume, with a backup written as `<output_basename>.log.legacy.json`.

## Session Logs

Session logs capture the benchmark runner's own process logging and are written separately under `data/logs/sessions`.

## Metrics-Only Mode

Use `--metrics_only` to recompute metrics from an existing predictions CSV without calling the model API again. If you omit `--input`, metrics-only mode refreshes the agreement summary, agreement clusters and compact metrics catalogue from existing run metrics. The `--agreement_only` option also refreshes these collection artifacts.

Truth labels are taken from:

1. the `truth` column in the output CSV
2. overrides from `--labels`, when supplied

In this mode, `--output` is ignored and metrics artifacts are written to `data/metrics`.

## Skipping Metrics

Use `--no_metrics` on normal benchmark or resume runs when you want predictions and prompt logs only. This skips the end-of-run metrics JSON, confusion heatmap, calibration plot, agreement refresh and compact metrics catalogue refresh.

## Dashboard Consumption

The static dashboard in `web/` uses the compact catalogue or loads the individual `*_metrics.json` artifacts and, when available, `agreement_summary.json`. See [Metrics Dashboard](metrics-dashboard.md) for loading modes, navigation, and feature details.

## Operational Tips

- Use `--request_interval_ms` to reduce 429 bursts.
- Increase `--max_retries` or `--retry_delay` when a provider is rate-limiting.
- Use `--no_explanation` when explanations are not needed.
- Leave `--temperature` and `--top_p` unset if you want provider defaults instead of explicit values.
- Leave `--logprobs` disabled unless token-level probabilities are required.
