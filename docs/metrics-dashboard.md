# Metrics Dashboard

The static dashboard in `web/` is for exploring `*_metrics.json` artifacts produced by benchmark runs. It is read-only: it does not run benchmarks, edit results, or need a backend service of its own.

## What It Includes

The dashboard loads metrics files and derives a run catalogue with:

- task, model, provider, timestamp, and tags
- accuracy, Cohen's Kappa, macro F1, macro precision, macro recall, and calibration metrics
- repeat-run Krippendorff's alpha when an agreement summary is available
- token and request summaries
- estimated cost and pricing metadata when available
- links back to sibling artifacts such as the heatmap, calibration chart, prompt log, output CSV, input CSV, and raw metrics JSON

The main screen includes:

- a collapsible filter sidebar for tasks, models, producers, API providers, open weights, dates, missing accuracy and tags
- five views: `Leaderboard`, `Runs`, `Scatter`, `Radar` and `Agreement`
- run details with a token profile, links and previews

## Starting The Dashboard

### Local-Only Mode

Use this when you open the dashboard directly from disk with `file://`.

1. Put your `*_metrics.json` files under `data/metrics/`.
2. Open `web/index.html` in a browser.
3. Open `Data`, choose `Open metrics folder`, and select the folder that contains the metrics files.

In `file://` mode the dashboard cannot auto-scan local folders, so the one manual folder-selection step is required by the browser.

### Server Mode

From repository root:

```bash
python -m http.server 8000
```

Then open `http://localhost:8000/web/`.

The dashboard checks the metrics directory listing on startup. If a compact
catalogue is available, it compares the catalogue's run filenames with the
actual `*_metrics.json` filenames before displaying the results.

The catalogue is used when the filename sets match. If it is missing, invalid,
or incomplete, the dashboard loads individual metrics with up to six concurrent
requests. A warning identifies an outdated catalogue in the Data menu and above
the results. The existing `web/metrics-manifest.json` file list also supports
server deployments where directory listings are unavailable.

The `Reload` action under `Data` refreshes the current source.

When `data/metrics/agreement_summary.json` is present, the dashboard loads it
alongside the run catalogue and enables agreement metrics. Same-model and
cross-model similarity trees use `data/metrics/agreement_clusters.json`, which
server-mode dashboards load on opening the Agreement tab.

Pricing metadata for the scatterplot and run details is loaded from `web/config_prices.js`.
If you deploy the dashboard under a rewritten root or any setup that exposes only `web/`, make sure that file is published there as well.
The price update flow writes a mirrored dashboard copy automatically when it generates the root `config_prices.js`.

### Compact Catalogue

The benchmark runner generates `metrics-catalogue.json` and
`metrics-catalogue.json.gz` in the metrics directory alongside the agreement
files after each run that writes metrics. These files contain the scores,
metadata, token and pricing inputs, and configuration values needed for filtering
and comparing runs, including stable prompt identifiers for custom rankings.
The dashboard fetches the complete original metrics JSON
when opening a run's details.

Run either command to refresh the catalogue and both agreement files from the
existing metrics collection.

```bash
python benchmark_agent.py --agreement_only
python benchmark_agent.py --metrics_only
```

To regenerate just the catalogue and the optional web manifest for the local
repository, run:

```bash
python web/generate_metrics_manifest.py
```

Upload the individual metrics and agreement files, then
`metrics-catalogue.json` and `metrics-catalogue.json.gz` to the same
published metrics directory. The generated web manifest can be uploaded beside
`index.html`. Each catalogue file has a fixed filename and is replaced
atomically during generation. The browser revalidates them on each visit using
HTTP caching.

The directory listing check compares filenames. Regenerate the catalogue when
you change existing metrics files in place, for example after repricing or
correcting results, as well as when runs are added or removed.

### Manifest Notes

`web/generate_metrics_manifest.py` is optional but useful for larger collections.

- `metrics_files` provides the individual file list for manifest-based fallback
- if a listed file 404s, the dashboard retries by filename in common metrics directories
- `metrics_base_dirs` can extend those retry directories
- if manifest loading fails, the dashboard falls back to directory discovery when possible

### Apache Compression And Caching

Apache can compress text-based dashboard assets and JSON responses automatically.
If the server has `mod_filter`, `mod_deflate` and `mod_headers` enabled and
permits per-directory `FileInfo` overrides, add these directives to the site's
`.htaccess` file. Apply the rules in the published metrics directory too if it
is mapped separately from the dashboard document root.

```apache
<IfModule mod_filter.c>
    <IfModule mod_deflate.c>
        AddOutputFilterByType DEFLATE application/json application/javascript text/javascript text/css text/html
    </IfModule>
</IfModule>

<IfModule mod_headers.c>
    <FilesMatch "\.(json(\.gz)?|html|js|css)$">
        Header set Cache-Control "no-cache"
    </FilesMatch>
</IfModule>
```

The precompressed catalogue can also be loaded as a gzip file by the browser,
including on servers with ordinary static-file hosting.

On Windows, request a current JSON resource and inspect its response headers.

```powershell
curl.exe -sS --compressed -D - -o NUL https://dhaibench.silent3.ff.cuni.cz/data/metrics/agreement_summary.json
```

On Linux or macOS, use `curl` and `-o /dev/null`.
When compression is active, look for `Content-Encoding: gzip` and
`Vary: Accept-Encoding`. The caching rule should produce
`Cache-Control: no-cache`, which allows a cached file to be reused after
checking its validators. Apache normally supplies `ETag` and
`Last-Modified` for static files.

In the browser's Network panel, clear the **Disable cache** checkbox and reload
the dashboard twice. The second load can reuse validated cached files
(`304 Not Modified` responses). A successful catalogue startup retrieves the
directory listing, catalogue and agreement summary, with individual metrics
requests appearing as run details are opened. The Agreement tab loads the
clustering data when needed.

## Loading Modes And Source Status

The header's `Data` menu exposes the file and warning counts and the source controls.

- `Open metrics folder`: choose a local folder through the browser file-system picker
- `Reload`: reload the active source

The status line reports:

- current mode, such as `server` or `folder`
- number of loaded files
- warning count

Warnings are summarized inside the menu so you can inspect malformed or skipped files. `Share` copies the link for the current view, and the button next to it switches between the light and dark themes.

## Navigating The Dashboard

Narrow the run set in the sidebar, compare runs in the leaderboard, and open individual runs for deeper details.

By default, general comparisons exclude all runs with an explicitly configured temperature,
including 0 and 1. Detection checks run configuration, control telemetry, legacy
top-level temperature fields and temperature tags. Unset temperatures use provider
defaults; missing historical values remain unknown. This applies to leaderboard
charts and model rankings, custom rankings and coverage matching, radar, price/time
scatterplots, agreement views and the comparison run count. Precomputed
agreement values are shown only when all contributing runs are loaded and eligible
for the current temperature selection.
The header shows the task, model and run counts for the current view. Where
something is left out, it adds the total in the loaded catalogue, as in
`330 of 380` runs.

The Runs view includes all runs matching the same sidebar filters for inspection,
including explicit-temperature runs, missing metrics and individual-run charts.
Tag counts include these inspectable runs, so temperature tags remain selectable
even though those runs are excluded from general comparisons.
Selecting any `temp_` tag includes explicit-temperature runs in all comparison
views under the usual sidebar filters and OR tag matching. Clearing temperature
tag selections restores the default exclusion. Agreement summaries still require
all contributing runs to be loaded.

## Filters

The left sidebar controls the active subset of runs. Its sections `Tasks`, `Models`, `Runs` and `Tags` are open by default and fold when you click their headings.

- The search field at the top finds tasks, models and tags by name.
- Each task shows its number of distinct models and its run count. Each model shows its number of distinct tasks and its run count. Both counts reflect the other active filters.
- Click `A–Z` to sort tasks or models by name, or a count heading to sort highest first, with alphabetical order for ties. Clicking the active count heading again returns to A–Z.
- `Producer` and `Provider` above the model list group the models by who made them or by the API that served them. Tick a group to filter by the whole producer or provider, or open it and tick single models. `All` shows one plain list.
- `Open weights` uses known model releases and publication metadata, including the benchmark's `open source` tag.
- `Runs` holds the date ranges (`Add range`) and `Only with accuracy`.
- `Tags` are derived from semicolon-delimited run tags. The small number is the run count.

Useful behavior:

- use Shift-click to select a range of tasks or models
- choices with no runs under the other filters stay visible and dimmed. Selected ones can still be cleared individually
- a model is included when it is ticked itself or its producer is ticked. When providers are ticked too, runs must also come from one of those providers
- several time ranges are combined with OR, as are several tags
- active filters are listed at the top as removable chips. `Clear` empties one section and `Clear all` removes every filter and the search
- the button on the sidebar's edge collapses it to a narrow rail and reopens it. On smaller screens the `Filters` button opens the filters as a drawer, closed with `Done` or Escape

The dashboard persists most UI state in browser storage, including filters, selected tab, grouping mode, and theme.

`Share` in the header copies a URL for the current view. The URL stores filters,
selected tags, the selected view and its options, Runs columns and sorting,
agreement mode, open run or agreement-tree details, and scatter zoom windows.
Links made with earlier versions of the dashboard still open. Shared links
restore fully when the recipient loads the same published server metrics. For
locally selected folders or files, the recipient must load the same local metrics
source first because browsers cannot reopen local files from a URL.

## Leaderboard

The leaderboard is the main analysis area. `Metric` changes the ranking basis in the Leaderboard, Scatter and Radar views:

- Accuracy
- Cohen's Kappa
- Macro F1
- Macro Precision
- Macro Recall
- Calibration ECE

Available tabs:

- `Leaderboard`: model rankings, task and run results, best runs per task and the custom leaderboard
- `Runs`: configurable sortable per-run table
- `Scatter`: the metric against price, date or speed
- `Radar`: model profiles across tasks or tags
- `Agreement`: repeated-run and cross-model agreement

### Custom Leaderboard

Select `Custom weights` in the Leaderboard view.
Choose tasks and models in the sidebar and expand `Task weights` to enter relative
weights. The weight fields start collapsed so the plot is visible immediately.
Use `Back to Leaderboard` to return to the main model rankings.
Weights of 3 and 1 give tasks shares of 75% and 25%, respectively. A zero weight
excludes a task from scoring. Tasks retain their weights when filtered out, and
`Equal weights` sets each displayed weight to 1. The custom view has its own Accuracy and
Macro F1 selector.

Open `Match coverage` next to `Equal weights` to find eligible results for the
current scoring metric. The control is highlighted when either action has matches.
Each action shows its match count and updates its corresponding sidebar filter.

- `Tasks ran on selected models` selects tasks with a score for every filtered
  model. It searches across all tasks and sets any matched zero weight to 1.
- `Models benchmarked on selected tasks` selects models with a score for every
  selected task. It searches across the model list under the active producer, API
  provider, and open-weights filters. With the task filter cleared, it requires
  coverage of all displayed tasks.

Both actions honor the tag, date, and missing-accuracy filters.

Scores are averaged within each model and task first, then combined
as `sum(weight * task_score) / sum(weight)`. Repeat counts and dataset sizes do not
change task importance. Runs with the same model name are grouped across providers,
service tiers and generation settings, matching the `Model` grouping in the Leaderboard
view. The leaderboard lists providers under each model, and run details show
the provider and configuration. The OpenRouter `gpt-oss-120b:free` route is
grouped under `gpt-oss-120b` with its original request identifier and free
pricing available in the run details. Claude Haiku 5.5 runs use
`claude-haiku-5-5` as their shared model name, including historical
`claude-haiku-5.5` and `anthropic/claude-haiku-5.5` identifiers. Original
provider request identifiers are retained for routing and pricing.
Costs are calculated for each run before
averaging within tasks. The dashboard estimates subscription runs at standard
native API rates, with OpenRouter and Requesty as fallbacks for the same
model. It uses saved token totals and prices reported cache writes at the rate
in the selected rate card.

Only models with a score on every positively weighted task in the sidebar selection
receive a rank. Incomplete models appear below them with task-count and
weighted coverage. Expand a model row to inspect task scores, contributions,
evaluated sample counts and individual runs. Known stopped/partial runs are
excluded. Different known input filenames or system prompts among the eligible
runs being averaged for the same model/task are flagged as ambiguous; narrow
filters before ranking them. Older artifacts may lack enough
metadata to verify dataset or prompt comparability.
Dataset filenames used by other models or excluded runs do not remove a model's
task coverage. Grouping by task name does not verify that different models used
identical datasets; use the run details and filters to choose comparable results.

The scatterplot compares weighted score with **estimated USD per 1,000
predictions**. Each run's estimated cost is divided by its recorded prediction
count and multiplied by 1,000. These rates are averaged within tasks, then combined
with the same task weights used for scoring. This describes a mix whose task
shares follow the chosen weights; it is not the total cost of the benchmark files.
Missing costs or prediction counts make the aggregate cost unknown rather than
zero or a partial average. Such models remain in the table but are omitted from
the numeric chart. Zero-cost estimates remain valid chart points. Select a point
with the mouse or keyboard to open its model breakdown.
The plot starts fitted to all plotted models. `Reset Zoom` restores the full
scale, and `Auto Zoom` fits the points again. Drag across the plotting area to
zoom into a region, or double-click the plot to restore the full view.
The plot adapts its axes and labels to the available screen width.
The `Model names` switch adds the model name after each point's rank number
(for example, `#1 kimi-k3`). It defaults to off and is saved with the view and
included in share links. Labels are placed automatically around their points,
prioritizing the highest-ranked models and trying progressively more distant
positions to avoid other labels, point markers and chart edges. A connector line
appears when a label has to move farther from its point. Very dense plots can still
have overlaps when no free position is available.

Each model has a matching color and shape in the chart, model legend
and leaderboard table, the same as in the Scatter view. These markers remain stable when weights, rankings or
filters change within the loaded catalogue. A small center dot marks each point's
actual coordinate, and hovering or focusing a point shows guides to the axes.
Hover or focus a point, legend entry
or model row to highlight its counterparts. Select a legend entry to open the
task breakdown. The legend contains only models plotted in the chart: incomplete
models and models with unknown cost appear only in the table. If no model can be
plotted, both the chart and legend are hidden.
The table emphasizes model names and scores, with secondary provider text,
alternating row backgrounds and matching score bars. Full configuration details
remain available through the individual runs in the expanded model row.

Weights and the metric persist in browser storage and the existing share URL.
Saved tasks that disappear from the source remain required until deselected.
`Export CSV` includes task contributions, coverage, pricing date and underlying
run references. Shared views require the same metrics source, and updated metrics
or catalogue prices can change the result. Composite confidence intervals are
not displayed because repeated runs may evaluate the same examples.

### Leaderboard Tab

`Group by` selects what each row stands for: `Model`, `Task` or `No group`. All
three are one table with the same scale of the selected metric.

The default model table uses **Task-adjusted** ordering, based on the two-way
regression used for the paper's task-adjusted family comparison. It lists
adjusted and observed scores and task counts. In each row the dot is the
task-adjusted score, the tick the observed mean and the band the 95% interval.

- The filters next to the title show `Ranked` models, models with `Too few tasks`
  for a rank, models with `No score`, or `All`, each with its count. The table
  starts with the ranked models, or with all of them when models are ticked in
  the sidebar.
- Click `Adjusted`, `Observed` or `Tasks` to sort. Models keep their overall rank
  in every order.
- Expand a model to see its tasks, and a task to see its runs. Hollow dots mark
  estimated scores for tasks the model has not run, and `Estimate` has a hover
  explanation. Click a run, or a task with a single run, to open its details. They
  appear beside the table on wide windows, where they stay in view while you scroll,
  and in a dialog on narrower ones.
- The `#` column of an expanded model shows its rank within each task: the place of
  the run among all completed runs for that task. With several runs, the task row
  shows the best rank and each run its own. With `No group`, the same rank is in the
  `Task rank` column. Ranks follow the metric and the filters but include models
  outside the model-name selection. Equal scores share a rank, and known partial runs
  have none.
- An `Eligible mean` appears when the mean of valid, completed runs used for the
  ranking differs from the displayed mean across all scored runs. Hover over the
  label for the explanation.

Options below the title:

- `Task-adjusted` (model table) switches between the adjusted ranking and observed means
- `Best run per task` lists the best run for each task
- `Intervals` shows or hides the confidence intervals and prediction ranges
- `Detailed chart` replaces the table with bars that retain the spread of results, task labels and selected tags

Sorting, category and options persist in browser storage and in shared URLs.
`How ranking works` opens a description of the method and included tasks.

- Repeated completed runs are averaged within each model and task. A
  least-squares regression with model and task effects is fit to these observed
  means, using the logit scale for Accuracy (clipped to 0.1–99.9% for fitting)
  and the original scale for all other main metrics.
- The regression estimates missing model/task scores within the metric's valid
  range. Every observed task mean is retained, and all tasks in the comparison
  receive equal weight in the final score.
- The reference set follows the task, tag, date, missing-accuracy and model-facet
  filters, including the default exclusion of explicit-temperature runs. It
  includes models outside the model-name filter so selecting a model does not
  change its comparison basis. With no explicit task selection, tasks with
  eligible scores define the comparison. Explicitly selected tasks remain
  required even when their scores are unavailable.
- A multi-task rank requires eligible measured results on at least half of the included
  tasks, with a minimum of two distinct tasks. Missing scores can be estimated
  with two observed tasks when the observed model/task combinations connect all
  target tasks and provide residual degrees of freedom. Ranked models have
  numbered positions ordered by adjusted performance. Other models are
  ordered by observed performance by default, with eligible task counts visible.
  In the detailed chart, unranked models follow below a divider in descending
  order of eligible task coverage, with alphabetical order for ties.
  Known partial runs are excluded from the regression and remain in the observed
  scores.
- The table displays adjusted scores when available,
  with eligible task coverage and rank status. Hover over a model to see its run and
  task counts and the central 95% prediction range for missing-task
  estimates, calculated from 4,096 deterministic joint predictive draws. The
  range accounts for coefficient and residual uncertainty while holding observed
  task means fixed. The expanded groups retain all original run rows and links
  to the run details.

The adjustment assumes that task names identify comparable benchmark variants
and additive model and task effects describe their performance. Switch
`Task-adjusted` off to compare observed means. The setting is saved
with the view and included in shared URLs.

Grouped observed means average repeated runs within each task and model first, so each task/model contributes once to the grouped summary.

For metrics where lower is better, such as calibration error, the dashboard labels that explicitly.

For accuracy-like metrics, observed means and individual runs can
also draw approximate 95% confidence intervals derived from the evaluated sample
size.

### Scatter Tab

The scatter plot compares the current metric with one of four horizontal axes:
`Price per 1k predictions` (default), `Price per task`, `Date` (of the latest scored run)
or `Seconds per request`. Prices and durations use a compressed scale.

Points stand for `Models` (default), `Tasks` or `Single runs`. Options below the title:

- `Markers` tells models and tasks apart by colour and shape. For models, the colour is the producer and the shape the model. Seven producers have their own colour and the others share grey. For single runs, the colour is the task and the shape the model. Switched off, all points look alike
- `Split by task` draws one small plot per task, all on the same scale
- `Intervals` shows the regression's 95% prediction ranges and approximate confidence intervals for measured scores
- `Labels` writes names beside the points where there is room. Points on the Pareto line are always labelled and underlined, also with `Labels` off, and a thin line connects a label that had to move away from its point
- `Task-adjusted` switches model points between the leaderboard's adjusted comparison and observed means

With task adjustment, filled markers show ranked models at their adjusted scores
and hollow markers show models with too few tasks at their observed means. Ranks
and eligibility are the same as in the leaderboard. Grouped prices and speeds
weight tasks equally for models and models equally for tasks, using recorded
values. Points without a known value stand at the left, under `Unknown`.

The dotted line is the Pareto frontier. It connects nondominated ranked models
with known horizontal values, favouring lower cost, shorter requests or earlier
dates together with the preferred direction of the metric. It follows the active
filters and stays the same when zooming.

The full legend below the plot lists every model or task with its marker, the
selected horizontal value and its score. Ranked models are in rank order. Hover
over an entry to highlight its points, or click it to keep them highlighted. The
tooltip adds the remaining scores and pricing details.

The axes are fitted to the points. Drag across the plot to zoom, and double-click
or select `Reset zoom` to return. `Full scale` shows the metric's full range
(0–100% for percentage metrics) and `Fit to points` goes back. Clicking
a model or task point keeps it highlighted, like its legend entry. With `Single runs`,
clicking a point opens the details of that run.

### Runs Tab

The Runs view gives a dense sortable comparison across all runs matching the
sidebar filters, including runs with explicit temperatures or missing scores.
Its column selection and sorting are independent of the leaderboard's main metric.

- open `Columns` to choose visible fields. The available fields include run identity, task, model, provider, tags, dates, scores, agreement, cost, request and token counts, runtime, run status, and filename.
- `Reset columns` restores the default metric columns. Visible columns and sorting are saved in browser storage and shared links.
- click a column header to sort. Missing values stay at the end in both directions.
- highlighted cells mark the preferred value for that metric in the current selection
- `Repeat α` is filled only for runs that belong to a repeated same-model agreement group
- row labels may include selected tag badges
- clicking a row opens the run details, beside the table on wide windows and in a dialog on narrower ones

The table supports vertical scrolling through all runs and horizontal scrolling
through additional columns on narrow screens or with wide metric sets.

## Agreement

The `Agreement` tab reads the precomputed `agreement_summary.json` artifact.

- the `Agreement` switch selects `Same model` or `Cross-Model`, with `Cross-Model` selected by default
- `Same model` shows Krippendorff's alpha across repeated runs of one provider/model on the same comparable task variant
- `Cross-Model` shows Krippendorff's alpha across one representative run per provider/model on the same comparable task variant
- `Compare by` appears only in `Cross-Model` mode and switches between the `Latest` and `Best Accuracy` representative policies
- sort the tables by task name (A–Z by default), model or run count, and alpha. Alpha is displayed for fully represented groups, while rows with filtered similarity data remain accessible through their tree buttons
- when `agreement_clusters.json` is present, both `Same model` and `Cross-Model` provide clickable similarity trees in the table. Cross-model rows also display a miniature tree preview on wider screens
- same-model trees cluster repeated runs of one provider/model on the same comparable task variant
- cross-model trees cluster one representative run per provider/model, and they are recomputed in the browser for the currently visible representative models so filters can redraw the clustering even when the full-group alpha row is hidden
- `Overall model tree` combines pairwise disagreement across the currently filtered tasks. It averages comparable run pairs within each dataset and tag variant, variants within each task, and shared tasks equally. Model names are combined across providers. Updated clustering artifacts include all comparable run pairs, while older artifacts use the selected representative policy. The tree uses average linkage over available model pairs and reports shared-task coverage and disconnected model groups

### Radar Tab

The radar view compares model profiles across multiple tasks or tags.

- the `Task` and `Tag` switch selects the axes, with `Task` selected by default
- the chart plots average metric values for each model across the selected axes
- `Scale` switches between `Linear` and `Contrast`
- at least three axes are required to render the radar
- all models are shown by default. `Top 8 only` limits the chart to the best models, with controls to load more or show all again. The legend is sorted by model name. Hover over a name to highlight its shape

For lower-is-better metrics, smaller shapes represent better values.

## Run Details

Run details open from individual runs in the leaderboard, scatter points, and rows in the Runs view.

The always-visible summary shows task, model, provider, timestamp, recorded
stop status, accuracy, macro F1, evaluated examples, and estimated cost.
"No recorded stop reason" does not establish that a historical run completed.

The `Prompt Token Profile` directly above Evaluation shows average reported tokens
per prediction, token totals, prediction count and estimated cost for the selected
run. Its stacked bar uses uncached input, cached input, output excluding thinking,
and thinking. Cached input and thinking are subsets of the benchmark's input and
output totals, respectively, and each token is counted once in the stack.

Native expandable groups organize the remaining details:

- **Evaluation** (open initially): aggregate scores, counts, task description, tags, label-metric availability, and heatmap preview.
- **Confidence & calibration**: ECE, MCE, Brier score, calibration sample/bin counts, confidence source, and calibration preview.
- **Agreement**: repeated-run and cross-model alpha with run/model counts and representative policy.
- **Model & generation**: model metadata, sampling controls, reasoning settings, and service tier.
- **Prompt strategy**: system prompt, layout, few-shot count, batching, and explanation/reasoning settings.
- **Execution & request controls**: active runtime, prompt timestamps, stop reason, execution settings, and expandable control acceptance/rejection summaries.
- **Tokens, cache & cost**: token totals, current pricing, and nested usage, cache, and stored-pricing diagnostics.
- **Files & provenance**: recorded input/output/labels paths, truth source, processing mode, and artifact links.
- **Raw metrics JSON**: the complete original payload, collapsed initially.

There is no dedicated per-label table or numeric confusion matrix. The existing
heatmap preview and complete raw JSON remain available. Diagnostic summaries omit
example IDs. Missing historical configuration values display as N/A or are omitted;
explicit false and zero values remain visible.

Displayed catalogue cost is recalculated using the dashboard's current catalogue.
Stored JSON cost and pricing provenance appear separately when available, since
these estimates can differ after catalogue updates.

## Tips

- If `file://` mode appears empty, open `Data` and choose `Open metrics folder`. Automatic loading works in server mode.
- If a run is missing from the dashboard, check the warning summary first.
- Use tags plus time ranges together when comparing experimental slices.
- Switch `Metric` before interpreting rankings. The same filtered dataset can look very different by accuracy versus calibration error.
