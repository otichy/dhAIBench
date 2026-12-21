/* Dashboard integration. Calculations live in custom_leaderboard.js. */
let customChartResizeObserver = null;

function renderCustomLeaderboard(container, runs) {
  const api = window.DHAIBenchCustomLeaderboard;
  const settings = state.customLeaderboard;
  // Use the full loaded catalogue, not rank or the filtered rows, for stable styles.
  const modelNames = new Map(state.runs.map((run) => [api.modelIdentity(run).key, run.model]));
  const seriesStyles = buildModelSeriesStyleMap([...modelNames.keys()].sort());
  const taskNames = state.selectedTasks.length ? state.selectedTasks
    : uniqueNonEmptyStrings([...state.tasks, ...Object.keys(settings.weights)]);
  let addedTask = false;
  taskNames.forEach((task) => {
    if (!Object.hasOwn(settings.weights, task)) {
      settings.weights[task] = { weight: 1 };
      addedTask = true;
    }
  });
  if (addedTask) persistUiState();
  const element = (tag, text, className) => {
    const node = document.createElement(tag);
    if (text != null) node.textContent = text;
    if (className) node.className = className;
    return node;
  };
  const button = (label, action) => {
    const node = element("button", label, "btn");
    node.type = "button";
    node.addEventListener("click", action);
    return node;
  };
  const toRecord = (run) => {
    const raw = run.rawMetrics || {};
    const source = raw.source_input_csv || (Array.isArray(run.runConfig?.input) && run.runConfig.input.length === 1 ? run.runConfig.input[0] : "");
    return { ...api.modelIdentity(run), task: run.task,
      metric: settings.metric === "macro_f1" ? run.macroF1 : run.accuracy,
      cost: Number.isFinite(run.inputTokensTotal) && Number.isFinite(run.outputTokensTotal)
        && raw.token_usage_totals?.attempts_with_token_usage !== 0 ? run.estimatedCostUsd : null,
      // Never substitute labelled/evaluated examples for an unknown prediction count.
      predictions: run.predictionCount,
      samples: raw.evaluated_example_count ?? run.totalExamples,
      partial: metricsAggregationApi.isKnownPartialRun(run),
      dataset: source ? normalizeSlashes(source).split("/").pop() : "",
      protocol: (run.catalogueOnly && run.runConfig?.system_prompt_id) || run.runConfig?.system_prompt || "",
      path: run.filePath, run };
  };
  container.classList.add("custom-leaderboard");
  const controls = element("div", null, "custom-controls");
  const metricLabel = element("label", null, "field");
  const metricSelect = element("select");
  metricSelect.id = "customMetric";
  [["accuracy", "Accuracy"], ["macro_f1", "Macro F1"]].forEach(([value, label]) => {
    const option = element("option", label);
    option.value = value;
    metricSelect.append(option);
  });
  metricSelect.value = settings.metric;
  metricLabel.append(element("span", "Metric"), metricSelect);
  controls.append(metricLabel);

  const coverage = element("div", null, "custom-coverage");
  const coverageActions = element("div", null, "custom-coverage-actions");
  coverageActions.id = "customCoverageActions";
  const setCoverageExpanded = (expanded) => {
    coverageActions.hidden = !expanded;
    coverageToggle.setAttribute("aria-expanded", String(expanded));
  };
  const coverageToggle = button("Match coverage", () => setCoverageExpanded(coverageActions.hidden));
  coverageToggle.classList.add("custom-coverage-toggle");
  coverageToggle.id = "customCoverage";
  coverageToggle.setAttribute("aria-controls", coverageActions.id);
  setCoverageExpanded(false);
  const coverageAction = (label, matches, title, apply) => {
    const option = button(null, () => {
      apply(matches);
      document.getElementById("customCoverage")?.focus({ preventScroll: true });
    });
    option.append(element("span", label), element("small", `${matches.length} ${matches.length === 1 ? "match" : "matches"}`));
    option.disabled = matches.length === 0;
    option.title = title;
    return option;
  };
  const coverageSettings = { metric: settings.metric };
  const taskCandidates = getMatchingRuns({ ignoreTasks: true });
  const filteredModels = state.selectedModels.length
    ? state.selectedModels
    : uniqueNonEmptyStrings(taskCandidates.map((run) => run.model));
  const taskCoverage = api.calculate(taskCandidates.map(toRecord), state.tasks, coverageSettings);
  const sharedTasks = api.findSharedTasks(taskCoverage.rows, state.tasks, filteredModels);
  const modelCandidates = getMatchingRuns({ ignoreModels: true });
  const modelCoverage = api.calculate(modelCandidates.map(toRecord), taskNames, coverageSettings);
  const matchingModels = modelCoverage.rows.filter((row) => row.complete).map((row) => row.key);
  coverageToggle.disabled = sharedTasks.length === 0 && matchingModels.length === 0;
  if (coverageToggle.disabled) coverageToggle.title = "No complete coverage for the current selection.";
  const metric = METRIC_LABELS[settings.metric];
  coverageActions.append(
    coverageAction("Tasks ran on selected models", sharedTasks, `Select tasks with an eligible ${metric} score for every filtered model.`, (tasks) => {
      tasks.forEach((task) => {
        if (api.taskSetting(settings, task).weight === 0) settings.weights[task] = { weight: 1 };
      });
      setSelectedTasks(tasks);
    }),
    coverageAction("Models benchmarked on selected tasks", matchingModels, `Select models with an eligible ${metric} score for every selected task.`, setSelectedModels)
  );
  coverage.append(coverageToggle, coverageActions);
  coverage.addEventListener("focusout", (event) => {
    if (!coverage.contains(event.relatedTarget)) setCoverageExpanded(false);
  });
  coverage.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && !coverageActions.hidden) {
      event.stopPropagation();
      setCoverageExpanded(false);
      coverageToggle.focus({ preventScroll: true });
    }
  });

  const records = runs.map(toRecord);
  const weights = element("div", null, "custom-weights");
  weights.id = "customWeights";
  weights.setAttribute("role", "group");
  weights.setAttribute("aria-labelledby", "customWeightsToggle");
  const weightsToggle = button("Task weights", () => setWeightsExpanded(!state.customWeightsExpanded));
  weightsToggle.id = "customWeightsToggle";
  weightsToggle.classList.add("custom-weights-toggle");
  weightsToggle.setAttribute("aria-controls", weights.id);
  function setWeightsExpanded(expanded) {
    state.customWeightsExpanded = expanded;
    weights.hidden = !expanded;
    weightsToggle.setAttribute("aria-expanded", String(expanded));
  }
  setWeightsExpanded(state.customWeightsExpanded);
  const fields = new Map();
  const resetWeights = button("Equal weights", () => {
    fields.forEach(({ input }, task) => {
      settings.weights[task] = { weight: 1 };
      input.value = 1;
      input.removeAttribute("aria-invalid");
    });
    persistUiState();
    refresh();
  });
  resetWeights.disabled = taskNames.length === 0;
  const weightsHeader = element("div", null, "custom-weights-header");
  const weightActions = element("div", null, "custom-weights-actions");
  weightActions.append(coverage, resetWeights);
  weightsHeader.append(weightsToggle, weightActions);
  taskNames.forEach((task, index) => {
    const row = element("div", null, "custom-weight-row");
    const label = element("label", task, "custom-task-label");
    const input = element("input");
    input.type = "number";
    input.min = "0";
    input.step = "any";
    input.value = api.taskSetting(settings, task).weight;
    input.setAttribute("aria-label", `Weight for ${task}`);
    input.id = `customWeight${index}`;
    label.htmlFor = input.id;
    const share = element("span", "0%", "custom-task-share");
    fields.set(task, { input, share });
    row.append(label, input, share);
    weights.append(row);
    input.addEventListener("input", () => {
      const weight = input.valueAsNumber;
      const valid = Number.isFinite(weight) && weight >= 0;
      input.setAttribute("aria-invalid", String(!valid));
      if (valid) {
        settings.weights[task] = { weight };
        persistUiState();
      }
      refresh();
    });
  });
  controls.append(weightsHeader);
  els.customLeaderboardControls.appendChild(controls);
  container.append(weights);
  const results = element("div", null, "custom-results");
  container.append(results);
  metricSelect.addEventListener("change", () => {
    settings.metric = metricSelect.value;
    persistUiState();
    renderLeaderboard(state.filtered);
    document.getElementById("customMetric")?.focus();
  });

  function refresh() {
    customChartResizeObserver?.disconnect();
    customChartResizeObserver = null;
    results.replaceChildren();
    if (weights.querySelector('[aria-invalid="true"]')) {
      const error = element("p", "Enter a non-negative number for each task weight.", "warn");
      error.setAttribute("role", "status");
      results.append(error);
      fields.forEach(({ share }) => { share.textContent = "—"; });
      return;
    }
    const result = api.calculate(records, taskNames, settings);
    const shares = new Map(result.tasks.map((task) => [task.task, task.share]));
    fields.forEach(({ share }, task) => { share.textContent = `${formatNum((shares.get(task) ?? 0) * 100, 1)}%`; });
    if (!result.tasks.length) {
      results.append(element("p", "Give at least one task a positive weight to create a leaderboard.", "muted"));
      return;
    }
    const complete = result.rows.filter((row) => row.complete);
    const plotted = complete.filter((row) => row.cost !== null);
    const pricingDate = window.MODEL_PRICING_CATALOG?.updated_at || "Unknown";
    const summary = element("p", `${complete.length} ranked models · ${result.rows.length - complete.length} incomplete · ${result.tasks.length} tasks`, "custom-summary");
    summary.setAttribute("role", "status");
    summary.setAttribute("aria-live", "polite");
    const resultHeader = element("div", null, "custom-results-header");
    const resultActions = element("div", null, "custom-results-actions");
    const methodology = element("details", null, "dashboard-popover custom-methodology");
    methodology.append(element("summary", "How scores and costs are calculated", "leaderboard-method-trigger"));
    const methodBody = element("div", null, "dashboard-popover-body");
    methodBody.append(element("p", "Runs with the same model name are grouped across providers and settings, as in the leaderboard. Scores are averaged across eligible runs within each task, then combined using the task weights. Cost is the mean of run costs per 1,000 predictions within each task, then the weighted mean across tasks. Unknown prices or prediction counts are never treated as zero.", "muted"));
    methodBody.append(element("p", `Estimates use catalogue pricing updated ${pricingDate}. Shared links require the same metrics source; results can change when data or prices change.`, "muted"));
    methodBody.append(element("p", "Ranking requires a score on each positively weighted task. Known partial/stopped runs are excluded. Distinct known input filenames or system prompts within one model's eligible task runs require narrower filters. Dataset differences in other models do not remove coverage. Older artifacts may lack dataset, prompt or completion metadata; task names alone cannot establish full comparability.", "muted"));
    methodology.append(methodBody);
    const exportButton = button("Export CSV", () => {
      const blob = new Blob(["\uFEFF", api.csv(result, pricingDate, buildShareUrl())], { type: "text/csv;charset=utf-8" });
      const url = URL.createObjectURL(blob);
      const anchor = element("a");
      anchor.href = url;
      anchor.download = "custom-leaderboard.csv";
      document.body.append(anchor);
      anchor.click();
      anchor.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    });
    exportButton.disabled = !result.rows.length;
    exportButton.classList.add("custom-export-btn");
    resultActions.append(methodology, exportButton);
    resultHeader.append(summary, resultActions);
    results.append(resultHeader);
    if (!complete.length) results.append(element("p", "No model has eligible results for every selected task. Review the missing-task details below, select fewer tasks, or broaden the sidebar filters.", "muted"));
    else if (!plotted.length) results.append(element("p", "No ranked model has a known cost to plot. Scores are available in the table below.", "muted"));
    const detailTargets = new Map();
    const linkedNodes = new Map();
    const highlight = (key) => {
      linkedNodes.forEach((nodes, seriesKey) => nodes.forEach((node) => {
        node.classList.toggle("is-highlighted", seriesKey === key);
        node.classList.toggle("is-muted", Boolean(key) && seriesKey !== key && node.classList.contains("custom-point"));
      }));
    };
    const linkSeries = (node, row) => {
      node.dataset.customSeries = row.key;
      node.style.setProperty("--series-color", seriesStyles.get(row.key).color);
      if (!linkedNodes.has(row.key)) linkedNodes.set(row.key, []);
      linkedNodes.get(row.key).push(node);
      node.addEventListener("mouseenter", () => highlight(row.key));
      node.addEventListener("mouseleave", () => highlight(document.activeElement?.closest("[data-custom-series]")?.dataset.customSeries));
      node.addEventListener("focusin", () => highlight(row.key));
      node.addEventListener("focusout", (event) => highlight(event.relatedTarget?.closest("[data-custom-series]")?.dataset.customSeries));
    };
    const selectRow = (row) => {
      const target = detailTargets.get(row.key);
      target.details.open = true;
      target.title.focus();
      highlight(row.key);
      target.details.scrollIntoView({ block: "nearest", behavior: "smooth" });
    };
    const chart = element("div", null, "custom-chart");
    if (plotted.length) results.append(chart);
    const legend = element("div", null, "custom-legend");
    legend.setAttribute("role", "group");
    legend.setAttribute("aria-label", "Model colors and shapes");
    plotted.forEach((row) => {
      const item = button("", () => selectRow(row));
      item.className = "custom-legend-item";
      item.title = row.label;
      item.setAttribute("aria-label", `Show task breakdown for ${row.label}`);
      item.append(createCustomSeriesMarker(seriesStyles.get(row.key)), createCustomSeriesLabel(row, modelNames.get(row.key)));
      const status = `#${row.rank} · ${formatNum(row.score, 2)}%`;
      item.append(element("span", status, "custom-legend-status"));
      linkSeries(item, row);
      legend.append(item);
    });
    if (plotted.length) {
      results.append(element("p", "Models · Select for task details", "muted custom-legend-heading"), legend);
    }
    const tableWrap = element("div", null, "custom-table-wrap");
    const table = element("table", null, "custom-ranking");
    table.append(element("caption", `Custom leaderboard by ${METRIC_LABELS[settings.metric]}`));
    const head = element("thead");
    const headings = element("tr");
    ["Rank", "Model and task breakdown", "Weighted score", "USD / 1,000 predictions", "Task coverage"].forEach((text) => {
      const th = element("th", text); th.scope = "col"; headings.append(th);
    });
    head.append(headings); table.append(head);
    const body = element("tbody");
    result.rows.forEach((row) => {
      const tr = element("tr", null, row.complete ? "" : "custom-incomplete");
      linkSeries(tr, row);
      const rankCell = element("td");
      rankCell.append(element("span", row.rank === null ? "Unranked" : `#${row.rank}`, "custom-rank-badge"));
      tr.append(rankCell);
      const modelCell = element("td");
      const details = element("details");
      const title = element("summary", null, "custom-model-summary");
      title.title = row.label;
      title.append(createCustomSeriesMarker(seriesStyles.get(row.key)), createCustomSeriesLabel(row, modelNames.get(row.key)));
      details.append(title);
      detailTargets.set(row.key, { details, title });
      const breakdown = element("div", null, "custom-breakdown");
      breakdown.append(element("p", row.label, "muted"));
      row.breakdown.forEach((task) => {
        const section = element("div", null, "custom-task-detail");
        section.append(element("strong", `${task.task} · ${formatNum(task.share * 100, 1)}% weight`));
        section.append(element("p", task.score === null ? task.reason : `Score ${formatNum(task.score, 2)}% · contribution ${formatNum(task.contribution, 2)} percentage points · ${task.cost === null ? "unknown cost" : formatUsd(task.cost) + " / 1,000 predictions"}`));
        task.runs.forEach((record) => {
          const link = button(`${record.provider} · ${record.run.timestamp || record.path} · ${record.samples ?? "unknown"} evaluated examples`, () => openRunModal(record.run));
          link.title = `${record.runLabel} · ${record.path}`;
          section.append(link);
        });
        task.excludedRuns.forEach((record) => section.append(button(`Excluded: ${record.partial ? "partial/stopped run" : "missing metric"} · ${record.path}`, () => openRunModal(record.run))));
        breakdown.append(section);
      });
      details.append(breakdown); modelCell.append(details); tr.append(modelCell);
      const scoreCell = element("td", null, "custom-score-cell");
      scoreCell.append(element("strong", row.score === null ? "—" : `${formatNum(row.score, 2)}%`));
      if (row.score !== null) {
        const track = element("div", null, "custom-score-track");
        track.setAttribute("aria-hidden", "true");
        const fill = element("span");
        fill.style.width = `${Math.max(0, Math.min(100, row.score))}%`;
        track.append(fill); scoreCell.append(track);
      }
      const coverageCell = element("td", `${row.coveredTasks}/${result.tasks.length} tasks`);
      coverageCell.append(element("small", `${formatNum(row.coverage * 100, 1)}% weight`, "custom-cell-secondary"));
      tr.append(scoreCell, element("td", row.cost === null ? "Unknown" : formatUsd(row.cost)), coverageCell);
      body.append(tr);
    });
    table.append(body); tableWrap.append(table); results.append(tableWrap);
    if (plotted.length) renderCustomLeaderboardScatter(chart, complete, settings.metric, selectRow, seriesStyles, linkSeries);
  }
  refresh();
}

function createCustomSeriesMarker(style) {
  const svg = createSvgNode("svg", { viewBox: "0 0 24 24", class: "custom-series-marker", "aria-hidden": "true", "data-shape": style.shape, "data-color": style.color });
  appendTimeSeriesPointGlyph(svg, {
    shape: style.shape, cx: 12, cy: 12, size: 15,
    outlineColor: `color-mix(in srgb, ${style.color} 75%, var(--ink))`,
    innerDotColor: "var(--ink)", innerDotRadius: 2.5, strokeWidth: 1.6,
  });
  return svg;
}

function createCustomSeriesLabel(row, modelName = row.label) {
  const copy = document.createElement("span");
  copy.className = "custom-series-copy";
  const name = document.createElement("strong");
  name.textContent = modelName;
  const configuration = document.createElement("small");
  configuration.textContent = (row.providers || []).join(" · ");
  copy.append(name, configuration);
  return copy;
}

function customRectOverlapArea(left, right, padding = 3) {
  const width = Math.max(0, Math.min(left.x + left.width + padding, right.x + right.width + padding)
    - Math.max(left.x - padding, right.x - padding));
  const height = Math.max(0, Math.min(left.y + left.height + padding, right.y + right.height + padding)
    - Math.max(left.y - padding, right.y - padding));
  return width * height;
}

function customLabelCandidates(pointX, pointY, width, height) {
  const candidates = [];
  [8, 15, 25, 38, 56].forEach((gap) => {
    candidates.push(
      { x: pointX + gap, y: pointY - gap - height, anchor: "start" },
      { x: pointX - gap - width, y: pointY - gap - height, anchor: "end" },
      { x: pointX + gap, y: pointY + gap, anchor: "start" },
      { x: pointX - gap - width, y: pointY + gap, anchor: "end" },
      { x: pointX - width / 2, y: pointY - gap - height, anchor: "middle" },
      { x: pointX - width / 2, y: pointY + gap, anchor: "middle" },
      { x: pointX + gap, y: pointY - height / 2, anchor: "start" },
      { x: pointX - gap - width, y: pointY - height / 2, anchor: "end" }
    );
  });
  return candidates.map((candidate) => ({ ...candidate, width, height }));
}

function customLabelConnector(pointX, pointY, rect) {
  return {
    x: Math.max(rect.x, Math.min(pointX, rect.x + rect.width)),
    y: Math.max(rect.y, Math.min(pointY, rect.y + rect.height)),
  };
}

function customAxisTicks(min, max, count = 5) {
  const approximateStep = (max - min) / count;
  if (!Number.isFinite(approximateStep) || approximateStep <= 0) {
    return { values: buildNumericTicks(min, max, 2), digits: 2 };
  }
  const exponent = Math.floor(Math.log10(approximateStep));
  const magnitude = 10 ** exponent;
  const unit = [1, 2, 2.5, 5, 10].find((candidate) => candidate * magnitude >= approximateStep) || 10;
  const step = unit * magnitude;
  const first = Math.ceil(min / step - 1e-9);
  const last = Math.floor(max / step + 1e-9);
  return {
    values: Array.from({ length: Math.max(0, last - first + 1) }, (_, index) => (first + index) * step),
    digits: Math.max(0, Math.min(12, -exponent + (unit === 2.5 ? 1 : 0))),
  };
}

function renderCustomLeaderboardScatter(container, rows, metric, onSelect, seriesStyles, linkSeries) {
  const numeric = rows.filter((row) => row.cost !== null);
  if (!numeric.length) return;
  const toolbar = document.createElement("div");
  toolbar.className = "custom-chart-toolbar";
  const labelControls = document.createElement("div");
  labelControls.className = "time-series-controls";
  const toolbarLabel = document.createElement("span");
  toolbarLabel.className = "custom-chart-toolbar-label";
  toolbarLabel.textContent = "Point labels";
  const namesToggle = createTimeSeriesToggleControl("Model names", state.customLeaderboard.showModelNames, () => {
    state.customLeaderboard.showModelNames = !state.customLeaderboard.showModelNames;
    const enabled = state.customLeaderboard.showModelNames;
    namesToggle.classList.toggle("active", enabled);
    namesToggle.setAttribute("aria-checked", String(enabled));
    namesToggle.setAttribute("aria-label", `Model names: ${enabled ? "on" : "off"}`);
    namesToggle.querySelector(".time-series-toggle-status").textContent = enabled ? "On" : "Off";
    updateLabels();
    persistUiState();
  });
  const zoomButton = createTimeSeriesResetButton("Auto Zoom", () => {
    setDomain(domain === fullDomain ? autoDomain : fullDomain);
  });
  labelControls.append(toolbarLabel, namesToggle);
  const note = document.createElement("p");
  note.className = "muted custom-chart-note";
  const unknownCount = rows.length - numeric.length;
  note.textContent = `Higher score and lower cost are better · Drag to zoom${unknownCount ? ` · ${unknownCount} with unknown cost in the table` : ""}`;
  toolbar.append(labelControls, note, zoomButton);
  container.append(toolbar);
  let width, height, margin, right, bottom, plotWidth, plotHeight;
  const svg = createSvgNode("svg", { viewBox: "0 0 960 350", role: "group", "aria-label": `Weighted ${METRIC_LABELS[metric]} versus estimated USD per 1,000 predictions`, class: "custom-scatter time-series-svg" });
  const costs = numeric.map((row) => row.cost);
  const costMax = Math.max(...costs);
  const autoX = expandNumericDomain(Math.min(...costs), costMax, { clampMin: 0, fallbackPad: 0.01 });
  const { full: fullY, auto: autoY } = getScatterMetricDomains(
    numeric.map((row) => ({ metricValue: row.score })), metric
  );
  const fullDomain = { xMin: 0, xMax: costMax * 1.05 || 1, yMin: fullY.min, yMax: fullY.max };
  const autoDomain = {
    xMin: autoX.min, xMax: Math.min(fullDomain.xMax, autoX.max),
    yMin: autoY.min, yMax: autoY.max,
  };
  let domain = autoDomain;
  let labels = [];
  const grid = createSvgNode("g");
  const overlay = createSvgNode("rect", {
    class: "time-series-selection-overlay", "aria-hidden": "true",
  });
  const guides = createSvgNode("g", { class: "custom-point-guides", visibility: "hidden", "pointer-events": "none", "aria-hidden": "true" });
  const horizontalGuide = createSvgNode("line");
  const verticalGuide = createSvgNode("line");
  guides.append(horizontalGuide, verticalGuide);
  svg.append(grid, overlay, guides);
  const points = numeric.map((row) => {
    const label = `${row.label}: ${formatNum(row.score, 2)}%, ${formatUsd(row.cost)} per 1,000 predictions, rank ${row.rank}`;
    const point = createSvgNode("g", { role: "button", tabindex: "0", "aria-label": label, class: "custom-point" });
    const title = createSvgNode("title"); title.textContent = label; point.append(title);
    const style = seriesStyles.get(row.key);
    point.dataset.shape = style.shape;
    point.dataset.color = style.color;
    const marker = createSvgNode("g", { class: "custom-point-mark" });
    marker.appendChild(createSvgNode("circle", { cx: 0, cy: 0, r: 9, fill: "transparent" }));
    appendTimeSeriesPointGlyph(marker, {
      shape: style.shape, cx: 0, cy: 0, size: 12,
      outlineColor: `color-mix(in srgb, ${style.color} 75%, var(--ink))`,
      innerDotColor: "var(--ink)", innerDotRadius: 2, strokeWidth: 1.6,
    });
    linkSeries(point, row);
    const connector = createSvgNode("line", { class: "custom-point-label-connector", "aria-hidden": "true" });
    const rank = createSvgNode("text", { class: "custom-point-label" });
    point.append(connector, rank, marker);
    const entry = { point, marker, node: rank, connector, row };
    point.addEventListener("mouseenter", () => showGuides(entry));
    point.addEventListener("focus", () => showGuides(entry));
    point.addEventListener("mouseleave", () => guides.setAttribute("visibility", "hidden"));
    point.addEventListener("blur", () => guides.setAttribute("visibility", "hidden"));
    point.addEventListener("click", () => onSelect(row));
    point.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") { event.preventDefault(); onSelect(row); }
    });
    svg.append(point);
    return entry;
  });
  const selection = createSvgNode("rect", { class: "time-series-selection-box", visibility: "hidden", "aria-hidden": "true" });
  svg.append(selection);
  const viewport = document.createElement("div");
  viewport.className = "custom-chart-viewport time-series-wrap";
  viewport.append(svg);
  container.append(viewport);

  function resizeChart() {
    const nextWidth = Math.min(960, Math.max(220, Math.round(svg.clientWidth)));
    if (nextWidth === width) return;
    width = nextWidth;
    const compact = width < 480;
    height = compact ? 260 : 350;
    margin = compact ? { left: 57, right: 22, top: 18, bottom: 42 }
      : { left: 72, right: 26, top: 18, bottom: 48 };
    right = width - margin.right;
    bottom = height - margin.bottom;
    plotWidth = right - margin.left;
    plotHeight = bottom - margin.top;
    svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
    Object.entries({ x: margin.left, y: margin.top, width: plotWidth, height: plotHeight })
      .forEach(([key, value]) => overlay.setAttribute(key, value));
    setDomain(domain);
  }

  function setDomain(nextDomain) {
    domain = nextDomain;
    guides.setAttribute("visibility", "hidden");
    zoomButton.textContent = domain === fullDomain ? "Auto Zoom" : "Reset Zoom";
    const { xMin, xMax, yMin, yMax } = domain;
    const xSpan = xMax - xMin;
    const ySpan = yMax - yMin;
    const x = (cost) => margin.left + (cost - xMin) / xSpan * plotWidth;
    const y = (score) => bottom - (score - yMin) / ySpan * plotHeight;
    const text = (label, attrs) => {
      const node = createSvgNode("text", attrs);
      node.textContent = label;
      grid.append(node);
    };
    grid.replaceChildren();
    const yTicks = customAxisTicks(yMin, yMax, height < 350 ? 4 : 5);
    yTicks.values.forEach((score) => {
      grid.append(createSvgNode("line", { x1: margin.left, x2: right, y1: y(score), y2: y(score), class: "time-series-grid-line" }));
      text(`${formatNum(score, yTicks.digits)}%`, { x: margin.left - 8, y: y(score) + 3, "text-anchor": "end", class: "time-series-tick" });
    });
    const xTicks = customAxisTicks(xMin, xMax, Math.max(2, Math.min(5, Math.floor(plotWidth / 72))));
    xTicks.values.forEach((cost) => {
      grid.append(createSvgNode("line", { x1: x(cost), x2: x(cost), y1: margin.top, y2: bottom, class: "time-series-grid-line" }));
      const label = xTicks.digits <= 2 ? formatUsd(cost) : `$${formatNum(cost, xTicks.digits)}`;
      text(label, { x: x(cost), y: bottom + 17, "text-anchor": "middle", class: "time-series-tick" });
    });
    grid.append(createSvgNode("line", { x1: margin.left, x2: right, y1: bottom, y2: bottom, class: "time-series-axis" }));
    grid.append(createSvgNode("line", { x1: margin.left, x2: margin.left, y1: margin.top, y2: bottom, class: "time-series-axis" }));
    text("Estimated USD per 1,000 predictions", { x: (margin.left + right) / 2, y: height - 10, "text-anchor": "middle", class: "time-series-axis-label" });
    text(`Weighted ${METRIC_LABELS[metric]} (%)`, { transform: `translate(15 ${(margin.top + bottom) / 2}) rotate(-90)`, "text-anchor": "middle", class: "time-series-axis-label" });

    labels = points.filter(({ point, row }) => {
      const visible = row.cost >= xMin && row.cost <= xMax && row.score >= yMin && row.score <= yMax;
      point.setAttribute("display", visible ? "inline" : "none");
      return visible;
    });
    labels.forEach((entry) => {
      entry.pointX = x(entry.row.cost);
      entry.pointY = y(entry.row.score);
      entry.marker.setAttribute("transform", `translate(${entry.pointX} ${entry.pointY})`);
    });
    updateLabels();
  }

  function showGuides(entry) {
    if (!Number.isFinite(entry.pointX) || entry.point.getAttribute("display") === "none") return;
    const { pointX, pointY } = entry;
    horizontalGuide.setAttribute("x1", margin.left);
    horizontalGuide.setAttribute("x2", pointX);
    horizontalGuide.setAttribute("y1", pointY);
    horizontalGuide.setAttribute("y2", pointY);
    verticalGuide.setAttribute("x1", pointX);
    verticalGuide.setAttribute("x2", pointX);
    verticalGuide.setAttribute("y1", pointY);
    verticalGuide.setAttribute("y2", bottom);
    guides.setAttribute("visibility", "visible");
  }

  let dragStart = null;
  const plotPoint = (event) => {
    const point = new DOMPoint(event.clientX, event.clientY).matrixTransform(svg.getScreenCTM().inverse());
    return {
      x: Math.max(margin.left, Math.min(right, point.x)),
      y: Math.max(margin.top, Math.min(bottom, point.y)),
    };
  };
  const selectionBounds = (event) => {
    const end = plotPoint(event);
    return {
      x: Math.min(dragStart.x, end.x), y: Math.min(dragStart.y, end.y),
      width: Math.abs(dragStart.x - end.x), height: Math.abs(dragStart.y - end.y),
    };
  };
  overlay.addEventListener("pointerdown", (event) => {
    if (event.button !== 0 || !event.isPrimary) return;
    dragStart = plotPoint(event);
    overlay.setPointerCapture(event.pointerId);
  });
  overlay.addEventListener("pointermove", (event) => {
    if (!dragStart || !overlay.hasPointerCapture(event.pointerId)) return;
    const box = selectionBounds(event);
    Object.entries(box).forEach(([key, value]) => selection.setAttribute(key, value));
    selection.setAttribute("visibility", "visible");
  });
  overlay.addEventListener("pointerup", (event) => {
    if (!dragStart || !overlay.hasPointerCapture(event.pointerId)) return;
    const box = selectionBounds(event);
    if (box.width < 12 || box.height < 12) return;
    const xValue = (px) => domain.xMin + (px - margin.left) / plotWidth * (domain.xMax - domain.xMin);
    const yValue = (px) => domain.yMin + (bottom - px) / plotHeight * (domain.yMax - domain.yMin);
    const nextDomain = clampTimeSeriesViewport({
      xMin: xValue(box.x), xMax: xValue(box.x + box.width),
      yMin: yValue(box.y + box.height), yMax: yValue(box.y),
    }, domain, { x: (domain.xMax - domain.xMin) * 1e-9, y: 1e-9 });
    if (nextDomain) setDomain(nextDomain);
  });
  overlay.addEventListener("lostpointercapture", () => {
    dragStart = null;
    selection.setAttribute("visibility", "hidden");
  });
  svg.addEventListener("dblclick", () => setDomain(fullDomain));

  function updateLabels() {
    const plotBounds = {
      x: margin.left + 3,
      y: margin.top + 3,
      width: plotWidth - 6,
      height: plotHeight - 6,
    };
    const markerRects = labels.map((entry) => ({
      entry, x: entry.pointX - 8, y: entry.pointY - 8, width: 16, height: 16,
    }));
    const occupied = [];
    labels.forEach(({ node, row }) => {
      node.textContent = `#${row.rank}${state.customLeaderboard.showModelNames ? " " + row.label : ""}`;
      node.removeAttribute("textLength");
      node.removeAttribute("lengthAdjust");
      const measured = node.getComputedTextLength();
      const maxLabelWidth = Math.min(220, plotBounds.width * 0.42);
      if (measured > maxLabelWidth) {
        node.setAttribute("textLength", maxLabelWidth);
        node.setAttribute("lengthAdjust", "spacingAndGlyphs");
      }
    });
    // Place the highest-ranked labels first, then find the first nearby free slot.
    labels.sort((left, right) => left.row.rank - right.row.rank).forEach((entry, labelIndex) => {
      const { node, connector, pointX, pointY } = entry;
      const box = node.getBBox();
      const labelWidth = Math.max(box.width, 1);
      const labelHeight = Math.max(box.height, 12);
      const candidates = customLabelCandidates(pointX, pointY, labelWidth, labelHeight);
      let best = null;
      candidates.forEach((candidate, candidateIndex) => {
        const outside = candidate.x < plotBounds.x || candidate.y < plotBounds.y
          || candidate.x + candidate.width > plotBounds.x + plotBounds.width
          || candidate.y + candidate.height > plotBounds.y + plotBounds.height;
        const overlap = occupied.reduce((sum, rect) => sum + customRectOverlapArea(candidate, rect), 0)
          + markerRects.reduce((sum, rect) => rect.entry === entry
            ? sum : sum + customRectOverlapArea(candidate, rect, 2), 0);
        const penalty = overlap + (outside ? 1e9 : 0) + candidateIndex;
        if (!best || penalty < best.penalty) best = { ...candidate, penalty, overlap, outside };
      });
      if (best.outside) {
        best.x = Math.max(plotBounds.x, Math.min(best.x, plotBounds.x + plotBounds.width - best.width));
        best.y = Math.max(plotBounds.y, Math.min(best.y, plotBounds.y + plotBounds.height - best.height));
      }
      const baselineY = best.y + best.height * 0.82;
      const textX = best.anchor === "end" ? best.x + best.width
        : best.anchor === "middle" ? best.x + best.width / 2 : best.x;
      node.setAttribute("x", textX);
      node.setAttribute("y", baselineY);
      node.setAttribute("text-anchor", best.anchor);
      const endpoint = customLabelConnector(pointX, pointY, best);
      const connectorLength = Math.hypot(endpoint.x - pointX, endpoint.y - pointY);
      const markerOffset = connectorLength > 0 ? Math.min(7, connectorLength / 2) : 0;
      connector.setAttribute("x1", pointX + (endpoint.x - pointX) / (connectorLength || 1) * markerOffset);
      connector.setAttribute("y1", pointY + (endpoint.y - pointY) / (connectorLength || 1) * markerOffset);
      connector.setAttribute("x2", endpoint.x);
      connector.setAttribute("y2", endpoint.y);
      connector.classList.toggle("is-visible", connectorLength > 14);
      occupied.push(best);
    });
  }
  resizeChart();
  if (typeof ResizeObserver === "function") {
    customChartResizeObserver = new ResizeObserver(resizeChart);
    customChartResizeObserver.observe(viewport);
  }
}
