const STORAGE_KEY = "dhAIBench.metricsDashboard.state.v1";
const METRICS_MANIFEST_PATH = "./metrics-manifest.json";
const METRICS_CATALOGUE_FILENAME = "metrics-catalogue.json";
const METRICS_CATALOGUE_VERSION = 2;
const METRICS_DOWNLOAD_CONCURRENCY = 6;
const AGREEMENT_SUMMARY_FILENAME = "agreement_summary.json";
const AGREEMENT_CLUSTERS_FILENAME = "agreement_clusters.json";
const METRICS_SERVER_DIR = "../data/metrics";
const METRICS_SERVER_DIR_CANDIDATES = [METRICS_SERVER_DIR, "./metrics", "./data/metrics"];
const MOBILE_LAYOUT_BREAKPOINT = 1100;
const DESKTOP_SIDEBAR_EXPANDED_WIDTH = 368;
const DESKTOP_SIDEBAR_COLLAPSED_WIDTH = 72;
const ACTIVE_FILTER_LIMIT = 12;
const RUN_DOCK_MIN_WIDTH = 960;
const BEST_BY_TASK_PAGE_SIZE = 16;
const RADAR_MODEL_PAGE_SIZE = 8;
const DEFAULT_PRICE_SCATTER_COST_MODE = "per_prompt";
const DEFAULT_RADAR_AXIS = "task";
const DEFAULT_AGREEMENT_VIEW_MODE = "cross_model";
const DEFAULT_SCATTER_GROUP_BY = "model";
const VIEW_SETTINGS_VERSION = 5;
const mobileLayoutQuery =
  typeof window.matchMedia === "function"
    ? window.matchMedia(`(max-width: ${MOBILE_LAYOUT_BREAKPOINT}px)`)
    : null;
const pricingApi =
  window.DHAIBenchPricing && typeof window.DHAIBenchPricing.estimateRunCost === "function"
    ? window.DHAIBenchPricing
    : null;
const metricsAggregationApi =
  window.DHAIBenchMetricsAggregation && typeof window.DHAIBenchMetricsAggregation.buildBalancedAggregate === "function"
    ? window.DHAIBenchMetricsAggregation
    : null;
const API_PROVIDER_LABELS = {
  antigravity: "Antigravity CLI (subscription)",
  anthropic: "Anthropic",
  "claude-code": "Claude Code (subscription)",
  codex: "Codex (subscription)",
  "e-infra": "e-INFRA",
  google: "Google AI",
  huggingface: "Hugging Face",
  inception: "Inception",
  openai: "OpenAI",
  openrouter: "OpenRouter",
  requesty: "Requesty",
  ufal: "ÚFAL",
  unknown: "Unknown",
  vertex: "Vertex AI",
};

const state = {
  runs: [],
  filtered: [],
  tasks: [],
  models: [],
  modelProducers: new Map(),
  modelProducerSets: new Map(),
  modelFacetOptions: { producers: [], providers: [] },
  tags: [],
  selectedTasks: [],
  selectedModels: [],
  modelFilters: { producers: [], providers: [], openWeightsOnly: false },
  selectedTags: [],
  filterSearchQuery: "",
  taskPickerSort: "name",
  modelPickerSort: "name",
  modelPickerGroup: "producer",
  expandedModelGroups: new Set(),
  collapsedFilterSections: [],
  showAllActiveFilters: false,
  legacyModelSelection: false,
  timeRanges: [{ from: "", to: "" }],
  selectedRunPath: null,
  sortBy: "accuracy",
  leaderboardTableSortKey: null,
  leaderboardTableSortDirection: null,
  leaderboardTableColumns: null,
  leaderboardTab: "chart",
  customLeaderboard: window.DHAIBenchCustomLeaderboard.normalizeSettings(),
  customWeightsExpanded: false,
  agreementViewMode: DEFAULT_AGREEMENT_VIEW_MODE,
  agreementSortKey: "task",
  agreementSortDirection: "asc",
  leaderboardChartGroupBy: "model",
  leaderboardScatterGroupBy: DEFAULT_SCATTER_GROUP_BY,
  leaderboardChartBestByTask: false,
  leaderboardChartTaskAdjusted: true,
  leaderboardModelLayout: "auto",
  leaderboardModelFilter: "auto",
  leaderboardModelSort: "rank",
  leaderboardScatterXAxis: "price",
  agreementRepresentativePolicy: "latest",
  scatterShowCi: true,
  // null shows labels only where few points share the plot.
  timeSeriesShowLabels: null,
  scatterShowMarkers: true,
  scatterSplitTasks: false,
  scatterFullScale: false,
  scatterPinnedSeries: null,
  scatterHollowModels: new Map(),
  timeSeriesViewport: null,
  priceScatterViewport: null,
  priceScatterCostMode: DEFAULT_PRICE_SCATTER_COST_MODE,
  timeScatterMode: "date",
  speedScatterViewport: null,
  radarAxis: DEFAULT_RADAR_AXIS,
  radarScale: "contrast",
  bestByTaskVisibleCount: BEST_BY_TASK_PAGE_SIZE,
  radarVisibleSeriesCount: null, // null shows every model
  hideNoAccuracy: false,
  theme: "dark",
  sourceMode: "none",
  sourceFileCount: 0,
  sourceCatalogue: false,
  catalogueNotice: "",
  warnings: [],
  agreementSummary: null,
  agreementClusters: null,
  deferredAgreementClusters: null,
  repeatAgreementByRunStem: new Map(),
  crossAgreementByPolicyAndRunStem: {
    latest: new Map(),
    best_accuracy: new Map(),
  },
  activeDirectoryHandle: null,
  activeFiles: [],
  expandedLeaderboardGroups: new Set(),
  mobileSidebarOpen: false,
  desktopSidebarCollapsed: false,
  activeTimeRangeEditor: null,
  isLoading: false,
  loadingMessage: "",
  loadingProgressCurrent: 0,
  loadingProgressTotal: 0,
};

const els = {
  main: document.querySelector(".main"),
  dashboardSidebar: document.querySelector("#dashboardSidebar"),
  dashboardSidebarScroll: document.querySelector("#dashboardSidebarScroll"),
  sidebarCollapseBtn: document.querySelector("#sidebarCollapseBtn"),
  sidebarRail: document.querySelector("#sidebarRail"),
  activeFilterBar: document.querySelector("#activeFilterBar"),
  resetFiltersBtn: document.querySelector("#resetFiltersBtn"),
  filterSearchInput: document.querySelector("#filterSearchInput"),
  mobileSidebarToggle: document.querySelector("#mobileSidebarToggle"),
  mobileFilterSummary: document.querySelector("#mobileFilterSummary"),
  sidebarCloseBtn: document.querySelector("#sidebarCloseBtn"),
  sidebarBackdrop: document.querySelector("#sidebarBackdrop"),
  taskPickerToggle: document.querySelector("#taskPickerToggle"),
  taskPickerCount: document.querySelector("#taskPickerCount"),
  taskPickerBody: document.querySelector("#taskPickerBody"),
  taskChoices: document.querySelector("#taskChoices"),
  taskSortToggles: document.querySelectorAll('.filter-sort-toggle[aria-controls="taskChoices"]'),
  noTaskChoices: document.querySelector("#noTaskChoices"),
  clearTaskSelection: document.querySelector("#clearTaskSelection"),
  modelPickerToggle: document.querySelector("#modelPickerToggle"),
  modelPickerCount: document.querySelector("#modelPickerCount"),
  modelPickerBody: document.querySelector("#modelPickerBody"),
  modelChoices: document.querySelector("#modelChoices"),
  modelSortToggles: document.querySelectorAll('.filter-sort-toggle[aria-controls="modelChoices"]'),
  noModelChoices: document.querySelector("#noModelChoices"),
  clearModelSelection: document.querySelector("#clearModelSelection"),
  modelGroupButtons: document.querySelectorAll("[data-model-group]"),
  openWeightsOnly: document.querySelector("#openWeightsOnly"),
  activeModelFilters: document.querySelector("#activeModelFilters"),
  runPickerCount: document.querySelector("#runPickerCount"),
  runFiltersToggle: document.querySelector("#runFiltersToggle"),
  runFiltersPanel: document.querySelector("#runFiltersPanel"),
  timeRangeList: document.querySelector("#timeRangeList"),
  addTimeRangeBtn: document.querySelector("#addTimeRangeBtn"),
  sortSelect: document.querySelector("#sortSelect"),
  leaderboardMetricField: document.querySelector(".leaderboard-metric-field"),
  hideNoAccuracy: document.querySelector("#hideNoAccuracy"),
  themeToggle: document.querySelector("#themeToggle"),
  tagPickerToggle: document.querySelector("#tagPickerToggle"),
  tagPickerCount: document.querySelector("#tagPickerCount"),
  tagPickerBody: document.querySelector("#tagPickerBody"),
  tagChips: document.querySelector("#tagChips"),
  noTagChoices: document.querySelector("#noTagChoices"),
  clearTagSelection: document.querySelector("#clearTagSelection"),
  heroSummary: document.querySelector("#heroSummary"),
  sourceMessage: document.querySelector("#sourceMessage"),
  sourceMenu: document.querySelector("#sourceMenu"),
  sourceBadge: document.querySelector("#sourceBadge"),
  loadingNotice: document.querySelector("#loadingNotice"),
  loadingNoticeMessage: document.querySelector("#loadingNoticeMessage"),
  loadingProgress: document.querySelector("#loadingProgress"),
  loadingProgressLabel: document.querySelector("#loadingProgressLabel"),
  loadingProgressPercent: document.querySelector("#loadingProgressPercent"),
  loadingProgressTrack: document.querySelector("#loadingProgressTrack"),
  loadingProgressFill: document.querySelector("#loadingProgressFill"),
  btnOpenFolder: document.querySelector("#btnOpenFolder"),
  reloadBtn: document.querySelector("#reloadBtn"),
  shareUrlBtn: document.querySelector("#shareUrlBtn"),
  shareButtonLabel: document.querySelector("#shareButtonLabel"),
  sourceStatus: document.querySelector("#sourceStatus"),
  sourceWarnings: document.querySelector("#sourceWarnings"),
  catalogueNotice: document.querySelector("#catalogueNotice"),
  viewTitle: document.querySelector("#viewTitle"),
  viewFilters: document.querySelector("#viewFilters"),
  viewActions: document.querySelector("#viewActions"),
  leaderboardCard: document.querySelector(".leaderboard-card"),
  runDock: document.querySelector("#runDock"),
  leaderboardTabs: document.querySelector("#leaderboardTabs"),
  leaderboardGroupSwitch: document.querySelector("#leaderboardGroupSwitch"),
  leaderboardChartToggle: document.querySelector("#leaderboardChartToggle"),
  customLeaderboardToggle: document.querySelector("#customLeaderboardToggle"),
  customLeaderboardControls: document.querySelector("#customLeaderboardControls"),
  runTableColumns: document.querySelector("#runTableColumns"),
  leaderboardMethod: document.querySelector("#leaderboardMethod"),
  leaderboardChart: document.querySelector("#leaderboardChart"),
  runModal: document.querySelector("#runModal"),
  runModalMeta: document.querySelector("#runModalMeta"),
  runModalContent: document.querySelector("#runModalContent"),
  runModalClose: document.querySelector("#runModalClose"),
  clusterModal: document.querySelector("#clusterModal"),
  clusterModalTitle: document.querySelector("#clusterModalTitle"),
  clusterModalMeta: document.querySelector("#clusterModalMeta"),
  clusterModalContent: document.querySelector("#clusterModalContent"),
  clusterModalClose: document.querySelector("#clusterModalClose"),
  barRowTemplate: document.querySelector("#barRowTemplate"),
};

const filterSections = {
  tasks: { toggle: els.taskPickerToggle, panel: els.taskPickerBody },
  models: { toggle: els.modelPickerToggle, panel: els.modelPickerBody },
  runs: { toggle: els.runFiltersToggle, panel: els.runFiltersPanel },
  tags: { toggle: els.tagPickerToggle, panel: els.tagPickerBody },
};

const METRIC_KEYS = new Set(["accuracy", "cohen_kappa", "macro_f1", "macro_precision", "macro_recall", "calibration_ece"]);
const PERCENT_METRIC_KEYS = new Set([
  "accuracy",
  "macro_f1",
  "macro_precision",
  "macro_recall",
  "calibration_ece",
]);
const APPROX_CI_METRIC_KEYS = new Set(["accuracy", "macro_f1", "macro_precision", "macro_recall"]);
const LOWER_IS_BETTER_METRIC_KEYS = new Set(["calibration_ece", "estimated_cost_usd"]);
const RADAR_AXIS_KEYS = new Set(["task", "tag"]);
const RADAR_SCALE_KEYS = new Set(["linear", "contrast"]);
const LEADERBOARD_TAB_KEYS = new Set(["chart", "scatter", "table", "radar", "agreement", "custom"]);
const AGREEMENT_VIEW_MODE_KEYS = new Set(["same_model", "cross_model"]);
const AGREEMENT_SORT_KEYS = new Set(["task", "count", "alpha"]);
const LEADERBOARD_CHART_GROUP_BY_KEYS = new Set(["none", "model", "task"]);
const MODEL_LEADERBOARD_LAYOUT_KEYS = new Set(["auto", "table", "chart"]);
const MODEL_LEADERBOARD_FILTER_KEYS = new Set(["auto", "all", "ranked", "other", "missing"]);
const MODEL_LEADERBOARD_SORT_KEYS = new Set(["rank", "observed", "coverage"]);
const LEADERBOARD_SCATTER_X_AXIS_KEYS = new Set(["price", "time"]);
const PRICE_SCATTER_COST_MODE_KEYS = new Set(["total", "per_prompt"]);
const AGREEMENT_REPRESENTATIVE_POLICY_KEYS = new Set(["latest", "best_accuracy"]);
const LEADERBOARD_TABLE_METRICS = [
  "estimated_cost_usd",
  "accuracy",
  "cohen_kappa",
  "repeat_alpha",
  "macro_f1",
  "macro_precision",
  "macro_recall",
  "calibration_ece",
];
const DEFAULT_LEADERBOARD_TABLE_COLUMNS = ["run", "timestamp", ...LEADERBOARD_TABLE_METRICS];
const SORT_DIRECTIONS = new Set(["asc", "desc"]);
let leaderboardMetricsScrollCleanup = null;
let scatterLayoutResizeObserver = null;
let urlStateSyncEnabled = false;
let shareButtonResetTimer = null;

const METRIC_LABELS = {
  estimated_cost_usd: "Price Estimate",
  accuracy: "Accuracy",
  cohen_kappa: "Cohen's Kappa",
  repeat_alpha: "Repeat α",
  macro_f1: "Macro F1",
  macro_precision: "Macro Precision",
  macro_recall: "Macro Recall",
  calibration_ece: "Calibration ECE",
};

const LEADERBOARD_TABLE_COLUMNS = [
  { key: "run", label: "Run", type: "text", value: getLeaderboardMetricsTableRunLabel },
  { key: "task", label: "Task", type: "text", value: (run) => run.task },
  { key: "model", label: "Model", type: "text", value: getRunModelDisplayName },
  { key: "provider", label: "Provider", type: "text", value: (run) => providerLabel(run.apiProvider) },
  { key: "tags", label: "Tags", type: "text", value: (run) => run.tagsDisplay },
  { key: "timestamp", label: "Date", value: (run) => parseTimestampToMs(run.timestamp), format: (_, run) => formatDateOnly(run.timestamp) },
  { key: "timestamp_full", label: "Timestamp", value: (run) => parseTimestampToMs(run.timestamp), format: (_, run) => formatTs(run.timestamp) },
  ...LEADERBOARD_TABLE_METRICS.map((key) => ({
    key, label: METRIC_LABELS[key], type: "metric",
    value: (run) => getMetricValueForRun(run, key),
    format: (value) => formatMetric(key, value),
  })),
  { key: "predictions", label: "Predictions", value: (run) => run.predictionCount },
  { key: "evaluated_examples", label: "Evaluated Examples", value: (run) => run.totalExamples },
  { key: "requests", label: "Requests", value: (run) => run.requestsTotal },
  { key: "input_tokens", label: "Input Tokens", value: (run) => run.inputTokensTotal },
  { key: "cached_input_tokens", label: "Cached Input Tokens", value: (run) => run.cachedInputTokensTotal ?? run.cachedTokens },
  { key: "output_tokens", label: "Output Tokens", value: (run) => run.outputTokensTotal },
  { key: "thinking_tokens", label: "Thinking Tokens", value: (run) => run.thinkingTokensTotal },
  { key: "mean_request_duration", label: "Mean Request Duration", value: (run) => run.meanRequestDurationSeconds,
    format: (value) => value == null ? "N/A" : `${formatNum(value, 3)} s`, direction: "asc" },
  { key: "runtime", label: "Runtime", value: (run) => run.overallTimeSeconds,
    format: (value, run) => (run.overallTimeHuman || Number.isFinite(value)) ? formatRunRuntime(run) : "N/A" },
  { key: "run_status", label: "Run Status", type: "text", value: (run) => run.rawMetrics?.stop_reason || "No recorded stop reason" },
  { key: "file", label: "File", type: "text", value: (run) => run.fileName },
];
const LEADERBOARD_TABLE_COLUMN_BY_KEY = new Map(LEADERBOARD_TABLE_COLUMNS.map((column) => [column.key, column]));
const LEADERBOARD_TABLE_SORTABLE_KEYS = new Set(LEADERBOARD_TABLE_COLUMN_BY_KEY.keys());

const AGREEMENT_REPRESENTATIVE_POLICY_LABELS = {
  latest: "Latest",
  best_accuracy: "Best Accuracy",
};

const RADAR_AXIS_LABELS = {
  task: "Task",
  tag: "Tag",
};

const RADAR_SCALE_LABELS = {
  linear: "Linear",
  contrast: "Contrast",
};

const LEADERBOARD_CHART_GROUP_BY_LABELS = {
  model: "Model",
  task: "Task",
  none: "No group",
};

const METRIC_PHRASES = {
  accuracy: "accuracy",
  cohen_kappa: "Cohen's kappa",
  macro_f1: "macro F1",
  macro_precision: "macro precision",
  macro_recall: "macro recall",
  calibration_ece: "calibration error (ECE)",
};

// The icons are symbols in index.html, named after the tab keys.
const LEADERBOARD_TABS = {
  chart: "Leaderboard",
  table: "Runs",
  scatter: "Scatter",
  radar: "Radar",
  agreement: "Agreement",
};

// Each axis reads one value per run. Prices and durations use a compressed scale.
const SCATTER_AXES = {
  price: {
    label: "Price per task", phrase: "price", noun: "price", title: "estimated price per task in USD",
    note: "Estimated price per task in USD, compressed scale.", missing: "–", unknown: "Unknown price",
    viewportKey: "priceScatterViewport", value: (run) => getPriceScatterValueForRun(run, "total"),
    format: (value) => formatDetailedUsd(Number(value.toPrecision(4))), short: formatScatterUsd, tick: formatUsdTick,
  },
  prediction: {
    label: "Price per 1k predictions", phrase: "price per 1k predictions", noun: "price",
    title: "estimated price per 1,000 predictions in USD",
    note: "Estimated price per 1,000 predictions in USD, compressed scale.", missing: "–", unknown: "Unknown price",
    viewportKey: "priceScatterViewport", value: (run) => getPriceScatterValueForRun(run, "per_prompt"),
    format: (value) => `${formatDetailedUsd(Number(value.toPrecision(4)))} per 1,000 predictions`, short: formatScatterUsd, tick: formatUsdTick,
  },
  date: {
    label: "Date", phrase: "date", noun: "date", title: "date of the latest scored run",
    note: "Date of the latest scored run.", missing: "–", unknown: "Unknown date",
    linear: true, latest: true,
    viewportKey: "timeSeriesViewport", value: (run) => parseRunTimestampMs(run),
    format: (value) => formatTs(new Date(value).toISOString()), short: formatScatterDate,
  },
  speed: {
    label: "Seconds per request", phrase: "speed", noun: "speed", title: "mean seconds per successful request",
    note: "Mean seconds per successful request, compressed scale. Further left is faster.", missing: "–", unknown: "Unknown speed",
    viewportKey: "speedScatterViewport", value: getAverageSpeedForRun,
    format: (value) => `${formatNum(value, 3)} s/request`, short: (value) => `${formatNum(value, value < 10 ? 2 : 0)} s`,
    tick: (value) => `${formatNum(value, 4)} s`,
  },
};

const SCATTER_POINT_LABELS = { model: "Models", task: "Tasks", none: "Single runs" };

function supportsDirectoryPicker() {
  return typeof window.showDirectoryPicker === "function";
}

function isFileProtocol() {
  return window.location.protocol === "file:";
}

function isExplicitUrlOrAbsolutePath(path) {
  return /^(https?:)?\/\//i.test(path) || path.startsWith("/") || /^[A-Za-z]:\//.test(path);
}

function normalizeSlashes(path) {
  return String(path || "").replace(/\\/g, "/");
}

function trimTrailingSlash(path) {
  return normalizeSlashes(path).replace(/\/+$/, "");
}

function uniqueNonEmptyStrings(values) {
  const seen = new Set();
  const out = [];
  (values || []).forEach((value) => {
    const normalized = String(value || "").trim();
    if (!normalized || seen.has(normalized)) {
      return;
    }
    seen.add(normalized);
    out.push(normalized);
  });
  return out;
}

function createEmptyTimeRange() {
  return { from: "", to: "" };
}

function normalizeTimeRanges(ranges) {
  const source = Array.isArray(ranges) ? ranges : [];
  const normalized = [];
  let keptEmptyRange = false;

  source.forEach((range) => {
    const nextRange = {
      from: asTrimmedString(range && range.from),
      to: asTrimmedString(range && range.to),
    };
    if (nextRange.from || nextRange.to) {
      normalized.push(nextRange);
      return;
    }
    if (!keptEmptyRange) {
      normalized.push(createEmptyTimeRange());
      keptEmptyRange = true;
    }
  });

  return normalized.length ? normalized : [createEmptyTimeRange()];
}

function isTimeRangeActive(range) {
  return Boolean(asTrimmedString(range && range.from) || asTrimmedString(range && range.to));
}

function padDatePart(value) {
  return String(value).padStart(2, "0");
}

function getPreferredLocales() {
  if (typeof navigator !== "undefined") {
    if (Array.isArray(navigator.languages) && navigator.languages.length) {
      return navigator.languages;
    }
    const single = asTrimmedString(navigator.language);
    if (single) {
      return [single];
    }
  }
  return undefined;
}

function getPrimaryLocale() {
  const locales = getPreferredLocales();
  return Array.isArray(locales) && locales.length ? locales[0] : "";
}

function parseTimestampToMs(value) {
  if (typeof value === "number" && Number.isFinite(value)) {
    return value;
  }

  const raw = asTrimmedString(value);
  if (!raw) {
    return null;
  }

  const localDateTimeMatch = raw.match(/^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2})$/);
  if (localDateTimeMatch) {
    const [, year, month, day, hour, minute] = localDateTimeMatch;
    return new Date(
      Number(year),
      Number(month) - 1,
      Number(day),
      Number(hour),
      Number(minute),
      0,
      0
    ).getTime();
  }

  const direct = Date.parse(raw);
  if (Number.isFinite(direct)) {
    return direct;
  }

  const compactMatch = raw.match(/^(\d{4})-(\d{2})-(\d{2})-(\d{2})-(\d{2})$/);
  if (compactMatch) {
    const [, year, month, day, hour, minute] = compactMatch;
    return new Date(
      Number(year),
      Number(month) - 1,
      Number(day),
      Number(hour),
      Number(minute),
      0,
      0
    ).getTime();
  }

  const dateOnlyMatch = raw.match(/^(\d{4})-(\d{2})-(\d{2})$/);
  if (dateOnlyMatch) {
    const [, year, month, day] = dateOnlyMatch;
    return new Date(Number(year), Number(month) - 1, Number(day), 0, 0, 0, 0).getTime();
  }

  return null;
}

function parseLocalDateTimeInputMs(value) {
  const raw = asTrimmedString(value);
  if (!raw) {
    return null;
  }

  const match = raw.match(/^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2})$/);
  if (!match) {
    return parseTimestampToMs(raw);
  }

  const [, year, month, day, hour, minute] = match;
  return new Date(
    Number(year),
    Number(month) - 1,
    Number(day),
    Number(hour),
    Number(minute),
    0,
    0
  ).getTime();
}

function formatDateTimeLocalInput(value) {
  const ms = parseTimestampToMs(value);
  if (!Number.isFinite(ms)) {
    return "";
  }
  const dt = new Date(ms);
  return `${dt.getFullYear()}-${padDatePart(dt.getMonth() + 1)}-${padDatePart(dt.getDate())}T${padDatePart(
    dt.getHours()
  )}:${padDatePart(dt.getMinutes())}`;
}

function formatTimeRangeDisplayDate(value) {
  const ms = parseTimestampToMs(value);
  if (!Number.isFinite(ms)) {
    return "Set date";
  }
  return new Date(ms).toLocaleDateString(getPreferredLocales(), {
    day: "numeric",
    month: "short",
    year: "numeric",
  });
}

function formatTimeRangeSummary(range) {
  if (!range.to) return `from ${formatTimeRangeDisplayDate(range.from)}`;
  if (!range.from) return `until ${formatTimeRangeDisplayDate(range.to)}`;
  return `${formatTimeRangeDisplayDate(range.from)} to ${formatTimeRangeDisplayDate(range.to)}`;
}

function getActiveTimeRanges(ranges = state.timeRanges) {
  return normalizeTimeRanges(ranges)
    .map((range) => {
      const fromMs = parseLocalDateTimeInputMs(range.from);
      const toMs = parseLocalDateTimeInputMs(range.to);
      if (!Number.isFinite(fromMs) && !Number.isFinite(toMs)) {
        return null;
      }
      if (Number.isFinite(fromMs) && Number.isFinite(toMs) && fromMs > toMs) {
        return {
          fromMs: toMs,
          toMs: fromMs,
          from: range.to,
          to: range.from,
        };
      }
      return {
        fromMs: Number.isFinite(fromMs) ? fromMs : null,
        toMs: Number.isFinite(toMs) ? toMs : null,
        from: range.from,
        to: range.to,
      };
    })
    .filter(Boolean);
}

function joinPath(baseDir, name) {
  const base = trimTrailingSlash(baseDir);
  const fileName = normalizeSlashes(name).replace(/^\/+/, "");
  return base ? `${base}/${fileName}` : fileName;
}

function getLocationAwareMetricsBaseDirs() {
  const dirs = ["/data/metrics", "/metrics"];
  const pathname = normalizeSlashes(window.location.pathname || "/");
  const currentDirPath = trimTrailingSlash(pathname.replace(/\/[^/]*$/, "")) || "/";
  const segments = currentDirPath.split("/").filter(Boolean);

  for (let i = segments.length; i >= 1; i -= 1) {
    const prefix = `/${segments.slice(0, i).join("/")}`;
    dirs.push(`${prefix}/data/metrics`, `${prefix}/metrics`);
  }

  return uniqueNonEmptyStrings(dirs).map((dir) => trimTrailingSlash(dir));
}

function getFileNameFromPath(filePath) {
  const normalized = normalizeSlashes(filePath);
  const parts = normalized.split("/");
  return parts[parts.length - 1] || normalized;
}

function normalizeMetricsPath(filePath) {
  const normalized = normalizeSlashes(filePath).trim();
  if (!normalized) {
    return normalized;
  }

  // Keep explicit URLs and absolute paths unchanged.
  if (isExplicitUrlOrAbsolutePath(normalized)) {
    return normalized;
  }

  // Already points into metrics via relative traversal.
  if (normalized.includes("/data/metrics/") || /^(?:\.\.?\/)?(?:data\/)?metrics\//.test(normalized)) {
    return normalized;
  }

  // Relative bare paths from local file/folder loaders are resolved under data/metrics.
  return `${METRICS_SERVER_DIR}/${normalized.replace(/^\.?\//, "")}`;
}

function getDirectoryFromPath(filePath) {
  const normalized = normalizeSlashes(filePath);
  const idx = normalized.lastIndexOf("/");
  return idx >= 0 ? normalized.slice(0, idx) : "";
}

function replaceFileNameInPath(filePath, newFileName) {
  const dir = getDirectoryFromPath(filePath);
  if (!dir) {
    return newFileName;
  }
  return `${dir}/${newFileName}`;
}

function metricFileToRunStem(fileName) {
  return String(fileName || "")
    .replace(/__(metrics|calibration|heatmap)\.(json|png)$/i, "")
    .replace(/_(metrics|calibration|confusion_heatmap)\.(json|png)$/i, "");
}

function mapMetricsPathToSiblingDir(filePath, siblingDir) {
  const normalized = normalizeSlashes(filePath);
  if (normalized.includes("/metrics/")) {
    return normalized.replace("/metrics/", `/${siblingDir}/`);
  }
  if (normalized.startsWith("metrics/")) {
    return normalized.replace(/^metrics\//, `${siblingDir}/`);
  }
  return `../data/${siblingDir}/${getFileNameFromPath(normalized)}`;
}

function parseRunName(fileName) {
  const raw = metricFileToRunStem(fileName);

  const canonical = raw.match(
    /^(.*)__(.*?)__(.*?)__(\d{4}-\d{2}-\d{2}-\d{2}-\d{2})(?:__(.+))?$/i
  );
  if (canonical) {
    return {
      task: canonical[1],
      provider: canonical[2] || "",
      model: canonical[3] || "unknown",
      timestamp: canonical[4],
      extra: canonical[5] || "",
    };
  }

  const legacy = raw.match(
    /^(.*)_out_(.+)_(\d{4}-\d{2}-\d{2}-\d{2}-\d{2})(?:__(.+))?$/i
  );
  if (legacy) {
    const task = legacy[1];
    const tail = legacy[2];
    const tokens = tail.split("_").filter(Boolean);
    const knownProviders = new Set([
      "openai",
      "anthropic",
      "cohere",
      "google",
      "huggingface",
      "einfra",
      "requesty",
      "vertex",
    ]);

    if (tokens.length === 1) {
      return {
        task,
        provider: "",
        model: tokens[0],
        timestamp: legacy[3],
        extra: legacy[4] || "",
      };
    }

    const firstToken = (tokens[0] || "").toLowerCase();
    if (knownProviders.has(firstToken)) {
      return {
        task,
        provider: tokens[0],
        model: tokens.slice(1).join("_") || "unknown",
        timestamp: legacy[3],
        extra: legacy[4] || "",
      };
    }

    return {
      task,
      provider: "",
      model: tail || "unknown",
      timestamp: legacy[3],
      extra: legacy[4] || "",
    };
  }

  return {
    task: raw,
    provider: "",
    model: "unknown",
    timestamp: null,
    extra: "",
  };
}

function toPct(value) {
  if (typeof value !== "number" || Number.isNaN(value)) {
    return null;
  }
  return value <= 1 ? value * 100 : value;
}

function safeNum(value) {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function computeCohenKappaFromMarginals(rowTotals, colTotals, correct, total) {
  if (!(total > 0)) {
    return 0;
  }
  const accuracy = correct / total;
  let expectedNumerator = 0;
  const count = Math.min(Array.isArray(rowTotals) ? rowTotals.length : 0, Array.isArray(colTotals) ? colTotals.length : 0);
  for (let index = 0; index < count; index += 1) {
    expectedNumerator += rowTotals[index] * colTotals[index];
  }
  const expectedAgreement = expectedNumerator / (total * total);
  if (Math.abs(1 - expectedAgreement) <= 1e-12) {
    return Math.abs(accuracy - 1) <= 1e-12 ? 1 : 0;
  }
  return (accuracy - expectedAgreement) / (1 - expectedAgreement);
}

function deriveCohenKappaFromPayload(payload) {
  if (!payload || typeof payload !== "object" || !Array.isArray(payload.labels) || !payload.labels.length) {
    return null;
  }
  const labelCount = payload.labels.length;
  const rowTotals = new Array(labelCount).fill(0);
  const colTotals = new Array(labelCount).fill(0);
  let correct = 0;
  let total = 0;

  if (Array.isArray(payload.confusion_matrix_sparse) && payload.confusion_matrix_sparse.length) {
    for (const triplet of payload.confusion_matrix_sparse) {
      if (!Array.isArray(triplet) || triplet.length !== 3) {
        return null;
      }
      const [trueIndex, predIndex, count] = triplet;
      if (
        !Number.isInteger(trueIndex) ||
        !Number.isInteger(predIndex) ||
        !Number.isInteger(count) ||
        trueIndex < 0 ||
        predIndex < 0 ||
        trueIndex >= labelCount ||
        predIndex >= labelCount ||
        count < 0
      ) {
        return null;
      }
      rowTotals[trueIndex] += count;
      colTotals[predIndex] += count;
      total += count;
      if (trueIndex === predIndex) {
        correct += count;
      }
    }
    return computeCohenKappaFromMarginals(rowTotals, colTotals, correct, total);
  }

  const confusion = payload.confusion_matrix;
  if (!confusion || typeof confusion !== "object") {
    return null;
  }
  const labelToIndex = new Map(payload.labels.map((label, index) => [label, index]));
  for (const [trueLabel, row] of Object.entries(confusion)) {
    const trueIndex = labelToIndex.get(trueLabel);
    if (trueIndex == null || !row || typeof row !== "object") {
      continue;
    }
    for (const [predLabel, rawCount] of Object.entries(row)) {
      const predIndex = labelToIndex.get(predLabel);
      if (predIndex == null || !Number.isInteger(rawCount) || rawCount < 0) {
        continue;
      }
      rowTotals[trueIndex] += rawCount;
      colTotals[predIndex] += rawCount;
      total += rawCount;
      if (trueIndex === predIndex) {
        correct += rawCount;
      }
    }
  }
  if (!(total > 0)) {
    return null;
  }
  return computeCohenKappaFromMarginals(rowTotals, colTotals, correct, total);
}

function isLowerBetterMetric(metricKey) {
  return LOWER_IS_BETTER_METRIC_KEYS.has(metricKey);
}

function supportsApproximateCi(metricKey) {
  return APPROX_CI_METRIC_KEYS.has(metricKey);
}

function compareMetricNumbers(valueA, valueB, metricKey) {
  const aValid = typeof valueA === "number" && Number.isFinite(valueA);
  const bValid = typeof valueB === "number" && Number.isFinite(valueB);
  if (!aValid && !bValid) {
    return 0;
  }
  if (!aValid) {
    return 1;
  }
  if (!bValid) {
    return -1;
  }
  if (valueA === valueB) {
    return 0;
  }
  return isLowerBetterMetric(metricKey) ? valueA - valueB : valueB - valueA;
}

function getPreferredMetricValue(values, metricKey) {
  const numeric = (values || []).filter((value) => typeof value === "number" && Number.isFinite(value));
  if (!numeric.length) {
    return null;
  }
  return isLowerBetterMetric(metricKey) ? Math.min(...numeric) : Math.max(...numeric);
}

function asTrimmedString(value) {
  return typeof value === "string" ? value.trim() : "";
}

function parseSemicolonTags(value) {
  if (Array.isArray(value)) {
    return value
      .map((tag) => asTrimmedString(tag))
      .filter(Boolean);
  }
  if (typeof value !== "string") {
    return [];
  }
  return value
    .split(";")
    .map((tag) => tag.trim())
    .filter(Boolean);
}

function parseRunTimestampMs(run) {
  const ts = parseTimestampToMs(run && run.timestamp);
  return Number.isFinite(ts) ? ts : -Infinity;
}

function getDefaultSortDirectionForMetric(metricKey) {
  if (metricKey === "timestamp") {
    return "desc";
  }
  return isLowerBetterMetric(metricKey) ? "asc" : "desc";
}

function getLeaderboardMetricsTableRunLabel(run) {
  if (state.selectedTasks.length === 1) {
    return getRunModelDisplayName(run);
  }
  return `${run.task} / ${getRunModelDisplayName(run)}`;
}

function hasSingleModelSelection() {
  return state.selectedModels.length === 1 && !state.modelFilters.producers.length;
}

function getSelectionAwareScatterModelLabel(run) {
  if (!run) {
    return "";
  }
  if (!hasSingleModelSelection()) {
    return getRunModelDisplayName(run);
  }
  return getRunEffortSuffix(run);
}

function getSelectionAwareScatterRunLabel(run) {
  if (!run) {
    return "";
  }
  const parts = [];
  if (state.selectedTasks.length !== 1) {
    const taskLabel = asTrimmedString(run.task);
    if (taskLabel) {
      parts.push(taskLabel);
    }
  }
  const modelLabel = getSelectionAwareScatterModelLabel(run);
  if (modelLabel) {
    parts.push(modelLabel);
  }
  return parts.join(" | ");
}

function normalizeLeaderboardTableColumns(selection) {
  if (!Array.isArray(selection)) return [...DEFAULT_LEADERBOARD_TABLE_COLUMNS];
  const selected = new Set(selection);
  const keys = LEADERBOARD_TABLE_COLUMNS.filter((column) => selected.has(column.key)).map((column) => column.key);
  return keys.length ? keys : [...DEFAULT_LEADERBOARD_TABLE_COLUMNS];
}

function getDefaultTableSortDirection(key) {
  const column = LEADERBOARD_TABLE_COLUMN_BY_KEY.get(key);
  return column.direction || (column.type === "text" ? "asc" : getDefaultSortDirectionForMetric(key));
}

function resolveLeaderboardMetricsTableSortSpec() {
  const visible = normalizeLeaderboardTableColumns(state.leaderboardTableColumns);
  const isExplicitSort =
    visible.includes(state.leaderboardTableSortKey) &&
    SORT_DIRECTIONS.has(state.leaderboardTableSortDirection);
  if (isExplicitSort) {
    return {
      key: state.leaderboardTableSortKey,
      direction: state.leaderboardTableSortDirection,
    };
  }
  const key = visible.includes("accuracy") ? "accuracy" : visible[0];
  return {
    key,
    direction: getDefaultTableSortDirection(key),
  };
}

function compareLeaderboardMetricsTableRows(runA, runB, sortSpec) {
  const key = sortSpec?.key || "accuracy";
  const direction = sortSpec && sortSpec.direction === "asc" ? "asc" : "desc";
  const column = LEADERBOARD_TABLE_COLUMN_BY_KEY.get(key);
  const valueA = column.value(runA);
  const valueB = column.value(runB);
  const valid = column.type === "text" ? (value) => Boolean(asTrimmedString(value)) : Number.isFinite;
  const aValid = valid(valueA);
  const bValid = valid(valueB);
  // Unknown values stay at the end in both sort directions.
  if (aValid !== bValid) return aValid ? -1 : 1;
  if (aValid) {
    const diff = column.type === "text" ? valueA.localeCompare(valueB) : valueA - valueB;
    if (diff) return direction === "desc" ? -diff : diff;
  }
  const tsA = parseRunTimestampMs(runA);
  const tsB = parseRunTimestampMs(runB);
  if (tsA !== tsB) return tsB > tsA ? 1 : -1;
  return runA.fileName.localeCompare(runB.fileName);
}

function setLeaderboardMetricsTableSort(nextKey) {
  if (!normalizeLeaderboardTableColumns(state.leaderboardTableColumns).includes(nextKey)) {
    return;
  }
  const current = resolveLeaderboardMetricsTableSortSpec();
  if (current.key === nextKey) {
    state.leaderboardTableSortKey = nextKey;
    state.leaderboardTableSortDirection = current.direction === "asc" ? "desc" : "asc";
  } else {
    state.leaderboardTableSortKey = nextKey;
    state.leaderboardTableSortDirection = getDefaultTableSortDirection(nextKey);
  }
  persistUiState();
  renderLeaderboard(state.filtered);
  els.leaderboardChart.querySelector(`[data-sort-key="${nextKey}"]`)?.focus({ preventScroll: true });
}

function setLeaderboardTableColumns(selection, focusSelector) {
  state.leaderboardTableColumns = normalizeLeaderboardTableColumns(selection);
  if (!state.leaderboardTableColumns.includes(state.leaderboardTableSortKey)) {
    state.leaderboardTableSortKey = null;
    state.leaderboardTableSortDirection = null;
  }
  persistUiState();
  renderLeaderboard(state.filtered);
  els.runTableColumns.querySelector(focusSelector)?.focus({ preventScroll: true });
}

function renderRunTableColumnPicker(container, open = false) {
  const selected = new Set(normalizeLeaderboardTableColumns(state.leaderboardTableColumns));
  const options = document.createElement("details");
  options.className = "dashboard-popover run-table-column-picker";
  options.open = open;
  const summary = document.createElement("summary");
  summary.className = "compact-control";
  summary.textContent = `Columns (${selected.size})`;
  const body = document.createElement("div");
  body.className = "dashboard-popover-body run-table-column-menu";
  const choices = document.createElement("div");
  choices.className = "run-table-column-choices";
  choices.setAttribute("role", "group");
  choices.setAttribute("aria-label", "Visible run table columns");
  LEADERBOARD_TABLE_COLUMNS.forEach((column) => {
    const label = document.createElement("label");
    label.className = "run-table-column-choice checkbox";
    const input = document.createElement("input");
    input.type = "checkbox";
    input.value = column.key;
    input.checked = selected.has(column.key);
    input.disabled = input.checked && selected.size === 1;
    const text = document.createElement("span");
    text.textContent = column.label;
    label.append(input, text);
    input.addEventListener("change", () => {
      if (input.checked) selected.add(column.key);
      else selected.delete(column.key);
      setLeaderboardTableColumns([...selected], `input[value="${column.key}"]`);
    });
    choices.appendChild(label);
  });
  const reset = document.createElement("button");
  reset.type = "button";
  reset.className = "btn run-table-columns-reset";
  reset.textContent = "Reset columns";
  reset.addEventListener("click", () => setLeaderboardTableColumns(DEFAULT_LEADERBOARD_TABLE_COLUMNS, ".run-table-columns-reset"));
  body.append(choices, reset);
  options.append(summary, body);
  container.appendChild(options);
}

function getConfiguredControl(run, key) {
  const configured =
    run && run.controlSummary && typeof run.controlSummary === "object"
      ? run.controlSummary.configured
      : null;
  if (!configured || typeof configured !== "object") {
    return "";
  }
  return asTrimmedString(configured[key]);
}

function getRunEffortSuffix(run) {
  const thinkingLevel = getConfiguredControl(run, "thinking_level");
  const reasoningEffort =
    getConfiguredControl(run, "reasoning_effort") || getConfiguredControl(run, "effort");
  const parts = [];
  if (thinkingLevel) {
    parts.push(`thinking:${thinkingLevel}`);
  }
  if (reasoningEffort) {
    parts.push(`effort:${reasoningEffort}`);
  }
  return parts.length ? `[${parts.join(", ")}]` : "";
}

function normalizeDashboardTaskName(task) {
  const name = asTrimmedString(task);
  return name === "like-inter" ? "*like* discourse/pragm" : name;
}

function normalizeDashboardModelName(model) {
  const name = asTrimmedString(model);
  if (["claude-haiku-5.5", "anthropic/claude-haiku-5.5", "anthropic/claude-haiku-5-5"].includes(name)) {
    return "claude-haiku-5-5";
  }
  if (name === "gpt-oss-120b:free" || name === "openai/gpt-oss-120b:free") {
    return "gpt-oss-120b";
  }
  return name;
}

function getRunModelDisplayName(run) {
  const suffix = getRunEffortSuffix(run);
  return suffix ? `${run.model} ${suffix}` : run.model;
}

function getSharedRunEffortSuffix(runs) {
  const suffixes = runs.map((run) => getRunEffortSuffix(run));
  if (!suffixes.length) {
    return "";
  }
  const first = suffixes[0];
  if (!first) {
    return "";
  }
  return suffixes.every((suffix) => suffix === first) ? first : "";
}

function normalizeRun(filePath, payload) {
  const normalizedFilePath = normalizeMetricsPath(filePath);
  const fileName = getFileNameFromPath(normalizedFilePath);
  const runStem = metricFileToRunStem(fileName);
  const nameParts = parseRunName(fileName);
  const modelDetails = payload.model_details || {};
  const runConfig = payload.run_config && typeof payload.run_config === "object" ? payload.run_config : {};
  const usage = payload.usage_metadata_summary || {};
  const tokenTotals = payload.token_usage_totals || {};
  const controls = payload.request_control_summary || {};
  const calibrationMetrics =
    payload.calibration_metrics && typeof payload.calibration_metrics === "object"
      ? payload.calibration_metrics
      : {};
  const ts = payload.first_prompt_timestamp || nameParts.timestamp;
  const taskNameFromMetrics = asTrimmedString(runConfig.task_name) || asTrimmedString(payload.task_name);
  const providerFromMetrics =
    asTrimmedString(modelDetails.provider) || asTrimmedString(payload.provider) || asTrimmedString(runConfig.provider);
  const modelFromMetrics =
    asTrimmedString(payload.model) ||
    asTrimmedString(modelDetails.model_requested) ||
    asTrimmedString(modelDetails.model_for_requests) ||
    asTrimmedString(payload.model_requested);
  const taskDescription =
    asTrimmedString(runConfig.task_description) || asTrimmedString(payload.task_description);
  const tags = parseSemicolonTags(runConfig.tags).length
    ? parseSemicolonTags(runConfig.tags)
    : parseSemicolonTags(payload.tags);

  const accuracy = toPct(safeNum(payload.accuracy));
  const cohenKappa = safeNum(payload.cohen_kappa) ?? deriveCohenKappaFromPayload(payload);
  const macroPrecision = toPct(safeNum(payload.macro_precision));
  const macroRecall = toPct(safeNum(payload.macro_recall));
  const macroF1 = toPct(safeNum(payload.macro_f1));
  const calibrationEce = toPct(safeNum(calibrationMetrics.ece));
  const calibrationMce = toPct(safeNum(calibrationMetrics.mce));
  const calibrationBrierScore = safeNum(calibrationMetrics.brier_score);
  const normalizedRun = {
    filePath: normalizedFilePath,
    fileName,
    runStem,
    fileModelSlug: nameParts.model || "",
    task: normalizeDashboardTaskName(taskNameFromMetrics || nameParts.task),
    taskDescription,
    tags,
    tagsDisplay: tags.join("; "),
    provider: providerFromMetrics || nameParts.provider || "",
    model: asTrimmedString(modelFromMetrics || nameParts.model),
    timestamp: ts,
    accuracy,
    cohenKappa,
    macroPrecision,
    macroRecall,
    macroF1,
    calibrationEce,
    calibrationMce,
    calibrationBrierScore,
    calibrationSampleCount: safeNum(calibrationMetrics.sample_count),
    calibrationAvailable: calibrationMetrics.available === true && calibrationEce !== null,
    totalExamples:
      safeNum(payload.total_examples) ??
      safeNum(payload.evaluated_example_count) ??
      safeNum(payload.prediction_count),
    predictionCount: safeNum(payload.prediction_count),
    requestsTotal:
      safeNum(controls.attempts_total) ??
      safeNum(usage.attempts_total),
    attemptsWithUsage: safeNum(usage.attempts_with_usage_metadata),
    cachedTokens:
      safeNum(usage.cached_tokens_total_estimate) ??
      safeNum(usage.cache_read_tokens_total),
    inputTokensTotal: safeNum(tokenTotals.input_tokens_total),
    cachedInputTokensTotal:
      safeNum(tokenTotals.cached_input_tokens_total) ??
      safeNum(usage.cached_tokens_total_estimate) ??
      safeNum(usage.cache_read_tokens_total),
    outputTokensTotal: safeNum(tokenTotals.output_tokens_total),
    thinkingTokensTotal: safeNum(tokenTotals.thinking_tokens_total),
    nonCachedInputTokensTotal: safeNum(tokenTotals.non_cached_input_tokens_total),
    meanRequestDurationSeconds: safeNum(payload.mean_request_duration_seconds),
    meanRequestDurationSource: asTrimmedString(payload.mean_request_duration_source),
    requestDurationEstimateThreadsAssumed: payload.request_duration_estimate_threads_assumed === true,
    overallTimeSeconds: safeNum(payload.overall_time_seconds),
    overallTimeHuman: payload.overall_time_human || null,
    firstPromptTimestamp: payload.first_prompt_timestamp || null,
    lastPromptTimestamp: payload.last_prompt_timestamp || null,
    serviceTier: asTrimmedString(runConfig.service_tier) || "standard",
    truthLabelCount: safeNum(payload.truth_label_count),
    labelMetricsAvailable:
      payload.label_metrics_available !== false &&
      (
        safeNum(payload.accuracy) !== null ||
        safeNum(payload.cohen_kappa) !== null ||
        safeNum(payload.macro_precision) !== null ||
        safeNum(payload.macro_recall) !== null ||
        safeNum(payload.macro_f1) !== null
      ),
    labelMetricsReason: payload.label_metrics_reason || null,
    modelDetails,
    runConfig,
    usageSummary: usage,
    tokenUsageTotals: tokenTotals,
    controlSummary: controls,
    rawMetrics: payload,
  };

  const { producer, openWeights } = window.DHAIBenchModelMetadata.describeModel(normalizedRun);
  normalizedRun.modelProducer = producer;
  normalizedRun.openWeights = openWeights;
  const providerKey = asTrimmedString(pricingApi?.normalizeProviderKey?.(normalizedRun.provider));
  normalizedRun.apiProvider = providerKey || normalizedRun.provider.toLowerCase() || "unknown";
  const pricing = pricingApi ? pricingApi.estimateRunCost(window.MODEL_PRICING_CATALOG, normalizedRun) : null;
  normalizedRun.pricing = pricing;
  normalizedRun.estimatedCostUsd = pricing && safeNum(pricing.estimatedCostUsd) !== null ? pricing.estimatedCostUsd : null;
  normalizedRun.pricingStatus = pricing ? pricing.statusLabel : "catalog unavailable";
  // Resolve prices using the original API identifier before grouping model variants.
  normalizedRun.model = normalizeDashboardModelName(normalizedRun.model);

  return normalizedRun;
}

function parseMetricText(filePath, rawText, warnings) {
  let payload;
  try {
    payload = JSON.parse(rawText);
  } catch (error) {
    warnings.push({
      file: filePath,
      message: `Invalid JSON (${error.message})`,
    });
    return null;
  }

  if (!payload || typeof payload !== "object" || Array.isArray(payload)) {
    warnings.push({
      file: filePath,
      message: "Unexpected JSON structure (expected object).",
    });
    return null;
  }

  return normalizeRun(filePath, payload);
}

function normalizeAgreementRepresentative(rawRepresentative) {
  if (!rawRepresentative || typeof rawRepresentative !== "object") {
    return null;
  }
  return {
    provider: asTrimmedString(rawRepresentative.provider),
    model: normalizeDashboardModelName(rawRepresentative.model),
    runStem: asTrimmedString(rawRepresentative.run_stem),
    metricsFile: asTrimmedString(rawRepresentative.metrics_file),
    timestamp: asTrimmedString(rawRepresentative.timestamp),
    accuracy: safeNum(rawRepresentative.accuracy),
    cohenKappa: safeNum(rawRepresentative.cohen_kappa),
  };
}

function normalizeAgreementGroupEntry(rawEntry, policy = "") {
  if (!rawEntry || typeof rawEntry !== "object") {
    return null;
  }

  const runStems = uniqueNonEmptyStrings(rawEntry.run_stems || rawEntry.representative_run_stems || []);
  const representatives = Array.isArray(rawEntry.representatives)
    ? rawEntry.representatives.map(normalizeAgreementRepresentative).filter(Boolean)
    : [];

  return {
    groupId: asTrimmedString(rawEntry.group_id),
    policy: asTrimmedString(rawEntry.representative_policy) || policy,
    taskNameDisplay: normalizeDashboardTaskName(rawEntry.task_name_display),
    taskFingerprint: asTrimmedString(rawEntry.task_fingerprint),
    normalizedTagKey: asTrimmedString(rawEntry.normalized_tag_key),
    taskNamesSeen: uniqueNonEmptyStrings((rawEntry.task_names_seen || []).map(normalizeDashboardTaskName)),
    tagsDisplay: asTrimmedString(rawEntry.tags_display),
    provider: asTrimmedString(rawEntry.provider),
    model: normalizeDashboardModelName(rawEntry.model),
    runCount: safeNum(rawEntry.run_count),
    modelCount: safeNum(rawEntry.model_count),
    alphaNominal: safeNum(rawEntry.alpha_nominal),
    pairableItemCount: safeNum(rawEntry.pairable_item_count),
    ratedItemCount: safeNum(rawEntry.rated_item_count),
    fullySharedItemCount: safeNum(rawEntry.fully_shared_item_count),
    categoryCount: safeNum(rawEntry.category_count),
    runStems,
    representatives,
  };
}

function normalizeAgreementSummary(payload) {
  if (!payload || typeof payload !== "object" || Array.isArray(payload)) {
    return null;
  }

  const repeatGroups = Array.isArray(payload.repeat_groups)
    ? payload.repeat_groups.map((entry) => normalizeAgreementGroupEntry(entry)).filter(Boolean)
    : [];
  const crossModelRaw = payload.cross_model && typeof payload.cross_model === "object" ? payload.cross_model : {};
  const crossModel = {};
  AGREEMENT_REPRESENTATIVE_POLICY_KEYS.forEach((policy) => {
    crossModel[policy] = Array.isArray(crossModelRaw[policy])
      ? crossModelRaw[policy].map((entry) => normalizeAgreementGroupEntry(entry, policy)).filter(Boolean)
      : [];
  });

  return {
    generatedAt: asTrimmedString(payload.generated_at),
    runCount: safeNum(payload.run_count),
    repeatGroups,
    crossModel,
  };
}

function normalizeAgreementClusterPair(rawPair) {
  if (!rawPair || typeof rawPair !== "object") {
    return null;
  }
  const left = safeNum(rawPair.a);
  const right = safeNum(rawPair.b);
  if (!Number.isInteger(left) || !Number.isInteger(right) || left < 0 || right < 0 || left === right) {
    return null;
  }
  return {
    a: left,
    b: right,
    distance: safeNum(rawPair.distance),
    overlapCount: safeNum(rawPair.overlap_count),
    agreementCount: safeNum(rawPair.agreement_count),
    disagreementCount: safeNum(rawPair.disagreement_count),
  };
}

function normalizeAgreementClusterLinkageStep(rawStep) {
  if (!Array.isArray(rawStep) || rawStep.length < 4) {
    return null;
  }
  const left = safeNum(rawStep[0]);
  const right = safeNum(rawStep[1]);
  const distance = safeNum(rawStep[2]);
  const count = safeNum(rawStep[3]);
  if (
    !Number.isInteger(left) ||
    !Number.isInteger(right) ||
    !Number.isFinite(distance) ||
    !Number.isInteger(count)
  ) {
    return null;
  }
  return [left, right, distance, count];
}

function normalizeAgreementClusterEntry(rawEntry, policy = "", scope = "") {
  if (!rawEntry || typeof rawEntry !== "object") {
    return null;
  }

  const representatives = Array.isArray(rawEntry.representatives)
    ? rawEntry.representatives.map(normalizeAgreementRepresentative).filter(Boolean)
    : [];
  const pairwise = Array.isArray(rawEntry.pairwise)
    ? rawEntry.pairwise.map(normalizeAgreementClusterPair).filter(Boolean)
    : [];
  const linkage = Array.isArray(rawEntry.linkage)
    ? rawEntry.linkage.map(normalizeAgreementClusterLinkageStep).filter(Boolean)
    : [];

  return {
    groupId: asTrimmedString(rawEntry.group_id),
    clusterScope: asTrimmedString(rawEntry.cluster_scope) || scope,
    policy: asTrimmedString(rawEntry.representative_policy) || policy,
    taskNameDisplay: normalizeDashboardTaskName(rawEntry.task_name_display),
    taskFingerprint: asTrimmedString(rawEntry.task_fingerprint),
    normalizedTagKey: asTrimmedString(rawEntry.normalized_tag_key),
    taskNamesSeen: uniqueNonEmptyStrings((rawEntry.task_names_seen || []).map(normalizeDashboardTaskName)),
    tagsDisplay: asTrimmedString(rawEntry.tags_display),
    provider: asTrimmedString(rawEntry.provider),
    model: normalizeDashboardModelName(rawEntry.model),
    runCount: safeNum(rawEntry.run_count),
    modelCount: safeNum(rawEntry.model_count),
    distanceMetric: asTrimmedString(rawEntry.distance_metric),
    linkageMethod: asTrimmedString(rawEntry.linkage_method),
    comparablePairCount: safeNum(rawEntry.comparable_pair_count),
    linkageComplete: Boolean(rawEntry.linkage_complete),
    representatives,
    pairwise,
    linkage,
  };
}

function normalizeAgreementClusters(payload) {
  if (!payload || typeof payload !== "object" || Array.isArray(payload)) {
    return null;
  }

  const repeatGroups = Array.isArray(payload.repeat_groups)
    ? payload.repeat_groups.map((entry) => normalizeAgreementClusterEntry(entry, "", "repeat")).filter(Boolean)
    : [];
  const crossModelRaw = payload.cross_model && typeof payload.cross_model === "object" ? payload.cross_model : {};
  const crossModel = {};
  AGREEMENT_REPRESENTATIVE_POLICY_KEYS.forEach((policy) => {
    crossModel[policy] = Array.isArray(crossModelRaw[policy])
      ? crossModelRaw[policy].map((entry) => normalizeAgreementClusterEntry(entry, policy, "cross_model")).filter(Boolean)
      : [];
  });

  return {
    generatedAt: asTrimmedString(payload.generated_at),
    runCount: safeNum(payload.run_count),
    repeatGroups,
    crossModel,
    allRuns: Array.isArray(payload.all_runs)
      ? payload.all_runs.map((entry) => normalizeAgreementClusterEntry(entry, "", "all_runs")).filter(Boolean)
      : null,
  };
}

function parseAgreementSummaryText(filePath, rawText, warnings) {
  let payload;
  try {
    payload = JSON.parse(rawText);
  } catch (error) {
    warnings.push({
      file: filePath,
      message: `Agreement summary is invalid JSON (${error.message}).`,
    });
    return null;
  }

  const normalized = normalizeAgreementSummary(payload);
  if (!normalized) {
    warnings.push({
      file: filePath,
      message: "Agreement summary has an unexpected JSON structure.",
    });
    return null;
  }
  return normalized;
}

function parseAgreementClustersText(filePath, rawText, warnings) {
  let payload;
  try {
    payload = JSON.parse(rawText);
  } catch (error) {
    warnings.push({
      file: filePath,
      message: `Agreement clusters are invalid JSON (${error.message}).`,
    });
    return null;
  }

  const normalized = normalizeAgreementClusters(payload);
  if (!normalized) {
    warnings.push({
      file: filePath,
      message: "Agreement clusters have an unexpected JSON structure.",
    });
    return null;
  }
  return normalized;
}

function dedupeRuns(runs) {
  const byFile = new Map();
  runs.forEach((run) => {
    byFile.set(run.filePath, run);
  });
  return Array.from(byFile.values());
}

function rebuildAgreementLookups(summary) {
  const repeatAgreementByRunStem = new Map();
  const crossAgreementByPolicyAndRunStem = {
    latest: new Map(),
    best_accuracy: new Map(),
  };

  if (summary && Array.isArray(summary.repeatGroups)) {
    summary.repeatGroups.forEach((entry) => {
      (entry.runStems || []).forEach((runStem) => {
        repeatAgreementByRunStem.set(runStem, entry);
      });
    });
  }

  if (summary && summary.crossModel && typeof summary.crossModel === "object") {
    AGREEMENT_REPRESENTATIVE_POLICY_KEYS.forEach((policy) => {
      const bucket = crossAgreementByPolicyAndRunStem[policy];
      (summary.crossModel[policy] || []).forEach((entry) => {
        (entry.representatives || []).forEach((representative) => {
          if (representative && representative.runStem) {
            bucket.set(representative.runStem, entry);
          }
        });
      });
    });
  }

  state.repeatAgreementByRunStem = repeatAgreementByRunStem;
  state.crossAgreementByPolicyAndRunStem = crossAgreementByPolicyAndRunStem;
}

function getRepeatAgreementForRun(run) {
  if (!run || !run.runStem || !(state.repeatAgreementByRunStem instanceof Map)) {
    return null;
  }
  const entry = state.repeatAgreementByRunStem.get(run.runStem) || null;
  return entry && isGeneralComparisonAgreement(entry) ? entry : null;
}

function isTemperatureOverrideRun(run) {
  if (metricsAggregationApi && typeof metricsAggregationApi.temperatureOverride === "function") {
    return metricsAggregationApi.temperatureOverride(run).overridden;
  }
  return (run.runConfig?.temperature ?? run.rawMetrics?.run_config?.temperature
    ?? run.controlSummary?.configured?.temperature ?? run.rawMetrics?.temperature) != null;
}

function hasSelectedTemperatureTag() {
  return state.selectedTags.some((tag) => /^temp_/i.test(tag));
}

function isGeneralComparisonAgreement(entry) {
  const stems = new Set([...(entry.runStems || []), ...(entry.representatives || []).map((rep) => rep.runStem)]);
  const baselineStems = new Set(state.runs.filter((run) => hasSelectedTemperatureTag() || !isTemperatureOverrideRun(run)).map((run) => run.runStem));
  return stems.size > 0 && [...stems].every((stem) => baselineStems.has(stem));
}

function getCrossModelAgreementForRun(run, policy = state.agreementRepresentativePolicy) {
  if (!run || !run.runStem || !AGREEMENT_REPRESENTATIVE_POLICY_KEYS.has(policy)) {
    return null;
  }
  const bucket = state.crossAgreementByPolicyAndRunStem
    ? state.crossAgreementByPolicyAndRunStem[policy]
    : null;
  if (!(bucket instanceof Map)) {
    return null;
  }
  const entry = bucket.get(run.runStem) || null;
  return entry && isGeneralComparisonAgreement(entry) ? entry : null;
}

function parseManifestBaseDirs(manifest) {
  if (!manifest || typeof manifest !== "object") {
    return [];
  }

  const fromArray = Array.isArray(manifest.metrics_base_dirs) ? manifest.metrics_base_dirs : [];
  const fromSingle = typeof manifest.metrics_base_dir === "string" ? [manifest.metrics_base_dir] : [];
  const fromLegacy = typeof manifest.metrics_base_url === "string" ? [manifest.metrics_base_url] : [];

  return uniqueNonEmptyStrings([...fromArray, ...fromSingle, ...fromLegacy]).map((dir) =>
    trimTrailingSlash(dir)
  );
}

function buildServerMetricPathCandidates(rawPath, manifestBaseDirs = []) {
  const normalized = normalizeSlashes(rawPath).trim();
  if (!normalized) {
    return [];
  }

  if (isExplicitUrlOrAbsolutePath(normalized)) {
    return [normalized];
  }

  const fileName = getFileNameFromPath(normalized);
  const baseDirs = uniqueNonEmptyStrings([...manifestBaseDirs, ...METRICS_SERVER_DIR_CANDIDATES]).map((dir) =>
    trimTrailingSlash(dir)
  );

  const directCandidates = [normalized];
  if (normalized.startsWith("./")) {
    directCandidates.push(normalized.replace(/^\.\/+/, ""));
  } else if (!normalized.startsWith("../")) {
    directCandidates.push(`./${normalized}`);
  }

  const byFileName = fileName ? baseDirs.map((dir) => joinPath(dir, fileName)) : [];
  if (fileName) {
    byFileName.push(fileName, `./${fileName}`);
  }

  return uniqueNonEmptyStrings([...directCandidates, ...byFileName]);
}

function getDirectoryListingCandidates() {
  return uniqueNonEmptyStrings([
    ...METRICS_SERVER_DIR_CANDIDATES,
    ...getLocationAwareMetricsBaseDirs(),
  ]).map((dir) => trimTrailingSlash(dir));
}

async function discoverMetricFilesFromDirectoryListings(candidateDirs = getDirectoryListingCandidates()) {
  const listingDirs = uniqueNonEmptyStrings(candidateDirs).map((dir) => trimTrailingSlash(dir));
  const listingErrors = [];
  const visited = new Set();

  for (const dir of listingDirs) {
    try {
      const listingUrl = new URL(`${dir}/`, window.location.href).href;
      if (visited.has(listingUrl)) continue;
      visited.add(listingUrl);
      const dirRes = await fetch(`${dir}/`, { cache: "no-cache" });
      if (!dirRes.ok) {
        listingErrors.push(`${dir}/ -> HTTP ${dirRes.status}`);
        continue;
      }

      const html = await dirRes.text();
      const links = [...html.matchAll(/\bhref\s*=\s*(?:"([^"]+)"|'([^']+)')/gi)];
      const paths = uniqueNonEmptyStrings(links.map((link) => {
        try {
          const href = decodeURIComponent((link[1] || link[2]).replace(/&amp;/g, "&"));
          return isExplicitUrlOrAbsolutePath(href) ? href : joinPath(dir, href.replace(/^\.\/+/, ""));
        } catch (_) {
          return "";
        }
      }));
      const files = paths.filter((path) => /_metrics\.json$/i.test(path)).sort();
      const catalogueFiles = paths.filter((path) => {
        const name = getFileNameFromPath(path).toLowerCase();
        return name === METRICS_CATALOGUE_FILENAME || name === `${METRICS_CATALOGUE_FILENAME}.gz`;
      });

      if (files.length || catalogueFiles.length) {
        return {
          files,
          catalogueFiles,
          directory: dir,
          source: "directory-listing",
          manifestBaseDirs: [dir],
        };
      }

      listingErrors.push(`${dir}/ -> no *_metrics.json links`);
    } catch (error) {
      listingErrors.push(`${dir}/ -> ${error.message}`);
    }
  }

  const detailText = listingErrors.length
    ? ` Tried: ${listingErrors.slice(0, 3).join(" | ")}${listingErrors.length > 3 ? ` | ...and ${listingErrors.length - 3} more` : ""}`
    : "";
  throw new Error(`Unable to load metrics manifest or discover metrics directory listings.${detailText}`);
}

async function discoverMetricFilesFromServer() {
  try {
    const manifestRes = await fetch(METRICS_MANIFEST_PATH, { cache: "no-cache" });
    if (manifestRes.ok) {
      const manifest = await manifestRes.json();
      if (Array.isArray(manifest.metrics_files) && manifest.metrics_files.length) {
        return {
          files: manifest.metrics_files,
          source: "manifest",
          manifestBaseDirs: parseManifestBaseDirs(manifest),
          cataloguePath: asTrimmedString(manifest.metrics_catalogue),
        };
      }
    }
  } catch (_) {
    // Fallback below.
  }

  return discoverMetricFilesFromDirectoryListings();
}

async function loadRunsFromServerFileList(files, manifestBaseDirs, warnings, onProgress = null) {
  const total = Array.isArray(files) ? files.length : 0;
  const runs = new Array(total);
  const fileWarnings = new Array(total);
  if (typeof onProgress === "function" && total > 0) {
    onProgress(0, total);
  }

  let nextIndex = 0;
  let processed = 0;
  async function worker() {
    while (nextIndex < total) {
      const index = nextIndex++;
      fileWarnings[index] = [];
      runs[index] = await loadRunFromServerCandidates(files[index], manifestBaseDirs, fileWarnings[index]);
      processed += 1;
      if (typeof onProgress === "function") {
        onProgress(processed, total);
      }
    }
  }
  await Promise.all(Array.from({ length: Math.min(METRICS_DOWNLOAD_CONCURRENCY, total) }, worker));
  fileWarnings.forEach((items) => warnings.push(...items));
  return runs.filter(Boolean);
}

async function loadRunFromServerCandidates(rawPath, manifestBaseDirs, warnings) {
  const candidates = buildServerMetricPathCandidates(rawPath, manifestBaseDirs);
  if (!candidates.length) {
    warnings.push({
      file: String(rawPath || ""),
      message: "Empty metrics path entry.",
    });
    return null;
  }

  const candidateErrors = [];
  for (const candidatePath of candidates) {
    try {
      const res = await fetch(candidatePath, { cache: "no-cache" });
      if (!res.ok) {
        candidateErrors.push(`${candidatePath}: HTTP ${res.status}`);
        continue;
      }

      const text = await res.text();
      const parseWarnings = [];
      const run = parseMetricText(candidatePath, text, parseWarnings);
      if (run) {
        return run;
      }

      parseWarnings.forEach((warning) => {
        candidateErrors.push(`${candidatePath}: ${warning.message}`);
      });
    } catch (error) {
      candidateErrors.push(`${candidatePath}: ${error.message}`);
    }
  }

  const details = candidateErrors.slice(0, 2).join(" | ");
  const overflow =
    candidateErrors.length > 2 ? ` | ...and ${candidateErrors.length - 2} more attempts` : "";
  warnings.push({
    file: String(rawPath),
    message: details ? `Failed all path candidates. ${details}${overflow}` : "Failed all path candidates.",
  });
  return null;
}

async function loadAgreementSummaryFromServer(manifestBaseDirs = [], warnings = []) {
  const candidatePaths = uniqueNonEmptyStrings([
    ...manifestBaseDirs.map((dir) => joinPath(trimTrailingSlash(dir), AGREEMENT_SUMMARY_FILENAME)),
    ...METRICS_SERVER_DIR_CANDIDATES.map((dir) => joinPath(trimTrailingSlash(dir), AGREEMENT_SUMMARY_FILENAME)),
  ]);

  for (const candidatePath of candidatePaths) {
    try {
      const response = await fetch(candidatePath, { cache: "no-cache" });
      if (!response.ok) {
        if (response.status !== 404) {
          warnings.push({
            file: candidatePath,
            message: `Agreement summary fetch failed (HTTP ${response.status}).`,
          });
        }
        continue;
      }
      const text = await response.text();
      const summary = parseAgreementSummaryText(candidatePath, text, warnings);
      if (summary) {
        return summary;
      }
    } catch (error) {
      warnings.push({
        file: candidatePath,
        message: `Agreement summary fetch failed (${error.message}).`,
      });
    }
  }
  return null;
}

async function loadAgreementClustersFromServer(manifestBaseDirs = [], warnings = []) {
  const candidatePaths = uniqueNonEmptyStrings([
    ...manifestBaseDirs.map((dir) => joinPath(trimTrailingSlash(dir), AGREEMENT_CLUSTERS_FILENAME)),
    ...METRICS_SERVER_DIR_CANDIDATES.map((dir) => joinPath(trimTrailingSlash(dir), AGREEMENT_CLUSTERS_FILENAME)),
  ]);

  for (const candidatePath of candidatePaths) {
    try {
      const response = await fetch(candidatePath, { cache: "no-cache" });
      if (!response.ok) {
        if (response.status !== 404) {
          warnings.push({
            file: candidatePath,
            message: `Agreement clusters fetch failed (HTTP ${response.status}).`,
          });
        }
        continue;
      }
      const text = await response.text();
      const clusters = parseAgreementClustersText(candidatePath, text, warnings);
      if (clusters) {
        return clusters;
      }
    } catch (error) {
      warnings.push({
        file: candidatePath,
        message: `Agreement clusters fetch failed (${error.message}).`,
      });
    }
  }
  return null;
}

function getManifestListingDirectories(discovery) {
  const fileDirs = uniqueNonEmptyStrings(discovery.files.map(getDirectoryFromPath));
  const resolvedDirs = new Set(fileDirs.map((dir) => {
    try {
      return new URL(`${dir}/`, window.location.href).href;
    } catch (_) {
      return dir;
    }
  }));
  // A generated catalogue describes one metrics directory. Preserve the
  // explicit manifest for installations that combine separate directories.
  if (resolvedDirs.size > 1) return [];
  return fileDirs.length ? fileDirs : uniqueNonEmptyStrings([
    ...discovery.manifestBaseDirs, ...getDirectoryListingCandidates(),
  ]);
}

async function readCatalogueResponse(response, path) {
  if (!path.toLowerCase().endsWith(".gz")) return response.json();

  const bytes = new Uint8Array(await response.arrayBuffer());
  // Servers may deliver a gzip file as binary data or transparently decode
  // it through Content-Encoding. Handle both forms.
  if (bytes[0] !== 0x1f || bytes[1] !== 0x8b) {
    return JSON.parse(new TextDecoder().decode(bytes));
  }
  if (typeof DecompressionStream !== "function") {
    throw new Error("Gzip catalogue decompression is unavailable in this browser.");
  }
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
  return new Response(stream).json();
}

function normalizeVerifiedCatalogue(payload, files) {
  if (!payload || payload.version !== METRICS_CATALOGUE_VERSION || !Array.isArray(payload.runs)) {
    throw new Error("Unsupported metrics catalogue format.");
  }
  const actualFiles = new Map(files.map((path) => [getFileNameFromPath(path), path]));
  const catalogue = new Map();
  for (const entry of payload.runs) {
    if (!entry || typeof entry.file !== "string" || !entry.metrics ||
        typeof entry.metrics !== "object" || Array.isArray(entry.metrics) || catalogue.has(entry.file)) {
      throw new Error("Invalid or duplicate metrics catalogue entry.");
    }
    catalogue.set(entry.file, entry.metrics);
  }
  const missing = [...actualFiles.keys()].filter((name) => !catalogue.has(name));
  const extra = [...catalogue.keys()].filter((name) => !actualFiles.has(name));
  if (missing.length || extra.length || actualFiles.size !== files.length) {
    const example = missing[0] || extra[0];
    throw new Error(
      `Compact catalogue is out of date (${missing.length} missing, ${extra.length} unexpected; ${files.length} current metric files).` +
      (example ? ` Example: ${example}.` : "")
    );
  }
  if (payload.file_count !== files.length) {
    throw new Error("Compact catalogue contains an incomplete metrics snapshot.");
  }
  return files.map((path) => {
    const run = normalizeRun(path, catalogue.get(getFileNameFromPath(path)));
    run.catalogueOnly = true;
    run.metricsSourcePath = path;
    return run;
  });
}

async function loadServerCatalogue(listing, cataloguePath, onProgress) {
  if (!listing.catalogueFiles.length && !cataloguePath) {
    return { runs: null, found: false, error: "Compact catalogue unavailable." };
  }
  const plainPath = joinPath(listing.directory, METRICS_CATALOGUE_FILENAME);
  const candidates = uniqueNonEmptyStrings([
    ...listing.catalogueFiles.filter((path) => path.toLowerCase().endsWith(".gz")),
    ...listing.catalogueFiles.filter((path) => !path.toLowerCase().endsWith(".gz")),
    `${plainPath}.gz`,
    plainPath,
  ]);
  const errors = [];
  for (const path of candidates) {
    try {
      const response = await fetch(path, { cache: "no-cache" });
      if (!response.ok) {
        if (response.status !== 404) errors.push(`HTTP ${response.status} for ${getFileNameFromPath(path)}.`);
        continue;
      }
      const payload = await readCatalogueResponse(response, path);
      const runs = normalizeVerifiedCatalogue(payload, listing.files);
      onProgress?.(runs.length, listing.files.length);
      return { runs, found: true, error: "" };
    } catch (error) {
      errors.unshift(error.message);
    }
  }
  return { runs: null, found: true, error: errors[0] || "Compact catalogue unavailable." };
}

async function loadFromServer(onProgress = null, onStatus = null) {
  onStatus?.("Checking published metrics and compact catalogue...");
  const discovery = await discoverMetricFilesFromServer();
  let listing = discovery.source === "directory-listing" ? discovery : null;
  if (!listing && discovery.source === "manifest") {
    const directories = getManifestListingDirectories(discovery);
    if (directories.length) {
      try {
        listing = await discoverMetricFilesFromDirectoryListings(directories);
      } catch (_) {
        // A manifest-only server can still load its individual metrics.
      }
    }
  }

  let files = discovery.files;
  let manifestBaseDirs = discovery.manifestBaseDirs || [];
  const warnings = [];
  const agreementDirs = uniqueNonEmptyStrings([...(listing?.manifestBaseDirs || []), ...manifestBaseDirs]);
  const summaryPromise = loadAgreementSummaryFromServer(agreementDirs, warnings);
  const loadClusters = () => loadAgreementClustersFromServer(agreementDirs, warnings);
  const clustersPromise = state.leaderboardTab === "agreement" ? loadClusters() : null;
  let runs = null;
  let sourceCatalogue = false;
  let catalogueNotice = "";
  if (listing) {
    const catalogue = await loadServerCatalogue(listing, discovery.cataloguePath, onProgress);
    if (catalogue.runs) {
      runs = catalogue.runs;
      sourceCatalogue = true;
    } else {
      catalogueNotice = `${catalogue.error} Using individual metrics files.`;
      if (catalogue.found || discovery.cataloguePath) {
        warnings.push({ file: METRICS_CATALOGUE_FILENAME, message: catalogueNotice });
      }
    }
    if (sourceCatalogue || catalogue.found || discovery.cataloguePath || discovery.source === "directory-listing") {
      files = listing.files;
      manifestBaseDirs = listing.manifestBaseDirs;
    }
  } else {
    catalogueNotice = "Could not verify the compact catalogue against a metrics directory listing. Using individual metrics files.";
    if (discovery.cataloguePath) {
      warnings.push({ file: METRICS_CATALOGUE_FILENAME, message: catalogueNotice });
    }
  }

  if (catalogueNotice) onStatus?.(catalogueNotice);
  if (!runs) runs = await loadRunsFromServerFileList(files, manifestBaseDirs, warnings, onProgress);
  if (!runs.length && discovery.source === "manifest") {
    if (!listing) {
      try {
        listing = await discoverMetricFilesFromDirectoryListings(
          uniqueNonEmptyStrings([...manifestBaseDirs, ...getDirectoryListingCandidates()])
        );
      } catch (_) {
        // Keep the original file-loading warnings.
      }
    }
    if (listing && files !== listing.files) {
      runs = await loadRunsFromServerFileList(listing.files, listing.manifestBaseDirs, warnings, onProgress);
      files = listing.files;
      if (runs.length) {
        warnings.push({
          file: METRICS_MANIFEST_PATH,
          message: "Manifest paths failed; loaded metrics via directory listing fallback.",
        });
      }
    }
  }

  return {
    mode: "server",
    fileCount: files.length,
    runs: dedupeRuns(runs),
    sourceCatalogue,
    catalogueNotice,
    agreementSummary: await summaryPromise,
    agreementClusters: clustersPromise ? await clustersPromise : null,
    deferredAgreementClusters: clustersPromise ? null : { load: loadClusters, promise: null },
    warnings,
  };
}

async function collectMetricFilesFromDirectoryHandle(dirHandle, prefix = "") {
  const files = [];
  let agreementSummaryFile = null;
  let agreementClustersFile = null;
  for await (const [name, entry] of dirHandle.entries()) {
    if (entry.kind === "file" && name.toLowerCase().endsWith("_metrics.json")) {
      files.push({
        path: `${prefix}${name}`,
        handle: entry,
      });
      continue;
    }
    if (
      entry.kind === "file" &&
      name.toLowerCase() === AGREEMENT_SUMMARY_FILENAME &&
      agreementSummaryFile === null
    ) {
      agreementSummaryFile = {
        path: `${prefix}${name}`,
        handle: entry,
      };
      continue;
    }
    if (
      entry.kind === "file" &&
      name.toLowerCase() === AGREEMENT_CLUSTERS_FILENAME &&
      agreementClustersFile === null
    ) {
      agreementClustersFile = {
        path: `${prefix}${name}`,
        handle: entry,
      };
      continue;
    }
    if (entry.kind === "directory") {
      const nested = await collectMetricFilesFromDirectoryHandle(entry, `${prefix}${name}/`);
      files.push(...nested.metricFiles);
      if (!agreementSummaryFile && nested.agreementSummaryFile) {
        agreementSummaryFile = nested.agreementSummaryFile;
      }
      if (!agreementClustersFile && nested.agreementClustersFile) {
        agreementClustersFile = nested.agreementClustersFile;
      }
    }
  }
  return { metricFiles: files, agreementSummaryFile, agreementClustersFile };
}

async function loadAgreementSummaryFromDirectoryHandle(summaryFileEntry, warnings) {
  if (!summaryFileEntry || !summaryFileEntry.handle) {
    return null;
  }
  try {
    const fileObj = await summaryFileEntry.handle.getFile();
    const text = await fileObj.text();
    return parseAgreementSummaryText(summaryFileEntry.path, text, warnings);
  } catch (error) {
    warnings.push({
      file: summaryFileEntry.path,
      message: `Cannot read agreement summary (${error.message}).`,
    });
    return null;
  }
}

async function loadAgreementClustersFromDirectoryHandle(clustersFileEntry, warnings) {
  if (!clustersFileEntry || !clustersFileEntry.handle) {
    return null;
  }
  try {
    const fileObj = await clustersFileEntry.handle.getFile();
    const text = await fileObj.text();
    return parseAgreementClustersText(clustersFileEntry.path, text, warnings);
  } catch (error) {
    warnings.push({
      file: clustersFileEntry.path,
      message: `Cannot read agreement clusters (${error.message}).`,
    });
    return null;
  }
}

async function loadFromDirectoryHandle(dirHandle, onProgress = null) {
  const { metricFiles, agreementSummaryFile, agreementClustersFile } = await collectMetricFilesFromDirectoryHandle(dirHandle);
  if (!metricFiles.length) {
    throw new Error("No *_metrics.json files found in selected folder.");
  }

  const warnings = [];
  const agreementSummary = await loadAgreementSummaryFromDirectoryHandle(agreementSummaryFile, warnings);
  const agreementClusters = await loadAgreementClustersFromDirectoryHandle(agreementClustersFile, warnings);
  const runs = [];
  const total = metricFiles.length;
  if (typeof onProgress === "function") {
    onProgress(0, total);
  }
  let processed = 0;

  for (const item of metricFiles) {
    try {
      const fileObj = await item.handle.getFile();
      const text = await fileObj.text();
      const run = parseMetricText(item.path, text, warnings);
      if (run) {
        runs.push(run);
      }
    } catch (error) {
      warnings.push({
        file: item.path,
        message: `Cannot read file (${error.message}).`,
      });
    } finally {
      processed += 1;
      if (typeof onProgress === "function") {
        onProgress(processed, total);
      }
    }
  }

  return {
    mode: "folder",
    fileCount: metricFiles.length,
    runs: dedupeRuns(runs),
    agreementSummary,
    agreementClusters,
    warnings,
  };
}

async function loadFromFiles(fileList, onProgress = null) {
  const files = Array.from(fileList || []).filter((file) =>
    String(file.name || "").toLowerCase().endsWith("_metrics.json")
  );
  const agreementFile =
    Array.from(fileList || []).find(
      (file) => String(file.name || "").toLowerCase() === AGREEMENT_SUMMARY_FILENAME
    ) || null;
  const agreementClustersFile =
    Array.from(fileList || []).find(
      (file) => String(file.name || "").toLowerCase() === AGREEMENT_CLUSTERS_FILENAME
    ) || null;

  if (!files.length) {
    throw new Error("No *_metrics.json files selected.");
  }

  const warnings = [];
  let agreementSummary = null;
  let agreementClusters = null;
  if (agreementFile) {
    try {
      agreementSummary = parseAgreementSummaryText(
        agreementFile.name,
        await agreementFile.text(),
        warnings
      );
    } catch (error) {
      warnings.push({
        file: agreementFile.name,
        message: `Cannot read agreement summary (${error.message}).`,
      });
    }
  }
  if (agreementClustersFile) {
    try {
      agreementClusters = parseAgreementClustersText(
        agreementClustersFile.name,
        await agreementClustersFile.text(),
        warnings
      );
    } catch (error) {
      warnings.push({
        file: agreementClustersFile.name,
        message: `Cannot read agreement clusters (${error.message}).`,
      });
    }
  }
  const runs = [];
  const total = files.length;
  if (typeof onProgress === "function") {
    onProgress(0, total);
  }
  let processed = 0;

  for (const file of files) {
    try {
      const text = await file.text();
      const filePath = file.webkitRelativePath || file.name;
      const run = parseMetricText(filePath, text, warnings);
      if (run) {
        runs.push(run);
      }
    } catch (error) {
      warnings.push({
        file: file.name,
        message: `Cannot read file (${error.message}).`,
      });
    } finally {
      processed += 1;
      if (typeof onProgress === "function") {
        onProgress(processed, total);
      }
    }
  }

  return {
    mode: "files",
    fileCount: files.length,
    runs: dedupeRuns(runs),
    agreementSummary,
    agreementClusters,
    warnings,
  };
}

function warningSummary(warnings, maxItems = 3) {
  if (!warnings.length) {
    return "";
  }
  const items = warnings.slice(0, maxItems).map((warning) => `${warning.file}: ${warning.message}`);
  if (warnings.length > maxItems) {
    items.push(`...and ${warnings.length - maxItems} more`);
  }
  return items.join(" | ");
}

function updateSourceStatus() {
  const catalogueStatus = state.sourceMode === "server"
    ? ` | Source: ${state.sourceCatalogue ? "compact catalogue" : "individual metrics"}`
    : "";
  els.sourceStatus.textContent = `Mode: ${state.sourceMode} | Files: ${state.sourceFileCount} | Warnings: ${state.warnings.length}${catalogueStatus}`;

  const fileLabel = `${formatNum(state.sourceFileCount, 0)} ${state.sourceFileCount === 1 ? "file" : "files"}`;
  els.sourceBadge.textContent = state.sourceMode === "none" ? "Choose source" : fileLabel;
  if (state.warnings.length) {
    els.sourceBadge.append(` · ${state.warnings.length} ${state.warnings.length === 1 ? "warning" : "warnings"}`);
  }
  els.sourceBadge.classList.toggle("has-warnings", state.warnings.length > 0);

  const summary = warningSummary(state.warnings);
  els.sourceWarnings.textContent = summary ? `Warnings: ${summary}` : "";
  if (els.catalogueNotice) {
    els.catalogueNotice.textContent = state.catalogueNotice;
    els.catalogueNotice.hidden = !state.catalogueNotice;
  }
}

function persistUiState() {
  const payload = {
    viewSettingsVersion: VIEW_SETTINGS_VERSION,
    selectedTasks: state.selectedTasks,
    selectedModels: state.selectedModels,
    modelFilters: state.modelFilters,
    selectedTags: state.selectedTags,
    filterSearchQuery: state.filterSearchQuery,
    taskPickerSort: state.taskPickerSort,
    modelPickerSort: state.modelPickerSort,
    modelPickerGroup: state.modelPickerGroup,
    collapsedFilterSections: state.collapsedFilterSections,
    timeRanges: normalizeTimeRanges(state.timeRanges),
    desktopSidebarCollapsed: state.desktopSidebarCollapsed,
    sortBy: state.sortBy,
    leaderboardTableSortKey: state.leaderboardTableSortKey,
    leaderboardTableSortDirection: state.leaderboardTableSortDirection,
    leaderboardTableColumns: state.leaderboardTableColumns,
    leaderboardTab: state.leaderboardTab,
    customLeaderboard: state.customLeaderboard,
    agreementViewMode: state.agreementViewMode,
    agreementSortKey: state.agreementSortKey,
    agreementSortDirection: state.agreementSortDirection,
    leaderboardChartGroupBy: state.leaderboardChartGroupBy,
    leaderboardScatterGroupBy: state.leaderboardScatterGroupBy,
    leaderboardChartBestByTask: state.leaderboardChartBestByTask,
    leaderboardChartTaskAdjusted: state.leaderboardChartTaskAdjusted,
    leaderboardModelLayout: state.leaderboardModelLayout,
    leaderboardModelFilter: state.leaderboardModelFilter,
    leaderboardModelSort: state.leaderboardModelSort,
    leaderboardScatterXAxis: state.leaderboardScatterXAxis,
    agreementRepresentativePolicy: state.agreementRepresentativePolicy,
    scatterShowCi: state.scatterShowCi,
    timeSeriesShowLabels: state.timeSeriesShowLabels,
    scatterShowMarkers: state.scatterShowMarkers,
    scatterSplitTasks: state.scatterSplitTasks,
    scatterFullScale: state.scatterFullScale,
    timeSeriesViewport: state.timeSeriesViewport,
    priceScatterViewport: state.priceScatterViewport,
    priceScatterCostMode: state.priceScatterCostMode,
    timeScatterMode: state.timeScatterMode,
    speedScatterViewport: state.speedScatterViewport,
    radarAxis: state.radarAxis,
    radarScale: state.radarScale,
    hideNoAccuracy: state.hideNoAccuracy,
    theme: state.theme,
  };
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(payload));
  } catch (_) {
    // Ignore storage failures.
  }
  updateUrlFromState();
}

function restoreUiState() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) {
      return;
    }
    const payload = JSON.parse(raw);
    if (payload && typeof payload === "object") {
      const currentViewDefaults = payload.viewSettingsVersion >= 2;
      state.customLeaderboard = window.DHAIBenchCustomLeaderboard.normalizeSettings(payload.customLeaderboard);
      if (Array.isArray(payload.selectedTasks)) {
        state.selectedTasks = uniqueNonEmptyStrings(payload.selectedTasks);
      } else if (typeof payload.selectedTask === "string" && payload.selectedTask !== "ALL") {
        state.selectedTasks = [payload.selectedTask];
      }
      if (Array.isArray(payload.selectedModels)) {
        state.selectedModels = uniqueNonEmptyStrings(payload.selectedModels);
      } else if (typeof payload.selectedModel === "string" && payload.selectedModel !== "ALL") {
        state.selectedModels = [payload.selectedModel];
      }
      state.modelFilters = normalizeModelFilters(payload.modelFilters);
      state.legacyModelSelection = !(payload.viewSettingsVersion >= 4);
      if (Array.isArray(payload.selectedTags)) {
        state.selectedTags = uniqueNonEmptyStrings(payload.selectedTags);
      }
      if (typeof payload.filterSearchQuery === "string") {
        state.filterSearchQuery = asTrimmedString(payload.filterSearchQuery);
      }
      state.taskPickerSort = normalizePickerSort(payload.taskPickerSort, payload.sortTasksByRunCount);
      state.modelPickerSort = normalizePickerSort(payload.modelPickerSort, payload.sortModelsByRunCount);
      if (["producer", "provider", "none"].includes(payload.modelPickerGroup)) {
        state.modelPickerGroup = payload.modelPickerGroup;
      }
      if (Array.isArray(payload.collapsedFilterSections)) {
        state.collapsedFilterSections = payload.collapsedFilterSections.filter((key) => Object.hasOwn(filterSections, key));
      }
      if (Array.isArray(payload.timeRanges)) {
        state.timeRanges = normalizeTimeRanges(payload.timeRanges);
      }
      if (typeof payload.desktopSidebarCollapsed === "boolean") {
        state.desktopSidebarCollapsed = payload.desktopSidebarCollapsed;
      }
      if (typeof payload.sortBy === "string" && METRIC_KEYS.has(payload.sortBy)) {
        state.sortBy = payload.sortBy;
      }
      if (
        typeof payload.leaderboardTableSortKey === "string" &&
        LEADERBOARD_TABLE_SORTABLE_KEYS.has(payload.leaderboardTableSortKey)
      ) {
        state.leaderboardTableSortKey = payload.leaderboardTableSortKey;
      }
      if (
        typeof payload.leaderboardTableSortDirection === "string" &&
        SORT_DIRECTIONS.has(payload.leaderboardTableSortDirection)
      ) {
        state.leaderboardTableSortDirection = payload.leaderboardTableSortDirection;
      }
      if (Array.isArray(payload.leaderboardTableColumns)) {
        state.leaderboardTableColumns = normalizeLeaderboardTableColumns(payload.leaderboardTableColumns);
      }
      if (typeof payload.leaderboardTab === "string") {
        if (LEADERBOARD_TAB_KEYS.has(payload.leaderboardTab)) {
          state.leaderboardTab = payload.leaderboardTab;
        } else if (payload.leaderboardTab === "price_scatter") {
          state.leaderboardTab = "scatter";
          state.leaderboardScatterXAxis = "price";
        } else if (payload.leaderboardTab === "time_series") {
          state.leaderboardTab = "scatter";
          state.leaderboardScatterXAxis = "time";
        } else if (payload.leaderboardTab === "best_by_task") {
          state.leaderboardTab = "chart";
          state.leaderboardChartBestByTask = true;
        }
      }
      if (
        typeof payload.agreementViewMode === "string" &&
        AGREEMENT_VIEW_MODE_KEYS.has(payload.agreementViewMode) &&
        (currentViewDefaults || payload.agreementViewMode !== "same_model")
      ) {
        state.agreementViewMode = payload.agreementViewMode;
      }
      if (AGREEMENT_SORT_KEYS.has(payload.agreementSortKey) && SORT_DIRECTIONS.has(payload.agreementSortDirection)) {
        state.agreementSortKey = payload.agreementSortKey;
        state.agreementSortDirection = payload.agreementSortDirection;
      }
      if (
        typeof payload.leaderboardChartGroupBy === "string" &&
        LEADERBOARD_CHART_GROUP_BY_KEYS.has(payload.leaderboardChartGroupBy)
      ) {
        state.leaderboardChartGroupBy = payload.leaderboardChartGroupBy;
      }
      // Older saved settings used individual runs as the scatterplot default.
      if (
        typeof payload.leaderboardScatterGroupBy === "string" &&
        LEADERBOARD_CHART_GROUP_BY_KEYS.has(payload.leaderboardScatterGroupBy) &&
        (payload.viewSettingsVersion >= 3 || payload.leaderboardScatterGroupBy !== "none")
      ) {
        state.leaderboardScatterGroupBy = payload.leaderboardScatterGroupBy;
      }
      if (typeof payload.leaderboardChartBestByTask === "boolean") {
        state.leaderboardChartBestByTask = payload.leaderboardChartBestByTask;
      }
      if (typeof payload.leaderboardChartTaskAdjusted === "boolean") {
        state.leaderboardChartTaskAdjusted = payload.leaderboardChartTaskAdjusted;
      }
      if (MODEL_LEADERBOARD_LAYOUT_KEYS.has(payload.leaderboardModelLayout)) {
        state.leaderboardModelLayout = payload.leaderboardModelLayout;
      }
      // "All" was the automatic default before version 4.
      if (MODEL_LEADERBOARD_FILTER_KEYS.has(payload.leaderboardModelFilter) &&
        (payload.viewSettingsVersion >= 4 || payload.leaderboardModelFilter !== "all")) {
        state.leaderboardModelFilter = payload.leaderboardModelFilter;
      }
      if (MODEL_LEADERBOARD_SORT_KEYS.has(payload.leaderboardModelSort)) {
        state.leaderboardModelSort = payload.leaderboardModelSort;
      }
      if (
        typeof payload.leaderboardScatterXAxis === "string" &&
        LEADERBOARD_SCATTER_X_AXIS_KEYS.has(payload.leaderboardScatterXAxis)
      ) {
        state.leaderboardScatterXAxis = payload.leaderboardScatterXAxis;
      }
      if (
        typeof payload.agreementRepresentativePolicy === "string" &&
        AGREEMENT_REPRESENTATIVE_POLICY_KEYS.has(payload.agreementRepresentativePolicy)
      ) {
        state.agreementRepresentativePolicy = payload.agreementRepresentativePolicy;
      }
      if (typeof payload.scatterShowCi === "boolean") {
        state.scatterShowCi = payload.scatterShowCi;
      }
      if (payload.timeSeriesShowLabels === true || (payload.viewSettingsVersion >= 4 && payload.timeSeriesShowLabels === false)) {
        state.timeSeriesShowLabels = payload.timeSeriesShowLabels;
      }
      ["scatterShowMarkers", "scatterSplitTasks", "scatterFullScale"].forEach((key) => {
        if (typeof payload[key] === "boolean") state[key] = payload[key];
      });
      if (payload.timeSeriesViewport && typeof payload.timeSeriesViewport === "object") {
        state.timeSeriesViewport = payload.timeSeriesViewport;
      }
      if (["date", "per_prediction"].includes(payload.timeScatterMode)) {
        state.timeScatterMode = payload.timeScatterMode;
      }
      state.speedScatterViewport = normalizeTimeSeriesViewport(payload.speedScatterViewport);
      // Before version 5 the price per task was saved as the default, not chosen.
      if (PRICE_SCATTER_COST_MODE_KEYS.has(payload.priceScatterCostMode)
        && (payload.viewSettingsVersion >= 5 || payload.priceScatterCostMode !== "total")) {
        state.priceScatterCostMode = payload.priceScatterCostMode;
        if (payload.priceScatterViewport && typeof payload.priceScatterViewport === "object") {
          state.priceScatterViewport = payload.priceScatterViewport;
        }
      }
      if (!(payload.viewSettingsVersion >= 4)) convertLegacyScatterViewports();
      if (RADAR_AXIS_KEYS.has(payload.radarAxis) && (currentViewDefaults || payload.radarAxis !== "tag")) {
        state.radarAxis = payload.radarAxis;
      }
      if (typeof payload.radarScale === "string") {
        if (RADAR_SCALE_KEYS.has(payload.radarScale)) {
          state.radarScale = payload.radarScale;
        } else if (payload.radarScale === "log") {
          state.radarScale = "contrast";
        }
      }
      if (typeof payload.hideNoAccuracy === "boolean") {
        state.hideNoAccuracy = payload.hideNoAccuracy;
      }
      if (payload.theme === "dark" || payload.theme === "light") {
        state.theme = payload.theme;
      }
    }
  } catch (_) {
    // Ignore corrupted storage.
  }
}

function getHashSearchParams() {
  const rawHash = window.location.hash || "";
  if (!rawHash || rawHash.length <= 1) {
    return null;
  }
  const hash = rawHash.slice(1).replace(/^\?/, "");
  if (!hash || !hash.includes("=")) {
    return null;
  }
  return new URLSearchParams(hash);
}

function getRepeatedParamValues(params, key) {
  if (!params || !params.has(key)) {
    return [];
  }
  return uniqueNonEmptyStrings(params.getAll(key));
}

function parseBoolParam(params, key, fallback) {
  if (!params.has(key)) {
    return fallback;
  }
  const value = asTrimmedString(params.get(key)).toLowerCase();
  if (["1", "true", "yes", "on"].includes(value)) {
    return true;
  }
  if (["0", "false", "no", "off"].includes(value)) {
    return false;
  }
  return fallback;
}

function formatViewportNumber(value) {
  const numeric = Number(value);
  if (!Number.isFinite(numeric)) {
    return "";
  }
  return Number(numeric.toPrecision(12)).toString();
}

function encodeViewportParam(viewport) {
  const normalized = normalizeTimeSeriesViewport(viewport);
  if (!normalized) {
    return "";
  }
  const bounds = [
    normalized.xMin,
    normalized.xMax,
    normalized.yMin,
    normalized.yMax,
  ].map(formatViewportNumber).join(",");
  return normalized.auto ? `${bounds},1` : bounds;
}

function decodeViewportParam(value) {
  const parts = asTrimmedString(value).split(",").map((part) => Number(part));
  if (parts.length !== 4 && !(parts.length === 5 && parts[4] === 1)) {
    return null;
  }
  return normalizeTimeSeriesViewport({
    xMin: parts[0],
    xMax: parts[1],
    yMin: parts[2],
    yMax: parts[3],
    auto: parts.length === 5,
  });
}

function encodeTimeRangeParam(range) {
  const normalized = {
    from: asTrimmedString(range && range.from),
    to: asTrimmedString(range && range.to),
  };
  if (!normalized.from && !normalized.to) {
    return "";
  }
  return `${normalized.from}|${normalized.to}`;
}

function decodeTimeRangeParam(value) {
  const [from = "", to = ""] = asTrimmedString(value).split("|", 2);
  return { from: asTrimmedString(from), to: asTrimmedString(to) };
}

function getRunModalIsOpen() {
  return Boolean(els.runModal && !els.runModal.classList.contains("hidden"));
}

function getClusterModalIsOpen() {
  return Boolean(els.clusterModal && !els.clusterModal.classList.contains("hidden"));
}

function getAgreementClusterShareKey(entry) {
  if (!entry || !entry.groupId) {
    return "";
  }
  return [
    asTrimmedString(entry.clusterScope),
    asTrimmedString(entry.policy),
    asTrimmedString(entry.groupId),
  ].join("|");
}

function getVisibleAgreementClusterEntriesForCurrentState() {
  if (state.agreementViewMode === "cross_model") {
    return getVisibleCrossModelClusterEntries(state.filtered, state.agreementRepresentativePolicy);
  }
  return getVisibleRepeatClusterEntries(state.filtered);
}

function findAgreementClusterByShareKey(shareKey) {
  const normalized = asTrimmedString(shareKey);
  if (!normalized) {
    return null;
  }
  if (normalized.startsWith("overall|")) {
    const [, policy] = normalized.split("|");
    const overall = buildOverallAgreementClusterEntry(state.filtered, policy);
    return getAgreementClusterShareKey(overall) === normalized ? overall : null;
  }
  return (
    getVisibleAgreementClusterEntriesForCurrentState().find(
      (entry) => getAgreementClusterShareKey(entry) === normalized
    ) || null
  );
}

function appendArrayParams(params, key, values) {
  uniqueNonEmptyStrings(values || []).forEach((value) => {
    params.append(key, value);
  });
}

function buildShareSearchParams() {
  const params = new URLSearchParams();

  appendArrayParams(params, "task", state.selectedTasks);
  appendArrayParams(params, "model", state.selectedModels);
  appendArrayParams(params, "producer", state.modelFilters.producers);
  appendArrayParams(params, "provider", state.modelFilters.providers);
  appendArrayParams(params, "tag", state.selectedTags);
  if (state.modelFilters.openWeightsOnly) {
    params.set("openWeights", "1");
  }

  const query = asTrimmedString(state.filterSearchQuery);
  if (query) {
    params.set("q", query);
  }

  normalizeTimeRanges(state.timeRanges)
    .map(encodeTimeRangeParam)
    .filter(Boolean)
    .forEach((value) => params.append("time", value));

  if (state.hideNoAccuracy) {
    params.set("hide", "1");
  }
  if (state.sortBy !== "accuracy") {
    params.set("metric", state.sortBy);
  }
  if (state.leaderboardTab !== "chart") {
    params.set("tab", state.leaderboardTab);
  }
  if (state.leaderboardTab === "custom" || Object.keys(state.customLeaderboard.weights).length) {
    params.set("custom", JSON.stringify(state.customLeaderboard));
  }
  if (state.leaderboardTableSortKey && state.leaderboardTableSortDirection) {
    params.set("tableSort", `${state.leaderboardTableSortKey}:${state.leaderboardTableSortDirection}`);
  }
  const tableColumns = normalizeLeaderboardTableColumns(state.leaderboardTableColumns);
  if (tableColumns.join(",") !== DEFAULT_LEADERBOARD_TABLE_COLUMNS.join(",")) {
    params.set("tableColumns", tableColumns.join(","));
  }
  if (state.agreementViewMode !== DEFAULT_AGREEMENT_VIEW_MODE) {
    params.set("agreement", state.agreementViewMode);
  }
  if (state.agreementSortKey !== "task" || state.agreementSortDirection !== "asc") {
    params.set("agreementSort", `${state.agreementSortKey}:${state.agreementSortDirection}`);
  }
  if (state.agreementRepresentativePolicy !== "latest") {
    params.set("rep", state.agreementRepresentativePolicy);
  }
  if (state.leaderboardChartGroupBy !== "model") {
    params.set("chartGroup", state.leaderboardChartGroupBy);
  }
  if (state.leaderboardScatterGroupBy !== DEFAULT_SCATTER_GROUP_BY) {
    params.set("scatterGroup", state.leaderboardScatterGroupBy);
  }
  if (state.leaderboardChartBestByTask) {
    params.set("bestTask", "1");
  }
  if (!state.leaderboardChartTaskAdjusted) {
    params.set("taskAdjusted", "0");
  }
  if (state.leaderboardModelLayout !== "auto") {
    params.set("modelLayout", state.leaderboardModelLayout);
  }
  if (state.leaderboardModelFilter !== "auto") {
    params.set("modelFilter", state.leaderboardModelFilter);
  }
  if (state.leaderboardModelSort !== "rank") {
    params.set("modelSort", state.leaderboardModelSort);
  }
  if (state.leaderboardScatterXAxis !== "price") {
    params.set("scatterX", state.leaderboardScatterXAxis);
  }
  if (!state.scatterShowCi) {
    params.set("scatterCi", "0");
  }
  if (state.timeSeriesShowLabels !== null) {
    params.set("tsLabels", state.timeSeriesShowLabels ? "1" : "0");
  }
  if (!state.scatterShowMarkers) params.set("scatterMarkers", "0");
  if (state.scatterSplitTasks) params.set("scatterSplit", "1");
  if (state.scatterFullScale) params.set("scatterFull", "1");
  if (state.timeScatterMode !== "date") {
    params.set("timeMode", state.timeScatterMode);
  }
  const speedZoom = encodeViewportParam(state.speedScatterViewport);
  if (speedZoom) params.set("speedZoom", speedZoom);
  if (state.priceScatterCostMode !== DEFAULT_PRICE_SCATTER_COST_MODE) {
    params.set("priceMode", state.priceScatterCostMode);
  }
  if (state.radarAxis !== DEFAULT_RADAR_AXIS) {
    params.set("radarAxis", state.radarAxis);
  }
  if (state.radarScale !== "contrast") {
    params.set("radarScale", state.radarScale);
  }

  const timeZoom = encodeViewportParam(state.timeSeriesViewport);
  if (timeZoom) {
    params.set("timeZoom", timeZoom);
  }
  const priceZoom = encodeViewportParam(state.priceScatterViewport);
  if (priceZoom) {
    params.set("priceZoom", priceZoom);
  }

  if (getRunModalIsOpen() && state.selectedRunPath) {
    params.set("run", state.selectedRunPath);
  }
  if (getClusterModalIsOpen()) {
    const clusterKey = els.clusterModal ? els.clusterModal.dataset.shareKey || "" : "";
    if (clusterKey) {
      params.set("cluster", clusterKey);
      params.set("tab", "agreement");
    }
  }

  if ([...params.keys()].length) {
    params.set("v", String(VIEW_SETTINGS_VERSION));
  }
  return params;
}

function buildShareUrl() {
  const params = buildShareSearchParams();
  const url = new URL(window.location.href);
  url.hash = "";
  const baseUrl = url.toString();
  const hash = params.toString();
  return hash ? `${baseUrl}#${hash}` : baseUrl;
}

function updateUrlFromState() {
  if (!urlStateSyncEnabled || typeof window.history?.replaceState !== "function") {
    return;
  }
  const nextUrl = buildShareUrl();
  const currentUrl = window.location.href;
  if (nextUrl !== currentUrl) {
    window.history.replaceState(null, "", nextUrl);
  }
}

function applyShareStateFromUrl() {
  const params = getHashSearchParams();
  if (!params) {
    return false;
  }
  const shareKeys = [
    "v",
    "task",
    "model",
    "producer",
    "provider",
    "openWeights",
    "tag",
    "q",
    "time",
    "hide",
    "metric",
    "tab",
    "custom",
    "tableSort",
    "tableColumns",
    "agreement",
    "agreementSort",
    "rep",
    "chartGroup",
    "scatterGroup",
    "bestTask",
    "taskAdjusted",
    "modelLayout",
    "modelFilter",
    "modelSort",
    "otherSort",
    "scatterX",
    "scatterCi",
    "tsLabels",
    "scatterMarkers",
    "scatterSplit",
    "scatterFull",
    "priceMode",
    "timeMode",
    "speedZoom",
    "radarAxis",
    "radarScale",
    "timeZoom",
    "priceZoom",
    "run",
    "cluster",
  ];
  if (!shareKeys.some((key) => params.has(key))) {
    return false;
  }
  const legacyViewLink = params.get("v") === "1";
  const tab = asTrimmedString(params.get("tab"));

  state.selectedTasks = [];
  state.selectedModels = [];
  state.selectedTags = [];
  state.filterSearchQuery = "";
  state.timeRanges = [createEmptyTimeRange()];
  state.hideNoAccuracy = false;
  state.sortBy = "accuracy";
  state.leaderboardTableSortKey = null;
  state.leaderboardTableSortDirection = null;
  state.leaderboardTableColumns = null;
  state.leaderboardTab = "chart";
  state.customLeaderboard = window.DHAIBenchCustomLeaderboard.normalizeSettings();
  if (params.has("custom")) {
    try {
      state.customLeaderboard = window.DHAIBenchCustomLeaderboard.normalizeSettings(JSON.parse(params.get("custom")));
    } catch (_) {
      // Invalid shared settings fall back to equal weights and accuracy.
    }
  }
  // Keep the original display mode for old links to an Agreement view or tree.
  state.agreementViewMode = legacyViewLink && (tab === "agreement" || params.has("cluster"))
    ? "same_model" : DEFAULT_AGREEMENT_VIEW_MODE;
  state.agreementSortKey = "task";
  state.agreementSortDirection = "asc";
  state.leaderboardChartGroupBy = "model";
  // Older scatter links omitted the group parameter for individual runs.
  state.leaderboardScatterGroupBy = tab === "scatter" && ["1", "2"].includes(params.get("v"))
    ? "none" : DEFAULT_SCATTER_GROUP_BY;
  state.leaderboardChartBestByTask = false;
  state.leaderboardChartTaskAdjusted = parseBoolParam(params, "taskAdjusted", true);
  state.leaderboardModelLayout = "auto";
  state.leaderboardModelFilter = "auto";
  state.leaderboardModelSort = "rank";
  if (MODEL_LEADERBOARD_LAYOUT_KEYS.has(params.get("modelLayout"))) {
    state.leaderboardModelLayout = params.get("modelLayout");
  }
  if (MODEL_LEADERBOARD_FILTER_KEYS.has(params.get("modelFilter"))) {
    state.leaderboardModelFilter = params.get("modelFilter");
  }
  if (MODEL_LEADERBOARD_SORT_KEYS.has(params.get("modelSort"))) {
    state.leaderboardModelSort = params.get("modelSort");
  }
  state.leaderboardScatterXAxis = "price";
  state.agreementRepresentativePolicy = "latest";
  state.scatterShowCi = true;
  state.timeSeriesShowLabels = null;
  state.scatterShowMarkers = parseBoolParam(params, "scatterMarkers", true);
  state.scatterSplitTasks = parseBoolParam(params, "scatterSplit", false);
  state.scatterFullScale = parseBoolParam(params, "scatterFull", false);
  state.timeSeriesViewport = null;
  state.priceScatterViewport = null;
  // Older scatter links omitted the price mode for the price per task.
  state.priceScatterCostMode = !(Number(params.get("v")) >= 5) && (tab === "scatter" || params.has("priceZoom"))
    ? "total" : DEFAULT_PRICE_SCATTER_COST_MODE;
  state.timeScatterMode = "date";
  state.speedScatterViewport = null;
  state.radarAxis = legacyViewLink && tab === "radar" ? "tag" : DEFAULT_RADAR_AXIS;
  state.radarScale = "contrast";
  state.selectedRunPath = null;
  state.pendingSharedRunPath = null;
  state.pendingSharedAgreementClusterKey = null;

  state.selectedTasks = getRepeatedParamValues(params, "task");
  state.selectedModels = getRepeatedParamValues(params, "model");
  state.modelFilters = {
    producers: getRepeatedParamValues(params, "producer"),
    providers: getRepeatedParamValues(params, "provider"),
    openWeightsOnly: parseBoolParam(params, "openWeights", false),
  };
  state.legacyModelSelection = !(Number(params.get("v")) >= 4);
  state.selectedTags = getRepeatedParamValues(params, "tag");

  if (params.has("q")) {
    state.filterSearchQuery = asTrimmedString(params.get("q"));
  }
  if (params.has("time")) {
    const decodedRanges = params.getAll("time").map(decodeTimeRangeParam);
    state.timeRanges = normalizeTimeRanges(decodedRanges);
  }
  state.hideNoAccuracy = parseBoolParam(params, "hide", state.hideNoAccuracy);

  const metric = asTrimmedString(params.get("metric"));
  if (METRIC_KEYS.has(metric)) {
    state.sortBy = metric;
  }
  if (LEADERBOARD_TAB_KEYS.has(tab)) {
    state.leaderboardTab = tab;
  }
  const tableSort = asTrimmedString(params.get("tableSort"));
  if (tableSort.includes(":")) {
    const [key, direction] = tableSort.split(":", 2);
    if (LEADERBOARD_TABLE_SORTABLE_KEYS.has(key) && SORT_DIRECTIONS.has(direction)) {
      state.leaderboardTableSortKey = key;
      state.leaderboardTableSortDirection = direction;
    }
  }
  if (params.has("tableColumns")) {
    state.leaderboardTableColumns = normalizeLeaderboardTableColumns(params.get("tableColumns").split(","));
  }
  const agreementMode = asTrimmedString(params.get("agreement"));
  if (AGREEMENT_VIEW_MODE_KEYS.has(agreementMode)) {
    state.agreementViewMode = agreementMode;
  }
  const [agreementSortKey, agreementSortDirection] = asTrimmedString(params.get("agreementSort")).split(":", 2);
  if (AGREEMENT_SORT_KEYS.has(agreementSortKey) && SORT_DIRECTIONS.has(agreementSortDirection)) {
    state.agreementSortKey = agreementSortKey;
    state.agreementSortDirection = agreementSortDirection;
  }
  const representativePolicy = asTrimmedString(params.get("rep"));
  if (AGREEMENT_REPRESENTATIVE_POLICY_KEYS.has(representativePolicy)) {
    state.agreementRepresentativePolicy = representativePolicy;
  }
  const chartGroup = asTrimmedString(params.get("chartGroup"));
  if (LEADERBOARD_CHART_GROUP_BY_KEYS.has(chartGroup)) {
    state.leaderboardChartGroupBy = chartGroup;
  }
  const scatterGroup = asTrimmedString(params.get("scatterGroup"));
  if (LEADERBOARD_CHART_GROUP_BY_KEYS.has(scatterGroup)) {
    state.leaderboardScatterGroupBy = scatterGroup;
  }
  state.leaderboardChartBestByTask = parseBoolParam(
    params,
    "bestTask",
    state.leaderboardChartBestByTask
  );
  const scatterXAxis = asTrimmedString(params.get("scatterX"));
  if (LEADERBOARD_SCATTER_X_AXIS_KEYS.has(scatterXAxis)) {
    state.leaderboardScatterXAxis = scatterXAxis;
  }
  state.scatterShowCi = parseBoolParam(params, "scatterCi", state.scatterShowCi);
  state.timeSeriesShowLabels = parseBoolParam(params, "tsLabels", state.timeSeriesShowLabels);
  const timeMode = params.get("timeMode");
  if (["date", "per_prediction"].includes(timeMode)) state.timeScatterMode = timeMode;
  state.speedScatterViewport = decodeViewportParam(params.get("speedZoom"));
  const priceMode = asTrimmedString(params.get("priceMode"));
  if (PRICE_SCATTER_COST_MODE_KEYS.has(priceMode)) {
    state.priceScatterCostMode = priceMode;
  }
  const radarAxis = asTrimmedString(params.get("radarAxis"));
  if (RADAR_AXIS_KEYS.has(radarAxis)) {
    state.radarAxis = radarAxis;
  }
  const radarScale = asTrimmedString(params.get("radarScale"));
  if (RADAR_SCALE_KEYS.has(radarScale)) {
    state.radarScale = radarScale;
  }

  const timeZoom = decodeViewportParam(params.get("timeZoom"));
  if (timeZoom) {
    state.timeSeriesViewport = timeZoom;
  }
  const priceZoom = decodeViewportParam(params.get("priceZoom"));
  if (priceZoom) {
    state.priceScatterViewport = priceZoom;
  }
  if (!(Number(params.get("v")) >= 4)) convertLegacyScatterViewports();

  const runPath = asTrimmedString(params.get("run"));
  if (runPath) {
    state.selectedRunPath = runPath;
    state.pendingSharedRunPath = runPath;
  }
  const clusterKey = asTrimmedString(params.get("cluster"));
  if (clusterKey) {
    state.pendingSharedAgreementClusterKey = clusterKey;
    state.leaderboardTab = "agreement";
  }

  return true;
}

function applyPendingSharedDetailViews() {
  if (state.pendingSharedRunPath) {
    const run = findRunByPath(state.pendingSharedRunPath);
    if (run) {
      state.selectedRunPath = run.filePath;
      openRunModal(run, { syncUrl: false });
      state.pendingSharedRunPath = null;
    }
  }

  if (state.pendingSharedAgreementClusterKey) {
    const entry = findAgreementClusterByShareKey(state.pendingSharedAgreementClusterKey);
    if (entry) {
      openAgreementClusterModal(entry, { syncUrl: false });
      state.pendingSharedAgreementClusterKey = null;
    }
  }
  updateUrlFromState();
}

async function copyShareUrl() {
  const url = buildShareUrl();
  try {
    if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
      await navigator.clipboard.writeText(url);
    } else {
      const textarea = document.createElement("textarea");
      textarea.value = url;
      textarea.setAttribute("readonly", "readonly");
      textarea.style.position = "fixed";
      textarea.style.left = "-9999px";
      document.body.appendChild(textarea);
      textarea.select();
      document.execCommand("copy");
      textarea.remove();
    }
    setShareButtonStatus("Copied");
  } catch (_) {
    setShareButtonStatus("Copy failed");
  }
}

function setShareButtonStatus(message) {
  if (!els.shareUrlBtn) {
    return;
  }
  window.clearTimeout(shareButtonResetTimer);
  els.shareUrlBtn.title = message;
  els.shareUrlBtn.setAttribute("aria-label", message);
  els.shareButtonLabel.textContent = message;
  els.shareButtonLabel.classList.add("is-status");
  shareButtonResetTimer = window.setTimeout(() => {
    els.shareUrlBtn.title = "Copy Share Link";
    els.shareUrlBtn.setAttribute("aria-label", "Copy Share Link");
    els.shareButtonLabel.textContent = "Share";
    els.shareButtonLabel.classList.remove("is-status");
  }, 1600);
}

function applyUiStateToControls() {
  els.sortSelect.value = state.sortBy;
  els.hideNoAccuracy.checked = state.hideNoAccuracy;
  els.themeToggle.checked = state.theme === "dark";
  renderFilterSearchControl();
  renderLeaderboardGroupSwitch();
}

function applyTheme() {
  document.documentElement.setAttribute("data-theme", state.theme);
  els.themeToggle.closest("label").title = state.theme === "dark" ? "Switch to light theme" : "Switch to dark theme";
}

function isMobileLayout() {
  return mobileLayoutQuery ? mobileLayoutQuery.matches : window.innerWidth <= MOBILE_LAYOUT_BREAKPOINT;
}

function supportsDesktopSidebarCollapse() {
  return !isMobileLayout();
}

function applySidebarLayoutState() {
  const mobile = isMobileLayout();
  const collapsed = !mobile && state.desktopSidebarCollapsed;
  const mobileOpen = mobile && state.mobileSidebarOpen;
  document.body.classList.toggle("desktop-sidebar-collapsed", collapsed);
  document.body.classList.toggle("mobile-sidebar-open", mobileOpen);
  document.documentElement.style.setProperty(
    "--sidebar-width",
    `${collapsed ? DESKTOP_SIDEBAR_COLLAPSED_WIDTH : DESKTOP_SIDEBAR_EXPANDED_WIDTH}px`
  );

  els.sidebarCollapseBtn.setAttribute("aria-expanded", collapsed ? "false" : "true");
  els.sidebarCollapseBtn.title = collapsed ? "Expand filters" : "Collapse filters";
  renderSidebarRail();

  els.mobileSidebarToggle.setAttribute("aria-expanded", String(mobileOpen));
  const sidebarHidden = collapsed || (mobile && !mobileOpen);
  els.dashboardSidebar.setAttribute("aria-hidden", String(sidebarHidden));
  els.dashboardSidebar.inert = sidebarHidden;
}

// The collapsed sidebar keeps showing how many filters each section applies.
function renderSidebarRail() {
  const { producers, providers, openWeightsOnly } = state.modelFilters;
  const counts = [
    ["Tasks", state.selectedTasks.length],
    ["Models", state.selectedModels.length + producers.length + providers.length + (openWeightsOnly ? 1 : 0)],
    ["Runs", getActiveTimeRanges().length + (state.hideNoAccuracy ? 1 : 0)],
    ["Tags", state.selectedTags.length],
  ];
  els.sidebarRail.replaceChildren(...counts.map(([label, count]) => {
    const item = document.createElement("span");
    item.append(label);
    if (count) {
      const value = document.createElement("strong");
      value.textContent = ` ${count}`;
      item.append(value);
    }
    return item;
  }));
  const active = counts.filter(([, count]) => count).map(([label, count]) => `${count} ${label.toLowerCase()}`);
  els.sidebarCollapseBtn.setAttribute("aria-label", !document.body.classList.contains("desktop-sidebar-collapsed")
    ? "Collapse filters"
    : `Expand filters${active.length ? `, active: ${active.join(", ")}` : ""}`);
}

function setDesktopSidebarCollapsed(nextCollapsed) {
  state.desktopSidebarCollapsed = supportsDesktopSidebarCollapse() && Boolean(nextCollapsed);
  applySidebarLayoutState();
  persistUiState();
}

function setMobileSidebarOpen(nextOpen) {
  const wasOpen = state.mobileSidebarOpen;
  const shouldOpen = isMobileLayout() && Boolean(nextOpen);
  state.mobileSidebarOpen = shouldOpen;
  applySidebarLayoutState();

  if (shouldOpen) {
    requestAnimationFrame(() => {
      els.sidebarCloseBtn.focus();
    });
  } else if (wasOpen && isMobileLayout()) {
    els.mobileSidebarToggle.focus({ preventScroll: true });
  }
}

function updateMobileFilterSummary() {
  const activeFilterCount = getActiveFilterCount();
  const summaryText = activeFilterCount ? `${activeFilterCount} active` : "All";

  els.mobileFilterSummary.textContent = summaryText;
  els.mobileSidebarToggle.title = activeFilterCount ? `${summaryText} filters` : "All filters visible";
}

function getActiveFilterCount() {
  return (
    (state.selectedTasks.length ? 1 : 0) +
    (state.selectedModels.length ? 1 : 0) +
    (state.modelFilters.producers.length ? 1 : 0) +
    (state.modelFilters.providers.length ? 1 : 0) +
    (state.modelFilters.openWeightsOnly ? 1 : 0) +
    (state.selectedTags.length ? 1 : 0) +
    (getActiveTimeRanges().length ? 1 : 0) +
    (state.hideNoAccuracy ? 1 : 0)
  );
}

function hasResettableFilterState() {
  return getActiveFilterCount() > 0 || Boolean(asTrimmedString(state.filterSearchQuery));
}

function updateResetFiltersButton() {
  const resettable = hasResettableFilterState();
  els.resetFiltersBtn.disabled = !resettable;
  els.activeFilterBar.hidden = !resettable;
}

function sanitizeSelections(selectedValues, allowedValues) {
  const allowedSet = new Set(allowedValues || []);
  return uniqueNonEmptyStrings(selectedValues || []).filter((value) => allowedSet.has(value));
}

function isAllSelected(values) {
  return !Array.isArray(values) || values.length === 0;
}

function setSelectedTasks(values) {
  state.selectedTasks = sanitizeSelections(values, state.tasks);
  persistUiState();
  render();
}

function setSelectedModels(values) {
  setModelSelection({ models: values });
}

// Ticked models and ticked producers are combined with OR, so both are always
// written together. The provider filter still narrows the result.
function setModelSelection({
  models = state.selectedModels,
  producers = state.modelFilters.producers,
  providers = state.modelFilters.providers,
}) {
  state.selectedModels = sanitizeSelections(models, state.models);
  setModelFilters({ ...state.modelFilters, producers, providers });
}

function getModelProducers(model) {
  return state.modelProducerSets.get(model) || new Set();
}

function isModelTicked(model) {
  return state.selectedModels.includes(model)
    || state.modelFilters.producers.some((producer) => getModelProducers(model).has(producer));
}

// Links and settings saved before version 4 combined producers and models with
// AND. Keep the runs they showed by naming the models that passed both.
function convertLegacyModelSelection() {
  const { producers } = state.modelFilters;
  if (!state.legacyModelSelection) return;
  state.legacyModelSelection = false;
  if (!producers.length || !state.selectedModels.length) return;
  const both = state.selectedModels.filter((model) => producers.some((producer) => getModelProducers(model).has(producer)));
  if (both.length) state.selectedModels = both;
  state.modelFilters.producers = [];
}

function normalizeModelFilters(filters) {
  return {
    producers: uniqueNonEmptyStrings(Array.isArray(filters?.producers) ? filters.producers : []),
    providers: uniqueNonEmptyStrings(Array.isArray(filters?.providers) ? filters.providers : []),
    openWeightsOnly: filters?.openWeightsOnly === true,
  };
}

function setModelFilters(filters) {
  state.modelFilters = normalizeModelFilters(filters);
  persistUiState();
  render();
}

function matchesModelFilters(run, options) {
  const { producers, providers, openWeightsOnly } = state.modelFilters;
  const names = state.selectedModels;
  // Named models only hide rows, so views that rank against the wider set
  // ignore them. Producers on their own do narrow that set.
  const activeNames = options.ignoreModels === true ? [] : names;
  const activeProducers = options.ignoreProducers === true || (options.ignoreModels === true && names.length) ? [] : producers;
  return ((!activeNames.length && !activeProducers.length)
      || activeNames.includes(run.model) || activeProducers.includes(run.modelProducer)) &&
    (options.ignoreProviders === true || !providers.length || providers.includes(run.apiProvider)) &&
    (options.ignoreOpenWeights === true || !openWeightsOnly || run.openWeights);
}

function providerLabel(provider) {
  return Object.hasOwn(API_PROVIDER_LABELS, provider) ? API_PROVIDER_LABELS[provider] : provider;
}

function setSelectedTags(values) {
  state.selectedTags = sanitizeSelections(values, state.tags);
  persistUiState();
  render();
}

function normalizeFilterSearchQuery(value) {
  return asTrimmedString(value).toLocaleLowerCase();
}

function getFilterSearchMatches(options, searchText = (value) => value) {
  const query = normalizeFilterSearchQuery(state.filterSearchQuery);
  return new Set(query
    ? options.filter((option) => normalizeFilterSearchQuery(searchText(option)).includes(query))
    : options);
}

function setPickerExpanded(section, expanded) {
  section.toggle.setAttribute("aria-expanded", String(expanded));
  section.panel.hidden = !expanded;
}

function setFilterSectionExpanded(key, expanded) {
  const collapsed = new Set(state.collapsedFilterSections);
  if (expanded) collapsed.delete(key);
  else collapsed.add(key);
  state.collapsedFilterSections = [...collapsed];
  setPickerExpanded(filterSections[key], expanded);
}

function createFilterChoiceRow(choice) {
  const box = document.createElement("input");
  box.type = "checkbox";
  box.value = choice.value;
  const mark = document.createElement("span");
  mark.className = "filter-choice-mark";
  mark.setAttribute("aria-hidden", "true");
  const name = document.createElement("span");
  name.className = "filter-choice-name";
  const label = document.createElement("label");
  label.append(box, mark, name);
  const coverage = document.createElement("span");
  coverage.className = "filter-choice-coverage-count";
  const runs = document.createElement("span");
  runs.className = "filter-choice-run-count";
  const counts = document.createElement("span");
  counts.className = "filter-choice-counts";
  counts.setAttribute("aria-hidden", "true");
  if (!choice.group) {
    label.className = "filter-choice";
    const chart = document.createElement("span");
    chart.className = "filter-choice-chart";
    counts.append(chart, coverage, runs);
    label.append(counts);
    return label;
  }
  const row = document.createElement("div");
  row.className = "filter-choice filter-choice-group";
  box.dataset.facet = choice.group;
  const toggle = document.createElement("button");
  toggle.type = "button";
  toggle.className = "filter-group-toggle";
  toggle.dataset.groupKey = choice.key;
  toggle.append(document.createElement("span"), createChevron());
  counts.append(coverage, runs);
  row.append(label, toggle, counts);
  return row;
}

function renderFilterSearchControl() {
  if (!els.filterSearchInput) {
    return;
  }
  const nextValue = asTrimmedString(state.filterSearchQuery);
  if (els.filterSearchInput.value !== nextValue) {
    els.filterSearchInput.value = nextValue;
  }
}

function setFilterSearchQuery(value) {
  const nextValue = asTrimmedString(value);
  if (state.filterSearchQuery === nextValue) {
    return;
  }
  state.filterSearchQuery = nextValue;
  const matches = {
    tasks: renderTaskControls(),
    models: renderModelControls(),
    tags: renderTagControls(),
  };
  for (const [key, count] of Object.entries(matches)) {
    if (nextValue && count) setFilterSectionExpanded(key, true);
  }
  persistUiState();
  renderFilterSearchControl();
  updateResetFiltersButton();
}

function setTimeRanges(ranges) {
  state.timeRanges = normalizeTimeRanges(ranges);
  persistUiState();
  render();
}

function setActiveTimeRangeEditor(index, key) {
  if (typeof index !== "number" || !["from", "to"].includes(key)) {
    state.activeTimeRangeEditor = null;
    renderTimeRangeControls();
    return;
  }
  state.activeTimeRangeEditor = { index, key };
  renderTimeRangeControls();
}

function updateTimeRangeValue(index, key, value) {
  if (!["from", "to"].includes(key)) {
    return;
  }
  const nextRanges = normalizeTimeRanges(state.timeRanges).map((range, rangeIndex) =>
    rangeIndex === index
      ? {
          ...range,
          [key]: asTrimmedString(value),
        }
      : { ...range }
  );
  state.activeTimeRangeEditor = null;
  setTimeRanges(nextRanges);
}

function addTimeRange() {
  setTimeRanges([...normalizeTimeRanges(state.timeRanges), createEmptyTimeRange()]);
}

function removeTimeRange(index) {
  const source = normalizeTimeRanges(state.timeRanges);
  const nextRanges = source.filter((_, rangeIndex) => rangeIndex !== index);
  state.activeTimeRangeEditor = null;
  setTimeRanges(nextRanges);
}

function resetAllFilters() {
  state.selectedTasks = [];
  state.selectedModels = [];
  state.modelFilters = normalizeModelFilters();
  state.selectedTags = [];
  state.filterSearchQuery = "";
  state.timeRanges = [createEmptyTimeRange()];
  state.activeTimeRangeEditor = null;
  state.hideNoAccuracy = false;
  persistUiState();
  render();
}

function toggleTagSelection(tag) {
  setSelectedTags(state.selectedTags.includes(tag)
    ? state.selectedTags.filter((value) => value !== tag)
    : [...state.selectedTags, tag]);
}

function setRadarAxis(axis) {
  if (!RADAR_AXIS_KEYS.has(axis) || state.radarAxis === axis) {
    return;
  }
  state.radarAxis = axis;
  persistUiState();
  renderLeaderboard(state.filtered);
}

function setRadarScale(scale) {
  if (!RADAR_SCALE_KEYS.has(scale) || state.radarScale === scale) {
    return;
  }
  state.radarScale = scale;
  persistUiState();
  renderLeaderboard(state.filtered);
}

function setLeaderboardTab(tab) {
  if (!LEADERBOARD_TAB_KEYS.has(tab) || state.leaderboardTab === tab) {
    return;
  }
  if (tab === "custom") state.customWeightsExpanded = false;
  if (isRunDocked()) closeRunModal();
  state.leaderboardTab = tab;
  persistUiState();
  renderTaskControls();
  renderModelControls();
  renderLeaderboard(state.filtered);
}

function setLeaderboardChartBestByTask(nextValue) {
  const normalized = Boolean(nextValue);
  if (state.leaderboardChartBestByTask === normalized) {
    return;
  }
  state.leaderboardChartBestByTask = normalized;
  if (!normalized) {
    state.bestByTaskVisibleCount = BEST_BY_TASK_PAGE_SIZE;
  }
  persistUiState();
  renderLeaderboard(state.filtered);
}

function setLeaderboardChartTaskAdjusted(nextValue) {
  state.leaderboardChartTaskAdjusted = Boolean(nextValue);
  persistUiState();
  renderLeaderboard(state.filtered);
}

function setScatterShowCi(nextValue) {
  const normalized = Boolean(nextValue);
  if (state.scatterShowCi === normalized) {
    return;
  }
  state.scatterShowCi = normalized;
  persistUiState();
  renderLeaderboard(state.filtered);
}

function setScatterOption(key, value) {
  state[key] = value;
  persistUiState();
  renderLeaderboard(state.filtered);
}

function getScatterAxisKey() {
  if (state.leaderboardScatterXAxis === "time") return state.timeScatterMode === "per_prediction" ? "speed" : "date";
  return state.priceScatterCostMode === "per_prompt" ? "prediction" : "price";
}

function setScatterAxis(key) {
  if (!Object.hasOwn(SCATTER_AXES, key) || key === getScatterAxisKey()) return;
  if (key === "date" || key === "speed") {
    state.leaderboardScatterXAxis = "time";
    state.timeScatterMode = key === "speed" ? "per_prediction" : "date";
  } else {
    const mode = key === "prediction" ? "per_prompt" : "total";
    // Both price measures share one stored zoom, so it cannot carry over.
    if (state.priceScatterCostMode !== mode) state.priceScatterViewport = null;
    state.leaderboardScatterXAxis = "price";
    state.priceScatterCostMode = mode;
  }
  persistUiState();
  renderLeaderboard(state.filtered);
}

function setScatterViewport(viewport) {
  const key = SCATTER_AXES[getScatterAxisKey()].viewportKey;
  const next = normalizeTimeSeriesViewport(viewport);
  if (!next && !state[key]) return;
  setScatterOption(key, next);
}

// Before version 4 an "auto" viewport meant fitted axes, now the default, and
// prices per prediction were not yet multiplied by 1,000.
function convertLegacyScatterViewports() {
  ["timeSeriesViewport", "priceScatterViewport", "speedScatterViewport"].forEach((key) => {
    const viewport = normalizeTimeSeriesViewport(state[key]);
    state[key] = viewport?.auto ? null : viewport;
  });
  if (state.priceScatterCostMode === "per_prompt" && state.priceScatterViewport) {
    const { xMin, xMax, yMin, yMax } = state.priceScatterViewport;
    state.priceScatterViewport = { xMin: xMin * 1000, xMax: xMax * 1000, yMin, yMax };
  }
}

function normalizeTimeSeriesViewport(viewport) {
  if (!viewport || typeof viewport !== "object") {
    return null;
  }
  const xMin = Number(viewport.xMin);
  const xMax = Number(viewport.xMax);
  const yMin = Number(viewport.yMin);
  const yMax = Number(viewport.yMax);
  if (![xMin, xMax, yMin, yMax].every((value) => Number.isFinite(value))) {
    return null;
  }
  if (xMin >= xMax || yMin >= yMax) {
    return null;
  }
  return { xMin, xMax, yMin, yMax, ...(viewport.auto === true ? { auto: true } : {}) };
}

function setFilterChoiceAvailability(input, available, title = "") {
  input.disabled = !available && !input.checked && !input.indeterminate;
  const row = input.closest(".filter-choice, .checkbox");
  row.classList.toggle("is-unavailable", !available);
  row.title = available ? title : "No runs match this choice with the current filters.";
}

function createIcon(name) {
  const svg = createSvgNode("svg", { class: "icon", "aria-hidden": "true" });
  svg.appendChild(createSvgNode("use", { href: `#icon-${name}` }));
  return svg;
}

function createChevron() {
  const svg = createSvgNode("svg", { viewBox: "0 0 10 10", class: "chevron", "aria-hidden": "true" });
  svg.appendChild(createSvgNode("path", { d: "M3 1.5L7 5L3 8.5" }));
  return svg;
}

// Shift-click applies the clicked state to every choice since the last click.
function createChecklistRange(container, selector) {
  let anchorValue;
  return {
    reset() { anchorValue = undefined; },
    changed(box, shiftKey) {
      const visibleChoices = [...container.querySelectorAll(selector)];
      const currentIndex = visibleChoices.indexOf(box);
      const anchorIndex = visibleChoices.findIndex((choice) => choice.value === anchorValue);
      anchorValue = box.value;
      return shiftKey && anchorIndex >= 0
        ? visibleChoices.slice(Math.min(anchorIndex, currentIndex), Math.max(anchorIndex, currentIndex) + 1).map((choice) => choice.value)
        : [box.value];
    },
  };
}

function focusFirstChoice(container) {
  container.querySelector("input[type=checkbox]:not(:disabled)")?.focus({ preventScroll: true });
}

function renderFilterChoices(container, choices, coverageUnit) {
  const previous = [...container.children];
  const existing = new Map(previous.map((row) => [row.dataset.key, row]));
  const rows = choices.map((choice) => {
    const row = existing.get(choice.key) || createFilterChoiceRow(choice);
    row.dataset.key = choice.key;
    const box = row.querySelector("input");
    box.checked = choice.checked;
    box.indeterminate = Boolean(choice.partlyChecked);
    setFilterChoiceAvailability(box, choice.runCount !== 0, choice.title || "");
    row.querySelector(".filter-choice-name").textContent = choice.label;
    row.querySelector(".filter-choice-mark").replaceChildren(...(choice.mark ? [choice.mark] : []));
    const coverage = formatNum(choice.coverageCount, 0);
    const runs = formatNum(choice.runCount, 0);
    row.querySelector(".filter-choice-coverage-count").textContent = coverage;
    row.querySelector(".filter-choice-run-count").textContent = runs;
    box.setAttribute("aria-description", [
      ...(choice.members ? [`${formatNum(choice.members, 0)} ${choice.members === 1 ? "model" : "models"}`] : []),
      `${coverage} ${choice.coverageCount === 1 ? coverageUnit : `${coverageUnit}s`}`,
      `${runs} ${choice.runCount === 1 ? "run" : "runs"}`,
    ].join(", "));
    row.querySelector(".filter-choice-chart")?.replaceChildren(...choice.chart);
    const toggle = row.querySelector(".filter-group-toggle");
    if (toggle) {
      toggle.firstElementChild.textContent = formatNum(choice.members, 0);
      toggle.setAttribute("aria-expanded", String(choice.expanded));
      toggle.setAttribute("aria-label", `${choice.expanded ? "Hide" : "Show"} ${choice.label} models`);
    }
    return row;
  });
  if (rows.length !== previous.length || rows.some((row, index) => row !== previous[index])) {
    const focused = container.contains(document.activeElement) ? document.activeElement : null;
    container.replaceChildren(...rows);
    if (focused && container.contains(focused)) {
      focused.focus({ preventScroll: true });
    }
  }
}

function normalizePickerSort(sortKey, previouslySortedByRunCount) {
  if (["name", "runCount", "coverageCount"].includes(sortKey)) {
    return sortKey;
  }
  return previouslySortedByRunCount === true ? "runCount" : "name";
}

function setupFilterChoiceSort(toggles, stateKey, renderChoices) {
  const updateToggles = () => {
    for (const toggle of toggles) {
      const active = toggle.dataset.sortKey === state[stateKey];
      toggle.setAttribute("aria-pressed", String(active));
      toggle.title = toggle.dataset.sortKey === "name" || active
        ? "Sort alphabetically (A–Z)"
        : `${toggle.getAttribute("aria-label")} (most first)`;
    }
  };
  updateToggles();
  for (const toggle of toggles) {
    toggle.addEventListener("click", () => {
      const sortKey = toggle.dataset.sortKey;
      state[stateKey] = state[stateKey] === sortKey ? "name" : sortKey;
      updateToggles();
      persistUiState();
      renderChoices();
    });
  }
}

function setupFilterChecklist(container, clearButton, getSelection, setSelection) {
  const range = createChecklistRange(container, "input[type=checkbox]:not(:disabled)");
  container.addEventListener("click", (event) => {
    const box = event.target;
    if (!box.matches("input[type=checkbox]:not(:disabled)")) {
      return;
    }
    const selected = new Set(getSelection());
    range.changed(box, event.shiftKey).forEach((value) => {
      if (box.checked) {
        selected.add(value);
      } else {
        selected.delete(value);
      }
    });
    setSelection([...selected]);
  });
  clearButton.addEventListener("click", () => {
    range.reset();
    setSelection([]);
    focusFirstChoice(container);
  });
}

function setupModelChecklist() {
  const range = createChecklistRange(els.modelChoices, "input[type=checkbox]:not(:disabled):not([data-facet])");
  els.modelChoices.addEventListener("click", (event) => {
    const toggle = event.target.closest(".filter-group-toggle");
    if (toggle) {
      const key = toggle.dataset.groupKey;
      if (state.expandedModelGroups.has(key)) state.expandedModelGroups.delete(key);
      else state.expandedModelGroups.add(key);
      renderModelControls();
      return;
    }
    const box = event.target;
    if (!box.matches("input[type=checkbox]:not(:disabled)")) return;
    if (box.dataset.facet) toggleModelFacet(box.dataset.facet, box.value, box.checked);
    else setModelsTicked(range.changed(box, event.shiftKey), box.checked);
  });
  els.clearModelSelection.addEventListener("click", () => {
    range.reset();
    setModelSelection({ models: [], producers: [], providers: [] });
    focusFirstChoice(els.modelChoices);
  });
  els.modelGroupButtons.forEach((button) => {
    button.addEventListener("click", () => {
      state.modelPickerGroup = button.dataset.modelGroup;
      persistUiState();
      renderModelControls();
    });
  });
}

function toggleModelFacet(facet, value, ticked) {
  if (facet === "provider") {
    const providers = state.modelFilters.providers.filter((provider) => provider !== value);
    setModelSelection({ providers: ticked ? [...providers, value] : providers });
    return;
  }
  const producers = state.modelFilters.producers.filter((producer) => producer !== value);
  setModelSelection({
    producers: ticked ? [...producers, value] : producers,
    models: state.selectedModels.filter((model) => !getModelProducers(model).has(value)),
  });
}

function setModelsTicked(models, ticked) {
  const selected = new Set(state.selectedModels);
  let { producers } = state.modelFilters;
  if (ticked) {
    models.filter((model) => !isModelTicked(model)).forEach((model) => selected.add(model));
  } else {
    // Dropping one model of a ticked producer keeps its other models ticked.
    const split = producers.filter((producer) => models.some((model) => getModelProducers(model).has(producer)));
    producers = producers.filter((producer) => !split.includes(producer));
    state.models.filter((model) => split.some((producer) => getModelProducers(model).has(producer)))
      .forEach((model) => selected.add(model));
    models.forEach((model) => selected.delete(model));
  }
  setModelSelection({ models: [...selected], producers });
}

function countFilterRuns(runs, coverageKey) {
  return { runCount: runs.length, covered: new Set(runs.map((run) => run[coverageKey])) };
}

function renderTimeRangeControls() {
  const ranges = normalizeTimeRanges(state.timeRanges);
  const editor = state.activeTimeRangeEditor;

  const createField = (range, index, key) => {
    const name = key === "from" ? "start" : "end";
    if (editor?.index === index && editor.key === key) {
      const input = document.createElement("input");
      input.type = "datetime-local";
      input.className = "time-range-input";
      input.setAttribute("aria-label", `Range ${name}`);
      const primaryLocale = getPrimaryLocale();
      if (primaryLocale) {
        input.setAttribute("lang", primaryLocale);
      }
      input.value = formatDateTimeLocalInput(range[key]);
      input.addEventListener("change", (event) => updateTimeRangeValue(index, key, event.target.value));
      input.addEventListener("blur", () => {
        if (state.activeTimeRangeEditor?.index === index && state.activeTimeRangeEditor.key === key) {
          setActiveTimeRangeEditor(null, null);
        }
      });
      requestAnimationFrame(() => {
        input.focus();
        if (typeof input.showPicker === "function") {
          try {
            input.showPicker();
          } catch (_) {
            // Ignore browsers that block programmatic picker opening.
          }
        }
      });
      return input;
    }
    const button = document.createElement("button");
    button.type = "button";
    button.className = "btn time-range-display";
    button.textContent = range[key] ? formatTimeRangeDisplayDate(range[key]) : key === "from" ? "Any start" : "Any end";
    button.classList.toggle("is-empty", !range[key]);
    button.title = range[key] ? formatTs(range[key]) : `Set ${name} date`;
    button.addEventListener("click", () => setActiveTimeRangeEditor(index, key));
    return button;
  };

  els.timeRangeList.replaceChildren(...ranges.map((range, index) => {
    const row = document.createElement("div");
    row.className = "time-range-row";
    row.append(createField(range, index, "from"), "to", createField(range, index, "to"));
    if (ranges.length > 1 || isTimeRangeActive(range)) {
      const remove = document.createElement("button");
      remove.type = "button";
      remove.className = "btn time-range-remove";
      remove.textContent = "×";
      remove.title = "Remove range";
      remove.setAttribute("aria-label", "Remove range");
      remove.addEventListener("click", () => removeTimeRange(index));
      row.append(remove);
    }
    return row;
  }));
  els.addTimeRangeBtn.disabled = getActiveTimeRanges(ranges).length === 0;
}

function setupFilters() {
  setupFilterChecklist(els.taskChoices, els.clearTaskSelection, () => state.selectedTasks, setSelectedTasks);
  setupModelChecklist();
  setupFilterChoiceSort(els.taskSortToggles, "taskPickerSort", renderTaskControls);
  setupFilterChoiceSort(els.modelSortToggles, "modelPickerSort", renderModelControls);
  for (const [key, section] of Object.entries(filterSections)) {
    setPickerExpanded(section, !state.collapsedFilterSections.includes(key));
    section.toggle.addEventListener("click", () => {
      setFilterSectionExpanded(key, section.panel.hidden);
      persistUiState();
    });
  }
  els.openWeightsOnly.addEventListener("change", () => {
    setModelFilters({ ...state.modelFilters, openWeightsOnly: els.openWeightsOnly.checked });
  });
  els.clearTagSelection.addEventListener("click", () => {
    setSelectedTags([]);
    els.tagChips.querySelector("button:not(:disabled)")?.focus({ preventScroll: true });
  });
  els.filterSearchInput.addEventListener("input", (event) => {
    setFilterSearchQuery(event.target.value);
  });

  els.sortSelect.addEventListener("change", (event) => {
    state.sortBy = event.target.value;
    persistUiState();
    render();
  });

  els.hideNoAccuracy.addEventListener("change", (event) => {
    state.hideNoAccuracy = event.target.checked;
    persistUiState();
    render();
  });

  els.themeToggle.addEventListener("change", (event) => {
    state.theme = event.target.checked ? "dark" : "light";
    applyTheme();
    persistUiState();
  });

  els.addTimeRangeBtn.addEventListener("click", addTimeRange);
  els.resetFiltersBtn.addEventListener("click", () => {
    resetAllFilters();
    if (isMobileLayout()) els.taskPickerToggle.focus({ preventScroll: true });
    else els.filterSearchInput.focus({ preventScroll: true });
  });
}

function setupResponsiveShell() {
  els.sidebarCollapseBtn.addEventListener("click", () => {
    setDesktopSidebarCollapsed(!state.desktopSidebarCollapsed);
  });
  els.mobileSidebarToggle.addEventListener("click", () => {
    setMobileSidebarOpen(!state.mobileSidebarOpen);
  });
  els.sidebarCloseBtn.addEventListener("click", () => {
    setMobileSidebarOpen(false);
  });
  els.sidebarBackdrop.addEventListener("click", () => {
    setMobileSidebarOpen(false);
  });

  const handleViewportChange = () => {
    if (!isMobileLayout()) state.mobileSidebarOpen = false;
    applySidebarLayoutState();
  };

  if (mobileLayoutQuery) {
    if (typeof mobileLayoutQuery.addEventListener === "function") {
      mobileLayoutQuery.addEventListener("change", handleViewportChange);
    } else if (typeof mobileLayoutQuery.addListener === "function") {
      mobileLayoutQuery.addListener(handleViewportChange);
    }
  } else {
    window.addEventListener("resize", handleViewportChange);
  }
  window.addEventListener("resize", keepActiveLeaderboardTabVisible);
  window.addEventListener("resize", fitDockedRunModal);
  window.addEventListener("scroll", fitDockedRunModal, { passive: true });

  document.addEventListener("keydown", (event) => {
    if (event.key !== "Escape" || event.defaultPrevented) {
      return;
    }
    const popover = document.activeElement?.closest(".dashboard-popover[open]")
      || document.querySelector(".dashboard-popover[open]");
    if (popover) {
      popover.open = false;
      popover.querySelector("summary")?.focus({ preventScroll: true });
    } else if (state.mobileSidebarOpen) {
      setMobileSidebarOpen(false);
    }
  });

  document.addEventListener("pointerdown", (event) => {
    document.querySelectorAll(".dashboard-popover[open]").forEach((popover) => {
      if (!popover.contains(event.target)) popover.open = false;
    });
  });

  handleViewportChange();
  updateMobileFilterSummary();
}

function setupSourceControls() {
  function closeSourceMenu() {
    els.sourceMenu.open = false;
    els.sourceMenu.querySelector("summary").focus({ preventScroll: true });
  }
  els.btnOpenFolder.addEventListener("click", async () => {
    if (!supportsDirectoryPicker()) {
      renderError("Open Metrics Folder is not supported by this browser.", true);
      return;
    }
    try {
      closeSourceMenu();
      const handle = await window.showDirectoryPicker({ mode: "read" });
      state.activeDirectoryHandle = handle;
      state.activeFiles = [];
      await activateFolderSource(handle);
    } catch (error) {
      if (error && error.name === "AbortError") {
        return;
      }
      renderError(`Folder selection failed: ${error.message}`, true);
    }
  });

  els.reloadBtn.addEventListener("click", async () => {
    closeSourceMenu();
    if (state.sourceMode === "folder" && state.activeDirectoryHandle) {
      await activateFolderSource(state.activeDirectoryHandle);
      return;
    }
    if (state.sourceMode === "files" && state.activeFiles.length) {
      await activateFilesSource(state.activeFiles);
      return;
    }
    if (state.sourceMode === "server" || !isFileProtocol()) {
      await activateServerSource();
      return;
    }
    renderError("No active local source to reload. Choose Open Metrics Folder.", true);
  });

  if (els.shareUrlBtn) {
    els.shareUrlBtn.addEventListener("click", () => {
      copyShareUrl();
    });
  }
}

function getMetricValueForRun(run, key) {
  if (key === "estimated_cost_usd") return run.estimatedCostUsd;
  if (key === "accuracy") return run.accuracy;
  if (key === "cohen_kappa") return run.cohenKappa;
  if (key === "repeat_alpha") {
    const agreement = getRepeatAgreementForRun(run);
    return agreement ? agreement.alphaNominal : null;
  }
  if (key === "macro_f1") return run.macroF1;
  if (key === "macro_precision") return run.macroPrecision;
  if (key === "macro_recall") return run.macroRecall;
  if (key === "calibration_ece") return run.calibrationEce;
  return null;
}

function isPercentMetric(metricKey) {
  return PERCENT_METRIC_KEYS.has(metricKey);
}

function resolveLeaderboardBarMax(metricKey, values) {
  if (metricKey === "cohen_kappa" || metricKey === "repeat_alpha") {
    return 1;
  }
  if (isPercentMetric(metricKey)) {
    return 100;
  }
  const finiteValues = (values || []).filter((value) => typeof value === "number" && Number.isFinite(value));
  if (!finiteValues.length) {
    return 1;
  }
  return Math.max(...finiteValues, 1);
}

function normalizeLeaderboardBarPosition(metricKey, value, max) {
  if (!Number.isFinite(value)) return 0;
  if (metricKey === "cohen_kappa") {
    return (Math.max(-1, Math.min(1, value)) + 1) / 2;
  }
  return max > 0 ? Math.max(0, Math.min(1, value / max)) : 0;
}

function formatMetric(metricKey, value, digits = null, suffix = "") {
  if (value === null || value === undefined || Number.isNaN(value)) {
    return "N/A";
  }
  if (metricKey === "estimated_cost_usd") {
    return formatUsd(value);
  }
  // Agreement coefficients near 1 need a third decimal to stay distinguishable.
  const percent = isPercentMetric(metricKey);
  return `${formatFixed(value, digits ?? (percent ? 2 : 3))}${percent ? "%" : ""}${suffix}`;
}

function getRunSampleSize(run) {
  const candidates = [run.totalExamples, run.predictionCount, run.truthLabelCount];
  for (const value of candidates) {
    if (typeof value === "number" && Number.isFinite(value) && value > 1) {
      return value;
    }
  }
  return null;
}

function computeApproximateCi95(metricValue, sampleSize) {
  if (typeof metricValue !== "number" || !Number.isFinite(metricValue)) {
    return null;
  }
  if (typeof sampleSize !== "number" || !Number.isFinite(sampleSize) || sampleSize <= 1) {
    return null;
  }
  const p = Math.max(0, Math.min(1, metricValue / 100));
  const standardError = Math.sqrt((p * (1 - p)) / sampleSize);
  const margin = 1.96 * standardError * 100;
  return {
    low: Math.max(0, metricValue - margin),
    high: Math.min(100, metricValue + margin),
    sampleSize,
  };
}

function getRunMetricConfidence(run, metricKey) {
  if (!supportsApproximateCi(metricKey)) {
    return null;
  }
  const metricValue = getMetricValueForRun(run, metricKey);
  const sampleSize = getRunSampleSize(run);
  return computeApproximateCi95(metricValue, sampleSize);
}

function combineApproximateConfidenceRows(ciRows, meanValue) {
  const validRows = (Array.isArray(ciRows) ? ciRows : []).filter(
    (row) => row && typeof row.low === "number" && typeof row.high === "number"
  );
  if (!validRows.length || typeof meanValue !== "number" || !Number.isFinite(meanValue)) {
    return null;
  }
  const standardErrorsSquared = validRows.map((ci) => {
    const margin = (ci.high - ci.low) / 2;
    const sePercent = margin / 1.96;
    const se = sePercent / 100;
    return se * se;
  });
  const meanSe = Math.sqrt(standardErrorsSquared.reduce((sum, value) => sum + value, 0)) / validRows.length;
  const margin = 1.96 * meanSe * 100;
  return {
    low: Math.max(0, meanValue - margin),
    high: Math.min(100, meanValue + margin),
    sampleSize: validRows.reduce((sum, ci) => sum + (ci.sampleSize || 0), 0),
  };
}

function getMeanMetricConfidence(runs, metricKey, meanValue) {
  if (!supportsApproximateCi(metricKey)) {
    return null;
  }
  return combineApproximateConfidenceRows(
    runs.map((run) => getRunMetricConfidence(run, metricKey)),
    meanValue
  );
}

function averageFiniteNumbers(values) {
  const numeric = (Array.isArray(values) ? values : []).filter(
    (value) => typeof value === "number" && Number.isFinite(value)
  );
  if (!numeric.length) {
    return null;
  }
  return numeric.reduce((sum, value) => sum + value, 0) / numeric.length;
}

function buildBalancedGroupAggregate(items, options = {}) {
  const source = Array.isArray(items) ? items : [];
  const getUnitKey = typeof options.getUnitKey === "function" ? options.getUnitKey : () => "";
  const getMetricValue = typeof options.getMetricValue === "function" ? options.getMetricValue : () => null;
  const getPriceValue = typeof options.getPriceValue === "function" ? options.getPriceValue : null;
  const getConfidenceRows =
    typeof options.getConfidenceRows === "function" ? options.getConfidenceRows : null;
  const aggregate = metricsAggregationApi
    ? metricsAggregationApi.buildBalancedAggregate(source, {
        getUnitKey,
        getMetricValue,
        getPriceValue,
      })
    : (() => {
        const fallbackUnits = new Map();
        source.forEach((item) => {
          const unitKey = asTrimmedString(getUnitKey(item));
          if (!fallbackUnits.has(unitKey)) {
            fallbackUnits.set(unitKey, []);
          }
          fallbackUnits.get(unitKey).push(item);
        });
        const units = Array.from(fallbackUnits.entries()).map(([key, unitItems]) => ({
          key,
          items: unitItems,
          metricValue: averageFiniteNumbers(unitItems.map((item) => getMetricValue(item))),
          priceValue: getPriceValue ? averageFiniteNumbers(unitItems.map((item) => getPriceValue(item))) : null,
        }));
        return {
          units,
          metricValue: averageFiniteNumbers(units.map((unit) => unit.metricValue)),
          priceValue: getPriceValue ? averageFiniteNumbers(units.map((unit) => unit.priceValue)) : null,
          unitCount: units.length,
          pricedUnitCount: units.filter((unit) => typeof unit.priceValue === "number" && Number.isFinite(unit.priceValue))
            .length,
          itemCount: source.length,
        };
      })();

  const units = aggregate.units.map((unit) => {
    const ciRows = getConfidenceRows ? getConfidenceRows(unit.items) : [];
    return {
      ...unit,
      ci: combineApproximateConfidenceRows(ciRows, unit.metricValue),
    };
  });

  return {
    ...aggregate,
    units,
    ci: combineApproximateConfidenceRows(
      units.map((unit) => unit.ci),
      aggregate.metricValue
    ),
  };
}

function formatGroupedAggregateCount(itemCount, unitCount, singularLabel, pluralLabel) {
  const safeItemCount = typeof itemCount === "number" && Number.isFinite(itemCount) ? itemCount : 0;
  const safeUnitCount = typeof unitCount === "number" && Number.isFinite(unitCount) ? unitCount : 0;
  const unitLabel = safeUnitCount === 1 ? singularLabel : pluralLabel;
  const runLabel = safeItemCount === 1 ? "run" : "runs";
  if (safeItemCount === safeUnitCount) {
    return `${formatNum(safeUnitCount, 0)} ${unitLabel}`;
  }
  return `${formatNum(safeUnitCount, 0)} ${unitLabel}, ${formatNum(safeItemCount, 0)} ${runLabel}`;
}

function formatCiRange(ci) {
  if (!ci) {
    return "";
  }
  return ` | CI ${formatFixed(ci.low, 2)}–${formatFixed(ci.high, 2)}%`;
}

function quantileSorted(sortedValues, q) {
  if (!Array.isArray(sortedValues) || !sortedValues.length) {
    return null;
  }
  const clampedQ = Math.max(0, Math.min(1, q));
  const index = (sortedValues.length - 1) * clampedQ;
  const lowIndex = Math.floor(index);
  const highIndex = Math.ceil(index);
  const lowValue = sortedValues[lowIndex];
  const highValue = sortedValues[highIndex];
  if (lowIndex === highIndex) {
    return lowValue;
  }
  const weight = index - lowIndex;
  return lowValue + (highValue - lowValue) * weight;
}

function getDistributionStats(values) {
  const numeric = (values || [])
    .filter((value) => typeof value === "number" && Number.isFinite(value))
    .sort((a, b) => a - b);
  if (!numeric.length) {
    return null;
  }
  return {
    min: numeric[0],
    q1: quantileSorted(numeric, 0.25),
    median: quantileSorted(numeric, 0.5),
    q3: quantileSorted(numeric, 0.75),
    max: numeric[numeric.length - 1],
    values: numeric,
  };
}

function getMatchingRuns(options = {}) {
  const selectedTasks = state.selectedTasks;
  const selectedTags = state.selectedTags;
  const activeTimeRanges = getActiveTimeRanges();
  const excludeTemperatureOverrides = options.includeTemperatureOverrides !== true && !hasSelectedTemperatureTag();
  return state.runs.filter((run) => {
    if (excludeTemperatureOverrides && isTemperatureOverrideRun(run)) {
      return false;
    }
    if (options.ignoreTasks !== true && !isAllSelected(selectedTasks) && !selectedTasks.includes(run.task)) {
      return false;
    }
    if (!matchesModelFilters(run, options)) {
      return false;
    }
    if (options.ignoreTags !== true && !isAllSelected(selectedTags)) {
      const runTags = Array.isArray(run.tags) ? run.tags : [];
      if (!runTags.some((tag) => selectedTags.includes(tag))) {
        return false;
      }
    }
    if (options.ignoreAccuracy !== true && state.hideNoAccuracy && run.accuracy === null) {
      return false;
    }
    if (activeTimeRanges.length) {
      const runTs = parseRunTimestampMs(run);
      if (!Number.isFinite(runTs)) {
        return false;
      }
      const matchesRange = activeTimeRanges.some((range) => {
        if (range.fromMs !== null && runTs < range.fromMs) {
          return false;
        }
        if (range.toMs !== null && runTs > range.toMs) {
          return false;
        }
        return true;
      });
      if (!matchesRange) {
        return false;
      }
    }
    return true;
  });
}

function getFilteredRuns(options = {}) {
  const runs = getMatchingRuns(options);
  runs.sort((a, b) => {
    const primary = compareMetricNumbers(getMetricValueForRun(a, state.sortBy), getMetricValueForRun(b, state.sortBy), state.sortBy);
    if (primary !== 0) return primary;
    const secondary = compareMetricNumbers(getMetricValueForRun(a, "macro_f1"), getMetricValueForRun(b, "macro_f1"), "macro_f1");
    if (secondary !== 0) return secondary;
    return parseRunTimestampMs(b) - parseRunTimestampMs(a);
  });

  return runs;
}

function getAvailableFilterRuns(options) {
  // An inspectable run can make a choice available even when comparisons omit it.
  return getMatchingRuns({ ...options, includeTemperatureOverrides: true });
}

function groupRunsBy(runs, key) {
  const groups = new Map();
  for (const run of runs) {
    if (!groups.has(run[key])) groups.set(run[key], []);
    groups.get(run[key]).push(run);
  }
  return groups;
}

function formatNum(value, digits = 2) {
  if (value === null || value === undefined || Number.isNaN(value)) return "N/A";
  return Number(value).toLocaleString(undefined, {
    maximumFractionDigits: digits,
    minimumFractionDigits: 0,
  });
}

function formatFixed(value, digits) {
  return Number(value).toLocaleString(undefined, { minimumFractionDigits: digits, maximumFractionDigits: digits });
}

function renderLeaderboardView(panel, runs) {
  switch (state.leaderboardTab) {
    case "custom": renderCustomLeaderboard(panel, runs); return;
    case "scatter": renderLeaderboardScatter(panel, runs); return;
    case "table": renderLeaderboardMetricsTable(panel, runs); return;
    case "radar": renderRadarPanel(panel, runs); return;
    case "agreement": renderAgreement(panel, runs); return;
  }
  if (state.leaderboardChartBestByTask) renderBestByTask(panel, runs);
  else if (state.leaderboardModelLayout === "chart") renderLeaderboardChart(panel, runs);
  else if (state.leaderboardChartGroupBy === "task") renderTaskLeaderboard(panel, runs);
  else if (state.leaderboardChartGroupBy === "none") renderRunLeaderboard(panel, runs);
  else renderModelLeaderboard(panel, runs);
}

function formatUsd(value) {
  if (value === null || value === undefined || Number.isNaN(value)) {
    return "N/A";
  }
  return `$${Number(value).toLocaleString(undefined, {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  })}`;
}

function formatDetailedUsd(value) {
  const numeric = safeNum(value);
  if (numeric === null) {
    return "N/A";
  }
  return `$${numeric.toLocaleString(undefined, {
    minimumFractionDigits: 2,
    maximumFractionDigits: 10,
  })}`;
}

function formatDurationHuman(totalSeconds) {
  const numericSeconds = Number(totalSeconds);
  if (!Number.isFinite(numericSeconds)) {
    return "N/A";
  }
  const secondsInt = Math.round(Math.max(0, numericSeconds));
  const days = Math.floor(secondsInt / 86400);
  let remainder = secondsInt % 86400;
  const hours = Math.floor(remainder / 3600);
  remainder %= 3600;
  const minutes = Math.floor(remainder / 60);
  const seconds = remainder % 60;
  const pad2 = (value) => String(value).padStart(2, "0");

  if (days > 0) {
    return `${days}d ${pad2(hours)}h ${pad2(minutes)}m ${pad2(seconds)}s`;
  }
  if (hours > 0) {
    return `${hours}h ${pad2(minutes)}m ${pad2(seconds)}s`;
  }
  if (minutes > 0) {
    return `${minutes}m ${pad2(seconds)}s`;
  }
  return `${seconds}s`;
}

function formatRunRuntime(run) {
  if (run && run.overallTimeHuman) {
    return run.overallTimeHuman;
  }
  return formatDurationHuman(run ? run.overallTimeSeconds : null);
}

function formatTs(ts) {
  const ms = parseTimestampToMs(ts);
  if (!Number.isFinite(ms)) return "N/A";
  return new Date(ms).toLocaleString();
}

function formatDateOnly(ts) {
  const ms = parseTimestampToMs(ts);
  if (!Number.isFinite(ms)) return "N/A";
  return new Date(ms).toLocaleDateString(getPreferredLocales(), { day: "numeric", month: "short", year: "numeric" });
}

function setSourceControlsDisabled(disabled) {
  [els.btnOpenFolder, els.reloadBtn].forEach((button) => {
    if (!button) {
      return;
    }

    if (disabled) {
      button.dataset.wasDisabledBeforeLoad = button.disabled ? "true" : "false";
      button.disabled = true;
      return;
    }

    if (button.dataset.wasDisabledBeforeLoad !== "true") {
      button.disabled = false;
    }
    delete button.dataset.wasDisabledBeforeLoad;
  });
}

function setLoadingState(isLoading, message = "") {
  state.isLoading = Boolean(isLoading);
  state.loadingMessage = state.isLoading ? String(message || "").trim() : "";
  if (!state.isLoading) {
    state.loadingProgressCurrent = 0;
    state.loadingProgressTotal = 0;
  }

  if (els.main) {
    els.main.setAttribute("aria-busy", state.isLoading ? "true" : "false");
  }

  setSourceControlsDisabled(state.isLoading);

  if (!els.loadingNotice || !els.loadingNoticeMessage) {
    return;
  }

  if (state.isLoading) {
    els.loadingNoticeMessage.textContent = state.loadingMessage || "Loading metrics data...";
    els.loadingNotice.hidden = false;
  } else {
    els.loadingNotice.hidden = true;
    els.loadingNoticeMessage.textContent = "Loading metrics data...";
  }

  renderLoadingProgress();
}

function renderLoadingProgress() {
  if (
    !els.loadingProgress ||
    !els.loadingProgressLabel ||
    !els.loadingProgressPercent ||
    !els.loadingProgressTrack ||
    !els.loadingProgressFill
  ) {
    return;
  }

  const total = Number.isFinite(state.loadingProgressTotal) ? Math.max(0, state.loadingProgressTotal) : 0;
  const current = Number.isFinite(state.loadingProgressCurrent)
    ? Math.max(0, Math.min(state.loadingProgressCurrent, total))
    : 0;

  if (!state.isLoading || total <= 0) {
    els.loadingProgress.hidden = true;
    els.loadingProgressLabel.textContent = "0 / 0 files";
    els.loadingProgressPercent.textContent = "0%";
    els.loadingProgressTrack.setAttribute("aria-valuemax", "0");
    els.loadingProgressTrack.setAttribute("aria-valuenow", "0");
    els.loadingProgressTrack.setAttribute("aria-valuetext", "0 of 0 metric files processed");
    els.loadingProgressFill.style.width = "0%";
    return;
  }

  const percent = Math.round((current / total) * 100);
  els.loadingProgress.hidden = false;
  els.loadingProgressLabel.textContent = `${formatNum(current, 0)} / ${formatNum(total, 0)} files`;
  els.loadingProgressPercent.textContent = `${percent}%`;
  els.loadingProgressTrack.setAttribute("aria-valuemax", String(total));
  els.loadingProgressTrack.setAttribute("aria-valuenow", String(current));
  els.loadingProgressTrack.setAttribute(
    "aria-valuetext",
    `${formatNum(current, 0)} of ${formatNum(total, 0)} metric files processed`
  );
  els.loadingProgressFill.style.width = `${percent}%`;
}

function setLoadingProgress(current, total) {
  state.loadingProgressCurrent = Number.isFinite(current) ? current : 0;
  state.loadingProgressTotal = Number.isFinite(total) ? total : 0;
  renderLoadingProgress();
}

function waitForNextPaint() {
  return new Promise((resolve) => {
    if (typeof window.requestAnimationFrame === "function") {
      window.requestAnimationFrame(() => resolve());
      return;
    }
    window.setTimeout(resolve, 0);
  });
}

async function runWithLoadingNotice(message, loader) {
  const normalizedMessage = String(message || "").trim() || "Loading metrics data...";
  els.sourceMessage.hidden = true;
  setLoadingState(true, normalizedMessage);
  await waitForNextPaint();
  try {
    return await loader(
      (current, total) => setLoadingProgress(current, total),
      (status) => {
        state.loadingMessage = status;
        if (els.loadingNoticeMessage) els.loadingNoticeMessage.textContent = status;
      }
    );
  } finally {
    setLoadingState(false);
  }
}

function sortFilterChoices(choices, sortKey) {
  return choices.sort((a, b) => {
    const countOrder = sortKey === "name" ? 0 : b[sortKey] - a[sortKey];
    return countOrder || a.label.localeCompare(b.label);
  });
}

function setPickerCount(element, available, total, selected, noun) {
  const text = available === total ? formatNum(total, 0) : `${formatNum(available, 0)} of ${formatNum(total, 0)}`;
  if (element.textContent !== text) element.textContent = text;
  element.title = `${text} ${noun} available${selected ? `, ${selected} selected` : ""}`;
}

function renderTaskControls() {
  state.selectedTasks = uniqueNonEmptyStrings(state.selectedTasks.map(normalizeDashboardTaskName));
  const allowedTasks = state.leaderboardTab === "custom"
    ? uniqueNonEmptyStrings([...state.tasks, ...state.selectedTasks]) : state.tasks;
  state.selectedTasks = sanitizeSelections(state.selectedTasks, allowedTasks);
  const matches = getFilterSearchMatches(allowedTasks);
  const runsByTask = groupRunsBy(getAvailableFilterRuns({ ignoreTasks: true }), "task");
  const selected = new Set(state.selectedTasks);
  const visibleTasks = allowedTasks.filter((task) => matches.has(task) || selected.has(task));
  const descriptions = new Map();
  state.runs.forEach((run) => {
    const description = asTrimmedString(run.taskDescription);
    if (description && !descriptions.has(run.task)) {
      descriptions.set(run.task, description);
    }
  });
  const choices = visibleTasks.map((task) => {
    const { runCount, covered } = countFilterRuns(runsByTask.get(task) || [], "model");
    const bar = document.createElement("i");
    bar.style.width = `${state.models.length ? covered.size / state.models.length * 100 : 0}%`;
    return {
      key: task, value: task, label: task, title: descriptions.get(task),
      checked: selected.has(task), runCount, coverageCount: covered.size, chart: [bar],
    };
  });
  renderFilterChoices(els.taskChoices, sortFilterChoices(choices, state.taskPickerSort), "model");
  const availableCount = [...matches].filter((task) => runsByTask.has(task)).length;
  setPickerCount(els.taskPickerCount, availableCount, allowedTasks.length, selected.size, "tasks");
  els.clearTaskSelection.hidden = selected.size === 0;
  els.noTaskChoices.hidden = visibleTasks.length > 0;
  return matches.size;
}

function renderModelControls() {
  state.selectedModels = sanitizeSelections(state.selectedModels, state.models);
  const { producers, providers, openWeightsOnly } = state.modelFilters;
  const grouping = state.modelPickerGroup;
  const byProvider = grouping === "provider";
  const query = normalizeFilterSearchQuery(state.filterSearchQuery);
  const contains = (text) => normalizeFilterSearchQuery(text).includes(query);
  const available = getAvailableFilterRuns({ ignoreModels: true, ignoreProducers: true, ignoreProviders: byProvider });
  const availableByModel = groupRunsBy(available, "model");
  const allByModel = groupRunsBy(state.runs, "model");
  const producerLabel = (model) => state.modelProducers.get(model) || "Unknown producer";

  const createModelChoice = (model, runs, prefix) => {
    const { runCount, covered } = countFilterRuns(runs, "task");
    const recorded = new Set((allByModel.get(model) || []).map((run) => run.task));
    const chart = state.tasks.length > 16 ? [document.createElement("i")] : state.tasks.map((task) => {
      const cell = document.createElement("i");
      cell.className = covered.has(task) ? "is-covered" : recorded.has(task) ? "is-recorded" : "";
      return cell;
    });
    if (state.tasks.length > 16) chart[0].style.width = `${covered.size / state.tasks.length * 100}%`;
    return {
      key: `${prefix}model:${model}`, value: model, label: model,
      title: `${model}, ${producerLabel(model)}${covered.size ? `. Tasks: ${[...covered].sort((a, b) => a.localeCompare(b)).join(", ")}` : ""}`,
      checked: isModelTicked(model), runCount, coverageCount: covered.size, chart, mark: createSidebarModelMark(model),
    };
  };

  let choices;
  if (grouping === "none") {
    choices = sortFilterChoices(state.models
      .filter((model) => contains(`${model} ${producerLabel(model)}`) || isModelTicked(model))
      .map((model) => createModelChoice(model, availableByModel.get(model) || [], "")), state.modelPickerSort);
  } else {
    const facetKey = byProvider ? "apiProvider" : "modelProducer";
    const facets = byProvider ? state.modelFacetOptions.providers : state.modelFacetOptions.producers;
    const allByFacet = groupRunsBy(state.runs, facetKey);
    const availableByFacet = groupRunsBy(available, facetKey);
    const groups = facets.map((value) => {
      const label = byProvider ? providerLabel(value) : value;
      const runs = groupRunsBy(availableByFacet.get(value) || [], "model");
      const members = [...groupRunsBy(allByFacet.get(value) || [], "model").keys()];
      const checked = (byProvider ? providers : producers).includes(value);
      const visible = members.filter((model) => contains(label) || contains(`${model} ${producerLabel(model)}`));
      const { runCount, covered } = countFilterRuns(availableByFacet.get(value) || [], "task");
      const key = `${grouping}:${value}`;
      const expanded = Boolean(query) || state.expandedModelGroups.has(key);
      return {
        group: grouping, key, value, label, members: members.length, expanded, checked,
        partlyChecked: !checked && !byProvider && members.some(isModelTicked),
        runCount, coverageCount: covered.size, visible, mark: byProvider ? null : createSidebarProducerMark(value),
        children: expanded ? sortFilterChoices(visible.map((model) => createModelChoice(model, runs.get(model) || [], `${key}|`)), state.modelPickerSort) : [],
      };
    }).filter((group) => group.visible.length || group.checked || group.partlyChecked);
    choices = sortFilterChoices(groups, state.modelPickerSort).flatMap((group) => [group, ...group.children]);
  }
  els.modelChoices.classList.toggle("is-grouped", grouping !== "none");
  renderFilterChoices(els.modelChoices, choices, "task");
  els.modelGroupButtons.forEach((button) => button.setAttribute("aria-pressed", String(button.dataset.modelGroup === grouping)));
  els.openWeightsOnly.checked = openWeightsOnly;
  setFilterChoiceAvailability(els.openWeightsOnly, getAvailableFilterRuns({ ignoreOpenWeights: true }).some((run) => run.openWeights));

  const matches = state.models.filter((model) => contains(`${model} ${producerLabel(model)}`)
    || (byProvider && (allByModel.get(model) || []).some((run) => contains(providerLabel(run.apiProvider)))));
  const tickedCount = state.models.filter(isModelTicked).length;
  setPickerCount(els.modelPickerCount, matches.filter((model) => availableByModel.has(model)).length, state.models.length, tickedCount, "models");
  els.clearModelSelection.hidden = !(state.selectedModels.length || producers.length || providers.length);
  els.noModelChoices.hidden = choices.length > 0;
  return matches.length;
}

// Markers appear beside the names only while the scatter plot uses them.
function createSidebarModelMark(model) {
  if (!areModelMarksShown()) return null;
  const style = getModelSeriesStyle(model);
  return createSeriesMark({ ...style, hollow: state.scatterHollowModels.get(model) ?? (state.leaderboardChartTaskAdjusted && !style.covered) });
}

function createSidebarProducerMark(producer) {
  if (!areModelMarksShown()) return null;
  const swatch = document.createElement("span");
  swatch.className = "producer-swatch";
  swatch.style.background = getProducerColor(producer);
  return swatch;
}

function renderSidebarMarks() {
  els.modelChoices.querySelectorAll(".filter-choice").forEach((row) => {
    const box = row.querySelector("input");
    const mark = box.dataset.facet === "producer" ? createSidebarProducerMark(box.value)
      : box.dataset.facet ? null : createSidebarModelMark(box.value);
    row.querySelector(".filter-choice-mark").replaceChildren(...(mark ? [mark] : []));
  });
}

function renderActiveFilters() {
  const { producers, providers, openWeightsOnly } = state.modelFilters;
  const without = (values, value) => values.filter((entry) => entry !== value);
  const filters = [
    ...state.selectedTasks.map((task) => [task, () => setSelectedTasks(without(state.selectedTasks, task))]),
    ...producers.map((producer) => [producer, () => setModelSelection({ producers: without(producers, producer) })]),
    ...providers.map((provider) => [`via ${providerLabel(provider)}`, () => setModelSelection({ providers: without(providers, provider) })]),
    ...state.selectedModels.map((model) => [model, () => setSelectedModels(without(state.selectedModels, model))]),
    ...(openWeightsOnly ? [["Open weights", () => setModelFilters({ ...state.modelFilters, openWeightsOnly: false })]] : []),
    ...normalizeTimeRanges(state.timeRanges).flatMap((range, index) => isTimeRangeActive(range)
      ? [[formatTimeRangeSummary(range), () => removeTimeRange(index)]] : []),
    ...(state.hideNoAccuracy ? [["With accuracy", () => {
      state.hideNoAccuracy = false;
      persistUiState();
      render();
    }]] : []),
    ...state.selectedTags.map((tag) => [`#${tag}`, () => toggleTagSelection(tag)]),
  ];
  const visible = state.showAllActiveFilters || filters.length <= ACTIVE_FILTER_LIMIT + 1
    ? filters : filters.slice(0, ACTIVE_FILTER_LIMIT);
  const buttons = visible.map(([label, remove], index) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "active-filter";
    button.append(label, " ×");
    button.setAttribute("aria-label", `Remove filter ${label}`);
    button.addEventListener("click", () => {
      remove();
      const next = els.activeModelFilters.children;
      (next[Math.min(index, next.length - 1)] || els.taskPickerToggle).focus({ preventScroll: true });
    });
    return button;
  });
  if (visible.length < filters.length) {
    const more = document.createElement("button");
    more.type = "button";
    more.className = "active-filter-more";
    more.textContent = `+${filters.length - visible.length} more`;
    more.addEventListener("click", () => {
      state.showAllActiveFilters = true;
      renderActiveFilters();
      els.activeModelFilters.children[visible.length]?.focus({ preventScroll: true });
    });
    buttons.push(more);
  }
  if (filters.length <= ACTIVE_FILTER_LIMIT) state.showAllActiveFilters = false;
  els.activeModelFilters.replaceChildren(...buttons);
}

function renderRunFilterControls(availableCount) {
  setPickerCount(els.runPickerCount, availableCount, state.runs.length, 0, "runs");
  els.hideNoAccuracy.checked = state.hideNoAccuracy;
  setFilterChoiceAvailability(els.hideNoAccuracy, getAvailableFilterRuns({ ignoreAccuracy: true }).some((run) => run.accuracy !== null));
  renderTimeRangeControls();
}

function renderTagControls() {
  state.selectedTags = sanitizeSelections(state.selectedTags, state.tags);

  // Count every inspectable run, including temperature overrides retained in the
  // runs table. Comparison eligibility must not disable their filter chips.
  const counts = new Map();
  getAvailableFilterRuns({ ignoreTags: true }).forEach((run) => {
    (Array.isArray(run.tags) ? run.tags : []).forEach((tag) => counts.set(tag, (counts.get(tag) || 0) + 1));
  });
  const matches = getFilterSearchMatches(state.tags);
  const visible = state.tags.filter((tag) => matches.has(tag) || state.selectedTags.includes(tag));
  const focusedTag = els.tagChips.contains(document.activeElement) ? document.activeElement.dataset.tag : null;

  els.tagChips.replaceChildren(...visible.map((tag) => {
    const active = state.selectedTags.includes(tag);
    const count = counts.get(tag) || 0;
    const button = document.createElement("button");
    button.className = `chip${active ? " active" : ""}`;
    button.type = "button";
    button.dataset.tag = tag;
    const value = document.createElement("span");
    value.textContent = formatNum(count, 0);
    button.append(tag, " ", value);
    button.setAttribute("aria-pressed", String(active));
    button.disabled = count === 0 && !active;
    if (count === 0) button.title = "No runs match this tag with the current filters.";
    button.addEventListener("click", () => toggleTagSelection(tag));
    return button;
  }));
  if (focusedTag !== null) {
    [...els.tagChips.children].find((button) => button.dataset.tag === focusedTag)?.focus({ preventScroll: true });
  }
  const availableCount = [...matches].filter((tag) => counts.has(tag)).length;
  setPickerCount(els.tagPickerCount, availableCount, state.tags.length, state.selectedTags.length, "tags");
  els.clearTagSelection.hidden = state.selectedTags.length === 0;
  els.noTagChoices.hidden = visible.length > 0;
  return matches.size;
}

function renderComparisonSummary(runs) {
  const modelCount = new Set(runs.map((run) => run.model)).size;
  const taskCount = new Set(runs.map((run) => run.task)).size;
  const counts = [
    ["tasks", taskCount, state.tasks.length],
    ["models", modelCount, state.models.length],
    ["runs", runs.length, state.runs.length],
  ];
  counts.forEach(([key, current, total]) => {
    const value = els.heroSummary.querySelector(`[data-summary-key="${key}"] .comparison-summary-value`);
    value.querySelector("strong").textContent = formatNum(current, 0);
    // The total appears only when something is left out.
    value.querySelector("span").textContent = current === total ? "" : ` of ${formatNum(total, 0)}`;
  });
  const temperaturePolicy = state.leaderboardTab === "table" ? "All runs matching the sidebar filters, including explicit-temperature runs."
    : hasSelectedTemperatureTag()
    ? "Selected temperature tags include explicit-temperature runs in comparisons."
    : "Explicit-temperature runs are excluded from comparisons unless a temperature tag is selected.";
  els.heroSummary.title = `Current view / all loaded metrics. ${temperaturePolicy}`;
}

// Compact controls shared by every view. A control rebuilt while it has focus
// keeps it (see renderLeaderboard).
function createViewOption(key, label, checked, onChange, title = "") {
  const wrap = document.createElement("label");
  wrap.className = "view-option checkbox";
  if (title) wrap.title = title;
  const input = document.createElement("input");
  input.type = "checkbox";
  input.className = `${key}-toggle`;
  input.dataset.viewControl = key;
  input.checked = checked;
  input.addEventListener("change", () => onChange(input.checked));
  const text = document.createElement("span");
  text.textContent = label;
  wrap.append(input, text);
  return wrap;
}

function createViewSelect(key, label, options, value, onChange) {
  const wrap = document.createElement("label");
  wrap.className = "field view-select";
  const text = document.createElement("span");
  text.textContent = label;
  const select = document.createElement("select");
  select.id = key;
  select.dataset.viewControl = key;
  Object.entries(options).forEach(([optionValue, name]) => select.add(new Option(name, optionValue)));
  select.value = value;
  select.addEventListener("change", () => onChange(select.value));
  wrap.append(text, select);
  return wrap;
}

function createViewAction(key, label, onClick) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = `btn ${key}`;
  button.dataset.viewControl = key;
  button.textContent = label;
  button.addEventListener("click", onClick);
  return button;
}

function getMetricPhrase(metricKey) {
  return METRIC_PHRASES[metricKey] || METRIC_LABELS[metricKey] || metricKey;
}

function getViewTitle() {
  const metric = getMetricPhrase(state.sortBy);
  switch (state.leaderboardTab) {
    case "table": return "Runs";
    case "custom": return "Custom weights";
    case "agreement": return "Agreement between models";
    case "radar": return `${RADAR_AXIS_LABELS[state.radarAxis] || "Task"} profiles by ${metric}`;
    case "scatter": return `${metric[0].toUpperCase()}${metric.slice(1)} against ${SCATTER_AXES[getScatterAxisKey()].phrase}`;
    default:
      if (state.leaderboardChartBestByTask) return `Best run per task by ${metric}`;
      return `${{ task: "Tasks", none: "Runs" }[state.leaderboardChartGroupBy] || "Models"} by ${metric}`;
  }
}

function renderCollapseAllAction() {
  if (!state.expandedLeaderboardGroups.size) return;
  els.viewActions.append(createViewAction("collapse-all", "Collapse all", () => {
    state.expandedLeaderboardGroups.clear();
    renderLeaderboard(state.filtered);
  }));
}

function createBarRow(
  label,
  value,
  max,
  formatter,
  colorClass,
  onClick,
  ci = null,
  insideBarText = "",
  options = {}
) {
  const node = els.barRowTemplate.content.firstElementChild.cloneNode(true);
  const labelEl = node.querySelector(".bar-label");
  const trackEl = node.querySelector(".bar-track");
  const fillEl = node.querySelector(".bar-fill");
  const valueEl = node.querySelector(".bar-value");
  const labelText = asTrimmedString(label);
  const labelSuffix = asTrimmedString(options.labelSuffix);
  const metricKey = asTrimmedString(options.metricKey);
  labelEl.textContent = labelText;
  labelEl.title = `${labelText}${labelSuffix}`;

  const normalizeTrackPosition = (rawValue) => normalizeLeaderboardBarPosition(metricKey, rawValue, max);
  const ratio = normalizeTrackPosition(value);
  fillEl.style.width = `${ratio * 100}%`;

  const badges = Array.isArray(options.badges) ? options.badges : [];
  if (badges.length || labelSuffix) {
    labelEl.textContent = "";
    const textNode = document.createElement("span");
    textNode.className = "bar-label-text";
    textNode.textContent = labelText;
    labelEl.appendChild(textNode);
    if (labelSuffix) {
      const suffixNode = document.createElement("span");
      suffixNode.className = "bar-label-suffix";
      suffixNode.textContent = labelSuffix;
      labelEl.appendChild(suffixNode);
    }
  }
  if (badges.length) {
    const badgesWrap = document.createElement("span");
    badgesWrap.className = "bar-label-badges";
    badges.forEach((badge) => {
      const token = document.createElement("span");
      token.className = "bar-label-badge";
      token.textContent = badge.text;
      token.title = badge.title;
      badgesWrap.appendChild(token);
    });
    labelEl.appendChild(badgesWrap);
  }

  const referenceBand = options.referenceBand;
  if (
    referenceBand &&
    typeof referenceBand.low === "number" &&
    Number.isFinite(referenceBand.low) &&
    typeof referenceBand.high === "number" &&
    Number.isFinite(referenceBand.high) &&
    max > 0
  ) {
    const lowClamped = metricKey === "cohen_kappa"
      ? Math.max(-1, Math.min(1, referenceBand.low))
      : Math.max(0, Math.min(max, referenceBand.low));
    const highClamped = metricKey === "cohen_kappa"
      ? Math.max(lowClamped, Math.min(1, referenceBand.high))
      : Math.max(lowClamped, Math.min(max, referenceBand.high));
    const bandEl = document.createElement("span");
    bandEl.className = "bar-reference-band";
    const left = normalizeTrackPosition(lowClamped);
    const right = normalizeTrackPosition(highClamped);
    bandEl.style.left = `${left * 100}%`;
    bandEl.style.width = `${Math.max((right - left) * 100, 0.8)}%`;
    bandEl.title = `Grouped IQR ${formatMetric(metricKey, lowClamped)}-${formatMetric(metricKey, highClamped)}`;
    trackEl.appendChild(bandEl);
  }

  const distribution = options.distribution;
  if (distribution && distribution.values && Array.isArray(distribution.values) && distribution.values.length && max > 0) {
    const distributionWrap = document.createElement("span");
    distributionWrap.className = "bar-distribution";
    const distributionItemLabel = asTrimmedString(distribution.itemLabel) || "runs";
    const stats = getDistributionStats(distribution.values);
    if (stats) {
      const lowClamped = metricKey === "cohen_kappa"
        ? Math.max(-1, Math.min(1, stats.min))
        : Math.max(0, Math.min(max, stats.min));
      const highClamped = metricKey === "cohen_kappa"
        ? Math.max(lowClamped, Math.min(1, stats.max))
        : Math.max(lowClamped, Math.min(max, stats.max));
      const whiskerEl = document.createElement("span");
      whiskerEl.className = "bar-distribution-whisker";
      const whiskerLeft = normalizeTrackPosition(lowClamped);
      const whiskerRight = normalizeTrackPosition(highClamped);
      whiskerEl.style.left = `${whiskerLeft * 100}%`;
      whiskerEl.style.width = `${Math.max((whiskerRight - whiskerLeft) * 100, 0.5)}%`;
      distributionWrap.appendChild(whiskerEl);

      const q1Clamped = metricKey === "cohen_kappa"
        ? Math.max(-1, Math.min(1, stats.q1))
        : Math.max(0, Math.min(max, stats.q1));
      const q3Clamped = metricKey === "cohen_kappa"
        ? Math.max(q1Clamped, Math.min(1, stats.q3))
        : Math.max(q1Clamped, Math.min(max, stats.q3));
      const boxEl = document.createElement("span");
      boxEl.className = "bar-distribution-box";
      const boxLeft = normalizeTrackPosition(q1Clamped);
      const boxRight = normalizeTrackPosition(q3Clamped);
      boxEl.style.left = `${boxLeft * 100}%`;
      boxEl.style.width = `${Math.max((boxRight - boxLeft) * 100, 0.8)}%`;
      distributionWrap.appendChild(boxEl);

      const medianClamped = metricKey === "cohen_kappa"
        ? Math.max(-1, Math.min(1, stats.median))
        : Math.max(0, Math.min(max, stats.median));
      const medianEl = document.createElement("span");
      medianEl.className = "bar-distribution-median";
      medianEl.style.left = `${normalizeTrackPosition(medianClamped) * 100}%`;
      distributionWrap.appendChild(medianEl);

      stats.values.forEach((entryValue) => {
        const clamped = metricKey === "cohen_kappa"
          ? Math.max(-1, Math.min(1, entryValue))
          : Math.max(0, Math.min(max, entryValue));
        const tick = document.createElement("span");
        tick.className = "bar-distribution-tick";
        tick.style.left = `${normalizeTrackPosition(clamped) * 100}%`;
        distributionWrap.appendChild(tick);
      });
      distributionWrap.title = `${distributionItemLabel}: min ${formatMetric(metricKey, stats.min)}, median ${formatMetric(metricKey, stats.median)}, max ${formatMetric(metricKey, stats.max)}`;
      trackEl.appendChild(distributionWrap);
    }
  }

  const insideLabel = asTrimmedString(insideBarText);
  const trackBadges = Array.isArray(options.trackBadges)
    ? uniqueNonEmptyStrings(options.trackBadges.map((badge) => asTrimmedString(badge)))
    : [];
  if (insideLabel || trackBadges.length) {
    const trackLabel = document.createElement("span");
    trackLabel.className = "bar-track-label";
    const trackContent = document.createElement("span");
    trackContent.className = "bar-track-label-content";

    if (insideLabel) {
      const trackText = document.createElement("span");
      trackText.className = "bar-track-label-text";
      trackText.textContent = insideLabel;
      trackContent.appendChild(trackText);
    }

    if (trackBadges.length) {
      const badgesWrap = document.createElement("span");
      badgesWrap.className = "bar-track-label-badges";
      const trackBadgeColorMap = options.trackBadgeColorMap instanceof Map ? options.trackBadgeColorMap : new Map();
      trackBadges.forEach((badge) => {
        badgesWrap.appendChild(createHtmlTagBadge(badge, trackBadgeColorMap.get(badge), "tag-badge tag-badge-compact"));
      });
      trackContent.appendChild(badgesWrap);
    }

    trackLabel.appendChild(trackContent);
    trackLabel.title = [insideLabel, ...trackBadges].filter(Boolean).join(" | ");
    trackEl.classList.add("with-label");
    trackEl.appendChild(trackLabel);
  }

  if (ci && typeof ci.low === "number" && typeof ci.high === "number" && max > 0) {
    const lowClamped = metricKey === "cohen_kappa"
      ? Math.max(-1, Math.min(1, ci.low))
      : Math.max(0, Math.min(max, ci.low));
    const highClamped = metricKey === "cohen_kappa"
      ? Math.max(lowClamped, Math.min(1, ci.high))
      : Math.max(lowClamped, Math.min(max, ci.high));
    const ciRange = document.createElement("span");
    ciRange.className = "bar-ci-range";
    const left = normalizeTrackPosition(lowClamped);
    const right = normalizeTrackPosition(highClamped);
    ciRange.style.left = `${left * 100}%`;
    ciRange.style.width = `${Math.max((right - left) * 100, 0.6)}%`;
    ciRange.title = `95% CI ${formatMetric(metricKey, lowClamped)}-${formatMetric(metricKey, highClamped)}`;
    trackEl.appendChild(ciRange);
  }

  if (typeof onClick === "function") {
    node.classList.add("chart-clickable");
    if (options.runPath) node.dataset.runPath = options.runPath;
    node.tabIndex = 0;
    node.setAttribute("role", "button");
    node.addEventListener("click", onClick);
    node.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        onClick();
      }
    });
  }

  valueEl.textContent = formatter(value, ci);
  return node;
}

function getConcatenatedTaskLabel(runs) {
  const tasks = [...new Set((runs || []).map((run) => asTrimmedString(run.task)).filter(Boolean))].sort((a, b) =>
    a.localeCompare(b)
  );
  return tasks.join(" + ");
}

function getConcatenatedModelLabel(runs) {
  const models = [...new Set((runs || []).map((run) => getRunModelDisplayName(run)).filter(Boolean))].sort((a, b) =>
    a.localeCompare(b)
  );
  return models.join(" + ");
}

function getTopRunForMetric(runs, metricKey) {
  if (!Array.isArray(runs) || !runs.length) {
    return null;
  }
  const rankedRuns = [...runs].sort((a, b) => {
    const diff = compareMetricNumbers(getMetricValueForRun(a, metricKey), getMetricValueForRun(b, metricKey), metricKey);
    if (diff !== 0) {
      return diff;
    }
    return parseRunTimestampMs(b) - parseRunTimestampMs(a);
  });
  return rankedRuns[0] || null;
}

function getTaskGroupedTopRunLabel(runs, metricKey) {
  const topRun = getTopRunForMetric(runs, metricKey);
  if (!topRun) {
    return "";
  }
  const metricValue = getMetricValueForRun(topRun, metricKey);
  if (metricValue === null || metricValue === undefined || Number.isNaN(metricValue)) {
    return "";
  }
  const metricLabel = (METRIC_LABELS[metricKey] || metricKey).toLowerCase();
  return `top: ${getRunModelDisplayName(topRun)} (${metricLabel}: ${formatMetric(metricKey, metricValue)})`;
}

function shouldShowLeaderboardContextLabels() {
  if (state.leaderboardChartGroupBy === "task") {
    return !hasSingleModelSelection();
  }
  if (state.leaderboardChartGroupBy === "model") {
    return state.selectedTasks.length !== 1;
  }
  return true;
}

function setLeaderboardChartGroupBy(groupBy) {
  if (!LEADERBOARD_CHART_GROUP_BY_KEYS.has(groupBy) || state.leaderboardChartGroupBy === groupBy) {
    return;
  }
  state.leaderboardChartGroupBy = groupBy;
  persistUiState();
  renderLeaderboard(state.filtered);
}

function setLeaderboardScatterGroupBy(groupBy) {
  if (!LEADERBOARD_CHART_GROUP_BY_KEYS.has(groupBy) || state.leaderboardScatterGroupBy === groupBy) {
    return;
  }
  state.leaderboardScatterGroupBy = groupBy;
  persistUiState();
  renderLeaderboard(state.filtered);
}

function renderLeaderboardGroupSwitch() {
  const slot = els.leaderboardGroupSwitch;
  slot.replaceChildren();
  if (state.leaderboardTab === "chart" && !state.leaderboardChartBestByTask) {
    slot.append(createViewSelect("chartGroupSelect", "Group by", LEADERBOARD_CHART_GROUP_BY_LABELS,
      state.leaderboardChartGroupBy, setLeaderboardChartGroupBy));
  } else if (state.leaderboardTab === "scatter") {
    slot.append(
      createViewSelect("scatterAxisSelect", "Against",
        Object.fromEntries(Object.entries(SCATTER_AXES).map(([key, axis]) => [key, axis.label])), getScatterAxisKey(), setScatterAxis),
      createViewSelect("scatterPointsSelect", "Points", SCATTER_POINT_LABELS, state.leaderboardScatterGroupBy, setLeaderboardScatterGroupBy)
    );
  } else if (state.leaderboardTab === "radar") {
    slot.append(createTimeSeriesSegmentedControl("Radar grouping", ["task", "tag"].map((axis) => ({
      label: RADAR_AXIS_LABELS[axis], active: state.radarAxis === axis, onClick: () => setRadarAxis(axis),
    }))));
  }
  slot.hidden = !slot.childElementCount;
}

function keepActiveLeaderboardTabVisible() {
  const active = els.leaderboardTabs.querySelector(".active");
  if (!active) return;
  const bounds = els.leaderboardTabs.getBoundingClientRect();
  const tabBounds = active.getBoundingClientRect();
  if (tabBounds.right > bounds.right) els.leaderboardTabs.scrollLeft += tabBounds.right - bounds.right;
  if (tabBounds.left < bounds.left) els.leaderboardTabs.scrollLeft -= bounds.left - tabBounds.left;
}

function renderLeaderboardTabControls() {
  els.viewTitle.textContent = getViewTitle();
  renderLeaderboardGroupSwitch();
  els.leaderboardChartToggle.replaceChildren();
  els.viewActions.replaceChildren();
  els.viewFilters.replaceChildren();
  els.viewFilters.hidden = true;
  if (state.leaderboardTab === "chart") {
    renderChartTabControls(els.leaderboardChartToggle);
    renderCollapseAllAction();
  }
  const customActive = state.leaderboardTab === "custom";
  els.customLeaderboardToggle.hidden = state.leaderboardTab !== "chart" && !customActive;
  const customAction = customActive ? "Back to Leaderboard" : "Custom weights";
  els.customLeaderboardToggle.textContent = customAction;
  els.customLeaderboardToggle.title = customActive ? "" : "Build a leaderboard with your own task weights";
  els.customLeaderboardToggle.onclick = () => {
    setLeaderboardTab(customActive ? "chart" : "custom");
    els.customLeaderboardToggle.focus({ preventScroll: true });
  };
  els.customLeaderboardControls.hidden = !customActive;
  els.customLeaderboardControls.replaceChildren();
  const columnsOpen = Boolean(els.runTableColumns.querySelector("details")?.open);
  els.runTableColumns.hidden = state.leaderboardTab !== "table";
  els.runTableColumns.replaceChildren();
  if (state.leaderboardTab === "table") renderRunTableColumnPicker(els.runTableColumns, columnsOpen);
  els.leaderboardMethod.hidden = true;
  els.leaderboardMethod.replaceChildren();
  els.leaderboardMetricField.hidden = ["agreement", "custom", "table"].includes(state.leaderboardTab);

  const activeTab = customActive ? "chart" : state.leaderboardTab;
  const focusedTab = els.leaderboardTabs.contains(document.activeElement) ? document.activeElement.dataset.tab : null;
  els.leaderboardTabs.replaceChildren(...Object.entries(LEADERBOARD_TABS).map(([key, label]) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = `leaderboard-tab-btn${activeTab === key ? " active" : ""}`;
    button.dataset.tab = key;
    button.setAttribute("aria-pressed", String(activeTab === key));
    button.append(createIcon(key), label);
    button.addEventListener("click", () => setLeaderboardTab(key));
    return button;
  }));
  if (focusedTab) els.leaderboardTabs.querySelector(`[data-tab="${focusedTab}"]`)?.focus({ preventScroll: true });
  requestAnimationFrame(keepActiveLeaderboardTabVisible);
}

function appendTaskAdjustedMethodology(container, comparison, metricKey) {
  const method = document.createElement("p");
  method.textContent = `The ranking averages repeated eligible runs within each model and task. Two-way least-squares regression with model and task effects estimates missing scores on ${metricKey === "accuracy" ? "the logit scale (accuracy is clipped to 0.1–99.9% for fitting)" : "the original metric scale"}. Measured task means and estimates are averaged equally. Task labels are assumed to identify comparable benchmark variants.`;
  const uncertainty = document.createElement("p");
  uncertainty.textContent = "Prediction ranges for adjusted scores are the central 95% of joint predictive draws while holding measured scores fixed. Hover over a model to see its range. Estimates require at least two observed tasks, connected task coverage and residual degrees of freedom. Ranking requires at least half the included tasks (a minimum of two for a multi-task comparison).";
  const reference = document.createElement("p");
  reference.textContent = "The regression follows task, tag, date and model-facet filters and includes models outside the model-name selection. Known partial runs are excluded from the regression and remain in the observed scores. With no task selection, tasks with eligible scores define the comparison.";
  const taskList = document.createElement("p");
  taskList.textContent = `Included tasks (${comparison.tasks.length}) · ${comparison.tasks.join(" · ")}`;
  container.append(method, uncertainty, reference, taskList);
}

function renderTaskAdjustedOrderNotes(container, comparison, entries, metricKey) {
  const taskCount = comparison.tasks.length;
  const rankedCount = entries.filter((entry) => entry.adjustment?.ranked).length;
  const heading = document.createElement("p");
  heading.className = "task-adjusted-heading";
  const title = document.createElement("strong");
  title.textContent = `Task-adjusted ${METRIC_LABELS[metricKey]} order`;
  heading.appendChild(title);
  heading.append(` · ${taskCount} equally weighted ${taskCount === 1 ? "task" : "tasks"} · ${rankedCount} ranked · ${entries.length - rankedCount} unranked`);
  container.appendChild(heading);

  const note = document.createElement("p");
  note.className = "leaderboard-ci-note muted";
  note.textContent = `Bars and first values show observed scores. Ranked rows use adjusted scores (${isLowerBetterMetric(metricKey) ? "lowest first" : "highest first"}).`;
  if (taskCount > 1) {
    note.textContent += ` Ranking requires at least ${comparison.minimumObservedTasks} of ${taskCount} eligible tasks.`;
  }
  container.appendChild(note);

  const methodology = document.createElement("details");
  methodology.className = "task-adjusted-method";
  const methodSummary = document.createElement("summary");
  methodSummary.textContent = "Ranking method and included tasks";
  methodology.appendChild(methodSummary);
  appendTaskAdjustedMethodology(methodology, comparison, metricKey);
  container.appendChild(methodology);
}

function getTaskAdjustmentDetails(adjustment, metricKey) {
  const details = [];
  if (adjustment?.predictionRange) {
    details.push(`95% prediction range ${formatInterval(metricKey, adjustment.predictionRange)}`);
  }
  if (adjustment?.reason) {
    details.push(adjustment.reason);
  } else if (!adjustment) {
    details.push("No eligible completed scores for the regression");
  }
  return details;
}

function appendTaskAdjustedScore(bar, adjustment, taskCount, metricKey, rank) {
  const coverage = taskCount ? `${adjustment?.observedTaskCount ?? 0}/${taskCount} eligible` : "No eligible tasks";
  const score = adjustment?.score;
  const estimatedScore = Number.isFinite(score) ? `Adjusted ${formatMetric(metricKey, score)}` : "";
  const annotation = document.createElement("span");
  annotation.className = `task-adjusted-score${rank === null ? "" : " is-ranked"}`;
  annotation.textContent = [rank === null ? "" : `#${rank}`, estimatedScore, coverage, rank === null ? "unranked" : ""].filter(Boolean).join(" · ");

  const details = getTaskAdjustmentDetails(adjustment, metricKey);
  annotation.title = [annotation.textContent, ...details].join(". ");
  bar.querySelector(".bar-value").appendChild(annotation);
  return details.length ? details.join(". ") : "";
}

function getLeaderboardTaskAdjustment(metricKey) {
  if (!state.leaderboardChartTaskAdjusted || !metricsAggregationApi?.buildTaskAdjustedComparison) return null;
  // Model-name selections change the visible rows while keeping the comparison basis.
  return metricsAggregationApi.buildTaskAdjustedComparison(getMatchingRuns({ ignoreModels: true }), {
    metricKey,
    taskNames: state.selectedTasks,
    getMetricValue: (run) => getMetricValueForRun(run, metricKey),
  });
}

function getLeaderboardModelLabel(run, groupRuns) {
  const sharedSuffix = getSharedRunEffortSuffix(groupRuns);
  return sharedSuffix ? `${run.model} ${sharedSuffix}` : run.model;
}

function buildModelLeaderboardRows(runs, comparison, metricKey) {
  const groups = new Map();
  const adjustments = new Map((comparison?.rows ?? []).map((row) => [row.model, row]));
  for (const run of runs) {
    if (!groups.has(run.model)) groups.set(run.model, []);
    groups.get(run.model).push(run);
  }
  const rows = Array.from(groups.entries(), ([model, modelRuns], index) => {
    const sortedRuns = [...modelRuns].sort((a, b) =>
      compareMetricNumbers(getMetricValueForRun(a, metricKey), getMetricValueForRun(b, metricKey), metricKey)
      || parseRunTimestampMs(b) - parseRunTimestampMs(a)
    );
    const scoredRuns = sortedRuns.filter((run) => Number.isFinite(getMetricValueForRun(run, metricKey)));
    const aggregate = buildBalancedGroupAggregate(scoredRuns, {
      getUnitKey: (run) => asTrimmedString(run.task) || "Unknown task",
      getMetricValue: (run) => getMetricValueForRun(run, metricKey),
      getConfidenceRows: (unitRuns) => unitRuns.map((run) => getRunMetricConfidence(run, metricKey)),
    });
    const labelRuns = scoredRuns.length ? scoredRuns : sortedRuns;
    const adjustment = adjustments.get(model) ?? null;
    return {
      model,
      index,
      key: `model:${model}`,
      label: getLeaderboardModelLabel(labelRuns[0], labelRuns),
      runs: sortedRuns,
      scoredRunCount: scoredRuns.length,
      observed: aggregate.metricValue,
      units: aggregate.units,
      ci: scoredRuns.length === 1 ? getRunMetricConfidence(scoredRuns[0], metricKey) : aggregate.ci,
      adjustment,
      coverage: comparison ? adjustment?.observedTaskCount ?? 0 : aggregate.unitCount,
      category: aggregate.metricValue === null ? "missing" : adjustment?.ranked ? "ranked" : "other",
      rank: null,
    };
  });

  // Assign the adjusted ranks before changing the display order or category.
  const ranked = rows.filter((row) => row.category === "ranked").sort((a, b) =>
    compareMetricNumbers(a.adjustment.score, b.adjustment.score, metricKey) || a.label.localeCompare(b.label)
  );
  let rank = 0;
  let lastScore = null;
  ranked.forEach((row, index) => {
    if (row.adjustment.score !== lastScore) {
      rank = index + 1;
      lastScore = row.adjustment.score;
    }
    row.rank = rank;
  });
  return rows;
}

function formatScore(metricKey, value) {
  return Number.isFinite(value) ? formatMetric(metricKey, value).replace("%", "") : "–";
}

function formatInterval(metricKey, interval) {
  return `${formatScore(metricKey, interval.low)} to ${formatMetric(metricKey, interval.high)}`;
}

// Scores cluster near the top, so the shared axis starts at 60% (or kappa 0.6)
// and extends in steps of 20 only when a visible result is lower.
function getScoreAxis(metricKey, values) {
  const kappa = metricKey === "cohen_kappa";
  const lowerBetter = isLowerBetterMetric(metricKey);
  const step = kappa ? 0.2 : 20;
  const top = step * 5;
  const finite = values.filter(Number.isFinite);
  const high = lowerBetter ? Math.max(10, Math.ceil(Math.max(0, ...finite) / 10) * 10) : top;
  const low = lowerBetter ? 0 : Math.max(kappa ? -1 : 0, Math.min(step * 3, Math.floor(Math.min(top, ...finite) / step + 1e-9) * step));
  return {
    ticks: [0, 1, 2, 3, 4].map((index) => {
      const value = low + (high - low) * index / 4;
      return `${Number(value.toFixed(2))}${kappa ? "" : "%"}`;
    }),
    position: (value) => Math.max(0, Math.min(100, (value - low) / (high - low) * 100)),
  };
}

function createScoreTrack(node, axis, metricKey) {
  const track = document.createElement("div");
  track.className = "score-track";
  if (!Number.isFinite(node.value)) return track;
  const add = (className, left, width) => {
    const mark = document.createElement("span");
    mark.className = className;
    mark.style.left = `${left}%`;
    if (width !== undefined) mark.style.width = `${width}%`;
    track.appendChild(mark);
  };
  const position = axis.position(node.value);
  if (state.scatterShowCi && node.ci) {
    const low = axis.position(node.ci.low);
    add("score-interval", low, axis.position(node.ci.high) - low);
  }
  if (Number.isFinite(node.observed)) {
    const observed = axis.position(node.observed);
    if (Math.abs(observed - position) >= 0.75) {
      add("score-shift", Math.min(observed, position), Math.abs(observed - position));
      add("score-observed", observed);
    }
  }
  add("score-dot", position);
  track.title = [
    node.valueLabel ? `${node.valueLabel} ${formatMetric(metricKey, node.value)}` : formatMetric(metricKey, node.value),
    Number.isFinite(node.observed) ? `observed ${formatMetric(metricKey, node.observed)}` : "",
    node.ci ? `95% ${node.ciLabel || "interval"} ${formatInterval(metricKey, node.ci)}` : "",
  ].filter(Boolean).join(", ");
  return track;
}

// Ranks every completed run among the runs for its task; equal scores share a
// rank. Model-name selections hide rows without changing the ranks.
function buildTaskRunRanks(metricKey) {
  const ranks = new Map();
  const eligible = getMatchingRuns({ ignoreModels: true }).filter((run) =>
    Number.isFinite(getMetricValueForRun(run, metricKey)) && !metricsAggregationApi?.isKnownPartialRun?.(run));
  groupRunsBy(eligible, "task").forEach((taskRuns) => {
    let rank = 0;
    let lastScore = null;
    sortRunsByMetric(taskRuns, metricKey).forEach((run, index) => {
      const score = getMetricValueForRun(run, metricKey);
      if (score !== lastScore) {
        rank = index + 1;
        lastScore = score;
      }
      ranks.set(run.filePath, { rank, count: taskRuns.length });
    });
  });
  return ranks;
}

// Several runs show the rank of the best one.
function getTaskRank(runs, taskRanks) {
  const best = runs.map((run) => taskRanks.get(run.filePath)).filter(Boolean).sort((a, b) => a.rank - b.rank)[0];
  if (!best) return { text: "", title: runs.length ? "No task rank. Only completed runs with a score are ranked." : "" };
  const position = `${formatNum(best.rank, 0)} of ${formatNum(best.count, 0)} ${best.count === 1 ? "run" : "runs"} for ${runs[0].task}`;
  return { text: String(best.rank), title: runs.length === 1 ? `Task rank ${position}` : `Best task rank ${position}` };
}

function getRunMarkers(run) {
  const markers = [];
  if (metricsAggregationApi?.isKnownPartialRun?.(run)) markers.push(["Partial run", "The run stopped early or evaluated only some examples"]);
  if (hasMultipleSelectedTags()) getSelectedTagsForRun(run).forEach((tag) => markers.push([tag, "Selected tag"]));
  return markers;
}

function createScoreRunNode(run, metricKey, label) {
  return {
    key: `run:${run.filePath}`,
    label,
    title: run.fileName,
    value: getMetricValueForRun(run, metricKey),
    ci: getRunMetricConfidence(run, metricKey),
    observedText: formatScore(metricKey, getMetricValueForRun(run, metricKey)),
    markers: getRunMarkers(run),
    run,
  };
}

// A task row lists its runs: one run opens its details directly, several
// runs open as a further level. With task ranks, the rows also show their rank.
function createScoreRunsNode(node, runs, metricKey, modelLabel = "", taskRanks = null) {
  const getRankCell = (rankedRuns) => {
    if (!taskRanks) return {};
    const { text, title } = getTaskRank(rankedRuns, taskRanks);
    return { rankText: text, rankTitle: title };
  };
  const count = `${formatNum(runs.length, 0)} ${runs.length === 1 ? "run" : "runs"}`;
  if (runs.length === 1) {
    return { ...node, ...getRankCell(runs), run: runs[0], markers: [...(node.markers || []), ...getRunMarkers(runs[0])], coverageText: count };
  }
  return {
    ...node,
    ...getRankCell(runs),
    coverageText: runs.length ? count : "",
    children: runs.length ? () => runs.map((run) => {
      const name = getRunModelDisplayName(run);
      return {
        ...createScoreRunNode(run, metricKey,
          [name === modelLabel ? "" : name, providerLabel(run.apiProvider), formatDateOnly(run.timestamp)].filter(Boolean).join(", ")),
        ...getRankCell([run]),
      };
    }) : null,
  };
}

function sortRunsByMetric(runs, metricKey) {
  return [...runs].sort((a, b) =>
    compareMetricNumbers(getMetricValueForRun(a, metricKey), getMetricValueForRun(b, metricKey), metricKey)
    || parseRunTimestampMs(b) - parseRunTimestampMs(a)
  );
}

function createModelTaskNodes(row, context) {
  const { metricKey, comparison, taskRanks } = context;
  const taskRuns = groupRunsBy(row.runs.map((run) => ({ run, task: asTrimmedString(run.task) || "Unknown task" })), "task");
  const observedUnits = new Map(row.units.map((unit) => [unit.key, unit]));
  const adjustedUnits = new Map((row.adjustment?.breakdown ?? []).map((unit) => [unit.task, unit]));
  const tasks = new Set([...taskRuns.keys(), ...(comparison?.tasks ?? [])]);
  return [...tasks].sort((a, b) => a.localeCompare(b)).map((task) => {
    const observed = observedUnits.get(task);
    const adjusted = adjustedUnits.get(task);
    const estimated = !observed && Boolean(adjusted?.estimated) && Number.isFinite(adjusted.score);
    const node = {
      key: `${row.key}|task:${task}`,
      label: task,
      className: "model-detail-task",
      value: observed?.metricValue ?? adjusted?.score ?? null,
      valueLabel: estimated ? "Estimate" : "",
      ci: observed?.ci ?? null,
      observedText: observed ? formatScore(metricKey, observed.metricValue) : "–",
      estimated,
      markers: [],
    };
    if (Number.isFinite(adjusted?.score)) {
      const adjustedText = formatScore(metricKey, adjusted.score);
      if (adjusted.estimated) {
        node.adjustedText = adjustedText;
        const explanation = "The regression estimates this missing eligible task score using this model's completed-task results and relative task difficulty across eligible models. This value contributes to the task-adjusted score.";
        if (estimated) {
          node.observedText = "estimate";
          node.observedTitle = explanation;
        } else {
          node.markers.push([`Estimate ${adjustedText}`, explanation]);
        }
      } else if (adjustedText !== node.observedText) {
        node.adjustedText = adjustedText;
        node.markers.push([`Eligible mean ${adjustedText}`, "Mean of completed runs with valid scores used for task-adjusted ranking. The measured mean also includes scored partial or stopped runs."]);
      }
    } else if (comparison?.tasks.includes(task)) {
      node.markers.push(["No eligible score", "This task has no completed run with a valid score for task-adjusted ranking."]);
    }
    return createScoreRunsNode(node, (taskRuns.get(task) || []).map((entry) => entry.run), metricKey, row.label, taskRanks);
  });
}

function getModelRowNote(row, context) {
  const runCount = row.scoredRunCount === row.runs.length
    ? `${row.runs.length} ${row.runs.length === 1 ? "run" : "runs"}`
    : `${row.scoredRunCount} of ${row.runs.length} runs with scores`;
  return [
    `${runCount}, ${row.units.length} ${row.units.length === 1 ? "task" : "tasks"} with scores`,
    ...(context.comparison ? getTaskAdjustmentDetails(row.adjustment, context.metricKey) : []),
  ].join(". ");
}

function createModelNode(row, context) {
  const { metricKey, comparison, taskCount } = context;
  const ranked = row.rank !== null;
  const adjustedScore = row.adjustment?.score;
  return {
    key: row.key,
    label: row.label,
    className: `model-leaderboard-row${row.rank === 1 ? " is-leading-model" : ""}`,
    dataset: { model: row.model, category: row.category, ...(ranked ? { rank: String(row.rank) } : {}) },
    detailId: `model-leaderboard-detail-${row.index}`,
    rankText: ranked ? String(row.rank) : "",
    rankTitle: ranked ? "" : row.category === "missing" ? "No score" : "No overall rank",
    value: ranked ? adjustedScore : row.observed,
    valueLabel: ranked ? "Adjusted" : "Observed",
    observed: ranked ? row.observed : null,
    ci: ranked && row.adjustment.predictionRange ? row.adjustment.predictionRange : row.ci,
    ciLabel: ranked && row.adjustment.predictionRange ? "prediction range" : "interval",
    unranked: Boolean(comparison) && !ranked,
    adjustedText: comparison ? formatScore(metricKey, adjustedScore) : undefined,
    adjustedTitle: comparison && !ranked && Number.isFinite(adjustedScore)
      ? "Estimate. The model has too few tasks for an overall rank." : "",
    observedText: formatScore(metricKey, row.observed),
    coverageText: taskCount ? `${row.coverage}/${taskCount}` : "–",
    coverageTitle: taskCount ? `${row.coverage} of ${taskCount} ${comparison ? "eligible tasks" : "tasks with scores"}` : "No tasks with eligible scores",
    note: getModelRowNote(row, context),
    children: () => createModelTaskNodes(row, context),
  };
}

// Rows are plain descriptions: value, interval and column texts, plus a
// children() function for the next level. The axis covers what is visible.
function createScoreTable({ label, nameHeading, columns, nodes, metricKey, sortKey, onSort, onToggle }) {
  const isExpanded = (node) => Boolean(node.children) && state.expandedLeaderboardGroups.has(node.key);
  const flatten = (list, level = 0) => list.flatMap((node) => [
    { node, level },
    ...(isExpanded(node) ? flatten(node.children(), level + 1) : []),
  ]);
  const groups = nodes.map((node) => ({ node, children: isExpanded(node) ? flatten(node.children(), 1) : [] }));
  const axis = getScoreAxis(metricKey, groups.flatMap(({ node, children }) =>
    [node, ...children.map((child) => child.node)].flatMap((entry) => [entry.value, entry.observed])));
  const columnCount = columns.length + 3;

  const table = document.createElement("table");
  table.className = "model-leaderboard-table";
  table.setAttribute("aria-label", label);
  const header = table.createTHead().insertRow();
  const addHeading = (className, content) => {
    const th = document.createElement("th");
    th.scope = "col";
    th.className = className;
    th.append(content);
    header.appendChild(th);
    return th;
  };
  addHeading("model-column-rank", "#").setAttribute("aria-label", "Rank");
  addHeading("model-column-model", nameHeading);
  const scale = document.createElement("div");
  scale.className = "score-axis";
  axis.ticks.forEach((tick) => {
    const mark = document.createElement("span");
    mark.textContent = tick;
    scale.appendChild(mark);
  });
  addHeading("model-column-track", scale).setAttribute("aria-label", "Score on a shared axis");
  const lowerBetter = isLowerBetterMetric(metricKey);
  columns.forEach(({ key, sort, label: text, title }) => {
    const active = sort && sort === sortKey;
    const ascending = lowerBetter && sort !== "coverage";
    if (!sort) {
      addHeading(`model-column-${key}`, text);
      return;
    }
    const button = document.createElement("button");
    button.type = "button";
    button.className = "model-column-sort";
    button.dataset.modelSort = sort;
    button.setAttribute("aria-pressed", String(active));
    button.textContent = `${text}${active ? ascending ? " ↑" : " ↓" : ""}`;
    button.title = title;
    button.addEventListener("click", () => onSort(sort));
    const th = addHeading(`model-column-${key}`, button);
    if (active) th.setAttribute("aria-sort", ascending ? "ascending" : "descending");
  });

  const addRow = (body, node, level) => {
    const tr = body.insertRow();
    tr.className = [`score-row score-level-${level}`, node.className, node.estimated ? "is-estimated" : "", node.unranked ? "is-unranked" : ""].filter(Boolean).join(" ");
    Object.assign(tr.dataset, node.dataset);
    if (node.note) tr.title = node.note;
    const addCell = (key, text = "", title = "") => {
      const cell = tr.insertCell();
      cell.className = `model-column-${key}`;
      cell.textContent = text;
      if (title) cell.title = title;
      return cell;
    };
    addCell("rank", node.rankText, node.rankTitle);
    const name = document.createElement("th");
    name.scope = "row";
    name.className = "model-column-model";
    tr.appendChild(name);
    const content = document.createElement("div");
    content.className = "score-name";
    name.appendChild(content);
    if (node.children) {
      const button = document.createElement("button");
      const expanded = isExpanded(node);
      button.type = "button";
      button.className = "model-result-toggle";
      button.dataset.expandKey = node.key;
      button.setAttribute("aria-expanded", String(expanded));
      if (node.detailId) button.setAttribute("aria-controls", node.detailId);
      const text = document.createElement("span");
      text.textContent = node.label;
      button.append(createChevron(), text);
      button.title = [node.title || node.label, node.note].filter(Boolean).join("\n");
      if (node.unranked) button.setAttribute("aria-label", `${node.label}, ${(node.rankTitle || "").toLowerCase()}`);
      button.addEventListener("click", () => onToggle(node.key));
      tr.classList.add("is-expandable");
      tr.addEventListener("click", (event) => {
        if (!event.target.closest("button, a") && !String(window.getSelection())) onToggle(node.key);
      });
      content.appendChild(button);
    } else {
      const text = document.createElement(node.run ? "button" : "span");
      text.className = "score-name-text";
      text.textContent = node.label;
      text.title = node.title || node.label;
      content.appendChild(text);
      if (node.run) {
        // The whole row opens the run; the button serves the keyboard.
        text.type = "button";
        text.classList.add("model-detail-run");
        text.setAttribute("aria-label", `Details of ${node.run.task}, ${getRunModelDisplayName(node.run)}, ${formatDateOnly(node.run.timestamp)}`);
        tr.classList.add("clickable-row");
        tr.dataset.runPath = node.run.filePath;
        tr.addEventListener("click", () => {
          if (!String(window.getSelection())) openRunModal(node.run);
        });
      }
    }
    if (node.sub) {
      const sub = document.createElement("span");
      sub.className = "score-name-sub";
      sub.textContent = node.sub;
      content.appendChild(sub);
    }
    (node.markers || []).forEach(([text, title]) => {
      const marker = document.createElement("span");
      marker.className = "model-score-annotation";
      marker.textContent = text;
      marker.title = title;
      content.appendChild(marker);
    });
    addCell("track").appendChild(createScoreTrack(node, axis, metricKey));
    columns.forEach(({ key }) => addCell(key, node[`${key}Text`] ?? "", node[`${key}Title`]));
  };

  groups.forEach(({ node, children }) => {
    addRow(table.createTBody(), node, 0);
    if (!node.children) return;
    const body = table.createTBody();
    if (node.detailId) body.id = node.detailId;
    body.className = "model-leaderboard-detail";
    body.hidden = !isExpanded(node);
    if (body.hidden) return;
    children.forEach((child) => addRow(body, child.node, child.level));
  });
  if (!nodes.length) {
    const cell = table.createTBody().insertRow().insertCell();
    cell.colSpan = columnCount;
    cell.className = "model-leaderboard-empty";
    cell.textContent = "No results in this group.";
  }
  return table;
}

const TASK_RANK_NOTE = "A task rank is the place of a run among all completed runs for the same task under the current filters, including models outside the model-name selection. Equal scores share a rank, and a task with several runs of a model shows the best one.";

function renderScoreCaption(caption, comparison, metricKey, summaryText = "How ranking works") {
  const note = document.createElement("p");
  note.className = "leaderboard-caption";
  note.textContent = caption;
  const details = document.createElement("details");
  details.className = "leaderboard-method";
  const summary = document.createElement("summary");
  summary.className = "leaderboard-method-trigger";
  summary.textContent = summaryText;
  const add = (text) => {
    const paragraph = document.createElement("p");
    paragraph.textContent = text;
    details.appendChild(paragraph);
  };
  details.appendChild(summary);
  add("Observed scores average repeated runs within each task first, then weight the scored tasks equally. Open a row for its task means and individual runs, and select a run for its details.");
  add(TASK_RANK_NOTE);
  if (supportsApproximateCi(metricKey)) {
    add("Observed 95% confidence intervals are approximated from evaluated example counts.");
  }
  if (comparison) appendTaskAdjustedMethodology(details, comparison, metricKey);
  add("Explicit-temperature runs are excluded from comparisons unless a temperature tag is selected.");
  els.leaderboardMethod.hidden = false;
  els.leaderboardMethod.append(note, details);
}

// Draws the table again after a sort or an expansion and keeps the focus.
function mountScoreTable(container, getTable) {
  const wrap = document.createElement("div");
  wrap.className = "model-leaderboard-content";
  container.appendChild(wrap);
  const draw = (focusSelector = "") => {
    wrap.replaceChildren(createScoreTable({
      ...getTable(),
      onSort: (key) => {
        state.leaderboardModelSort = key;
        persistUiState();
        draw(`[data-model-sort="${key}"]`);
      },
      onToggle: (key) => {
        const expanded = state.expandedLeaderboardGroups;
        if (expanded.has(key)) expanded.delete(key);
        else expanded.add(key);
        els.viewActions.replaceChildren();
        renderCollapseAllAction();
        draw(`[data-expand-key="${CSS.escape(key)}"]`);
      },
    }));
    markSelectedRun();
    if (focusSelector) wrap.querySelector(focusSelector)?.focus({ preventScroll: true });
  };
  draw();
  return draw;
}

function renderModelLeaderboard(container, runs) {
  const metricKey = state.sortBy;
  const comparison = getLeaderboardTaskAdjustment(metricKey);
  const rows = buildModelLeaderboardRows(runs, comparison, metricKey);
  const taskCount = comparison ? comparison.tasks.length : state.selectedTasks.length
    || new Set(getMatchingRuns({ ignoreModels: true }).map((run) => run.task)).size;
  const context = { metricKey, comparison, taskCount, taskRanks: buildTaskRunRanks(metricKey) };
  const counts = { ranked: 0, other: 0, missing: 0, all: rows.length };
  rows.forEach((row) => { counts[row.category] += 1; });
  const observedOrder = (a, b) => compareMetricNumbers(a.observed, b.observed, metricKey) || a.label.localeCompare(b.label);
  const sortOrders = {
    rank: (a, b) => {
      const difference = (a.rank ?? rows.length + 1) - (b.rank ?? rows.length + 1);
      if (difference) return difference;
      return a.rank === null ? observedOrder(a, b) : a.label.localeCompare(b.label);
    },
    observed: observedOrder,
    coverage: (a, b) => b.coverage - a.coverage || observedOrder(a, b),
  };
  if (!rows.length) {
    const empty = document.createElement("p");
    empty.className = "muted";
    empty.textContent = "No runs match the current filters.";
    container.appendChild(empty);
    return;
  }

  const categories = [
    ...(comparison ? [["ranked", "Ranked"], ["other", "Too few tasks"]] : []),
    ...(counts.missing || state.leaderboardModelFilter === "missing" ? [["missing", "No score"]] : []),
    ["all", "All"],
  ].filter(([key]) => key !== "ranked" || counts.ranked || state.leaderboardModelFilter === "ranked");
  // Models picked by name are all shown; otherwise start with the ranking.
  const getFilter = () => categories.some(([key]) => key === state.leaderboardModelFilter) ? state.leaderboardModelFilter
    : counts.ranked && !state.selectedModels.length ? "ranked" : "all";

  const drawTable = mountScoreTable(container, () => {
    const filter = getFilter();
    const ranksShown = Boolean(comparison) && filter !== "missing";
    const sortKey = (!ranksShown || filter === "other") && state.leaderboardModelSort === "rank" ? "observed" : state.leaderboardModelSort;
    const visible = rows.filter((row) => filter === "all" || row.category === filter).sort(sortOrders[sortKey]);
    const nodes = visible.map((row) => createModelNode(row, context));
    if (!comparison) nodes.forEach((node, index) => { node.rankText = String(index + 1); });
    return {
      label: { ranked: "Overall model ranking", other: "Models with too few tasks", missing: "Models without scores", all: "Model results" }[filter],
      nameHeading: "Model",
      metricKey, sortKey, nodes,
      columns: [
        ...(ranksShown ? [{ key: "adjusted", sort: filter === "other" ? "" : "rank", label: "Adjusted", title: "Sort by overall rank" }] : []),
        { key: "observed", sort: "observed", label: "Observed", title: "Sort by observed score" },
        { key: "coverage", sort: "coverage", label: "Tasks", title: comparison ? "Sort by number of eligible tasks" : "Sort by number of tasks with scores" },
      ],
    };
  });

  function drawFilters() {
    const filter = getFilter();
    els.viewFilters.hidden = categories.length < 2;
    els.viewFilters.setAttribute("role", "group");
    els.viewFilters.setAttribute("aria-label", "Model results to display");
    els.viewFilters.replaceChildren(...categories.map(([key, name]) => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "text-tab";
      button.dataset.modelFilter = key;
      button.dataset.viewControl = `model-filter-${key}`;
      button.setAttribute("aria-pressed", String(filter === key));
      button.textContent = `${name} ${formatNum(counts[key], 0)}`;
      button.addEventListener("click", () => {
        state.leaderboardModelFilter = key;
        persistUiState();
        drawFilters();
        drawTable();
        els.viewFilters.querySelector(`[data-model-filter="${key}"]`).focus({ preventScroll: true });
      });
      return button;
    }));
  }
  drawFilters();
  const direction = isLowerBetterMetric(metricKey) ? " Lower is better." : "";
  renderScoreCaption(comparison
    ? `The dot is the task-adjusted score, the tick the observed mean and the band the 95% interval. Hollow dots are estimates for tasks a model has not run. Open a model for its rank in each task.${taskCount > 1 ? ` A rank needs at least ${comparison.minimumObservedTasks} of ${taskCount} tasks; other models show their observed mean.` : ""}${direction}`
    : `Observed means, with repeated runs averaged within each task first. The band is the 95% interval.${direction}`,
  comparison, metricKey, comparison ? "How ranking works" : "How scores work");
}

function renderTaskLeaderboard(container, runs) {
  const metricKey = state.sortBy;
  const scored = runs.filter((run) => Number.isFinite(getMetricValueForRun(run, metricKey)));
  if (!scored.length) {
    container.innerHTML = `<p class="muted">No runs with ${getMetricPhrase(metricKey)} in the current filter.</p>`;
    return;
  }
  const nodes = [...groupRunsBy(scored, "task")].map(([task, taskRuns]) => {
    const aggregate = buildBalancedGroupAggregate(taskRuns, {
      getUnitKey: (run) => run.model,
      getMetricValue: (run) => getMetricValueForRun(run, metricKey),
      getConfidenceRows: (unitRuns) => unitRuns.map((run) => getRunMetricConfidence(run, metricKey)),
    });
    const key = `task:${task}`;
    return {
      key, label: task, value: aggregate.metricValue, ci: aggregate.ci, count: aggregate.unitCount,
      observedText: formatScore(metricKey, aggregate.metricValue),
      coverageText: formatNum(aggregate.unitCount, 0),
      children: () => aggregate.units
        .map((unit) => ({ unit, sorted: sortRunsByMetric(unit.items, metricKey) }))
        .sort((a, b) => compareMetricNumbers(a.unit.metricValue, b.unit.metricValue, metricKey) || a.unit.key.localeCompare(b.unit.key))
        .map(({ unit, sorted }) => {
          const label = getLeaderboardModelLabel(sorted[0], sorted);
          return createScoreRunsNode({
            key: `${key}|model:${unit.key}`, label, value: unit.metricValue, ci: unit.ci,
            observedText: formatScore(metricKey, unit.metricValue),
          }, sorted, metricKey, label);
        }),
    };
  });
  mountScoreTable(container, () => {
    const sortKey = state.leaderboardModelSort === "coverage" ? "coverage" : "observed";
    const sorted = [...nodes].sort((a, b) => (sortKey === "coverage" ? b.count - a.count : 0)
      || compareMetricNumbers(a.value, b.value, metricKey) || a.label.localeCompare(b.label));
    sorted.forEach((node, index) => { node.rankText = String(index + 1); });
    return {
      label: "Task results", nameHeading: "Task", metricKey, sortKey, nodes: sorted,
      columns: [
        { key: "observed", sort: "observed", label: "Mean", title: "Sort by mean score" },
        { key: "coverage", sort: "coverage", label: "Models", title: "Sort by number of models" },
      ],
    };
  });
  renderScoreCaption(`Repeated runs are averaged per model, then every model counts once per task.${isLowerBetterMetric(metricKey) ? " Lower is better." : ""}`, null, metricKey, "How scores work");
}

function renderRunLeaderboard(container, runs) {
  const metricKey = state.sortBy;
  const scored = sortRunsByMetric(runs.filter((run) => Number.isFinite(getMetricValueForRun(run, metricKey))), metricKey);
  if (!scored.length) {
    container.innerHTML = `<p class="muted">No runs with ${getMetricPhrase(metricKey)} in the current filter.</p>`;
    return;
  }
  const taskRanks = buildTaskRunRanks(metricKey);
  mountScoreTable(container, () => ({
    label: "Run results", nameHeading: "Run", metricKey,
    nodes: scored.map((run, index) => {
      const taskRank = getTaskRank([run], taskRanks);
      return {
        ...createScoreRunNode(run, metricKey, getRunModelDisplayName(run)),
        sub: run.task,
        rankText: String(index + 1),
        coverageText: taskRank.text || "–",
        coverageTitle: taskRank.title,
      };
    }),
    columns: [{ key: "observed", label: "Score" }, { key: "coverage", label: "Task rank" }],
  }));
  renderScoreCaption(`Every run on its own, best first. The task rank is its place among the runs for the same task.${isLowerBetterMetric(metricKey) ? " Lower is better." : ""}`, null, metricKey, "How scores work");
}

function renderLeaderboardChart(container, runs) {
  const metricKey = state.sortBy;
  const metricLabel = METRIC_LABELS[metricKey] || metricKey;
  const source = runs.filter((run) => getMetricValueForRun(run, metricKey) !== null);
  const metricIsLowerBetter = isLowerBetterMetric(metricKey);
  const showApproximateCi = supportsApproximateCi(metricKey);
  const showSelectedTagBadges = hasMultipleSelectedTags();
  const selectedTagColorMap = buildSelectedTagColorMap();
  const groupBy = state.leaderboardChartGroupBy;
  const noGrouping = groupBy === "none";
  const showContextLabels = shouldShowLeaderboardContextLabels();
  const grouping =
    noGrouping
      ? {
          key: "run",
          getGroupValue: (run) => run.filePath,
          getGroupLabel: () => "",
          getSingleRowLabel: (run) => `${run.task} / ${getRunModelDisplayName(run)}`,
          getSingleRowContextLabel: (run) => formatTs(run.timestamp),
          getGroupedRunLabel: (run) => `${run.task} / ${getRunModelDisplayName(run)}`,
          getGroupedRunContextLabel: (run) => formatTs(run.timestamp),
          getGroupContextLabel: () => "",
          getAggregationUnitValue: null,
          aggregationUnitSingular: "run",
          aggregationUnitPlural: "runs",
          distributionItemLabel: "runs",
        }
      : groupBy === "task"
      ? {
          key: "task",
          getGroupValue: (run) => asTrimmedString(run.task) || "Unknown task",
          getGroupLabel: (run) => asTrimmedString(run.task) || "Unknown task",
          getSingleRowLabel: (run) => asTrimmedString(run.task) || "Unknown task",
          getSingleRowContextLabel: (run) => (showContextLabels ? getRunModelDisplayName(run) : ""),
          getGroupedRunLabel: (run) => getRunModelDisplayName(run),
          getGroupedRunContextLabel: () => "",
          getGroupContextLabel: (groupRuns) => (showContextLabels ? getConcatenatedModelLabel(groupRuns) : ""),
          getAggregationUnitValue: (run) => asTrimmedString(run.model) || "Unknown model",
          aggregationUnitSingular: "model",
          aggregationUnitPlural: "models",
          distributionItemLabel: "model means",
        }
      : {
          key: "model",
          getGroupValue: (run) => run.model,
          getGroupLabel: getLeaderboardModelLabel,
          getSingleRowLabel: (run) => getRunModelDisplayName(run),
          getSingleRowContextLabel: (run) => (showContextLabels ? run.task : ""),
          getGroupedRunLabel: (run) => getRunModelDisplayName(run),
          getGroupedRunContextLabel: (run) => (showContextLabels ? run.task : ""),
          getGroupContextLabel: (groupRuns) => (showContextLabels ? getConcatenatedTaskLabel(groupRuns) : ""),
          getAggregationUnitValue: (run) => asTrimmedString(run.task) || "Unknown task",
          aggregationUnitSingular: "task",
          aggregationUnitPlural: "tasks",
          distributionItemLabel: "task means",
        };

  if (!source.length) {
    container.innerHTML = `<p class="muted">No runs with ${metricLabel.toLowerCase()} in current filter.</p>`;
    return;
  }

  // Fit the task-adjusted order separately from the observed chart data. The
  // model-name selection changes which rows are visible, keeping the task basis.
  const taskAdjustment = groupBy === "model" ? getLeaderboardTaskAdjustment(metricKey) : null;
  const adjustmentsByModel = new Map((taskAdjustment?.rows ?? []).map((row) => [row.model, row]));

  if (showApproximateCi) {
    const ciNote = document.createElement("p");
    ciNote.className = "leaderboard-ci-note muted";
    ciNote.textContent = "95% CI is approximated from each run's evaluated examples.";
    container.appendChild(ciNote);
  }
  if (metricIsLowerBetter) {
    const directionNote = document.createElement("p");
    directionNote.className = "leaderboard-ci-note muted";
    directionNote.textContent = `${metricLabel} is lower-is-better.`;
    container.appendChild(directionNote);
  }
  const groups = new Map();
  source.forEach((run) => {
    const key = grouping.getGroupValue(run);
    if (!groups.has(key)) {
      groups.set(key, []);
    }
    groups.get(key).push(run);
  });

  const entries = Array.from(groups.entries()).map(([groupValue, groupRuns]) => {
    const adjustment = adjustmentsByModel.get(groupValue) ?? null;
    const runsSorted = [...groupRuns].sort((a, b) => {
      const diff = compareMetricNumbers(getMetricValueForRun(a, metricKey), getMetricValueForRun(b, metricKey), metricKey);
      if (diff !== 0) {
        return diff;
      }
      return parseRunTimestampMs(b) - parseRunTimestampMs(a);
    });
    if (runsSorted.length === 1) {
      const run = runsSorted[0];
      const metricValue = getMetricValueForRun(run, metricKey);
      return {
        type: "run",
        key: run.filePath,
        label: grouping.getSingleRowLabel(run),
        metricValue: typeof metricValue === "number" && Number.isFinite(metricValue) ? metricValue : 0,
        ci: showApproximateCi ? getRunMetricConfidence(run, metricKey) : null,
        adjustment,
        run,
      };
    }

    const balancedAggregate = buildBalancedGroupAggregate(runsSorted, {
      getUnitKey: grouping.getAggregationUnitValue,
      getMetricValue: (run) => getMetricValueForRun(run, metricKey),
      getConfidenceRows: (unitRuns) => unitRuns.map((run) => getRunMetricConfidence(run, metricKey)),
    });
    const avgMetric = balancedAggregate.metricValue;
    return {
      type: "group",
      key: `${grouping.key}:${groupValue}`,
      label: grouping.getGroupLabel(runsSorted[0], runsSorted),
      metricValue: avgMetric,
      avgMetric,
      ci: showApproximateCi ? balancedAggregate.ci : null,
      distributionValues: balancedAggregate.units.map((unit) => unit.metricValue),
      unitCount: balancedAggregate.unitCount,
      adjustment,
      runs: runsSorted,
    };
  });

  entries.sort((a, b) => {
    if (taskAdjustment) {
      const aRanked = Boolean(a.adjustment?.ranked);
      const bRanked = Boolean(b.adjustment?.ranked);
      if (aRanked !== bRanked) return Number(bRanked) - Number(aRanked);
      const diff = aRanked
        ? compareMetricNumbers(a.adjustment.score, b.adjustment.score, metricKey)
        : (b.adjustment?.observedTaskCount ?? 0) - (a.adjustment?.observedTaskCount ?? 0);
      return diff || a.label.localeCompare(b.label);
    }
    return compareMetricNumbers(a.metricValue, b.metricValue, metricKey) || a.label.localeCompare(b.label);
  });

  const groupedEntries = entries.filter((entry) => entry.type === "group");
  const taskRanks = groupBy === "task" ? null : buildTaskRunRanks(metricKey);
  const getTaskRankBadges = (rowRuns) => {
    const singleTask = rowRuns.every((run) => run.task === rowRuns[0].task);
    const { text, title } = taskRanks && singleTask ? getTaskRank(rowRuns, taskRanks) : {};
    return text ? [{ text: `#${text} in task`, title }] : [];
  };

  if (groupedEntries.length) {
    const groupedSummary = document.createElement("p");
    groupedSummary.className = "leaderboard-ci-note muted";
    groupedSummary.textContent =
      noGrouping
        ? "Rows are shown per run without aggregation."
        : groupBy === "task"
        ? `Grouped task rows first average repeated runs per model, then average across models. Distribution overlays show those model means${showApproximateCi ? " with CI" : ""}.`
        : `Grouped model rows first average repeated runs per task, then average across tasks. Distribution overlays show those task means${showApproximateCi ? " with CI" : ""}.`;
    container.appendChild(groupedSummary);
  }

  if (taskAdjustment) {
    renderTaskAdjustedOrderNotes(container, taskAdjustment, entries, metricKey);
  }

  const maxScore = resolveLeaderboardBarMax(metricKey, [
    ...entries.map((entry) => entry.metricValue),
    ...source.map((run) => getMetricValueForRun(run, metricKey)),
  ]);
  let adjustedRank = 0;
  let lastRankedScore = null;
  entries.forEach((entry, index) => {
    let rank = null;
    if (taskAdjustment) {
      if (entry.adjustment?.ranked) {
        if (entry.adjustment.score !== lastRankedScore) {
          adjustedRank = index + 1;
          lastRankedScore = entry.adjustment.score;
        }
        rank = adjustedRank;
      } else if (index === 0 || entries[index - 1].adjustment?.ranked) {
        const divider = document.createElement("p");
        divider.className = "task-adjusted-rank-divider";
        divider.textContent = "Unranked models · most eligible tasks first";
        container.appendChild(divider);
      }
    }
    if (entry.type === "run") {
      const trackBadges = showSelectedTagBadges ? getSelectedTagsForRun(entry.run) : [];
      const bar = createBarRow(
        entry.label,
        entry.metricValue,
        maxScore,
        (value, ci) => `${formatMetric(metricKey, value)}${formatCiRange(ci)}`,
        null,
        () => openRunModal(entry.run),
        entry.ci,
        groupBy === "task" ? getTaskGroupedTopRunLabel([entry.run], metricKey) : grouping.getSingleRowContextLabel(entry.run),
        { badges: getTaskRankBadges([entry.run]), trackBadges, trackBadgeColorMap: selectedTagColorMap, metricKey, runPath: entry.run.filePath }
      );
      if (taskAdjustment) {
        appendTaskAdjustedScore(bar, entry.adjustment, taskAdjustment.tasks.length, metricKey, rank);
      }
      container.appendChild(bar);
      return;
    }

    const details = document.createElement("details");
    details.className = "leaderboard-group";
    details.dataset.groupKey = entry.key;
    details.open = state.expandedLeaderboardGroups.has(entry.key);
    details.addEventListener("toggle", () => {
      if (details.open) {
        state.expandedLeaderboardGroups.add(entry.key);
      } else {
        state.expandedLeaderboardGroups.delete(entry.key);
      }
    });

    const summary = document.createElement("summary");
    summary.className = "leaderboard-summary";
    const groupTrackBadges = showSelectedTagBadges ? getSelectedTagsForRuns(entry.runs) : [];
    const distributionValues = Array.isArray(entry.distributionValues) ? entry.distributionValues : [];
    const bar = createBarRow(
      entry.label,
      entry.avgMetric || 0,
      maxScore,
      (value, ci) => `${formatMetric(metricKey, value)} avg${formatCiRange(ci)}`,
      null,
      null,
      entry.ci,
      groupBy === "task" ? getTaskGroupedTopRunLabel(entry.runs, metricKey) : grouping.getGroupContextLabel(entry.runs),
      {
        badges: getTaskRankBadges(entry.runs),
        trackBadges: groupTrackBadges,
        trackBadgeColorMap: selectedTagColorMap,
        metricKey,
        labelSuffix: ` (${formatGroupedAggregateCount(
          entry.runs.length,
          entry.unitCount,
          grouping.aggregationUnitSingular,
          grouping.aggregationUnitPlural
        )})`,
        distribution: distributionValues.length
          ? { values: distributionValues, itemLabel: grouping.distributionItemLabel }
          : null,
      }
    );
    const adjustmentDetail = taskAdjustment ? appendTaskAdjustedScore(bar, entry.adjustment, taskAdjustment.tasks.length, metricKey, rank) : "";
    summary.appendChild(bar);
    details.appendChild(summary);

    const runsWrap = document.createElement("div");
    runsWrap.className = "leaderboard-group-runs";
    if (adjustmentDetail) {
      const note = document.createElement("p");
      note.className = "leaderboard-ci-note muted";
      note.textContent = adjustmentDetail;
      runsWrap.appendChild(note);
    }
    entry.runs.forEach((run) => {
      const runCi = getRunMetricConfidence(run, metricKey);
      const runTrackBadges = showSelectedTagBadges ? getSelectedTagsForRun(run) : [];
      runsWrap.appendChild(
        createBarRow(
          grouping.getGroupedRunLabel(run),
          getMetricValueForRun(run, metricKey) ?? 0,
          maxScore,
          (value, ci) => `${formatMetric(metricKey, value)}${formatCiRange(ci)}`,
          null,
          () => openRunModal(run),
          runCi,
          grouping.getGroupedRunContextLabel(run),
          {
            badges: getTaskRankBadges([run]),
            trackBadges: runTrackBadges,
            trackBadgeColorMap: selectedTagColorMap,
            metricKey,
            runPath: run.filePath,
          }
        )
      );
    });
    details.appendChild(runsWrap);
    container.appendChild(details);
  });
}

function createSvgNode(name, attributes = {}) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", name);
  Object.entries(attributes).forEach(([key, value]) => {
    node.setAttribute(key, String(value));
  });
  return node;
}

function buildTimeSeriesShape(shape, cx, cy, size, fill, stroke = "currentColor", strokeWidth = 1.5) {
  return createSvgNode("path", {
    d: SERIES_SHAPES[shape] || SERIES_SHAPES.circle,
    transform: `translate(${cx} ${cy}) scale(${size / 11})`,
    fill,
    stroke,
    "stroke-width": strokeWidth,
    "stroke-linejoin": "round",
    "vector-effect": "non-scaling-stroke",
  });
}

function createSeriesMark({ shape, color, hollow = false }) {
  const svg = createSvgNode("svg", { viewBox: "-7 -7 14 14", class: "series-mark", "aria-hidden": "true" });
  svg.appendChild(buildTimeSeriesShape(shape, 0, 0, 11, hollow ? "none" : color, color, 1.5));
  return svg;
}

function buildNumericTicks(minValue, maxValue, count) {
  if (!Number.isFinite(minValue) || !Number.isFinite(maxValue)) {
    return [];
  }
  if (count <= 1 || minValue === maxValue) {
    return [minValue];
  }
  return Array.from({ length: count }, (_, index) => minValue + ((maxValue - minValue) * index) / (count - 1));
}

function quantileSorted(values, quantile) {
  if (!Array.isArray(values) || !values.length) {
    return null;
  }
  const q = Math.max(0, Math.min(1, Number(quantile)));
  const position = (values.length - 1) * q;
  const lower = Math.floor(position);
  const upper = Math.ceil(position);
  if (lower === upper) {
    return values[lower];
  }
  const weight = position - lower;
  return values[lower] * (1 - weight) + values[upper] * weight;
}

function computeSymlogConstant(values) {
  const positiveValues = (values || [])
    .filter((value) => typeof value === "number" && Number.isFinite(value) && value > 0)
    .sort((a, b) => a - b);
  if (!positiveValues.length) {
    return 0.1;
  }
  const lowerQuartile = quantileSorted(positiveValues, 0.25) || positiveValues[0];
  return Math.max(0.01, Math.min(0.5, lowerQuartile / 2));
}

function symlogTransform(value, constant) {
  const numeric = typeof value === "number" && Number.isFinite(value) ? value : 0;
  const linearConstant = Math.max(Number(constant) || 0.1, 1e-9);
  if (numeric === 0) {
    return 0;
  }
  return Math.sign(numeric) * Math.log1p(Math.abs(numeric) / linearConstant);
}

function symlogInverse(value, constant) {
  const numeric = typeof value === "number" && Number.isFinite(value) ? value : 0;
  const linearConstant = Math.max(Number(constant) || 0.1, 1e-9);
  if (numeric === 0) {
    return 0;
  }
  return Math.sign(numeric) * linearConstant * Math.expm1(Math.abs(numeric));
}

function getResolvedPricingCatalogEntry(providerKey, resolvedKey) {
  const catalog = pricingApi ? pricingApi.getPricingCatalog(window.MODEL_PRICING_CATALOG) : null;
  if (
    !catalog ||
    !catalog.providers ||
    typeof catalog.providers !== "object" ||
    !catalog.providers[providerKey] ||
    !catalog.providers[providerKey].models ||
    typeof catalog.providers[providerKey].models !== "object"
  ) {
    return null;
  }
  const providerModels = catalog.providers[providerKey].models;
  const entry = providerModels[resolvedKey];
  return entry && typeof entry === "object" ? entry : null;
}

function formatPricingTierSummary(tierName, tierRates) {
  if (!tierRates || typeof tierRates !== "object") {
    return `${tierName} unavailable`;
  }
  return `${tierName} ~ in ${formatUsd(tierRates.input_usd_per_mtokens)} | cache ${formatUsd(
    tierRates.cached_input_usd_per_mtokens
  )} | out ${formatUsd(tierRates.output_usd_per_mtokens)} / 1M`;
}

function buildModelLegendPricingTooltip(modelName, runsForModel) {
  if (!pricingApi || !Array.isArray(runsForModel) || !runsForModel.length) {
    return "";
  }
  const summaries = new Map();
  runsForModel.forEach((run) => {
    const pricing = run && run.pricing ? run.pricing : null;
    const providerKey = asTrimmedString(pricing && pricing.providerKey)
      || (pricingApi.normalizeProviderKey ? pricingApi.normalizeProviderKey(run && run.provider) : asTrimmedString(run && run.provider));
    const resolvedKey = asTrimmedString(pricing && pricing.resolvedKey) || asTrimmedString(run && run.model);
    const tierName = asTrimmedString(pricing && pricing.pricingTier) || "standard";
    const entry = providerKey && resolvedKey ? getResolvedPricingCatalogEntry(providerKey, resolvedKey) : null;
    let line = "";
    const entryKind = entry && pricingApi && typeof pricingApi.classifyCatalogEntry === "function"
      ? pricingApi.classifyCatalogEntry(entry)
      : "";
    if (entryKind === "priced") {
      const serviceTiers = entry.service_tiers && typeof entry.service_tiers === "object" ? entry.service_tiers : {};
      const preferredTier = serviceTiers[tierName] && typeof serviceTiers[tierName] === "object" ? serviceTiers[tierName] : null;
      const standardTier = serviceTiers.standard && typeof serviceTiers.standard === "object" ? serviceTiers.standard : null;
      const tierSummary = preferredTier
        ? formatPricingTierSummary(tierName, preferredTier)
        : standardTier
        ? `${tierName} unavailable; ${formatPricingTierSummary("standard", standardTier)}`
        : `${tierName} unavailable`;
      line = `${providerKey || "unknown"} / ${asTrimmedString(resolvedKey)}: ${tierSummary}`;
    } else {
      const statusLabel = asTrimmedString(pricing && pricing.statusLabel) || "no pricing match";
      line = `${providerKey || "unknown"} / ${asTrimmedString(resolvedKey || modelName)}: ${statusLabel}`;
    }
    summaries.set(line, line);
  });
  if (!summaries.size) {
    return "";
  }
  return [`Pricing for ${modelName}`, ...summaries.keys()].join("\n");
}

function truncateTimeSeriesLabel(label, maxLength = 18) {
  const text = asTrimmedString(label);
  if (!text || text.length <= maxLength) {
    return text;
  }
  return `${text.slice(0, maxLength - 1)}...`;
}

function hasMultipleSelectedTags() {
  return Array.isArray(state.selectedTags) && state.selectedTags.length > 1;
}

function buildSelectedTagColorMap(tags = state.selectedTags) {
  const uniqueTags = uniqueNonEmptyStrings(tags);
  return new Map(
    uniqueTags.map((tag, index) => [tag, SELECTED_TAG_BADGE_COLORS[index % SELECTED_TAG_BADGE_COLORS.length]])
  );
}

function getSelectedTagsForRun(run, selectedTags = state.selectedTags) {
  if (!Array.isArray(selectedTags) || selectedTags.length <= 1) {
    return [];
  }
  const runTagSet = new Set((Array.isArray(run && run.tags) ? run.tags : []).map((tag) => asTrimmedString(tag)).filter(Boolean));
  return selectedTags.filter((tag) => runTagSet.has(tag));
}

function getSelectedTagsForRuns(runs, selectedTags = state.selectedTags) {
  if (!Array.isArray(selectedTags) || selectedTags.length <= 1) {
    return [];
  }
  const presentTags = new Set(
    (runs || [])
      .flatMap((run) => (Array.isArray(run && run.tags) ? run.tags : []))
      .map((tag) => asTrimmedString(tag))
      .filter(Boolean)
  );
  return selectedTags.filter((tag) => presentTags.has(tag));
}

function createHtmlTagBadge(tag, color, className = "tag-badge") {
  const badge = document.createElement("span");
  badge.className = className;
  badge.textContent = tag;
  if (color) {
    badge.style.setProperty("--tag-badge-color", color);
  }
  return badge;
}

function estimateTimeSeriesTagBadgeWidth(label) {
  const text = asTrimmedString(label);
  return Math.max(28, text.length * 6.3 + 14);
}

function createTimeSeriesTagBadgeGroup(tags, tagColorMap, x, y, bounds = {}) {
  const visibleTags = uniqueNonEmptyStrings(tags);
  if (!visibleTags.length) {
    return null;
  }

  const gap = 4;
  const height = 16;
  const badgeRows = visibleTags.map((tag) => {
    const label = truncateTimeSeriesLabel(tag, 14);
    return {
      label,
      color: tagColorMap.get(tag),
      width: estimateTimeSeriesTagBadgeWidth(label),
    };
  });
  const totalWidth = badgeRows.reduce((sum, entry, index) => sum + entry.width + (index > 0 ? gap : 0), 0);
  const minX = typeof bounds.minX === "number" ? bounds.minX : 0;
  const maxX = typeof bounds.maxX === "number" ? bounds.maxX : Number.POSITIVE_INFINITY;
  const maxY = typeof bounds.maxY === "number" ? bounds.maxY : Number.POSITIVE_INFINITY;
  const clampedX = Math.max(minX, Math.min(x, maxX - totalWidth));
  const clampedY = Math.max(0, Math.min(y, maxY - height));

  const group = createSvgNode("g", {
    class: "time-series-tag-badge-group",
    transform: `translate(${clampedX} ${clampedY})`,
  });

  let offsetX = 0;
  badgeRows.forEach((entry, index) => {
    const fillColor = entry.color || SELECTED_TAG_BADGE_COLORS[index % SELECTED_TAG_BADGE_COLORS.length];
    const rect = createSvgNode("rect", {
      x: offsetX,
      y: 0,
      width: entry.width,
      height,
      rx: 8,
      class: "time-series-tag-badge-rect",
    });
    rect.style.fill = fillColor;
    rect.style.stroke = fillColor;
    group.appendChild(rect);

    const text = createSvgNode("text", {
      x: offsetX + entry.width / 2,
      y: 11.3,
      "text-anchor": "middle",
      class: "time-series-tag-badge-text",
    });
    text.textContent = entry.label;
    group.appendChild(text);

    offsetX += entry.width + gap;
  });

  return group;
}

function clampTimeSeriesViewport(viewport, fullDomain, minimumSpan = {}) {
  const normalized = normalizeTimeSeriesViewport(viewport);
  if (!normalized || !fullDomain) {
    return null;
  }

  const minXSpan =
    typeof minimumSpan.x === "number" && Number.isFinite(minimumSpan.x) ? minimumSpan.x : 1;
  const minYSpan =
    typeof minimumSpan.y === "number" && Number.isFinite(minimumSpan.y) ? minimumSpan.y : 1e-9;

  const xMin = Math.max(fullDomain.xMin, Math.min(normalized.xMin, fullDomain.xMax));
  const xMax = Math.max(fullDomain.xMin, Math.min(normalized.xMax, fullDomain.xMax));
  const yMin = Math.max(fullDomain.yMin, Math.min(normalized.yMin, fullDomain.yMax));
  const yMax = Math.max(fullDomain.yMin, Math.min(normalized.yMax, fullDomain.yMax));

  if (xMax - xMin <= minXSpan || yMax - yMin <= minYSpan) {
    return null;
  }

  return { xMin, xMax, yMin, yMax };
}

function createTimeSeriesSegmentedControl(ariaLabel, options) {
  const control = document.createElement("div");
  control.className = "time-series-segmented-control";
  control.setAttribute("role", "group");
  control.setAttribute("aria-label", ariaLabel);

  options.forEach((option) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = `time-series-segment-btn${option.active ? " active" : ""}`;
    button.textContent = option.label;
    button.setAttribute("aria-pressed", option.active ? "true" : "false");
    button.addEventListener("click", option.onClick);
    control.appendChild(button);
  });

  return control;
}

function createTimeSeriesToggleControl(label, checked, onToggle) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = `time-series-toggle${checked ? " active" : ""}`;
  button.setAttribute("role", "switch");
  button.setAttribute("aria-checked", checked ? "true" : "false");
  button.setAttribute("aria-label", `${label}: ${checked ? "on" : "off"}`);
  button.addEventListener("click", onToggle);

  const labelEl = document.createElement("span");
  labelEl.className = "time-series-toggle-label";
  labelEl.textContent = label;
  button.appendChild(labelEl);

  const statusEl = document.createElement("span");
  statusEl.className = "time-series-toggle-status";
  statusEl.textContent = checked ? "On" : "Off";
  button.appendChild(statusEl);

  const switchEl = document.createElement("span");
  switchEl.className = "time-series-toggle-switch";
  switchEl.setAttribute("aria-hidden", "true");
  const thumbEl = document.createElement("span");
  thumbEl.className = "time-series-toggle-thumb";
  switchEl.appendChild(thumbEl);
  button.appendChild(switchEl);

  return button;
}

function createTimeSeriesResetButton(label, onClick, disabled = false) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = "time-series-reset-btn";
  button.textContent = label;
  button.disabled = disabled;
  button.addEventListener("click", onClick);
  return button;
}

function renderChartTabControls(container) {
  const grouped = !state.leaderboardChartBestByTask;
  if (grouped && state.leaderboardChartGroupBy === "model") {
    container.append(createViewOption("task-adjusted", "Task-adjusted", state.leaderboardChartTaskAdjusted, setLeaderboardChartTaskAdjusted,
      "Estimate missing task scores so that models with different tasks can be ranked together"));
  }
  container.append(createViewOption("best-run-per-task", "Best run per task", state.leaderboardChartBestByTask, setLeaderboardChartBestByTask));
  if (!grouped || state.leaderboardModelLayout !== "chart") {
    container.append(createViewOption("show-intervals", "Intervals", state.scatterShowCi, setScatterShowCi,
      "95% confidence intervals and prediction ranges"));
  }
  if (grouped) {
    container.append(createViewOption("detailed-chart", "Detailed chart", state.leaderboardModelLayout === "chart", (enabled) => {
      state.leaderboardModelLayout = enabled ? "chart" : "auto";
      persistUiState();
      renderLeaderboard(state.filtered);
    }, "Bars with the spread of results, tasks and selected tags"));
  }
}

function setupScatterLayout(container) {
  const measure = () => Math.max(260, Math.round(container.clientWidth) || 960);
  const width = measure();
  if (typeof ResizeObserver === "function") {
    let pending = 0;
    scatterLayoutResizeObserver = new ResizeObserver(() => {
      cancelAnimationFrame(pending);
      pending = requestAnimationFrame(() => {
        if (container.isConnected && container.clientWidth && Math.abs(measure() - width) > 8) {
          renderLeaderboard(state.filtered);
        }
      });
    });
    scatterLayoutResizeObserver.observe(container);
  }
  return { width, compact: width < 540 };
}

// One entry per plotted point. Repeated runs are averaged within each task (or
// model) first; ranked models take their task-adjusted score.
function buildScatterEntries(runs, { groupBy, axis, metricKey, comparison, splitTasks }) {
  const scored = runs.filter((run) => Number.isFinite(getMetricValueForRun(run, metricKey)));
  const modelResults = new Map(comparison
    ? buildModelLeaderboardRows(runs, comparison, metricKey).map((row) => [row.model, row]) : []);
  const noGrouping = groupBy === "none";
  const groups = groupRunsBy(scored.map((run) => ({
    run,
    key: noGrouping ? run.filePath : `${splitTasks ? `${run.task}\u001f` : ""}${groupBy === "task" ? run.task : run.model}`,
  })), "key");
  return [...groups.values()].map((members) => {
    const groupRuns = sortRunsByMetric(members.map((member) => member.run), metricKey);
    const representativeRun = groupRuns[0];
    const known = groupRuns.map(axis.value).filter(Number.isFinite);
    const aggregate = noGrouping ? null : buildBalancedGroupAggregate(groupRuns, {
      getUnitKey: (run) => groupBy === "task" ? run.model : run.task,
      getMetricValue: (run) => getMetricValueForRun(run, metricKey),
      getPriceValue: axis.value,
      getConfidenceRows: (unitRuns) => unitRuns.map((run) => getRunMetricConfidence(run, metricKey)),
    });
    const modelResult = groupBy === "model" ? modelResults.get(representativeRun.model) || null : null;
    const ranked = modelResult?.rank != null;
    const adjusted = ranked && !splitTasks;
    const observed = !splitTasks && modelResult ? modelResult.observed
      : aggregate ? aggregate.metricValue : getMetricValueForRun(representativeRun, metricKey);
    const latest = axis.latest && known.length ? Math.max(...known) : null;
    return {
      groupKey: noGrouping ? representativeRun.filePath : groupBy === "task" ? representativeRun.task : representativeRun.model,
      model: groupBy === "task" ? "" : representativeRun.model,
      task: groupBy === "model" && !splitTasks ? "" : representativeRun.task,
      label: noGrouping ? getRunModelDisplayName(representativeRun)
        : groupBy === "task" ? representativeRun.task : getLeaderboardModelLabel(representativeRun, groupRuns),
      runs: groupRuns,
      representativeRun,
      unitCount: noGrouping ? 1 : aggregate.unitCount,
      xValue: axis.latest ? latest : aggregate ? aggregate.priceValue : known[0] ?? null,
      hasKnownValue: known.length > 0,
      unknownValueCount: groupRuns.length - known.length,
      modelResult,
      ranked,
      metricValue: adjusted ? modelResult.adjustment.score : observed,
      observed,
      ci: !state.scatterShowCi ? null : adjusted ? getRankedScatterInterval(modelResult, metricKey)
        : !splitTasks && modelResult ? modelResult.ci
        : noGrouping ? getRunMetricConfidence(representativeRun, metricKey)
        : groupRuns.length === 1 ? getRunMetricConfidence(representativeRun, metricKey) : aggregate.ci,
    };
  });
}

function getScatterEntryStyle(entry, { groupBy, comparison, splitTasks }) {
  const hollow = groupBy === "model" && Boolean(comparison) && !entry.ranked;
  if (!state.scatterShowMarkers) return { shape: "circle", color: hollow ? "var(--muted)" : "var(--accent)", hollow };
  if (groupBy === "task") return { shape: getTaskSeriesShape(entry.task), color: getTaskSeriesColor(entry.task), hollow };
  const style = getModelSeriesStyle(entry.model);
  return { ...style, color: groupBy === "none" && !splitTasks ? getTaskSeriesColor(entry.task) : style.color, hollow };
}

function getScatterEntryDetails(entry, view) {
  const { axis, metricKey, comparison, splitTasks, groupBy } = view;
  const count = entry.runs.length;
  const xText = entry.hasKnownValue ? axis.format(entry.xValue) : axis.unknown;
  return [
    groupBy === "none" || splitTasks ? `${entry.task} / ${entry.label}` : entry.label,
    count > 1 && entry.hasKnownValue ? `${axis.latest ? "latest" : "avg"} ${xText}` : xText,
    entry.modelResult && !splitTasks ? getScatterModelScoreText(entry, comparison, metricKey)
      : `${count > 1 ? "avg " : ""}${formatMetric(metricKey, entry.metricValue)}${entry.ci ? `, 95% interval ${formatInterval(metricKey, entry.ci)}` : ""}`,
    entry.pareto ? "Pareto frontier" : "",
    groupBy === "none" ? `${providerLabel(entry.representativeRun.apiProvider)}, ${formatTs(entry.representativeRun.timestamp)}`
      : splitTasks ? `${formatNum(count, 0)} ${count === 1 ? "run" : "runs"}`
      : formatGroupedAggregateCount(count, entry.unitCount, groupBy === "task" ? "model" : "task", groupBy === "task" ? "models" : "tasks"),
    axis.key === "speed" ? getRequestDurationSourceNote(entry.runs) : "",
    !entry.hasKnownValue || !entry.unknownValueCount ? ""
      : axis.latest ? `${formatNum(entry.unknownValueCount, 0)} run(s) without a date`
      : `${formatNum(entry.unknownValueCount, 0)} run(s) omitted from average ${axis.noun}`,
  ].filter(Boolean);
}

// The scale is shared by every panel, so split plots stay comparable.
function buildScatterScale(entries, view) {
  const { axis, metricKey } = view;
  const xs = entries.filter((entry) => entry.hasKnownValue).map((entry) => entry.xValue);
  const { full, auto } = getScatterMetricDomains(entries, metricKey);
  const fullScale = state.scatterFullScale;
  const low = Math.min(...xs);
  const high = Math.max(...xs);
  // A constant below the smallest positive value makes the scale logarithmic,
  // while zero prices still get a place at its start.
  const lowPositive = Math.min(...xs.filter((value) => value > 0));
  const constant = axis.linear || !xs.length ? 1
    : !fullScale && Number.isFinite(lowPositive) ? lowPositive / (low > 0 ? 20 : 2) : computeSymlogConstant(xs);
  const project = (value) => axis.linear ? value : symlogTransform(value, constant);
  const unproject = (value) => axis.linear ? value : symlogInverse(value, constant);
  let domain = { xMin: 0, xMax: 1 };
  if (xs.length) {
    const span = project(high) - project(low) || (axis.linear ? 24 * 60 * 60 * 1000 : 0.5);
    const start = project(low) - span * 0.04;
    domain = {
      xMin: axis.linear ? start : fullScale ? 0 : Math.max(0, unproject(start)),
      xMax: unproject(project(high) + span * 0.04),
    };
  }
  const y = fullScale ? full : auto;
  domain = { ...domain, yMin: y.min, yMax: y.max };
  const outer = {
    xMin: axis.linear ? domain.xMin : 0, xMax: domain.xMax, yMin: full.min, yMax: full.max,
  };
  const zoom = xs.length ? clampTimeSeriesViewport(state[axis.viewportKey], outer, { x: axis.linear ? 1 : 1e-9, y: 1e-9 }) : null;
  return { hasNumericAxis: xs.length > 0, project, unproject, domain: zoom || domain, zoomed: Boolean(zoom) };
}

// A label goes above or below its point when there is room. A required label
// otherwise takes the nearest free place, or the least crowded one.
function placeScatterLabel({ x, y, half, width, bottom, occupied, required }) {
  const boxAt = (centerX, top) => {
    const center = Math.max(half + 2, Math.min(width - half - 2, centerX));
    return { left: center - half, right: center + half, top, bottom: top + 15 };
  };
  const isInside = (box) => box.top >= 0 && box.bottom <= bottom;
  const getOverlap = (box) => occupied.reduce((sum, other) => sum
    + Math.max(0, Math.min(box.right, other.right) - Math.max(box.left, other.left))
    * Math.max(0, Math.min(box.bottom, other.bottom) - Math.max(box.top, other.top)), 0);
  const near = [boxAt(x, y - 24), boxAt(x, y + 9)].filter(isInside).find((box) => getOverlap(box) === 0);
  if (near || !required) return near;

  const candidates = [];
  for (let offset = 0; offset <= 144; offset += 12) {
    for (const centerX of [x, x - half / 2, x + half / 2, x - half - 10, x + half + 10, x - half - 40, x + half + 40]) {
      candidates.push(boxAt(centerX, y - 7.5 - offset), boxAt(centerX, y - 7.5 + offset));
    }
  }
  return candidates.filter(isInside).map((box) => ({
    box,
    overlap: getOverlap(box),
    distance: Math.hypot(Math.max(box.left - x, 0, x - box.right), Math.max(box.top - y, 0, y - box.bottom)),
  })).sort((a, b) => a.overlap - b.overlap || a.distance - b.distance)[0]?.box
    ?? boxAt(x, Math.max(0, Math.min(bottom - 15, y - 24)));
}

function drawScatterPlot(container, entries, view, scale, layout, index) {
  const { axis, metricKey, showLabels } = view;
  const { width, height, margin, compact, small } = layout;
  const { domain, project, unproject, hasNumericAxis } = scale;
  const wrap = document.createElement("div");
  wrap.className = "time-series-wrap";
  const svg = createSvgNode("svg", {
    viewBox: `0 0 ${width} ${height}`,
    class: "time-series-svg",
    role: "group",
    "aria-label": `${METRIC_LABELS[metricKey]} against ${axis.title}${layout.title ? `, ${layout.title}` : ""}`,
  });
  wrap.appendChild(svg);
  container.appendChild(wrap);

  const unknown = entries.filter((entry) => !entry.hasKnownValue);
  const bandWidth = unknown.length || (layout.reserveBand && small) ? small || compact ? 52 : 80 : 0;
  const bandGap = bandWidth && hasNumericAxis ? 10 : 0;
  const plotLeft = margin.left + bandWidth + bandGap;
  const right = width - margin.right;
  const bottom = height - margin.bottom;
  const plotWidth = Math.max(right - plotLeft, 1);
  const plotHeight = bottom - margin.top;
  const projectedMin = project(domain.xMin);
  const projectedSpan = Math.max(project(domain.xMax) - projectedMin, 1e-9);
  const xToPx = (value) => plotLeft + (project(value) - projectedMin) / projectedSpan * plotWidth;
  const yToPx = (value) => bottom - (value - domain.yMin) / (domain.yMax - domain.yMin) * plotHeight;
  const pxToX = (px) => unproject(projectedMin + (px - plotLeft) / plotWidth * projectedSpan);
  const pxToY = (px) => domain.yMin + (bottom - px) / plotHeight * (domain.yMax - domain.yMin);
  const text = (content, attributes) => {
    const node = createSvgNode("text", attributes);
    node.textContent = content;
    svg.appendChild(node);
    return node;
  };

  const clipId = `scatter-clip-${index}`;
  const clip = createSvgNode("clipPath", { id: clipId });
  clip.appendChild(createSvgNode("rect", { x: margin.left - 1, y: margin.top, width: right - margin.left + 2, height: plotHeight }));
  const defs = createSvgNode("defs");
  defs.appendChild(clip);
  svg.appendChild(defs);

  const yTicks = customAxisTicks(domain.yMin, domain.yMax, small ? 3 : 6);
  yTicks.values.forEach((value) => {
    svg.appendChild(createSvgNode("line", { x1: margin.left, x2: right, y1: yToPx(value), y2: yToPx(value), class: "time-series-grid-line" }));
    text(`${formatNum(value, yTicks.digits)}${isPercentMetric(metricKey) ? "%" : ""}`,
      { x: margin.left - 8, y: yToPx(value) + 4, "text-anchor": "end", class: "time-series-tick" });
  });
  svg.appendChild(createSvgNode("line", { x1: margin.left, x2: right, y1: bottom, y2: bottom, class: "time-series-axis" }));
  if (hasNumericAxis) {
    const maxTicks = Math.max(2, Math.floor(plotWidth / 90));
    const ticks = axis.linear ? buildDateTicks(domain.xMin, domain.xMax, maxTicks)
      : buildCompressedTicks(domain.xMin, domain.xMax, maxTicks).map((value) => ({ value, label: axis.tick(value) }));
    let lastRight = -Infinity;
    ticks.forEach(({ value, label }) => {
      const x = xToPx(value);
      const half = label.length * 3.4;
      if (x - half < lastRight + 8 || x + half > width) return;
      lastRight = x + half;
      text(label, { x, y: bottom + 18, "text-anchor": "middle", class: "time-series-tick" });
    });
  }
  if (unknown.length) {
    svg.appendChild(createSvgNode("line", { x1: plotLeft - bandGap / 2, x2: plotLeft - bandGap / 2, y1: margin.top, y2: bottom, class: "time-series-unknown-band" }));
    text("Unknown", { x: margin.left + bandWidth / 2, y: bottom + 18, "text-anchor": "middle", class: "time-series-tick time-series-unknown-band-label" });
  }

  const overlay = createSvgNode("rect", {
    x: plotLeft, y: margin.top, width: hasNumericAxis ? plotWidth : 0, height: plotHeight,
    class: "time-series-selection-overlay",
  });
  svg.appendChild(overlay);
  appendScatterParetoFrontier(svg, view.frontier, xToPx, yToPx, clipId);

  const { xMin, xMax, yMin, yMax } = domain;
  const xSlack = (project(xMax) - project(xMin)) * 1e-6;
  const visible = entries.filter((entry) => entry.metricValue >= yMin - 1e-9 && entry.metricValue <= yMax + 1e-9
    && (!entry.hasKnownValue || (project(entry.xValue) >= project(xMin) - xSlack && project(entry.xValue) <= project(xMax) + xSlack)));
  const placed = visible.map((entry) => ({
    entry,
    style: getScatterEntryStyle(entry, view),
    x: entry.hasKnownValue ? xToPx(entry.xValue)
      : margin.left + bandWidth / 2 + ((hashOrdinalKey(entry.groupKey) % 1000) / 999 - 0.5) * bandWidth * 0.6,
    y: yToPx(entry.metricValue),
  // Ranked models are drawn last so that they stay on top.
  })).sort((a, b) => Number(a.entry.ranked) - Number(b.entry.ranked) || compareMetricNumbers(b.entry.metricValue, a.entry.metricValue, metricKey));

  const tooltip = document.createElement("div");
  tooltip.className = "scatter-tooltip";
  tooltip.hidden = true;
  tooltip.setAttribute("aria-hidden", "true");
  const showTooltip = ({ entry, x, y }) => {
    const [heading, ...lines] = getScatterEntryDetails(entry, view).flatMap((line) => line.split(" · "));
    const title = document.createElement("strong");
    title.textContent = heading;
    tooltip.replaceChildren(title, ...lines.map((line) => {
      const row = document.createElement("span");
      row.textContent = line;
      return row;
    }));
    tooltip.hidden = false;
    const ratio = svg.clientWidth / width;
    const left = x * ratio > svg.clientWidth / 2 ? x * ratio - tooltip.offsetWidth - 14 : x * ratio + 14;
    tooltip.style.left = `${Math.max(0, Math.min(left, wrap.clientWidth - tooltip.offsetWidth))}px`;
    tooltip.style.top = `${Math.max(0, Math.min(y * ratio - tooltip.offsetHeight / 2, wrap.clientHeight - tooltip.offsetHeight))}px`;
  };

  placed.forEach((point) => {
    const { entry, style, x, y } = point;
    const selected = view.groupBy === "none" && entry.runs.some((run) => run.filePath === state.selectedRunPath) && getRunModalIsOpen();
    const group = createSvgNode("g", {
      class: `time-series-point${selected ? " is-selected" : ""}`,
      tabindex: "0",
      role: "button",
      "aria-label": getScatterEntryDetails(entry, view).join(", "),
    });
    if (entry.model) group.dataset.model = entry.model;
    if (entry.task) group.dataset.task = entry.task;
    if (entry.modelResult) {
      group.dataset.category = entry.ranked ? "ranked" : "other";
      if (entry.ranked) group.dataset.rank = String(entry.modelResult.rank);
    }
    if (entry.pareto) group.dataset.pareto = "true";
    group.dataset.x = String(x);
    group.dataset.y = String(y);
    if (entry.ci) {
      group.appendChild(createSvgNode("line", {
        x1: x, x2: x, y1: yToPx(entry.ci.low), y2: yToPx(entry.ci.high),
        stroke: style.color, class: "time-series-ci-line", "clip-path": `url(#${clipId})`,
      }));
    }
    group.appendChild(createSvgNode("circle", { cx: x, cy: y, r: small ? 7 : 9, class: "time-series-hit" }));
    const mark = buildTimeSeriesShape(style.shape, x, y, small ? 8 : 11, style.hollow ? "var(--bg)" : style.color,
      style.hollow ? style.color : "var(--bg)", style.hollow ? 1.6 : 1);
    mark.classList.add("time-series-mark");
    group.appendChild(mark);
    group.addEventListener("mouseenter", () => { showTooltip(point); view.highlight(view.keysOf(entry)); });
    group.addEventListener("mouseleave", () => { tooltip.hidden = true; view.highlight(null); });
    group.addEventListener("focus", () => showTooltip(point));
    group.addEventListener("blur", () => { tooltip.hidden = true; });
    // Only a single run has details to open. Models and tasks are highlighted.
    const activate = () => view.groupBy === "none" ? openRunModal(entry.representativeRun) : view.togglePin(view.keysOf(entry)[0]);
    group.addEventListener("click", activate);
    group.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        activate();
      }
    });
    svg.appendChild(group);
  });

  // Frontier and top-ranked models get their labels first. Points on the
  // frontier are always labelled; other labels without free room are left out
  // and stay available in the tooltip and legend.
  const labelled = placed.filter(({ entry }) => showLabels || entry.pareto);
  const occupied = placed.map(({ x, y }) => ({ left: x - 8, right: x + 8, top: y - 8, bottom: y + 8 }));
  const tagColors = buildSelectedTagColorMap();
  labelled.sort((a, b) => Number(Boolean(b.entry.pareto)) - Number(Boolean(a.entry.pareto))
    || (a.entry.modelResult?.rank ?? Infinity) - (b.entry.modelResult?.rank ?? Infinity)
    || compareMetricNumbers(a.entry.metricValue, b.entry.metricValue, metricKey)
  ).forEach(({ entry, x, y }) => {
    const label = truncateTimeSeriesLabel(view.groupBy === "none" ? getSelectionAwareScatterRunLabel(entry.representativeRun) || entry.label : entry.label, compact ? 20 : 34);
    const box = placeScatterLabel({ x, y, half: label.length * 3.3 + 3, width, bottom, occupied, required: Boolean(entry.pareto) });
    if (box) {
      occupied.push(box);
      const nodes = [text(label, { x: (box.left + box.right) / 2, y: box.top + 11.5, "text-anchor": "middle", class: `time-series-point-label${entry.pareto ? " is-pareto" : ""}` })];
      const endX = Math.max(box.left, Math.min(x, box.right));
      const endY = Math.max(box.top, Math.min(y, box.bottom));
      const distance = Math.hypot(endX - x, endY - y);
      if (distance > 14) {
        const connector = createSvgNode("line", {
          x1: x + (endX - x) / distance * 7, y1: y + (endY - y) / distance * 7, x2: endX, y2: endY,
          class: "time-series-label-connector", "aria-hidden": "true",
        });
        svg.insertBefore(connector, nodes[0]);
        nodes.push(connector);
      }
      nodes.forEach((node) => {
        if (entry.model) node.dataset.model = entry.model;
        if (entry.task) node.dataset.task = entry.task;
      });
    }
    if (view.groupBy === "none" && hasMultipleSelectedTags()) {
      const badges = createTimeSeriesTagBadgeGroup(getSelectedTagsForRun(entry.representativeRun), tagColors, x + 7, y + 6,
        { minX: margin.left + 2, maxX: right - 2, maxY: bottom - 2 });
      if (badges) svg.appendChild(badges);
    }
  });
  wrap.appendChild(tooltip);

  const selection = createSvgNode("rect", { class: "time-series-selection-box", visibility: "hidden" });
  svg.appendChild(selection);
  if (!hasNumericAxis) return;
  let start = null;
  const plotPoint = (event) => {
    const rect = svg.getBoundingClientRect();
    return {
      x: Math.max(plotLeft, Math.min(right, (event.clientX - rect.left) * width / Math.max(rect.width, 1))),
      y: Math.max(margin.top, Math.min(bottom, (event.clientY - rect.top) * height / Math.max(rect.height, 1))),
    };
  };
  const getBox = (event) => {
    const end = plotPoint(event);
    return { x: Math.min(start.x, end.x), y: Math.min(start.y, end.y), width: Math.abs(start.x - end.x), height: Math.abs(start.y - end.y) };
  };
  overlay.addEventListener("pointerdown", (event) => {
    if (event.button !== 0 || !event.isPrimary) return;
    start = plotPoint(event);
    overlay.setPointerCapture(event.pointerId);
  });
  overlay.addEventListener("pointermove", (event) => {
    if (!start) return;
    Object.entries(getBox(event)).forEach(([key, value]) => selection.setAttribute(key, value));
    selection.setAttribute("visibility", "visible");
  });
  overlay.addEventListener("pointerup", (event) => {
    if (!start) return;
    const box = getBox(event);
    if (box.width < 12 || box.height < 12) return;
    setScatterViewport({
      xMin: pxToX(box.x), xMax: pxToX(box.x + box.width),
      yMin: pxToY(box.y + box.height), yMax: pxToY(box.y),
    });
  });
  overlay.addEventListener("lostpointercapture", () => {
    start = null;
    selection.setAttribute("visibility", "hidden");
  });
  svg.addEventListener("dblclick", () => setScatterViewport(null));
}

function createScatterLegend(title, note, items, view) {
  const section = document.createElement("section");
  section.className = "scatter-legend";
  const head = document.createElement("header");
  const heading = document.createElement("h2");
  heading.textContent = title;
  const detail = document.createElement("span");
  detail.textContent = note;
  head.append(heading, detail);
  const list = document.createElement("div");
  list.className = "scatter-legend-items";
  items.forEach((item) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "scatter-legend-item";
    button.title = item.tooltip;
    button.dataset.legendKey = item.key;
    const name = document.createElement("span");
    name.className = "scatter-legend-name";
    if (item.rank) {
      const rank = document.createElement("span");
      rank.className = "scatter-legend-rank";
      rank.textContent = `${item.rank} `;
      name.append(rank);
    }
    name.append(item.label);
    const x = document.createElement("span");
    x.className = "scatter-legend-x";
    x.textContent = item.x;
    const score = document.createElement("span");
    score.className = "scatter-legend-score";
    score.textContent = item.score;
    button.append(createSeriesMark(item.style), name, x, score);
    button.setAttribute("aria-pressed", String(state.scatterPinnedSeries === item.key));
    button.addEventListener("click", () => view.togglePin(item.key));
    button.addEventListener("mouseenter", () => view.highlight([item.key]));
    button.addEventListener("mouseleave", () => view.highlight(null));
    button.addEventListener("focus", () => view.highlight([item.key]));
    button.addEventListener("blur", () => view.highlight(null));
    list.appendChild(button);
  });
  section.append(head, list);
  return section;
}

function renderScatterLegends(container, runs, entries, view) {
  const { axis, metricKey, groupBy, splitTasks, comparison } = view;
  const missingX = (list) => {
    const count = list.filter((entry) => !entry.hasKnownValue).length;
    return count ? `, ${count} without a known ${axis.noun}` : "";
  };
  const byScore = (a, b) => compareMetricNumbers(a.metricValue, b.metricValue, metricKey) || a.label.localeCompare(b.label);
  const toItem = (entry, overrides = {}) => ({
    key: entry.model ? `model:${entry.model}` : `task:${entry.task}`,
    label: entry.label,
    rank: entry.ranked ? entry.modelResult.rank : null,
    style: getScatterEntryStyle(entry, view),
    x: entry.hasKnownValue ? axis.short(entry.xValue) : axis.missing,
    score: formatScore(metricKey, entry.metricValue),
    tooltip: [
      ...getScatterEntryDetails(entry, { ...view, groupBy: entry.model ? "model" : "task", splitTasks: false }),
      ...(entry.model ? [buildModelLegendPricingTooltip(entry.model, entry.runs)] : []),
    ].filter(Boolean).join("\n"),
    ...overrides,
  });
  const collect = (kind) => buildScatterEntries(runs, { ...view, groupBy: kind, splitTasks: false });
  const add = (title, note, items) => {
    if (items.length) container.appendChild(createScatterLegend(title, note, items, view));
  };
  if (groupBy === "task") {
    add("Tasks", `mean over models${missingX(entries)}`, [...entries].sort(byScore).map((entry) => toItem(entry)));
    return;
  }
  if (groupBy === "none") {
    const marks = state.scatterShowMarkers;
    if (!splitTasks) {
      add("Tasks", marks ? "by colour, with the mean over models" : "mean over models", collect("task").sort((a, b) => a.label.localeCompare(b.label))
        .map((entry) => toItem(entry, { style: { shape: "circle", color: marks ? getTaskSeriesColor(entry.task) : "var(--accent)" } })));
    }
    add("Models", !marks ? "observed mean" : splitTasks ? "colour is the producer, shape the model" : "by shape, with the observed mean",
      collect("model").sort((a, b) => a.label.localeCompare(b.label)).map((entry) => toItem(entry, {
        style: marks ? { ...getModelSeriesStyle(entry.model), ...(splitTasks ? {} : { color: "var(--muted)" }) } : { shape: "circle", color: "var(--accent)" },
      })));
    return;
  }
  const models = splitTasks ? collect("model") : entries;
  if (!comparison) {
    add("Models", `observed score${missingX(models)}`, [...models].sort(byScore).map((entry) => toItem(entry)));
    return;
  }
  const ranked = models.filter((entry) => entry.ranked);
  const other = models.filter((entry) => !entry.ranked);
  add("Ranked models", `adjusted score, filled markers${missingX(ranked)}`,
    ranked.sort((a, b) => a.modelResult.rank - b.modelResult.rank || a.label.localeCompare(b.label)).map((entry) => toItem(entry)));
  add("Too few tasks", `observed score, hollow markers${missingX(other)}`, other.sort(byScore).map((entry) => toItem(entry)));
}

function renderScatterControls(view, scale) {
  const { groupBy, splitTasks } = view;
  const options = els.leaderboardChartToggle;
  options.append(createViewOption("scatter-markers", "Markers", state.scatterShowMarkers,
    (value) => setScatterOption("scatterShowMarkers", value), "Tell models and tasks apart by colour and shape"));
  if (groupBy !== "task") {
    options.append(createViewOption("scatter-split", "Split by task", splitTasks,
      (value) => setScatterOption("scatterSplitTasks", value), "One small plot per task, all on the same scale"));
  }
  if (supportsApproximateCi(view.metricKey) || view.comparison) {
    options.append(createViewOption("show-intervals", "Intervals", state.scatterShowCi, setScatterShowCi,
      "95% confidence intervals and prediction ranges"));
  }
  options.append(createViewOption("scatter-labels", "Labels", view.showLabels,
    (value) => setScatterOption("timeSeriesShowLabels", value), "Names beside the points, where there is room. Points on the Pareto line always keep theirs."));
  if (groupBy === "model") {
    options.append(createViewOption("task-adjusted", "Task-adjusted", state.leaderboardChartTaskAdjusted, setLeaderboardChartTaskAdjusted,
      "Use task-adjusted scores for ranked models and observed means for unranked models"));
  }
  if (scale?.zoomed) {
    els.viewActions.append(createViewAction("reset-zoom", "Reset zoom", () => setScatterViewport(null)));
  }
  els.viewActions.append(createViewAction("scatter-scale", state.scatterFullScale ? "Fit to points" : "Full scale", () => {
    state[view.axis.viewportKey] = null;
    setScatterOption("scatterFullScale", !state.scatterFullScale);
  }));
}

function renderScatterCaption(runs, entries, view, scale) {
  const { axis, metricKey, comparison, splitTasks, groupBy, frontier } = view;
  const caption = document.createElement("p");
  caption.className = "leaderboard-caption";
  caption.textContent = [
    axis.note,
    isLowerBetterMetric(metricKey) ? `${METRIC_LABELS[metricKey]} is lower-is-better.` : "",
    frontier.length > 1 ? "The dotted line joins ranked models that nothing further left beats." : "",
    scale.hasNumericAxis ? "Drag to zoom, double-click to reset." : `None of these points has a known ${axis.noun}.`,
  ].filter(Boolean).join(" ");
  const notes = [
    comparison && comparison.tasks.length ? `Filled markers are ranked models. A rank needs at least ${comparison.minimumObservedTasks} of ${comparison.tasks.length} eligible tasks.` : "",
    comparison && !comparison.tasks.length ? "No eligible completed scores for the regression." : "",
    groupBy !== "none" && !splitTasks ? axis.latest ? "Dates show the latest scored run in each group." : `A model's ${axis.noun} is the mean over its tasks with recorded values, each task counted once.` : "",
    state.scatterShowCi && supportsApproximateCi(metricKey) ? "Vertical lines are 95% confidence intervals from evaluated example counts." : "",
    state.scatterShowCi && !splitTasks && entries.some((entry) => entry.ranked && entry.modelResult.adjustment.predictionRange) ? "For models with estimated task scores they are 95% prediction ranges." : "",
    axis.key === "speed" ? ["Failed retry attempts and resume gaps are excluded. Each batch counts as one request.", getRequestDurationSourceNote(runs)].filter(Boolean).join(" ") : "",
    entries.some((entry) => !entry.hasKnownValue) ? `Points without a known ${axis.noun} stand at the left, under "Unknown".` : "",
    groupBy === "none" ? "Select a point for the details of its run, or a legend entry to highlight it."
      : "Select a point or a legend entry to keep it highlighted.",
  ].filter(Boolean);
  const details = document.createElement("details");
  details.className = "leaderboard-method";
  const summary = document.createElement("summary");
  summary.className = "leaderboard-method-trigger";
  summary.textContent = "How to read this plot";
  const body = document.createElement("p");
  body.textContent = notes.join(" ");
  details.append(summary, body);
  return [caption, details];
}

function expandNumericDomain(minValue, maxValue, options = {}) {
  const clampMin = typeof options.clampMin === "number" ? options.clampMin : null;
  if (!Number.isFinite(minValue) || !Number.isFinite(maxValue)) {
    return { min: clampMin ?? 0, max: clampMin != null ? clampMin + 1 : 1 };
  }
  if (minValue === maxValue) {
    const center = minValue;
    const pad = Math.max(Math.abs(center) * 0.15, options.fallbackPad ?? 1);
    const nextMin = clampMin != null ? Math.max(clampMin, center - pad) : center - pad;
    const nextMax = center + pad;
    if (nextMin === nextMax) {
      return { min: nextMin, max: nextMax + 1 };
    }
    return { min: nextMin, max: nextMax };
  }
  const pad = (maxValue - minValue) * 0.08;
  const nextMin = clampMin != null ? Math.max(clampMin, minValue - pad) : minValue - pad;
  const nextMax = maxValue + pad;
  if (nextMin === nextMax) {
    return { min: nextMin, max: nextMax + 1 };
  }
  return { min: nextMin, max: nextMax };
}

function getScatterMetricDomains(source, metricKey) {
  // Entries only contain intervals when displayed. Fit both endpoints before padding.
  const values = source.flatMap((entry) => [entry.metricValue, entry.ci?.low, entry.ci?.high])
    .filter(Number.isFinite);
  const auto = expandNumericDomain(Math.min(...values), Math.max(...values), {
    fallbackPad: isPercentMetric(metricKey) ? 1 : 0.5,
  });
  const full = isPercentMetric(metricKey)
    ? { min: Math.min(0, ...values), max: Math.max(100, ...values) }
    : { min: Math.min(0, auto.min), max: Math.max(0, auto.max) };
  return { full, auto: { min: Math.max(full.min, auto.min), max: Math.min(full.max, auto.max) } };
}

// Successful request latency; estimated values are explicitly identified in tooltips.
function getAverageSpeedForRun(run) {
  const seconds = safeNum(run && run.meanRequestDurationSeconds);
  return seconds != null && seconds >= 0 ? seconds : null;
}

function getRequestDurationSourceNote(runs) {
  const estimated = runs.filter((run) => run.meanRequestDurationSource === "estimated_elapsed_threads").length;
  const partial = runs.filter((run) => run.meanRequestDurationSource === "logs_partial").length;
  const assumedThreads = runs.filter((run) => run.meanRequestDurationSource === "estimated_elapsed_threads" && run.requestDurationEstimateThreadsAssumed).length;
  return [
    estimated ? `${estimated} run(s) estimated from elapsed time per prediction times threads; may include retry overhead or unknown resume gaps` : "",
    assumedThreads ? `${assumedThreads} estimate(s) assume 1 thread because thread configuration is unavailable` : "",
    partial ? `${partial} run(s) measured from partial duration coverage` : "",
  ].filter(Boolean).join("; ");
}

function getPriceScatterValueForRun(run, mode = state.priceScatterCostMode) {
  const estimatedCostUsd = safeNum(run && run.estimatedCostUsd);
  if (estimatedCostUsd == null) {
    return null;
  }
  if (mode !== "per_prompt") {
    return estimatedCostUsd;
  }
  const predictions = toNonNegativeNumber(getPredictionCountForRun(run));
  return predictions > 0 ? estimatedCostUsd / predictions * 1000 : null;
}

function getRankedScatterInterval(row, metricKey) {
  return row.adjustment.predictionRange || combineApproximateConfidenceRows(
    row.adjustment.breakdown.map((unit) => getMeanMetricConfidence(unit.items, metricKey, unit.score)),
    row.adjustment.score
  );
}

function getScatterModelScoreText(entry, comparison, metricKey) {
  const row = entry.modelResult;
  const ranked = row.rank !== null;
  const score = formatMetric(metricKey, entry.metricValue);
  const details = ranked
    ? [`#${row.rank} ranked`, `Adjusted ${score}`, `Observed ${formatMetric(metricKey, row.observed)}`]
    : ["Unranked", `Observed ${score}`];
  details.push(comparison.tasks.length ? `${row.coverage}/${comparison.tasks.length} eligible tasks` : "No eligible tasks");
  if (entry.ci) {
    const intervalType = ranked && row.adjustment.predictionRange ? "prediction range" : "confidence interval";
    details.push(`95% ${intervalType} ${formatInterval(metricKey, entry.ci)}`);
  }
  if (!ranked) details.push(row.adjustment?.reason || "No eligible completed scores for the regression");
  return details.join(" · ");
}

function getRankedScatterParetoFrontier(entries, metricKey) {
  const ranked = entries.filter((entry) =>
    entry.modelResult?.rank != null && Number.isFinite(entry.xValue) && Number.isFinite(entry.metricValue)
  ).sort((a, b) => a.xValue - b.xValue || compareMetricNumbers(a.metricValue, b.metricValue, metricKey));

  const frontier = [];
  for (const entry of ranked) {
    const best = frontier[frontier.length - 1];
    // At increasing x values, only a better score can extend the frontier.
    // Models at identical nondominated coordinates are all Pareto-optimal.
    if (!best || compareMetricNumbers(entry.metricValue, best.metricValue, metricKey) < 0 ||
        (entry.xValue === best.xValue && entry.metricValue === best.metricValue)) {
      frontier.push(entry);
    }
  }
  return frontier;
}

function appendScatterParetoFrontier(svg, frontier, xToPx, yToPx, clipId) {
  if (frontier.length < 2) return;
  svg.appendChild(createSvgNode("polyline", {
    class: "scatter-pareto-line",
    "clip-path": `url(#${clipId})`,
    "aria-hidden": "true",
    points: frontier.map((entry) => `${xToPx(entry.xValue)},${yToPx(entry.metricValue)}`).join(" "),
  }));
}

function cleanupLeaderboardMetricsScrollAffordance() {
  if (typeof leaderboardMetricsScrollCleanup === "function") {
    leaderboardMetricsScrollCleanup();
    leaderboardMetricsScrollCleanup = null;
  }
}

function setupLeaderboardMetricsScrollAffordance(wrap, hint) {
  cleanupLeaderboardMetricsScrollAffordance();

  const update = () => {
    const maxScrollLeft = Math.max(wrap.scrollWidth - wrap.clientWidth, 0);
    const hasOverflow = maxScrollLeft > 12;
    const atStart = wrap.scrollLeft <= 8;
    const atEnd = maxScrollLeft - wrap.scrollLeft <= 8;

    wrap.classList.toggle("has-horizontal-overflow", hasOverflow);
    wrap.classList.toggle("is-scroll-start", hasOverflow && atStart);
    wrap.classList.toggle("is-scroll-mid", hasOverflow && !atStart && !atEnd);
    wrap.classList.toggle("is-scroll-end", hasOverflow && atEnd);
    hint.classList.toggle("is-visible", hasOverflow && atStart);
  };

  const onScroll = () => update();
  const onResize = () => update();
  let resizeObserver = null;

  wrap.addEventListener("scroll", onScroll, { passive: true });
  window.addEventListener("resize", onResize);

  if (typeof ResizeObserver === "function") {
    resizeObserver = new ResizeObserver(update);
    resizeObserver.observe(wrap);
    const table = wrap.querySelector("table");
    if (table) {
      resizeObserver.observe(table);
    }
  }

  requestAnimationFrame(update);

  leaderboardMetricsScrollCleanup = () => {
    wrap.removeEventListener("scroll", onScroll);
    window.removeEventListener("resize", onResize);
    if (resizeObserver) {
      resizeObserver.disconnect();
    }
  };
}

function renderLeaderboardMetricsTable(container, runs) {
  const sortSpec = resolveLeaderboardMetricsTableSortSpec();
  const tableColumns = normalizeLeaderboardTableColumns(state.leaderboardTableColumns)
    .map((key) => LEADERBOARD_TABLE_COLUMN_BY_KEY.get(key));
  const showSelectedTagBadges = hasMultipleSelectedTags();
  const selectedTagColorMap = buildSelectedTagColorMap();
  if (!runs.length) {
    container.innerHTML = '<p class="muted">No runs match the current filters.</p>';
    return;
  }

  const bestByMetric = new Map(tableColumns.filter((column) => column.type === "metric").map((column) => [
    column.key, getPreferredMetricValue(runs.map(column.value), column.key),
  ]));
  const sorted = [...runs].sort((a, b) => compareLeaderboardMetricsTableRows(a, b, sortSpec));

  const summary = document.createElement("p");
  summary.className = "leaderboard-metrics-summary muted";
  summary.textContent = `${formatNum(runs.length, 0)} ${runs.length === 1 ? "run" : "runs"}`;
  if ([...bestByMetric.values()].some(Number.isFinite)) {
    summary.append(" · Highlighted cells mark preferred metric values");
  }
  container.appendChild(summary);

  const scrollHint = document.createElement("p");
  scrollHint.className = "leaderboard-scroll-note";
  scrollHint.textContent = "Scroll sideways to reveal more columns";
  container.appendChild(scrollHint);

  const wrap = document.createElement("div");
  wrap.className = "leaderboard-metrics-wrap";
  const table = document.createElement("table");
  table.className = "leaderboard-metrics-table";

  const thead = document.createElement("thead");
  const headRow = document.createElement("tr");
  tableColumns.forEach((column) => {
    const isActiveSort = sortSpec.key === column.key;
    const sortLabel = isActiveSort ? (sortSpec.direction === "asc" ? " ↑" : " ↓") : "";
    const th = document.createElement("th");
    th.scope = "col";
    th.dataset.columnKey = column.key;
    th.setAttribute("aria-sort", isActiveSort ? (sortSpec.direction === "asc" ? "ascending" : "descending") : "none");
    const button = document.createElement("button");
    button.type = "button";
    button.className = `sort-head${isActiveSort ? " active" : ""}`;
    button.dataset.sortKey = column.key;
    button.textContent = `${column.label}${sortLabel}`;
    button.setAttribute("aria-label", `Sort by ${column.label}`);
    button.addEventListener("click", () => setLeaderboardMetricsTableSort(column.key));
    th.appendChild(button);
    headRow.appendChild(th);
  });
  thead.appendChild(headRow);
  table.appendChild(thead);

  const tbody = document.createElement("tbody");
  sorted.forEach((run) => {
    const tr = document.createElement("tr");
    tr.className = "clickable-row";
    tr.tabIndex = 0;
    tr.dataset.runPath = run.filePath;
    tr.setAttribute("aria-label", `Open run details for ${getLeaderboardMetricsTableRunLabel(run)} · ${run.fileName}`);
    const open = () => openRunModal(run);
    tr.addEventListener("click", open);
    tr.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        open();
      }
    });

    tableColumns.forEach((column) => {
      const { key } = column;
      const value = column.value(run);
      const td = document.createElement("td");
      td.dataset.columnKey = key;
      if (key === "run") {
        td.className = "leaderboard-run-cell";
        const runTags = showSelectedTagBadges ? getSelectedTagsForRun(run) : [];
        td.title = [value, run.tagsDisplay ? `Tags: ${run.tagsDisplay}` : "", run.fileName].filter(Boolean).join("\n");
        const runContent = document.createElement("span");
        runContent.className = "leaderboard-run-cell-content";
        const runLabel = document.createElement("span");
        runLabel.className = "leaderboard-run-label";
        runLabel.textContent = value;
        runContent.appendChild(runLabel);
        if (runTags.length) {
          const badges = document.createElement("span");
          badges.className = "leaderboard-run-tag-badges";
          runTags.forEach((tag) => badges.appendChild(createHtmlTagBadge(tag, selectedTagColorMap.get(tag), "tag-badge tag-badge-compact")));
          runContent.appendChild(badges);
        }
        td.appendChild(runContent);
      } else {
        const text = column.format ? column.format(value, run) : column.type === "text"
          ? asTrimmedString(value) || "N/A" : formatNum(value, 0);
        td.className = column.type === "text" ? "run-table-text-cell" : "mono";
        td.textContent = text;
        if (column.type === "text") td.title = text;
        const best = bestByMetric.get(key);
        if (Number.isFinite(value) && Number.isFinite(best) && Math.abs(value - best) < 1e-9) {
          td.classList.add("metric-best");
          td.title = `Preferred ${column.label} in current selection`;
        }
      }
      tr.appendChild(td);
    });

    tbody.appendChild(tr);
  });
  table.appendChild(tbody);
  wrap.appendChild(table);
  container.appendChild(wrap);
  setupLeaderboardMetricsScrollAffordance(wrap, scrollHint);
}

function renderLeaderboardScatter(container, runs) {
  const metricKey = state.sortBy;
  const groupBy = state.leaderboardScatterGroupBy;
  const axisKey = getScatterAxisKey();
  const splitTasks = state.scatterSplitTasks && groupBy !== "task";
  const view = {
    metricKey, groupBy, splitTasks,
    axis: { key: axisKey, ...SCATTER_AXES[axisKey] },
    comparison: groupBy === "model" ? getLeaderboardTaskAdjustment(metricKey) : null,
    showLabels: state.timeSeriesShowLabels ?? (groupBy !== "none" && !splitTasks),
    frontier: [],
    keysOf: (entry) => groupBy === "task" || (groupBy === "none" && !splitTasks) ? [`task:${entry.task}`] : [`model:${entry.model}`],
  };
  const entries = buildScatterEntries(runs, view);
  state.scatterHollowModels = new Map(groupBy === "task" ? [] : entries.map((entry) => [entry.model, Boolean(view.comparison) && !entry.ranked]));
  renderSidebarMarks();
  if (!entries.length) {
    renderScatterControls(view, null);
    const empty = document.createElement("p");
    empty.className = "muted";
    empty.textContent = `No runs with ${getMetricPhrase(metricKey)} in the current filter.`;
    container.appendChild(empty);
    return;
  }
  if (view.comparison && !splitTasks) {
    view.frontier = getRankedScatterParetoFrontier(entries, metricKey);
    view.frontier.forEach((entry) => { entry.pareto = true; });
  }
  view.togglePin = (key) => {
    state.scatterPinnedSeries = state.scatterPinnedSeries === key ? null : key;
    view.highlight(null);
  };
  // Hovering previews one series; a selected point or legend entry stays highlighted.
  view.highlight = (keys) => {
    const active = keys || (state.scatterPinnedSeries ? [state.scatterPinnedSeries] : null);
    container.classList.toggle("has-highlight", Boolean(active));
    const matches = (node) => active && active.some((key) => key === `model:${node.dataset.model}` || key === `task:${node.dataset.task}`);
    container.querySelectorAll(".time-series-point, .time-series-point-label, .time-series-label-connector").forEach((node) => node.classList.toggle("is-highlighted", Boolean(matches(node))));
    if (groupBy !== "none") {
      container.querySelectorAll(".time-series-point").forEach((node) => {
        const key = groupBy === "task" ? `task:${node.dataset.task}` : `model:${node.dataset.model}`;
        node.setAttribute("aria-pressed", String(state.scatterPinnedSeries === key));
      });
    }
    container.querySelectorAll(".scatter-legend-item").forEach((node) => {
      node.classList.toggle("is-highlighted", Boolean(active?.includes(node.dataset.legendKey)));
      node.setAttribute("aria-pressed", String(state.scatterPinnedSeries === node.dataset.legendKey));
    });
  };

  const scale = buildScatterScale(entries, view);
  renderScatterControls(view, scale);
  const { width, compact } = setupScatterLayout(container);
  const plots = document.createElement("div");
  plots.className = "scatter-plots";
  container.appendChild(plots);
  if (!splitTasks) {
    drawScatterPlot(plots, entries, view, scale, {
      width, compact, height: compact ? 340 : 460, margin: { top: 18, right: compact ? 10 : 16, bottom: 28, left: compact ? 40 : 46 },
    }, 0);
  } else {
    const columns = Math.max(1, Math.min(4, Math.floor((width + 32) / 260)));
    const panelWidth = Math.floor((width - (columns - 1) * 32) / columns);
    plots.classList.add("is-split");
    plots.style.gridTemplateColumns = `repeat(${columns}, minmax(0, 1fr))`;
    const reserveBand = entries.some((entry) => !entry.hasKnownValue);
    [...groupRunsBy(entries, "task")].sort(([a], [b]) => a.localeCompare(b)).forEach(([task, taskEntries], index) => {
      const panel = document.createElement("section");
      const heading = document.createElement("h2");
      heading.textContent = task;
      heading.title = task;
      panel.appendChild(heading);
      plots.appendChild(panel);
      drawScatterPlot(panel, taskEntries, view, scale, {
        width: panelWidth, height: 230, compact, small: true, reserveBand, title: task,
        margin: { top: 10, right: 8, bottom: 26, left: 40 },
      }, index);
    });
  }
  container.append(...renderScatterCaption(runs, entries, view, scale));
  const legends = document.createElement("div");
  legends.className = "scatter-legends";
  renderScatterLegends(legends, runs, entries, view);
  container.appendChild(legends);
  if (state.scatterPinnedSeries && !legends.querySelector(`[data-legend-key="${CSS.escape(state.scatterPinnedSeries)}"]`)) {
    state.scatterPinnedSeries = null;
  }
  view.highlight(null);
}

function renderLeaderboard(runs) {
  const focusedControl = document.activeElement?.dataset?.viewControl;
  scatterLayoutResizeObserver?.disconnect();
  scatterLayoutResizeObserver = null;
  customChartResizeObserver?.disconnect();
  customChartResizeObserver = null;
  cleanupLeaderboardMetricsScrollAffordance();
  const viewRuns = state.leaderboardTab === "table" ? getFilteredRuns({ includeTemperatureOverrides: true }) : runs;
  renderComparisonSummary(viewRuns);
  renderLeaderboardTabControls();
  els.leaderboardChart.innerHTML = "";

  const panel = document.createElement("div");
  panel.className = `leaderboard-panel leaderboard-panel-${state.leaderboardTab}`;
  els.leaderboardChart.appendChild(panel);
  renderLeaderboardView(panel, viewRuns);
  markSelectedRun();
  if (focusedControl) {
    document.querySelector(`[data-view-control="${focusedControl}"]`)?.focus({ preventScroll: true });
  }
}

function setAgreementRepresentativePolicy(policy) {
  if (!AGREEMENT_REPRESENTATIVE_POLICY_KEYS.has(policy) || state.agreementRepresentativePolicy === policy) {
    return;
  }
  state.agreementRepresentativePolicy = policy;
  persistUiState();
  renderLeaderboard(state.filtered);
  const selectedRun = findRunByPath(state.selectedRunPath);
  if (selectedRun && els.runModal && !els.runModal.classList.contains("hidden")) {
    openRunModal(selectedRun, { syncUrl: false });
  }
}

function setAgreementViewMode(mode) {
  if (!AGREEMENT_VIEW_MODE_KEYS.has(mode) || state.agreementViewMode === mode) {
    return;
  }
  state.agreementViewMode = mode;
  persistUiState();
  renderLeaderboard(state.filtered);
}

function getVisibleRepeatAgreementEntries(runs) {
  const visibleRunStems = new Set((runs || []).map((run) => run.runStem).filter(Boolean));
  const source =
    state.agreementSummary && Array.isArray(state.agreementSummary.repeatGroups)
      ? state.agreementSummary.repeatGroups
      : [];
  return source.filter(
    (entry) =>
      Array.isArray(entry.runStems) &&
      entry.runStems.length >= 2 &&
      entry.runStems.every((runStem) => visibleRunStems.has(runStem))
  );
}

function getVisibleCrossModelAgreementEntries(runs, policy = state.agreementRepresentativePolicy) {
  const visibleRunStems = new Set((runs || []).map((run) => run.runStem).filter(Boolean));
  const crossModel =
    state.agreementSummary && state.agreementSummary.crossModel
      ? state.agreementSummary.crossModel
      : {};
  const source = Array.isArray(crossModel[policy]) ? crossModel[policy] : [];
  return source.filter(
    (entry) =>
      Array.isArray(entry.representatives) &&
      entry.representatives.length >= 2 &&
      entry.representatives.every((representative) => visibleRunStems.has(representative.runStem))
  );
}

function buildVisibleAgreementClusterEntries(source, visibleRunStems) {
  return source
    .map((entry) => {
      const indexMap = new Map();
      const visibleRepresentatives = [];
      (entry.representatives || []).forEach((representative, originalIndex) => {
        if (!representative || !visibleRunStems.has(representative.runStem)) {
          return;
        }
        indexMap.set(originalIndex, visibleRepresentatives.length);
        visibleRepresentatives.push({
          ...representative,
          originalIndex,
        });
      });

      if (visibleRepresentatives.length < 2) {
        return null;
      }

      const visiblePairwise = (entry.pairwise || [])
        .filter(
          (pair) =>
            pair &&
            indexMap.has(pair.a) &&
            indexMap.has(pair.b) &&
            typeof pair.distance === "number" &&
            Number.isFinite(pair.distance)
        )
        .map((pair) => ({
          ...pair,
          a: indexMap.get(pair.a),
          b: indexMap.get(pair.b),
        }));

      return {
        ...entry,
        visibleRepresentatives,
        visiblePairwise,
        visibleRepresentativeCount: visibleRepresentatives.length,
        fullVisible: visibleRepresentatives.length === (entry.representatives || []).length,
      };
    })
    .filter(Boolean);
}

function getVisibleRepeatClusterEntries(runs) {
  const visibleRunStems = new Set((runs || []).map((run) => run.runStem).filter(Boolean));
  const source =
    state.agreementClusters && Array.isArray(state.agreementClusters.repeatGroups)
      ? state.agreementClusters.repeatGroups
      : [];
  return buildVisibleAgreementClusterEntries(source, visibleRunStems);
}

function getVisibleCrossModelClusterEntries(runs, policy = state.agreementRepresentativePolicy) {
  const visibleRunStems = new Set((runs || []).map((run) => run.runStem).filter(Boolean));
  const crossModel =
    state.agreementClusters && state.agreementClusters.crossModel
      ? state.agreementClusters.crossModel
      : {};
  const source = Array.isArray(crossModel[policy]) ? crossModel[policy] : [];
  return buildVisibleAgreementClusterEntries(source, visibleRunStems);
}

function buildOverallAgreementClusterEntry(runs, requestedPolicy = "") {
  if (!state.agreementClusters) return null;
  const allRunsAvailable = Array.isArray(state.agreementClusters.allRuns);
  const policy = requestedPolicy || (allRunsAvailable ? "all_runs" : state.agreementRepresentativePolicy);
  const source = policy === "all_runs" ? state.agreementClusters.allRuns : state.agreementClusters.crossModel?.[policy];
  if (!Array.isArray(source)) return null;

  const runsByStem = new Map((runs || []).map((run) => [run.runStem, run]));
  const models = uniqueNonEmptyStrings((runs || []).map((run) => run.model)).sort((a, b) => a.localeCompare(b));
  const modelIndex = new Map(models.map((model, index) => [model, index]));
  const tasks = new Map();
  const contributingRuns = new Set();
  let variantCount = 0;

  for (const variant of source) {
    const variantPairs = new Map();
    for (const pair of variant.pairwise || []) {
      if (!Number.isFinite(pair.distance)) continue;
      const left = runsByStem.get(variant.representatives[pair.a]?.runStem);
      const right = runsByStem.get(variant.representatives[pair.b]?.runStem);
      if (!left || !right || left.model === right.model) continue;
      const a = modelIndex.get(left.model);
      const b = modelIndex.get(right.model);
      if (a == null || b == null) continue;
      const key = `${Math.min(a, b)}|${Math.max(a, b)}`;
      if (!variantPairs.has(key)) variantPairs.set(key, { sum: 0, count: 0 });
      const aggregate = variantPairs.get(key);
      aggregate.sum += pair.distance;
      aggregate.count += 1;
      contributingRuns.add(left.runStem);
      contributingRuns.add(right.runStem);
    }
    if (!variantPairs.size) continue;
    variantCount += 1;
    const taskKey = variant.taskNameDisplay || variant.taskFingerprint || variant.groupId;
    if (!tasks.has(taskKey)) tasks.set(taskKey, new Map());
    const taskPairs = tasks.get(taskKey);
    for (const [key, variantPair] of variantPairs) {
      if (!taskPairs.has(key)) taskPairs.set(key, { sum: 0, count: 0, runPairs: 0 });
      const aggregate = taskPairs.get(key);
      aggregate.sum += variantPair.sum / variantPair.count;
      aggregate.count += 1;
      aggregate.runPairs += variantPair.count;
    }
  }

  const overallPairs = new Map();
  for (const taskPairs of tasks.values()) {
    for (const [key, taskPair] of taskPairs) {
      if (!overallPairs.has(key)) overallPairs.set(key, { sum: 0, taskCount: 0, variantCount: 0, runPairCount: 0 });
      const aggregate = overallPairs.get(key);
      aggregate.sum += taskPair.sum / taskPair.count;
      aggregate.taskCount += 1;
      aggregate.variantCount += taskPair.count;
      aggregate.runPairCount += taskPair.runPairs;
    }
  }
  const pairwise = Array.from(overallPairs.entries(), ([key, pair]) => {
    const [a, b] = key.split("|").map(Number);
    return { a, b, distance: pair.sum / pair.taskCount, taskCount: pair.taskCount,
      variantCount: pair.variantCount, runPairCount: pair.runPairCount };
  });
  const representatives = models.map((model) => ({ model, provider: "" }));
  return {
    groupId: "overall-models",
    clusterScope: "overall",
    policy,
    taskNameDisplay: "Overall model similarity",
    modelCount: models.length,
    runCount: contributingRuns.size,
    taskCount: tasks.size,
    variantCount,
    visibleRepresentatives: representatives,
    visiblePairwise: pairwise,
    visibleRepresentativeCount: models.length,
    fullVisible: true,
  };
}

function getOverallAgreementComponents(entry) {
  const neighbors = entry.visibleRepresentatives.map(() => []);
  entry.visiblePairwise.forEach((pair) => {
    neighbors[pair.a].push(pair.b);
    neighbors[pair.b].push(pair.a);
  });
  const remaining = new Set(neighbors.map((_, index) => index));
  const components = [];
  while (remaining.size) {
    const first = remaining.values().next().value;
    remaining.delete(first);
    const indices = [first];
    for (let i = 0; i < indices.length; i += 1) {
      for (const neighbor of neighbors[indices[i]]) {
        if (remaining.delete(neighbor)) indices.push(neighbor);
      }
    }
    indices.sort((a, b) => a - b);
    const indexMap = new Map(indices.map((index, i) => [index, i]));
    components.push({
      ...entry,
      visibleRepresentatives: indices.map((index) => entry.visibleRepresentatives[index]),
      visiblePairwise: entry.visiblePairwise.filter((pair) => indexMap.has(pair.a) && indexMap.has(pair.b))
        .map((pair) => ({ ...pair, a: indexMap.get(pair.a), b: indexMap.get(pair.b) })),
      visibleRepresentativeCount: indices.length,
    });
  }
  return components.sort((a, b) => b.visibleRepresentativeCount - a.visibleRepresentativeCount);
}

function computeAverageLinkageDendrogram(leafCount, pairwiseEntries) {
  if (!Number.isInteger(leafCount) || leafCount < 2) {
    return [];
  }

  const distanceLookup = new Map();
  (pairwiseEntries || []).forEach((pair) => {
    if (
      !pair ||
      !Number.isInteger(pair.a) ||
      !Number.isInteger(pair.b) ||
      pair.a < 0 ||
      pair.b < 0 ||
      pair.a === pair.b ||
      typeof pair.distance !== "number" ||
      !Number.isFinite(pair.distance)
    ) {
      return;
    }
    const left = Math.min(pair.a, pair.b);
    const right = Math.max(pair.a, pair.b);
    distanceLookup.set(`${left}|${right}`, pair.distance);
  });

  const activeClusterIds = [];
  const clusterMembers = new Map();
  for (let leafIndex = 0; leafIndex < leafCount; leafIndex += 1) {
    activeClusterIds.push(leafIndex);
    clusterMembers.set(leafIndex, [leafIndex]);
  }

  const linkage = [];
  let nextClusterId = leafCount;

  const getClusterDistance = (leftClusterId, rightClusterId) => {
    const distances = [];
    const leftLeaves = clusterMembers.get(leftClusterId) || [];
    const rightLeaves = clusterMembers.get(rightClusterId) || [];
    leftLeaves.forEach((leftLeaf) => {
      rightLeaves.forEach((rightLeaf) => {
        const left = Math.min(leftLeaf, rightLeaf);
        const right = Math.max(leftLeaf, rightLeaf);
        const distance = distanceLookup.get(`${left}|${right}`);
        if (typeof distance === "number" && Number.isFinite(distance)) {
          distances.push(distance);
        }
      });
    });
    if (!distances.length) {
      return null;
    }
    return distances.reduce((sum, value) => sum + value, 0) / distances.length;
  };

  while (activeClusterIds.length > 1) {
    let bestPair = null;
    let bestSortKey = null;

    for (let leftIndex = 0; leftIndex < activeClusterIds.length; leftIndex += 1) {
      const leftClusterId = activeClusterIds[leftIndex];
      for (let rightIndex = leftIndex + 1; rightIndex < activeClusterIds.length; rightIndex += 1) {
        const rightClusterId = activeClusterIds[rightIndex];
        const distance = getClusterDistance(leftClusterId, rightClusterId);
        if (distance == null) {
          continue;
        }
        const sortKey = [distance, Math.min(leftClusterId, rightClusterId), Math.max(leftClusterId, rightClusterId)];
        if (
          !bestSortKey ||
          sortKey[0] < bestSortKey[0] ||
          (sortKey[0] === bestSortKey[0] &&
            (sortKey[1] < bestSortKey[1] || (sortKey[1] === bestSortKey[1] && sortKey[2] < bestSortKey[2])))
        ) {
          bestSortKey = sortKey;
          bestPair = [leftClusterId, rightClusterId];
        }
      }
    }

    if (!bestPair || !bestSortKey) {
      return null;
    }

    const [leftClusterId, rightClusterId] = bestPair;
    const mergedMembers = [...(clusterMembers.get(leftClusterId) || []), ...(clusterMembers.get(rightClusterId) || [])]
      .slice()
      .sort((a, b) => a - b);
    linkage.push([leftClusterId, rightClusterId, bestSortKey[0], mergedMembers.length]);
    clusterMembers.set(nextClusterId, mergedMembers);
    for (let index = activeClusterIds.length - 1; index >= 0; index -= 1) {
      if (activeClusterIds[index] === leftClusterId || activeClusterIds[index] === rightClusterId) {
        activeClusterIds.splice(index, 1);
      }
    }
    activeClusterIds.push(nextClusterId);
    nextClusterId += 1;
  }

  return linkage;
}

function createAgreementCell(label, primaryText, secondaryText = "") {
  const cell = document.createElement("td");
  cell.dataset.label = label;
  const primary = document.createElement("div");
  primary.className = "agreement-cell-primary";
  primary.textContent = primaryText || "N/A";
  cell.appendChild(primary);
  if (secondaryText) {
    const secondary = document.createElement("div");
    secondary.className = "agreement-cell-secondary muted";
    secondary.textContent = secondaryText;
    cell.appendChild(secondary);
  }
  return cell;
}

function createAgreementMetricCell(label, value) {
  const cell = document.createElement("td");
  cell.dataset.label = label;
  cell.className = "mono";
  cell.textContent = value == null ? "N/A" : formatNum(value, 3);
  return cell;
}

function createAgreementCountCell(label, value) {
  const cell = document.createElement("td");
  cell.dataset.label = label;
  cell.className = "mono";
  cell.textContent = value == null ? "N/A" : formatNum(value, 0);
  return cell;
}

function buildAgreementProviderModelLabel(provider, model) {
  const modelText = asTrimmedString(model);
  const providerText = asTrimmedString(provider);
  if (!providerText) {
    return modelText || "Unknown model";
  }
  return `${modelText || "Unknown model"} (${providerText})`;
}

function formatAgreementClusterTimestamp(ts) {
  const ms = parseTimestampToMs(ts);
  if (!Number.isFinite(ms)) {
    return "";
  }
  return new Date(ms).toLocaleString(undefined, {
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
  });
}

function getAgreementClusterEntityLabel(entry) {
  return entry && entry.clusterScope === "repeat" ? "run" : "model";
}

function getAgreementClusterTotalCount(entry) {
  if (!entry) {
    return 0;
  }
  const fallbackCount = Array.isArray(entry.representatives) ? entry.representatives.length : 0;
  if (entry.clusterScope === "repeat") {
    return safeNum(entry.runCount) || fallbackCount;
  }
  return safeNum(entry.modelCount) || fallbackCount;
}

function buildAgreementClusterSubsetNote(entry) {
  const visibleCount = Array.isArray(entry.visibleRepresentatives) ? entry.visibleRepresentatives.length : 0;
  const totalCount = getAgreementClusterTotalCount(entry);
  const entityLabel = getAgreementClusterEntityLabel(entry);
  const pluralSuffix = visibleCount === 1 ? "" : "s";
  if (entry.fullVisible) {
    return `${formatNum(visibleCount, 0)} visible ${entityLabel}${pluralSuffix}.`;
  }
  return `Recomputed from ${formatNum(visibleCount, 0)} visible of ${formatNum(totalCount, 0)} total ${entityLabel}${totalCount === 1 ? "" : "s"}.`;
}

function buildAgreementClusterLeafLabel(entry, representative) {
  const labelParts = [];
  if (entry && entry.clusterScope === "repeat") {
    labelParts.push(
      formatAgreementClusterTimestamp(representative.timestamp) ||
        asTrimmedString(representative.runStem) ||
        asTrimmedString(representative.metricsFile) ||
        "Run"
    );
  } else {
    labelParts.push(buildAgreementProviderModelLabel(representative.provider, representative.model));
  }
  if (representative.cohenKappa != null) {
    labelParts.push(`Îş ${formatNum(representative.cohenKappa, 3)}`);
  }
  if (representative.cohenKappa != null) {
    labelParts[labelParts.length - 1] = `\u03BA ${formatNum(representative.cohenKappa, 3)}`;
  }
  return labelParts.join(" | ");
}

function getAgreementClusterLeafOrder(leafCount, linkage) {
  if (!Number.isInteger(leafCount) || leafCount <= 0) {
    return [];
  }
  if (!Array.isArray(linkage) || !linkage.length) {
    return Array.from({ length: leafCount }, (_, index) => index);
  }

  const childrenByClusterId = new Map();
  linkage.forEach((step, index) => {
    if (!Array.isArray(step) || step.length < 4) {
      return;
    }
    childrenByClusterId.set(leafCount + index, {
      left: step[0],
      right: step[1],
    });
  });

  const rootClusterId = leafCount + linkage.length - 1;
  const orderedLeaves = [];
  const visit = (clusterId) => {
    if (clusterId < leafCount) {
      orderedLeaves.push(clusterId);
      return;
    }
    const children = childrenByClusterId.get(clusterId);
    if (!children) {
      return;
    }
    visit(children.left);
    visit(children.right);
  };
  visit(rootClusterId);
  if (orderedLeaves.length !== leafCount) {
    return Array.from({ length: leafCount }, (_, index) => index);
  }
  return orderedLeaves;
}

function createAgreementClusterSvg(entry, linkage, options = {}) {
  const leafCount = Array.isArray(entry.visibleRepresentatives) ? entry.visibleRepresentatives.length : 0;
  if (!leafCount || !Array.isArray(linkage) || linkage.length !== leafCount - 1) {
    return null;
  }

  const orderedLeafIndices = getAgreementClusterLeafOrder(leafCount, linkage);
  const leafYByIndex = new Map();
  const branchXByClusterId = new Map();
  const branchYByClusterId = new Map();
  const preview = Boolean(options.preview);
  const overall = entry.clusterScope === "overall";
  const membersByCluster = overall ? new Map() : null;
  const overallPairLookup = overall ? new Map(entry.visiblePairwise.map((pair) => [
    `${Math.min(pair.a, pair.b)}|${Math.max(pair.a, pair.b)}`, pair,
  ])) : null;

  const top = preview ? 5 : Number.isFinite(options.top) ? options.top : 20;
  const bottom = preview ? 5 : Number.isFinite(options.bottom) ? options.bottom : 42;
  const rowGap = preview ? Math.min(12, 72 / Math.max(leafCount - 1, 1)) : Number.isFinite(options.rowGap) ? options.rowGap : 26;
  const width = preview ? 200 : Number.isFinite(options.width) ? options.width : 980;
  const leftLabelWidth = preview ? 0 : Number.isFinite(options.leftLabelWidth) ? options.leftLabelWidth : 370;
  const rightPadding = preview ? 6 : Number.isFinite(options.rightPadding) ? options.rightPadding : 32;
  const tickSteps = Number.isInteger(options.tickSteps) && options.tickSteps > 0 ? options.tickSteps : 4;
  const branchStartX = leftLabelWidth + (preview ? 6 : 16);
  const branchWidth = Math.max(preview ? 1 : 220, width - branchStartX - rightPadding);
  const labelOffsetX = 12;
  const labelX = branchStartX - labelOffsetX;
  const height = top + bottom + Math.max(leafCount - 1, 0) * rowGap;
  const maxDistance = linkage.reduce((max, step) => Math.max(max, safeNum(step[2]) || 0), 0);
  const normalizedMaxDistance = maxDistance > 0 ? maxDistance : 1;
  const toBranchX = (distance) => branchStartX + (Math.max(0, distance) / normalizedMaxDistance) * branchWidth;

  orderedLeafIndices.forEach((leafIndex, orderIndex) => {
    const y = top + orderIndex * rowGap;
    leafYByIndex.set(leafIndex, y);
    branchXByClusterId.set(leafIndex, branchStartX);
    branchYByClusterId.set(leafIndex, y);
    if (membersByCluster) membersByCluster.set(leafIndex, [leafIndex]);
  });

  const svg = createSvgNode("svg", {
    viewBox: `0 0 ${width} ${height}`,
    class: "agreement-cluster-svg",
    "aria-label": `${entry.taskNameDisplay || "Agreement"} similarity tree`,
  });
  if (preview) svg.setAttribute("aria-hidden", "true");
  const leafAreaBottomY = top + Math.max(leafCount - 1, 0) * rowGap;
  const tickLabelY = leafAreaBottomY + 16;

  for (let stepIndex = 0; !preview && stepIndex <= tickSteps; stepIndex += 1) {
    const tickDistance = (maxDistance * stepIndex) / tickSteps;
    const tickX = toBranchX(tickDistance);
    const similarity = Math.max(0, 1 - tickDistance);

    svg.appendChild(
      createSvgNode("line", {
        x1: tickX,
        x2: tickX,
        y1: top - 6,
        y2: leafAreaBottomY + 4,
        class: "agreement-cluster-grid",
      })
    );

    const tickLabel = createSvgNode("text", {
      x: tickX,
      y: tickLabelY,
      "text-anchor": "middle",
      class: "agreement-cluster-tick-label",
    });
    tickLabel.textContent = `${formatNum(similarity * 100, 0)}%`;
    svg.appendChild(tickLabel);
  }

  linkage.forEach((step, mergeIndex) => {
    const [leftClusterId, rightClusterId, distance, mergedLeafCount] = step;
    const clusterId = leafCount + mergeIndex;
    const leftX = branchXByClusterId.get(leftClusterId);
    const rightX = branchXByClusterId.get(rightClusterId);
    const leftY = branchYByClusterId.get(leftClusterId);
    const rightY = branchYByClusterId.get(rightClusterId);
    if (
      typeof leftX !== "number" ||
      typeof rightX !== "number" ||
      typeof leftY !== "number" ||
      typeof rightY !== "number"
    ) {
      return;
    }

    const mergeX = toBranchX(distance);
    const mergeTopY = Math.min(leftY, rightY);
    const mergeBottomY = Math.max(leftY, rightY);
    const mergeY = (leftY + rightY) / 2;

    svg.appendChild(
      createSvgNode("line", {
        x1: mergeX,
        x2: mergeX,
        y1: mergeTopY,
        y2: mergeBottomY,
        class: "agreement-cluster-branch",
      })
    );
    svg.appendChild(
      createSvgNode("line", {
        x1: leftX,
        x2: mergeX,
        y1: leftY,
        y2: leftY,
        class: "agreement-cluster-branch",
      })
    );
    svg.appendChild(
      createSvgNode("line", {
        x1: rightX,
        x2: mergeX,
        y1: rightY,
        y2: rightY,
        class: "agreement-cluster-branch",
      })
    );

    if (!preview) {
      const mergeSimilarity = Math.max(0, 1 - Math.max(0, distance));
      const mergeDot = createSvgNode("circle", {
        cx: mergeX,
        cy: mergeY,
        r: 5.6,
        class: "agreement-cluster-merge-dot",
        tabindex: "0",
      });
      const mergeTitle = createSvgNode("title");
      mergeTitle.textContent = [
        `Merge similarity: ${formatNum(mergeSimilarity * 100, 1)}%`,
        `Disagreement distance: ${formatNum(distance, 3)}`,
        `Merged leaves: ${formatNum(mergedLeafCount, 0)}`,
      ].join("\n");
      if (membersByCluster) {
        const leftMembers = membersByCluster.get(leftClusterId);
        const rightMembers = membersByCluster.get(rightClusterId);
        const taskCounts = [];
        for (const a of leftMembers) {
          for (const b of rightMembers) {
            const pair = overallPairLookup.get(`${Math.min(a, b)}|${Math.max(a, b)}`);
            if (pair) taskCounts.push(pair.taskCount);
          }
        }
        membersByCluster.set(clusterId, [...leftMembers, ...rightMembers]);
        mergeTitle.textContent += `\nCompared model pairs: ${taskCounts.length}/${leftMembers.length * rightMembers.length}`;
        if (taskCounts.length) mergeTitle.textContent += `\nShared tasks per pair: ${Math.min(...taskCounts)}–${Math.max(...taskCounts)}`;
      }
      mergeDot.appendChild(mergeTitle);
      svg.appendChild(mergeDot);
    }

    branchXByClusterId.set(clusterId, mergeX);
    branchYByClusterId.set(clusterId, mergeY);
  });

  orderedLeafIndices.forEach((leafIndex) => {
    const representative = entry.visibleRepresentatives[leafIndex];
    const y = leafYByIndex.get(leafIndex);
    const style = getModelSeriesStyle(representative.model);
    svg.appendChild(
      createSvgNode("circle", {
        cx: branchStartX,
        cy: y,
        r: preview ? Math.min(1.8, rowGap / 2) : 4.5,
        class: "agreement-cluster-leaf-dot",
        fill: style.color,
      })
    );

    if (preview) return;
    const label = createSvgNode("text", {
      x: labelX,
      y: y + 4,
      "text-anchor": "end",
      class: "agreement-cluster-label",
    });
    label.textContent = buildAgreementClusterLeafLabel(entry, representative);
    svg.appendChild(label);
  });

  if (preview) return svg;
  const axisLabel = createSvgNode("text", {
    x: branchStartX + branchWidth / 2,
    y: height - 4,
    "text-anchor": "middle",
    class: "agreement-cluster-axis-label",
  });
  axisLabel.textContent = "Similarity at cut (1 - disagreement distance)";
  svg.appendChild(axisLabel);

  return svg;
}

function getAgreementEntryLinkage(entry) {
  return entry.fullVisible && entry.linkage?.length === entry.visibleRepresentatives.length - 1
    ? entry.linkage : computeAverageLinkageDendrogram(entry.visibleRepresentatives.length, entry.visiblePairwise);
}

function createAgreementTreeButton(clusterEntry, previewSvg = null) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = previewSvg ? "btn agreement-tree-preview" : "btn icon-btn agreement-tree-btn";
  button.title = "Open similarity tree";
  button.setAttribute("aria-label", previewSvg ? "Open similarity tree preview" : "Open similarity tree");
  if (previewSvg) {
    button.appendChild(previewSvg);
  } else {
    button.innerHTML = `
      <svg viewBox="0 0 24 24" aria-hidden="true">
        <path d="M6 4v8"></path>
        <path d="M6 12h6"></path>
        <path d="M12 12v8"></path>
        <path d="M12 20h6"></path>
        <circle cx="6" cy="4" r="1.7"></circle>
        <circle cx="6" cy="12" r="1.7"></circle>
        <circle cx="12" cy="20" r="1.7"></circle>
        <circle cx="18" cy="20" r="1.7"></circle>
      </svg>
    `;
  }
  button.addEventListener("click", () => openAgreementClusterModal(clusterEntry));
  return button;
}

function mergeAgreementTableEntries(summaryEntries, clusterEntries) {
  const clustersById = new Map(clusterEntries.map((entry) => [entry.groupId, entry]));
  const rows = summaryEntries.map((entry) => ({ ...entry, clusterEntry: clustersById.get(entry.groupId) || null }));
  const summarizedIds = new Set(rows.map((entry) => entry.groupId));
  for (const cluster of clusterEntries) {
    if (summarizedIds.has(cluster.groupId)) continue;
    // Keep filtered trees accessible even when the full-group alpha is unavailable.
    rows.push({
      ...cluster,
      clusterEntry: cluster,
      representatives: cluster.visibleRepresentatives,
      modelCount: cluster.visibleRepresentativeCount,
      runCount: cluster.visibleRepresentativeCount,
      alphaNominal: null,
      pairableItemCount: null,
    });
  }
  return rows;
}

function compareAgreementEntries(left, right, mode) {
  const taskOrder = left.taskNameDisplay.localeCompare(right.taskNameDisplay);
  const tieOrder = taskOrder || left.tagsDisplay.localeCompare(right.tagsDisplay)
    || left.taskFingerprint.localeCompare(right.taskFingerprint)
    || left.model.localeCompare(right.model) || left.provider.localeCompare(right.provider)
    || left.groupId.localeCompare(right.groupId);
  const direction = state.agreementSortDirection === "asc" ? 1 : -1;
  if (state.agreementSortKey === "task") return direction * taskOrder || tieOrder;

  const key = state.agreementSortKey === "alpha" ? "alphaNominal" : mode === "repeat" ? "runCount" : "modelCount";
  const a = left[key];
  const b = right[key];
  if (!Number.isFinite(a)) return Number.isFinite(b) ? 1 : tieOrder;
  if (!Number.isFinite(b)) return -1;
  return direction * (a - b) || tieOrder;
}

function setAgreementTableSort(key, direction = null) {
  if (!AGREEMENT_SORT_KEYS.has(key)) return;
  const mobile = document.activeElement?.id === "agreementSortSelect";
  state.agreementSortDirection = direction || (
    state.agreementSortKey === key ? state.agreementSortDirection === "asc" ? "desc" : "asc"
      : key === "task" ? "asc" : "desc"
  );
  state.agreementSortKey = key;
  persistUiState();
  renderLeaderboard(state.filtered);
  els.leaderboardChart.querySelector(mobile ? "#agreementSortSelect" : `.agreement-table [data-sort-key="${key}"]`)?.focus({ preventScroll: true });
}

function createAgreementMobileSort(mode) {
  const field = document.createElement("label");
  field.className = "field agreement-mobile-sort";
  const label = document.createElement("span");
  label.textContent = "Sort by";
  const select = document.createElement("select");
  select.id = "agreementSortSelect";
  const count = mode === "repeat" ? "runs" : "models";
  [
    ["task:asc", "Task (A–Z)"], ["task:desc", "Task (Z–A)"],
    ["count:desc", `Most ${count}`], ["count:asc", `Fewest ${count}`],
    ["alpha:desc", "Highest alpha"], ["alpha:asc", "Lowest alpha"],
  ].forEach(([value, name]) => select.add(new Option(name, value)));
  select.value = `${state.agreementSortKey}:${state.agreementSortDirection}`;
  select.addEventListener("change", () => {
    const [key, direction] = select.value.split(":");
    setAgreementTableSort(key, direction);
  });
  field.append(label, select);
  return field;
}

function createAgreementTable(title, entries, mode) {
  const section = document.createElement("section");
  section.className = "agreement-section";

  const heading = document.createElement("h4");
  heading.textContent = title;
  section.append(heading, createAgreementMobileSort(mode));

  const datasetsByVariant = new Map();
  entries.forEach((entry) => {
    const variant = `${entry.taskNameDisplay}|${entry.normalizedTagKey}`;
    if (!datasetsByVariant.has(variant)) datasetsByVariant.set(variant, new Set());
    if (entry.taskFingerprint) datasetsByVariant.get(variant).add(entry.taskFingerprint);
  });

  const wrap = document.createElement("div");
  wrap.className = "table-wrap agreement-table-wrap";
  const table = document.createElement("table");
  table.className = "agreement-table";
  const headRow = table.createTHead().insertRow();
  const columns = mode === "repeat"
    ? [["Tree"], ["Task", "task"], ["Model"], ["Runs", "count"], ["Repeat α", "alpha"], ["Pairable Items"]]
    : [["Tree"], ["Task", "task"], ["Models", "count"], ["Cross-Model α", "alpha"], ["Pairable Items"], ["Model names"]];
  for (const [label, key] of columns) {
    const th = document.createElement("th");
    th.scope = "col";
    if (label === "Tree") th.className = "agreement-tree-col";
    if (!key) {
      th.textContent = label;
    } else {
      const active = state.agreementSortKey === key;
      th.setAttribute("aria-sort", active ? state.agreementSortDirection === "asc" ? "ascending" : "descending" : "none");
      const button = document.createElement("button");
      button.type = "button";
      button.className = `sort-head${active ? " active" : ""}`;
      button.dataset.sortKey = key;
      button.textContent = label + (active ? state.agreementSortDirection === "asc" ? " ↑" : " ↓" : "");
      button.setAttribute("aria-label", `Sort by ${label}`);
      button.addEventListener("click", () => setAgreementTableSort(key));
      th.appendChild(button);
    }
    headRow.appendChild(th);
  }

  const tbody = table.createTBody();
  for (const entry of [...entries].sort((a, b) => compareAgreementEntries(a, b, mode))) {
    const tr = tbody.insertRow();
    const clusterEntry = entry.clusterEntry;
    const actionCell = tr.insertCell();
    actionCell.className = "agreement-tree-col";
    actionCell.dataset.label = "Tree";
    if (clusterEntry) actionCell.appendChild(createAgreementTreeButton(clusterEntry));
    else actionCell.textContent = "N/A";

    const variant = `${entry.taskNameDisplay}|${entry.normalizedTagKey}`;
    const dataset = entry.taskFingerprint ? `Dataset ${entry.taskFingerprint.slice(0, 8)}` : "";
    const taskCell = createAgreementCell("Task", entry.taskNameDisplay, [
      entry.tagsDisplay, datasetsByVariant.get(variant)?.size > 1 ? dataset : "",
    ].filter(Boolean).join(" · "));
    if (dataset) taskCell.title = `${dataset} · Comparable rows share the dataset fingerprint and normalized tags.`;
    tr.appendChild(taskCell);

    if (mode === "repeat") {
      tr.appendChild(createAgreementCell("Model", buildAgreementProviderModelLabel(entry.provider, entry.model)));
    }
    tr.appendChild(createAgreementCountCell(mode === "repeat" ? "Runs" : "Models", mode === "repeat" ? entry.runCount : entry.modelCount));
    const alphaCell = createAgreementMetricCell(mode === "repeat" ? "Repeat α" : "Cross-Model α", entry.alphaNominal);
    if (entry.alphaNominal == null) alphaCell.title = "Alpha is available for the full precomputed agreement group.";
    tr.appendChild(alphaCell);
    tr.appendChild(createAgreementCountCell("Pairable Items", entry.pairableItemCount));

    if (mode !== "repeat") {
      const names = uniqueNonEmptyStrings((entry.representatives || []).map((representative) => representative.model || "Unknown model"))
        .sort((a, b) => a.localeCompare(b));
      const namesCell = createAgreementCell("Model names", names.join(", "));
      namesCell.className = "agreement-models-cell table-cell-full";
      if (names.length !== entry.modelCount) {
        namesCell.title = `${formatNum(entry.modelCount, 0)} provider/model representatives · ${names.length} distinct model names`;
      }
      if (clusterEntry) {
        const preview = createAgreementClusterSvg(clusterEntry, getAgreementEntryLinkage(clusterEntry), { preview: true });
        if (preview) namesCell.prepend(createAgreementTreeButton(clusterEntry, preview));
      }
      tr.appendChild(namesCell);
    }
  }
  wrap.appendChild(table);
  section.appendChild(wrap);
  return section;
}

function renderAgreementControls(container, overallEntry) {
  if (!container) {
    return;
  }

  const controls = document.createElement("div");
  controls.className = "agreement-controls";

  const modeToggle = createTimeSeriesSegmentedControl("Agreement mode", [
    {
      label: "Same model",
      active: state.agreementViewMode === "same_model",
      onClick: () => setAgreementViewMode("same_model"),
    },
    {
      label: "Cross-Model",
      active: state.agreementViewMode === "cross_model",
      onClick: () => setAgreementViewMode("cross_model"),
    },
  ]);
  modeToggle.classList.add("agreement-mode-toggle");
  controls.appendChild(modeToggle);

  if (state.agreementViewMode === "cross_model") {
    const representativeControls = document.createElement("div");
    representativeControls.className = "agreement-control-group";
    const representativeLabel = document.createElement("span");
    representativeLabel.className = "agreement-control-label";
    representativeLabel.textContent = "Compare by";
    representativeControls.appendChild(representativeLabel);
    const representativeToggle = createTimeSeriesSegmentedControl("Cross-model representative policy", [
      {
        label: AGREEMENT_REPRESENTATIVE_POLICY_LABELS.latest,
        active: state.agreementRepresentativePolicy === "latest",
        onClick: () => setAgreementRepresentativePolicy("latest"),
      },
      {
        label: AGREEMENT_REPRESENTATIVE_POLICY_LABELS.best_accuracy,
        active: state.agreementRepresentativePolicy === "best_accuracy",
        onClick: () => setAgreementRepresentativePolicy("best_accuracy"),
      },
    ]);
    representativeToggle.classList.add("agreement-mode-toggle");
    representativeControls.appendChild(representativeToggle);
    controls.appendChild(representativeControls);
  }

  const overallButton = document.createElement("button");
  overallButton.type = "button";
  overallButton.className = "btn compact-control agreement-overall-btn";
  overallButton.textContent = "Overall model tree";
  overallButton.disabled = !overallEntry?.visiblePairwise.length;
  overallButton.title = overallButton.disabled ? "Comparable model pairs are required"
    : overallEntry.policy === "all_runs" ? "Similarity across all comparable runs in the current filter"
      : "Similarity across the available representative runs in the current filter";
  overallButton.addEventListener("click", () => openAgreementClusterModal(overallEntry));
  controls.appendChild(overallButton);

  container.appendChild(controls);
}

function renderAgreement(container, runs) {
  if (!container) {
    return;
  }
  container.classList.add("agreement-panel");
  container.innerHTML = "";

  if (!state.agreementSummary && !state.agreementClusters && !state.deferredAgreementClusters) {
    container.innerHTML =
      '<p class="muted">Agreement data unavailable. Recalculate metrics locally to generate the agreement summary and clustering artifacts.</p>';
    return;
  }

  const clustersLoading = Boolean(state.deferredAgreementClusters);
  if (clustersLoading) requestDeferredAgreementClusters();
  renderAgreementControls(container, buildOverallAgreementClusterEntry(runs));

  const showCrossModel = state.agreementViewMode === "cross_model";
  const repeatEntries = showCrossModel ? [] : getVisibleRepeatAgreementEntries(runs);
  const crossEntries = showCrossModel
    ? getVisibleCrossModelAgreementEntries(runs, state.agreementRepresentativePolicy)
    : [];
  const clusterEntries = showCrossModel
    ? getVisibleCrossModelClusterEntries(runs, state.agreementRepresentativePolicy)
    : getVisibleRepeatClusterEntries(runs);
  const entries = mergeAgreementTableEntries(showCrossModel ? crossEntries : repeatEntries, clusterEntries);

  const meta = document.createElement("p");
  meta.className = "agreement-note muted";
  const generatedText = state.agreementSummary?.generatedAt
    ? ` Generated ${formatTs(state.agreementSummary.generatedAt)}.`
    : "";
  meta.textContent =
    showCrossModel
      ? `Cross-model alpha uses one representative per provider/model (${AGREEMENT_REPRESENTATIVE_POLICY_LABELS[state.agreementRepresentativePolicy]}). Rows distinguish dataset fingerprints and experiment tags.${generatedText}`
      : `Same-model alpha uses repeated runs within a comparable dataset and tag variant.${generatedText}`;
  container.appendChild(meta);

  if (clustersLoading) {
    const loading = document.createElement("p");
    loading.className = "muted";
    loading.textContent = "Loading agreement similarity trees...";
    container.appendChild(loading);
  }

  if (!entries.length) {
    if (clustersLoading) return;
    const empty = document.createElement("p");
    empty.className = "muted";
    empty.textContent = "No comparable agreement groups in the current filter.";
    container.appendChild(empty);
    return;
  }

  if (entries.some((entry) => entry.alphaNominal == null)) {
    const note = document.createElement("p");
    note.className = "muted";
    note.textContent = "Alpha is available for fully represented agreement groups. Tree previews also show filtered groups using their visible runs.";
    container.appendChild(note);
  }
  container.appendChild(createAgreementTable(showCrossModel ? "Cross-Model" : "Same model", entries, showCrossModel ? "cross" : "repeat"));
}

function requestDeferredAgreementClusters() {
  const pending = state.deferredAgreementClusters;
  if (!pending || pending.promise || state.isLoading) return;
  pending.promise = pending.load().catch((error) => {
    if (state.deferredAgreementClusters === pending) {
      state.warnings.push({
        file: AGREEMENT_CLUSTERS_FILENAME,
        message: `Agreement clusters could not be loaded: ${error.message}`,
      });
    }
    return null;
  }).then((clusters) => {
    if (state.deferredAgreementClusters !== pending) return;
    state.agreementClusters = clusters;
    state.deferredAgreementClusters = null;
    updateSourceStatus();
    if (state.leaderboardTab === "agreement") {
      renderLeaderboard(state.filtered);
      applyPendingSharedDetailViews();
    }
  });
}

function renderBestByTask(container, runs) {
  const metricKey = state.sortBy;
  const items = [...groupRunsBy(sortRunsByMetric(
    runs.filter((run) => Number.isFinite(getMetricValueForRun(run, metricKey))), metricKey), "task").values()].map((taskRuns) => taskRuns[0]);
  if (!items.length) {
    container.innerHTML = `<p class="muted">No task-level ${getMetricPhrase(metricKey)} data found.</p>`;
    return;
  }
  const visibleCount = getVisibleItemCount("bestByTaskVisibleCount", BEST_BY_TASK_PAGE_SIZE, items.length);
  mountScoreTable(container, () => ({
    label: "Best run per task", nameHeading: "Task", metricKey,
    nodes: items.slice(0, visibleCount).map((run) => ({
      ...createScoreRunNode(run, metricKey, run.task),
      sub: getRunModelDisplayName(run),
    })),
    columns: [{ key: "observed", label: "Score" }],
  }));
  if (items.length > visibleCount) {
    container.appendChild(
      createMetricRevealControls({
        shownCount: visibleCount,
        totalCount: items.length,
        pageSize: BEST_BY_TASK_PAGE_SIZE,
        itemLabel: "task-leading runs",
        onShowMore: () => {
          state.bestByTaskVisibleCount = Math.min(items.length, visibleCount + BEST_BY_TASK_PAGE_SIZE);
          renderLeaderboard(state.filtered);
        },
        onShowAll: () => {
          state.bestByTaskVisibleCount = items.length;
          renderLeaderboard(state.filtered);
        },
      })
    );
  }
  renderScoreCaption(`The single best run for each task, by any model.${isLowerBetterMetric(metricKey) ? " Lower is better." : ""}`, null, metricKey, "How scores work");
}

function getPredictionCountForRun(run) {
  return run.predictionCount ?? run.totalExamples ?? run.truthLabelCount ?? 0;
}

const TOKEN_SEGMENTS = [
  { key: "uncached", label: "Uncached input", color: "var(--accent)" },
  { key: "cached", label: "Cached input", color: "color-mix(in srgb, var(--accent) 68%, var(--bg))" },
  { key: "output", label: "Output excluding thinking", color: "color-mix(in srgb, var(--accent) 44%, var(--bg))" },
  { key: "thinking", label: "Thinking", color: "color-mix(in srgb, var(--accent) 24%, var(--bg))" },
];

const RADAR_COLORS = [1, 2, 3, 4, 5, 6, 7, 8].map((index) => `var(--c${index})`);
const PRODUCER_SERIES_ORDER = ["OpenAI", "Google", "Anthropic", "Alibaba", "DeepSeek", "Moonshot AI", "Z.ai"];
const TASK_SERIES_COLORS = ["--c1", "--c2", "--c3", "--c4", "--c5", "--c6", "--c7", "--c8", "--c0", "--ink"].map((name) => `var(${name})`);
// Outlines about 11 units wide around the origin.
const SERIES_SHAPES = {
  circle: "M-4.5 0a4.5 4.5 0 1 0 9 0a4.5 4.5 0 1 0-9 0Z",
  square: "M-4-4H4V4H-4Z",
  diamond: "M0-5.6L5.6 0L0 5.6L-5.6 0Z",
  triangle: "M0-5L5.2 4H-5.2Z",
  triangle_down: "M0 5L5.2-4H-5.2Z",
  plus: "M-1.7-5H1.7V-1.7H5V1.7H1.7V5H-1.7V1.7H-5V-1.7H-1.7Z",
  star: "M0-5.6L1.5-1.9L5.3-1.7L2.4.8L3.3 4.6L0 2.5L-3.3 4.6L-2.4.8L-5.3-1.7L-1.5-1.9Z",
  triangle_right: "M5 0L-4 5.2V-5.2Z",
  triangle_left: "M-5 0L4 5.2V-5.2Z",
  cross: "M-5-2.8L-2.8-5L0-2.2L2.8-5L5-2.8L2.2 0L5 2.8L2.8 5L0 2.2L-2.8 5L-5 2.8L-2.2 0Z",
  pentagon: "M0-5.2L5-1.6L3.1 4.3H-3.1L-5-1.6Z",
  bow_tie: "M-5-4.4L0-1.2L5-4.4V4.4L0 1.2L-5 4.4Z",
  hexagon: "M-5 0L-2.5-4.4H2.5L5 0L2.5 4.4H-2.5Z",
};
const SELECTED_TAG_BADGE_COLORS = ["#6ea8ff", "#50e3c2", "#ffb36b", "#f472b6", "#facc15", "#22d3ee", "#fb7185", "#4ade80"];
let modelSeriesStyleCache = { runs: null, styles: new Map() };

function hashOrdinalKey(value) {
  const text = String(value || "");
  let hash = 2166136261;
  for (let index = 0; index < text.length; index += 1) {
    hash ^= text.charCodeAt(index);
    hash = Math.imul(hash, 16777619);
  }
  return hash >>> 0;
}

function getStableOrdinalIndex(value, paletteSize, universe = [], namespace = "") {
  if (!Number.isFinite(paletteSize) || paletteSize <= 0) {
    return 0;
  }
  const normalized = asTrimmedString(value);
  if (!normalized) {
    return 0;
  }
  if (Array.isArray(universe) && universe.length) {
    const universeIndex = universe.findIndex((entry) => asTrimmedString(entry) === normalized);
    if (universeIndex >= 0) {
      return universeIndex % paletteSize;
    }
  }
  return hashOrdinalKey(`${namespace}:${normalized}`) % paletteSize;
}

function getTaskSeriesColor(taskName) {
  return TASK_SERIES_COLORS[getStableOrdinalIndex(taskName, TASK_SERIES_COLORS.length, state.tasks, "task-color")];
}

function getTaskSeriesShape(taskName) {
  const shapes = Object.keys(SERIES_SHAPES);
  return shapes[getStableOrdinalIndex(taskName, shapes.length, state.tasks, "task-shape")];
}

function getProducerColor(producer) {
  const index = PRODUCER_SERIES_ORDER.indexOf(producer);
  return index < 0 ? "var(--c0)" : `var(--c${index + 1})`;
}

function areModelMarksShown() {
  return state.leaderboardTab === "scatter" && state.scatterShowMarkers && state.leaderboardScatterGroupBy !== "task"
    && (state.leaderboardScatterGroupBy !== "none" || state.scatterSplitTasks);
}

// Colour is the producer and shape the model. Shapes repeat only after 13
// models of one producer. Models with scores on at least half of the tasks
// come first, so a repeated shape usually differs in being filled or hollow.
// The full catalogue decides, so filters never change a model's shape.
function buildModelSeriesStyleMap() {
  if (modelSeriesStyleCache.runs === state.runs) return modelSeriesStyleCache.styles;
  const shapes = Object.keys(SERIES_SHAPES);
  const comparable = state.runs.filter((run) => run.accuracy !== null && !isTemperatureOverrideRun(run));
  const needed = Math.ceil(new Set(comparable.map((run) => run.task)).size / 2);
  const tasksByModel = groupRunsBy(comparable, "model");
  const used = new Map();
  const styles = new Map();
  const models = [...state.models].map((model) => ({
    model, covered: new Set((tasksByModel.get(model) || []).map((run) => run.task)).size >= needed,
  }));
  models.sort((a, b) => Number(b.covered) - Number(a.covered)).forEach(({ model, covered }) => {
    const producers = getModelProducers(model);
    const producer = PRODUCER_SERIES_ORDER.find((name) => producers.has(name)) || "";
    const index = used.get(producer) || 0;
    used.set(producer, index + 1);
    styles.set(model, { color: getProducerColor(producer), shape: shapes[index % shapes.length], covered });
  });
  modelSeriesStyleCache = { runs: state.runs, styles };
  return styles;
}

function getModelSeriesStyle(modelName) {
  const normalized = asTrimmedString(modelName);
  const shapes = Object.keys(SERIES_SHAPES);
  return buildModelSeriesStyleMap().get(normalized)
    || { color: "var(--c0)", shape: shapes[getStableOrdinalIndex(normalized, shapes.length, [], "model-shape")] };
}

function formatScatterUsd(value) {
  if (value === 0) return "$0";
  return `$${value.toLocaleString(undefined, value >= 100 ? { maximumFractionDigits: 2, minimumFractionDigits: 2 } : value >= 1
    ? { maximumFractionDigits: 2, minimumFractionDigits: 2 } : { maximumSignificantDigits: 2, minimumSignificantDigits: 2 })}`;
}

function formatUsdTick(value) {
  return `$${Number(value.toPrecision(3)).toLocaleString(undefined, { maximumFractionDigits: 6 })}`;
}

function formatScatterDate(ms) {
  return new Date(ms).toLocaleDateString(getPreferredLocales(), { day: "numeric", month: "short", year: "numeric" });
}

// 1-2-5 steps on the compressed scale. Decades win when there is little room.
function buildCompressedTicks(min, max, maxTicks) {
  const candidates = min <= 0 && max >= 0 ? [0] : [];
  for (let exponent = -6; exponent <= 6; exponent += 1) {
    [1, 2, 5].forEach((multiplier) => {
      const tick = Number(`${multiplier}e${exponent}`);
      if (tick >= min && tick <= max) candidates.push(tick);
    });
  }
  const positive = candidates.filter((value) => value > 0);
  if (positive.length < 2) return customAxisTicks(min, max, Math.min(4, maxTicks)).values;
  if (candidates.length <= maxTicks) return candidates;
  const decades = candidates.filter((value) => value === 0 || Number.isInteger(Math.round(Math.log10(value) * 1e6) / 1e6));
  let chosen = decades.length >= 3 ? decades : candidates;
  while (chosen.length > maxTicks) chosen = chosen.filter((_, index) => index % 2 === 0);
  return chosen;
}

function buildDateTicks(min, max, maxTicks) {
  const day = 24 * 60 * 60 * 1000;
  const days = (max - min) / day;
  const locales = getPreferredLocales();
  if (days <= 2) {
    return customAxisTicks(min, max, Math.min(3, maxTicks)).values.map((value) => ({
      value, label: new Date(value).toLocaleString(locales, { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" }),
    }));
  }
  const ticks = [];
  const start = new Date(min);
  if (days <= 150) {
    const step = [1, 2, 5, 7, 14, 28, 56].find((size) => days / size <= maxTicks) || 56;
    for (let offset = 1; ; offset += step) {
      const value = new Date(start.getFullYear(), start.getMonth(), start.getDate() + offset).getTime();
      if (value > max) break;
      ticks.push({ value, label: new Date(value).toLocaleDateString(locales, { day: "numeric", month: "short" }) });
    }
    return ticks;
  }
  const step = [1, 2, 3, 6, 12, 24].find((size) => days / 30.4 / size <= maxTicks) || 48;
  const firstMonth = start.getFullYear() * 12 + start.getMonth() + 1;
  for (let month = Math.ceil(firstMonth / step) * step; ; month += step) {
    const value = new Date(Math.floor(month / 12), month % 12, 1).getTime();
    if (value > max) break;
    ticks.push({ value, label: new Date(value).toLocaleDateString(locales, { month: "short", year: "numeric" }) });
  }
  return ticks;
}

function toNonNegativeNumber(value) {
  return typeof value === "number" && Number.isFinite(value) && value > 0 ? value : 0;
}

function getVisibleItemCount(stateKey, defaultCount, totalCount) {
  if (!Number.isFinite(totalCount) || totalCount <= 0) {
    return 0;
  }
  const rawValue = Number(state[stateKey]);
  const fallback = Number.isFinite(defaultCount) && defaultCount > 0 ? Math.floor(defaultCount) : totalCount;
  const normalized = Number.isFinite(rawValue) && rawValue > 0 ? Math.floor(rawValue) : fallback;
  return Math.max(1, Math.min(totalCount, normalized));
}

function createMetricRevealControls({
  shownCount,
  totalCount,
  pageSize,
  itemLabel = "items",
  summaryText = "",
  onShowMore,
  onShowAll,
}) {
  if (!Number.isFinite(totalCount) || totalCount <= shownCount) {
    return null;
  }

  const controls = document.createElement("div");
  controls.className = "metric-reveal-controls";

  const note = document.createElement("p");
  note.className = "muted";
  note.textContent =
    summaryText || `Showing ${formatNum(shownCount, 0)} of ${formatNum(totalCount, 0)} ${itemLabel}.`;
  controls.appendChild(note);

  const actions = document.createElement("div");
  actions.className = "metric-reveal-actions";

  const remaining = totalCount - shownCount;
  if (typeof onShowMore === "function" && remaining > 0) {
    const loadMoreBtn = document.createElement("button");
    loadMoreBtn.type = "button";
    loadMoreBtn.className = "btn metric-reveal-btn";
    loadMoreBtn.textContent = `Load ${formatNum(Math.min(pageSize, remaining), 0)} more`;
    loadMoreBtn.addEventListener("click", onShowMore);
    actions.appendChild(loadMoreBtn);
  }

  if (typeof onShowAll === "function") {
    const showAllBtn = document.createElement("button");
    showAllBtn.type = "button";
    showAllBtn.className = "btn metric-reveal-btn";
    showAllBtn.textContent = "Show all";
    showAllBtn.addEventListener("click", onShowAll);
    actions.appendChild(showAllBtn);
  }

  if (actions.childElementCount) {
    controls.appendChild(actions);
  }

  return controls;
}

function createRunTokenProfile(run) {
  const section = document.createElement("section");
  section.className = "run-token-profile detail-raw";
  const heading = document.createElement("h4");
  heading.textContent = "Prompt Token Profile";
  section.appendChild(heading);

  const predictions = getPredictionCountForRun(run);
  const tokenCount = (value) => Number.isFinite(value) ? Math.max(0, value) : null;
  const inputTotal = tokenCount(run.inputTokensTotal);
  const cachedTotal = tokenCount(run.cachedInputTokensTotal ?? run.cachedTokens);
  const outputTotal = tokenCount(run.outputTokensTotal);
  const thinkingTotal = tokenCount(run.thinkingTokensTotal);
  const reportedUncached = tokenCount(run.nonCachedInputTokensTotal);
  // The benchmark records cached input within total input and thinking within total output.
  // Subtract those subsets before stacking so each reported token is counted once.
  const totals = {
    uncached: reportedUncached ?? (inputTotal === null ? null : Math.max(0, inputTotal - (cachedTotal ?? 0))),
    cached: cachedTotal,
    output: outputTotal === null ? null : Math.max(0, outputTotal - (thinkingTotal ?? 0)),
    thinking: thinkingTotal,
  };
  const hasTokens = Object.values(totals).some(Number.isFinite);
  const total = Object.values(totals).reduce((sum, value) => sum + (value ?? 0), 0);
  const canAverage = Number.isFinite(predictions) && predictions > 0 && hasTokens;
  const meta = document.createElement("p");
  meta.className = "run-token-profile-meta";
  meta.textContent = `Average reported tokens / prediction ${formatNum(canAverage ? total / predictions : null, 2)} · Predictions ${formatNum(predictions, 0)} · Estimated cost ${formatUsd(run.estimatedCostUsd)}`;
  section.appendChild(meta);
  if (!hasTokens) {
    const empty = document.createElement("p");
    empty.className = "muted";
    empty.textContent = "No token usage recorded for this run.";
    section.appendChild(empty);
    return section;
  }

  const track = document.createElement("div");
  track.className = "token-stack-track";
  track.setAttribute("role", "img");
  track.setAttribute("aria-label", "Distribution of reported tokens");
  const legend = document.createElement("div");
  legend.className = "token-legend";
  TOKEN_SEGMENTS.forEach((segment) => {
    const value = totals[segment.key];
    const label = segment.key === "uncached" && cachedTotal === null && reportedUncached === null ? "Input (cache split unavailable)"
      : segment.key === "output" && thinkingTotal === null ? "Output (thinking split unavailable)" : segment.label;
    const average = canAverage && value !== null ? value / predictions : null;
    const item = document.createElement("div");
    item.className = "token-legend-item";
    item.dataset.tokenSegment = segment.key;
    const swatch = document.createElement("span");
    swatch.className = "token-legend-swatch";
    swatch.style.background = segment.color;
    swatch.setAttribute("aria-hidden", "true");
    const name = document.createElement("span");
    name.textContent = label;
    const values = document.createElement("strong");
    values.textContent = `${formatNum(average, 2)} avg · ${formatNum(value, 0)} total`;
    item.append(swatch, name, values);
    legend.appendChild(item);
    const fill = document.createElement("div");
    fill.className = "token-segment";
    fill.dataset.tokenSegment = segment.key;
    fill.style.width = `${total > 0 ? (value ?? 0) / total * 100 : 0}%`;
    fill.style.background = segment.color;
    fill.title = `${label}: ${values.textContent}`;
    track.appendChild(fill);
  });
  section.append(track, legend);
  return section;
}

function truncateRadarAxisLabel(label, maxChars = 22) {
  const text = String(label || "").replace(/\s+/g, " ").trim();
  if (text.length <= maxChars) {
    return text;
  }
  return `${text.slice(0, maxChars - 1)}...`;
}

function getRadarSeriesColor(index) {
  // The first profiles take the shared series colours; further ones turn the
  // colour wheel by the golden angle, so neighbours stay apart.
  return RADAR_COLORS[index] || `hsl(${Math.round(index * 137.5) % 360}, 65%, 55%)`;
}

function buildRadarAxisDataset(runs, metricKey, axisMode) {
  const axesCandidates = (
    axisMode === "tag"
      ? (
          state.selectedTags.length
            ? state.selectedTags
            : [...new Set(runs.flatMap((run) => run.tags || []))].sort((a, b) => a.localeCompare(b))
        )
      : (
          state.selectedTasks.length
            ? state.selectedTasks
            : [...new Set(runs.map((run) => run.task))].sort((a, b) => a.localeCompare(b))
        )
  ).filter((axisValue) =>
    runs.some((run) =>
      axisMode === "tag"
        ? (run.tags || []).includes(axisValue)
        : run.task === axisValue
    )
  );

  const namedModelsOnly = state.selectedModels.length > 0 && !state.modelFilters.producers.length;
  const modelCandidates = (namedModelsOnly
    ? state.selectedModels
    : [...new Set(runs.map((run) => run.model))].sort((a, b) => a.localeCompare(b))
  ).filter((model) => runs.some((run) => run.model === model));

  const series = modelCandidates.map((model) => {
    const values = axesCandidates.map((axisValue) => {
      const matches = runs.filter((run) =>
        run.model === model &&
        (axisMode === "tag" ? (run.tags || []).includes(axisValue) : run.task === axisValue)
      );
      const numeric = matches
        .map((run) => getMetricValueForRun(run, metricKey))
        .filter((value) => typeof value === "number" && Number.isFinite(value));
      if (!numeric.length) {
        return null;
      }
      return numeric.reduce((sum, value) => sum + value, 0) / numeric.length;
    });
    const validValues = values.filter((value) => typeof value === "number" && Number.isFinite(value));
    const mean = validValues.length
      ? validValues.reduce((sum, value) => sum + value, 0) / validValues.length
      : null;
    return { model, values, mean };
  });
  const populatedSeries = series.filter((row) =>
    row.values.some((value) => typeof value === "number" && Number.isFinite(value))
  );

  const usesAutoRanking = !namedModelsOnly;
  const orderedSeries = usesAutoRanking
    ? [...populatedSeries].sort((a, b) => {
        const diff = compareMetricNumbers(a.mean, b.mean, metricKey);
        if (diff !== 0) return diff;
        return a.model.localeCompare(b.model);
      })
    : populatedSeries;
  const visibleCount = usesAutoRanking
    ? getVisibleItemCount("radarVisibleSeriesCount", Infinity, orderedSeries.length)
    : orderedSeries.length;
  const visibleSeries = orderedSeries.slice(0, visibleCount);

  return {
    axes: axesCandidates,
    series: visibleSeries,
    hiddenModelCount: Math.max(0, orderedSeries.length - visibleSeries.length),
    totalSeriesCount: orderedSeries.length,
    canLimit: usesAutoRanking && orderedSeries.length > RADAR_MODEL_PAGE_SIZE,
  };
}

function normalizeRadarValue(rawValue, axisMax, metricKey, scaleMode) {
  if (typeof rawValue !== "number" || !Number.isFinite(rawValue)) {
    return isLowerBetterMetric(metricKey) ? 1 : 0;
  }

  if (metricKey === "cohen_kappa") {
    const clamped = Math.max(-1, Math.min(1, rawValue));
    const linearRatio = (clamped + 1) / 2;
    if (scaleMode === "contrast") {
      const gamma = 2.5;
      return Math.pow(linearRatio, gamma);
    }
    return linearRatio;
  }

  const maxValue = Math.max(1, toNonNegativeNumber(axisMax));
  const clampedValue = Math.min(maxValue, toNonNegativeNumber(rawValue));
  const linearRatio = Math.max(0, Math.min(1, clampedValue / maxValue));
  if (scaleMode === "contrast") {
    const gamma = 2.5;
    return Math.pow(linearRatio, gamma);
  }
  return linearRatio;
}

function buildRadarSeriesTitle(row, tasks, metricKey) {
  const lines = [`Model: ${row.model}`, `Avg: ${formatMetric(metricKey, row.mean)}`];
  tasks.forEach((task, index) => {
    lines.push(`${task}: ${formatMetric(metricKey, row.values[index])}`);
  });
  return lines.join("\n");
}

function setActiveRadarSeries(svg, activePolygon) {
  const polygons = svg.querySelectorAll(".radar-series");
  const hasActive = Boolean(activePolygon);
  svg.classList.toggle("radar-hover-active", hasActive);
  polygons.forEach((polygon) => {
    polygon.classList.toggle("radar-series-active", polygon === activePolygon);
  });
}

function buildRadarSvg(tasks, seriesRows, metricKey, scaleMode) {
  const ns = "http://www.w3.org/2000/svg";
  const size = 360;
  const center = size / 2;
  const radius = 126;
  const metricIsPercent = isPercentMetric(metricKey);
  const axisMaxima = tasks.map((_, index) => {
    if (metricIsPercent) {
      return 100;
    }
    if (metricKey === "cohen_kappa") {
      return 1;
    }
    return Math.max(
      ...seriesRows.map((row) => toNonNegativeNumber(row.values[index])),
      1
    );
  });

  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("class", "radar-svg");
  svg.setAttribute("viewBox", `0 0 ${size} ${size}`);
  svg.setAttribute("role", "img");
  svg.setAttribute(
    "aria-label",
    `Radar chart comparing model metric profiles across selected dimensions using ${scaleMode === "contrast" ? "contrast" : "linear"} scaling`
  );

  const angleFor = (index) => -Math.PI / 2 + (2 * Math.PI * index) / tasks.length;
  const pointAt = (angle, dist) => [center + Math.cos(angle) * dist, center + Math.sin(angle) * dist];

  for (let step = 1; step <= 5; step += 1) {
    const dist = (radius * step) / 5;
    const points = tasks
      .map((_, index) => pointAt(angleFor(index), dist))
      .map((xy) => xy.join(","))
      .join(" ");
    const ring = document.createElementNS(ns, "polygon");
    ring.setAttribute("class", "radar-grid");
    ring.setAttribute("points", points);
    svg.appendChild(ring);
  }

  tasks.forEach((task, index) => {
    const [x2, y2] = pointAt(angleFor(index), radius);
    const axisLine = document.createElementNS(ns, "line");
    axisLine.setAttribute("class", "radar-axis");
    axisLine.setAttribute("x1", String(center));
    axisLine.setAttribute("y1", String(center));
    axisLine.setAttribute("x2", String(x2));
    axisLine.setAttribute("y2", String(y2));
    svg.appendChild(axisLine);

    const [lx, ly] = pointAt(angleFor(index), radius + 18);
    const text = document.createElementNS(ns, "text");
    text.setAttribute("class", "radar-label");
    text.setAttribute("x", String(lx));
    text.setAttribute("y", String(ly));
    text.setAttribute("text-anchor", lx >= center + 8 ? "start" : lx <= center - 8 ? "end" : "middle");
    text.textContent = truncateRadarAxisLabel(task);
    const title = document.createElementNS(ns, "title");
    title.textContent = String(task || "");
    text.appendChild(title);
    svg.appendChild(text);
  });

  seriesRows.forEach((row, idx) => {
    const color = getRadarSeriesColor(idx);
    const points = tasks
      .map((_, axisIndex) => {
        const rawValue = row.values[axisIndex];
        const axisMax = axisMaxima[axisIndex] || 1;
        const normalized = normalizeRadarValue(rawValue, axisMax, metricKey, scaleMode);
        return pointAt(angleFor(axisIndex), radius * normalized);
      })
      .map((xy) => xy.join(","))
      .join(" ");
    const polygon = document.createElementNS(ns, "polygon");
    polygon.setAttribute("class", "radar-series");
    polygon.setAttribute("points", points);
    polygon.setAttribute("fill", color);
    polygon.setAttribute("stroke", color);
    polygon.setAttribute("aria-label", buildRadarSeriesTitle(row, tasks, metricKey));
    const title = document.createElementNS(ns, "title");
    title.textContent = buildRadarSeriesTitle(row, tasks, metricKey);
    polygon.appendChild(title);
    polygon.addEventListener("mouseenter", () => setActiveRadarSeries(svg, polygon));
    polygon.addEventListener("mouseleave", () => setActiveRadarSeries(svg, null));
    svg.appendChild(polygon);
  });

  return svg;
}

function renderRadarPanel(panel, runs) {
  const metricKey = state.sortBy;
  const metricLabel = METRIC_LABELS[metricKey] || metricKey;
  const axisMode = state.radarAxis;
  const scaleMode = state.radarScale;
  const axisLabel = RADAR_AXIS_LABELS[axisMode] || "Axis";
  const header = document.createElement("h4");
  header.className = "token-radar-header";
  header.textContent = `Profile by ${axisLabel.toLowerCase()} (${metricLabel})`;
  panel.appendChild(header);

  if (isLowerBetterMetric(metricKey)) {
    const note = document.createElement("p");
    note.className = "muted";
    note.textContent = `${metricLabel} is lower-is-better. Smaller shapes indicate better calibration.`;
    panel.appendChild(note);
  }

  const controls = document.createElement("div");
  controls.className = "radar-controls";

  const scaleControls = document.createElement("div");
  scaleControls.className = "radar-control-group";
  const scaleLabelEl = document.createElement("span");
  scaleLabelEl.className = "radar-control-label";
  scaleLabelEl.textContent = "Scale";
  scaleControls.appendChild(scaleLabelEl);

  const scaleToggle = createTimeSeriesSegmentedControl("Radar scale mode", [
    {
      label: RADAR_SCALE_LABELS.linear,
      active: scaleMode === "linear",
      onClick: () => setRadarScale("linear"),
    },
    {
      label: RADAR_SCALE_LABELS.contrast,
      active: scaleMode === "contrast",
      onClick: () => setRadarScale("contrast"),
    },
  ]);
  scaleToggle.classList.add("radar-mode-toggle");
  scaleControls.appendChild(scaleToggle);
  controls.appendChild(scaleControls);

  panel.appendChild(controls);

  const dataset = buildRadarAxisDataset(runs, metricKey, axisMode);
  if (dataset.axes.length < 3) {
    const msg = document.createElement("p");
    msg.className = "muted";
    msg.textContent = `Select at least 3 ${axisLabel.toLowerCase()}s to render a radar profile.`;
    panel.appendChild(msg);
    return;
  }
  if (!dataset.series.length) {
    const msg = document.createElement("p");
    msg.className = "muted";
    msg.textContent = `No model data for the selected metric/${axisLabel.toLowerCase()}s.`;
    panel.appendChild(msg);
    return;
  }

  const wrap = document.createElement("div");
  wrap.className = `radar-wrap${dataset.series.length > RADAR_MODEL_PAGE_SIZE ? " is-dense" : ""}`;
  const svg = buildRadarSvg(dataset.axes, dataset.series, metricKey, scaleMode);
  wrap.appendChild(svg);

  const legend = document.createElement("div");
  legend.className = "radar-legend";
  const polygons = svg.querySelectorAll(".radar-series");
  // Listed by name; idx keeps each model's colour and shape in the chart.
  const legendRows = dataset.series.map((row, idx) => ({ row, idx }))
    .sort((a, b) => a.row.model.localeCompare(b.row.model));
  legendRows.forEach(({ row, idx }) => {
    const entry = document.createElement("div");
    entry.className = "radar-legend-row";
    entry.tabIndex = 0;
    ["mouseenter", "focus"].forEach((type) => entry.addEventListener(type, () => setActiveRadarSeries(svg, polygons[idx])));
    ["mouseleave", "blur"].forEach((type) => entry.addEventListener(type, () => setActiveRadarSeries(svg, null)));
    const line = document.createElement("span");
    line.className = "radar-legend-line";
    line.style.background = getRadarSeriesColor(idx);
    const text = document.createElement("span");
    text.className = "mono";
    text.textContent = `${row.model} | avg ${row.mean == null ? "N/A" : formatMetric(metricKey, row.mean)}`;
    entry.appendChild(line);
    entry.appendChild(text);
    legend.appendChild(entry);
  });
  wrap.appendChild(legend);

  if (dataset.canLimit && !dataset.hiddenModelCount) {
    els.viewActions.append(createViewAction("radar-limit", `Top ${RADAR_MODEL_PAGE_SIZE} only`, () => {
      state.radarVisibleSeriesCount = RADAR_MODEL_PAGE_SIZE;
      renderLeaderboard(state.filtered);
    }));
  }
  if (dataset.hiddenModelCount > 0) {
    wrap.appendChild(
      createMetricRevealControls({
        shownCount: dataset.series.length,
        totalCount: dataset.totalSeriesCount,
        pageSize: RADAR_MODEL_PAGE_SIZE,
        itemLabel: "models",
        summaryText: `Showing ${formatNum(dataset.series.length, 0)} of ${formatNum(dataset.totalSeriesCount, 0)} models ranked by average ${metricLabel.toLowerCase()}.`,
        onShowMore: () => {
          state.radarVisibleSeriesCount = Math.min(
            dataset.totalSeriesCount,
            dataset.series.length + RADAR_MODEL_PAGE_SIZE
          );
          renderLeaderboard(state.filtered);
        },
        onShowAll: () => {
          state.radarVisibleSeriesCount = null;
          renderLeaderboard(state.filtered);
        },
      })
    );
  }

  panel.appendChild(wrap);

  // Measure after insertion so the viewport includes the complete axis labels.
  const fitLabels = () => {
    if (!svg.isConnected) {
      return;
    }
    const bounds = svg.getBBox();
    const padding = 12;
    svg.setAttribute("viewBox", `${bounds.x - padding} ${bounds.y - padding} ${bounds.width + padding * 2} ${bounds.height + padding * 2}`);
  };
  fitLabels();
  if (document.fonts) {
    document.fonts.ready.then(fitLabels);
  }
}

function findRunByPath(path) {
  if (!path) {
    return null;
  }
  return state.runs.find((run) => run.filePath === path) || null;
}

let detailTooltipId = 0;

function createDetailItem(label, value, options = {}) {
  const wrapper = document.createElement("div");
  wrapper.className = "detail-item";
  const labelEl = document.createElement("span");
  labelEl.className = "label";
  labelEl.textContent = label;
  const valueEl = document.createElement("div");
  valueEl.className = "value mono";
  valueEl.textContent = value == null || value === "" ? "N/A" : String(value);
  wrapper.appendChild(labelEl);
  wrapper.appendChild(valueEl);

  if (options.tooltip && Array.isArray(options.tooltip.lines) && options.tooltip.lines.length) {
    detailTooltipId += 1;
    const tooltipId = `detail-tooltip-${detailTooltipId}`;
    wrapper.classList.add("detail-item-with-tooltip");
    wrapper.tabIndex = 0;
    wrapper.setAttribute("aria-describedby", tooltipId);

    const hintEl = document.createElement("span");
    hintEl.className = "detail-tooltip-hint";
    hintEl.setAttribute("aria-hidden", "true");
    hintEl.textContent = "i";
    labelEl.appendChild(hintEl);

    const tooltipEl = document.createElement("span");
    tooltipEl.id = tooltipId;
    tooltipEl.className = "detail-tooltip";
    tooltipEl.setAttribute("role", "tooltip");

    if (options.tooltip.title) {
      const titleEl = document.createElement("strong");
      titleEl.className = "detail-tooltip-title";
      titleEl.textContent = options.tooltip.title;
      tooltipEl.appendChild(titleEl);
    }

    options.tooltip.lines.forEach((line) => {
      const lineEl = document.createElement("span");
      lineEl.className = "detail-tooltip-line";
      lineEl.textContent = line;
      tooltipEl.appendChild(lineEl);
    });
    wrapper.appendChild(tooltipEl);
  }

  return wrapper;
}

function buildRunCostTooltip(run) {
  const pricing = run && run.pricing;
  const calculation = pricing && pricing.pricingCalculation;
  if (!calculation || !Array.isArray(calculation.components)) {
    return null;
  }

  const provider = asTrimmedString(calculation.providerKey) || "unknown provider";
  const model = asTrimmedString(calculation.modelKey || (run && run.model)) || "unknown model";
  const tier = asTrimmedString(calculation.pricingTier) || "standard";
  const priceUnit = safeNum(calculation.tokenPriceUnit) || 1000000;
  const priceUnitLabel = priceUnit === 1000000 ? "1M tokens" : `${formatNum(priceUnit, 0)} tokens`;
  const lines = [
    `Model: ${provider} / ${model}`,
    `Pricing tier: ${tier}`,
  ];
  if (asTrimmedString(calculation.referenceNote)) {
    lines.push(`Rate basis: ${calculation.referenceNote}`);
  }

  calculation.components.forEach((component) => {
    const tokens = toNonNegativeNumber(component && component.tokens);
    const rate = safeNum(component && component.rateUsdPerMillionTokens);
    const cost = toNonNegativeNumber(component && component.costUsd);
    const componentLabel = asTrimmedString(component && component.label) || "Tokens";
    if (rate === null) {
      lines.push(
        `${componentLabel}: ${formatNum(tokens, 0)} tokens; no catalog rate (unused) = ${formatDetailedUsd(cost)}`
      );
      return;
    }
    lines.push(
      `${componentLabel}: ${formatNum(tokens, 0)} tokens × ${formatDetailedUsd(rate)} / ${priceUnitLabel} = ${formatDetailedUsd(cost)}`
    );
  });

  lines.push(`Estimated total: ${formatDetailedUsd(calculation.totalUsd)}`);
  return {
    title: pricing.pricingBasis === "api_equivalent" ? "API-equivalent pricing calculation (current catalogue)" : "Pricing calculation (current catalogue)",
    lines,
  };
}

function createLinkDetailItem(label, href, hint = "") {
  const wrapper = document.createElement("div");
  wrapper.className = "detail-item";
  const labelEl = document.createElement("span");
  labelEl.className = "label";
  labelEl.textContent = label;

  const valueEl = document.createElement("div");
  valueEl.className = "value mono";

  const link = document.createElement("a");
  link.href = href;
  link.target = "_blank";
  link.rel = "noopener noreferrer";
  link.className = "detail-link";
  link.textContent = "Open";
  valueEl.appendChild(link);

  const hintText = hint || href;
  if (hintText) {
    const hintEl = document.createElement("div");
    hintEl.className = "muted";
    hintEl.textContent = hintText;
    valueEl.appendChild(hintEl);
  }

  wrapper.appendChild(labelEl);
  wrapper.appendChild(valueEl);
  return wrapper;
}

function createChartsDetailItem(charts) {
  const wrapper = document.createElement("div");
  wrapper.className = "detail-item detail-raw";
  const labelEl = document.createElement("span");
  labelEl.className = "label";
  labelEl.textContent = "Metric Charts";
  wrapper.appendChild(labelEl);

  const grid = document.createElement("div");
  grid.className = "chart-preview-grid";

  charts.forEach((chart) => {
    const link = document.createElement("a");
    link.href = chart.href;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    link.className = "chart-preview";

    const img = document.createElement("img");
    img.src = chart.href;
    img.alt = chart.label;
    img.loading = "lazy";
    img.addEventListener("error", () => {
      link.classList.add("missing");
      img.remove();
    });

    const caption = document.createElement("span");
    caption.textContent = chart.label;

    link.appendChild(img);
    link.appendChild(caption);
    grid.appendChild(link);
  });

  wrapper.appendChild(grid);
  return wrapper;
}

function buildRunResourceLinks(run) {
  const metricsPath = run.filePath;
  const canonicalMetrics = String(run.fileName || "").toLowerCase().endsWith("__metrics.json");
  const heatmapFile = canonicalMetrics
    ? `${run.runStem}__heatmap.png`
    : `${run.runStem}_confusion_heatmap.png`;
  const calibrationFile = canonicalMetrics
    ? `${run.runStem}__calibration.png`
    : `${run.runStem}_calibration.png`;
  const logFile = `${run.runStem}.log`;
  const outputFile = `${run.runStem}.csv`;
  const inputFile = `${run.task}.csv`;

  return {
    metrics: metricsPath,
    heatmap: replaceFileNameInPath(metricsPath, heatmapFile),
    calibration: replaceFileNameInPath(metricsPath, calibrationFile),
    log: replaceFileNameInPath(mapMetricsPathToSiblingDir(metricsPath, "logs"), logFile),
    output: replaceFileNameInPath(mapMetricsPathToSiblingDir(metricsPath, "output"), outputFile),
    input: replaceFileNameInPath(mapMetricsPathToSiblingDir(metricsPath, "input"), inputFile),
  };
}

function createRunDetailGroup(title, preview = "", open = false) {
  const group = document.createElement("details");
  group.className = "run-detail-group detail-raw";
  group.open = open;
  const summary = document.createElement("summary");
  const heading = document.createElement("span");
  heading.textContent = title;
  summary.appendChild(heading);
  if (preview) {
    const hint = document.createElement("span");
    hint.className = "run-detail-preview muted";
    hint.textContent = preview;
    summary.appendChild(hint);
  }
  const content = document.createElement("div");
  content.className = "details-grid run-detail-group-body";
  group.append(summary, content);
  return { group, content };
}

function fillRunDetailsContent(run, detailsMessage = "") {
  if (!run) {
    els.runModalMeta.textContent = "No run selected.";
    els.runModalContent.innerHTML = "";
    return;
  }
  const raw = run.rawMetrics || {};
  const config = run.runConfig || {};
  const controls = run.controlSummary || {};
  const repeat = getRepeatAgreementForRun(run);
  const cross = getCrossModelAgreementForRun(run, state.agreementRepresentativePolicy);
  const policy = AGREEMENT_REPRESENTATIVE_POLICY_LABELS[state.agreementRepresentativePolicy] || state.agreementRepresentativePolicy;
  const pct = (value) => value == null ? "N/A" : `${formatNum(value, 2)}%`;
  const score = (value) => value == null ? "N/A" : formatNum(value, 3);
  const display = (value) => {
    if (value == null || value === "") return "N/A";
    return typeof value === "object" ? JSON.stringify(value, null, 2) : String(value);
  };
  const fieldLabel = (key) => key.replaceAll("_", " ").replace(/\b\w/g, (letter) => letter.toUpperCase());
  const configured = (key) => config[key] ?? controls.configured?.[key];
  const addPairs = (parent, pairs) => pairs.forEach(([label, value, options]) => {
    parent.appendChild(createDetailItem(label, display(value), options));
  });
  const addFields = (parent, source, fields) => addPairs(parent,
    fields.filter(([key]) => source?.[key] != null).map(([key, label]) => [label, source[key]])
  );
  const addGroup = (title, preview = "", open = false) => {
    const { group, content } = createRunDetailGroup(title, preview, open);
    els.runModalContent.appendChild(group);
    return content;
  };
  const stopReason = raw.stop_reason;
  const status = stopReason ? `Stopped: ${stopReason}` : "No recorded stop reason";
  const costLabel = run.pricing?.pricingBasis === "api_equivalent"
    ? "Cost at API Rates"
    : "Estimated Cost";
  els.runModalMeta.textContent = run.fileName;
  els.runModalContent.innerHTML = "";

  const overview = document.createElement("div");
  overview.className = "details-grid detail-raw run-detail-overview";
  overview.setAttribute("role", "group");
  overview.setAttribute("aria-label", "Run summary");
  els.runModalContent.appendChild(overview);
  addPairs(overview, [
    ["Task", run.task], ["Model", run.model], ["Provider", run.provider],
    ["Timestamp", formatTs(run.timestamp)], ["Run Status", status],
    ["Accuracy", pct(run.accuracy)], ["Macro F1", pct(run.macroF1)],
    ["Evaluated Examples", formatNum(run.totalExamples, 0)],
    [costLabel, formatUsd(run.estimatedCostUsd), { tooltip: buildRunCostTooltip(run) }],
  ]);

  els.runModalContent.appendChild(createRunTokenProfile(run));
  const evaluation = addGroup("Evaluation", `Accuracy ${pct(run.accuracy)} · F1 ${pct(run.macroF1)}`, true);
  addPairs(evaluation, [
    ["Task Description", run.taskDescription], ["Tags", run.tagsDisplay], ["Accuracy", pct(run.accuracy)],
    ["Cohen's Kappa", score(run.cohenKappa)], ["Macro F1", pct(run.macroF1)],
    ["Macro Precision", pct(run.macroPrecision)], ["Macro Recall", pct(run.macroRecall)],
    ["Predictions", formatNum(run.predictionCount, 0)], ["Evaluated Examples", formatNum(run.totalExamples, 0)],
    ["Truth Label Count", formatNum(run.truthLabelCount, 0)],
    ["Label Metrics Available", run.labelMetricsAvailable], ["Label Metrics Reason", run.labelMetricsReason],
  ]);

  const links = buildRunResourceLinks(run);
  if (run.catalogueOnly) {
    const notice = document.createElement("p");
    notice.className = "muted";
    notice.setAttribute("role", "status");
    notice.textContent = detailsMessage || "Loading full metrics details...";
    els.runModalContent.appendChild(notice);
    els.runModalContent.appendChild(createLinkDetailItem("Metrics JSON", run.metricsSourcePath, run.fileName));
    return;
  }
  evaluation.appendChild(createChartsDetailItem([{ label: "Heatmap Preview", href: links.heatmap }]));
  const calibration = raw.calibration_metrics || {};
  const confidence = addGroup("Confidence & calibration", `ECE ${pct(run.calibrationEce)} · ${formatNum(run.calibrationSampleCount, 0)} samples`);
  addPairs(confidence, [
    ["Calibration ECE", pct(run.calibrationEce)], ["Calibration MCE", pct(run.calibrationMce)],
    ["Brier Score", score(run.calibrationBrierScore)], ["Calibration Samples", formatNum(run.calibrationSampleCount, 0)],
    ["Calibration Available", calibration.available], ["Calibration Bins", calibration.bin_count],
    ["Confidence Source", config.confidence_source],
  ]);
  confidence.appendChild(createChartsDetailItem([{ label: "Calibration Preview", href: links.calibration }]));
  const agreement = addGroup("Agreement", `Repeat α ${score(repeat?.alphaNominal)} · Cross-model α ${score(cross?.alphaNominal)}`);
  addPairs(agreement, [
    ["Repeat α", score(repeat?.alphaNominal)], ["Repeat Runs", formatNum(repeat?.runCount, 0)],
    [`Cross-Model α (${policy})`, score(cross?.alphaNominal)], ["Cross-Model Models", formatNum(cross?.modelCount, 0)],
  ]);

  const model = addGroup("Model & generation", run.provider);
  const metadata = { ...(run.modelDetails?.model_metadata || {}), ...run.modelDetails };
  addPairs(model, [["Model", run.model], ["Provider", run.provider]]);
  addFields(model, metadata, [
    ["model_requested", "Model Requested"], ["model_for_requests", "Model For Requests"],
    ["model_observed", "Observed Model"], ["claude_code_version", "Claude Code Version"],
    ["codex_version", "Codex CLI Version"], ["codex_reasoning_efforts", "Applied Reasoning Effort"],
    ["antigravity_version", "Antigravity CLI Version"],
    ["model_source", "Model Source"], ["quantization", "Quantization"],
    ["context_size", "Context Size"], ["max_output_tokens", "Max Output Tokens"],
    ["api_base_url", "API Base URL"], ["chat_completions_endpoint", "Chat Completions Endpoint"],
    ["decisions_endpoint", "Decisions Endpoint"],
  ]);
  addPairs(model, ["temperature", "top_p", "top_k", "thinking_level", "reasoning_effort", "effort", "verbosity", "service_tier"]
    .map((key) => [fieldLabel(key), configured(key)]));

  const prompt = addGroup("Prompt strategy", config.prompt_layout || raw.prompt_layout || "");
  const systemPrompt = createDetailItem("System Prompt", config.system_prompt);
  systemPrompt.classList.add("detail-raw", "detail-system-prompt");
  prompt.appendChild(systemPrompt);
  addPairs(prompt, [["Prompt Layout", config.prompt_layout ?? raw.prompt_layout]]);
  addFields(prompt, config, [
    ["few_shot_examples", "Few-shot Examples"], ["prompt_batch_size", "Prompt Batch Size"],
    ["enable_cot", "Encourage Reasoning"], ["no_explanation", "Explanations Disabled"],
    ["logprobs", "Logprobs"], ["span_verification", "Span Verification"],
  ]);

  const execution = addGroup("Execution & request controls", `${formatRunRuntime(run)} · ${formatNum(run.requestsTotal, 0)} attempts`);
  addPairs(execution, [
    ["Runtime", formatRunRuntime(run)],
    ["Mean Successful Request Duration", run.meanRequestDurationSeconds == null ? "N/A" : `${formatNum(run.meanRequestDurationSeconds, 3)} s/request`],
    ["Request Duration Source", run.meanRequestDurationSource || "unavailable"],
    ["Request Duration Samples", raw.request_duration_sample_count],
    ["Request Duration Estimate Threads", raw.request_duration_estimate_threads],
    ["Request Duration Threads Assumed", raw.request_duration_estimate_threads_assumed],
    ["First Prompt", formatTs(run.firstPromptTimestamp)],
    ["Last Prompt", formatTs(run.lastPromptTimestamp)], ["Stop Reason", stopReason],
    ["Requests (attempts_total)", formatNum(run.requestsTotal, 0)], ["Attempts With Usage", formatNum(run.attemptsWithUsage, 0)],
    ["Attempts With Control Telemetry", controls.attempts_with_control_telemetry],
  ]);
  addFields(execution, config, [
    ["threads", "Threads"], ["max_retries", "Max Retries"], ["retry_delay", "Retry Delay"],
    ["request_interval_ms", "Request Interval (ms)"], ["request_timeout_seconds", "Request Timeout (seconds)"],
    ["repeat_unclassified", "Repeat Unclassified"], ["strict_control_acceptance", "Strict Control Acceptance"],
    ["validator_cmd", "Validator Command"], ["validator_args", "Validator Arguments"],
    ["validator_timeout", "Validator Timeout"], ["validator_exhausted_policy", "Validator Exhausted Policy"],
    ["flush_rows", "Flush Rows"], ["flush_seconds", "Flush Seconds"],
    ["log_level", "Log Level"], ["prompt_log_detail", "Prompt Log Detail"],
  ]);
  Object.entries(controls.per_control || {}).forEach(([key, stats]) => {
    if (!stats || !(stats.requested_attempts > 0 || stats.rejected_attempts > 0 || stats.configured_value != null)) return;
    const control = createRunDetailGroup(`Control: ${key}`, `Accepted ${formatNum(stats.accepted_attempts, 0)} · Rejected ${formatNum(stats.rejected_attempts, 0)}`);
    addFields(control.content, stats, [
      ["configured_value", "Configured Value"], ["requested_attempts", "Requested Attempts"],
      ["sent_attempts", "Sent Attempts"], ["accepted_attempts", "Accepted Attempts"],
      ["rejected_attempts", "Rejected Attempts"], ["missing_from_final_request_attempts", "Missing From Final Request"],
      ["rejected_reasons", "Rejection Reasons"],
    ]);
    addPairs(control.content, [["Acceptance Rate", pct(toPct(safeNum(stats.acceptance_rate)))]]);
    execution.appendChild(control.group);
  });

  const tokens = addGroup("Tokens, cache & cost", `${costLabel} ${formatUsd(run.estimatedCostUsd)}`);
  addPairs(tokens, [
    ["Input Tokens (total)", formatNum(run.inputTokensTotal, 0)], ["Cached Input Tokens (total)", formatNum(run.cachedInputTokensTotal, 0)],
    ["Non-Cached Input Tokens", formatNum(run.nonCachedInputTokensTotal, 0)], ["Output Tokens (total)", formatNum(run.outputTokensTotal, 0)],
    ["Thinking Tokens (total)", formatNum(run.thinkingTokensTotal, 0)],
    [costLabel, formatUsd(run.estimatedCostUsd), { tooltip: buildRunCostTooltip(run) }],
    ["Pricing Tier", run.pricing?.pricingTier || run.serviceTier || "standard"], ["Pricing Status", run.pricingStatus],
  ]);
  const diagnostics = [
    ["Usage reporting", run.tokenUsageTotals, ["attempts_total", "attempts_with_token_usage", "attempts_with_cached_input_tokens", "attempts_with_output_tokens", "attempts_with_thinking_tokens", "output_tokens_definition"]],
    ["Provider cache signals", run.usageSummary, ["attempts_with_cached_token_signals", "attempts_with_gemini_cached_content_token_signals", "cache_read_tokens_total", "cache_write_tokens_total", "cached_tokens_total_estimate", "cache_token_fields_totals", "gemini_cached_content_token_count_total", "gemini_cached_content_token_fields_totals"]],
    ["Cache padding", raw.cache_padding, ["enabled", "target_prompt_tokens", "target_shared_prefix_tokens", "calibration_prompt_tokens", "calibration_shared_prefix_tokens", "applied_padding_tokens_estimate", "examples_with_padding_applied"]],
    ["Cache warmup", raw.cache_warmup, ["enabled", "delay_seconds", "attempted", "wait_applied", "reported_cache_write_tokens"]],
    ["Cache configuration", config, ["cache_pad_target_tokens", "cache_warmup_delay_seconds", "create_gemini_cache", "gemini_cache_ttl", "gemini_cache_ttl_autoupdate", "keep_gemini_cache", "openai_cache_breakpoint", "openrouter_cache_control", "requesty_auto_cache"]],
    ["Stored pricing", raw.pricing, ["estimated_cost_usd", "estimated_cost_per_prediction_usd", "catalog_updated_at", "status_label", "pricing_tier", "pricing_basis", "provider_key", "matched_key", "resolved_key", "missing_buckets", "reference_note", "sources"]],
  ];
  if (raw.estimated_cost_usd != null) addPairs(tokens, [["Stored Estimated Cost (JSON)", formatUsd(raw.estimated_cost_usd)]]);
  diagnostics.forEach(([title, source, keys]) => {
    if (!keys.some((key) => source?.[key] != null)) return;
    const section = createRunDetailGroup(title);
    addFields(section.content, source, keys.map((key) => [key, fieldLabel(key)]));
    tokens.appendChild(section.group);
  });

  const files = addGroup("Files & provenance");
  addFields(files, raw, [["mode", "Processing Mode"], ["truth_source", "Truth Source"],
    ["source_input_csv", "Recorded Input CSV"], ["source_output_csv", "Recorded Output CSV"], ["source_labels_csv", "Recorded Labels CSV"]]);
  addFields(files, config, [["load_params", "Configuration Template"]]);
  [["Metrics JSON", links.metrics], ["Heatmap", links.heatmap], ["Calibration", links.calibration],
    ["Log File", links.log], ["Output CSV", links.output], ["Input CSV", links.input]].forEach(([label, href]) => {
    files.appendChild(createLinkDetailItem(label, href, getFileNameFromPath(href)));
  });

  const json = addGroup("Raw metrics JSON");
  const pre = document.createElement("pre");
  pre.className = "detail-raw";
  pre.textContent = JSON.stringify(raw, null, 2);
  json.appendChild(pre);
}

function openRunModal(run, options = {}) {
  if (!run) {
    return;
  }
  state.selectedRunPath = run.filePath;
  dockRunModal(canDockRunModal());
  els.runModal.classList.remove("hidden");
  markSelectedRun();
  if (run.catalogueOnly && !run.fullDetails) {
    fillRunDetailsContent(run);
    if (!run.detailsRequest) {
      const warnings = [];
      run.detailsRequest = loadRunFromServerCandidates(run.metricsSourcePath, [], warnings)
        .then((fullRun) => {
          if (!fullRun) throw new Error(warningSummary(warnings, 1) || "Metrics file unavailable.");
          run.fullDetails = fullRun;
          return fullRun;
        })
        .finally(() => { run.detailsRequest = null; });
    }
    const isCurrentRun = () => getRunModalIsOpen() &&
      state.selectedRunPath === run.filePath && findRunByPath(run.filePath) === run;
    run.detailsRequest.then((fullRun) => {
      if (isCurrentRun()) fillRunDetailsContent(fullRun);
    }).catch((error) => {
      if (isCurrentRun()) fillRunDetailsContent(run, `Unable to load full metrics details. ${error.message}`);
    });
  } else {
    fillRunDetailsContent(run.fullDetails || run);
  }
  fitDockedRunModal();
  if (options.syncUrl !== false) {
    updateUrlFromState();
  }
}

// Marks the rows of the run whose details were opened last.
function markSelectedRun() {
  els.leaderboardChart.querySelectorAll("[data-run-path]").forEach((row) => {
    row.classList.toggle("selected-row", row.dataset.runPath === state.selectedRunPath);
  });
}

// With enough room the Leaderboard and Runs views show the details beside the
// table, so the next run is one click away. Elsewhere they open as a dialog.
function canDockRunModal() {
  return ["chart", "table"].includes(state.leaderboardTab) && els.leaderboardCard.clientWidth >= RUN_DOCK_MIN_WIDTH;
}

function isRunDocked() {
  return els.runModal.classList.contains("is-docked") && getRunModalIsOpen();
}

function dockRunModal(docked) {
  if (els.runModal.classList.contains("is-docked") === docked) return;
  els.runModal.classList.toggle("is-docked", docked);
  if (docked) {
    els.runModal.setAttribute("role", "region");
    els.runModal.removeAttribute("aria-modal");
    els.runDock.append(els.runModal);
  } else {
    els.runModal.setAttribute("role", "dialog");
    els.runModal.setAttribute("aria-modal", "true");
    document.body.append(els.runModal);
  }
  fitDockedRunModal();
}

// The docked details stay in view while the page scrolls. Where a long table
// ends, they get shorter so that their top is not pushed off the screen.
function fitDockedRunModal() {
  const card = els.runModal.querySelector(".modal-card");
  const table = els.leaderboardChart.getBoundingClientRect();
  const atTableEnd = isRunDocked() && table.height > window.innerHeight && table.bottom < window.innerHeight - 12;
  card.style.maxHeight = atTableEnd ? `${Math.max(200, table.bottom - 12)}px` : "";
}

function closeRunModal() {
  els.runModal.classList.add("hidden");
  updateUrlFromState();
}

function appendAgreementDetailTree(container, svg) {
  const wrap = document.createElement("div");
  wrap.className = "agreement-tree-detail-wrap";
  wrap.appendChild(svg);
  container.appendChild(wrap);
}

function fillOverallAgreementClusterModal(entry) {
  els.clusterModalTitle.textContent = entry.taskNameDisplay;
  els.clusterModalMeta.textContent = `${entry.modelCount} models · ${entry.taskCount} tasks · ${entry.variantCount} comparable variants · ${entry.runCount} contributing runs`;
  els.clusterModalContent.replaceChildren();
  const note = document.createElement("p");
  note.className = "muted";
  const source = entry.policy === "all_runs" ? "All comparable run pairs are used."
    : `The loaded artifact supplies ${AGREEMENT_REPRESENTATIVE_POLICY_LABELS[entry.policy]} representatives. Refresh agreement artifacts for all-run comparisons.`;
  note.textContent = `${source} Run-pair disagreement rates are averaged within each dataset and tag variant, variants within each task, and shared tasks equally. Model names are combined across providers. Average linkage uses available model-pair distances. Hover a merge dot for its pair and task coverage.`;
  els.clusterModalContent.appendChild(note);

  if (entry.visiblePairwise.length) {
    const coverage = document.createElement("p");
    coverage.className = "muted";
    const taskCounts = entry.visiblePairwise.map((pair) => pair.taskCount);
    const possiblePairs = entry.modelCount * (entry.modelCount - 1) / 2;
    coverage.textContent = `${formatNum(entry.visiblePairwise.length, 0)}/${formatNum(possiblePairs, 0)} model pairs have comparisons. Shared tasks per compared pair range from ${Math.min(...taskCounts)} to ${Math.max(...taskCounts)}.`;
    els.clusterModalContent.appendChild(coverage);
  }

  const components = getOverallAgreementComponents(entry);
  const trees = components.filter((component) => component.visibleRepresentativeCount > 1);
  trees.forEach((component, index) => {
    if (trees.length > 1) {
      const heading = document.createElement("h4");
      heading.textContent = `Connected group ${index + 1} · ${component.visibleRepresentativeCount} models`;
      els.clusterModalContent.appendChild(heading);
    }
    const svg = createAgreementClusterSvg(component, getAgreementEntryLinkage(component), {
      width: 1280, leftLabelWidth: 350, rightPadding: 36, rowGap: 25, bottom: 48,
    });
    if (svg) appendAgreementDetailTree(els.clusterModalContent, svg);
  });
  const isolated = components.filter((component) => component.visibleRepresentativeCount === 1)
    .map((component) => component.visibleRepresentatives[0].model);
  if (isolated.length) {
    const note = document.createElement("p");
    note.className = "muted";
    note.textContent = `Models without comparable pairs in this filter: ${isolated.join(", ")}.`;
    els.clusterModalContent.appendChild(note);
  }
}

function fillAgreementClusterModalContent(entry) {
  if (!entry) {
    els.clusterModalTitle.textContent = "Similarity Tree";
    els.clusterModalMeta.textContent = "No cluster selected.";
    els.clusterModalContent.innerHTML = "";
    return;
  }

  if (entry.clusterScope === "overall") {
    fillOverallAgreementClusterModal(entry);
    return;
  }

  const linkage = getAgreementEntryLinkage(entry);
  const subsetNote = buildAgreementClusterSubsetNote(entry);

  els.clusterModalTitle.textContent = entry.taskNameDisplay || "Similarity Tree";
  els.clusterModalMeta.textContent = [
    entry.tagsDisplay,
    entry.clusterScope === "repeat" ? buildAgreementProviderModelLabel(entry.provider, entry.model) : "",
    subsetNote,
  ]
    .filter(Boolean)
    .join(" ");
  els.clusterModalContent.innerHTML = "";

  const note = document.createElement("p");
  note.className = "muted";
  note.textContent =
    "Branch distance is disagreement rate on overlapping rated items. Vertical cut labels show similarity as 1 minus that disagreement distance. Hover the merge dots for exact merge similarity. The κ value next to each leaf is that run's Cohen's kappa against ground truth.";
  els.clusterModalContent.appendChild(note);

  if (!Array.isArray(linkage) || linkage.length !== entry.visibleRepresentatives.length - 1) {
    const empty = document.createElement("p");
    empty.className = "muted";
    empty.textContent = `Unable to build a similarity tree for the visible ${getAgreementClusterEntityLabel(entry)}s because the pairwise distance graph is incomplete.`;
    els.clusterModalContent.appendChild(empty);
    return;
  }

  const svg = createAgreementClusterSvg(entry, linkage, {
    width: 1280,
    leftLabelWidth: 520,
    rightPadding: 36,
    rowGap: 30,
    bottom: 48,
  });
  if (!svg) {
    const empty = document.createElement("p");
    empty.className = "muted";
    empty.textContent = "Unable to build a similarity tree for this group.";
    els.clusterModalContent.appendChild(empty);
    return;
  }
  appendAgreementDetailTree(els.clusterModalContent, svg);
}

function openAgreementClusterModal(entry, options = {}) {
  if (!entry || !els.clusterModal) {
    return;
  }
  els.clusterModal.dataset.shareKey = getAgreementClusterShareKey(entry);
  fillAgreementClusterModalContent(entry);
  els.clusterModal.classList.remove("hidden");
  if (options.syncUrl !== false) {
    updateUrlFromState();
  }
}

function closeAgreementClusterModal() {
  if (!els.clusterModal) {
    return;
  }
  els.clusterModal.classList.add("hidden");
  delete els.clusterModal.dataset.shareKey;
  updateUrlFromState();
}

function setupModalControls() {
  // Open run details move between the dock and a dialog as the room changes.
  if (typeof ResizeObserver === "function") {
    new ResizeObserver(() => {
      if (getRunModalIsOpen()) dockRunModal(canDockRunModal());
    }).observe(els.leaderboardCard);
  }
  els.runModalClose.addEventListener("click", closeRunModal);
  els.runModal.addEventListener("click", (event) => {
    if (event.target === els.runModal) {
      closeRunModal();
    }
  });
  if (els.clusterModalClose) {
    els.clusterModalClose.addEventListener("click", closeAgreementClusterModal);
  }
  if (els.clusterModal) {
    els.clusterModal.addEventListener("click", (event) => {
      if (event.target === els.clusterModal) {
        closeAgreementClusterModal();
      }
    });
  }
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && !els.runModal.classList.contains("hidden")) {
      closeRunModal();
    }
    if (event.key === "Escape" && els.clusterModal && !els.clusterModal.classList.contains("hidden")) {
      closeAgreementClusterModal();
    }
  });
}

function render() {
  state.filtered = getFilteredRuns();
  const inspectableRuns = getFilteredRuns({ includeTemperatureOverrides: true });
  renderFilterSearchControl();
  renderTaskControls();
  renderModelControls();
  renderTagControls();
  renderRunFilterControls(inspectableRuns.length);
  renderActiveFilters();
  renderSidebarRail();
  updateMobileFilterSummary();
  updateResetFiltersButton();
  renderLeaderboard(state.filtered);
}

function renderError(message, preserveExisting = false) {
  els.sourceMessage.textContent = message;
  els.sourceMessage.hidden = false;
  if (!preserveExisting) {
    scatterLayoutResizeObserver?.disconnect();
    scatterLayoutResizeObserver = null;
    customChartResizeObserver?.disconnect();
    customChartResizeObserver = null;
    els.leaderboardChart.innerHTML = "";
    closeRunModal();
    fillRunDetailsContent(null);
  }
}

function validateLoadedResult(result) {
  if (!result || !Array.isArray(result.runs) || !Array.isArray(result.warnings)) {
    throw new Error("Unexpected loader result.");
  }
  if (!result.runs.length) {
    const details = warningSummary(result.warnings, 2);
    const suffix = details ? ` ${details}` : "";
    throw new Error(`No valid metrics JSON files loaded.${suffix}`);
  }
}

function indexModelFacets(runs) {
  const producersByModel = new Map();
  const producers = new Set();
  const providers = new Set();
  for (const run of runs) {
    if (!producersByModel.has(run.model)) {
      producersByModel.set(run.model, new Set());
    }
    producersByModel.get(run.model).add(run.modelProducer);
    producers.add(run.modelProducer);
    providers.add(run.apiProvider);
  }
  state.modelProducerSets = producersByModel;
  state.modelProducers = new Map([...producersByModel].map(([model, values]) => {
    const known = [...values].filter((value) => value !== "Unknown").sort((a, b) => a.localeCompare(b));
    return [model, known.join(", ")];
  }));
  state.modelFacetOptions = {
    producers: [...producers].sort((a, b) => a.localeCompare(b)),
    providers: [...providers].sort((a, b) => providerLabel(a).localeCompare(providerLabel(b))),
  };
}

function applyLoadedResult(result) {
  validateLoadedResult(result);

  state.runs = result.runs;
  state.agreementSummary = result.agreementSummary || null;
  state.agreementClusters = result.agreementClusters || null;
  state.deferredAgreementClusters = result.deferredAgreementClusters || null;
  rebuildAgreementLookups(state.agreementSummary);
  state.tasks = [...new Set(result.runs.map((run) => run.task))].sort((a, b) => a.localeCompare(b));
  state.models = [...new Set(result.runs.map((run) => run.model))].sort((a, b) => a.localeCompare(b));
  state.tags = [...new Set(result.runs.flatMap((run) => run.tags || []))].sort((a, b) => a.localeCompare(b));
  indexModelFacets(result.runs);
  state.sourceMode = result.mode;
  state.sourceFileCount = result.fileCount;
  state.sourceCatalogue = Boolean(result.sourceCatalogue);
  state.catalogueNotice = result.catalogueNotice || "";
  state.warnings = result.warnings;
  state.expandedLeaderboardGroups = new Set();
  state.bestByTaskVisibleCount = BEST_BY_TASK_PAGE_SIZE;
  state.radarVisibleSeriesCount = null;

  if (state.leaderboardTab !== "custom") {
    state.selectedTasks = sanitizeSelections(state.selectedTasks.map(normalizeDashboardTaskName), state.tasks);
  }
  // Restore selections from saved dashboards and links that used a provider suffix.
  const selectedModels = state.selectedModels.map((model) =>
    normalizeDashboardModelName(state.models.includes(model) ? model : model.replace(/ \((?:Claude Code|Codex)\)$/, ""))
  );
  state.selectedModels = sanitizeSelections(selectedModels, state.models);
  state.modelFilters.producers = sanitizeSelections(state.modelFilters.producers, state.modelFacetOptions.producers);
  state.modelFilters.providers = sanitizeSelections(state.modelFilters.providers, state.modelFacetOptions.providers);
  convertLegacyModelSelection();
  state.selectedTags = sanitizeSelections(state.selectedTags, state.tags);
  const selectedRun = findRunByPath(state.selectedRunPath);
  if (state.selectedRunPath && !selectedRun) {
    state.selectedRunPath = null;
    if (getRunModalIsOpen()) closeRunModal();
  }

  render();
  updateSourceStatus();
  if (selectedRun && getRunModalIsOpen() && !state.pendingSharedRunPath) {
    openRunModal(selectedRun, { syncUrl: false });
  }
  applyPendingSharedDetailViews();
}

async function activateServerSource() {
  try {
    const result = await runWithLoadingNotice(
      state.runs.length ? "Refreshing metrics from server source..." : "Loading metrics from server source...",
      (onProgress, onStatus) => loadFromServer(onProgress, onStatus)
    );
    state.activeDirectoryHandle = null;
    state.activeFiles = [];
    applyLoadedResult(result);
  } catch (error) {
    const base = `Server source failed: ${error.message}`;
    const suffix = isFileProtocol()
      ? " In file:// mode, use Open Metrics Folder."
      : "";
    renderError(base + suffix, true);
    updateSourceStatus();
  }
}

async function activateFolderSource(dirHandle) {
  try {
    const result = await runWithLoadingNotice(
      state.runs.length ? "Refreshing metrics from selected folder..." : "Loading metrics from selected folder...",
      (onProgress) => loadFromDirectoryHandle(dirHandle, onProgress)
    );
    applyLoadedResult(result);
  } catch (error) {
    renderError(`Folder source failed: ${error.message}`, true);
    updateSourceStatus();
  }
}

async function activateFilesSource(files) {
  try {
    const result = await runWithLoadingNotice(
      state.runs.length ? "Refreshing metrics from selected files..." : "Loading metrics from selected files...",
      (onProgress) => loadFromFiles(files, onProgress)
    );
    applyLoadedResult(result);
  } catch (error) {
    renderError(`Files source failed: ${error.message}`, true);
    updateSourceStatus();
  }
}

async function init() {
  restoreUiState();
  applyShareStateFromUrl();
  urlStateSyncEnabled = true;
  applyUiStateToControls();
  applyTheme();
  applySidebarLayoutState();
  setupFilters();
  setupResponsiveShell();
  setupSourceControls();
  setupModalControls();
  renderTimeRangeControls();

  if (!supportsDirectoryPicker()) {
    els.btnOpenFolder.disabled = true;
    els.btnOpenFolder.title = "Directory picker is not supported in this browser.";
  }

  if (isFileProtocol()) {
    state.sourceMode = "none";
    state.sourceFileCount = 0;
    state.warnings = [];
    setLoadingState(false);
    renderLeaderboard(state.filtered);
    updateSourceStatus();
    els.sourceMessage.textContent = "Choose a local data source from Data to load metrics.";
    els.sourceMessage.hidden = false;
    return;
  }

  await activateServerSource();
}

init();
