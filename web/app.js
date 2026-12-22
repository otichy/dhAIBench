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
const DESKTOP_SIDEBAR_EXPANDED_WIDTH = 420;
const DESKTOP_SIDEBAR_COLLAPSED_WIDTH = 32;
const MODEL_LEADERBOARD_SPLIT_MIN_WIDTH = 860;
const BEST_BY_TASK_PAGE_SIZE = 16;
const RADAR_MODEL_PAGE_SIZE = 8;
const DEFAULT_RADAR_AXIS = "task";
const DEFAULT_AGREEMENT_VIEW_MODE = "cross_model";
const DEFAULT_SCATTER_GROUP_BY = "model";
const VIEW_SETTINGS_VERSION = 3;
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
  modelFacetOptions: { producers: [], providers: [] },
  tags: [],
  selectedTasks: [],
  selectedModels: [],
  modelFilters: { producers: [], providers: [], openWeightsOnly: false },
  selectedTags: [],
  filterSearchQuery: "",
  taskPickerSort: "name",
  modelPickerSort: "name",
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
  leaderboardModelFilter: "all",
  leaderboardModelSort: "rank",
  leaderboardOtherModelSort: "observed",
  leaderboardScatterXAxis: "price",
  agreementRepresentativePolicy: "latest",
  scatterShowCi: true,
  timeSeriesShowLabels: false,
  timeSeriesViewport: null,
  priceScatterViewport: null,
  priceScatterCostMode: "total",
  timeScatterMode: "date",
  speedScatterViewport: null,
  radarAxis: DEFAULT_RADAR_AXIS,
  radarScale: "contrast",
  bestByTaskVisibleCount: BEST_BY_TASK_PAGE_SIZE,
  radarVisibleSeriesCount: RADAR_MODEL_PAGE_SIZE,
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
  sidebarScrollUpOverlay: document.querySelector("#sidebarScrollUpOverlay"),
  sidebarScrollDownOverlay: document.querySelector("#sidebarScrollDownOverlay"),
  sidebarScrollUpBtn: document.querySelector("#sidebarScrollUpBtn"),
  sidebarScrollDownBtn: document.querySelector("#sidebarScrollDownBtn"),
  resetFiltersBtn: document.querySelector("#resetFiltersBtn"),
  filterSearchInput: document.querySelector("#filterSearchInput"),
  mobileSidebarToggle: document.querySelector("#mobileSidebarToggle"),
  mobileFilterSummary: document.querySelector("#mobileFilterSummary"),
  sidebarCloseBtn: document.querySelector("#sidebarCloseBtn"),
  sidebarBackdrop: document.querySelector("#sidebarBackdrop"),
  taskPickerToggle: document.querySelector("#taskPickerToggle"),
  taskPickerAction: document.querySelector("#taskPickerAction"),
  taskPickerCount: document.querySelector("#taskPickerCount"),
  taskPickerBody: document.querySelector("#taskPickerBody"),
  taskChoices: document.querySelector("#taskChoices"),
  taskSortToggles: document.querySelectorAll("#taskPickerBody .filter-sort-toggle"),
  noTaskChoices: document.querySelector("#noTaskChoices"),
  clearTaskSelection: document.querySelector("#clearTaskSelection"),
  modelPickerToggle: document.querySelector("#modelPickerToggle"),
  modelPickerCount: document.querySelector("#modelPickerCount"),
  modelPickerBody: document.querySelector("#modelPickerBody"),
  modelChoices: document.querySelector("#modelChoices"),
  modelSortToggles: document.querySelectorAll("#modelPickerBody .filter-sort-toggle"),
  noModelChoices: document.querySelector("#noModelChoices"),
  clearModelSelection: document.querySelector("#clearModelSelection"),
  modelFiltersToggle: document.querySelector("#modelFiltersToggle"),
  modelFiltersPanel: document.querySelector("#modelFiltersPanel"),
  modelProducerChoices: document.querySelector("#modelProducerChoices"),
  modelProviderChoices: document.querySelector("#modelProviderChoices"),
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
  tagChips: document.querySelector("#tagChips"),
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
  leaderboardTabs: document.querySelector("#leaderboardTabs"),
  leaderboardGroupSwitch: document.querySelector("#leaderboardGroupSwitch"),
  leaderboardChartToggle: document.querySelector("#leaderboardChartToggle"),
  customLeaderboardToggle: document.querySelector("#customLeaderboardToggle"),
  customLeaderboardControls: document.querySelector("#customLeaderboardControls"),
  runTableColumns: document.querySelector("#runTableColumns"),
  leaderboardMethod: document.querySelector("#leaderboardMethod"),
  leaderboardChart: document.querySelector("#leaderboardChart"),
  runModal: document.querySelector("#runModal"),
  runModalTitle: document.querySelector("#runModalTitle"),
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

const sidebarFilterPanels = [
  { toggle: els.modelFiltersToggle, panel: els.modelFiltersPanel },
  { toggle: els.runFiltersToggle, panel: els.runFiltersPanel },
];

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
const MODEL_LEADERBOARD_FILTER_KEYS = new Set(["all", "ranked", "other", "missing"]);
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
let modelLeaderboardResizeObserver = null;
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
  none: "No Group",
  model: "Model",
  task: "Task",
};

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
    day: "2-digit",
    month: "2-digit",
    year: "numeric",
  });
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

function compareNullableNumbers(valueA, valueB) {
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
  return valueA < valueB ? -1 : 1;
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

function getSelectionAwareScatterModelLabel(run) {
  if (!run) {
    return "";
  }
  if (state.selectedModels.length !== 1) {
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

function getSelectionAwareGroupedScatterBaseLabel(entry, groupBy) {
  if (!entry) {
    return "";
  }
  if (groupBy === "none") {
    return getSelectionAwareScatterRunLabel(entry.representativeRun);
  }
  if (groupBy === "task") {
    return state.selectedTasks.length === 1 ? "" : asTrimmedString(entry.label);
  }
  if (groupBy === "model") {
    if (state.selectedModels.length === 1) {
      return getSharedRunEffortSuffix(entry.runs);
    }
    return asTrimmedString(entry.label);
  }
  return asTrimmedString(entry.label);
}

function buildGroupedScatterPointLabelText(entry, groupBy, valueLabelText) {
  const baseLabel = getSelectionAwareGroupedScatterBaseLabel(entry, groupBy);
  if (baseLabel) {
    return `${baseLabel}${entry.count > 1 ? ` (${entry.count})` : ""} | ${valueLabelText}`;
  }
  if (entry.count > 1) {
    return `${formatNum(entry.count, 0)} run(s) | ${valueLabelText}`;
  }
  return valueLabelText;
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
    leaderboardOtherModelSort: state.leaderboardOtherModelSort,
    leaderboardScatterXAxis: state.leaderboardScatterXAxis,
    agreementRepresentativePolicy: state.agreementRepresentativePolicy,
    scatterShowCi: state.scatterShowCi,
    timeSeriesShowLabels: state.timeSeriesShowLabels,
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
      if (Array.isArray(payload.selectedTags)) {
        state.selectedTags = uniqueNonEmptyStrings(payload.selectedTags);
      }
      if (typeof payload.filterSearchQuery === "string") {
        state.filterSearchQuery = asTrimmedString(payload.filterSearchQuery);
      }
      state.taskPickerSort = normalizePickerSort(payload.taskPickerSort, payload.sortTasksByRunCount);
      state.modelPickerSort = normalizePickerSort(payload.modelPickerSort, payload.sortModelsByRunCount);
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
      if (MODEL_LEADERBOARD_FILTER_KEYS.has(payload.leaderboardModelFilter)) {
        state.leaderboardModelFilter = payload.leaderboardModelFilter;
      }
      if (MODEL_LEADERBOARD_SORT_KEYS.has(payload.leaderboardModelSort)) {
        state.leaderboardModelSort = payload.leaderboardModelSort;
      }
      if (["observed", "coverage"].includes(payload.leaderboardOtherModelSort)) {
        state.leaderboardOtherModelSort = payload.leaderboardOtherModelSort;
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
      if (typeof payload.timeSeriesShowLabels === "boolean") {
        state.timeSeriesShowLabels = payload.timeSeriesShowLabels;
      }
      if (payload.timeSeriesViewport && typeof payload.timeSeriesViewport === "object") {
        state.timeSeriesViewport = payload.timeSeriesViewport;
      }
      if (["date", "per_prediction"].includes(payload.timeScatterMode)) {
        state.timeScatterMode = payload.timeScatterMode;
      }
      state.speedScatterViewport = normalizeTimeSeriesViewport(payload.speedScatterViewport);
      if (payload.priceScatterViewport && typeof payload.priceScatterViewport === "object") {
        state.priceScatterViewport = payload.priceScatterViewport;
      }
      if (
        typeof payload.priceScatterCostMode === "string" &&
        PRICE_SCATTER_COST_MODE_KEYS.has(payload.priceScatterCostMode)
      ) {
        state.priceScatterCostMode = payload.priceScatterCostMode;
      }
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
  if (state.leaderboardModelFilter !== "all") {
    params.set("modelFilter", state.leaderboardModelFilter);
  }
  if (state.leaderboardModelSort !== "rank") {
    params.set("modelSort", state.leaderboardModelSort);
  }
  if (state.leaderboardOtherModelSort !== "observed") {
    params.set("otherSort", state.leaderboardOtherModelSort);
  }
  if (state.leaderboardScatterXAxis !== "price") {
    params.set("scatterX", state.leaderboardScatterXAxis);
  }
  if (!state.scatterShowCi) {
    params.set("scatterCi", "0");
  }
  if (state.timeSeriesShowLabels) {
    params.set("tsLabels", "1");
  }
  if (state.timeScatterMode !== "date") {
    params.set("timeMode", state.timeScatterMode);
  }
  const speedZoom = encodeViewportParam(state.speedScatterViewport);
  if (speedZoom) params.set("speedZoom", speedZoom);
  if (state.priceScatterCostMode !== "total") {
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
  state.leaderboardModelFilter = "all";
  state.leaderboardModelSort = "rank";
  state.leaderboardOtherModelSort = "observed";
  if (MODEL_LEADERBOARD_LAYOUT_KEYS.has(params.get("modelLayout"))) {
    state.leaderboardModelLayout = params.get("modelLayout");
  }
  if (MODEL_LEADERBOARD_FILTER_KEYS.has(params.get("modelFilter"))) {
    state.leaderboardModelFilter = params.get("modelFilter");
  }
  if (MODEL_LEADERBOARD_SORT_KEYS.has(params.get("modelSort"))) {
    state.leaderboardModelSort = params.get("modelSort");
  }
  if (["observed", "coverage"].includes(params.get("otherSort"))) {
    state.leaderboardOtherModelSort = params.get("otherSort");
  }
  state.leaderboardScatterXAxis = "price";
  state.agreementRepresentativePolicy = "latest";
  state.scatterShowCi = true;
  state.timeSeriesShowLabels = false;
  state.timeSeriesViewport = null;
  state.priceScatterViewport = null;
  state.priceScatterCostMode = "total";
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
  shareButtonResetTimer = window.setTimeout(() => {
    els.shareUrlBtn.title = "Copy Share Link";
    els.shareUrlBtn.setAttribute("aria-label", "Copy Share Link");
    els.shareButtonLabel.textContent = "Share";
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

function shouldUseDesktopSidebarScrollAffordances() {
  return supportsDesktopSidebarCollapse() && !state.desktopSidebarCollapsed;
}

function updateSidebarScrollAffordances() {
  const upOverlay = els.sidebarScrollUpOverlay;
  const downOverlay = els.sidebarScrollDownOverlay;
  const scrollEl = els.dashboardSidebarScroll;
  if (!upOverlay || !downOverlay || !scrollEl) {
    return;
  }

  if (!shouldUseDesktopSidebarScrollAffordances()) {
    upOverlay.hidden = true;
    downOverlay.hidden = true;
    return;
  }

  const maxScrollTop = Math.max(scrollEl.scrollHeight - scrollEl.clientHeight, 0);
  const hasOverflow = maxScrollTop > 16;
  const showUp = hasOverflow && scrollEl.scrollTop > 8;
  const showDown = hasOverflow && maxScrollTop - scrollEl.scrollTop > 8;
  upOverlay.hidden = !showUp;
  downOverlay.hidden = !showDown;
}

function scrollSidebarByPage(direction) {
  const scrollEl = els.dashboardSidebarScroll;
  if (!scrollEl) {
    return;
  }
  const delta = Math.max(scrollEl.clientHeight * 0.8, 80) * direction;
  scrollEl.scrollBy({
    top: delta,
    behavior: "smooth",
  });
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

  if (els.sidebarCollapseBtn) {
    els.sidebarCollapseBtn.setAttribute("aria-expanded", collapsed ? "false" : "true");
    els.sidebarCollapseBtn.setAttribute("aria-label", collapsed ? "Expand filters" : "Collapse filters");
    els.sidebarCollapseBtn.title = collapsed ? "Expand filters" : "Collapse filters";
  }

  els.mobileSidebarToggle.setAttribute("aria-expanded", String(mobileOpen));
  const sidebarHidden = collapsed || (mobile && !mobileOpen);
  els.dashboardSidebar.setAttribute("aria-hidden", String(sidebarHidden));
  els.dashboardSidebar.inert = sidebarHidden;

  requestAnimationFrame(() => {
    updateSidebarScrollAffordances();
  });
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
  if (!els.resetFiltersBtn) {
    return;
  }
  els.resetFiltersBtn.disabled = !hasResettableFilterState();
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
  state.selectedModels = sanitizeSelections(values, state.models);
  persistUiState();
  render();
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

function hasModelFilters() {
  const { producers, providers, openWeightsOnly } = state.modelFilters;
  return Boolean(producers.length || providers.length || openWeightsOnly);
}

function matchesModelFilters(run, options) {
  const { producers, providers, openWeightsOnly } = state.modelFilters;
  return (options.ignoreProducers === true || !producers.length || producers.includes(run.modelProducer)) &&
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

function setPickerExpanded(toggle, panel, expanded) {
  toggle.setAttribute("aria-expanded", String(expanded));
  panel.hidden = !expanded;
  requestAnimationFrame(updateSidebarScrollAffordances);
}

function setTaskPickerExpanded(expanded) {
  setPickerExpanded(els.taskPickerToggle, els.taskPickerBody, expanded);
  els.taskPickerAction.textContent = expanded ? "Hide tasks" : "Show tasks";
}

function setModelPickerExpanded(expanded) {
  setPickerExpanded(els.modelPickerToggle, els.modelPickerBody, expanded);
  els.modelPickerToggle.textContent = expanded ? "Hide models" : "Show models";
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
  persistUiState();
  renderFilterSearchControl();
  const taskMatches = renderTaskControls();
  const modelMatches = renderModelControls();
  if (nextValue && taskMatches) {
    setTaskPickerExpanded(true);
  }
  if (nextValue && modelMatches) {
    setModelPickerExpanded(true);
  }
  updateResetFiltersButton();
  requestAnimationFrame(() => {
    updateSidebarScrollAffordances();
  });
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
  if (tag === "ALL") {
    setSelectedTags([]);
    return;
  }
  if (state.selectedTags.includes(tag)) {
    setSelectedTags(state.selectedTags.filter((value) => value !== tag));
    return;
  }
  setSelectedTags([...state.selectedTags, tag]);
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
  state.leaderboardTab = tab;
  persistUiState();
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
  els.leaderboardChartToggle.querySelector(".best-run-per-task-toggle")?.focus({ preventScroll: true });
}

function setLeaderboardChartTaskAdjusted(nextValue) {
  state.leaderboardChartTaskAdjusted = Boolean(nextValue);
  persistUiState();
  renderLeaderboard(state.filtered);
  document.querySelector(".task-adjusted-toggle")?.focus({ preventScroll: true });
}

function setLeaderboardScatterXAxis(nextAxis) {
  if (!LEADERBOARD_SCATTER_X_AXIS_KEYS.has(nextAxis) || state.leaderboardScatterXAxis === nextAxis) {
    return;
  }
  state.leaderboardScatterXAxis = nextAxis;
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

function setTimeSeriesShowLabels(nextValue) {
  state.timeSeriesShowLabels = Boolean(nextValue);
  persistUiState();
  renderLeaderboard(state.filtered);
}

function setPriceScatterCostMode(nextMode) {
  if (!PRICE_SCATTER_COST_MODE_KEYS.has(nextMode) || state.priceScatterCostMode === nextMode) {
    return;
  }
  state.priceScatterCostMode = nextMode;
  state.priceScatterViewport = null;
  persistUiState();
  renderLeaderboard(state.filtered);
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

function setTimeSeriesViewport(nextViewport) {
  state.timeSeriesViewport = normalizeTimeSeriesViewport(nextViewport);
  persistUiState();
  renderLeaderboard(state.filtered);
}

function resetTimeSeriesZoom() {
  if (!state.timeSeriesViewport) {
    return;
  }
  state.timeSeriesViewport = null;
  persistUiState();
  renderLeaderboard(state.filtered);
}

function setPriceScatterViewport(nextViewport) {
  state.priceScatterViewport = normalizeTimeSeriesViewport(nextViewport);
  persistUiState();
  renderLeaderboard(state.filtered);
}

function resetPriceScatterZoom() {
  if (!state.priceScatterViewport) {
    return;
  }
  state.priceScatterViewport = null;
  persistUiState();
  renderLeaderboard(state.filtered);
}

function setFilterChoiceAvailability(input, available, title = "") {
  input.disabled = !available && !input.checked;
  const row = input.parentElement;
  row.classList.toggle("is-unavailable", !available);
  row.title = available ? title : "No runs match this choice with the current filters.";
}

function renderFilterChoices(container, choices, selectedValues, coverageUnit) {
  const selected = new Set(selectedValues);
  const previous = [...container.children];
  const existing = new Map(previous.map((row) => [row.firstElementChild.value, row]));
  const rows = choices.map(({ value, label = value, details = "", title = "", runCount, coverageCount, available = runCount !== 0 }) => {
    let row = existing.get(value);
    if (!row) {
      row = document.createElement("label");
      row.className = "filter-choice";
      const box = document.createElement("input");
      box.type = "checkbox";
      box.value = value;
      const copy = document.createElement("span");
      const detail = document.createElement("small");
      detail.className = "filter-choice-details";
      copy.append(document.createElement("span"), detail);
      row.append(box, copy);
      if (runCount !== undefined) {
        const coverage = document.createElement("span");
        coverage.className = "filter-choice-coverage-count";
        coverage.setAttribute("aria-hidden", "true");
        const runs = document.createElement("span");
        runs.className = "filter-choice-run-count";
        runs.setAttribute("aria-hidden", "true");
        row.append(coverage, runs);
      }
    }
    const [box, copy, coverage, runs] = row.children;
    box.checked = selected.has(value);
    setFilterChoiceAvailability(box, available, title);
    copy.firstElementChild.textContent = label;
    copy.lastElementChild.textContent = details;
    copy.lastElementChild.hidden = !details;
    if (runs) {
      const formattedCoverage = formatNum(coverageCount, 0);
      const formattedRuns = formatNum(runCount, 0);
      const coveredLabel = coverageCount === 1 ? coverageUnit : `${coverageUnit}s`;
      const runsLabel = runCount === 1 ? "run" : "runs";
      coverage.textContent = formattedCoverage;
      runs.textContent = formattedRuns;
      box.setAttribute("aria-description", `${formattedCoverage} ${coveredLabel}, ${formattedRuns} ${runsLabel}`);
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
  let anchorValue;
  container.addEventListener("click", (event) => {
    const box = event.target;
    if (!box.matches("input[type=checkbox]:not(:disabled)")) {
      return;
    }
    const visibleChoices = [...container.querySelectorAll("input[type=checkbox]:not(:disabled)")];
    const currentIndex = visibleChoices.indexOf(box);
    const anchorIndex = visibleChoices.findIndex((choice) => choice.value === anchorValue);
    const changed = event.shiftKey && anchorIndex >= 0
      ? visibleChoices.slice(Math.min(anchorIndex, currentIndex), Math.max(anchorIndex, currentIndex) + 1)
      : [box];
    const selected = new Set(getSelection());
    changed.forEach((choice) => {
      if (box.checked) {
        selected.add(choice.value);
      } else {
        selected.delete(choice.value);
      }
    });
    anchorValue = box.value;
    setSelection([...selected]);
  });
  clearButton.addEventListener("click", () => {
    anchorValue = undefined;
    setSelection([]);
    container.querySelector("input[type=checkbox]:not(:disabled)")?.focus({ preventScroll: true });
  });
}

function renderTimeRangeControls() {
  if (!els.timeRangeList) {
    return;
  }

  const ranges = normalizeTimeRanges(state.timeRanges);
  const activeRanges = getActiveTimeRanges(ranges);
  els.timeRangeList.innerHTML = "";

  ranges.forEach((range, index) => {
    const row = document.createElement("div");
    row.className = "time-range-row";

    const fromField = document.createElement("div");
    fromField.className = "field time-range-field";
    const fromLabel = document.createElement("span");
    fromLabel.textContent = "From";
    fromField.appendChild(fromLabel);
    const isEditingFrom =
      state.activeTimeRangeEditor &&
      state.activeTimeRangeEditor.index === index &&
      state.activeTimeRangeEditor.key === "from";
    if (isEditingFrom) {
      const fromInput = document.createElement("input");
      fromInput.type = "datetime-local";
      fromInput.className = "time-range-input";
      const primaryLocale = getPrimaryLocale();
      if (primaryLocale) {
        fromInput.setAttribute("lang", primaryLocale);
      }
      fromInput.value = formatDateTimeLocalInput(range.from);
      fromInput.addEventListener("change", (event) => {
        updateTimeRangeValue(index, "from", event.target.value);
      });
      fromInput.addEventListener("blur", () => {
        if (
          state.activeTimeRangeEditor &&
          state.activeTimeRangeEditor.index === index &&
          state.activeTimeRangeEditor.key === "from"
        ) {
          setActiveTimeRangeEditor(null, null);
        }
      });
      fromField.appendChild(fromInput);
      requestAnimationFrame(() => {
        fromInput.focus();
        if (typeof fromInput.showPicker === "function") {
          try {
            fromInput.showPicker();
          } catch (_) {
            // Ignore browsers that block programmatic picker opening.
          }
        }
      });
    } else {
      const fromButton = document.createElement("button");
      fromButton.type = "button";
      fromButton.className = "btn time-range-display";
      fromButton.textContent = formatTimeRangeDisplayDate(range.from);
      fromButton.title = range.from ? formatTs(range.from) : "Set start date";
      fromButton.addEventListener("click", () => setActiveTimeRangeEditor(index, "from"));
      fromField.appendChild(fromButton);
    }

    const toField = document.createElement("div");
    toField.className = "field time-range-field";
    const toLabel = document.createElement("span");
    toLabel.textContent = "To";
    toField.appendChild(toLabel);
    const isEditingTo =
      state.activeTimeRangeEditor &&
      state.activeTimeRangeEditor.index === index &&
      state.activeTimeRangeEditor.key === "to";
    if (isEditingTo) {
      const toInput = document.createElement("input");
      toInput.type = "datetime-local";
      toInput.className = "time-range-input";
      const primaryLocale = getPrimaryLocale();
      if (primaryLocale) {
        toInput.setAttribute("lang", primaryLocale);
      }
      toInput.value = formatDateTimeLocalInput(range.to);
      toInput.addEventListener("change", (event) => {
        updateTimeRangeValue(index, "to", event.target.value);
      });
      toInput.addEventListener("blur", () => {
        if (
          state.activeTimeRangeEditor &&
          state.activeTimeRangeEditor.index === index &&
          state.activeTimeRangeEditor.key === "to"
        ) {
          setActiveTimeRangeEditor(null, null);
        }
      });
      toField.appendChild(toInput);
      requestAnimationFrame(() => {
        toInput.focus();
        if (typeof toInput.showPicker === "function") {
          try {
            toInput.showPicker();
          } catch (_) {
            // Ignore browsers that block programmatic picker opening.
          }
        }
      });
    } else {
      const toButton = document.createElement("button");
      toButton.type = "button";
      toButton.className = "btn time-range-display";
      toButton.textContent = formatTimeRangeDisplayDate(range.to);
      toButton.title = range.to ? formatTs(range.to) : "Set end date";
      toButton.addEventListener("click", () => setActiveTimeRangeEditor(index, "to"));
      toField.appendChild(toButton);
    }

    const removeBtn = document.createElement("button");
    removeBtn.type = "button";
    removeBtn.className = "btn time-range-btn time-range-remove";
    removeBtn.textContent = "Remove";
    removeBtn.disabled = ranges.length === 1 && !isTimeRangeActive(range);
    removeBtn.addEventListener("click", () => removeTimeRange(index));

    row.appendChild(fromField);
    row.appendChild(toField);
    row.appendChild(removeBtn);
    els.timeRangeList.appendChild(row);
  });

  if (els.addTimeRangeBtn) {
    els.addTimeRangeBtn.disabled = activeRanges.length === 0;
  }
}

function setupFilters() {
  setupFilterChecklist(els.taskChoices, els.clearTaskSelection, () => state.selectedTasks, setSelectedTasks);
  setupFilterChecklist(els.modelChoices, els.clearModelSelection, () => state.selectedModels, setSelectedModels);
  setupFilterChoiceSort(els.taskSortToggles, "taskPickerSort", renderTaskControls);
  setupFilterChoiceSort(els.modelSortToggles, "modelPickerSort", renderModelControls);
  els.taskPickerToggle.addEventListener("click", () => setTaskPickerExpanded(els.taskPickerBody.hidden));
  els.modelPickerToggle.addEventListener("click", () => setModelPickerExpanded(els.modelPickerBody.hidden));
  for (const { toggle, panel } of sidebarFilterPanels) {
    toggle.addEventListener("click", () => setPickerExpanded(toggle, panel, panel.hidden));
  }
  els.modelFiltersPanel.addEventListener("change", () => {
    const checkedValues = (container) => [...container.querySelectorAll("input:checked")].map((box) => box.value);
    setModelFilters({
      producers: checkedValues(els.modelProducerChoices),
      providers: checkedValues(els.modelProviderChoices),
      openWeightsOnly: els.openWeightsOnly.checked,
    });
  });
  document.addEventListener("click", (event) => {
    const path = event.composedPath();
    for (const { toggle, panel } of sidebarFilterPanels) {
      if (!panel.hidden && !path.includes(panel) && !path.includes(toggle)) {
        setPickerExpanded(toggle, panel, false);
      }
    }
  });

  if (els.filterSearchInput) {
    els.filterSearchInput.addEventListener("input", (event) => {
      setFilterSearchQuery(event.target.value);
    });
  }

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

  if (els.addTimeRangeBtn) {
    els.addTimeRangeBtn.addEventListener("click", () => {
      addTimeRange();
    });
  }
  if (els.resetFiltersBtn) {
    els.resetFiltersBtn.addEventListener("click", () => {
      resetAllFilters();
    });
  }
}

function setupResponsiveShell() {
  if (els.sidebarCollapseBtn) {
    els.sidebarCollapseBtn.addEventListener("click", () => {
      setDesktopSidebarCollapsed(!state.desktopSidebarCollapsed);
    });
  }
  els.mobileSidebarToggle.addEventListener("click", () => {
    setMobileSidebarOpen(!state.mobileSidebarOpen);
  });
  els.sidebarCloseBtn.addEventListener("click", () => {
    setMobileSidebarOpen(false);
  });
  els.sidebarBackdrop.addEventListener("click", () => {
    setMobileSidebarOpen(false);
  });
  if (els.sidebarScrollUpBtn) {
    els.sidebarScrollUpBtn.addEventListener("click", () => {
      scrollSidebarByPage(-1);
    });
  }
  if (els.sidebarScrollDownBtn) {
    els.sidebarScrollDownBtn.addEventListener("click", () => {
      scrollSidebarByPage(1);
    });
  }
  if (els.dashboardSidebarScroll) {
    els.dashboardSidebarScroll.addEventListener(
      "scroll",
      () => {
        updateSidebarScrollAffordances();
      },
      { passive: true }
    );
  }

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
  window.addEventListener("resize", () => {
    updateSidebarScrollAffordances();
    keepActiveLeaderboardTabVisible();
  });

  document.addEventListener("keydown", (event) => {
    if (event.key !== "Escape" || event.defaultPrevented) {
      return;
    }
    const popover = document.activeElement?.closest(".dashboard-popover[open]")
      || document.querySelector(".dashboard-popover[open]");
    if (popover) {
      popover.open = false;
      popover.querySelector("summary")?.focus({ preventScroll: true });
      return;
    }
    const open = sidebarFilterPanels.find(({ panel }) => !panel.hidden);
    if (open) {
      setPickerExpanded(open.toggle, open.panel, false);
      open.toggle.focus({ preventScroll: true });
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
  updateSidebarScrollAffordances();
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

function formatMetric(metricKey, value, digits = 2, suffix = "") {
  if (value === null || value === undefined || Number.isNaN(value)) {
    return "N/A";
  }
  if (metricKey === "estimated_cost_usd") {
    return formatUsd(value);
  }
  const unit = isPercentMetric(metricKey) ? "%" : "";
  return `${formatNum(value, digits)}${unit}${suffix}`;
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
  return ` | CI ${formatNum(ci.low, 2)}-${formatNum(ci.high, 2)}%`;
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
  const selectedModels = state.selectedModels;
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
    if (options.ignoreModels !== true && !isAllSelected(selectedModels) && !selectedModels.includes(run.model)) {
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

function getFilterRunCounts(key, coverageKey, options) {
  const counts = new Map();
  for (const run of getAvailableFilterRuns(options)) {
    const value = run[key];
    if (!counts.has(value)) counts.set(value, { runCount: 0, coveredValues: new Set() });
    const count = counts.get(value);
    count.runCount += 1;
    count.coveredValues.add(run[coverageKey]);
  }
  return counts;
}

function formatNum(value, digits = 2) {
  if (value === null || value === undefined || Number.isNaN(value)) return "N/A";
  return Number(value).toLocaleString(undefined, {
    maximumFractionDigits: digits,
    minimumFractionDigits: 0,
  });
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
  return new Date(ms).toLocaleDateString();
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
    return countOrder || a.value.localeCompare(b.value);
  });
}

function renderTaskControls() {
  state.selectedTasks = uniqueNonEmptyStrings(state.selectedTasks.map(normalizeDashboardTaskName));
  const allowedTasks = state.leaderboardTab === "custom"
    ? uniqueNonEmptyStrings([...state.tasks, ...state.selectedTasks]) : state.tasks;
  state.selectedTasks = sanitizeSelections(state.selectedTasks, allowedTasks);
  const matches = getFilterSearchMatches(allowedTasks);
  const runCounts = getFilterRunCounts("task", "model", { ignoreTasks: true });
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
    const counts = runCounts.get(task);
    return {
      value: task,
      title: descriptions.get(task),
      runCount: counts?.runCount ?? 0,
      coverageCount: counts?.coveredValues.size ?? 0,
    };
  });
  renderFilterChoices(els.taskChoices, sortFilterChoices(choices, state.taskPickerSort), state.selectedTasks, "model");
  const availableCount = [...matches].filter((task) => runCounts.has(task)).length;
  renderPickerSummary(els.taskPickerCount, availableCount, allowedTasks.length, selected.size);
  els.clearTaskSelection.disabled = selected.size === 0;
  els.noTaskChoices.hidden = visibleTasks.length > 0;
  return matches.size;
}

function renderModelControls() {
  state.selectedModels = sanitizeSelections(state.selectedModels, state.models);
  const selected = new Set(state.selectedModels);
  const runCounts = getFilterRunCounts("model", "task", { ignoreModels: true });
  const matches = getFilterSearchMatches(state.models, (model) => `${model} ${state.modelProducers.get(model) || ""}`);
  const visibleModels = state.models.filter((model) => matches.has(model) || selected.has(model));
  const choices = visibleModels.map((model) => {
    const counts = runCounts.get(model);
    return {
      value: model,
      details: state.modelProducers.get(model) || "Unknown producer",
      runCount: counts?.runCount ?? 0,
      coverageCount: counts?.coveredValues.size ?? 0,
    };
  });
  renderFilterChoices(els.modelChoices, sortFilterChoices(choices, state.modelPickerSort), state.selectedModels, "task");
  const availableCount = [...matches].filter((model) => runCounts.has(model)).length;
  renderPickerSummary(els.modelPickerCount, availableCount, state.models.length, selected.size);
  els.clearModelSelection.disabled = selected.size === 0;
  els.noModelChoices.hidden = visibleModels.length > 0;
  return matches.size;
}

function renderPickerSummary(element, available, total, selected) {
  const availability = available === total ? `${available} available` : `${available} of ${total} available`;
  const summary = selected ? `${availability} · ${selected} selected` : availability;
  if (element.textContent !== summary) {
    element.textContent = summary;
  }
}

function renderModelFilterControls() {
  const { producers, providers, openWeightsOnly } = state.modelFilters;
  const availableProducers = new Set(getAvailableFilterRuns({ ignoreProducers: true }).map((run) => run.modelProducer));
  const availableProviders = new Set(getAvailableFilterRuns({ ignoreProviders: true }).map((run) => run.apiProvider));
  renderFilterChoices(els.modelProducerChoices, state.modelFacetOptions.producers.map((value) => ({
    value,
    available: availableProducers.has(value),
  })), producers);
  renderFilterChoices(els.modelProviderChoices, state.modelFacetOptions.providers.map((value) => ({
    value,
    label: providerLabel(value),
    available: availableProviders.has(value),
  })), providers);
  els.openWeightsOnly.checked = openWeightsOnly;
  setFilterChoiceAvailability(els.openWeightsOnly, getAvailableFilterRuns({ ignoreOpenWeights: true }).some((run) => run.openWeights));
  els.modelFiltersToggle.classList.toggle("has-active-filters", hasModelFilters());

  const chips = [];
  function addChip(label, nextFilters) {
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = "chip";
    chip.textContent = `${label} ×`;
    chip.setAttribute("aria-label", `Remove ${label} filter`);
    chip.addEventListener("click", () => {
      setModelFilters(nextFilters);
      els.modelFiltersToggle.focus({ preventScroll: true });
    });
    chips.push(chip);
  }
  for (const producer of producers) {
    addChip(`${producer} · Producer`, { ...state.modelFilters, producers: producers.filter((value) => value !== producer) });
  }
  for (const provider of providers) {
    addChip(`${providerLabel(provider)} · API provider`, { ...state.modelFilters, providers: providers.filter((value) => value !== provider) });
  }
  if (openWeightsOnly) {
    addChip("Open weights only", { ...state.modelFilters, openWeightsOnly: false });
  }
  els.activeModelFilters.replaceChildren(...chips);
  els.activeModelFilters.hidden = chips.length === 0;
}

function renderRunFilterControls(availableCount) {
  renderPickerSummary(els.runPickerCount, availableCount, state.runs.length, 0);
  els.runFiltersToggle.classList.toggle("has-active-filters", state.hideNoAccuracy || getActiveTimeRanges().length > 0);
  els.hideNoAccuracy.checked = state.hideNoAccuracy;
  setFilterChoiceAvailability(els.hideNoAccuracy, getAvailableFilterRuns({ ignoreAccuracy: true }).some((run) => run.accuracy !== null));
  renderTimeRangeControls();
}

function renderTagControls() {
  const tags = ["ALL", ...state.tags];
  state.selectedTags = sanitizeSelections(state.selectedTags, state.tags);

  // Count every inspectable run, including temperature overrides retained in the
  // runs table. Comparison eligibility must not disable their filter chips.
  const availableRuns = getAvailableFilterRuns({ ignoreTags: true });
  const counts = availableRuns.reduce((acc, run) => {
    const runTags = Array.isArray(run.tags) ? run.tags : [];
    runTags.forEach((tag) => {
      acc[tag] = (acc[tag] || 0) + 1;
    });
    return acc;
  }, Object.create(null));

  els.tagChips.innerHTML = "";
  tags.forEach((tag) => {
    const isActive = tag === "ALL" ? isAllSelected(state.selectedTags) : state.selectedTags.includes(tag);
    const button = document.createElement("button");
    button.className = `chip${isActive ? " active" : ""}`;
    button.type = "button";
    const count = tag === "ALL" ? availableRuns.length : counts[tag] || 0;
    button.textContent = tag === "ALL" ? `All Tags (${count})` : `${tag} (${count})`;
    button.setAttribute("aria-pressed", String(isActive));
    button.disabled = tag !== "ALL" && count === 0;
    if (button.disabled) {
      button.title = "No runs match the current filters. Clear tag selections with All Tags.";
    }
    button.addEventListener("click", () => toggleTagSelection(tag));
    els.tagChips.appendChild(button);
  });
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
    value.querySelector("span").textContent = `/${formatNum(total, 0)}`;
  });
  const temperaturePolicy = state.leaderboardTab === "table" ? "All runs matching the sidebar filters, including explicit-temperature runs."
    : hasSelectedTemperatureTag()
    ? "Selected temperature tags include explicit-temperature runs in comparisons."
    : "Explicit-temperature runs are excluded from comparisons unless a temperature tag is selected.";
  els.heroSummary.title = `Current view / all loaded metrics. ${temperaturePolicy}`;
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

  const rowClass = asTrimmedString(options.rowClass);
  if (rowClass) {
    node.classList.add(rowClass);
  }

  const normalizeTrackPosition = (rawValue) => normalizeLeaderboardBarPosition(metricKey, rawValue, max);
  const ratio = normalizeTrackPosition(value);
  fillEl.style.width = `${ratio * 100}%`;

  if (colorClass === "warm") {
    fillEl.style.background = "linear-gradient(90deg, #f59e0b, #ea580c)";
  } else if (colorClass === "blue") {
    fillEl.style.background = "linear-gradient(90deg, #2563eb, #1e3a8a)";
  }

  const badges = Array.isArray(options.badges) ? options.badges.filter((badge) => asTrimmedString(badge)) : [];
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
      token.className = `bar-label-badge bar-label-badge-${String(badge).toLowerCase()}`;
      token.textContent = badge;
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
    return state.selectedModels.length !== 1;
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
  if (!els.leaderboardGroupSwitch) {
    return;
  }
  const supportsGrouping =
    state.leaderboardTab === "chart"
    || state.leaderboardTab === "scatter"
    || state.leaderboardTab === "radar";
  els.leaderboardGroupSwitch.hidden = !supportsGrouping;
  els.leaderboardGroupSwitch.innerHTML = "";
  if (!supportsGrouping) {
    return;
  }

  const label = document.createElement("span");
  label.className = "leaderboard-group-switch-label";
  label.textContent = "Group By";
  els.leaderboardGroupSwitch.appendChild(label);

  const toggle = document.createElement("div");
  toggle.className = "leaderboard-group-toggle";
  toggle.setAttribute("role", "group");
  toggle.setAttribute("aria-label", state.leaderboardTab === "radar" ? "Radar grouping" : "Leaderboard grouping");

  const options =
    state.leaderboardTab === "radar"
      ? [
          { key: "task", label: "Task", active: state.radarAxis === "task", onClick: () => setRadarAxis("task") },
          { key: "tag", label: "Tag", active: state.radarAxis === "tag", onClick: () => setRadarAxis("tag") },
        ]
      : state.leaderboardTab === "scatter"
        ? Object.entries(LEADERBOARD_CHART_GROUP_BY_LABELS).map(([key, text]) => ({
            key,
            label: text,
            active: state.leaderboardScatterGroupBy === key,
            onClick: () => setLeaderboardScatterGroupBy(key),
          }))
      : Object.entries(LEADERBOARD_CHART_GROUP_BY_LABELS).map(([key, text]) => ({
          key,
          label: text,
          active: state.leaderboardChartGroupBy === key,
          onClick: () => setLeaderboardChartGroupBy(key),
        }));

  options.forEach((option) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = `leaderboard-group-btn${option.active ? " active" : ""}`;
    button.textContent = option.label;
    button.setAttribute("aria-pressed", option.active ? "true" : "false");
    button.addEventListener("click", option.onClick);
    toggle.appendChild(button);
  });

  els.leaderboardGroupSwitch.appendChild(toggle);
}

function createLeaderboardTabIcon(tabKey) {
  const svg = createSvgNode("svg", {
    viewBox: "0 0 24 24",
    "aria-hidden": "true",
    class: "leaderboard-tab-icon",
  });
  const append = (...nodes) => nodes.forEach((node) => svg.appendChild(node));
  switch (tabKey) {
    case "custom":
    case "chart":
      append(
        createSvgNode("line", { x1: 4, y1: 19.5, x2: 20, y2: 19.5 }),
        createSvgNode("rect", { x: 5, y: 10.5, width: 3.25, height: 9, rx: 1 }),
        createSvgNode("rect", { x: 10.4, y: 7.5, width: 3.25, height: 12, rx: 1 }),
        createSvgNode("rect", { x: 15.8, y: 5, width: 3.25, height: 14.5, rx: 1 })
      );
      break;
    case "scatter":
      append(
        createSvgNode("polyline", { points: "5,16.5 10,11.5 14,14 19,7.5" }),
        createSvgNode("circle", { cx: 5, cy: 16.5, r: 1.4 }),
        createSvgNode("circle", { cx: 10, cy: 11.5, r: 1.4 }),
        createSvgNode("circle", { cx: 14, cy: 14, r: 1.4 }),
        createSvgNode("circle", { cx: 19, cy: 7.5, r: 1.4 })
      );
      break;
    case "table":
      append(
        createSvgNode("rect", { x: 4.5, y: 5.5, width: 15, height: 13, rx: 2 }),
        createSvgNode("line", { x1: 9.5, y1: 5.5, x2: 9.5, y2: 18.5 }),
        createSvgNode("line", { x1: 14.5, y1: 5.5, x2: 14.5, y2: 18.5 }),
        createSvgNode("line", { x1: 4.5, y1: 10.2, x2: 19.5, y2: 10.2 }),
        createSvgNode("line", { x1: 4.5, y1: 14.1, x2: 19.5, y2: 14.1 })
      );
      break;
    case "radar":
      append(
        createSvgNode("polygon", { points: "12,4.5 18.3,8.3 16.2,16.8 7.8,16.8 5.7,8.3" }),
        createSvgNode("polygon", { points: "12,8.1 15.2,10 14.1,14.1 9.9,14.1 8.8,10" }),
        createSvgNode("line", { x1: 12, y1: 4.5, x2: 12, y2: 19 }),
        createSvgNode("line", { x1: 5.7, y1: 8.3, x2: 18.3, y2: 8.3 }),
        createSvgNode("line", { x1: 7.8, y1: 16.8, x2: 16.2, y2: 16.8 })
      );
      break;
    case "agreement":
      append(
        createSvgNode("circle", { cx: 9.2, cy: 10, r: 4.3 }),
        createSvgNode("circle", { cx: 14.8, cy: 10, r: 4.3 }),
        createSvgNode("path", { d: "M8.6 15.4l3 3.1 3.8-4.2" })
      );
      break;
    default:
      append(createSvgNode("circle", { cx: 12, cy: 12, r: 5 }));
      break;
  }
  return svg;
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
  if (!els.leaderboardTabs) {
    return;
  }
  renderLeaderboardGroupSwitch();
  const optionsOpen = Boolean(els.leaderboardChartToggle.querySelector("details")?.open);
  els.leaderboardChartToggle.hidden = state.leaderboardTab !== "chart";
  els.leaderboardChartToggle.replaceChildren();
  if (state.leaderboardTab === "chart") {
    renderChartTabControls(els.leaderboardChartToggle, optionsOpen);
  }
  const customActive = state.leaderboardTab === "custom";
  els.customLeaderboardToggle.hidden = state.leaderboardTab !== "chart" && !customActive;
  els.customLeaderboardToggle.classList.toggle("is-return", customActive);
  const customAction = customActive ? "Back to Leaderboard" : "Custom Leaderboard";
  els.customLeaderboardToggle.textContent = customAction;
  els.customLeaderboardToggle.setAttribute("aria-label", customAction);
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
  if (els.leaderboardMetricField) {
    const hideMetricField = ["agreement", "custom", "table"].includes(state.leaderboardTab);
    els.leaderboardMetricField.hidden = hideMetricField;
    els.leaderboardMetricField.style.display = hideMetricField ? "none" : "";
  }
  els.leaderboardTabs.setAttribute("aria-label", "Leaderboard views");
  els.leaderboardTabs.innerHTML = "";
  const tabs = [
    { key: "chart", label: "Leaderboard" },
    { key: "table", label: "Run table" },
    { key: "scatter", label: "Scatter plot" },
    { key: "radar", label: "Radar" },
    { key: "agreement", label: "Agreement" },
  ];
  const activeTab = customActive ? "chart" : state.leaderboardTab;
  tabs.forEach((tab) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = `leaderboard-tab-btn${activeTab === tab.key ? " active" : ""}`;
    button.setAttribute("aria-label", tab.label);
    button.setAttribute("aria-pressed", String(activeTab === tab.key));
    button.appendChild(createLeaderboardTabIcon(tab.key));
    const label = document.createElement("span");
    label.className = "leaderboard-tab-label";
    label.textContent = tab.label;
    button.appendChild(label);
    button.addEventListener("click", () => setLeaderboardTab(tab.key));
    els.leaderboardTabs.appendChild(button);
  });
  requestAnimationFrame(keepActiveLeaderboardTabVisible);
}

function appendTaskAdjustedMethodology(container, comparison, metricKey) {
  const method = document.createElement("p");
  method.textContent = `The ranking averages repeated eligible runs within each model and task. Two-way least-squares regression with model and task effects estimates missing scores on ${metricKey === "accuracy" ? "the logit scale (accuracy is clipped to 0.1–99.9% for fitting)" : "the original metric scale"}. Measured task means and estimates are averaged equally. Task labels are assumed to identify comparable benchmark variants.`;
  const uncertainty = document.createElement("p");
  uncertainty.textContent = "Prediction ranges for adjusted scores are the central 95% of joint predictive draws while holding measured scores fixed. Expand a model to see its range. Estimates require at least two observed tasks, connected task coverage and residual degrees of freedom. Ranking requires at least half the included tasks (a minimum of two for a multi-task comparison).";
  const reference = document.createElement("p");
  reference.textContent = "The regression follows task, tag, date and model-facet filters and includes models outside the model-name selection. Known partial runs are excluded from the regression and remain in the observed scores. With no task selection, tasks with eligible scores define the comparison. TOP identifies the best individual run.";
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
    const { low, high } = adjustment.predictionRange;
    details.push(`95% prediction range ${formatMetric(metricKey, low)}–${formatMetric(metricKey, high)}`);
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

function renderModelLeaderboardMethod(comparison, metricKey) {
  const details = document.createElement("details");
  details.className = "dashboard-popover leaderboard-method";
  const summary = document.createElement("summary");
  summary.className = "leaderboard-method-trigger";
  summary.textContent = comparison ? "How ranking works" : "How scores work";
  const body = document.createElement("div");
  body.className = "dashboard-popover-body";
  const observed = document.createElement("p");
  observed.textContent = "Observed scores average repeated runs within each task first, then weight the scored tasks equally. Expand any model for its task means and individual runs.";
  observed.textContent += comparison
    ? " Background bars show the adjusted score for ranked models and the measured mean for other models."
    : " Background bars show the measured mean.";
  body.appendChild(observed);
  if (supportsApproximateCi(metricKey)) {
    const ci = document.createElement("p");
    ci.textContent = "Observed 95% confidence intervals are approximated from evaluated example counts.";
    body.appendChild(ci);
  }
  if (comparison) appendTaskAdjustedMethodology(body, comparison, metricKey);
  const temperature = document.createElement("p");
  temperature.textContent = "Explicit-temperature runs are excluded from comparisons unless a temperature tag is selected.";
  body.appendChild(temperature);
  details.append(summary, body);
  els.leaderboardMethod.hidden = false;
  els.leaderboardMethod.appendChild(details);
}

function createModelScoreNote(text, explanation) {
  const note = document.createElement("span");
  note.className = "model-score-annotation";
  note.textContent = text;
  note.title = explanation;
  return note;
}

function createModelLeaderboardDetails(row, context) {
  const { metricKey, metricLabel, comparison, topRunPath, barMax } = context;
  const detail = document.createElement("div");
  detail.className = "model-result-details";
  const overview = document.createElement("p");
  overview.className = "model-detail-overview";
  const runCount = row.scoredRunCount === row.runs.length
    ? `${row.runs.length} ${row.runs.length === 1 ? "run" : "runs"}`
    : `${row.scoredRunCount} of ${row.runs.length} runs with scores`;
  overview.textContent = `${runCount} · ${row.units.length} ${row.units.length === 1 ? "task" : "tasks"} with scores`;
  if (row.observed !== null) {
    overview.append(` · ${metricLabel} ${formatMetric(metricKey, row.observed)}${formatCiRange(row.ci)}`);
  }
  if (comparison && Number.isFinite(row.adjustment?.score)) {
    overview.append(` · Adjusted ${metricLabel} ${formatMetric(metricKey, row.adjustment.score)}`);
  }
  detail.appendChild(overview);
  if (comparison) {
    const notes = getTaskAdjustmentDetails(row.adjustment, metricKey);
    if (notes.length) {
      const note = document.createElement("p");
      note.className = "model-detail-note";
      note.textContent = notes.join(". ");
      detail.appendChild(note);
    }
  }

  const taskRuns = new Map();
  for (const run of row.runs) {
    const task = asTrimmedString(run.task) || "Unknown task";
    if (!taskRuns.has(task)) taskRuns.set(task, []);
    taskRuns.get(task).push(run);
  }
  const observedUnits = new Map(row.units.map((unit) => [unit.key, unit]));
  const adjustedUnits = new Map((row.adjustment?.breakdown ?? []).map((unit) => [unit.task, unit]));
  const tasks = new Set([...taskRuns.keys(), ...(comparison?.tasks ?? [])]);
  for (const task of [...tasks].sort((a, b) => a.localeCompare(b))) {
    const taskSection = document.createElement("div");
    taskSection.className = "model-detail-task";
    const observed = observedUnits.get(task);
    const adjusted = adjustedUnits.get(task);
    const value = observed?.metricValue ?? adjusted?.score ?? null;
    const observedScore = observed ? formatMetric(metricKey, observed.metricValue) : "";
    const measuredText = observed ? `${observedScore}${formatCiRange(observed.ci)}` : "";
    let note = null;
    if (Number.isFinite(adjusted?.score)) {
      const adjustedScore = formatMetric(metricKey, adjusted.score);
      if (adjusted.estimated) {
        note = createModelScoreNote(`Estimate ${adjustedScore}`, "The regression estimates this missing eligible task score using this model's completed-task results and relative task difficulty across eligible models. This value contributes to the task-adjusted score.");
      } else if (adjustedScore !== observedScore) {
        note = createModelScoreNote(`Eligible mean ${adjustedScore}`, "Mean of completed runs with valid scores used for task-adjusted ranking. The measured mean also includes scored partial or stopped runs.");
      }
    } else if (comparison?.tasks.includes(task)) {
      note = createModelScoreNote("No eligible score", "This task has no completed run with a valid score for task-adjusted ranking.");
    }
    const taskBar = createBarRow(task, value ?? 0, barMax, () => measuredText || (note ? "" : "No score"), null, null,
      observed?.ci ?? null, "", { metricKey, rowClass: "model-task-bar" });
    taskBar.classList.toggle("is-estimated", !observed && Boolean(adjusted?.estimated));
    if (value === null) taskBar.querySelector(".bar-fill").style.width = "0%";
    const scoreElement = taskBar.querySelector(".bar-value");
    if (note) {
      if (measuredText) scoreElement.append(" · ");
      scoreElement.appendChild(note);
    }
    scoreElement.title = [scoreElement.textContent, note?.title].filter(Boolean).join(". ");
    taskSection.appendChild(taskBar);

    const individualRuns = taskRuns.get(task) ?? [];
    const runList = document.createElement("div");
    runList.className = "model-detail-runs";
    for (const run of individualRuns) {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "model-detail-run";
      button.title = run.fileName;
      const label = document.createElement("span");
      label.className = "model-detail-run-label";
      const metadata = [getRunModelDisplayName(run), providerLabel(run.apiProvider), formatTs(run.timestamp)];
      if (metricsAggregationApi?.isKnownPartialRun?.(run)) metadata.push("Partial run");
      if (run.filePath === topRunPath) metadata.push("TOP");
      if (hasMultipleSelectedTags()) metadata.push(...getSelectedTagsForRun(run));
      label.textContent = metadata.join(" · ");
      const score = document.createElement("span");
      score.className = "model-detail-run-score";
      score.textContent = `${formatMetric(metricKey, getMetricValueForRun(run, metricKey))}${formatCiRange(getRunMetricConfidence(run, metricKey))}`;
      button.append(label, score);
      button.addEventListener("click", () => openRunModal(run));
      runList.appendChild(button);
    }
    if (individualRuns.length) taskSection.appendChild(runList);
    detail.appendChild(taskSection);
  }
  return detail;
}

function createModelLeaderboardTable(rows, context, kind, sortKey, onSort) {
  const { comparison, metricKey, taskCount, barMax } = context;
  const showRank = Boolean(comparison && (kind === "ranked" || kind === "all"));
  const coverageLabel = comparison ? "Eligible tasks" : "Tasks with scores";
  const scoreDirection = isLowerBetterMetric(metricKey) ? "ascending" : "descending";
  const scoreArrow = scoreDirection === "ascending" ? "↑" : "↓";
  const columns = [];
  if (showRank) columns.push({ key: "rank", label: "#", title: "Overall rank" });
  columns.push({ key: "model", label: "Model" });
  if (showRank) columns.push({ key: "adjusted", label: "Adjusted", title: `Task-adjusted ${context.metricLabel}` });
  columns.push({ key: "observed", label: "Observed", title: `Observed ${context.metricLabel}` });
  columns.push({ key: "coverage", label: coverageLabel });

  const table = document.createElement("table");
  table.className = `model-leaderboard-table${showRank ? " has-overall-rank" : ""}`;
  const names = { ranked: "Overall model ranking", other: "Other model results", missing: "Models without scores", all: "Model results" };
  table.setAttribute("aria-label", names[kind]);
  const header = table.createTHead().insertRow();
  columns.forEach(({ key, label, title }) => {
    const th = document.createElement("th");
    th.scope = "col";
    th.className = `model-column-${key}`;
    if (title) {
      th.title = title;
      th.setAttribute("aria-label", title);
    }
    const columnSortKey = key === "adjusted" ? "rank" : key;
    const active = sortKey === columnSortKey;
    const arrow = key === "coverage" ? "↓" : scoreArrow;
    if (active && key !== "rank") th.setAttribute("aria-sort", key === "coverage" ? "descending" : scoreDirection);
    const text = `${label}${active && key !== "rank" ? ` ${arrow}` : ""}`;
    if (onSort && (key === "adjusted" || key === "observed" || key === "coverage")) {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "model-column-sort";
      button.dataset[kind === "other" ? "otherSort" : "modelSort"] = columnSortKey;
      button.setAttribute("aria-pressed", String(active));
      button.textContent = text;
      button.title = key === "adjusted" ? "Sort by overall rank" : `Sort by ${label.toLowerCase()}`;
      button.addEventListener("click", () => onSort(columnSortKey));
      th.appendChild(button);
    } else {
      th.textContent = text;
    }
    header.appendChild(th);
  });

  const body = table.createTBody();
  for (const row of rows) {
    const tr = body.insertRow();
    tr.className = `model-leaderboard-row${row.rank === 1 ? " is-leading-model" : ""}`;
    tr.dataset.model = row.model;
    tr.dataset.category = row.category;
    if (row.rank !== null) tr.dataset.rank = String(row.rank);
    const barScore = row.rank === null ? row.observed : row.adjustment.score;
    if (Number.isFinite(barScore)) {
      tr.style.setProperty("--model-bar-width", `${normalizeLeaderboardBarPosition(metricKey, barScore, barMax) * 100}%`);
      const barLabel = row.rank === null ? "Measured mean" : "Task-adjusted score";
      tr.title = `${barLabel} ${formatMetric(metricKey, barScore)}`;
    }
    const addCell = (key, text = "") => {
      const cell = tr.insertCell();
      cell.className = `model-column-${key}`;
      cell.textContent = text;
      return cell;
    };
    if (showRank) {
      const rankCell = addCell("rank", row.rank ?? "—");
      if (row.rank === null) rankCell.title = row.category === "missing" ? "No score" : "No overall rank";
    }
    const modelCell = addCell("model");
    const button = document.createElement("button");
    button.type = "button";
    button.className = "model-result-toggle";
    const modelName = document.createElement("span");
    modelName.textContent = row.label;
    if (kind === "all" && comparison && row.rank === null) {
      const status = document.createElement("span");
      status.className = "model-result-status";
      status.textContent = row.category === "missing" ? " · No score" : " · No rank";
      modelName.appendChild(status);
    }
    button.appendChild(modelName);
    button.title = row.label;
    if (comparison && row.rank === null) {
      button.setAttribute("aria-label", `${row.label}, ${row.category === "missing" ? "no score" : "no overall rank"}`);
    }
    modelCell.appendChild(button);
    if (showRank) {
      const adjusted = addCell("adjusted", formatMetric(metricKey, row.adjustment?.score));
      if (row.rank === null && Number.isFinite(row.adjustment?.score)) {
        const estimate = createModelScoreNote("Estimate", "This task-adjusted score includes estimates for missing eligible task results. The model has insufficient task coverage for an overall rank.");
        estimate.classList.add("model-estimate-label");
        adjusted.append(" ", estimate);
      }
    }
    addCell("observed", formatMetric(metricKey, row.observed));
    const coverageCell = addCell("coverage");
    const coverage = document.createElement("span");
    coverage.className = "model-coverage";
    coverage.textContent = taskCount ? `${row.coverage}/${taskCount}` : "—";
    coverage.title = taskCount ? `${row.coverage} of ${taskCount} ${comparison ? "eligible tasks" : "tasks with scores"}` : "No tasks with eligible scores";
    if (taskCount) {
      const track = document.createElement("span");
      track.className = "model-coverage-track";
      track.setAttribute("aria-hidden", "true");
      const fill = document.createElement("span");
      fill.style.width = `${Math.min(1, row.coverage / taskCount) * 100}%`;
      track.appendChild(fill);
      coverage.appendChild(track);
    }
    coverageCell.appendChild(coverage);

    const detailRow = body.insertRow();
    detailRow.id = `model-leaderboard-detail-${row.index}`;
    detailRow.className = "model-leaderboard-detail-row";
    const detailCell = detailRow.insertCell();
    detailCell.colSpan = columns.length;
    button.setAttribute("aria-controls", detailRow.id);
    function setExpanded(expanded) {
      button.setAttribute("aria-expanded", String(expanded));
      detailRow.hidden = !expanded;
      if (expanded) {
        state.expandedLeaderboardGroups.add(row.key);
        if (!detailCell.firstChild) detailCell.appendChild(createModelLeaderboardDetails(row, context));
      } else {
        state.expandedLeaderboardGroups.delete(row.key);
      }
    }
    setExpanded(state.expandedLeaderboardGroups.has(row.key));
    button.addEventListener("click", () => setExpanded(detailRow.hidden));
  }
  if (!rows.length) {
    const cell = body.insertRow().insertCell();
    cell.colSpan = columns.length;
    cell.className = "model-leaderboard-empty";
    cell.textContent = "No models in this category.";
  }
  return table;
}

function renderModelLeaderboard(container, runs) {
  container.classList.add("model-leaderboard-panel");
  const metricKey = state.sortBy;
  const metricLabel = METRIC_LABELS[metricKey] || metricKey;
  const comparison = getLeaderboardTaskAdjustment(metricKey);
  const rows = buildModelLeaderboardRows(runs, comparison, metricKey);
  const taskCount = comparison ? comparison.tasks.length : state.selectedTasks.length
    || new Set(getMatchingRuns({ ignoreModels: true }).map((run) => run.task)).size;
  const topRun = runs.filter((run) => Number.isFinite(getMetricValueForRun(run, metricKey))).sort((a, b) =>
    compareMetricNumbers(getMetricValueForRun(a, metricKey), getMetricValueForRun(b, metricKey), metricKey)
    || parseRunTimestampMs(b) - parseRunTimestampMs(a)
  )[0];
  const barMax = resolveLeaderboardBarMax(metricKey, rows.flatMap((row) => row.units.map((unit) => unit.metricValue)));
  const context = { metricKey, metricLabel, comparison, taskCount, barMax, topRunPath: topRun?.filePath };
  const ranked = rows.filter((row) => row.category === "ranked");
  const other = rows.filter((row) => row.category === "other");
  const missing = rows.filter((row) => row.category === "missing").sort((a, b) => a.label.localeCompare(b.label));
  const observedOrder = (a, b) => compareMetricNumbers(a.observed, b.observed, metricKey) || a.label.localeCompare(b.label);
  const coverageOrder = (a, b) => b.coverage - a.coverage || observedOrder(a, b);
  const rankOrder = (a, b) => {
    const difference = (a.rank ?? rows.length + 1) - (b.rank ?? rows.length + 1);
    if (difference) return difference;
    return a.rank === null ? observedOrder(a, b) : a.label.localeCompare(b.label);
  };
  const sortOrders = { rank: rankOrder, observed: observedOrder, coverage: coverageOrder };
  const content = document.createElement("div");
  content.className = "model-leaderboard-content";
  container.appendChild(content);
  renderModelLeaderboardMethod(comparison, metricKey);
  if (!rows.length) {
    const empty = document.createElement("p");
    empty.className = "muted";
    empty.textContent = "No runs match the current filters.";
    content.appendChild(empty);
    return;
  }

  function getLayout() {
    return comparison && ranked.length && other.length && state.leaderboardModelLayout === "auto"
      && container.clientWidth >= MODEL_LEADERBOARD_SPLIT_MIN_WIDTH ? "split" : "table";
  }

  function createSection(title, description, entries, kind, sortKey, onSort) {
    const section = document.createElement("section");
    section.className = "model-leaderboard-section";
    const heading = document.createElement("header");
    heading.className = "model-leaderboard-section-header";
    const h3 = document.createElement("h3");
    h3.textContent = title;
    const count = document.createElement("span");
    count.className = "model-leaderboard-count";
    count.textContent = `${formatNum(entries.length, 0)} ${entries.length === 1 ? "model" : "models"}`;
    h3.appendChild(count);
    const subtitle = document.createElement("p");
    subtitle.textContent = description;
    heading.append(h3, subtitle);
    section.append(heading, createModelLeaderboardTable(entries, context, kind, sortKey, onSort));
    return section;
  }

  function setModelResultsSort(key, focusSelector = `[data-model-sort="${key}"]`) {
    state.leaderboardModelSort = key;
    persistUiState();
    renderLayout(focusSelector);
  }

  function renderLayout(focusSelector = "") {
    const missingOpen = Boolean(content.querySelector(".model-missing-results")?.open);
    const layout = getLayout();
    content.dataset.layout = layout;
    content.replaceChildren();
    if (layout === "split") {
      if (missing.length) {
        const missingDetails = document.createElement("details");
        missingDetails.className = "model-missing-results";
        missingDetails.open = missingOpen;
        const summary = document.createElement("summary");
        summary.textContent = `${formatNum(missing.length, 0)} ${missing.length === 1 ? "model" : "models"} without ${metricLabel}`;
        missingDetails.append(summary, createModelLeaderboardTable(missing, context, "missing", ""));
        content.appendChild(missingDetails);
      }
      const columns = document.createElement("div");
      columns.className = "model-leaderboard-columns";
      const minimum = comparison.minimumObservedTasks;
      const direction = isLowerBetterMetric(metricKey) ? " · Lower is better" : "";
      const rankedSort = state.leaderboardModelSort;
      const rankedRows = [...ranked].sort(sortOrders[rankedSort]);
      columns.appendChild(createSection("Overall ranking", `At least ${minimum}/${taskCount} eligible tasks${direction}`,
        rankedRows, "ranked", rankedSort, setModelResultsSort));
      const otherSort = state.leaderboardOtherModelSort;
      const otherRows = [...other].sort(sortOrders[otherSort]);
      columns.appendChild(createSection("Other model results", `No overall rank${direction}`, otherRows, "other", otherSort, (key) => {
        state.leaderboardOtherModelSort = key;
        persistUiState();
        renderLayout(`[data-other-sort="${key}"]`);
      }));
      content.appendChild(columns);
    } else {
      const toolbar = document.createElement("div");
      toolbar.className = "model-leaderboard-toolbar";
      const filters = document.createElement("div");
      filters.className = "model-leaderboard-filters";
      filters.setAttribute("role", "group");
      filters.setAttribute("aria-label", "Model results to display");
      const categories = [["all", "All models", rows.length]];
      if (comparison) categories.push(["ranked", "Ranked", ranked.length], ["other", "Other results", other.length]);
      if (missing.length || state.leaderboardModelFilter === "missing") {
        categories.push(["missing", "No score", missing.length]);
      }
      const filter = categories.some(([key]) => key === state.leaderboardModelFilter) ? state.leaderboardModelFilter : "all";
      categories.forEach(([key, name, count]) => {
        const button = document.createElement("button");
        button.type = "button";
        button.className = `model-result-filter${filter === key ? " active" : ""}`;
        button.dataset.modelFilter = key;
        button.setAttribute("aria-pressed", String(filter === key));
        button.textContent = `${name} (${formatNum(count, 0)})`;
        button.addEventListener("click", () => {
          state.leaderboardModelFilter = key;
          persistUiState();
          renderLayout(`[data-model-filter="${key}"]`);
        });
        filters.appendChild(button);
      });
      const sortLabel = document.createElement("label");
      sortLabel.className = "field model-sort-field";
      const label = document.createElement("span");
      label.textContent = "Sort by";
      const select = document.createElement("select");
      select.id = "modelLeaderboardSort";
      if (comparison) select.add(new Option("Overall rank", "rank"));
      select.add(new Option(`Observed ${metricLabel}`, "observed"));
      select.add(new Option(comparison ? "Eligible tasks" : "Tasks with scores", "coverage"));
      const sortKey = !comparison && state.leaderboardModelSort === "rank" ? "observed" : state.leaderboardModelSort;
      select.value = sortKey;
      select.addEventListener("change", () => setModelResultsSort(select.value, "#modelLeaderboardSort"));
      sortLabel.append(label, select);
      toolbar.append(filters, sortLabel);
      if (isLowerBetterMetric(metricKey)) {
        const direction = document.createElement("span");
        direction.className = "model-score-direction";
        direction.textContent = "Lower is better";
        toolbar.appendChild(direction);
      }
      const visible = rows.filter((row) => filter === "all" || row.category === filter);
      visible.sort(sortOrders[sortKey]);
      const section = document.createElement("section");
      section.className = "model-leaderboard-section";
      section.appendChild(createModelLeaderboardTable(visible, context, "all", sortKey, setModelResultsSort));
      content.append(toolbar, section);
    }
    if (focusSelector) content.querySelector(focusSelector)?.focus({ preventScroll: true });
  }

  renderLayout();
  if (typeof ResizeObserver === "function") {
    modelLeaderboardResizeObserver = new ResizeObserver(() => {
      if (container.isConnected && content.dataset.layout !== getLayout()) renderLayout();
    });
    modelLeaderboardResizeObserver.observe(container);
  }
}

function renderLeaderboardChart(container, runs) {
  const metricKey = state.sortBy;
  const metricLabel = METRIC_LABELS[metricKey] || metricKey;
  const source = runs.filter((run) => getMetricValueForRun(run, metricKey) !== null);
  const metricIsLowerBetter = isLowerBetterMetric(metricKey);
  const suppressTopMarkers = state.leaderboardChartGroupBy === "task";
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
  const rankedRuns = [...source].sort((a, b) => {
    const diff = compareMetricNumbers(getMetricValueForRun(a, metricKey), getMetricValueForRun(b, metricKey), metricKey);
    if (diff !== 0) {
      return diff;
    }
    return parseRunTimestampMs(b) - parseRunTimestampMs(a);
  });
  const topRunPath = !suppressTopMarkers && rankedRuns.length ? rankedRuns[0].filePath : null;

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
      const isTopRun = topRunPath && entry.run.filePath === topRunPath;
      const badges = [];
      if (isTopRun) {
        badges.push("TOP");
      }
      const trackBadges = showSelectedTagBadges ? getSelectedTagsForRun(entry.run) : [];
      let rowClass = "";
      if (isTopRun) {
        rowClass = "bar-row-top";
      }
      const bar = createBarRow(
        entry.label,
        entry.metricValue,
        maxScore,
        (value, ci) => `${formatMetric(metricKey, value)}${formatCiRange(ci)}`,
        null,
        () => openRunModal(entry.run),
        entry.ci,
        groupBy === "task" ? getTaskGroupedTopRunLabel([entry.run], metricKey) : grouping.getSingleRowContextLabel(entry.run),
        { badges, rowClass, trackBadges, trackBadgeColorMap: selectedTagColorMap, metricKey }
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
    const groupHasTopRun = Boolean(topRunPath && entry.runs.some((run) => run.filePath === topRunPath));
    const badges = [];
    if (groupHasTopRun) {
      badges.push("TOP");
    }
    const groupTrackBadges = showSelectedTagBadges ? getSelectedTagsForRuns(entry.runs) : [];
    let rowClass = "";
    if (groupHasTopRun) {
      rowClass = "bar-row-top";
    }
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
        badges: suppressTopMarkers ? [] : badges,
        rowClass: suppressTopMarkers ? "" : rowClass,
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
      const showTopOnRun = Boolean(topRunPath && run.filePath === topRunPath);
      const runBadges = [];
      if (showTopOnRun) {
        runBadges.push("TOP");
      }
      const runTrackBadges = showSelectedTagBadges ? getSelectedTagsForRun(run) : [];
      let runRowClass = "";
      if (showTopOnRun) {
        runRowClass = "bar-row-top";
      }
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
            badges: suppressTopMarkers ? [] : runBadges,
            rowClass: suppressTopMarkers ? "" : runRowClass,
            trackBadges: runTrackBadges,
            trackBadgeColorMap: selectedTagColorMap,
            metricKey,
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

function polygonPointString(cx, cy, radius, sides, rotationDegrees = 0) {
  const points = [];
  const rotation = (rotationDegrees * Math.PI) / 180;
  for (let index = 0; index < sides; index += 1) {
    const angle = rotation + (Math.PI * 2 * index) / sides;
    points.push(`${cx + Math.cos(angle) * radius},${cy + Math.sin(angle) * radius}`);
  }
  return points.join(" ");
}

function buildTimeSeriesShape(shape, cx, cy, size, fill, stroke = "currentColor", strokeWidth = 1.5) {
  const radius = size / 2;
  if (shape === "square") {
    return createSvgNode("rect", {
      x: cx - radius,
      y: cy - radius,
      width: size,
      height: size,
      rx: 1.5,
      fill,
      stroke,
      "stroke-width": strokeWidth,
    });
  }
  if (shape === "diamond") {
    return createSvgNode("polygon", {
      points: `${cx},${cy - radius} ${cx + radius},${cy} ${cx},${cy + radius} ${cx - radius},${cy}`,
      fill,
      stroke,
      "stroke-width": strokeWidth,
    });
  }
  if (shape === "triangle") {
    return createSvgNode("polygon", {
      points: polygonPointString(cx, cy, radius, 3, -90),
      fill,
      stroke,
      "stroke-width": strokeWidth,
    });
  }
  if (shape === "triangle_down") {
    return createSvgNode("polygon", {
      points: polygonPointString(cx, cy, radius, 3, 90),
      fill,
      stroke,
      "stroke-width": strokeWidth,
    });
  }
  if (shape === "hexagon") {
    return createSvgNode("polygon", {
      points: polygonPointString(cx, cy, radius, 6, -90),
      fill,
      stroke,
      "stroke-width": strokeWidth,
    });
  }
  if (shape === "pentagon") {
    return createSvgNode("polygon", {
      points: polygonPointString(cx, cy, radius, 5, -90),
      fill,
      stroke,
      "stroke-width": strokeWidth,
    });
  }
  if (shape === "octagon") {
    return createSvgNode("polygon", {
      points: polygonPointString(cx, cy, radius, 8, -90),
      fill,
      stroke,
      "stroke-width": strokeWidth,
    });
  }
  return createSvgNode("circle", {
    cx,
    cy,
    r: radius,
    fill,
    stroke,
    "stroke-width": strokeWidth,
  });
}

function appendTimeSeriesPointGlyph(parent, options) {
  const {
    shape,
    cx,
    cy,
    size,
    fillColor = "var(--paper-strong)",
    fillOpacity = 0.78,
    outlineColor,
    strokeWidth = 1.5,
    strokeDasharray = "",
    innerDotColor = "",
    innerDotRadius = null,
    isSelected = false,
  } = options || {};

  if (!parent) {
    return null;
  }

  if (isSelected) {
    const halo = buildTimeSeriesShape(
      shape || TIME_SERIES_MODEL_SHAPES[0],
      cx,
      cy,
      size + 5,
      "none",
      "var(--accent)",
      Math.max(strokeWidth + 1.8, 3)
    );
    halo.setAttribute("class", "time-series-point-halo");
    parent.appendChild(halo);
  }

  const point = buildTimeSeriesShape(
    shape || TIME_SERIES_MODEL_SHAPES[0],
    cx,
    cy,
    size,
    fillColor,
    outlineColor || "var(--ink)",
    strokeWidth
  );
  point.setAttribute("fill-opacity", String(fillOpacity));
  if (strokeDasharray) point.setAttribute("stroke-dasharray", strokeDasharray);
  parent.appendChild(point);

  const dotColor = asTrimmedString(innerDotColor);
  if (dotColor) {
    const dot = createSvgNode("circle", {
      cx,
      cy,
      r: innerDotRadius != null ? innerDotRadius : Math.max(size * 0.22, 2.4),
      fill: dotColor,
      stroke: "var(--paper-strong)",
      "stroke-width": 0.8,
      class: "time-series-point-core",
    });
    parent.appendChild(dot);
  }

  return point;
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

function dedupeNumericTicks(values) {
  const unique = [];
  const seen = new Set();
  values.forEach((value) => {
    if (typeof value !== "number" || !Number.isFinite(value)) {
      return;
    }
    const key = value.toPrecision(12);
    if (seen.has(key)) {
      return;
    }
    seen.add(key);
    unique.push(value);
  });
  return unique.sort((a, b) => a - b);
}

function buildSymlogPriceTicks(minValue, maxValue, constant, maxTicks = 6) {
  if (!Number.isFinite(minValue) || !Number.isFinite(maxValue)) {
    return [];
  }
  if (minValue === maxValue) {
    return [minValue];
  }

  const candidates = [minValue, maxValue];
  if (minValue <= 0 && maxValue >= 0) {
    candidates.push(0);
  }

  for (let exponent = -4; exponent <= 5; exponent += 1) {
    const base = 10 ** exponent;
    [1, 2, 5].forEach((multiplier) => {
      const tick = multiplier * base;
      if (tick >= minValue && tick <= maxValue) {
        candidates.push(tick);
      }
    });
  }

  const sorted = dedupeNumericTicks(candidates);
  if (sorted.length <= maxTicks) {
    return sorted;
  }

  const minProjection = symlogTransform(minValue, constant);
  const maxProjection = symlogTransform(maxValue, constant);
  const chosen = new Map();
  sorted.forEach((value) => {
    const projection = symlogTransform(value, constant);
    if (value === minValue || value === maxValue || value === 0) {
      chosen.set(value.toPrecision(12), { value, projection });
    }
  });

  for (let index = 0; index < maxTicks; index += 1) {
    const target = minProjection + ((maxProjection - minProjection) * index) / Math.max(maxTicks - 1, 1);
    let best = null;
    sorted.forEach((value) => {
      const projection = symlogTransform(value, constant);
      const diff = Math.abs(projection - target);
      if (!best || diff < best.diff) {
        best = { value, projection, diff };
      }
    });
    if (best) {
      chosen.set(best.value.toPrecision(12), { value: best.value, projection: best.projection });
    }
  }

  const selected = Array.from(chosen.values())
    .sort((left, right) => left.value - right.value)
    .map((entry) => entry.value);
  if (selected.length <= maxTicks) {
    return selected;
  }

  return dedupeNumericTicks(
    Array.from({ length: maxTicks }, (_, index) => {
      const position = (selected.length - 1) * (index / Math.max(maxTicks - 1, 1));
      return selected[Math.round(position)];
    })
  );
}

function formatUsdAxisTick(value) {
  const numeric = safeNum(value);
  if (numeric == null) {
    return "$0.00";
  }
  const absolute = Math.abs(numeric);
  if (absolute >= 1) {
    return formatUsd(numeric);
  }
  if (absolute >= 0.1) {
    return `$${formatNum(numeric, 2)}`;
  }
  if (absolute >= 0.01) {
    return `$${formatNum(numeric, 3)}`;
  }
  if (absolute >= 0.001) {
    return `$${formatNum(numeric, 4)}`;
  }
  return `$${numeric.toExponential(1)}`;
}

function formatTimeSeriesTick(ms, spanMs) {
  const dt = new Date(ms);
  if (spanMs >= 1000 * 60 * 60 * 24 * 2) {
    return dt.toLocaleString(undefined, { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
  }
  return dt.toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit" });
}

function createTimeSeriesLegendRow(row) {
  const entry = document.createElement("div");
  entry.className = "time-series-legend-row";
  if (row.tooltip) {
    entry.title = row.tooltip;
  }
  if (row.type === "task") {
    const swatch = document.createElement("span");
    swatch.className = "time-series-task-swatch";
    swatch.style.background = row.color;
    entry.appendChild(swatch);
  } else {
    const icon = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    icon.setAttribute("viewBox", "0 0 16 16");
    icon.setAttribute("class", "time-series-shape-icon");
    appendTimeSeriesPointGlyph(icon, {
      shape: row.shape,
      cx: 8,
      cy: 8,
      size: 9,
      fillColor: row.fillColor || "var(--paper-strong)",
      fillOpacity: row.fillOpacity != null ? row.fillOpacity : 0.72,
      outlineColor: row.strokeColor || row.color || "var(--ink)",
      strokeWidth: row.strokeWidth ?? 1.4,
      strokeDasharray: row.strokeDasharray,
      innerDotColor: row.innerDotColor || "",
      innerDotRadius: 2.2,
    });
    entry.appendChild(icon);
  }

  const label = document.createElement("span");
  label.textContent = row.label;
  if (row.tooltip) {
    label.title = row.tooltip;
  }
  entry.appendChild(label);
  return entry;
}

function createTimeSeriesLegend(title, rows, columns = []) {
  const wrap = document.createElement("section");
  wrap.className = "time-series-legend";
  const heading = document.createElement("h4");
  heading.textContent = title;
  wrap.appendChild(heading);

  if (!columns.length) {
    const grid = document.createElement("div");
    grid.className = "time-series-legend-grid";
    grid.append(...rows.map(createTimeSeriesLegendRow));
    wrap.appendChild(grid);
    return wrap;
  }

  const tableWrap = document.createElement("div");
  tableWrap.className = "time-series-legend-table-wrap";
  const table = document.createElement("table");
  table.className = "time-series-legend-table";
  const header = table.createTHead().insertRow();
  [{ label: "Model" }, ...columns].forEach((column) => {
    const th = document.createElement("th");
    th.scope = "col";
    th.textContent = column.label;
    if (column.title) th.title = column.title;
    header.appendChild(th);
  });
  const body = table.createTBody();
  rows.forEach((row) => {
    const tr = body.insertRow();
    tr.insertCell().appendChild(createTimeSeriesLegendRow(row));
    columns.forEach((column) => {
      const td = tr.insertCell();
      td.textContent = row[column.key] ?? "N/A";
      if (row.tooltip) td.title = row.tooltip;
    });
  });
  tableWrap.appendChild(table);
  wrap.appendChild(tableWrap);
  return wrap;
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

function appendLeaderboardScatterAxisControls(controls) {
  if (!controls) {
    return;
  }

  controls.appendChild(
    createTimeSeriesSegmentedControl("Scatter x-axis", [
      {
        label: "Price",
        active: state.leaderboardScatterXAxis === "price",
        onClick: () => setLeaderboardScatterXAxis("price"),
      },
      {
        label: "Time",
        active: state.leaderboardScatterXAxis === "time",
        onClick: () => setLeaderboardScatterXAxis("time"),
      },
    ])
  );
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

function appendScatterCiToggleControl(controls, showControl, taskAdjusted = false) {
  if (!controls || !showControl) {
    return;
  }

  controls.appendChild(createTimeSeriesToggleControl(taskAdjusted ? "Intervals" : "CI", state.scatterShowCi, () => setScatterShowCi(!state.scatterShowCi)));
}

function appendTimeSeriesLabelsToggleControl(controls) {
  if (!controls) {
    return;
  }
  controls.appendChild(
    createTimeSeriesToggleControl("Labels", state.timeSeriesShowLabels, () => setTimeSeriesShowLabels(!state.timeSeriesShowLabels))
  );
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

function createTaskAdjustedToggle(title) {
  const toggle = createTimeSeriesToggleControl("Task-adjusted", state.leaderboardChartTaskAdjusted, () =>
    setLeaderboardChartTaskAdjusted(!state.leaderboardChartTaskAdjusted)
  );
  toggle.classList.add("task-adjusted-toggle");
  toggle.title = title;
  return toggle;
}

function renderChartTabControls(container, open = false) {
  if (!container) {
    return;
  }

  const options = document.createElement("details");
  options.className = "dashboard-popover chart-view-options";
  options.open = open;
  const summary = document.createElement("summary");
  summary.className = "compact-control";
  summary.textContent = "View options";
  const group = document.createElement("div");
  group.className = "dashboard-popover-body chart-tab-controls-group";

  if (state.leaderboardChartGroupBy === "model" && !state.leaderboardChartBestByTask) {
    const layoutLabel = document.createElement("label");
    layoutLabel.className = "field model-layout-field";
    const label = document.createElement("span");
    label.textContent = "Model layout";
    const select = document.createElement("select");
    select.id = "modelLeaderboardLayout";
    const layouts = [
      ["auto", "Automatic"],
      ["table", "Single table"],
      ["chart", "Detailed chart"],
    ];
    layouts.forEach(([value, name]) => select.add(new Option(name, value)));
    select.value = state.leaderboardModelLayout;
    select.addEventListener("change", () => {
      state.leaderboardModelLayout = select.value;
      options.open = false;
      persistUiState();
      renderLeaderboard(state.filtered);
      els.leaderboardChartToggle.querySelector("summary")?.focus({ preventScroll: true });
    });
    layoutLabel.append(label, select);
    group.appendChild(layoutLabel);
  }

  if (state.leaderboardChartGroupBy === "model" && !state.leaderboardChartBestByTask && metricsAggregationApi?.buildTaskAdjustedComparison) {
    group.appendChild(createTaskAdjustedToggle("Order model rows by their task-adjusted scores. Turn off to order by observed task means."));
  }
  const bestByTask = createTimeSeriesToggleControl("Best run per task", state.leaderboardChartBestByTask, () =>
    setLeaderboardChartBestByTask(!state.leaderboardChartBestByTask)
  );
  bestByTask.classList.add("best-run-per-task-toggle");
  group.appendChild(bestByTask);

  options.append(summary, group);
  container.appendChild(options);
}

function setupScatterLayout(container, wideLeftMargin) {
  const compact = container.clientWidth < 540;
  if (typeof ResizeObserver === "function") {
    scatterLayoutResizeObserver = new ResizeObserver(() => {
      if (container.isConnected && (container.clientWidth < 540) !== compact) {
        renderLeaderboard(state.filtered);
      }
    });
    scatterLayoutResizeObserver.observe(container);
  }
  return compact
    ? { compact, width: 360, height: 340, margin: { top: 18, right: 16, bottom: 56, left: 56 } }
    : { compact, width: 960, height: 460, margin: { top: 18, right: 26, bottom: 58, left: wideLeftMargin } };
}

function renderLeaderboardTimeSeries(container, runs, options = {}) {
  const { includeScatterAxisSwitch = false } = options;
  const metricKey = state.sortBy;
  const metricLabel = METRIC_LABELS[metricKey] || metricKey;
  const supportsCi = supportsApproximateCi(metricKey);
  const showApproximateCi = supportsCi && state.scatterShowCi;
  const showSelectedTagBadges = hasMultipleSelectedTags();
  const selectedTagColorMap = buildSelectedTagColorMap();
  const source = runs
    .map((run) => {
      const timestampMs = parseRunTimestampMs(run);
      const metricValue = getMetricValueForRun(run, metricKey);
      if (!Number.isFinite(timestampMs) || typeof metricValue !== "number" || !Number.isFinite(metricValue)) {
        return null;
      }
      return {
        run,
        timestampMs,
        metricValue,
        ci: showApproximateCi ? getRunMetricConfidence(run, metricKey) : null,
      };
    })
    .filter(Boolean)
    .sort((a, b) => {
      if (a.timestampMs !== b.timestampMs) {
        return a.timestampMs - b.timestampMs;
      }
      return compareMetricNumbers(a.metricValue, b.metricValue, metricKey);
    });

  const tasks = [...new Set(source.map((entry) => asTrimmedString(entry.run.task)).filter(Boolean))].sort((a, b) =>
    a.localeCompare(b)
  );
  const models = [...new Set(source.map((entry) => asTrimmedString(entry.run.model)).filter(Boolean))].sort((a, b) =>
    a.localeCompare(b)
  );
  const taskColorByName = new Map(tasks.map((task) => [task, getTaskSeriesColor(task)]));
  const modelColorByName = new Map(models.map((model) => [model, getModelSeriesColor(model)]));
  const modelShapeByName = new Map(models.map((model) => [model, getModelSeriesShape(model)]));

  const header = document.createElement("div");
  header.className = "time-series-head";

  const primaryControls = document.createElement("div");
  primaryControls.className = "time-series-controls time-series-controls-primary";
  const secondaryControls = document.createElement("div");
  secondaryControls.className = "time-series-controls time-series-controls-secondary";

  if (includeScatterAxisSwitch) {
    appendLeaderboardScatterAxisControls(primaryControls);
    appendTimeScatterModeControls(primaryControls);
  }
  appendScatterCiToggleControl(secondaryControls, supportsCi);
  appendTimeSeriesLabelsToggleControl(secondaryControls);
  secondaryControls.appendChild(
    createTimeSeriesResetButton(
      state.timeSeriesViewport ? "Reset Zoom" : "Auto Zoom",
      () => state.timeSeriesViewport ? resetTimeSeriesZoom() : setTimeSeriesViewport({ ...autoViewport, auto: true }),
      !state.timeSeriesViewport && !source.length
    )
  );

  if (primaryControls.childElementCount) {
    header.appendChild(primaryControls);
  }
  header.appendChild(secondaryControls);
  container.appendChild(header);

  if (!source.length) {
    const empty = document.createElement("p");
    empty.className = "muted";
    empty.textContent = `No runs with both timestamp and ${metricLabel.toLowerCase()} in current filter.`;
    container.appendChild(empty);
    return;
  }

  const noteWrap = document.createElement("div");
  noteWrap.className = "time-series-notes";
  if (isLowerBetterMetric(metricKey)) {
    const note = document.createElement("p");
    note.className = "muted";
    note.textContent = `${metricLabel} is lower-is-better.`;
    noteWrap.appendChild(note);
  }
  if (supportsCi && showApproximateCi) {
    const ciNote = document.createElement("p");
    ciNote.className = "muted";
    ciNote.textContent = "95% CI is approximated from each run's evaluated examples.";
    noteWrap.appendChild(ciNote);
  }
  const zoomNote = document.createElement("p");
  zoomNote.className = "muted";
  zoomNote.textContent = state.timeSeriesViewport
    ? "Drag on the chart to zoom again. Double-click to reset zoom."
    : "Drag on the chart to zoom into a selected region. Double-click to reset zoom.";
  noteWrap.appendChild(zoomNote);
  if (noteWrap.childElementCount) {
    container.appendChild(noteWrap);
  }

  const chartWrap = document.createElement("div");
  chartWrap.className = "time-series-wrap";
  container.appendChild(chartWrap);

  const { compact, width, height, margin } = setupScatterLayout(container, 68);
  const innerWidth = width - margin.left - margin.right;
  const innerHeight = height - margin.top - margin.bottom;
  const svg = createSvgNode("svg", {
    viewBox: `0 0 ${width} ${height}`,
    class: "time-series-svg",
    "aria-label": `Time series scatterplot for ${metricLabel}`,
  });
  chartWrap.appendChild(svg);

  let fullXMin = Math.min(...source.map((entry) => entry.timestampMs));
  let fullXMax = Math.max(...source.map((entry) => entry.timestampMs));
  if (fullXMin === fullXMax) {
    fullXMin -= 1000 * 60 * 30;
    fullXMax += 1000 * 60 * 30;
  }
  const fullXSpan = Math.max(fullXMax - fullXMin, 1);

  const { full: fullYDomain, auto: autoYDomain } = getScatterMetricDomains(source, metricKey);
  const fullYMin = fullYDomain.min;
  const fullYMax = fullYDomain.max;
  const autoViewport = { xMin: fullXMin, xMax: fullXMax, yMin: autoYDomain.min, yMax: autoYDomain.max };

  const clampedViewport = clampTimeSeriesViewport(state.timeSeriesViewport?.auto ? autoViewport : state.timeSeriesViewport, {
    xMin: fullXMin,
    xMax: fullXMax,
    yMin: fullYMin,
    yMax: fullYMax,
  });
  const xMin = clampedViewport ? clampedViewport.xMin : fullXMin;
  const xMax = clampedViewport ? clampedViewport.xMax : fullXMax;
  const yMin = clampedViewport ? clampedViewport.yMin : fullYMin;
  const yMax = clampedViewport ? clampedViewport.yMax : fullYMax;
  const xSpan = Math.max(xMax - xMin, 1);
  const ySpan = Math.max(yMax - yMin, 1e-9);

  const xToPx = (value) => margin.left + ((value - xMin) / xSpan) * innerWidth;
  const yToPx = (value) => margin.top + innerHeight - ((value - yMin) / ySpan) * innerHeight;
  const pxToX = (px) => xMin + ((px - margin.left) / innerWidth) * xSpan;
  const pxToY = (px) => yMin + ((margin.top + innerHeight - px) / innerHeight) * ySpan;
  const yTicks = isPercentMetric(metricKey) && !clampedViewport ? [0, 25, 50, 75, 100] : buildNumericTicks(yMin, yMax, 5);
  const xTicks = buildNumericTicks(xMin, xMax, Math.min(compact ? 3 : 6, Math.max(2, source.length)));

  yTicks.forEach((tickValue) => {
    const y = yToPx(tickValue);
    svg.appendChild(createSvgNode("line", { x1: margin.left, x2: width - margin.right, y1: y, y2: y, class: "time-series-grid-line" }));
    const label = createSvgNode("text", { x: margin.left - 10, y: y + 4, "text-anchor": "end", class: "time-series-tick" });
    label.textContent = isPercentMetric(metricKey) ? `${formatNum(tickValue, 0)}%` : formatNum(tickValue, 2);
    svg.appendChild(label);
  });

  xTicks.forEach((tickValue) => {
    const x = xToPx(tickValue);
    svg.appendChild(createSvgNode("line", { x1: x, x2: x, y1: margin.top, y2: height - margin.bottom, class: "time-series-grid-line" }));
    const label = createSvgNode("text", {
      x,
      y: height - margin.bottom + 20,
      "text-anchor": "middle",
      class: "time-series-tick",
    });
    label.textContent = formatTimeSeriesTick(tickValue, xSpan);
    svg.appendChild(label);
  });

  svg.appendChild(
    createSvgNode("line", {
      x1: margin.left,
      x2: width - margin.right,
      y1: height - margin.bottom,
      y2: height - margin.bottom,
      class: "time-series-axis",
    })
  );
  svg.appendChild(
    createSvgNode("line", {
      x1: margin.left,
      x2: margin.left,
      y1: margin.top,
      y2: height - margin.bottom,
      class: "time-series-axis",
    })
  );

  const xAxisLabel = createSvgNode("text", {
    x: margin.left + innerWidth / 2,
    y: height - 14,
    "text-anchor": "middle",
    class: "time-series-axis-label",
  });
  xAxisLabel.textContent = "Time";
  svg.appendChild(xAxisLabel);

  const yAxisLabel = createSvgNode("text", {
    x: compact ? 11 : 18,
    y: margin.top + innerHeight / 2,
    transform: `rotate(-90 ${compact ? 11 : 18} ${margin.top + innerHeight / 2})`,
    "text-anchor": "middle",
    class: "time-series-axis-label",
  });
  yAxisLabel.textContent = metricLabel;
  svg.appendChild(yAxisLabel);

  const selectionOverlay = createSvgNode("rect", {
    x: margin.left,
    y: margin.top,
    width: innerWidth,
    height: innerHeight,
    class: "time-series-selection-overlay",
  });
  svg.appendChild(selectionOverlay);

  source.forEach((entry) => {
    if (entry.ci && typeof entry.ci.low === "number" && typeof entry.ci.high === "number") {
      const ciX = xToPx(entry.timestampMs);
      const lowY = yToPx(entry.ci.low);
      const highY = yToPx(entry.ci.high);
      svg.appendChild(
        createSvgNode("line", {
          x1: ciX,
          x2: ciX,
          y1: lowY,
          y2: highY,
          class: "time-series-ci-line",
        })
      );
      svg.appendChild(
        createSvgNode("line", {
          x1: ciX - 5,
          x2: ciX + 5,
          y1: lowY,
          y2: lowY,
          class: "time-series-ci-cap",
        })
      );
      svg.appendChild(
        createSvgNode("line", {
          x1: ciX - 5,
          x2: ciX + 5,
          y1: highY,
          y2: highY,
          class: "time-series-ci-cap",
        })
      );
    }

    const pointGroup = createSvgNode("g", {
      class: `time-series-point${entry.run.filePath === state.selectedRunPath ? " is-selected" : ""}`,
      tabindex: "0",
      role: "button",
      "aria-label": `${entry.run.task}, ${getRunModelDisplayName(entry.run)}, ${formatTs(entry.run.timestamp)}, ${formatMetric(metricKey, entry.metricValue)}${formatCiRange(entry.ci)}`,
    });
    const pointX = xToPx(entry.timestampMs);
    const pointY = yToPx(entry.metricValue);
    appendTimeSeriesPointGlyph(pointGroup, {
      shape: modelShapeByName.get(entry.run.model) || TIME_SERIES_MODEL_SHAPES[0],
      cx: pointX,
      cy: pointY,
      size: 8.8,
      fillColor: "var(--paper-strong)",
      fillOpacity: 0.72,
      outlineColor: modelColorByName.get(entry.run.model) || getModelSeriesColor(entry.run.model),
      strokeWidth: 1.45,
      innerDotColor: taskColorByName.get(entry.run.task) || TIME_SERIES_TASK_COLORS[0],
      innerDotRadius: 2.3,
      isSelected: entry.run.filePath === state.selectedRunPath,
    });
    const title = createSvgNode("title");
    title.textContent = `${entry.run.task} | ${getRunModelDisplayName(entry.run)} | ${formatTs(entry.run.timestamp)} | ${formatMetric(
      metricKey,
      entry.metricValue
    )}${formatCiRange(entry.ci)}`;
    pointGroup.appendChild(title);
    pointGroup.addEventListener("click", () => openRunModal(entry.run));
    pointGroup.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        openRunModal(entry.run);
      }
    });
    svg.appendChild(pointGroup);

    const visibleLabelText = getSelectionAwareScatterRunLabel(entry.run);
    if (state.timeSeriesShowLabels && visibleLabelText) {
      const label = createSvgNode("text", {
        x: pointX + 7,
        y: pointY - 8,
        class: "time-series-point-label",
      });
      label.textContent = truncateTimeSeriesLabel(visibleLabelText, compact ? 18 : 26);
      svg.appendChild(label);
    }

    if (showSelectedTagBadges && state.timeSeriesShowLabels) {
      const pointTags = getSelectedTagsForRun(entry.run);
      const badgeGroup = createTimeSeriesTagBadgeGroup(pointTags, selectedTagColorMap, pointX + 7, pointY + 6, {
        minX: margin.left + 2,
        maxX: width - margin.right - 2,
        maxY: height - margin.bottom - 2,
      });
      if (badgeGroup) {
        svg.appendChild(badgeGroup);
      }
    }
  });

  const selectionRect = createSvgNode("rect", {
    class: "time-series-selection-box",
    visibility: "hidden",
  });
  svg.appendChild(selectionRect);

  const pointerState = {
    dragging: false,
    startX: 0,
    startY: 0,
    currentX: 0,
    currentY: 0,
  };

  const svgPointForEvent = (event) => {
    const rect = svg.getBoundingClientRect();
    const scaleX = width / Math.max(rect.width, 1);
    const scaleY = height / Math.max(rect.height, 1);
    return {
      x: (event.clientX - rect.left) * scaleX,
      y: (event.clientY - rect.top) * scaleY,
    };
  };

  const clampPlotPoint = (point) => ({
    x: Math.max(margin.left, Math.min(width - margin.right, point.x)),
    y: Math.max(margin.top, Math.min(height - margin.bottom, point.y)),
  });

  const updateSelectionBox = () => {
    const left = Math.min(pointerState.startX, pointerState.currentX);
    const top = Math.min(pointerState.startY, pointerState.currentY);
    const boxWidth = Math.abs(pointerState.currentX - pointerState.startX);
    const boxHeight = Math.abs(pointerState.currentY - pointerState.startY);
    selectionRect.setAttribute("x", String(left));
    selectionRect.setAttribute("y", String(top));
    selectionRect.setAttribute("width", String(boxWidth));
    selectionRect.setAttribute("height", String(boxHeight));
    selectionRect.setAttribute("visibility", boxWidth > 0 && boxHeight > 0 ? "visible" : "hidden");
  };

  const stopDragging = () => {
    pointerState.dragging = false;
    selectionRect.setAttribute("visibility", "hidden");
    svg.classList.remove("is-brushing");
  };

  const handleWindowMouseUp = (event) => {
    if (!pointerState.dragging) {
      window.removeEventListener("mouseup", handleWindowMouseUp);
      return;
    }
    const point = clampPlotPoint(svgPointForEvent(event));
    pointerState.currentX = point.x;
    pointerState.currentY = point.y;
    const dx = Math.abs(pointerState.currentX - pointerState.startX);
    const dy = Math.abs(pointerState.currentY - pointerState.startY);
    stopDragging();
    window.removeEventListener("mouseup", handleWindowMouseUp);

    if (dx < 12 || dy < 12) {
      return;
    }

    const left = Math.min(pointerState.startX, pointerState.currentX);
    const right = Math.max(pointerState.startX, pointerState.currentX);
    const top = Math.min(pointerState.startY, pointerState.currentY);
    const bottom = Math.max(pointerState.startY, pointerState.currentY);
    setTimeSeriesViewport({
      xMin: pxToX(left),
      xMax: pxToX(right),
      yMin: pxToY(bottom),
      yMax: pxToY(top),
    });
  };

  selectionOverlay.addEventListener("mousedown", (event) => {
    if (event.button !== 0) {
      return;
    }
    const point = clampPlotPoint(svgPointForEvent(event));
    pointerState.dragging = true;
    pointerState.startX = point.x;
    pointerState.startY = point.y;
    pointerState.currentX = point.x;
    pointerState.currentY = point.y;
    svg.classList.add("is-brushing");
    updateSelectionBox();
    window.addEventListener("mouseup", handleWindowMouseUp);
    event.preventDefault();
  });

  svg.addEventListener("mousemove", (event) => {
    if (!pointerState.dragging) {
      return;
    }
    const point = clampPlotPoint(svgPointForEvent(event));
    pointerState.currentX = point.x;
    pointerState.currentY = point.y;
    updateSelectionBox();
  });

  svg.addEventListener("dblclick", () => {
    resetTimeSeriesZoom();
  });

  const legends = document.createElement("div");
  legends.className = "time-series-legends";
  legends.appendChild(
      createTimeSeriesLegend(
      "Tasks (color)",
      tasks.map((task) => ({
        type: "task",
        color: taskColorByName.get(task),
        label: task,
      }))
    )
  );
  legends.appendChild(
      createTimeSeriesLegend(
      "Models (shape + outline)",
      models.map((model) => ({
        type: "model",
        shape: modelShapeByName.get(model),
        fillOpacity: 0.72,
        strokeColor: modelColorByName.get(model),
        label: model,
      }))
    )
  );
  container.appendChild(legends);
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

function setTimeScatterMode(mode) {
  if (!["date", "per_prediction"].includes(mode) || state.timeScatterMode === mode) return;
  state.timeScatterMode = mode;
  persistUiState();
  renderLeaderboard(state.filtered);
}

function appendTimeScatterModeControls(controls) {
  controls.appendChild(createTimeSeriesSegmentedControl("Time display mode", [
    { label: "Date", active: state.timeScatterMode === "date", onClick: () => setTimeScatterMode("date") },
    { label: "Avg speed", active: state.timeScatterMode === "per_prediction", onClick: () => setTimeScatterMode("per_prediction") },
  ]));
}

function getPriceScatterCostModeLabel(mode = state.priceScatterCostMode) {
  return mode === "per_prompt" ? "Average Cost per Prediction (USD)" : "Estimated Cost (USD)";
}

function getPriceScatterUnknownLabel(mode = state.priceScatterCostMode) {
  return mode === "per_prompt" ? "Unknown Avg/Prediction" : "Unknown Cost";
}

function getPriceScatterUnknownValueText(mode = state.priceScatterCostMode) {
  return mode === "per_prompt" ? "Unknown avg/prediction cost" : "Unknown cost";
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
  return predictions > 0 ? estimatedCostUsd / predictions : null;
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
    details.push(`95% ${intervalType} ${formatMetric(metricKey, entry.ci.low)}–${formatMetric(metricKey, entry.ci.high)}`);
  }
  if (!ranked) details.push(row.adjustment?.reason || "No eligible completed scores for the regression");
  return details.join(" · ");
}

function getScatterRankGlyphStyle(row, color) {
  return row.rank !== null
    ? { fillColor: color, fillOpacity: 0.94, strokeWidth: 1.8 }
    : { fillColor: "var(--paper-strong)", fillOpacity: 1, strokeWidth: 1.6, strokeDasharray: "2.5 1.5" };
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

function appendScatterParetoFrontier(svg, frontier, xToPx, yToPx, plotBounds) {
  if (!frontier.length) return;

  const clip = createSvgNode("clipPath", { id: "leaderboard-pareto-clip" });
  clip.appendChild(createSvgNode("rect", plotBounds));
  const defs = createSvgNode("defs");
  defs.appendChild(clip);
  svg.appendChild(defs);

  const layer = createSvgNode("g", {
    class: "scatter-pareto-frontier",
    "clip-path": "url(#leaderboard-pareto-clip)",
    "aria-hidden": "true",
  });
  const vertices = frontier.map((entry) => ({ x: xToPx(entry.xValue), y: yToPx(entry.metricValue) }));
  if (vertices.length > 1) {
    layer.appendChild(createSvgNode("polyline", {
      class: "scatter-pareto-line",
      points: vertices.map(({ x, y }) => `${x},${y}`).join(" "),
    }));
  }
  vertices.forEach(({ x, y }) => {
    layer.appendChild(createSvgNode("circle", { cx: x, cy: y, r: 8.5, class: "scatter-pareto-marker" }));
  });
  svg.appendChild(layer);
}

function appendScatterRankingNotes(container, comparison, source, paretoCount, paretoTitle) {
  const rankedCount = source.filter((entry) => entry.modelResult?.rank != null).length;
  const key = document.createElement("p");
  key.className = "scatter-ranking-key";
  const ranked = document.createElement("span");
  ranked.className = "scatter-key-ranked";
  ranked.textContent = `Ranked (${rankedCount}) · adjusted score`;
  const unranked = document.createElement("span");
  unranked.className = "scatter-key-unranked";
  unranked.textContent = `Unranked (${source.length - rankedCount}) · observed mean`;
  key.append(ranked, unranked);
  if (paretoCount) {
    const pareto = document.createElement("span");
    pareto.className = "scatter-key-pareto";
    pareto.textContent = `Pareto frontier (${paretoCount} ranked)`;
    pareto.title = paretoTitle;
    key.appendChild(pareto);
  }
  container.appendChild(key);
  const note = document.createElement("p");
  note.className = "muted";
  note.textContent = comparison.tasks.length
    ? `Task-adjusted ranking requires at least ${comparison.minimumObservedTasks}/${comparison.tasks.length} eligible tasks.`
    : "No eligible completed scores for the regression.";
  container.appendChild(note);
}

function renderLeaderboardValueScatter(container, runs, options = {}) {
  const { includeScatterAxisSwitch = false, averageSpeed = false, groupDates = false } = options;
  const scatterViewport = groupDates ? state.timeSeriesViewport
    : averageSpeed ? state.speedScatterViewport : state.priceScatterViewport;
  const setViewport = (viewport) => {
    if (groupDates) return setTimeSeriesViewport(viewport);
    if (!averageSpeed) return setPriceScatterViewport(viewport);
    state.speedScatterViewport = normalizeTimeSeriesViewport(viewport);
    persistUiState();
    renderLeaderboard(state.filtered);
  };
  const resetZoom = () => {
    if (groupDates) return resetTimeSeriesZoom();
    return averageSpeed ? setViewport(null) : resetPriceScatterZoom();
  };
  const valueKind = groupDates ? "date" : averageSpeed ? "speed" : "price";
  const formatValue = groupDates ? (value) => formatTs(new Date(value).toISOString())
    : averageSpeed ? (value) => `${formatNum(value, 3)} s/request` : formatUsd;
  const metricKey = state.sortBy;
  const metricLabel = METRIC_LABELS[metricKey] || metricKey;
  const supportsCi = supportsApproximateCi(metricKey);
  const showApproximateCi = supportsCi && state.scatterShowCi;
  const priceScatterCostMode = state.priceScatterCostMode;
  const xAxisTitle = groupDates ? "Latest scored run date"
    : averageSpeed ? "Mean Successful Request Duration (seconds; lower is faster)" : getPriceScatterCostModeLabel(priceScatterCostMode);
  const unknownBandLabelText = groupDates ? "Unknown Date" : averageSpeed ? "Unknown Speed" : getPriceScatterUnknownLabel(priceScatterCostMode);
  const unknownValueText = groupDates ? "Unknown date" : averageSpeed ? "Unknown speed" : getPriceScatterUnknownValueText(priceScatterCostMode);
  const averagedValueLabel = averageSpeed ? "speed" : priceScatterCostMode === "per_prompt" ? "avg/prediction cost" : "cost";
  const groupBy = state.leaderboardScatterGroupBy;
  const noGrouping = groupBy === "none";
  const comparison = groupBy === "model" ? getLeaderboardTaskAdjustment(metricKey) : null;
  const modelResults = new Map(comparison ? buildModelLeaderboardRows(runs, comparison, metricKey).map((row) => [row.model, row]) : []);
  const entriesWithMetric = runs
    .map((run) => {
      const metricValue = getMetricValueForRun(run, metricKey);
      if (typeof metricValue !== "number" || !Number.isFinite(metricValue)) {
        return null;
      }
      const xValue = groupDates ? parseRunTimestampMs(run)
        : averageSpeed ? getAverageSpeedForRun(run) : getPriceScatterValueForRun(run, priceScatterCostMode);
      const hasKnownValue = Number.isFinite(xValue);
      return {
        run,
        metricValue,
        xValue: hasKnownValue ? xValue : null,
        hasKnownValue,
      };
    })
    .filter(Boolean);

  const tasks = [...new Set(entriesWithMetric.map((entry) => asTrimmedString(entry.run.task)).filter(Boolean))].sort((a, b) =>
    a.localeCompare(b)
  );
  const models = [...new Set(entriesWithMetric.map((entry) => asTrimmedString(entry.run.model)).filter(Boolean))].sort((a, b) =>
    a.localeCompare(b)
  );
  const modelRunsByName = new Map();
  entriesWithMetric.forEach((entry) => {
    const modelName = asTrimmedString(entry.run.model);
    if (!modelName) {
      return;
    }
    if (!modelRunsByName.has(modelName)) {
      modelRunsByName.set(modelName, []);
    }
    modelRunsByName.get(modelName).push(entry.run);
  });
  const taskColorByName = new Map(tasks.map((task) => [task, getTaskSeriesColor(task)]));
  const modelColorByName = new Map(models.map((model) => [model, getModelSeriesColor(model)]));
  const modelShapeByName = new Map(models.map((model) => [model, getModelSeriesShape(model)]));
  const groups = new Map();
  entriesWithMetric.forEach((entry) => {
    const groupKey =
      noGrouping
        ? entry.run.filePath
        : groupBy === "task"
        ? asTrimmedString(entry.run.task) || "Unknown task"
        : asTrimmedString(entry.run.model) || "Unknown model";
    if (!groups.has(groupKey)) {
      groups.set(groupKey, []);
    }
    groups.get(groupKey).push(entry);
  });
  const source = Array.from(groups.entries())
    .map(([groupKey, groupEntries]) => {
      const representative = [...groupEntries].sort((a, b) => {
        const diff = compareMetricNumbers(a.metricValue, b.metricValue, metricKey);
        if (diff !== 0) {
          return diff;
        }
        return parseRunTimestampMs(b.run) - parseRunTimestampMs(a.run);
      })[0];
      const knownValues = groupEntries.filter((entry) => entry.hasKnownValue).map((entry) => entry.xValue);
      const groupRuns = groupEntries.map((entry) => entry.run);
      const aggregationUnitKey =
        noGrouping
          ? null
          : groupBy === "task"
          ? (entry) => asTrimmedString(entry.run.model) || "Unknown model"
          : (entry) => asTrimmedString(entry.run.task) || "Unknown task";
      const balancedAggregate =
        noGrouping
          ? null
          : buildBalancedGroupAggregate(groupEntries, {
              getUnitKey: aggregationUnitKey,
              getMetricValue: (entry) => entry.metricValue,
              getPriceValue: (entry) => entry.xValue,
              getConfidenceRows: (unitEntries) =>
                unitEntries.map((entry) => getRunMetricConfidence(entry.run, metricKey)),
            });
      const modelResult = modelResults.get(groupKey);
      const ranked = modelResult?.rank != null;
      const observedMetric = modelResult ? modelResult.observed : noGrouping
        ? groupEntries.reduce((sum, entry) => sum + entry.metricValue, 0) / groupEntries.length
        : balancedAggregate.metricValue;
      let interval = null;
      if (state.scatterShowCi && ranked) {
        interval = getRankedScatterInterval(modelResult, metricKey);
      } else if (showApproximateCi) {
        interval = modelResult ? modelResult.ci
          : groupEntries.length === 1 ? getRunMetricConfidence(representative.run, metricKey)
          : noGrouping ? getMeanMetricConfidence(groupRuns, metricKey, observedMetric) : balancedAggregate.ci;
      }
      const xValue = groupDates
        ? knownValues.length ? Math.max(...knownValues) : null
        : noGrouping ? averageFiniteNumbers(knownValues) : balancedAggregate.priceValue;
      const sharedSuffix = groupBy === "model" ? getSharedRunEffortSuffix(groupRuns) : "";
      const label =
        noGrouping
          ? `${representative.run.task} / ${getRunModelDisplayName(representative.run)}`
          : groupBy === "model"
          ? `${groupKey}${sharedSuffix ? ` ${sharedSuffix}` : ""}`
          : groupKey;
      return {
        groupKey,
        label,
        count: groupEntries.length,
        xValue,
        hasKnownValue: knownValues.length > 0,
        modelResult,
        metricValue: ranked ? modelResult.adjustment.score : observedMetric,
        ci: interval,
        unknownValueCount: groupEntries.length - knownValues.length,
        representativeRun: representative.run,
        unitCount: noGrouping ? groupEntries.length : balancedAggregate.unitCount,
        runs: groupRuns,
      };
    })
    .sort((a, b) => {
      if (a.hasKnownValue !== b.hasKnownValue) {
        return a.hasKnownValue ? 1 : -1;
      }
      if (a.xValue !== b.xValue) {
        return a.xValue - b.xValue;
      }
      const diff = compareMetricNumbers(a.metricValue, b.metricValue, metricKey);
      if (diff !== 0) {
        return diff;
      }
      return a.label.localeCompare(b.label);
    });
  const numericSource = source.filter((entry) => entry.hasKnownValue);
  const unknownBandSource = source.filter((entry) => !entry.hasKnownValue);
  const paretoFrontier = getRankedScatterParetoFrontier(numericSource, metricKey);
  const paretoEntries = new Set(paretoFrontier);
  const paretoXObjective = groupDates ? "earlier scored run dates" : averageSpeed ? "shorter request duration" : "lower price";
  const paretoYObjective = `${isLowerBetterMetric(metricKey) ? "lower" : "higher"} ${metricLabel}`;
  const paretoTitle = `Nondominated ranked models by ${paretoXObjective} and ${paretoYObjective}.`;

  const header = document.createElement("div");
  header.className = "time-series-head";
  const primaryControls = document.createElement("div");
  primaryControls.className = "time-series-controls time-series-controls-primary";
  const secondaryControls = document.createElement("div");
  secondaryControls.className = "time-series-controls time-series-controls-secondary";
  if (includeScatterAxisSwitch) {
    appendLeaderboardScatterAxisControls(primaryControls);
  }
  if (averageSpeed || groupDates) {
    appendTimeScatterModeControls(primaryControls);
  } else {
    primaryControls.appendChild(
      createTimeSeriesSegmentedControl("Price aggregation mode", [
        {
          label: "Total",
          active: priceScatterCostMode === "total",
          onClick: () => setPriceScatterCostMode("total"),
        },
        {
          label: "Avg Price",
          active: priceScatterCostMode === "per_prompt",
          onClick: () => setPriceScatterCostMode("per_prompt"),
        },
      ])
    );
  }
  if (groupBy === "model" && metricsAggregationApi?.buildTaskAdjustedComparison) {
    primaryControls.appendChild(createTaskAdjustedToggle("Use task-adjusted scores for ranked models and observed means for unranked models."));
  }
  const hasPredictionRanges = source.some((entry) => entry.modelResult?.rank != null && entry.modelResult.adjustment.predictionRange);
  appendScatterCiToggleControl(secondaryControls, supportsCi || hasPredictionRanges, Boolean(comparison));
  appendTimeSeriesLabelsToggleControl(secondaryControls);
  secondaryControls.appendChild(
    createTimeSeriesResetButton(
      scatterViewport ? "Reset Zoom" : "Auto Zoom",
      () => scatterViewport ? resetZoom() : setViewport({ ...autoViewport, auto: true }),
      !scatterViewport && !numericSource.length
    )
  );
  if (primaryControls.childElementCount) {
    header.appendChild(primaryControls);
  }
  header.appendChild(secondaryControls);
  container.appendChild(header);

  if (!source.length) {
    const empty = document.createElement("p");
    empty.className = "muted";
    empty.textContent = `No runs with ${metricLabel.toLowerCase()} in current filter.`;
    container.appendChild(empty);
    return;
  }

  const noteWrap = document.createElement("div");
  noteWrap.className = "time-series-notes";
  if (comparison) appendScatterRankingNotes(noteWrap, comparison, source, paretoFrontier.length, paretoTitle);
  if (isLowerBetterMetric(metricKey)) {
    const note = document.createElement("p");
    note.className = "muted";
    note.textContent = `${metricLabel} is lower-is-better.`;
    noteWrap.appendChild(note);
  }
  if (groupDates || comparison) {
    const xNote = document.createElement("p");
    xNote.className = "muted";
    xNote.textContent = groupDates ? "Dates show the latest scored run in each group."
      : `${averageSpeed ? "Speed" : "Price"} averages use the tasks with recorded values.`;
    noteWrap.appendChild(xNote);
  }
  if (state.scatterShowCi && (showApproximateCi || hasPredictionRanges)) {
    const ciNote = document.createElement("p");
    ciNote.className = "muted";
    const intervals = [];
    if (showApproximateCi) intervals.push("95% confidence intervals from evaluated example counts");
    if (hasPredictionRanges) intervals.push("95% prediction ranges for estimated scores");
    ciNote.textContent = `${intervals.join(" · ")}.`;
    noteWrap.appendChild(ciNote);
  }
  if (averageSpeed) {
    const speedNote = document.createElement("p");
    speedNote.className = "muted";
    speedNote.textContent = "Mean successful request duration, excluding failed retry attempts and resume gaps. Each batch counts as one request.";
    const sourceNote = getRequestDurationSourceNote(runs);
    if (sourceNote) speedNote.textContent += ` ${sourceNote}.`;
    noteWrap.appendChild(speedNote);
  }
  const zoomNote = document.createElement("p");
  zoomNote.className = "muted";
  zoomNote.textContent = numericSource.length
    ? scatterViewport
      ? "Drag to zoom again. Double-click to reset."
      : `Drag in the numeric ${valueKind} area to zoom. Double-click to reset.`
    : `Zoom is unavailable because none of the visible points have a known numeric ${valueKind}.`;
  noteWrap.appendChild(zoomNote);
  if (noteWrap.childElementCount) {
    container.appendChild(noteWrap);
  }

  const chartWrap = document.createElement("div");
  chartWrap.className = "time-series-wrap";
  container.appendChild(chartWrap);

  const { compact, width, height, margin } = setupScatterLayout(container, 78);
  const innerWidth = width - margin.left - margin.right;
  const innerHeight = height - margin.top - margin.bottom;
  const svg = createSvgNode("svg", {
    viewBox: `0 0 ${width} ${height}`,
    class: "time-series-svg",
    "aria-label": `${xAxisTitle} versus ${metricLabel} scatterplot`,
  });
  chartWrap.appendChild(svg);

  const hasNumericAxis = numericSource.length > 0;
  const unknownBandWidth = unknownBandSource.length ? compact ? 60 : 88 : 0;
  const unknownBandGap = unknownBandSource.length && hasNumericAxis ? compact ? 8 : 14 : 0;
  const plotLeft = margin.left + unknownBandWidth + unknownBandGap;
  const numericInnerWidth = width - margin.right - plotLeft;
  const xValues = numericSource.map((entry) => entry.xValue);
  let autoXDomain = { min: 0, max: 1 };
  if (hasNumericAxis && groupDates) {
    const min = Math.min(...xValues);
    const max = Math.max(...xValues);
    const pad = min === max ? 30 * 60 * 1000 : 0;
    autoXDomain = { min: min - pad, max: max + pad };
  } else if (hasNumericAxis) {
    autoXDomain = expandNumericDomain(Math.min(...xValues), Math.max(...xValues), {
        clampMin: 0,
        fallbackPad: 0.01,
    });
  }
  const fullXDomain = groupDates ? autoXDomain : { min: 0, max: autoXDomain.max };
  const { full: fullYDomain, auto: autoYDomain } = getScatterMetricDomains(source, metricKey);
  const autoViewport = {
    xMin: autoXDomain.min, xMax: autoXDomain.max,
    yMin: autoYDomain.min, yMax: autoYDomain.max,
  };
  const symlogConstant = hasNumericAxis && !groupDates ? computeSymlogConstant(xValues) : 1;
  const projectX = (value) => groupDates ? value : symlogTransform(value, symlogConstant);
  const unprojectX = (value) => groupDates ? value : symlogInverse(value, symlogConstant);
  const clampedViewport = hasNumericAxis
    ? clampTimeSeriesViewport(
        scatterViewport?.auto ? autoViewport : scatterViewport,
        {
          xMin: fullXDomain.min,
          xMax: fullXDomain.max,
          yMin: fullYDomain.min,
          yMax: fullYDomain.max,
        },
        {
          x: groupDates ? 1 : 1e-9,
          y: 1e-9,
        }
      )
    : null;
  const xDomain = clampedViewport
    ? { min: clampedViewport.xMin, max: clampedViewport.xMax }
    : fullXDomain;
  const yDomain = clampedViewport
    ? { min: clampedViewport.yMin, max: clampedViewport.yMax }
    : fullYDomain;
  const xDomainProjectedMin = projectX(xDomain.min);
  const xDomainProjectedMax = projectX(xDomain.max);
  const xProjectedSpan = Math.max(xDomainProjectedMax - xDomainProjectedMin, 1e-9);
  const xToPx = (value) =>
    plotLeft + ((projectX(value) - xDomainProjectedMin) / xProjectedSpan) * numericInnerWidth;
  const yToPx = (value) => margin.top + innerHeight - ((value - yDomain.min) / (yDomain.max - yDomain.min)) * innerHeight;
  const pxToX = (px) =>
    unprojectX(xDomainProjectedMin + ((px - plotLeft) / Math.max(numericInnerWidth, 1)) * xProjectedSpan);
  const pxToY = (px) => yDomain.min + ((margin.top + innerHeight - px) / innerHeight) * (yDomain.max - yDomain.min);
  const unknownBandCenterX = margin.left + unknownBandWidth / 2;
  const unknownBandJitter = Math.min(unknownBandWidth * 0.23, 18);

  const yTicks = buildNumericTicks(yDomain.min, yDomain.max, 5);
  const xTicks = !hasNumericAxis ? [] : groupDates
    ? buildNumericTicks(xDomain.min, xDomain.max, Math.min(compact ? 3 : 6, Math.max(2, numericSource.length)))
    : buildSymlogPriceTicks(xDomain.min, xDomain.max, symlogConstant, compact ? 4 : 6);

  yTicks.forEach((tickValue) => {
    const y = yToPx(tickValue);
    svg.appendChild(createSvgNode("line", { x1: margin.left, x2: width - margin.right, y1: y, y2: y, class: "time-series-grid-line" }));
    const label = createSvgNode("text", { x: margin.left - 10, y: y + 4, "text-anchor": "end", class: "time-series-tick" });
    label.textContent = isPercentMetric(metricKey) ? `${formatNum(tickValue, 0)}%` : formatNum(tickValue, 2);
    svg.appendChild(label);
  });

  if (unknownBandSource.length) {
    svg.appendChild(
      createSvgNode("rect", {
        x: margin.left,
        y: margin.top,
        width: unknownBandWidth,
        height: innerHeight,
        class: "time-series-unknown-band",
      })
    );
    const unknownBandLabel = createSvgNode("text", {
      x: unknownBandCenterX,
      y: margin.top + 14,
      "text-anchor": "middle",
      class: "time-series-unknown-band-label",
    });
    unknownBandLabel.textContent = compact ? "Unknown" : unknownBandLabelText;
    svg.appendChild(unknownBandLabel);
    const unknownBandTick = createSvgNode("text", {
      x: unknownBandCenterX,
      y: height - margin.bottom + 20,
      "text-anchor": "middle",
      class: "time-series-tick",
    });
    unknownBandTick.textContent = "Unknown";
    svg.appendChild(unknownBandTick);
  }

  xTicks.forEach((tickValue) => {
    const x = xToPx(tickValue);
    svg.appendChild(createSvgNode("line", { x1: x, x2: x, y1: margin.top, y2: height - margin.bottom, class: "time-series-grid-line" }));
    const label = createSvgNode("text", {
      x,
      y: height - margin.bottom + 20,
      "text-anchor": "middle",
      class: "time-series-tick",
    });
    label.textContent = groupDates ? formatTimeSeriesTick(tickValue, xDomain.max - xDomain.min)
      : averageSpeed ? formatNum(tickValue, 3) : formatUsdAxisTick(tickValue);
    svg.appendChild(label);
  });

  svg.appendChild(
    createSvgNode("line", {
      x1: margin.left,
      x2: width - margin.right,
      y1: height - margin.bottom,
      y2: height - margin.bottom,
      class: "time-series-axis",
    })
  );
  svg.appendChild(
    createSvgNode("line", {
      x1: margin.left,
      x2: margin.left,
      y1: margin.top,
      y2: height - margin.bottom,
      class: "time-series-axis",
    })
  );

  const xAxisLabel = createSvgNode("text", {
    x: hasNumericAxis
      ? plotLeft + numericInnerWidth / 2
      : margin.left + (unknownBandWidth ? unknownBandWidth / 2 : innerWidth / 2),
    y: height - 18,
    "text-anchor": "middle",
    class: "time-series-axis-label",
  });
  xAxisLabel.textContent = compact && averageSpeed ? "Mean request duration (s)" : xAxisTitle;
  svg.appendChild(xAxisLabel);
  if (!groupDates) {
    const xAxisSubLabel = createSvgNode("text", {
      x: hasNumericAxis
        ? plotLeft + numericInnerWidth / 2
        : margin.left + (unknownBandWidth ? unknownBandWidth / 2 : innerWidth / 2),
      y: height - 4,
      "text-anchor": "middle",
      class: "time-series-tick",
    });
    xAxisSubLabel.textContent = "(compressed symlog scale)";
    svg.appendChild(xAxisSubLabel);
  }

  const yAxisLabel = createSvgNode("text", {
    x: compact ? 11 : 18,
    y: margin.top + innerHeight / 2,
    transform: `rotate(-90 ${compact ? 11 : 18} ${margin.top + innerHeight / 2})`,
    "text-anchor": "middle",
    class: "time-series-axis-label",
  });
  yAxisLabel.textContent = comparison ? `${metricLabel} (adjusted / observed)` : metricLabel;
  svg.appendChild(yAxisLabel);

  const selectionOverlay = createSvgNode("rect", {
    x: plotLeft,
    y: margin.top,
    width: hasNumericAxis ? numericInnerWidth : 0,
    height: innerHeight,
    class: "time-series-selection-overlay",
  });
  svg.appendChild(selectionOverlay);

  appendScatterParetoFrontier(svg, paretoFrontier, xToPx, yToPx, {
    x: plotLeft,
    y: margin.top,
    width: numericInnerWidth,
    height: innerHeight,
  });

  const getUnknownBandX = (entry) => {
    const jitterSeed = hashOrdinalKey(`${entry.groupKey}|${entry.label}|${entry.count}`);
    const jitterRatio = (jitterSeed % 1000) / 999;
    return unknownBandCenterX + (jitterRatio - 0.5) * 2 * unknownBandJitter;
  };

  source.forEach((entry) => {
    const isSelected = entry.runs.some((run) => run.filePath === state.selectedRunPath);
    const ranked = entry.modelResult?.rank != null;
    const isPareto = paretoEntries.has(entry);
    const valueLabelText = entry.hasKnownValue ? formatValue(entry.xValue) : unknownValueText;
    const valueDetailText = [
      averageSpeed ? getRequestDurationSourceNote(entry.runs) : "",
      entry.hasKnownValue
        ? entry.unknownValueCount
          ? groupDates ? `${formatNum(entry.unknownValueCount, 0)} run(s) without a date`
            : `${formatNum(entry.unknownValueCount, 0)} run(s) omitted from average ${averagedValueLabel}`
          : ""
        : `Shown in ${unknownBandLabelText} band`,
    ].filter(Boolean).join("; ");
    const metricText = entry.modelResult ? getScatterModelScoreText(entry, comparison, metricKey)
      : `${entry.count > 1 ? "avg " : ""}${formatMetric(metricKey, entry.metricValue)}${formatCiRange(entry.ci)}`;
    const pointDetails = [
      entry.label,
      entry.count > 1 && entry.hasKnownValue ? `${groupDates ? "latest" : "avg"} ${valueLabelText}` : valueLabelText,
      metricText,
      isPareto ? "Pareto frontier" : "",
      noGrouping
        ? `${formatNum(entry.count, 0)} run(s)`
        : formatGroupedAggregateCount(
            entry.count,
            entry.unitCount,
            groupBy === "task" ? "model" : "task",
            groupBy === "task" ? "models" : "tasks"
          ),
      valueDetailText,
    ].filter(Boolean);
    const pointGroup = createSvgNode("g", {
      class: `time-series-point${isSelected ? " is-selected" : ""}`,
      tabindex: "0",
      role: "button",
      "aria-label": pointDetails.join(", "),
    });
    if (groupBy === "model") pointGroup.dataset.model = entry.groupKey;
    if (entry.modelResult) {
      pointGroup.dataset.category = ranked ? "ranked" : "other";
      if (ranked) pointGroup.dataset.rank = String(entry.modelResult.rank);
    }
    if (isPareto) pointGroup.dataset.pareto = "true";
    const pointX = entry.hasKnownValue ? xToPx(entry.xValue) : getUnknownBandX(entry);
    const pointY = yToPx(entry.metricValue);
    if (entry.ci && typeof entry.ci.low === "number" && typeof entry.ci.high === "number") {
      const lowY = yToPx(entry.ci.low);
      const highY = yToPx(entry.ci.high);
      svg.appendChild(
        createSvgNode("line", {
          x1: pointX,
          x2: pointX,
          y1: lowY,
          y2: highY,
          class: "time-series-ci-line",
        })
      );
      svg.appendChild(
        createSvgNode("line", {
          x1: pointX - 5,
          x2: pointX + 5,
          y1: lowY,
          y2: lowY,
          class: "time-series-ci-cap",
        })
      );
      svg.appendChild(
        createSvgNode("line", {
          x1: pointX - 5,
          x2: pointX + 5,
          y1: highY,
          y2: highY,
          class: "time-series-ci-cap",
        })
      );
    }
    const fillColor =
      noGrouping
        ? "var(--paper-strong)"
        : groupBy === "task"
        ? taskColorByName.get(entry.groupKey) || TIME_SERIES_TASK_COLORS[0]
        : "var(--paper-strong)";
    const outlineColor =
      noGrouping
        ? modelColorByName.get(entry.representativeRun.model) || getModelSeriesColor(entry.representativeRun.model)
        : groupBy === "model"
        ? modelColorByName.get(entry.groupKey) || getModelSeriesColor(entry.groupKey)
        : "var(--ink)";
    const shape =
      noGrouping
        ? modelShapeByName.get(entry.representativeRun.model) || TIME_SERIES_MODEL_SHAPES[0]
        : groupBy === "model"
        ? modelShapeByName.get(entry.groupKey) || TIME_SERIES_MODEL_SHAPES[0]
        : "circle";
    appendTimeSeriesPointGlyph(pointGroup, {
      shape,
      cx: pointX,
      cy: pointY,
      size: entry.modelResult ? ranked ? 12 : 9.5 : entry.count > 1 ? 10.5 : 8.6,
      fillColor,
      fillOpacity: groupBy === "task" ? 0.88 : 0.74,
      outlineColor,
      strokeWidth: groupBy === "task" ? 1.35 : 1.55,
      innerDotColor:
        noGrouping
          ? taskColorByName.get(asTrimmedString(entry.representativeRun.task)) || TIME_SERIES_TASK_COLORS[0]
          : "",
      innerDotRadius: noGrouping ? 2.2 : null,
      isSelected,
      ...(entry.modelResult ? getScatterRankGlyphStyle(entry.modelResult, outlineColor) : {}),
    });
    const title = createSvgNode("title");
    title.textContent = pointDetails.join(" | ");
    pointGroup.appendChild(title);
    pointGroup.addEventListener("click", () => openRunModal(entry.representativeRun));
    pointGroup.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        openRunModal(entry.representativeRun);
      }
    });
    svg.appendChild(pointGroup);

    if (state.timeSeriesShowLabels) {
      const visibleLabelText = buildGroupedScatterPointLabelText(entry, groupBy, valueLabelText);
      const label = createSvgNode("text", {
        x: pointX + 7,
        y: pointY - 8,
        class: "time-series-point-label",
      });
      label.textContent = truncateTimeSeriesLabel(ranked ? `#${entry.modelResult.rank} ${visibleLabelText}` : visibleLabelText, compact ? 20 : 30);
      svg.appendChild(label);
    }
  });

  const selectionRect = createSvgNode("rect", {
    class: "time-series-selection-box",
    visibility: "hidden",
  });
  svg.appendChild(selectionRect);

  const pointerState = {
    dragging: false,
    startX: 0,
    startY: 0,
    currentX: 0,
    currentY: 0,
  };

  const svgPointForEvent = (event) => {
    const rect = svg.getBoundingClientRect();
    const scaleX = width / Math.max(rect.width, 1);
    const scaleY = height / Math.max(rect.height, 1);
    return {
      x: (event.clientX - rect.left) * scaleX,
      y: (event.clientY - rect.top) * scaleY,
    };
  };

  const clampPlotPoint = (point) => ({
    x: Math.max(plotLeft, Math.min(width - margin.right, point.x)),
    y: Math.max(margin.top, Math.min(height - margin.bottom, point.y)),
  });

  const updateSelectionBox = () => {
    const left = Math.min(pointerState.startX, pointerState.currentX);
    const top = Math.min(pointerState.startY, pointerState.currentY);
    const boxWidth = Math.abs(pointerState.currentX - pointerState.startX);
    const boxHeight = Math.abs(pointerState.currentY - pointerState.startY);
    selectionRect.setAttribute("x", String(left));
    selectionRect.setAttribute("y", String(top));
    selectionRect.setAttribute("width", String(boxWidth));
    selectionRect.setAttribute("height", String(boxHeight));
    selectionRect.setAttribute("visibility", boxWidth > 0 && boxHeight > 0 ? "visible" : "hidden");
  };

  const stopDragging = () => {
    pointerState.dragging = false;
    selectionRect.setAttribute("visibility", "hidden");
    svg.classList.remove("is-brushing");
  };

  const handleWindowMouseUp = (event) => {
    if (!pointerState.dragging) {
      window.removeEventListener("mouseup", handleWindowMouseUp);
      return;
    }
    const point = clampPlotPoint(svgPointForEvent(event));
    pointerState.currentX = point.x;
    pointerState.currentY = point.y;
    const dx = Math.abs(pointerState.currentX - pointerState.startX);
    const dy = Math.abs(pointerState.currentY - pointerState.startY);
    stopDragging();
    window.removeEventListener("mouseup", handleWindowMouseUp);

    if (dx < 12 || dy < 12) {
      return;
    }

    const left = Math.min(pointerState.startX, pointerState.currentX);
    const right = Math.max(pointerState.startX, pointerState.currentX);
    const top = Math.min(pointerState.startY, pointerState.currentY);
    const bottom = Math.max(pointerState.startY, pointerState.currentY);
    setViewport({
      xMin: pxToX(left),
      xMax: pxToX(right),
      yMin: pxToY(bottom),
      yMax: pxToY(top),
    });
  };

  if (hasNumericAxis) {
    selectionOverlay.addEventListener("mousedown", (event) => {
      if (event.button !== 0) {
        return;
      }
      const point = clampPlotPoint(svgPointForEvent(event));
      pointerState.dragging = true;
      pointerState.startX = point.x;
      pointerState.startY = point.y;
      pointerState.currentX = point.x;
      pointerState.currentY = point.y;
      svg.classList.add("is-brushing");
      updateSelectionBox();
      window.addEventListener("mouseup", handleWindowMouseUp);
      event.preventDefault();
    });

    svg.addEventListener("mousemove", (event) => {
      if (!pointerState.dragging) {
        return;
      }
      const point = clampPlotPoint(svgPointForEvent(event));
      pointerState.currentX = point.x;
      pointerState.currentY = point.y;
      updateSelectionBox();
    });
  }

  svg.addEventListener("dblclick", () => {
    resetZoom();
  });

  const legends = document.createElement("div");
  legends.className = "time-series-legends";
  if (noGrouping) {
    legends.appendChild(
      createTimeSeriesLegend(
        "Tasks (color)",
        tasks.map((task) => ({
          type: "task",
          color: taskColorByName.get(task),
          label: task,
        }))
      )
    );
    legends.appendChild(
      createTimeSeriesLegend(
        "Models (shape + outline, hover to see pricing)",
        models.map((model) => ({
          type: "model",
          shape: modelShapeByName.get(model),
          fillOpacity: 0.72,
          strokeColor: modelColorByName.get(model),
          label: model,
          tooltip: buildModelLegendPricingTooltip(model, modelRunsByName.get(model) || []),
        }))
      )
    );
  } else if (groupBy === "task") {
    legends.appendChild(
      createTimeSeriesLegend(
        "Tasks (color)",
        tasks.map((task) => ({
          type: "task",
          color: taskColorByName.get(task),
          label: task,
        }))
      )
    );
  } else {
    legends.classList.add("time-series-model-legends");
    const xColumnLabel = groupDates ? "Latest date" : averageSpeed ? "Avg speed (s)"
      : priceScatterCostMode === "per_prompt" ? "Avg $/pred." : "Total price";
    const xColumnTitle = groupDates ? xAxisTitle
      : `${xAxisTitle}, with equal weight for tasks with recorded values.`;
    const formatLegendX = (value) => {
      if (!Number.isFinite(value)) return "N/A";
      if (groupDates) return formatValue(value);
      if (averageSpeed) return formatNum(value, 3);
      return `$${value.toLocaleString(undefined, { maximumSignificantDigits: 3 })}`;
    };
    const columns = [
      { key: "axisValue", label: xColumnLabel, title: xColumnTitle },
      { key: "observedScore", label: "Observed", title: `Observed ${metricLabel}` },
      { key: "adjustedScore", label: "Adjusted", title: `Task-adjusted ${metricLabel}. Unranked models may have an estimate below the ranking coverage requirement.` },
    ];
    const legendRow = (entry) => {
      const model = entry.groupKey;
      const color = modelColorByName.get(model);
      return {
        type: "model",
        shape: modelShapeByName.get(model),
        strokeColor: color,
        ...(entry.modelResult ? getScatterRankGlyphStyle(entry.modelResult, color) : {}),
        label: entry.modelResult?.rank != null ? `#${entry.modelResult.rank} ${entry.label}` : entry.label,
        axisValue: formatLegendX(entry.xValue),
        observedScore: formatMetric(metricKey, entry.modelResult?.observed ?? entry.metricValue),
        adjustedScore: formatMetric(metricKey, entry.modelResult?.adjustment?.score),
        tooltip: [
          `${xAxisTitle}: ${entry.hasKnownValue ? valueKind === "price" ? formatDetailedUsd(entry.xValue) : formatValue(entry.xValue) : "N/A"}`,
          entry.modelResult ? getScatterModelScoreText(entry, comparison, metricKey) : "",
          paretoEntries.has(entry) ? "Pareto frontier" : "",
          buildModelLegendPricingTooltip(model, entry.runs),
        ].filter(Boolean).join("\n"),
      };
    };
    if (comparison) {
      const ranked = source.filter((entry) => entry.modelResult?.rank != null)
        .sort((a, b) => a.modelResult.rank - b.modelResult.rank || a.label.localeCompare(b.label));
      const unranked = source.filter((entry) => entry.modelResult?.rank == null)
        .sort((a, b) => compareMetricNumbers(a.metricValue, b.metricValue, metricKey) || a.label.localeCompare(b.label));
      if (ranked.length) legends.appendChild(createTimeSeriesLegend("Ranked models · adjusted score", ranked.map(legendRow), columns));
      if (unranked.length) legends.appendChild(createTimeSeriesLegend("Unranked models · observed mean", unranked.map(legendRow), columns));
    } else {
      const orderedModels = [...source].sort((a, b) => a.label.localeCompare(b.label));
      legends.appendChild(createTimeSeriesLegend("Models", orderedModels.map(legendRow), columns));
    }
  }
  container.appendChild(legends);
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
    if (run.filePath === state.selectedRunPath) {
      tr.classList.add("selected-row");
    }
    const open = () => {
      openRunModal(run);
      tbody.querySelector(".selected-row")?.classList.remove("selected-row");
      tr.classList.add("selected-row");
    };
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
  if (state.leaderboardScatterXAxis === "time") {
    if (state.timeScatterMode === "per_prediction") {
      renderLeaderboardValueScatter(container, runs, { includeScatterAxisSwitch: true, averageSpeed: true });
    } else if (state.leaderboardScatterGroupBy !== "none") {
      renderLeaderboardValueScatter(container, runs, { includeScatterAxisSwitch: true, groupDates: true });
    } else {
      renderLeaderboardTimeSeries(container, runs, { includeScatterAxisSwitch: true });
    }
    return;
  }
  renderLeaderboardValueScatter(container, runs, { includeScatterAxisSwitch: true });
}

function renderLeaderboard(runs) {
  modelLeaderboardResizeObserver?.disconnect();
  modelLeaderboardResizeObserver = null;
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
  panel.className = `leaderboard-panel${
    state.leaderboardTab === "radar"
      ? " leaderboard-panel-radar"
      : state.leaderboardTab === "scatter"
        ? " leaderboard-panel-time-series"
        : ""
  }`;
  els.leaderboardChart.appendChild(panel);

  if (state.leaderboardTab === "custom") {
    renderCustomLeaderboard(panel, runs);
    return;
  }
  if (state.leaderboardTab === "scatter") {
    renderLeaderboardScatter(panel, runs);
    return;
  }
  if (state.leaderboardTab === "table") {
    panel.classList.add("run-table-panel");
    renderLeaderboardMetricsTable(panel, viewRuns);
    return;
  }
  if (state.leaderboardTab === "radar") {
    renderRadarPanel(panel, runs);
    return;
  }
  if (state.leaderboardTab === "agreement") {
    renderAgreement(panel, runs);
    return;
  }
  if (state.leaderboardTab === "chart") {
    if (state.leaderboardChartBestByTask) {
      renderBestByTask(panel, runs);
      return;
    }
    if (state.leaderboardChartGroupBy === "model" && state.leaderboardModelLayout !== "chart") {
      renderModelLeaderboard(panel, runs);
      return;
    }
    renderLeaderboardChart(panel, runs);
    return;
  }
  renderLeaderboardChart(panel, runs);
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
  const metricLabel = METRIC_LABELS[metricKey] || metricKey;
  const bestByTask = {};
  const metricIsLowerBetter = isLowerBetterMetric(metricKey);

  runs.forEach((run) => {
    const metricValue = getMetricValueForRun(run, metricKey);
    if (metricValue === null || Number.isNaN(metricValue)) return;
    const current = bestByTask[run.task];
    if (!current || compareMetricNumbers(metricValue, current.metricValue, metricKey) < 0) {
      bestByTask[run.task] = { run, metricValue };
    }
  });

  const items = Object.values(bestByTask)
    .sort((a, b) => compareMetricNumbers(a.metricValue, b.metricValue, metricKey));

  if (!items.length) {
    container.innerHTML = `<p class="muted">No task-level ${metricLabel.toLowerCase()} data found.</p>`;
    return;
  }

  if (metricIsLowerBetter) {
    const note = document.createElement("p");
    note.className = "leaderboard-ci-note muted";
    note.textContent = `${metricLabel} is lower-is-better.`;
    container.appendChild(note);
  }

  const max = resolveLeaderboardBarMax(
    metricKey,
    items.map((item) => item.metricValue)
  );
  const visibleCount = getVisibleItemCount("bestByTaskVisibleCount", BEST_BY_TASK_PAGE_SIZE, items.length);
  items.slice(0, visibleCount).forEach(({ run, metricValue }) => {
    container.appendChild(
      createBarRow(
        `${run.task} / ${getRunModelDisplayName(run)}`,
        metricValue,
        max,
        (value) => formatMetric(metricKey, value),
        "warm",
        () => openRunModal(run),
        null,
        "",
        { metricKey }
      )
    );
  });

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
}

function getPredictionCountForRun(run) {
  return run.predictionCount ?? run.totalExamples ?? run.truthLabelCount ?? 0;
}

const TOKEN_SEGMENTS = [
  { key: "uncached", label: "Uncached input", color: "#6ea8ff" },
  { key: "cached", label: "Cached input", color: "#50e3c2" },
  { key: "output", label: "Output excluding thinking", color: "#ffb36b" },
  { key: "thinking", label: "Thinking", color: "#f472b6" },
];

const RADAR_COLORS = ["#6ea8ff", "#50e3c2", "#ffb36b", "#f472b6", "#facc15", "#22d3ee", "#fb7185", "#4ade80"];
const TIME_SERIES_TASK_COLORS = [
  "#6ea8ff",
  "#50e3c2",
  "#ffb36b",
  "#f472b6",
  "#facc15",
  "#22d3ee",
  "#fb7185",
  "#4ade80",
  "#f97316",
  "#38bdf8",
  "#e879f9",
  "#34d399",
];
const TIME_SERIES_MODEL_OUTLINE_COLORS = [
  "#93c5fd",
  "#fca5a5",
  "#fde047",
  "#86efac",
  "#c4b5fd",
  "#fb7185",
  "#67e8f9",
  "#fdba74",
  "#bef264",
  "#818cf8",
  "#f0abfc",
  "#6ee7b7",
  "#f87171",
  "#f59e0b",
  "#2dd4bf",
  "#d8b4fe",
  "#60a5fa",
  "#fb923c",
  "#84cc16",
  "#e879f9",
  "#38bdf8",
  "#ef4444",
  "#facc15",
  "#22c55e",
];
const TIME_SERIES_MODEL_SHAPES = ["circle", "square", "diamond", "triangle", "triangle_down", "hexagon", "pentagon", "octagon"];
const SELECTED_TAG_BADGE_COLORS = ["#6ea8ff", "#50e3c2", "#ffb36b", "#f472b6", "#facc15", "#22d3ee", "#fb7185", "#4ade80"];
let cachedModelSeriesStyleUniverseKey = "";
let cachedModelSeriesStyleMap = new Map();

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
  return TIME_SERIES_TASK_COLORS[
    getStableOrdinalIndex(taskName, TIME_SERIES_TASK_COLORS.length, state.tasks, "task-color")
  ] || TIME_SERIES_TASK_COLORS[0];
}

function buildModelSeriesStyleMap(universe = state.models) {
  const normalizedUniverse = uniqueNonEmptyStrings(universe);
  const universeKey = normalizedUniverse.join("\u001f");
  if (cachedModelSeriesStyleUniverseKey === universeKey) {
    return cachedModelSeriesStyleMap;
  }

  const shapeBuckets = new Map();
  normalizedUniverse.forEach((modelName) => {
    const shapeIndex = getStableOrdinalIndex(modelName, TIME_SERIES_MODEL_SHAPES.length, normalizedUniverse, "model-shape");
    if (!shapeBuckets.has(shapeIndex)) {
      shapeBuckets.set(shapeIndex, []);
    }
    shapeBuckets.get(shapeIndex).push(modelName);
  });

  const nextMap = new Map();
  shapeBuckets.forEach((bucketModels, shapeIndex) => {
    bucketModels.forEach((modelName, bucketIndex) => {
      const colorIndex = (shapeIndex * 5 + bucketIndex * 11) % TIME_SERIES_MODEL_OUTLINE_COLORS.length;
      nextMap.set(modelName, {
        color: TIME_SERIES_MODEL_OUTLINE_COLORS[colorIndex] || TIME_SERIES_MODEL_OUTLINE_COLORS[0],
        shape: TIME_SERIES_MODEL_SHAPES[shapeIndex] || TIME_SERIES_MODEL_SHAPES[0],
      });
    });
  });

  cachedModelSeriesStyleUniverseKey = universeKey;
  cachedModelSeriesStyleMap = nextMap;
  return cachedModelSeriesStyleMap;
}

function getModelSeriesStyle(modelName) {
  const normalized = asTrimmedString(modelName);
  if (!normalized) {
    return {
      color: TIME_SERIES_MODEL_OUTLINE_COLORS[0],
      shape: TIME_SERIES_MODEL_SHAPES[0],
    };
  }

  const styleMap = buildModelSeriesStyleMap(state.models);
  if (styleMap.has(normalized)) {
    return styleMap.get(normalized);
  }

  const shapeIndex = getStableOrdinalIndex(normalized, TIME_SERIES_MODEL_SHAPES.length, [], "model-shape");
  const colorOffset = getStableOrdinalIndex(normalized, TIME_SERIES_MODEL_OUTLINE_COLORS.length, [], "model-color");
  const colorIndex = (shapeIndex * 5 + colorOffset * 11) % TIME_SERIES_MODEL_OUTLINE_COLORS.length;
  return {
    color: TIME_SERIES_MODEL_OUTLINE_COLORS[colorIndex] || TIME_SERIES_MODEL_OUTLINE_COLORS[0],
    shape: TIME_SERIES_MODEL_SHAPES[shapeIndex] || TIME_SERIES_MODEL_SHAPES[0],
  };
}

function getModelSeriesColor(modelName) {
  return getModelSeriesStyle(modelName).color;
}

function getModelSeriesShape(modelName) {
  return getModelSeriesStyle(modelName).shape;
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

function truncateAxisLabel(label, maxChars = 14) {
  const text = String(label || "");
  if (text.length <= maxChars) {
    return text;
  }
  return `${text.slice(0, maxChars - 1)}...`;
}

function truncateRadarAxisLabel(label, maxChars = 22) {
  const text = String(label || "").replace(/\s+/g, " ").trim();
  if (text.length <= maxChars) {
    return text;
  }
  return `${text.slice(0, maxChars - 1)}...`;
}

function getRadarSeriesColor(index, totalCount) {
  if (totalCount <= RADAR_COLORS.length) {
    return RADAR_COLORS[index % RADAR_COLORS.length];
  }
  const hue = Math.round((210 + (index * 360) / totalCount) % 360);
  return `hsl(${hue}, 76%, 60%)`;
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

  const modelCandidates = (state.selectedModels.length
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

  const usesAutoRanking = state.selectedModels.length === 0;
  const orderedSeries = usesAutoRanking
    ? [...populatedSeries].sort((a, b) => {
        const diff = compareMetricNumbers(a.mean, b.mean, metricKey);
        if (diff !== 0) return diff;
        return a.model.localeCompare(b.model);
      })
    : populatedSeries;
  const visibleCount = usesAutoRanking
    ? getVisibleItemCount("radarVisibleSeriesCount", RADAR_MODEL_PAGE_SIZE, orderedSeries.length)
    : orderedSeries.length;
  const visibleSeries = orderedSeries.slice(0, visibleCount);

  return {
    axes: axesCandidates,
    series: visibleSeries,
    hiddenModelCount: Math.max(0, orderedSeries.length - visibleSeries.length),
    totalSeriesCount: orderedSeries.length,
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

function buildRadarSvg(tasks, seriesRows, metricKey, scaleMode, colorCount = seriesRows.length) {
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
    const color = getRadarSeriesColor(idx, colorCount);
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
  wrap.className = "radar-wrap";
  const svg = buildRadarSvg(dataset.axes, dataset.series, metricKey, scaleMode, dataset.totalSeriesCount);
  wrap.appendChild(svg);

  const legend = document.createElement("div");
  legend.className = "radar-legend";
  dataset.series.forEach((row, idx) => {
    const entry = document.createElement("div");
    entry.className = "radar-legend-row";
    const line = document.createElement("span");
    line.className = "radar-legend-line";
    line.style.background = getRadarSeriesColor(idx, dataset.totalSeriesCount);
    const text = document.createElement("span");
    text.className = "mono";
    text.textContent = `${row.model} | avg ${row.mean == null ? "N/A" : formatMetric(metricKey, row.mean)}`;
    entry.appendChild(line);
    entry.appendChild(text);
    legend.appendChild(entry);
  });
  wrap.appendChild(legend);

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
          state.radarVisibleSeriesCount = dataset.totalSeriesCount;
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
    title: pricing.pricingBasis === "api_equivalent" ? "API-equivalent pricing calculation" : "Pricing calculation",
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
    els.runModalTitle.textContent = "Run Details";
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
    ? "API-Equivalent Cost Estimate"
    : "Estimated Cost (current catalogue)";
  els.runModalTitle.textContent = `${run.task} / ${run.model}`;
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
  els.runModal.classList.remove("hidden");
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
  if (options.syncUrl !== false) {
    updateUrlFromState();
  }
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
  renderModelFilterControls();
  renderTagControls();
  renderRunFilterControls(inspectableRuns.length);
  updateMobileFilterSummary();
  updateResetFiltersButton();
  renderLeaderboard(state.filtered);
  requestAnimationFrame(() => {
    updateSidebarScrollAffordances();
  });
}

function renderError(message, preserveExisting = false) {
  els.sourceMessage.textContent = message;
  els.sourceMessage.hidden = false;
  if (!preserveExisting) {
    modelLeaderboardResizeObserver?.disconnect();
    modelLeaderboardResizeObserver = null;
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
  state.radarVisibleSeriesCount = RADAR_MODEL_PAGE_SIZE;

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
