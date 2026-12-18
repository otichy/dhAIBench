(function initMetricsAggregationApi(global) {
  "use strict";

  function asTrimmedString(value) {
    return typeof value === "string" ? value.trim() : "";
  }

  function isFiniteNumber(value) {
    return typeof value === "number" && Number.isFinite(value);
  }

  function averageFiniteNumbers(values) {
    const numeric = (Array.isArray(values) ? values : []).filter(isFiniteNumber);
    if (!numeric.length) {
      return null;
    }
    return numeric.reduce((sum, value) => sum + value, 0) / numeric.length;
  }

  function isKnownPartialRun(run) {
    const raw = run.rawMetrics || run;
    return Boolean(raw.stop_reason) || (
      isFiniteNumber(raw.truth_label_count) &&
      isFiniteNumber(raw.evaluated_example_count) &&
      raw.evaluated_example_count < raw.truth_label_count
    );
  }

  // Any explicit temperature overrides the provider default, including 0 and 1.
  // Missing historical metadata is unknown; tags recover recorded sweeps.
  function temperatureOverride(payload) {
    const source = payload && typeof payload === "object" ? payload : {};
    const raw = source.rawMetrics || source;
    const config = source.runConfig || raw.run_config || {};
    const summary = source.controlSummary || raw.request_control_summary || {};
    const candidates = [
      ["run_config.temperature", config.temperature],
      ["request_control_summary.configured.temperature", summary.configured?.temperature],
      ["request_control_summary.per_control.temperature.configured_value", summary.per_control?.temperature?.configured_value],
      ["temperature", raw.temperature],
    ];
    for (const [sourceName, value] of candidates) {
      if (value == null || (typeof value === "string" && ["", "default", "null", "none"].includes(value.trim().toLowerCase()))) continue;
      const numeric = typeof value === "string" ? Number(value) : value;
      return { overridden: true, temperature: typeof numeric === "number" && Number.isFinite(numeric) ? numeric : value,
        source: sourceName, status: "explicit" };
    }
    const tags = config.tags || source.tags || raw.tags || "";
    const text = Array.isArray(tags) ? tags.join(";") : String(tags);
    const match = text.match(/(?:^|[;,\s])temp(?:erature)?[_=:]\s*(-?\d+(?:\.\d+)?)(?=$|[;,\s])/i);
    if (match) return { overridden: true, temperature: Number(match[1]), source: "tags", status: "explicit" };
    const known = Object.hasOwn(config, "temperature") || Object.hasOwn(summary.configured || {}, "temperature") || Object.hasOwn(raw, "temperature");
    return { overridden: false, temperature: null, source: "", status: known ? "unset" : "unknown" };
  }

  function buildBalancedAggregate(items, options = {}) {
    const source = Array.isArray(items) ? items : [];
    const getUnitKey = typeof options.getUnitKey === "function" ? options.getUnitKey : () => "";
    const getMetricValue =
      typeof options.getMetricValue === "function" ? options.getMetricValue : (item) => item;
    const getPriceValue = typeof options.getPriceValue === "function" ? options.getPriceValue : null;
    const units = new Map();

    source.forEach((item, index) => {
      const unitKey = asTrimmedString(getUnitKey(item, index));
      if (!units.has(unitKey)) {
        units.set(unitKey, []);
      }
      units.get(unitKey).push(item);
    });

    const summaries = Array.from(units.entries())
      .map(([key, unitItems]) => {
        const metricValue = averageFiniteNumbers(unitItems.map((item, index) => getMetricValue(item, index)));
        if (!isFiniteNumber(metricValue)) {
          return null;
        }
        const priceValues = getPriceValue
          ? unitItems.map((item, index) => getPriceValue(item, index)).filter(isFiniteNumber)
          : [];
        return {
          key,
          items: unitItems,
          metricValue,
          priceValue: priceValues.length ? averageFiniteNumbers(priceValues) : null,
          knownPriceCount: priceValues.length,
        };
      })
      .filter(Boolean);

    return {
      units: summaries,
      metricValue: averageFiniteNumbers(summaries.map((summary) => summary.metricValue)),
      priceValue: getPriceValue
        ? averageFiniteNumbers(summaries.map((summary) => summary.priceValue))
        : null,
      unitCount: summaries.length,
      pricedUnitCount: summaries.filter((summary) => isFiniteNumber(summary.priceValue)).length,
      itemCount: source.length,
    };
  }

  function cholesky(matrix) {
    const size = matrix.length;
    const lower = Array.from({ length: size }, () => Array(size).fill(0));
    for (let i = 0; i < size; i += 1) {
      for (let j = 0; j <= i; j += 1) {
        let value = matrix[i][j];
        for (let k = 0; k < j; k += 1) {
          value -= lower[i][k] * lower[j][k];
        }
        if (i === j) {
          // A singular matrix means some task effects cannot be compared.
          if (value <= 1e-10) return null;
          lower[i][j] = Math.sqrt(value);
        } else {
          lower[i][j] = value / lower[j][j];
        }
      }
    }
    return lower;
  }

  // Solve L^T x = rhs. Also used to sample correlated task-effect errors.
  function solveTranspose(lower, rhs) {
    const result = [...rhs];
    for (let i = result.length - 1; i >= 0; i -= 1) {
      for (let j = i + 1; j < result.length; j += 1) {
        result[i] -= lower[j][i] * result[j];
      }
      result[i] /= lower[i][i];
    }
    return result;
  }

  function fitTaskEffects(models, taskCount) {
    // Fit y(model, task) = model intercept + task effect by least squares.
    // Centering within each model eliminates its intercept. Task zero is the
    // reference, leaving only taskCount - 1 coefficients to solve for.
    const size = taskCount - 1;
    const matrix = Array.from({ length: size }, () => Array(size).fill(0));
    const rhs = Array(size).fill(0);
    let observationCount = 0;
    for (const model of models) {
      const count = model.observed.length;
      observationCount += count;
      for (const observation of model.observed) {
        if (observation.index === 0) continue;
        const i = observation.index - 1;
        rhs[i] += observation.value - model.mean;
        matrix[i][i] += 1;
        for (const other of model.observed) {
          if (other.index > 0) matrix[i][other.index - 1] -= 1 / count;
        }
      }
    }
    const lower = cholesky(matrix);
    if (!lower) return null;

    // Solve L L^T beta = rhs, then recover each model intercept.
    const intermediate = [...rhs];
    for (let i = 0; i < size; i += 1) {
      for (let j = 0; j < i; j += 1) {
        intermediate[i] -= lower[i][j] * intermediate[j];
      }
      intermediate[i] /= lower[i][i];
    }
    const effects = [0, ...solveTranspose(lower, intermediate)];
    let residualSumSquares = 0;
    for (const model of models) {
      model.intercept = model.mean - averageFiniteNumbers(model.observed.map(({ index }) => effects[index]));
      for (const { index, value } of model.observed) {
        residualSumSquares += (value - model.intercept - effects[index]) ** 2;
      }
    }
    const degreesOfFreedom = observationCount - models.length - size;
    return {
      effects,
      lower,
      degreesOfFreedom,
      residualSd: degreesOfFreedom > 0 ? Math.sqrt(residualSumSquares / degreesOfFreedom) : null,
    };
  }

  function normalGenerator() {
    // A fixed seed makes prediction ranges reproducible when filters are restored.
    let seed = 0x9e3779b9;
    const uniform = () => {
      seed ^= seed << 13;
      seed ^= seed >>> 17;
      seed ^= seed << 5;
      return (seed >>> 0) / 4294967296;
    };
    let spare = null;
    return () => {
      if (spare !== null) {
        const value = spare;
        spare = null;
        return value;
      }
      const radius = Math.sqrt(-2 * Math.log(uniform()));
      const angle = 2 * Math.PI * uniform();
      spare = radius * Math.sin(angle);
      return radius * Math.cos(angle);
    };
  }

  function addPredictionRanges(models, fit, restoreScale, taskCount) {
    if (!models.length) return;
    const normal = normalGenerator();
    const draws = 4096;
    // Joint Student-t predictive draws include coefficient uncertainty and a
    // new residual for each missing model/task cell. Observed cells stay fixed.
    for (let draw = 0; draw < draws; draw += 1) {
      let chiSquare = 0;
      for (let i = 0; i < fit.degreesOfFreedom; i += 1) {
        chiSquare += normal() ** 2;
      }
      const scale = fit.residualSd * Math.sqrt(fit.degreesOfFreedom / chiSquare);
      const taskErrors = [0, ...solveTranspose(fit.lower, fit.lower.map(() => normal()))];
      for (const model of models) {
        const interceptError = normal() / Math.sqrt(model.observed.length) -
          averageFiniteNumbers(model.observed.map(({ index }) => taskErrors[index]));
        let total = model.observedTotal;
        for (const index of model.missing) {
          const prediction = model.intercept + fit.effects[index] +
            scale * (interceptError + taskErrors[index] + normal());
          total += restoreScale(prediction);
        }
        model.draws.push(total / taskCount);
      }
    }
    for (const model of models) {
      model.draws.sort((a, b) => a - b);
      model.row.predictionRange = {
        low: model.draws[Math.floor(draws * 0.025)],
        high: model.draws[Math.ceil(draws * 0.975) - 1],
      };
    }
  }

  // The comparison uses one equally weighted observation per model/task. Only
  // missing observations are replaced by regression predictions.
  function buildTaskAdjustedComparison(items, options = {}) {
    const source = Array.isArray(items) ? items : [];
    const metricKey = options.metricKey;
    const getMetricValue = typeof options.getMetricValue === "function" ? options.getMetricValue : (item) => item.metric;
    const min = metricKey === "cohen_kappa" ? -1 : 0;
    const max = metricKey === "cohen_kappa" ? 1 : 100;
    const clip = (value) => Math.max(min, Math.min(max, value));
    const logit = (value) => {
      const p = Math.max(0.001, Math.min(0.999, value / 100));
      return Math.log(p / (1 - p));
    };
    const fitScale = metricKey === "accuracy" ? logit : (value) => value;
    const restoreScale = metricKey === "accuracy" ? (value) => 100 / (1 + Math.exp(-value)) : clip;
    const eligible = source.filter((run) => {
      const score = getMetricValue(run);
      return asTrimmedString(run.model) && asTrimmedString(run.task) &&
        isFiniteNumber(score) && score >= min && score <= max && !isKnownPartialRun(run);
    });
    const taskNames = Array.isArray(options.taskNames) && options.taskNames.length
      ? options.taskNames
      : eligible.map((run) => run.task);
    const tasks = [...new Set(taskNames.map(asTrimmedString).filter(Boolean))].sort();
    const taskSet = new Set(tasks);
    const groups = new Map();
    for (const run of eligible) {
      if (!taskSet.has(asTrimmedString(run.task))) continue;
      const model = asTrimmedString(run.model);
      if (!groups.has(model)) groups.set(model, []);
      groups.get(model).push(run);
    }
    const rows = [...groups.keys()].sort().map((model) => {
      const aggregate = buildBalancedAggregate(groups.get(model), {
        getUnitKey: (run) => run.task,
        getMetricValue,
      });
      const units = new Map(aggregate.units.map((unit) => [unit.key, unit]));
      return {
        model,
        observedTaskCount: aggregate.unitCount,
        observedMean: aggregate.metricValue,
        score: null,
        ranked: false,
        predictionRange: null,
        reason: "",
        breakdown: tasks.map((task) => ({
          task,
          score: units.get(task)?.metricValue ?? null,
          items: units.get(task)?.items ?? [],
          estimated: false,
        })),
      };
    });
    // At least half the overall score must come from measured tasks to rank.
    const minimumObservedTasks = Math.min(tasks.length, Math.max(2, Math.ceil(tasks.length / 2)));
    const models = rows.map((row) => {
      const observed = [];
      const missing = [];
      let observedTotal = 0;
      row.breakdown.forEach((unit, index) => {
        if (unit.score === null) {
          missing.push(index);
        } else {
          observedTotal += unit.score;
          observed.push({ index, value: fitScale(unit.score) });
        }
      });
      return { row, observed, missing, observedTotal, mean: averageFiniteNumbers(observed.map((item) => item.value)) };
    });
    const fit = tasks.length > 1 ? fitTaskEffects(models, tasks.length) : null;
    const predicted = [];
    for (const model of models) {
      const { row, missing } = model;
      if (!missing.length) {
        row.score = row.observedMean;
      } else if (row.observedTaskCount < 2) {
        row.reason = "At least two observed tasks are needed to estimate missing scores";
      } else if (!fit) {
        row.reason = "Insufficient overlap between tasks to estimate missing scores";
      } else if (fit.degreesOfFreedom <= 0) {
        row.reason = "Insufficient overlapping results to estimate prediction uncertainty";
      } else {
        for (const index of missing) {
          row.breakdown[index].score = restoreScale(model.intercept + fit.effects[index]);
          row.breakdown[index].estimated = true;
        }
        row.score = averageFiniteNumbers(row.breakdown.map((unit) => unit.score));
        model.draws = [];
        predicted.push(model);
      }
      if (row.score !== null) {
        row.ranked = row.observedTaskCount >= minimumObservedTasks;
        if (!row.ranked) {
          row.reason = `Overall ranking requires at least ${minimumObservedTasks} observed tasks`;
        }
      }
    }
    addPredictionRanges(predicted, fit, restoreScale, tasks.length);
    return { tasks, rows, minimumObservedTasks };
  }

  global.DHAIBenchMetricsAggregation = {
    buildBalancedAggregate,
    buildTaskAdjustedComparison,
    isKnownPartialRun,
    temperatureOverride,
  };
})(typeof globalThis !== "undefined" ? globalThis : this);
