"""Exercise task-adjusted scores and the default dashboard view."""
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import re
import subprocess
import threading
import unittest

try:
    from playwright.sync_api import sync_playwright
except ImportError:
    sync_playwright = None


ROOT = Path(__file__).resolve().parents[1]
TASKS = list("ABCDEF")


def record(model, task, metric, **kwargs):
    return dict(model=model, task=task, metric=metric, **kwargs)


def calculate(records, metric="macro_recall", tasks=None):
    script = f"""
    require({json.dumps(str(ROOT / 'web/metrics_aggregation.js'))});
    const {{records, options}} = JSON.parse(require('fs').readFileSync(0, 'utf8'));
    console.log(JSON.stringify(globalThis.DHAIBenchMetricsAggregation.buildTaskAdjustedComparison(records, options)));
    """
    result = subprocess.run(
        ["node", "-e", script], input=json.dumps({
            "records": records, "options": {"metricKey": metric, "taskNames": tasks},
        }), encoding="utf-8", capture_output=True, check=True,
    )
    return json.loads(result.stdout)


def additive_fixture():
    records = []
    for model, base, coverage in [
        ("complete", 90, 6), ("reference", 80, 6),
        ("partial", 95, 3), ("low-coverage", 98, 2), ("singleton", 100, 1),
    ]:
        records.extend(record(model, task, base - 10 * i) for i, task in enumerate(TASKS[:coverage]))
    # Repeat counts must not change task importance or the fitted effects.
    records[0]["metric"] = 80
    records.append(record("complete", "A", 100))
    return records


class TaskAdjustedTests(unittest.TestCase):
    def test_equal_task_means_estimates_and_ranking_coverage(self):
        result = calculate(additive_fixture())
        rows = {row["model"]: row for row in result["rows"]}
        self.assertEqual(result["minimumObservedTasks"], 3)
        self.assertEqual(rows["complete"]["score"], 65)
        self.assertIsNone(rows["complete"]["predictionRange"])
        self.assertAlmostEqual(rows["partial"]["score"], 70)
        self.assertTrue(rows["partial"]["ranked"])
        self.assertEqual([cell["estimated"] for cell in rows["partial"]["breakdown"]],
                         [False, False, False, True, True, True])
        for cell, expected in zip(rows["partial"]["breakdown"], [95, 85, 75, 65, 55, 45]):
            self.assertAlmostEqual(cell["score"], expected)
        self.assertAlmostEqual(rows["low-coverage"]["score"], 73)
        self.assertFalse(rows["low-coverage"]["ranked"])
        self.assertEqual(rows["singleton"]["observedMean"], 100)
        self.assertIsNone(rows["singleton"]["score"])
        self.assertFalse(rows["singleton"]["ranked"])

    def test_accuracy_uses_logit_scale_and_preserves_measured_scores(self):
        def percent(logit):
            return 100 / (1 + math.exp(-logit))

        records = [record(model, task, percent(intercept + effect))
                   for model, intercept, coverage in [("a", 1, 3), ("b", 2, 3), ("c", 3, 2)]
                   for task, effect in list(zip("ABC", [-1, 0, 1]))[:coverage]]
        row = next(row for row in calculate(records, "accuracy")["rows"] if row["model"] == "c")
        self.assertEqual(row["breakdown"][0]["score"], percent(2))
        self.assertAlmostEqual(row["breakdown"][2]["score"], percent(4))
        self.assertAlmostEqual(row["score"], sum(percent(i) for i in [2, 3, 4]) / 3)

    def test_prediction_ranges_keep_observations_fixed_and_are_reproducible(self):
        records = additive_fixture()
        records[1]["metric"] = 76
        first = calculate(records)
        second = calculate(list(reversed(records)))
        for left, right in zip(first["rows"], second["rows"]):
            self.assertEqual(left["model"], right["model"])
            if left["predictionRange"] is None:
                continue
            measured_total = sum(cell["score"] for cell in left["breakdown"] if cell["items"])
            missing_count = len(TASKS) - left["observedTaskCount"]
            bounds = left["predictionRange"]
            self.assertGreater(bounds["high"], bounds["low"])
            self.assertGreaterEqual(bounds["low"], measured_total / len(TASKS))
            self.assertLessEqual(bounds["high"], (measured_total + 100 * missing_count) / len(TASKS))
            self.assertAlmostEqual(bounds["low"], right["predictionRange"]["low"])
            self.assertAlmostEqual(bounds["high"], right["predictionRange"]["high"])

    def test_disconnected_tasks_and_saturated_fit_cannot_supply_missing_scores(self):
        disconnected = [record("a", "A", 80), record("a", "B", 70),
                        record("b", "C", 80), record("b", "D", 70)]
        saturated = [record("a", "A", 80), record("a", "B", 70),
                     record("b", "B", 90), record("b", "C", 80)]
        for records in [disconnected, saturated]:
            for row in calculate(records)["rows"]:
                self.assertIsNone(row["score"])
                self.assertFalse(row["ranked"])
                self.assertIn("Insufficient", row["reason"])

    def test_partial_runs_and_unknown_task_scores_do_not_create_coverage(self):
        records = additive_fixture() + [
            record("singleton", "B", 99, rawMetrics={"stop_reason": "quota"}),
            record("singleton", "C", 99, rawMetrics={"truth_label_count": 100, "evaluated_example_count": 3}),
            record("singleton", "G", None),
        ]
        result = calculate(records)
        self.assertEqual(result["tasks"], TASKS)
        singleton = next(row for row in result["rows"] if row["model"] == "singleton")
        self.assertEqual(singleton["observedTaskCount"], 1)
        self.assertTrue(all(not row["ranked"] for row in calculate(records, tasks=TASKS + ["G"])["rows"]))

    def test_single_task_rank_and_bounded_kappa_estimates(self):
        rows = calculate(additive_fixture(), tasks=["A"])["rows"]
        self.assertTrue(all(row["ranked"] and row["predictionRange"] is None for row in rows))
        self.assertEqual(next(row for row in rows if row["model"] == "singleton")["score"], 100)
        records = [record(model, task, score) for model, values in [
            ("a", [-1, -.5, 0]), ("b", [-.8, -.3, .2]), ("c", [.8, 1]),
        ] for task, score in zip("ABC", values)]
        row = next(row for row in calculate(records, "cohen_kappa")["rows"] if row["model"] == "c")
        self.assertEqual(row["breakdown"][2]["score"], 1)
        self.assertAlmostEqual(row["score"], 2.8 / 3)


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


@unittest.skipIf(sync_playwright is None, "Playwright is optional")
class TaskAdjustedBrowserTests(unittest.TestCase):
    def test_default_ranking_filters_drilldown_and_shared_mode(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), partial(QuietHandler, directory=str(ROOT)))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        fixtures = {}
        records = additive_fixture() + [
            record("complete", "A", 100, rawMetrics={"stop_reason": "quota"}),
            record("stopped", "F", 99, rawMetrics={"stop_reason": "quota"}),
        ]
        for i, item in enumerate(records):
            score = item["metric"] / 100
            name = f"fixture{i}__fixture__{item['model']}__2026-12-01-00-00__metrics.json"
            fixtures[name] = {
                "model_details": {"provider": "fixture", "model_requested": item["model"]},
                "run_config": {"task_name": item["task"]},
                "accuracy": score, "macro_f1": score, "macro_recall": score,
                "calibration_metrics": {"available": True, "ece": 1 - score},
                "prediction_count": 100, "evaluated_example_count": 100, "truth_label_count": 100,
                # The fast, high-observed-score unranked models must never enter the frontier.
                "mean_request_duration_seconds": .01 if item["model"] in ("low-coverage", "singleton", "stopped") else (i + 1) / 10,
                **item.get("rawMetrics", {}),
            }
        fixtures["fixture_missing__fixture__no-score__2026-12-01-00-00__metrics.json"] = {
            "model_details": {"provider": "fixture", "model_requested": "no-score"},
            "run_config": {"task_name": "A"}, "macro_f1": .5,
            "prediction_count": 100, "evaluated_example_count": 100, "truth_label_count": 100,
        }
        temperature_run = "fixture_temp__fixture__temp-only__2026-12-01-00-00__metrics.json"
        fixtures[temperature_run] = {
            "model_details": {"provider": "fixture", "model_requested": "temp-only"},
            "run_config": {"task_name": "A", "temperature": 0, "tags": "temp_0.0;token-test"},
            "accuracy": .99, "macro_f1": .99, "macro_recall": .99,
            "prediction_count": 100, "evaluated_example_count": 100, "truth_label_count": 100,
            "request_control_summary": {"attempts_total": 110},
            "token_usage_totals": {"input_tokens_total": 1000, "cached_input_tokens_total": 300,
                                   "non_cached_input_tokens_total": 700, "output_tokens_total": 500,
                                   "thinking_tokens_total": 200},
        }
        try:
            with sync_playwright() as p:
                launch_options = {"headless": True}
                if os.environ.get("DHAIBENCH_BROWSER_CHANNEL"):
                    launch_options["channel"] = os.environ["DHAIBENCH_BROWSER_CHANNEL"]
                browser = p.chromium.launch(**launch_options)
                page = browser.new_page(viewport={"width": 1440, "height": 960})
                errors = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                page.route("**/metrics-manifest.json", lambda route: route.fulfill(json={
                    "metrics_files": ["../data/metrics/" + name for name in fixtures],
                }))
                page.route("**/data/metrics/", lambda route: route.fulfill(
                    body="".join(f'<a href="{name}">{name}</a>' for name in fixtures), content_type="text/html"))
                page.route("**/fixture*__metrics.json", lambda route: route.fulfill(
                    json=fixtures[route.request.url.rsplit("/", 1)[-1]]))
                page.route("**/agreement_summary.json", lambda route: route.fulfill(json={"repeat_groups": [], "cross_model": {}}))
                page.route("**/agreement_clusters.json", lambda route: route.fulfill(status=404, body=""))
                page.goto(f"http://127.0.0.1:{server.server_port}/web/#metric=macro_recall&v=1")
                compact = page.locator(".model-leaderboard-content")
                compact.wait_for()

                def compact_models(category=None):
                    rows = compact.locator(".model-leaderboard-row")
                    if category:
                        rows = compact.locator(f'.model-leaderboard-row[data-category="{category}"]')
                    return rows.evaluate_all("nodes => nodes.map(node => node.dataset.model)")

                def compact_row(model):
                    return compact.locator(f'.model-leaderboard-row[data-model="{model}"]')

                def show(category):
                    page.locator(f'#viewFilters [data-model-filter="{category}"]').click()

                def group_by(value):
                    page.locator("#chartGroupSelect").select_option(value)

                def view_option(name):
                    return page.get_by_role("checkbox", name=name, exact=True)

                self.assertEqual(page.locator("#viewFilters button").all_inner_texts(),
                                 ["Ranked 3", "Too few tasks 3", "No score 1", "All 7"])
                self.assertEqual(compact_models(), ["partial", "complete", "reference"])
                self.assertEqual(compact_row("partial").locator(".model-column-adjusted").inner_text(), "70.00")
                self.assertEqual(compact_row("partial").locator(".model-column-observed").inner_text(), "85.00")
                self.assertEqual(compact_row("partial").locator(".model-column-coverage").inner_text(), "3/6")
                # The dot shows the adjusted score, the tick the observed mean, both on the shared axis.
                partial_track = compact_row("partial").locator(".score-track")
                self.assertEqual(partial_track.locator(".score-observed").count(), 1)
                self.assertLess(partial_track.locator(".score-dot").bounding_box()["x"],
                                partial_track.locator(".score-observed").bounding_box()["x"])
                view_option("Intervals").uncheck()
                self.assertEqual(compact.locator(".score-interval").count(), 0)
                view_option("Intervals").check()
                self.assertGreater(compact.locator(".score-interval").count(), 0)
                show("other")
                self.assertEqual(compact_models(), ["singleton", "stopped", "low-coverage"])
                show("missing")
                self.assertEqual(compact_models(), ["no-score"])
                show("ranked")
                summary = page.locator("#heroSummary")
                summary_values = summary.locator(".comparison-summary-value")
                self.assertEqual(summary_values.all_inner_texts(), ["6", "7 of 8", f"{len(fixtures) - 1} of {len(fixtures)}"])
                self.assertEqual(summary.locator(".comparison-summary-label").all_inner_texts(), ["tasks", "models", "runs"])
                self.assertEqual(page.locator("#viewTitle").inner_text(), "Models by macro recall")
                self.assertLess(page.locator("#leaderboardTabs").bounding_box()["x"], summary.bounding_box()["x"])
                self.assertTrue(page.locator(".theme-sun").is_visible())
                page.locator("#themeToggle").uncheck()
                self.assertTrue(page.locator(".theme-moon").is_visible())
                page.locator("#themeToggle").check()
                collapse = page.locator("#sidebarCollapseBtn")
                collapse.click()
                self.assertTrue(page.locator("#dashboardSidebar").is_hidden())
                self.assertEqual(collapse.get_attribute("aria-expanded"), "false")
                collapse.click()
                self.assertTrue(page.locator("#dashboardSidebar").is_visible())
                page.locator("#sourceMenu summary").click()
                self.assertTrue(page.locator("#btnOpenFolder").is_visible())
                self.assertEqual(page.locator("#sourceMenu .source-actions button").all_inner_texts(), ["Open metrics folder", "Reload"])
                page.keyboard.press("Escape")
                self.assertFalse(page.locator("#btnOpenFolder").is_visible())

                # The model scatterplot uses the same fitted scores, ranks and coverage as the leaderboard.
                page.get_by_role("button", name="Scatter", exact=True).click()
                points = page.locator(".time-series-point")
                self.assertEqual(page.locator("#scatterPointsSelect").input_value(), "model")
                self.assertEqual(points.count(), 6)
                self.assertEqual(page.locator(".time-series-point[data-category='ranked']").count(), 3)
                partial_point = page.locator(".time-series-point[data-model='partial']")
                low_coverage_point = page.locator(".time-series-point[data-model='low-coverage']")
                self.assertEqual(partial_point.get_attribute("data-rank"), "1")
                self.assertIn("Adjusted 70.00% · Observed 85.00% · 3/6 eligible tasks", partial_point.get_attribute("aria-label"))
                self.assertIn("95% prediction range", partial_point.get_attribute("aria-label"))
                self.assertIn("Unranked · Observed 93.00% · 2/6 eligible tasks", low_coverage_point.get_attribute("aria-label"))
                ranked_legend = page.locator('.scatter-legend-item[data-legend-key="model:partial"]')
                other_legend = page.locator('.scatter-legend-item[data-legend-key="model:low-coverage"]')
                axis_select = page.locator("#scatterAxisSelect")
                self.assertEqual(axis_select.input_value(), "prediction")
                self.assertNotIn("priceMode=", page.url)
                axis_select.select_option("price")
                self.assertIn("priceMode=total", page.url)
                self.assertEqual(page.locator(".scatter-legend h2").all_inner_texts(), ["Ranked models", "Too few tasks"])
                self.assertEqual(ranked_legend.locator("> span").all_inner_texts(), ["1 partial", "–", "70.00"])
                self.assertEqual(other_legend.locator("> span").all_inner_texts(), ["low-coverage", "–", "93.00"])
                self.assertIn("Observed 85.00%", ranked_legend.get_attribute("title"))
                page.evaluate("""() => {
                    state.runs.filter(run => run.model === 'partial').forEach(run => { run.estimatedCostUsd = 2; });
                    renderLeaderboard(state.filtered);
                }""")
                self.assertEqual(ranked_legend.locator(".scatter-legend-x").inner_text(), page.evaluate("formatScatterUsd(2)"))
                axis_select.select_option("prediction")
                self.assertIn("price per 1,000 predictions", page.locator(".time-series-svg").get_attribute("aria-label"))
                self.assertEqual(ranked_legend.locator(".scatter-legend-x").inner_text(), page.evaluate("formatScatterUsd(20)"))
                page.evaluate("""() => {
                    state.runs.filter(run => run.model === 'partial').forEach(run => { run.estimatedCostUsd = null; });
                    renderLeaderboard(state.filtered);
                }""")
                axis_select.select_option("price")

                def mark(point, attribute):
                    return point.locator(".time-series-mark").get_attribute(attribute)

                # Ranked models have filled markers, the others hollow ones.
                self.assertEqual(mark(partial_point, "fill"), "var(--c0)")
                self.assertEqual(mark(low_coverage_point, "fill"), "var(--bg)")
                self.assertEqual(mark(low_coverage_point, "stroke"), "var(--c0)")
                self.assertEqual(page.locator("#modelChoices .producer-swatch").count(), 1)
                view_option("Markers").uncheck()
                self.assertEqual(mark(partial_point, "fill"), "var(--accent)")
                self.assertEqual(page.locator("#modelChoices .producer-swatch").count(), 0)
                view_option("Markers").check()

                # Labels, intervals and one plot per task can be switched.
                self.assertGreater(page.locator(".time-series-point-label").count(), 0)
                view_option("Labels").uncheck()
                self.assertEqual(page.locator(".time-series-point-label").count(), 0)
                view_option("Labels").check()
                view_option("Split by task").check()
                self.assertEqual(page.locator(".scatter-plots section > h2").all_inner_texts(), TASKS)
                self.assertEqual(page.locator(".scatter-legend-item").count(), 6)
                self.assertIn("scatterSplit=1", page.url)
                view_option("Split by task").uncheck()

                # Hovering a legend entry highlights its points; selecting it keeps the highlight.
                ranked_legend.hover()
                self.assertEqual(page.locator(".time-series-point.is-highlighted").count(), 1)
                ranked_legend.click()
                page.locator("#viewTitle").hover()
                self.assertEqual(ranked_legend.get_attribute("aria-pressed"), "true")
                self.assertEqual(page.locator(".time-series-point.is-highlighted").count(), 1)
                ranked_legend.click()
                page.locator("#viewTitle").hover()
                page.evaluate("document.activeElement.blur()")
                self.assertEqual(page.locator(".time-series-point.is-highlighted").count(), 0)

                # Model points do the same and never open a run.
                partial_point.focus()
                page.keyboard.press("Enter")
                self.assertTrue(page.locator("#runModal").is_hidden())
                self.assertEqual(partial_point.get_attribute("aria-pressed"), "true")
                self.assertEqual(ranked_legend.get_attribute("aria-pressed"), "true")
                page.keyboard.press("Enter")
                self.assertEqual(partial_point.get_attribute("aria-pressed"), "false")
                page.evaluate("document.activeElement.blur()")

                def point_y(point):
                    return float(point.get_attribute("data-y"))

                # The full scale runs from 0 to 100% over 414 units below an 18-unit margin.
                page.get_by_role("button", name="Full scale", exact=True).click()
                self.assertAlmostEqual(point_y(partial_point), 18 + 414 * .30, places=4)
                self.assertAlmostEqual(point_y(low_coverage_point), 18 + 414 * .07, places=4)
                pareto_points = page.locator(".time-series-point[data-pareto='true']")
                pareto_line = page.locator(".scatter-pareto-line")
                # Unknown-price points cannot enter a numeric frontier.
                self.assertEqual(pareto_points.count(), 0)
                self.assertEqual(pareto_line.count(), 0)
                axis_select.select_option("date")
                self.assertIn("date of the latest scored run", page.locator(".time-series-svg").get_attribute("aria-label"))
                self.assertEqual(ranked_legend.locator(".scatter-legend-x").inner_text(), page.evaluate(
                    "formatScatterDate(Math.max(...state.filtered.filter(run => run.model === 'partial').map(parseRunTimestampMs)))"))
                self.assertAlmostEqual(point_y(partial_point), 18 + 414 * .30, places=4)
                self.assertEqual(pareto_points.evaluate_all("nodes => nodes.map(node => node.dataset.model)"), ["partial"])
                axis_select.select_option("speed")
                self.assertEqual(ranked_legend.locator(".scatter-legend-x").inner_text(), page.evaluate("formatNum(1.4, 2)") + " s")
                self.assertAlmostEqual(point_y(partial_point), 18 + 414 * .30, places=4)
                self.assertEqual(pareto_points.evaluate_all("nodes => nodes.map(node => node.dataset.model)"), ["complete", "partial"])
                self.assertEqual(pareto_line.count(), 1)
                vertices = pareto_line.evaluate("node => Array.from(node.points, p => [p.x, p.y])")
                self.assertEqual(len(vertices), 2)
                self.assertLess(vertices[0][0], vertices[1][0])
                self.assertAlmostEqual(vertices[0][1], 18 + 414 * .35, places=4)
                self.assertAlmostEqual(vertices[1][1], 18 + 414 * .30, places=4)
                self.assertIn("Pareto frontier", partial_point.get_attribute("aria-label"))
                # Points on the line keep their labels, whatever the setting or the room.
                point_labels = page.locator(".time-series-point-label")
                view_option("Labels").uncheck()
                self.assertEqual(sorted(point_labels.all_text_contents()), ["complete", "partial"])
                self.assertEqual(page.locator(".time-series-point-label.is-pareto").count(), 2)
                view_option("Labels").check()
                crowded = page.evaluate("""() => {
                    const point = { x: 200, y: 200, half: 40, width: 400, bottom: 400 };
                    const wall = [{ left: 0, right: 400, top: 150, bottom: 250 }];
                    const everywhere = [{ left: 0, right: 400, top: 0, bottom: 400 }];
                    return [placeScatterLabel({ ...point, occupied: wall, required: false }) ?? null,
                        placeScatterLabel({ ...point, occupied: wall, required: true }),
                        placeScatterLabel({ ...point, occupied: everywhere, required: true })];
                }""")
                self.assertIsNone(crowded[0])
                self.assertTrue(crowded[1]["bottom"] <= 150 or crowded[1]["top"] >= 250)
                self.assertIsNotNone(crowded[2])
                page.locator("#sortSelect").select_option("calibration_ece")
                self.assertEqual(pareto_points.evaluate_all("nodes => nodes.map(node => node.dataset.model)"), ["complete", "partial"])
                page.locator("#sortSelect").select_option("macro_recall")

                # Dragging zooms in, and a double click or the button resets.
                plot = page.locator(".time-series-selection-overlay")
                plot.scroll_into_view_if_needed()
                box = plot.bounding_box()
                page.mouse.move(box["x"] + .4 * box["width"], box["y"] + .05 * box["height"])
                page.mouse.down()
                page.mouse.move(box["x"] + box["width"] - 1, box["y"] + .32 * box["height"], steps=4)
                self.assertEqual(page.locator(".time-series-selection-box").get_attribute("visibility"), "visible")
                page.mouse.up()
                reset_zoom = page.get_by_role("button", name="Reset zoom", exact=True)
                self.assertTrue(reset_zoom.is_visible())
                self.assertLess(points.count(), 6)
                reset_zoom.click()
                self.assertEqual(points.count(), 6)
                self.assertEqual(reset_zoom.count(), 0)

                # Equal coordinates, zero cost, dominated ties and unknown x values.
                frontier_models = page.evaluate("""() => {
                    const entries = [
                        ['late', 4, 90, 1], ['tie', 2, 80, 2], ['zero', 0, 60, 3],
                        ['same-cost-worse', 0, 50, 4], ['equal-score-later', 1, 60, 3],
                        ['equivalent', 2, 80, 2], ['unranked', 0, 100, null], ['unknown', null, 100, 1]
                    ].map(([model, xValue, metricValue, rank]) => ({ model, xValue, metricValue, modelResult: { rank } }));
                    return getRankedScatterParetoFrontier(entries, 'accuracy').map(entry => entry.model);
                }""")
                self.assertEqual(frontier_models, ["zero", "tie", "equivalent", "late"])
                view_option("Task-adjusted").uncheck()
                self.assertAlmostEqual(point_y(partial_point), 18 + 414 * .15, places=4)
                self.assertEqual(page.locator(".time-series-point[data-category]").count(), 0)
                self.assertEqual(pareto_line.count(), 0)
                view_option("Task-adjusted").check()
                page.locator("#scatterPointsSelect").select_option("none")
                self.assertEqual(points.count(), len(records))
                self.assertEqual(pareto_line.count(), 0)
                self.assertIn("scatterGroup=none", page.url)
                page.locator("#scatterPointsSelect").select_option("task")
                self.assertEqual(points.count(), len(TASKS))
                points.first.press("Enter")
                self.assertTrue(page.locator("#runModal").is_hidden())
                points.first.press("Enter")
                page.locator("#scatterPointsSelect").select_option("none")
                points.first.press("Enter")
                self.assertTrue(page.locator("#runModal").is_visible())
                page.locator("#runModalClose").click()
                page.locator("#scatterPointsSelect").select_option("model")
                axis_select.select_option("price")
                page.get_by_role("button", name="Fit to points", exact=True).click()
                page.get_by_role("button", name="Leaderboard", exact=True).click()

                # Sorting keeps the actual ranks.
                compact.locator('[data-model-sort="coverage"]').click()
                self.assertEqual(compact_models(), ["complete", "reference", "partial"])
                self.assertEqual(compact_row("partial").get_attribute("data-rank"), "1")
                self.assertIn("modelSort=coverage", page.url)
                show("other")
                self.assertEqual(compact_models(), ["low-coverage", "singleton", "stopped"])
                show("ranked")
                compact.locator('[data-model-sort="observed"]').click()
                self.assertEqual(compact_models(), ["partial", "complete", "reference"])
                self.assertEqual(compact.locator("th.model-column-observed").get_attribute("aria-sort"), "descending")
                self.assertIn("modelSort=observed", page.url)
                compact.locator('[data-model-sort="rank"]').click()
                self.assertNotIn("modelSort=", page.url)

                # A model row opens its tasks on the same axis, with estimates marked.
                partial_toggle = compact_row("partial").locator(".model-result-toggle")
                partial_toggle.click()
                detail = page.locator("#" + partial_toggle.get_attribute("aria-controls"))
                task_rows = detail.locator(".model-detail-task")
                self.assertIn("95% prediction range", compact_row("partial").get_attribute("title"))
                self.assertIn("tasks with scores", partial_toggle.get_attribute("title"))
                self.assertEqual(task_rows.count(), 6)
                self.assertEqual(detail.locator(".model-detail-run").count(), 3)
                self.assertEqual(task_rows.first.locator(".model-column-observed").inner_text(), "95.00")
                self.assertEqual(task_rows.first.locator(".score-interval").count(), 1)
                self.assertEqual(task_rows.first.locator(".model-score-annotation").count(), 0)
                # Task A: 100 (singleton, complete), 98 (low-coverage), 95 (partial).
                task_ranks = task_rows.locator(".model-column-rank")
                self.assertEqual(task_ranks.all_inner_texts()[3:], ["", "", ""])
                self.assertEqual(task_ranks.first.inner_text(), "4")
                self.assertEqual(task_ranks.first.get_attribute("title"), "Task rank 4 of 6 runs for A")
                estimates = detail.locator(".model-detail-task.is-estimated")
                self.assertEqual(estimates.count(), 3)
                self.assertEqual(estimates.first.locator(".model-column-adjusted").inner_text(), "65.00")
                self.assertEqual(estimates.first.locator(".model-column-observed").inner_text(), "estimate")
                self.assertEqual(estimates.locator(".score-interval").count(), 0)
                self.assertIn("regression", estimates.first.inner_html())
                self.assertGreater(task_rows.first.locator(".score-name-text").bounding_box()["x"],
                                   partial_toggle.bounding_box()["x"])
                # A click anywhere on a task or run row shows its details beside the table.
                self.assertEqual(detail.get_by_text("Details", exact=True).count(), 0)
                run_rows = detail.locator(".clickable-row")
                run_rows.first.locator(".model-column-track").click()
                self.assertTrue(page.locator("#runDock #runModal").is_visible())
                self.assertEqual(compact.locator(".selected-row").count(), 1)
                self.assertEqual(page.locator("#runModalTitle").inner_text(), "Run details")
                first_file = page.locator("#runModalMeta").inner_text()
                run_rows.nth(1).locator(".model-detail-run").press("Enter")
                self.assertNotEqual(page.locator("#runModalMeta").inner_text(), first_file)
                self.assertIn("selected-row", run_rows.nth(1).get_attribute("class"))
                self.assertEqual(compact.locator(".selected-row").count(), 1)
                page.locator("#runModalClose").click()
                page.get_by_role("button", name="Collapse all", exact=True).click()
                self.assertTrue(detail.is_hidden())
                complete_toggle = compact_row("complete").locator(".model-result-toggle")
                complete_toggle.click()
                complete_detail = page.locator("#" + complete_toggle.get_attribute("aria-controls"))
                eligible_mean = complete_detail.locator(".model-score-annotation").filter(has_text="Eligible mean")
                self.assertEqual(eligible_mean.inner_text(), "Eligible mean 90.00")
                self.assertIn("partial or stopped", eligible_mean.get_attribute("title"))
                # Repeated runs show the best rank, and the partial run has none.
                first_task = complete_detail.locator(".model-detail-task").first
                self.assertEqual(first_task.locator(".model-column-rank").inner_text(), "1")
                self.assertEqual(first_task.locator(".model-column-rank").get_attribute("title"), "Best task rank 1 of 6 runs for A")
                first_task.locator(".model-result-toggle").click()
                self.assertEqual(sorted(complete_detail.locator(".score-level-2 .model-column-rank").all_inner_texts()), ["", "1", "5"])
                first_task.locator(".model-result-toggle").click()
                complete_toggle.click()
                show("missing")
                missing_toggle = compact_row("no-score").locator(".model-result-toggle")
                missing_toggle.click()
                missing_detail = page.locator("#" + missing_toggle.get_attribute("aria-controls"))
                self.assertEqual(missing_detail.locator(".model-detail-run").count(), 1)
                missing_toggle.click()
                show("ranked")

                page.locator("#modelGroupAll").click()
                page.locator("#modelChoices input[value='partial']").check()
                self.assertEqual(compact_models(), ["partial"])
                self.assertEqual(compact_row("partial").locator(".model-column-adjusted").inner_text(), "70.00")
                self.assertEqual(compact_row("partial").locator(".model-column-coverage").inner_text(), "3/6")
                # Selecting a model does not change its task ranks.
                compact_row("partial").locator(".model-result-toggle").click()
                self.assertEqual(compact.locator(".model-detail-task .model-column-rank").first.inner_text(), "4")
                compact_row("partial").locator(".model-result-toggle").click()
                self.assertEqual(summary_values.all_inner_texts(), ["3 of 6", "1 of 8", f"3 of {len(fixtures)}"])
                page.get_by_role("button", name="Scatter", exact=True).click()
                self.assertEqual(points.count(), 1)
                self.assertIn("Adjusted 70.00% · Observed 85.00% · 3/6 eligible tasks", partial_point.get_attribute("aria-label"))
                page.get_by_role("button", name="Leaderboard", exact=True).click()
                page.locator("#clearModelSelection").click()
                page.locator("#taskChoices input[value='A']").check()
                self.assertEqual(len(compact_models()), 5)
                self.assertEqual(compact_row("singleton").locator(".model-column-coverage").inner_text(), "1/1")
                page.locator("#clearTaskSelection").click()
                page.locator("#sortSelect").select_option("calibration_ece")
                self.assertEqual(compact_models()[0], "partial")
                self.assertEqual(compact.locator('[data-model-sort="rank"]').inner_text(), "Adjusted ↑")
                self.assertIn("Lower is better", page.locator(".leaderboard-caption").inner_text())
                page.locator("#sortSelect").select_option("macro_recall")

                page.set_viewport_size({"width": 390, "height": 844})
                self.assertLessEqual(page.evaluate("document.documentElement.scrollWidth"), 390)
                mobile_filters = page.locator("#mobileSidebarToggle")
                self.assertTrue(mobile_filters.is_visible())
                self.assertTrue(collapse.is_hidden())
                mobile_filters.click()
                self.assertEqual(mobile_filters.get_attribute("aria-expanded"), "true")
                page.locator("#sidebarCloseBtn").click()
                self.assertEqual(mobile_filters.get_attribute("aria-expanded"), "false")
                self.assertEqual(page.locator("#dashboardSidebar").get_attribute("aria-hidden"), "true")
                page.get_by_role("button", name="Scatter", exact=True).click()
                self.assertEqual(page.locator(".time-series-svg").evaluate("node => node.viewBox.baseVal.width"), 352)
                self.assertEqual(page.locator(".time-series-point[data-category='ranked']").count(), 3)
                page.get_by_role("button", name="Leaderboard", exact=True).click()
                show("other")
                self.assertEqual(compact_models(), ["singleton", "stopped", "low-coverage"])
                show("all")
                compact.locator('[data-model-sort="observed"]').click()
                self.assertEqual(compact_models()[0], "singleton")
                self.assertEqual(compact_row("partial").get_attribute("data-rank"), "1")
                self.assertIsNone(compact_row("singleton").get_attribute("data-rank"))
                page.set_viewport_size({"width": 1440, "height": 960})

                show("other")
                self.assertIn("modelFilter=other", page.url)
                self.assertIn("modelSort=observed", page.url)
                compact_share = page.url
                page.evaluate("localStorage.clear()")
                page.goto(compact_share)
                compact.wait_for()
                self.assertEqual(compact_models(), ["singleton", "stopped", "low-coverage"])
                show("all")
                compact.locator('[data-model-sort="rank"]').click()
                view_option("Task-adjusted").uncheck()
                self.assertEqual(compact_models()[0], "singleton")
                self.assertEqual(compact.locator("th.model-column-adjusted").count(), 0)
                view_option("Task-adjusted").check()

                # Tasks and single runs use the same table; the best run per task is a view of its own.
                group_by("task")
                self.assertEqual(compact.locator(".score-level-0").count(), len(TASKS))
                group_by("none")
                self.assertEqual(compact.locator(".score-level-0").count(), len(records))
                self.assertEqual(compact.locator("th.model-column-coverage").inner_text(), "Task rank")
                partial_run = compact.locator(".score-level-0").filter(has=page.locator(".model-detail-run", has_text=re.compile("^partial$"))).first
                self.assertEqual(partial_run.locator(".model-column-coverage").inner_text(), "4")
                self.assertEqual(compact.get_by_text("TOP", exact=True).count(), 0)
                # Run details stay in view when a run further down the page is opened.
                page.set_viewport_size({"width": 1440, "height": 400})
                last_run = compact.locator(".clickable-row").last
                last_run.scroll_into_view_if_needed()
                last_run.locator(".model-column-track").click()
                self.assertGreater(page.evaluate("scrollY"), 100)
                card = page.locator("#runDock .modal-card").bounding_box()
                self.assertGreaterEqual(card["y"], 0)
                self.assertLess(card["y"], 200)
                page.locator("#runModalClose").click()
                page.set_viewport_size({"width": 1440, "height": 960})
                view_option("Best run per task").check()
                self.assertEqual(compact.locator(".score-level-0").count(), len(TASKS))
                view_option("Best run per task").uncheck()
                group_by("model")

                # The detailed chart retains its original ranking and drill-down behavior.
                view_option("Detailed chart").check()
                self.assertIn("modelLayout=chart", page.url)
                models = page.locator(".leaderboard-panel > .bar-row, .leaderboard-panel > .leaderboard-group > summary > .bar-row")
                models.first.wait_for()

                def group(name):
                    return page.locator(f'.leaderboard-panel > .leaderboard-group[data-group-key="model:{name}"]')

                def summary(name):
                    return page.locator(f'.leaderboard-panel > .leaderboard-group[data-group-key="model:{name}"] > summary > .bar-row, '
                                        f'.leaderboard-panel > .bar-row:has(> .bar-label[title="{name}"])')

                def ordering():
                    return models.evaluate_all("nodes => nodes.map(node => (node.querySelector('.bar-label-text') || node.querySelector('.bar-label')).textContent)")

                def observed_rows():
                    return models.evaluate_all("""nodes => Object.fromEntries(nodes.map(node => {
                        const value = node.querySelector('.bar-value').cloneNode(true);
                        value.querySelector('.task-adjusted-score')?.remove();
                        const runs = node.closest('.leaderboard-group')?.querySelectorAll('.leaderboard-group-runs > .bar-row') || [];
                        const label = (node.querySelector('.bar-label-text') || node.querySelector('.bar-label')).textContent;
                        return [label, {label: node.querySelector('.bar-label').title,
                          track: node.querySelector('.bar-track').innerHTML,
                          value: value.textContent,
                          runs: [...runs].map(run => run.outerHTML.replace(' selected-row', ''))}];
                    }))""")

                all_runs = page.locator(".leaderboard-panel .bar-row.chart-clickable")
                self.assertEqual(ordering(), ["partial", "complete", "reference", "low-coverage", "singleton", "stopped"])
                self.assertEqual(all_runs.count(), len(records))
                self.assertIn("3 ranked · 3 unranked", page.locator(".task-adjusted-heading").inner_text())
                self.assertIn("#1 · Adjusted 70.00%", summary("partial").locator(".task-adjusted-score").inner_text())
                self.assertIn("#2 · Adjusted 65.00%", summary("complete").locator(".task-adjusted-score").inner_text())
                divider = page.locator(".task-adjusted-rank-divider")
                self.assertEqual(divider.count(), 1)
                self.assertEqual(divider.evaluate("node => node.nextElementSibling.dataset.groupKey"), "model:low-coverage")
                self.assertIn("A + B + C", summary("partial").locator(".bar-track-label-text").inner_text())
                self.assertEqual(summary("partial").locator(".bar-fill").evaluate("node => parseFloat(node.style.width)"), 85)
                self.assertIn("Adjusted 70.00% · 3/6 eligible", summary("partial").inner_text())
                self.assertEqual(summary("partial").locator(".bar-distribution").count(), 1)
                self.assertEqual(summary("partial").locator(".bar-ci-range").count(), 1)
                self.assertIn("Adjusted 65.00% · 6/6 eligible", summary("complete").inner_text())
                self.assertIn("Adjusted 73.00% · 2/6 eligible · unranked", summary("low-coverage").inner_text())
                self.assertIn("100.00%", summary("singleton").inner_text())
                self.assertIn("0/6 eligible · unranked", summary("stopped").inner_text())
                original_bars = observed_rows()
                summary("partial").click()
                self.assertEqual(group("partial").locator(".leaderboard-group-runs > .chart-clickable:visible").count(), 3)
                self.assertIn("95% prediction range", group("partial").locator(".leaderboard-group-runs").inner_text())
                group("partial").locator(".leaderboard-group-runs > .chart-clickable").first.click()
                self.assertTrue(page.locator("#runModal").is_visible())
                page.locator("#runModalClose").click()
                summary("complete").click()
                self.assertEqual(group("complete").locator(".leaderboard-group-runs > .chart-clickable:visible").count(), 8)
                summary("complete").click()
                summary("singleton").click()
                self.assertTrue(page.locator("#runModal").is_visible())
                page.locator("#runModalClose").click()

                partial_range = summary("partial").locator(".task-adjusted-score").get_attribute("title")
                page.locator("#modelChoices input[value='partial']").check()
                self.assertEqual(models.count(), 1)
                self.assertIn("Adjusted 70.00% · 3/6 eligible", summary("partial").inner_text())
                self.assertEqual(summary("partial").locator(".task-adjusted-score").get_attribute("title"), partial_range)
                page.locator("#clearModelSelection").click()

                page.locator("#sortSelect").select_option("calibration_ece")
                self.assertEqual(ordering()[0], "partial")
                self.assertIn("lower-is-better", page.locator(".leaderboard-panel").inner_text())
                page.locator("#sortSelect").select_option("macro_recall")
                page.locator("#taskChoices input[value='A']").check()
                self.assertIn("5 ranked · 0 unranked", page.locator(".task-adjusted-heading").inner_text())
                self.assertIn("1/1 eligible", summary("singleton").inner_text())
                page.locator("#clearTaskSelection").click()

                view_option("Task-adjusted").uncheck()
                self.assertEqual(page.locator(".task-adjusted-score").count(), 0)
                self.assertEqual(divider.count(), 0)
                self.assertEqual(ordering()[0], "singleton")
                self.assertEqual(observed_rows(), original_bars)
                self.assertEqual(all_runs.count(), len(records))
                self.assertIn("taskAdjusted=0", page.url)
                shared = page.url
                page.evaluate("localStorage.clear()")
                page.goto(shared)
                view_option("Task-adjusted").wait_for()
                view_option("Task-adjusted").check()
                models.first.wait_for()
                self.assertEqual(ordering()[0], "partial")
                group_by("task")
                self.assertEqual(page.locator(".task-adjusted-score").count(), 0)
                self.assertEqual(all_runs.count(), len(records))
                self.assertEqual(page.locator(".task-adjusted-toggle").count(), 0)
                group_by("none")
                self.assertEqual(models.count(), len(records))
                group_by("model")
                view_option("Best run per task").check()
                self.assertEqual(page.locator(".task-adjusted-toggle").count(), 0)
                view_option("Best run per task").uncheck()
                self.assertEqual(ordering()[0], "partial")

                page.set_viewport_size({"width": 390, "height": 844})
                self.assertLessEqual(page.evaluate("document.documentElement.scrollWidth"), 390)
                self.assertTrue(page.locator(".task-adjusted-toggle").is_visible())

                # The consolidated Run table includes inspection-only runs and configurable columns.
                page.set_viewport_size({"width": 1440, "height": 960})
                page.locator('#leaderboardTabs [data-tab="table"]').click()
                table = page.locator(".leaderboard-metrics-table")
                self.assertTrue(page.locator("#sortSelect").is_hidden())
                self.assertEqual(page.locator("#tokenChart, #runsTableBody").count(), 0)
                self.assertEqual(table.locator("tbody tr").count(), len(fixtures))
                page.locator("#runTableColumns summary").click()
                page.locator('#runTableColumns input[value="accuracy"]').uncheck()
                page.locator('#runTableColumns input[value="requests"]').check()
                page.locator('#runTableColumns input[value="tags"]').check()
                page.locator('#runTableColumns input[value="file"]').check()
                self.assertEqual(table.locator('th[data-column-key="accuracy"]').count(), 0)
                self.assertEqual(table.locator('th[data-column-key="requests"]').count(), 1)
                self.assertEqual(table.locator('th[data-column-key="file"]').count(), 1)
                page.keyboard.press("Escape")
                page.get_by_role("button", name="Sort by Requests", exact=True).click()
                first_run = table.locator("tbody tr").first
                self.assertIn(temperature_run, first_run.get_attribute("data-run-path"))
                self.assertIn("tableColumns=", page.url)
                shared_table = page.url
                page.evaluate("localStorage.clear()")
                page.goto(shared_table)
                table.wait_for()
                self.assertEqual(table.locator('th[data-column-key="accuracy"]').count(), 0)
                self.assertEqual(table.locator('th[data-column-key="requests"]').count(), 1)
                self.assertIn(temperature_run, first_run.get_attribute("data-run-path"))
                first_run.press("Enter")
                # With enough room the details stand beside the table.
                self.assertTrue(page.locator("#runDock #runModal").is_visible())
                profile = page.locator("#runModalContent .run-token-profile")
                self.assertTrue(profile.is_visible())
                self.assertIn("15", profile.locator(".run-token-profile-meta").inner_text())
                self.assertIn("7 avg", profile.locator('.token-legend-item[data-token-segment="uncached"]').inner_text())
                self.assertIn("3 avg", profile.locator('.token-legend-item[data-token-segment="output"]').inner_text())
                self.assertAlmostEqual(profile.locator(".token-segment").evaluate_all("nodes => nodes.reduce((sum,node) => sum + parseFloat(node.style.width), 0)"), 100, places=2)
                self.assertEqual(profile.evaluate("node => node.nextElementSibling.querySelector('summary > span').textContent"), "Evaluation")
                self.assertNotIn("Tags", page.locator(".run-detail-overview .label").all_inner_texts())
                self.assertIn("token-test", page.locator("#runModalContent > details").first.inner_text())
                page.locator("#runModalClose").click()
                page.set_viewport_size({"width": 390, "height": 844})
                self.assertLessEqual(page.evaluate("document.documentElement.scrollWidth"), 390)
                self.assertEqual(table.evaluate("node => getComputedStyle(node.parentElement).overflowY"), "auto")
                page.locator("#runTableColumns summary").click()
                self.assertLessEqual(page.evaluate("document.documentElement.scrollWidth"), 390)
                page.get_by_role("button", name="Reset columns", exact=True).click()
                self.assertEqual(table.locator('th[data-column-key="accuracy"]').count(), 1)
                self.assertEqual(table.locator('th[data-column-key="file"]').count(), 0)

                page.set_viewport_size({"width": 1440, "height": 960})
                page.keyboard.press("Escape")
                page.get_by_role("button", name="Radar", exact=True).click()
                radar_group = page.get_by_role("group", name="Radar grouping", exact=True)
                task_axis = radar_group.get_by_role("button", name="Task", exact=True)
                tag_axis = radar_group.get_by_role("button", name="Tag", exact=True)
                self.assertEqual(task_axis.get_attribute("aria-pressed"), "true")
                # The legend is sorted by name and each entry highlights its own shape.
                legend_rows = page.locator(".radar-legend-row")
                legend_names = [text.split(" | ")[0] for text in legend_rows.all_inner_texts()]
                self.assertGreater(len(legend_names), 2)
                self.assertEqual(legend_names, sorted(legend_names))
                for index, name in enumerate(legend_names):
                    legend_rows.nth(index).hover()
                    self.assertIn(f"Model: {name}\n", page.locator(".radar-series-active title").text_content())
                tag_axis.click()
                self.assertIn("radarAxis=tag", page.url)
                page.get_by_role("button", name="Agreement", exact=True).click()
                agreement_mode = page.get_by_role("group", name="Agreement mode", exact=True)
                cross_model = agreement_mode.get_by_role("button", name="Cross-Model", exact=True)
                same_model = agreement_mode.get_by_role("button", name="Same model", exact=True)
                self.assertEqual(cross_model.get_attribute("aria-pressed"), "true")
                same_model.click()
                self.assertIn("agreement=same_model", page.url)
                self.assertIn("v=5", page.url)
                page.reload()
                self.assertEqual(same_model.get_attribute("aria-pressed"), "true")
                page.get_by_role("button", name="Radar", exact=True).click()
                self.assertEqual(tag_axis.get_attribute("aria-pressed"), "true")

                # Migrate automatically saved legacy defaults while keeping older view links reproducible.
                base_url = f"http://127.0.0.1:{server.server_port}/web/"
                page.evaluate("""localStorage.setItem('dhAIBench.metricsDashboard.state.v1', JSON.stringify({
                    radarAxis: 'tag', agreementViewMode: 'same_model', leaderboardTab: 'radar'
                }))""")
                page.goto(base_url)
                page.reload()
                self.assertEqual(task_axis.get_attribute("aria-pressed"), "true")
                page.get_by_role("button", name="Agreement", exact=True).click()
                self.assertEqual(cross_model.get_attribute("aria-pressed"), "true")
                page.goto(base_url + "#tab=radar&v=1")
                page.reload()
                self.assertEqual(tag_axis.get_attribute("aria-pressed"), "true")
                page.goto(base_url + "#tab=agreement&v=1")
                page.reload()
                self.assertEqual(same_model.get_attribute("aria-pressed"), "true")
                page.goto(base_url + "#tab=scatter&v=2")
                page.reload()
                self.assertEqual(page.locator("#scatterPointsSelect").input_value(), "none")
                self.assertEqual(page.locator("#scatterAxisSelect").input_value(), "price")
                page.evaluate("""localStorage.setItem('dhAIBench.metricsDashboard.state.v1', JSON.stringify({
                    viewSettingsVersion: 2, leaderboardTab: 'scatter', leaderboardScatterGroupBy: 'none',
                    priceScatterCostMode: 'total'
                }))""")
                page.goto(base_url)
                page.reload()
                self.assertEqual(page.locator("#scatterPointsSelect").input_value(), "model")
                self.assertEqual(page.locator("#scatterAxisSelect").input_value(), "prediction")
                self.assertEqual(errors, [])
                browser.close()
        finally:
            server.shutdown()
            server.server_close()

    def test_agreement_tables_and_overall_similarity(self):
        fixtures = {}

        def run(task, model):
            name = f"agreement-fixture{len(fixtures)}__fixture__{model}__2026-12-01-00-00__metrics.json"
            fixtures[name] = {"model_details": {"provider": "fixture", "model_requested": model},
                              "run_config": {"task_name": task}, "accuracy": .8}
            return {"provider": "fixture", "model": model, "run_stem": name.removesuffix("__metrics.json"),
                    "metrics_file": name, "accuracy": .8, "timestamp": "2026-12-01T00:00:00Z"}

        def group(group_id, task, reps, alpha, distances):
            summary = {"group_id": group_id, "task_name_display": task, "task_fingerprint": group_id,
                       "normalized_tag_key": "v1", "tags_display": "v1", "model_count": len(reps),
                       "alpha_nominal": alpha, "pairable_item_count": 10, "representatives": reps,
                       "representative_run_stems": [rep["run_stem"] for rep in reps]}
            cluster = {**summary, "cluster_scope": "cross_model", "pairwise": [
                {"a": a, "b": b, "distance": distance, "overlap_count": 10}
                for a, b, distance in distances], "linkage": []}
            return summary, cluster

        za, zb, za_repeat = run("Zulu", "a"), run("Zulu", "b"), run("Zulu", "a")
        aa, ab, ac = run("Alpha", "a"), run("Alpha", "b"), run("Alpha", "c")
        aa2, ac2 = run("Alpha", "a"), run("Alpha", "c")
        bb, bc = run("Beta", "b"), run("Beta", "c")
        run("Gamma", "isolated")
        zulu = group("zulu", "Zulu", [za, zb], .3, [(0, 1, .1)])
        alpha = group("alpha", "Alpha", [aa, ab, ac], .8, [(0, 1, .4), (0, 2, .2), (1, 2, .6)])
        alpha2 = group("alpha2", "Alpha", [aa2, ac2], .6, [(0, 1, .6)])
        beta = group("beta", "Beta", [bb, bc], .5, [(0, 1, .2)])
        groups = [zulu, alpha, alpha2, beta]
        all_zulu = group("all-zulu", "Zulu", [za, zb, za_repeat], .3, [(0, 1, .1), (2, 1, .3)])[1]
        summaries = {"repeat_groups": [], "cross_model": {"latest": [g[0] for g in groups]}}
        clusters = {"repeat_groups": [], "cross_model": {"latest": [g[1] for g in groups]},
                    "all_runs": [all_zulu, alpha[1], alpha2[1], beta[1]]}
        server = ThreadingHTTPServer(("127.0.0.1", 0), partial(QuietHandler, directory=str(ROOT)))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            with sync_playwright() as p:
                launch_options = {"headless": True}
                if os.environ.get("DHAIBENCH_BROWSER_CHANNEL"):
                    launch_options["channel"] = os.environ["DHAIBENCH_BROWSER_CHANNEL"]
                browser = p.chromium.launch(**launch_options)
                page = browser.new_page(viewport={"width": 1440, "height": 960})
                errors = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                page.route("**/metrics-manifest.json", lambda route: route.fulfill(json={
                    "metrics_files": ["../data/metrics/" + name for name in fixtures]}))
                page.route("**/data/metrics/", lambda route: route.fulfill(
                    body="".join(f'<a href="{name}">{name}</a>' for name in fixtures), content_type="text/html"))
                page.route("**/agreement-fixture*__metrics.json", lambda route: route.fulfill(
                    json=fixtures[route.request.url.rsplit("/", 1)[-1]]))
                page.route("**/agreement_summary.json", lambda route: route.fulfill(json=summaries))
                page.route("**/agreement_clusters.json", lambda route: route.fulfill(json=clusters))
                page.goto(f"http://127.0.0.1:{server.server_port}/web/#tab=agreement&v=3")
                table = page.locator(".agreement-table")
                table.wait_for()

                def task_names():
                    return table.locator('td[data-label="Task"] .agreement-cell-primary').all_inner_texts()

                self.assertEqual(task_names(), ["Alpha", "Alpha", "Beta", "Zulu"])
                self.assertEqual(table.locator(".agreement-tree-preview").count(), 4)
                self.assertEqual(page.locator(".agreement-clusters-section").count(), 0)
                self.assertEqual(table.locator(".agreement-models-cell .agreement-cell-primary").first.inner_text(), "a, b, c")
                table.locator('[data-sort-key="count"]').click()
                self.assertEqual(table.locator('td[data-label="Models"]').all_inner_texts(), ["3", "2", "2", "2"])
                table.locator('[data-sort-key="alpha"]').click()
                self.assertEqual(task_names(), ["Alpha", "Alpha", "Beta", "Zulu"])
                table.locator('[data-sort-key="alpha"]').click()
                self.assertEqual(task_names(), ["Zulu", "Beta", "Alpha", "Alpha"])
                table.locator(".agreement-tree-preview").first.click()
                self.assertEqual(page.locator("#clusterModalTitle").inner_text(), "Zulu")
                page.locator("#clusterModalClose").click()

                overall = page.evaluate("buildOverallAgreementClusterEntry(state.filtered)")
                self.assertEqual(overall["policy"], "all_runs")
                pairs = {(overall["visibleRepresentatives"][p["a"]]["model"], overall["visibleRepresentatives"][p["b"]]["model"]): p
                         for p in overall["visiblePairwise"]}
                self.assertAlmostEqual(pairs[("a", "b")]["distance"], .3)
                self.assertEqual(pairs[("a", "b")]["runPairCount"], 3)
                self.assertAlmostEqual(pairs[("a", "c")]["distance"], .4)
                self.assertEqual(pairs[("a", "c")]["taskCount"], 1)
                self.assertAlmostEqual(pairs[("b", "c")]["distance"], .4)
                page.get_by_role("button", name="Overall model tree", exact=True).click()
                self.assertEqual(page.locator("#clusterModalTitle").inner_text(), "Overall model similarity")
                self.assertEqual(page.locator("#clusterModalContent .agreement-cluster-svg").count(), 1)
                self.assertIn("isolated", page.locator("#clusterModalContent").inner_text())
                page.locator("#clusterModalClose").click()

                page.locator("#modelGroupAll").click()
                page.locator("#modelChoices input[value='a']").check()
                page.locator("#modelChoices input[value='b']").check()
                self.assertEqual(task_names(), ["Zulu", "Alpha"])
                self.assertEqual(table.locator(".agreement-tree-preview").count(), 2)
                self.assertEqual(table.locator('td[data-label="Cross-Model α"]').last.inner_text(), "N/A")
                page.set_viewport_size({"width": 390, "height": 844})
                page.locator("#agreementSortSelect").select_option("task:asc")
                self.assertEqual(task_names(), ["Alpha", "Zulu"])
                self.assertTrue(table.locator(".agreement-tree-preview").first.is_hidden())
                self.assertLessEqual(page.evaluate("document.documentElement.scrollWidth"), 390)
                self.assertEqual(errors, [])
                browser.close()
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
