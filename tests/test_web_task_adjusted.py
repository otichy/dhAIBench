"""Exercise task-adjusted scores and the default dashboard view."""
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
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

                def open_view_options():
                    options = page.locator(".chart-view-options")
                    if not options.evaluate("node => node.open"):
                        options.locator("summary").click()

                self.assertEqual(compact.get_attribute("data-layout"), "split")
                self.assertEqual(compact_models("ranked"), ["partial", "complete", "reference"])
                self.assertEqual(compact_models("other"), ["singleton", "stopped", "low-coverage"])
                self.assertEqual(compact_models("missing"), ["no-score"])
                self.assertEqual(compact_row("partial").locator(".model-column-adjusted").inner_text(), "70%")
                self.assertEqual(compact_row("partial").locator(".model-column-observed").inner_text(), "85%")
                self.assertIn("3/6", compact_row("partial").locator(".model-column-coverage").inner_text())
                # The background uses adjusted scores for ranked models and measured means for others.
                for model, width in [("partial", 70), ("low-coverage", 93), ("singleton", 100)]:
                    model_row = compact_row(model)
                    self.assertAlmostEqual(model_row.evaluate("node => parseFloat(node.style.getPropertyValue('--model-bar-width'))"), width)
                    self.assertIn("linear-gradient", model_row.evaluate("node => getComputedStyle(node).backgroundImage"))
                self.assertEqual(compact_row("no-score").evaluate("node => node.style.getPropertyValue('--model-bar-width')"), "")
                summary = page.locator("#heroSummary")
                summary_values = summary.locator(".comparison-summary-value")
                self.assertEqual(summary_values.all_inner_texts(), ["6/6", "7/8", f"{len(fixtures) - 1}/{len(fixtures)}"])
                self.assertEqual(summary.locator(".comparison-summary-label").all_inner_texts(), ["Tasks", "Models", "Runs"])
                self.assertEqual(page.locator(".hero h1").inner_text(), "Benchmarking")
                self.assertTrue(page.locator(".leaderboard-heading #heroSummary").is_visible())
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
                self.assertEqual(page.locator("#sourceMenu .source-action").all_inner_texts(), ["Open metrics folder", "Reload"])
                page.keyboard.press("Escape")
                self.assertFalse(page.locator("#btnOpenFolder").is_visible())

                # The model scatterplot uses the same fitted scores, ranks and coverage as the leaderboard.
                page.get_by_role("button", name="Scatter plot", exact=True).click()
                points = page.locator(".time-series-point")
                self.assertEqual(page.get_by_role("button", name="Model", exact=True).get_attribute("aria-pressed"), "true")
                self.assertEqual(points.count(), 6)
                self.assertEqual(page.locator(".time-series-point[data-category='ranked']").count(), 3)
                partial_point = page.locator(".time-series-point[data-model='partial']")
                low_coverage_point = page.locator(".time-series-point[data-model='low-coverage']")
                self.assertEqual(partial_point.get_attribute("data-rank"), "1")
                self.assertIn("Adjusted 70% · Observed 85% · 3/6 eligible tasks", partial_point.get_attribute("aria-label"))
                self.assertIn("95% prediction range", partial_point.get_attribute("aria-label"))
                self.assertIn("Unranked · Observed 93% · 2/6 eligible tasks", low_coverage_point.get_attribute("aria-label"))
                ranked_legend = page.locator(".time-series-legend-table tbody tr").filter(has_text="#1 partial")
                legend_axis_header = page.locator(".time-series-legend-table").first.locator("th").nth(1)
                self.assertEqual(legend_axis_header.inner_text(), "Total price")
                self.assertEqual(ranked_legend.locator("td").all_inner_texts(), ["#1 partial", "N/A", "85%", "70%"])
                other_legend = page.locator(".time-series-legend-table tbody tr").filter(has_text="low-coverage")
                self.assertEqual(other_legend.locator("td").all_inner_texts(), ["low-coverage", "N/A", "93%", "73%"])
                page.evaluate("""() => {
                    state.runs.filter(run => run.model === 'partial').forEach(run => { run.estimatedCostUsd = 2; });
                    renderLeaderboard(state.filtered);
                }""")
                self.assertEqual(ranked_legend.locator("td").nth(1).inner_text(), "$2")
                page.get_by_role("button", name="Avg Price", exact=True).click()
                self.assertEqual(legend_axis_header.inner_text(), "Avg $/pred.")
                self.assertEqual(ranked_legend.locator("td").nth(1).inner_text(), page.evaluate("'$' + (0.02).toLocaleString()"))
                page.evaluate("""() => {
                    state.runs.filter(run => run.model === 'partial').forEach(run => { run.estimatedCostUsd = null; });
                    renderLeaderboard(state.filtered);
                }""")
                page.get_by_role("button", name="Total", exact=True).click()
                self.assertEqual(partial_point.locator(":scope > :first-child").get_attribute("fill"),
                                 partial_point.locator(":scope > :first-child").get_attribute("stroke"))
                self.assertIsNotNone(low_coverage_point.locator(":scope > :first-child").get_attribute("stroke-dasharray"))

                def point_y(point):
                    return point.evaluate("""node => {
                        const mark = node.firstElementChild;
                        if (mark.tagName === 'polygon') {
                            const points = Array.from(mark.points);
                            return points.reduce((sum, p) => sum + p.y, 0) / points.length;
                        }
                        if (mark.hasAttribute('cy')) return Number(mark.getAttribute('cy'));
                        return Number(mark.getAttribute('y')) + Number(mark.getAttribute('height')) / 2;
                    }""")

                self.assertAlmostEqual(point_y(partial_point), 18 + 384 * .30, places=4)
                self.assertAlmostEqual(point_y(low_coverage_point), 18 + 384 * .07, places=4)
                pareto_points = page.locator(".time-series-point[data-pareto='true']")
                pareto_line = page.locator(".scatter-pareto-line")
                # Unknown-price points cannot enter a numeric frontier.
                self.assertEqual(pareto_points.count(), 0)
                self.assertEqual(pareto_line.count(), 0)
                page.get_by_role("button", name="Time", exact=True).click()
                self.assertIn("Latest scored run date", page.locator(".time-series-svg").get_attribute("aria-label"))
                self.assertEqual(legend_axis_header.inner_text(), "Latest date")
                self.assertEqual(ranked_legend.locator("td").nth(1).inner_text(), page.evaluate(
                    "formatTs(Math.max(...state.filtered.filter(run => run.model === 'partial').map(parseRunTimestampMs)))"))
                self.assertAlmostEqual(point_y(partial_point), 18 + 384 * .30, places=4)
                self.assertEqual(pareto_points.evaluate_all("nodes => nodes.map(node => node.dataset.model)"), ["partial"])
                self.assertEqual(page.locator(".scatter-pareto-marker").count(), 1)
                page.get_by_role("button", name="Avg speed", exact=True).click()
                self.assertEqual(legend_axis_header.inner_text(), "Avg speed (s)")
                self.assertEqual(ranked_legend.locator("td").nth(1).inner_text(), page.evaluate("formatNum(1.4, 3)"))
                self.assertAlmostEqual(point_y(partial_point), 18 + 384 * .30, places=4)
                self.assertEqual(pareto_points.evaluate_all("nodes => nodes.map(node => node.dataset.model)"), ["complete", "partial"])
                self.assertEqual(pareto_line.count(), 1)
                vertices = pareto_line.evaluate("node => Array.from(node.points, p => [p.x, p.y])")
                self.assertEqual(len(vertices), 2)
                self.assertLess(vertices[0][0], vertices[1][0])
                self.assertAlmostEqual(vertices[0][1], 18 + 384 * .35, places=4)
                self.assertAlmostEqual(vertices[1][1], 18 + 384 * .30, places=4)
                self.assertIn("Pareto frontier", partial_point.get_attribute("aria-label"))
                page.locator("#sortSelect").select_option("calibration_ece")
                self.assertEqual(pareto_points.evaluate_all("nodes => nodes.map(node => node.dataset.model)"), ["complete", "partial"])
                page.locator("#sortSelect").select_option("macro_recall")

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
                page.get_by_role("switch", name="Task-adjusted: on", exact=True).click()
                self.assertAlmostEqual(point_y(partial_point), 18 + 384 * .15, places=4)
                self.assertEqual(page.locator(".time-series-point[data-category]").count(), 0)
                self.assertEqual(pareto_line.count(), 0)
                page.get_by_role("switch", name="Task-adjusted: off", exact=True).click()
                page.get_by_role("button", name="No Group", exact=True).click()
                self.assertEqual(points.count(), len(records))
                self.assertEqual(pareto_line.count(), 0)
                self.assertIn("scatterGroup=none", page.url)
                page.get_by_role("button", name="Model", exact=True).click()
                page.get_by_role("button", name="Price", exact=True).click()
                page.get_by_role("button", name="Leaderboard", exact=True).click()

                compact.locator('[data-other-sort="coverage"]').click()
                self.assertEqual(compact_models("other"), ["low-coverage", "singleton", "stopped"])
                compact.locator('[data-other-sort="observed"]').click()

                # Sorting the ranked table preserves its actual ranks and the other table's order.
                ranked_table = compact.locator('table[aria-label="Overall model ranking"]')
                ranked_table.locator('[data-model-sort="coverage"]').click()
                self.assertEqual(compact_models("ranked"), ["complete", "reference", "partial"])
                self.assertEqual(compact_row("partial").get_attribute("data-rank"), "1")
                self.assertEqual(compact_models("other"), ["singleton", "stopped", "low-coverage"])
                self.assertIn("modelSort=coverage", page.url)
                ranked_table.locator('[data-model-sort="observed"]').click()
                self.assertEqual(compact_models("ranked"), ["partial", "complete", "reference"])
                self.assertEqual(ranked_table.locator("th.model-column-observed").get_attribute("aria-sort"), "descending")
                self.assertIn("modelSort=observed", page.url)
                ranked_table.locator('[data-model-sort="rank"]').click()
                self.assertNotIn("modelSort=", page.url)

                partial_toggle = compact_row("partial").locator(".model-result-toggle")
                partial_toggle.click()
                detail = page.locator("#" + partial_toggle.get_attribute("aria-controls"))
                self.assertIn("95% prediction range", detail.inner_text())
                self.assertIn("Estimate 65%", detail.inner_text())
                self.assertNotIn("Observed", detail.inner_text())
                self.assertEqual(detail.locator(".model-detail-run").count(), 3)
                first_task = detail.locator(".model-task-bar").first
                self.assertAlmostEqual(first_task.locator(".bar-fill").evaluate("node => parseFloat(node.style.width)"), 95)
                self.assertEqual(first_task.locator(".bar-ci-range").count(), 1)
                self.assertEqual(first_task.locator(".model-score-annotation").count(), 0)
                estimates = detail.locator(".model-task-bar.is-estimated")
                self.assertEqual(estimates.count(), 3)
                self.assertAlmostEqual(estimates.first.locator(".bar-fill").evaluate("node => parseFloat(node.style.width)"), 65)
                self.assertEqual(estimates.locator(".bar-ci-range").count(), 0)
                self.assertIn("regression", estimates.first.locator(".model-score-annotation").get_attribute("title"))
                self.assertGreater(detail.locator(".model-detail-task").first.bounding_box()["x"],
                                   detail.locator(".model-result-details").bounding_box()["x"])
                self.assertGreater(detail.locator(".model-detail-run").first.bounding_box()["x"], first_task.bounding_box()["x"])
                detail.locator(".model-detail-run").first.click()
                self.assertTrue(page.locator("#runModal").is_visible())
                page.locator("#runModalClose").click()
                partial_toggle.click()
                complete_toggle = compact_row("complete").locator(".model-result-toggle")
                complete_toggle.click()
                complete_detail = page.locator("#" + complete_toggle.get_attribute("aria-controls"))
                eligible_mean = complete_detail.locator(".model-score-annotation").filter(has_text="Eligible mean")
                self.assertEqual(eligible_mean.inner_text(), "Eligible mean 90%")
                self.assertIn("partial or stopped", eligible_mean.get_attribute("title"))
                complete_toggle.click()
                compact.locator(".model-missing-results summary").click()
                self.assertTrue(compact_row("no-score").is_visible())
                missing_toggle = compact_row("no-score").locator(".model-result-toggle")
                missing_toggle.click()
                missing_detail = page.locator("#" + missing_toggle.get_attribute("aria-controls"))
                self.assertEqual(missing_detail.locator(".model-detail-run").count(), 1)
                missing_toggle.click()
                compact.locator(".model-missing-results summary").click()

                page.locator("#modelPickerToggle").click()
                page.locator("#modelChoices input[value='partial']").check()
                self.assertEqual(compact_models(), ["partial"])
                self.assertEqual(compact_row("partial").locator(".model-column-adjusted").inner_text(), "70%")
                self.assertIn("3/6", compact_row("partial").locator(".model-column-coverage").inner_text())
                self.assertEqual(summary_values.all_inner_texts(), ["3/6", "1/8", f"3/{len(fixtures)}"])
                page.get_by_role("button", name="Scatter plot", exact=True).click()
                self.assertEqual(points.count(), 1)
                self.assertIn("Adjusted 70% · Observed 85% · 3/6 eligible tasks", partial_point.get_attribute("aria-label"))
                page.get_by_role("button", name="Leaderboard", exact=True).click()
                page.locator("#clearModelSelection").click()
                page.locator("#taskPickerToggle").click()
                page.locator("#taskChoices input[value='A']").check()
                self.assertEqual(len(compact_models("ranked")), 5)
                self.assertIn("1/1", compact_row("singleton").locator(".model-column-coverage").inner_text())
                page.locator("#clearTaskSelection").click()
                page.locator("#sortSelect").select_option("calibration_ece")
                self.assertEqual(compact_models("ranked")[0], "partial")
                self.assertEqual(compact.locator('[data-other-sort="observed"]').inner_text(), "Observed ↑")
                self.assertIn("Lower is better", compact.inner_text())
                page.locator("#sortSelect").select_option("macro_recall")

                page.set_viewport_size({"width": 390, "height": 844})
                page.locator('.model-leaderboard-content[data-layout="table"]').wait_for()
                self.assertLessEqual(page.evaluate("document.documentElement.scrollWidth"), 390)
                mobile_filters = page.locator("#mobileSidebarToggle")
                self.assertTrue(mobile_filters.is_visible())
                self.assertEqual(mobile_filters.locator("svg").count(), 1)
                self.assertTrue(collapse.is_hidden())
                mobile_filters.click()
                self.assertEqual(mobile_filters.get_attribute("aria-expanded"), "true")
                page.locator("#sidebarCloseBtn").click()
                self.assertEqual(mobile_filters.get_attribute("aria-expanded"), "false")
                self.assertEqual(page.locator("#dashboardSidebar").get_attribute("aria-hidden"), "true")
                page.get_by_role("button", name="Scatter plot", exact=True).click()
                self.assertEqual(page.locator(".time-series-svg").evaluate("node => node.viewBox.baseVal.width"), 360)
                self.assertEqual(page.locator(".time-series-point[data-category='ranked']").count(), 3)
                page.get_by_role("button", name="Leaderboard", exact=True).click()
                compact.locator('[data-model-filter="other"]').click()
                self.assertEqual(compact_models(), ["singleton", "stopped", "low-coverage"])
                compact.locator('[data-model-filter="all"]').click()
                page.locator("#modelLeaderboardSort").select_option("observed")
                self.assertEqual(compact_models()[0], "singleton")
                self.assertEqual(compact_row("partial").get_attribute("data-rank"), "1")
                self.assertIn("No rank", compact_row("singleton").inner_text())
                page.set_viewport_size({"width": 1440, "height": 960})
                page.locator('.model-leaderboard-content[data-layout="split"]').wait_for()

                open_view_options()
                page.locator("#modelLeaderboardLayout").select_option("table")
                compact.locator('[data-model-filter="other"]').click()
                self.assertIn("modelLayout=table", page.url)
                self.assertIn("modelFilter=other", page.url)
                self.assertIn("modelSort=observed", page.url)
                compact_share = page.url
                page.evaluate("localStorage.clear()")
                page.goto(compact_share)
                compact.wait_for()
                self.assertEqual(compact.get_attribute("data-layout"), "table")
                self.assertEqual(compact_models(), ["singleton", "stopped", "low-coverage"])
                compact.locator('[data-model-filter="all"]').click()
                page.locator("#modelLeaderboardSort").select_option("rank")
                open_view_options()
                page.get_by_role("switch", name="Task-adjusted: on", exact=True).click()
                self.assertEqual(compact_models()[0], "singleton")
                self.assertEqual(compact.locator("th.model-column-adjusted").count(), 0)
                page.get_by_role("switch", name="Task-adjusted: off", exact=True).click()

                # The detailed chart retains its original ranking and drill-down behavior.
                page.locator("#modelLeaderboardLayout").select_option("chart")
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
                          runs: [...runs].map(run => run.outerHTML)}];
                    }))""")

                all_runs = page.locator(".leaderboard-panel .bar-row.chart-clickable")
                self.assertEqual(ordering(), ["partial", "complete", "reference", "low-coverage", "singleton", "stopped"])
                self.assertEqual(all_runs.count(), len(records))
                self.assertIn("3 ranked · 3 unranked", page.locator(".task-adjusted-heading").inner_text())
                self.assertIn("#1 · Adjusted 70%", summary("partial").locator(".task-adjusted-score").inner_text())
                self.assertIn("#2 · Adjusted 65%", summary("complete").locator(".task-adjusted-score").inner_text())
                divider = page.locator(".task-adjusted-rank-divider")
                self.assertEqual(divider.count(), 1)
                self.assertEqual(divider.evaluate("node => node.nextElementSibling.dataset.groupKey"), "model:low-coverage")
                self.assertIn("A + B + C", summary("partial").locator(".bar-track-label-text").inner_text())
                self.assertEqual(summary("partial").locator(".bar-fill").evaluate("node => parseFloat(node.style.width)"), 85)
                self.assertIn("Adjusted 70% · 3/6 eligible", summary("partial").inner_text())
                self.assertEqual(summary("partial").locator(".bar-distribution").count(), 1)
                self.assertEqual(summary("partial").locator(".bar-ci-range").count(), 1)
                self.assertIn("Adjusted 65% · 6/6 eligible", summary("complete").inner_text())
                self.assertIn("Adjusted 73% · 2/6 eligible · unranked", summary("low-coverage").inner_text())
                self.assertIn("100%", summary("singleton").inner_text())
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
                if page.locator("#modelPickerBody").is_hidden():
                    page.locator("#modelPickerToggle").click()
                page.locator("#modelChoices input[value='partial']").check()
                self.assertEqual(models.count(), 1)
                self.assertIn("Adjusted 70% · 3/6 eligible", summary("partial").inner_text())
                self.assertEqual(summary("partial").locator(".task-adjusted-score").get_attribute("title"), partial_range)
                page.locator("#clearModelSelection").click()

                page.locator("#sortSelect").select_option("calibration_ece")
                self.assertEqual(ordering()[0], "partial")
                self.assertIn("lower-is-better", page.locator(".leaderboard-panel").inner_text())
                page.locator("#sortSelect").select_option("macro_recall")
                if page.locator("#taskPickerBody").is_hidden():
                    page.locator("#taskPickerToggle").click()
                page.locator("#taskChoices input[value='A']").check()
                self.assertIn("5 ranked · 0 unranked", page.locator(".task-adjusted-heading").inner_text())
                self.assertIn("1/1 eligible", summary("singleton").inner_text())
                page.locator("#clearTaskSelection").click()

                open_view_options()
                page.get_by_role("switch", name="Task-adjusted: on", exact=True).click()
                self.assertEqual(page.locator(".task-adjusted-score").count(), 0)
                self.assertEqual(divider.count(), 0)
                self.assertEqual(ordering()[0], "singleton")
                self.assertEqual(observed_rows(), original_bars)
                self.assertEqual(all_runs.count(), len(records))
                self.assertIn("taskAdjusted=0", page.url)
                shared = page.url
                page.evaluate("localStorage.clear()")
                page.goto(shared)
                open_view_options()
                page.get_by_role("switch", name="Task-adjusted: off", exact=True).wait_for()
                page.get_by_role("switch", name="Task-adjusted: off", exact=True).click()
                models.first.wait_for()
                self.assertEqual(ordering()[0], "partial")
                page.get_by_role("button", name="Task", exact=True).click()
                self.assertEqual(page.locator(".task-adjusted-score").count(), 0)
                self.assertEqual(all_runs.count(), len(records))
                self.assertEqual(page.locator(".task-adjusted-toggle").count(), 0)
                page.get_by_role("button", name="No Group", exact=True).click()
                self.assertEqual(models.count(), len(records))
                page.get_by_role("button", name="Model", exact=True).click()
                open_view_options()
                page.get_by_role("switch", name="Best run per task: off", exact=True).click()
                self.assertEqual(page.locator(".task-adjusted-toggle").count(), 0)
                page.get_by_role("switch", name="Best run per task: on", exact=True).click()
                self.assertEqual(ordering()[0], "partial")

                page.set_viewport_size({"width": 390, "height": 844})
                self.assertLessEqual(page.evaluate("document.documentElement.scrollWidth"), 390)
                self.assertTrue(page.locator(".task-adjusted-toggle").is_visible())

                # The consolidated Run table includes inspection-only runs and configurable columns.
                page.set_viewport_size({"width": 1440, "height": 960})
                page.get_by_role("button", name="Run table", exact=True).click()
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
                tag_axis.click()
                self.assertIn("radarAxis=tag", page.url)
                page.get_by_role("button", name="Agreement", exact=True).click()
                agreement_mode = page.get_by_role("group", name="Agreement mode", exact=True)
                cross_model = agreement_mode.get_by_role("button", name="Cross-Model", exact=True)
                same_model = agreement_mode.get_by_role("button", name="Same model", exact=True)
                self.assertEqual(cross_model.get_attribute("aria-pressed"), "true")
                same_model.click()
                self.assertIn("agreement=same_model", page.url)
                self.assertIn("v=3", page.url)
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
                self.assertEqual(page.get_by_role("button", name="No Group", exact=True).get_attribute("aria-pressed"), "true")
                page.evaluate("""localStorage.setItem('dhAIBench.metricsDashboard.state.v1', JSON.stringify({
                    viewSettingsVersion: 2, leaderboardTab: 'scatter', leaderboardScatterGroupBy: 'none'
                }))""")
                page.goto(base_url)
                page.reload()
                self.assertEqual(page.get_by_role("button", name="Model", exact=True).get_attribute("aria-pressed"), "true")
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

                page.locator("#modelPickerToggle").click()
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
