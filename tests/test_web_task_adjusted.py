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
                **item.get("rawMetrics", {}),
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
                page.route("**/fixture*__metrics.json", lambda route: route.fulfill(
                    json=fixtures[route.request.url.rsplit("/", 1)[-1]]))
                page.goto(f"http://127.0.0.1:{server.server_port}/web/#metric=macro_recall&v=1")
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
                page.locator("#taskPickerToggle").click()
                page.locator("#taskChoices input[value='A']").check()
                self.assertIn("5 ranked · 0 unranked", page.locator(".task-adjusted-heading").inner_text())
                self.assertIn("1/1 eligible", summary("singleton").inner_text())
                page.locator("#clearTaskSelection").click()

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
                page.get_by_role("switch", name="Best run per task: off", exact=True).click()
                self.assertEqual(page.locator(".task-adjusted-toggle").count(), 0)
                page.get_by_role("switch", name="Best run per task: on", exact=True).click()
                self.assertEqual(ordering()[0], "partial")

                page.set_viewport_size({"width": 390, "height": 844})
                self.assertLessEqual(page.evaluate("document.documentElement.scrollWidth"), 390)
                self.assertTrue(page.locator(".task-adjusted-toggle").is_visible())
                self.assertEqual(errors, [])
                browser.close()
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
