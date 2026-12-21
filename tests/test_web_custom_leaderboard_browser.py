"""Optional browser smoke test: install Playwright and Chromium (or Edge)."""
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import threading
import unittest

try:
    from playwright.sync_api import sync_playwright
except ImportError:
    sync_playwright = None


ROOT = Path(__file__).resolve().parents[1]


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


@unittest.skipIf(sync_playwright is None, "Playwright is optional")
class CustomLeaderboardBrowserTests(unittest.TestCase):
    def test_weights_filters_sharing_export_and_mobile(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), partial(QuietHandler, directory=str(ROOT)))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        fixtures = {}
        for index, (model, task, score) in enumerate([
            ("complete", "A", .9), ("complete", "B", .7),
            ("incomplete", "A", 1), ("unpriced", "A", .8), ("unpriced", "B", .8),
        ]):
            name = f"fixture{index}__fixture__{model}__2026-09-09-12-00__metrics.json"
            fixtures[name] = {
                "model_details": {"provider": "fixture", "model_requested": model},
                "run_config": {"task_name": task}, "accuracy": score, "macro_f1": score - .1,
                "prediction_count": 100, "evaluated_example_count": 100, "truth_label_count": 100,
                "token_usage_totals": {"input_tokens_total": 100000, "output_tokens_total": 0},
            }
        catalog = {"updated_at": "2026-09-09", "providers": {"fixture": {"models": {
            model: {"service_tiers": {"standard": {"input_usd_per_mtokens": 1, "output_usd_per_mtokens": 1}}}
            for model in ["complete", "incomplete"]
        }}}}
        # Same model and task, different provider/settings: one combined model row.
        fixtures["fixture5__alternate__complete__2026-09-09-12-00__metrics.json"] = {
            **fixtures["fixture0__fixture__complete__2026-09-09-12-00__metrics.json"],
            "model_details": {"provider": "alternate", "model_requested": "complete"},
            "run_config": {"task_name": "A", "reasoning_effort": "high"},
        }
        catalog["providers"]["alternate"] = {"models": {"complete": {"service_tiers": {
            "standard": {"input_usd_per_mtokens": 3, "output_usd_per_mtokens": 1}
        }}}}
        catalog["providers"]["openrouter"] = {"models": {
            name: {"service_tiers": {"standard": {"input_usd_per_mtokens": price, "output_usd_per_mtokens": price}}}
            for name, price in [("openai/gpt-oss-120b", 1), ("openai/gpt-oss-120b:free", 0)]
        }}
        try:
            with sync_playwright() as p:
                options = {"headless": True}
                if os.environ.get("DHAIBENCH_BROWSER_CHANNEL"):
                    options["channel"] = os.environ["DHAIBENCH_BROWSER_CHANNEL"]
                browser = p.chromium.launch(**options)
                page = browser.new_page(accept_downloads=True)
                def expected_cost(value):
                    return page.evaluate(
                        "value => '$' + value.toLocaleString(undefined, {minimumFractionDigits: 2, maximumFractionDigits: 2})",
                        value,
                    )

                errors = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                page.route("**/metrics-manifest.json", lambda route: route.fulfill(json={"metrics_files": ["../data/metrics/" + name for name in fixtures]}))
                page.route("**/data/metrics/", lambda route: route.fulfill(
                    body="".join(f'<a href="{name}">{name}</a>' for name in fixtures), content_type="text/html"))
                page.route("**/fixture*__metrics.json", lambda route: route.fulfill(json=fixtures[route.request.url.rsplit("/", 1)[-1]]))
                page.route("**/config_prices.js", lambda route: route.fulfill(content_type="text/javascript", body="window.MODEL_PRICING_CATALOG=" + json.dumps(catalog)))
                page.goto(f"http://127.0.0.1:{server.server_port}/web/#tab=custom&v=1")
                page.locator(".custom-ranking").wait_for()
                # Normalize the model used for grouping after resolving the original route's price.
                routes = page.evaluate("""() => {
                    const payload = {
                        model_details: {provider: 'openrouter', model_requested: 'gpt-oss-120b:free', model_for_requests: 'openai/gpt-oss-120b:free'},
                        run_config: {task_name: 'A'}, accuracy: .8, prediction_count: 10,
                        token_usage_totals: {input_tokens_total: 1000, output_tokens_total: 100}
                    };
                    const free = normalizeRun('free__openrouter__gptoss120bfree__2026-05-27-13-59__metrics.json', payload);
                    const paid = normalizeRun('paid__openrouter__gptoss120b__2026-05-27-13-59__metrics.json', {
                        ...payload, model_details: {provider: 'openrouter', model_requested: 'gpt-oss-120b', model_for_requests: 'openai/gpt-oss-120b'}
                    });
                    const legacy = normalizeRun('legacy__openrouter__gptoss120bfree__2026-05-27-13-59__metrics.json', {
                        ...payload, model: 'openai/gpt-oss-120b:free', model_details: {provider: 'openrouter'}
                    });
                    const groups = buildModelLeaderboardRows([free, paid, legacy], null, 'accuracy');
                    return {name: free.model, request: free.modelDetails.model_requested, price: free.estimatedCostUsd,
                        priceKey: free.pricing.resolvedKey, paidPrice: paid.estimatedCostUsd,
                        legacyName: legacy.model, legacyPrice: legacy.estimatedCostUsd,
                        groupSizes: groups.map(row => row.runs.length),
                        customNames: [free, paid, legacy].map(run => window.DHAIBenchCustomLeaderboard.modelIdentity(run).key)};
                }""")
                self.assertEqual(routes["name"], "gpt-oss-120b")
                self.assertEqual(routes["request"], "gpt-oss-120b:free")
                self.assertEqual(routes["price"], 0)
                self.assertEqual(routes["priceKey"], "openai/gpt-oss-120b:free")
                self.assertGreater(routes["paidPrice"], 0)
                self.assertEqual(routes["legacyName"], "gpt-oss-120b")
                self.assertEqual(routes["legacyPrice"], 0)
                self.assertEqual(routes["groupSizes"], [3])
                self.assertEqual(routes["customNames"], ["gpt-oss-120b"] * 3)
                self.assertEqual(page.get_by_role("heading", name="Leaderboard & Agreement", exact=True).count(), 0)
                self.assertEqual(page.locator(".kpis").count(), 0)
                self.assertEqual(page.locator("#leaderboardTabs button").all_text_contents(),
                                 ["Leaderboard", "Run table", "Scatter plot", "Radar", "Agreement"])
                back_button = page.get_by_role("button", name="Back to Leaderboard", exact=True)
                self.assertTrue(back_button.is_visible())
                self.assertEqual(page.locator("#leaderboardTabs .active").inner_text(), "Leaderboard")
                self.assertTrue(page.locator(".custom-weights").is_hidden())
                self.assertEqual(page.locator("#customWeightsToggle").get_attribute("aria-expanded"), "false")
                self.assertEqual(page.locator(".custom-weights input[type='checkbox']").count(), 0)
                self.assertIn("2 ranked models", page.locator(".custom-summary").inner_text())
                self.assertEqual(page.locator(".custom-point").count(), 1)
                self.assertEqual(page.locator(".custom-point-label").text_content(), "#1")
                self.assertTrue(page.locator(".custom-chart-toolbar").is_visible())
                self.assertEqual(page.locator(".custom-chart-toolbar-label").inner_text(), "Point labels")
                auto_zoom = page.get_by_role("button", name="Auto Zoom", exact=True)
                reset_zoom = page.get_by_role("button", name="Reset Zoom", exact=True)
                chart = page.locator(".custom-scatter")
                marker = chart.locator(".custom-point-mark")
                core = marker.locator(".time-series-point-core")
                self.assertEqual((core.get_attribute("cx"), core.get_attribute("cy")), ("0", "0"))
                core.scroll_into_view_if_needed()
                center = core.bounding_box()
                page.mouse.move(center["x"] + center["width"] / 2, center["y"] + center["height"] / 2)
                self.assertEqual(chart.locator(".custom-point-guides").get_attribute("visibility"), "visible")
                page.locator(".custom-point").focus()
                self.assertEqual(chart.locator(".custom-point-guides").get_attribute("visibility"), "visible")
                fitted_position = marker.get_attribute("transform")
                self.assertTrue(reset_zoom.is_visible())
                reset_zoom.click()
                full_position = marker.get_attribute("transform")
                self.assertNotEqual(full_position, fitted_position)
                auto_zoom.click()
                self.assertEqual(marker.get_attribute("transform"), fitted_position)
                self.assertTrue(reset_zoom.evaluate("node => node === document.activeElement"))
                names_switch = page.get_by_role("switch", name="Model names: off", exact=True)
                names_switch.click()
                self.assertEqual(page.locator(".custom-point-label").text_content(), "#1 complete")
                self.assertTrue(page.get_by_role("switch", name="Model names: on", exact=True).evaluate("node => node === document.activeElement"))
                reset_zoom.click()
                self.assertEqual(marker.get_attribute("transform"), full_position)
                self.assertTrue(page.locator(".custom-point-label").evaluate("node => { const box = node.getBBox(); const view = node.ownerSVGElement.viewBox.baseVal; return box.x >= 0 && box.x + box.width <= view.width && box.y >= 0 && box.y + box.height <= view.height; }"))
                self.assertEqual(page.locator(".custom-legend-item").count(), 1)
                self.assertEqual(page.locator(".custom-ranking tbody tr").count(), 3)
                self.assertIn("alternate", page.locator(".custom-ranking tbody tr").first.inner_text())
                self.assertIn(expected_cost(1.50), page.locator(".custom-ranking tbody tr").first.inner_text())
                coverage = page.locator("#customCoverage")
                equal_weights = page.get_by_role("button", name="Equal weights", exact=True)
                self.assertTrue(equal_weights.evaluate("button => button.previousElementSibling.contains(document.querySelector('#customCoverage'))"))
                match_models = page.get_by_role("button", name="Models benchmarked on selected tasks", exact=False)
                match_tasks = page.get_by_role("button", name="Tasks ran on selected models", exact=False)
                page.locator("#modelPickerToggle").click()
                self.assertEqual(page.locator("#modelChoices input[value='complete']").get_attribute("aria-description"), "2 tasks, 3 runs")
                page.get_by_role("button", name="Sort models by task count", exact=True).press("Enter")
                self.assertEqual(page.locator("#modelChoices input").evaluate_all("boxes => boxes.map(box => box.value)"), ["complete", "unpriced", "incomplete"])
                page.locator("#modelChoices input[value='incomplete']").check()
                self.assertIn("0 ranked models", page.locator(".custom-summary").inner_text())
                coverage.press("Enter")
                self.assertIn("2 matches", match_models.inner_text())
                match_models.click()
                self.assertEqual(page.locator("#modelChoices input:checked").evaluate_all("boxes => boxes.map(box => box.value)"), ["complete", "unpriced"])
                self.assertEqual(page.locator("#taskChoices input:checked").count(), 0)
                self.assertTrue(coverage.evaluate("node => node === document.activeElement"))
                coverage.press("Enter")
                self.assertIn("2 matches", match_tasks.inner_text())
                page.locator("#clearModelSelection").click()
                page.locator("#modelPickerToggle").click()

                page.locator("#taskPickerToggle").click()
                page.locator("#taskChoices input[value='B']").check()
                coverage.click()
                self.assertIn("1 match", match_tasks.inner_text())
                match_tasks.click()
                self.assertEqual(page.locator("#taskChoices input:checked").evaluate_all("boxes => boxes.map(box => box.value)"), ["A"])
                self.assertEqual(page.locator(".custom-weight-row").count(), 1)
                self.assertIn("3 ranked models", page.locator(".custom-summary").inner_text())
                coverage.press("Enter")
                self.assertIn("3 matches", match_models.inner_text())
                page.locator("#clearTaskSelection").click()
                self.assertEqual(page.locator(".custom-weight-row").count(), 2)
                def marker_styles():
                    return page.locator(".custom-ranking tbody tr").evaluate_all("rows => Object.fromEntries(rows.map(row => { const marker = row.querySelector('.custom-series-marker'); return [row.dataset.customSeries, [marker.dataset.shape, marker.dataset.color]]; }))")
                initial_styles = marker_styles()
                legend_item = page.locator(".custom-legend-item").first
                legend_item.hover()
                self.assertEqual(page.locator(".custom-point.is-highlighted").count(), 1)
                self.assertEqual(page.locator(".custom-ranking tr.is-highlighted").count(), 1)
                self.assertEqual(page.locator(".custom-point").get_attribute("data-color"), legend_item.locator(".custom-series-marker").get_attribute("data-color"))
                legend_item.focus()
                page.keyboard.press("Enter")
                self.assertEqual(page.locator(".custom-ranking details[open]").count(), 1)
                page.locator("#customWeightsToggle").click()
                self.assertTrue(page.locator(".custom-weights").is_visible())
                field = page.locator('#customWeights input[aria-label="Weight for A"]')
                field.fill("3")
                self.assertTrue(field.evaluate("node => node === document.activeElement"))
                self.assertIn("85%", page.locator(".custom-ranking tbody tr").first.inner_text())
                self.assertIn(expected_cost(1.75), page.locator(".custom-ranking tbody tr").first.inner_text())
                self.assertIn("75%", page.locator(".custom-weights").inner_text())
                self.assertEqual(marker_styles(), initial_styles)
                page.locator(".custom-point").focus()
                page.keyboard.press("Enter")
                self.assertEqual(page.locator(".custom-ranking details[open]").count(), 1)
                page.locator("#customMetric").select_option("macro_f1")
                self.assertIn("75%", page.locator(".custom-ranking tbody tr").first.inner_text())
                shared = page.url
                page.reload()
                page.locator(".custom-ranking").wait_for()
                self.assertEqual(field.input_value(), "3")
                self.assertTrue(page.locator(".custom-weights").is_hidden())
                self.assertEqual(page.locator("#customMetric").input_value(), "macro_f1")
                self.assertEqual(page.locator(".custom-point-label").text_content(), "#1 complete")
                page.get_by_role("switch", name="Model names: on", exact=True).click()
                self.assertEqual(page.locator(".custom-point-label").text_content(), "#1")
                with page.expect_download() as info:
                    page.get_by_role("button", name="Export CSV", exact=True).click()
                exported = Path(info.value.path()).read_text(encoding="utf-8-sig")
                self.assertIn("USD / 1000 predictions", exported)
                self.assertIn("fixture0", exported)
                page.locator("#customWeightsToggle").click()
                weight_b = page.locator('#customWeights input[aria-label="Weight for B"]')
                field.fill("0")
                weight_b.fill("0")
                self.assertEqual(page.locator(".custom-ranking").count(), 0)
                self.assertEqual(page.locator(".custom-legend").count(), 0)
                field.fill("-1")
                self.assertEqual(field.get_attribute("aria-invalid"), "true")
                equal_weights.click()
                self.assertEqual((field.input_value(), weight_b.input_value()), ("1", "1"))
                field.fill("3")
                weight_b.fill("2")
                page.locator("#taskPickerToggle").click()
                page.locator("#taskChoices input[value='A']").check()
                self.assertEqual(weight_b.count(), 0)
                self.assertIn("3 ranked models", page.locator(".custom-summary").inner_text())
                self.assertEqual(page.locator(".custom-legend-item").count(), 2)
                self.assertEqual(marker_styles(), initial_styles)
                self.assertEqual(len(set(page.locator(".custom-point").evaluate_all("nodes => nodes.map(n => n.dataset.shape)"))), 2)
                self.assertEqual(len(set(page.locator(".custom-point").evaluate_all("nodes => nodes.map(n => n.dataset.color)"))), 2)
                # Ranking changes after selecting one task; styles do not.
                self.assertEqual(page.locator(".custom-legend-item").first.locator("strong").inner_text(), "incomplete")
                reset_zoom.click()
                chart.scroll_into_view_if_needed()
                plot = chart.locator(".time-series-selection-overlay").bounding_box()
                start_x, start_y = plot["x"] + .65 * plot["width"], plot["y"] + .04 * plot["height"]
                end_x, end_y = plot["x"] + .98 * plot["width"], plot["y"] + .3 * plot["height"]
                page.mouse.move(start_x, start_y)
                page.mouse.down()
                page.mouse.move(end_x, end_y, steps=4)
                self.assertEqual(chart.locator(".time-series-selection-box").get_attribute("visibility"), "visible")
                page.mouse.up()
                self.assertTrue(reset_zoom.is_visible())
                visible_points = chart.locator(".custom-point:visible")
                self.assertEqual(visible_points.count(), 1)
                self.assertEqual(visible_points.first.get_attribute("data-custom-series"), "complete")
                self.assertEqual(page.locator(".custom-legend-item").count(), 2)
                page.mouse.dblclick(plot["x"] + .2 * plot["width"], plot["y"] + .7 * plot["height"])
                self.assertTrue(auto_zoom.is_visible())
                self.assertEqual(visible_points.count(), 2)
                page.get_by_role("switch", name="Model names: off", exact=True).click()
                label_boxes = page.locator(".custom-point-label").evaluate_all("nodes => nodes.map(node => { const box = node.getBBox(); return {x: box.x, y: box.y, width: box.width, height: box.height}; })")
                for index, left in enumerate(label_boxes):
                    for right in label_boxes[index + 1:]:
                        overlaps = left["x"] < right["x"] + right["width"] and left["x"] + left["width"] > right["x"] and left["y"] < right["y"] + right["height"] and left["y"] + left["height"] > right["y"]
                        self.assertFalse(overlaps, (left, right))
                page.locator("#clearTaskSelection").click()
                self.assertEqual(weight_b.input_value(), "2")
                # A model filter must not renormalize away its missing B task.
                page.get_by_role("button", name="Show models", exact=True).click()
                page.locator("#modelChoices input[value='incomplete']").check()
                self.assertIn("0 ranked models", page.locator(".custom-summary").inner_text())
                self.assertEqual(page.locator(".custom-chart, .custom-legend, .custom-legend-heading").count(), 0)
                page.locator("#clearModelSelection").click()
                page.locator("#modelChoices input[value='unpriced']").check()
                self.assertIn("1 ranked models", page.locator(".custom-summary").inner_text())
                self.assertEqual(page.locator(".custom-chart, .custom-legend, .custom-legend-heading").count(), 0)
                page.evaluate("localStorage.clear()")
                page.goto(shared)
                page.reload()
                page.locator(".custom-ranking").wait_for()
                self.assertEqual(field.input_value(), "3")
                page.set_viewport_size({"width": 390, "height": 844})
                page.wait_for_function("() => document.querySelector('.custom-scatter').viewBox.baseVal.width <= 390")
                self.assertTrue(chart.evaluate("node => node.parentElement.scrollWidth <= node.parentElement.clientWidth + 1"))
                coverage.click()
                self.assertTrue(match_models.is_visible())
                self.assertAlmostEqual(coverage.bounding_box()["y"], equal_weights.bounding_box()["y"], delta=1)
                self.assertLessEqual(page.evaluate("document.documentElement.scrollWidth"), 390,
                    page.evaluate("Array.from(document.querySelectorAll('body *')).filter(n => n.getBoundingClientRect().right > 400 && n.getBoundingClientRect().width > 0).slice(0, 18).map(n => [n.tagName, n.className, n.getBoundingClientRect().width])"))
                page.evaluate("document.documentElement.dataset.theme = 'light'")
                self.assertTrue(page.locator(".custom-ranking").is_visible())
                screenshot_dir = os.environ.get("DHAIBENCH_SCREENSHOT_DIR")
                if screenshot_dir:
                    page.screenshot(path=str(Path(screenshot_dir) / "custom-leaderboard-mobile.png"), full_page=True)
                page.keyboard.press("Escape")
                self.assertFalse(match_models.is_visible())
                # Existing views remain usable.
                page.set_viewport_size({"width": 1280, "height": 900})
                for tab in ["Leaderboard", "Run table", "Scatter plot", "Radar", "Agreement"]:
                    page.get_by_role("button", name=tab, exact=True).click()
                page.get_by_role("button", name="Leaderboard", exact=True).click()
                page.locator("#customLeaderboardToggle").click()
                self.assertTrue(back_button.is_visible())
                self.assertTrue(page.locator(".custom-weights").is_hidden())
                back_button.click()
                self.assertEqual(page.locator(".custom-ranking").count(), 0)
                page.get_by_role("button", name="Custom Leaderboard", exact=True).click()
                self.assertTrue(back_button.is_visible())
                self.assertTrue(page.locator(".custom-weights").is_hidden())
                if screenshot_dir:
                    page.screenshot(path=str(Path(screenshot_dir) / "custom-leaderboard-desktop.png"), full_page=True)
                # Saved B stays required even if all its files disappear.
                for name in list(fixtures):
                    if fixtures[name]["run_config"]["task_name"] == "B":
                        del fixtures[name]
                page.reload()
                page.locator(".custom-ranking").wait_for()
                self.assertIn("0 ranked models", page.locator(".custom-summary").inner_text())
                self.assertEqual(weight_b.count(), 1)
                self.assertTrue(coverage.is_enabled())
                highlighted_color = coverage.evaluate("button => getComputedStyle(button).color")
                coverage.click()
                self.assertTrue(match_tasks.is_enabled())
                self.assertTrue(match_models.is_disabled())
                self.assertIn("0 matches", match_models.inner_text())
                page.get_by_role("button", name="Run filters", exact=True).click()
                page.locator("#runFiltersPanel").get_by_title("Set start date").click()
                page.locator("#runFiltersPanel input[type='datetime-local']").fill("2026-09-10T00:00")
                self.assertTrue(coverage.is_disabled())
                self.assertLess(float(coverage.evaluate("button => getComputedStyle(button).opacity")), 1)
                self.assertNotEqual(coverage.evaluate("button => getComputedStyle(button).color"), highlighted_color)
                self.assertFalse(match_tasks.is_visible())
                self.assertFalse(match_models.is_visible())
                self.assertEqual(errors, [])
                browser.close()
        finally:
            server.shutdown()
            server.server_close()

    def test_sidebar_disclosures_and_model_facets(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), partial(QuietHandler, directory=str(ROOT)))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        fixtures = {}
        for index, (model, provider, task, requested, tags) in enumerate([
            ("gemini-3.1-pro-preview", "vertex", "A", "", "red"),
            ("gemini-3.1-pro-preview", "requesty", "A", "", ""),
            ("gemma-4-26b-a4b-it", "google", "A", "", ""),
            ("deepseek-v3.2", "requesty", "B", "", "blue"),
            ("qwen3.6", "openrouter", "B", "qwen/qwen3.6-plus:free", ""),
            ("qwen3.6", "ufal", "B", "mlx-community/Qwen3.6-35B-A3B-8bit", "open source"),
            ("unidentified", "fixture", "C", "", ""),
        ]):
            day = {"A": "09", "B": "14", "C": "20"}[task]
            name = f"facet{index}__{provider}__{model}__2026-09-{day}-12-00__metrics.json"
            fixtures[name] = {
                "model": model,
                "model_details": {"provider": provider, "model_for_requests": requested or model},
                "run_config": {"task_name": task, "tags": tags},
                "accuracy": None if task == "C" else .85,
                "evaluated_example_count": 10, "truth_label_count": 10,
            }
        try:
            with sync_playwright() as p:
                options = {"headless": True}
                if os.environ.get("DHAIBENCH_BROWSER_CHANNEL"):
                    options["channel"] = os.environ["DHAIBENCH_BROWSER_CHANNEL"]
                browser = p.chromium.launch(**options)
                page = browser.new_page(viewport={"width": 1280, "height": 900})
                errors = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                page.route("**/metrics-manifest.json", lambda route: route.fulfill(json={
                    "metrics_files": ["../data/metrics/" + name for name in fixtures],
                }))
                page.route("**/data/metrics/", lambda route: route.fulfill(
                    body="".join(f'<a href="{name}">{name}</a>' for name in fixtures), content_type="text/html"))
                page.route("**/agreement_*.json", lambda route: route.fulfill(status=404, body=""))
                page.route("**/facet*__metrics.json", lambda route: route.fulfill(
                    json=fixtures[route.request.url.rsplit("/", 1)[-1]],
                ))
                page.goto(f"http://127.0.0.1:{server.server_port}/web/")
                def expect_run_count(count):
                    page.wait_for_function(
                        "count => document.querySelector('#runPickerCount').textContent.startsWith(`${count} `)",
                        arg=count,
                    )

                def picker_counts(picker):
                    return page.locator(f"#{picker} .filter-choice").evaluate_all(
                        "rows => rows.map(row => [row.firstElementChild.value, "
                        "row.querySelector('.filter-choice-run-count').textContent, "
                        "row.querySelector('.filter-choice-coverage-count').textContent])"
                    )

                expect_run_count(7)
                task_toggle = page.locator("#taskPickerToggle")
                model_toggle = page.locator("#modelPickerToggle")
                task_sort = page.locator("#taskSortToggle")
                model_sort = page.locator("#modelSortToggle")
                task_name_sort = page.get_by_role("button", name="Sort tasks alphabetically", exact=True)
                model_name_sort = page.get_by_role("button", name="Sort models alphabetically", exact=True)
                task_coverage_sort = page.locator("#taskCoverageSortToggle")
                model_coverage_sort = page.locator("#modelCoverageSortToggle")
                filter_toggle = page.locator("#modelFiltersToggle")
                run_toggle = page.get_by_role("button", name="Run filters", exact=True)
                popup = page.locator("#modelFiltersPanel")
                run_popup = page.locator("#runFiltersPanel")
                self.assertEqual(filter_toggle.inner_text(), "")
                self.assertEqual(filter_toggle.locator("svg").count(), 1)
                self.assertEqual(run_toggle.locator("svg").count(), 1)
                self.assertFalse(run_popup.is_visible())
                doi = "https://doi.org/10.48550/ARXIV.2611.21291"
                self.assertEqual(page.locator("footer").get_by_role("link", name=doi, exact=True).get_attribute("href"), doi)
                self.assertFalse(page.locator("#taskPickerBody").is_visible())
                self.assertFalse(page.locator("#modelPickerBody").is_visible())
                self.assertGreater(page.locator("#taskPickerCount").bounding_box()["y"],
                                   task_toggle.locator("strong").bounding_box()["y"])
                self.assertLess(filter_toggle.bounding_box()["x"], model_toggle.bounding_box()["x"])
                task_toggle.click()
                self.assertEqual(task_name_sort.get_attribute("aria-pressed"), "true")
                self.assertEqual(picker_counts("taskChoices"), [["A", "3", "2"], ["B", "3", "2"], ["C", "1", "1"]])
                page.locator("#taskChoices input[value='A']").check()
                page.locator("#taskChoices input[value='C']").click(modifiers=["Shift"])
                self.assertEqual(page.locator("#taskChoices input:checked").count(), 3)
                self.assertIn("3 selected", page.locator("#taskPickerCount").inner_text())
                page.locator("#clearTaskSelection").click()
                task_a = page.locator("#taskChoices input[value='A']")
                task_a.check()
                self.assertEqual(picker_counts("taskChoices"), [["A", "3", "2"], ["B", "3", "2"], ["C", "1", "1"]])
                model_toggle.click()
                self.assertEqual(model_name_sort.get_attribute("aria-pressed"), "true")
                model_gemini = page.locator("#modelChoices input[value='gemini-3.1-pro-preview']")
                model_gemma = page.locator("#modelChoices input[value='gemma-4-26b-a4b-it']")
                model_deepseek = page.locator("#modelChoices input[value='deepseek-v3.2']")
                self.assertTrue(model_deepseek.is_disabled())
                self.assertLess(float(model_deepseek.evaluate("box => getComputedStyle(box.parentElement).opacity")), 1)
                self.assertTrue(model_gemini.is_enabled())
                model_sort.click()
                self.assertEqual(model_sort.get_attribute("aria-pressed"), "true")
                self.assertEqual(picker_counts("modelChoices"), [
                    ["gemini-3.1-pro-preview", "2", "1"], ["gemma-4-26b-a4b-it", "1", "1"],
                    ["deepseek-v3.2", "0", "0"], ["qwen3.6", "0", "0"], ["unidentified", "0", "0"],
                ])
                model_name_sort.click()
                self.assertEqual(model_name_sort.get_attribute("aria-pressed"), "true")
                self.assertEqual([row[0] for row in picker_counts("modelChoices")],
                                 ["deepseek-v3.2", "gemini-3.1-pro-preview", "gemma-4-26b-a4b-it", "qwen3.6", "unidentified"])
                model_sort.click()
                model_gemini.check()
                self.assertTrue(model_gemma.is_enabled())
                self.assertEqual(model_gemma.get_attribute("aria-description"), "1 task, 1 run")
                self.assertEqual(picker_counts("taskChoices"), [["A", "2", "1"], ["B", "0", "0"], ["C", "0", "0"]])
                self.assertTrue(page.locator("#taskChoices input[value='B']").is_disabled())
                page.locator("#clearModelSelection").click()
                page.locator("#clearTaskSelection").click()
                model_coverage_sort.click()
                self.assertEqual(model_sort.get_attribute("aria-pressed"), "false")
                self.assertEqual(picker_counts("modelChoices"), [
                    ["deepseek-v3.2", "1", "1"], ["gemini-3.1-pro-preview", "2", "1"],
                    ["gemma-4-26b-a4b-it", "1", "1"], ["qwen3.6", "2", "1"], ["unidentified", "1", "1"],
                ])
                model_gemma.check()
                page.locator("#modelChoices input[value='qwen3.6']").check()
                task_sort.click()
                self.assertEqual(picker_counts("taskChoices"), [["B", "2", "1"], ["A", "1", "1"], ["C", "0", "0"]])
                task_name_sort.click()
                self.assertEqual(task_name_sort.get_attribute("aria-pressed"), "true")
                self.assertEqual(picker_counts("taskChoices"), [["A", "1", "1"], ["B", "2", "1"], ["C", "0", "0"]])
                task_coverage_sort.click()
                self.assertEqual(picker_counts("taskChoices"), [["A", "1", "1"], ["B", "2", "1"], ["C", "0", "0"]])
                self.assertEqual(task_sort.get_attribute("aria-pressed"), "false")
                task_coverage_sort.click()
                self.assertEqual(task_coverage_sort.get_attribute("aria-pressed"), "false")
                page.locator("#clearModelSelection").click()
                model_sort.click()
                blue = page.locator("#tagChips").get_by_role("button", name="blue (1)", exact=True)
                blue.click()
                self.assertTrue(model_gemini.is_disabled())
                self.assertTrue(model_deepseek.is_enabled())
                self.assertTrue(task_a.is_disabled())
                self.assertEqual(picker_counts("modelChoices")[0], ["deepseek-v3.2", "1", "1"])
                task_sort.click()
                self.assertEqual(task_sort.get_attribute("aria-pressed"), "true")
                self.assertEqual(picker_counts("taskChoices"), [["B", "1", "1"], ["A", "0", "0"], ["C", "0", "0"]])
                task_sort.click()
                self.assertEqual(picker_counts("taskChoices"), [["A", "0", "0"], ["B", "1", "1"], ["C", "0", "0"]])
                self.assertEqual(model_sort.get_attribute("aria-pressed"), "true")
                blue.click()
                model_coverage_sort.click()
                model_toggle.click()
                task_toggle.click()

                filter_toggle.click()
                self.assertTrue(popup.is_visible())
                self.assertFalse(page.locator("#modelPickerBody").is_visible())
                weights = popup.get_by_role("checkbox", name="Open weights only", exact=True)
                producers = page.locator("#modelProducerChoices")
                providers = page.locator("#modelProviderChoices")
                producers.get_by_role("checkbox", name="Google", exact=True).check()
                expect_run_count(3)
                providers.get_by_role("checkbox", name="Requesty", exact=True).check()
                expect_run_count(1)
                providers.get_by_role("checkbox", name="Vertex AI", exact=True).check()
                expect_run_count(2)
                providers.get_by_role("checkbox", name="Google AI", exact=True).check()
                weights.check()
                expect_run_count(1)
                self.assertIn("1 of 5 available", page.locator("#modelPickerCount").inner_text())
                self.assertIn("producer=Google", page.url)
                self.assertIn("provider=vertex", page.url)
                self.assertIn("openWeights=1", page.url)
                shared = page.url
                page.evaluate("history.replaceState(null, '', location.pathname)")
                page.reload()
                expect_run_count(1)
                self.assertEqual(model_coverage_sort.get_attribute("aria-pressed"), "true")
                page.evaluate("localStorage.clear()")
                page.goto(shared)
                page.reload()
                expect_run_count(1)
                model_toggle.click()
                self.assertEqual(page.locator("#modelChoices input:enabled").evaluate_all("boxes => boxes.map(box => box.value)"),
                                 ["gemma-4-26b-a4b-it"])
                model_gemma.check()
                model_toggle.click()
                self.assertIn("1 selected", page.locator("#modelPickerCount").inner_text())
                model_toggle.click()
                self.assertTrue(model_gemma.is_checked())
                page.get_by_role("button", name="Remove Vertex AI · API provider filter").click()
                self.assertNotIn("provider=vertex", page.url)
                page.locator("#resetFiltersBtn").click()
                expect_run_count(7)
                self.assertEqual(page.locator("#activeModelFilters button").count(), 0)

                task_toggle.click()
                task_a.check()
                run_toggle.click()
                self.assertTrue(run_popup.is_visible())
                run_popup.get_by_title("Set start date").click()
                self.assertTrue(run_popup.is_visible())
                run_popup.locator("input[type='datetime-local']").fill("2026-09-13T00:00")
                expect_run_count(0)
                self.assertTrue(task_a.is_enabled())
                self.assertTrue(task_a.is_checked())
                self.assertTrue(task_a.evaluate("box => box.parentElement.classList.contains('is-unavailable')"))
                self.assertTrue(model_gemma.is_disabled())
                task_a.uncheck()
                expect_run_count(4)
                run_toggle.click()
                page.locator("#addTimeRangeBtn").click()
                self.assertTrue(run_popup.is_visible())
                ranges = page.locator("#timeRangeList .time-range-row")
                self.assertEqual(ranges.count(), 2)
                ranges.nth(1).get_by_title("Set end date").click()
                run_popup.locator("input[type='datetime-local']").fill("2026-09-10T00:00")
                expect_run_count(7)
                hide_no_accuracy = run_popup.get_by_role("checkbox", name="Hide runs without accuracy")
                hide_no_accuracy.check()
                expect_run_count(6)
                self.assertTrue(page.locator("#taskChoices input[value='C']").is_disabled())
                self.assertTrue(page.locator("#modelChoices input[value='unidentified']").is_disabled())
                page.locator("#resetFiltersBtn").click()
                self.assertFalse(run_popup.is_visible())
                expect_run_count(7)

                page.set_viewport_size({"width": 320, "height": 740})
                page.locator("#mobileSidebarToggle").click()
                run_toggle.click()
                self.assertTrue(run_popup.is_visible())
                self.assertTrue(hide_no_accuracy.is_visible())
                filter_toggle.click()
                self.assertFalse(run_popup.is_visible())
                producers.get_by_role("checkbox", name="Alibaba", exact=True).check()
                weights.check()
                expect_run_count(1)
                self.assertTrue(providers.get_by_role("checkbox", name="OpenRouter", exact=True).is_disabled())
                self.assertTrue(task_sort.is_visible())
                self.assertTrue(model_sort.is_visible())
                self.assertTrue(task_coverage_sort.is_visible())
                self.assertTrue(model_coverage_sort.is_visible())
                width, available_width = page.locator("#dashboardSidebarScroll").evaluate(
                    "node => [node.scrollWidth, node.clientWidth]",
                )
                self.assertLessEqual(width, available_width)
                page.keyboard.press("Escape")
                self.assertFalse(popup.is_visible())
                self.assertEqual(page.locator("#mobileSidebarToggle").get_attribute("aria-expanded"), "true")
                self.assertEqual(errors, [])
                browser.close()
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
