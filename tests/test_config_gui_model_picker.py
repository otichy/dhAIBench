"""Exercise the configuration GUI's explicit cached-model suggestions."""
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
class ModelPickerBrowserTests(unittest.TestCase):
    def test_browse_filter_select_and_refresh(self):
        catalog = {
            "openai": {"models": ["gpt-fixture", "gpt-fixture-mini", "other-model"]},
            "requesty": {"models": ["lab/alpha", "lab/beta"]},
            "claude-code": {"models": ["claude-sonnet-5-5"]},
            "codex": {"models": ["gpt-6.2-sol"]},
            "antigravity": {"models": ["gemini-4-neon-xhigh"]},
            "local-lmstudio": {"models": []},
        }
        pricing = {"providers": {"openai": {"models": {"gpt-fixture": {
            "service_tiers": {"standard": {"input_usd_per_mtokens": 1,
                "cached_input_usd_per_mtokens": .1, "output_usd_per_mtokens": 2}},
        }}}}}
        catalog_script = "window.MODEL_CATALOG = " + json.dumps(catalog) + ";"
        with ThreadingHTTPServer(("127.0.0.1", 0), partial(QuietHandler, directory=str(ROOT))) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with sync_playwright() as p:
                    launch_options = {"headless": True}
                    if os.environ.get("DHAIBENCH_BROWSER_CHANNEL"):
                        launch_options["channel"] = os.environ["DHAIBENCH_BROWSER_CHANNEL"]
                    browser = p.chromium.launch(**launch_options)
                    page = browser.new_page(viewport={"width": 1440, "height": 900})
                    errors = []
                    page.on("pageerror", lambda error: errors.append(str(error)))
                    page.route("**/config_models.js*", lambda route: route.fulfill(
                        content_type="application/javascript", body=catalog_script))
                    page.route("**/config_prices.js*", lambda route: route.fulfill(
                        content_type="application/javascript",
                        body="window.MODEL_PRICING_CATALOG = " + json.dumps(pricing) + ";"))
                    page.goto(f"http://127.0.0.1:{server.server_port}/config_gui.html")
                    model = page.locator("#model")
                    provider = page.locator("#provider")
                    panel = page.locator("#model-picker-panel")
                    options = page.locator("#model-suggestions [role=option]")
                    status = page.locator("#model-picker-status")
                    browse = page.get_by_role("button", name="Browse cached models")

                    def model_ids():
                        return options.evaluate_all("nodes => nodes.map(node => node.dataset.modelId)")

                    page.locator("#system_prompt").fill("Classify grammatical number.")
                    model.focus()
                    self.assertTrue(panel.is_visible())
                    self.assertEqual(model_ids(), catalog["openai"]["models"])
                    model.press("Escape")
                    browse.click()
                    self.assertTrue(panel.is_visible())
                    self.assertEqual(model_ids(), catalog["openai"]["models"])
                    self.assertIn("standard ~ in", options.first.inner_text())
                    self.assertEqual(model.get_attribute("aria-expanded"), "true")
                    self.assertIsNone(model.get_attribute("list"))
                    bounds = panel.bounding_box()
                    self.assertGreaterEqual(bounds["y"], -1)
                    self.assertLessEqual(bounds["y"] + bounds["height"], page.viewport_size["height"] + 1)

                    model.fill("MINI")
                    self.assertEqual(model_ids(), ["gpt-fixture-mini"])
                    model.press("ArrowDown")
                    self.assertEqual(model.get_attribute("aria-activedescendant"), options.first.get_attribute("id"))
                    model.press("Enter")
                    self.assertEqual(model.input_value(), "gpt-fixture-mini")
                    self.assertFalse(panel.is_visible())
                    self.assertIn("--model gpt-fixture-mini", page.locator("#command-output").inner_text())

                    # Browsing with a saved value must still expose the entire catalogue.
                    browse.click()
                    self.assertEqual(model_ids(), catalog["openai"]["models"])
                    options.last.click()
                    self.assertEqual(model.input_value(), "other-model")
                    self.assertFalse(panel.is_visible())
                    model.fill("custom-model-id")
                    self.assertIn("No matching cached models", status.inner_text())
                    model.press("Enter")
                    self.assertEqual(model.input_value(), "custom-model-id")
                    self.assertIn("--model custom-model-id", page.locator("#command-output").inner_text())

                    for slug in ("requesty", "claude-code", "codex", "antigravity"):
                        provider.select_option(slug)
                        self.assertEqual(model.input_value(), "")
                        browse.click()
                        self.assertEqual(model_ids(), catalog[slug]["models"])
                        options.first.click()
                        self.assertEqual(model.input_value(), catalog[slug]["models"][0])
                        self.assertFalse(panel.is_visible())
                    provider.select_option("local-lmstudio")
                    browse.click()
                    self.assertIn("No cached models", status.inner_text())
                    self.assertIn("No cached models", page.locator("#model-catalog-meta").inner_text())
                    model.press("Escape")
                    self.assertFalse(panel.is_visible())

                    provider.select_option("requesty")
                    catalog["requesty"]["models"] = ["lab/refreshed"]
                    catalog_script = "window.MODEL_CATALOG = " + json.dumps(catalog) + ";"
                    refresh = page.get_by_role("button", name="Refresh Model List", exact=True)
                    refresh.click()
                    page.wait_for_function("document.getElementById('refresh-models-status').textContent.includes('refreshed')")
                    browse.click()
                    self.assertEqual(model_ids(), ["lab/refreshed"])
                    model.press("Escape")
                    self.assertEqual(errors, [])

                    # A script that fails to publish a catalogue must keep the loaded list.
                    catalog_script = "window.MODEL_CATALOG = null;"
                    refresh.click()
                    page.wait_for_function("document.getElementById('refresh-models-status').textContent.includes('Could not reload')")
                    browse.click()
                    self.assertEqual(model_ids(), ["lab/refreshed"])
                    page.locator("#system_prompt").click()
                    self.assertFalse(panel.is_visible())
                    self.assertEqual(errors, [])
                    browser.close()
            finally:
                server.shutdown()
                thread.join()


if __name__ == "__main__":
    unittest.main()
