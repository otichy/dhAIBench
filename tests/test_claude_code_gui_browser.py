"""Verify subscription commands and catalog-independent provider selection."""

from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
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
class ClaudeCodeGuiTests(unittest.TestCase):
    def test_subscription_commands_with_and_without_model_catalog(self):
        with ThreadingHTTPServer(
            ("127.0.0.1", 0), partial(QuietHandler, directory=str(ROOT))
        ) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                self.check_gui(server.server_port)
            finally:
                server.shutdown()
                thread.join()

    def check_gui(self, port):
        with sync_playwright() as playwright:
            browser_options = {"headless": True}
            channel = os.environ.get("DHAIBENCH_BROWSER_CHANNEL")
            if channel:
                browser_options["channel"] = channel
            browser = playwright.chromium.launch(**browser_options)
            try:
                page = browser.new_page()
                catalog = "{}"
                page.route("**/config_models.js*", lambda route: route.fulfill(
                    content_type="application/javascript",
                    body=f"window.MODEL_CATALOG = {catalog};",
                ))
                page.goto(f"http://127.0.0.1:{port}/config_gui.html")
                page.locator("summary", has_text="Execution").click()
                page.locator("#temperature").fill("0.4")
                page.locator("#provider").select_option("claude-code")
                page.locator("#model").fill("claude-sonnet-5-5")
                page.locator("#system_prompt").fill("Classify grammatical number.")
                page.locator("summary", has_text="Provider controls").click()
                page.locator("#effort").select_option("xhigh")
                self.assertFalse(page.locator("#temperature").is_visible())
                self.assertFalse(page.locator("#service_tier").is_visible())
                self.assertTrue(page.locator("#logprobs").is_disabled())
                choices = page.locator("#model-options option")
                self.assertEqual(choices.count(), 0)
                command = page.locator("#command-output").inner_text()
                self.assertIn("--provider claude-code", command)
                self.assertIn("--effort xhigh", command)
                self.assertNotIn("--temperature", command)

                catalog = """{
                    "requesty": {"models": ["test-model"]},
                    "claude-code": {"models": ["claude-sonnet-5-5", "claude-opus-5-5"], "source": "public_docs"}
                }"""
                page.get_by_role("button", name="Refresh Model List", exact=True).click()
                page.wait_for_function("document.getElementById('model-options').options.length === 2")
                self.assertEqual(choices.evaluate_all("options => options.map(option => option.value)"),
                                 ["claude-sonnet-5-5", "claude-opus-5-5"])
                self.assertIn("public suggestions", page.locator("#model-catalog-meta").inner_text())
                self.assertEqual(page.locator("#model").input_value(), "claude-sonnet-5-5")
                page.reload()
                self.assertEqual(page.locator("#provider").input_value(), "claude-code")
                self.assertIn("--effort xhigh", page.locator("#command-output").inner_text())

                page.locator("#provider").select_option("codex")
                page.locator("#model").fill("gpt-6.2-sol")
                self.assertEqual(choices.count(), 0)
                catalog = """{
                    "requesty": {"models": ["test-model"]},
                    "codex": {
                        "models": ["gpt-6.2-sol", "gpt-6.1-sol"],
                        "source": "codex",
                        "reasoning_efforts": {"gpt-6.2-sol": ["low", "ultra"], "gpt-6.1-sol": ["low"]}
                    }
                }"""
                page.get_by_role("button", name="Refresh Model List", exact=True).click()
                page.wait_for_function(
                    "document.getElementById('model-options').options[0]?.value === 'gpt-6.2-sol'"
                )
                controls = page.locator("summary", has_text="Provider controls")
                if controls.locator("..").get_attribute("open") is None:
                    controls.click()
                reasoning = page.locator("#reasoning_effort")
                reasoning.select_option("ultra")
                self.assertTrue(reasoning.locator("option[value='medium']").is_disabled())
                self.assertTrue(page.locator("#logprobs").is_disabled())
                command = page.locator("#command-output").inner_text()
                self.assertIn("--provider codex", command)
                self.assertIn("--reasoning_effort ultra", command)
                self.assertNotIn("--effort", command)
                page.locator("#model").fill("gpt-6.1-sol")
                self.assertEqual(reasoning.input_value(), "")
                self.assertTrue(reasoning.locator("option[value='ultra']").is_disabled())
                page.reload()
                self.assertEqual(page.locator("#provider").input_value(), "codex")

                page.locator("#provider").select_option("antigravity")
                page.locator("#model").fill("gemini-4-hydrogen-medium")
                catalog = """{
                    "requesty": {"models": ["test-model"]},
                    "antigravity": {
                        "models": ["gemini-4-hydrogen-medium", "gemini-4-neon-xhigh"],
                        "source": "antigravity_public_docs"
                    }
                }"""
                page.get_by_role("button", name="Refresh Model List", exact=True).click()
                page.wait_for_function(
                    "document.getElementById('model-options').options[0]?.value === 'gemini-4-hydrogen-medium'"
                )
                if controls.locator("..").get_attribute("open") is None:
                    controls.click()
                page.locator("#effort").select_option("medium")
                command = page.locator("#command-output").inner_text()
                self.assertIn("--provider antigravity", command)
                self.assertIn("--effort medium", command)
                self.assertFalse(page.locator("#thinking_level").is_visible())
                self.assertFalse(page.locator("#reasoning_effort").is_visible())
                self.assertIn("Google’s documentation", page.locator("#model-catalog-meta").inner_text())
            finally:
                browser.close()


if __name__ == "__main__":
    unittest.main()
