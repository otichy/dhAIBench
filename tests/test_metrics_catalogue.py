import gzip
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit
from unittest.mock import patch

import benchmark_agent as ba
from metrics_catalogue import CATALOGUE_FILENAME, compact_metrics_payload, generate_metrics_catalogue

try:
    from playwright.sync_api import sync_playwright
except ImportError:
    sync_playwright = None


ROOT = Path(__file__).resolve().parents[1]


def write_run(directory: Path, model: str, *, legacy: bool = False,
              prompt: str = "Classify each item.", timestamp: str = "2026-12-21-12-00",
              temperature_override: bool = True) -> Path:
    path = directory / f"task__fixture__{model}__{timestamp}__metrics.json"
    payload = {
        "model_details": {"provider": "fixture", "model_requested": model},
        "run_config": {"task_name": "A", "system_prompt": prompt},
        "accuracy": .75, "macro_f1": .75,
        "prediction_count": 4, "evaluated_example_count": 4, "truth_label_count": 4,
        "source_input_csv": "source.csv",
        "token_usage_totals": {"input_tokens_total": 1000, "output_tokens_total": 100},
        "request_control_summary": {
            "attempts_total": 4,
            "configured": {"reasoning_effort": "high"},
            "per_control": {
                "temperature": {"configured_value": 0.0, "requested_attempts": 4},
                "verbosity": {"requested_attempts": 4},
            },
        },
        "labels": ["A", "B"],
        "confusion_matrix": {"A": {"A": 2, "B": 1}, "B": {"B": 1}},
        "per_label": {"A": {"detail_marker": "full metrics available"}},
        "pricing": {"calculation": {"unused_in_catalogue": 17}},
    }
    if not legacy:
        payload["cohen_kappa"] = .5
    if not temperature_override:
        del payload["request_control_summary"]["per_control"]["temperature"]
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


class MetricsCatalogueTests(unittest.TestCase):
    def test_haiku_run_identity_preserves_provider_identifiers(self):
        for model in ("claude-haiku-5.5", "anthropic/claude-haiku-5.5",
                      "anthropic/claude-haiku-5-5", "claude-haiku-5-5"):
            for top_level in (False, True):
                with self.subTest(model=model, top_level=top_level):
                    payload = {
                        "model_details": {"provider": "openrouter", "model_requested": model,
                                          "model_for_requests": model},
                    }
                    if top_level:
                        payload["model"] = model
                    original = json.loads(json.dumps(payload))
                    summary = compact_metrics_payload(payload)
                    self.assertEqual(summary["model"], "claude-haiku-5-5")
                    self.assertEqual(payload, original)
                    normalized = ba.ensure_metrics_metadata_fields(
                        payload, "task__openrouter__claudehaiku55__2026-12-22-12-00__metrics.json"
                    )
                    self.assertEqual(normalized["model"], "claude-haiku-5-5")
                    self.assertEqual(normalized["model_details"]["model_requested"], model)
                    self.assertEqual(normalized["model_details"]["model_for_requests"], model)
        self.assertNotIn("model", compact_metrics_payload({
            "model_details": {"model_requested": "claude-haiku-4-5"},
        }))

    def test_all_run_agreement_pairs_respect_comparable_variants(self):
        def snapshot(stem, model, fingerprint, tags, predictions):
            return ba.AgreementRunSnapshot(
                run_stem=stem, metrics_file_name=f"{stem}__metrics.json", task_name="A",
                task_fingerprint=fingerprint, normalized_tag_key=tags, tags_display=tags,
                provider="fixture", model=model, model_key=f"fixture::{model}", timestamp="",
                timestamp_sort_key=0, accuracy=None, cohen_kappa=None,
                prediction_by_id=predictions, rated_item_count=len(predictions),
            )

        runs = [
            snapshot("a1", "a", "same", "v1", {"1": "X", "2": "Y"}),
            snapshot("a2", "a", "same", "v1", {"1": "Y", "2": "Y"}),
            snapshot("b1", "b", "same", "v1", {"1": "X", "2": "Y"}),
            snapshot("b2", "b", "same", "v1", {"1": "X", "2": "X"}),
            snapshot("c-other-tags", "c", "same", "v2", {"1": "X"}),
            snapshot("c-other-dataset", "c", "different", "v1", {"1": "X"}),
        ]
        artifact = ba.build_agreement_clusters_payload(runs)
        self.assertEqual(len(artifact["all_runs"]), 1)
        group = artifact["all_runs"][0]
        stems = [item["run_stem"] for item in group["representatives"]]
        self.assertEqual(stems, ["a1", "a2", "b1", "b2"])
        self.assertEqual(group["comparable_pair_count"], 4)
        distances = {(stems[pair["a"]], stems[pair["b"]]): pair["distance"] for pair in group["pairwise"]}
        self.assertEqual(distances, {("a1", "b1"): 0, ("a1", "b2"): .5, ("a2", "b1"): .5, ("a2", "b2"): 1})
        self.assertEqual(len(artifact["cross_model"]["latest"][0]["representatives"]), 2)
        self.assertEqual(len(artifact["repeat_groups"]), 2)

    def test_projection_preserves_legacy_kappa_and_comparison_inputs(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            modern = write_run(root, "modern")
            legacy = write_run(root, "legacy", legacy=True)
            different = write_run(root, "different", prompt="Classify a different item.")
            catalogue = generate_metrics_catalogue(root)
            compressed = catalogue.with_suffix(".json.gz")
            content = catalogue.read_bytes()
            self.assertEqual(gzip.decompress(compressed.read_bytes()), content)
            payload = json.loads(content)
            self.assertEqual(payload["file_count"], 3)
            records = {record["file"]: record["metrics"] for record in payload["runs"]}
            self.assertNotIn("per_label", records[modern.name])
            self.assertNotIn("pricing", records[modern.name])
            self.assertNotIn("confusion_matrix", records[modern.name])
            self.assertEqual(records[modern.name]["cohen_kappa"], .5)
            self.assertIn("confusion_matrix", records[legacy.name])
            self.assertNotIn("system_prompt", records[legacy.name]["run_config"])
            self.assertEqual(records[legacy.name]["run_config"]["system_prompt_id"],
                             records[modern.name]["run_config"]["system_prompt_id"])
            self.assertEqual(len(records[legacy.name]["run_config"]["system_prompt_id"]), 64)
            self.assertNotEqual(records[legacy.name]["run_config"]["system_prompt_id"],
                                records[different.name]["run_config"]["system_prompt_id"])
            self.assertEqual(records[legacy.name]["request_control_summary"]["per_control"],
                             {"temperature": {"configured_value": 0.0}})
            before = (catalogue.stat().st_mtime_ns, compressed.stat().st_mtime_ns)
            generate_metrics_catalogue(root)
            self.assertEqual(before, (catalogue.stat().st_mtime_ns, compressed.stat().st_mtime_ns))

    def test_refresh_records_incomplete_snapshot_and_runs_after_agreement_failure(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            good = write_run(root, "valid")
            bad = root / "broken_metrics.json"
            bad.write_text("{", encoding="utf-8")
            with (patch.object(ba, "DEFAULT_METRICS_DIR", str(root)),
                  patch.object(ba, "refresh_agreement_summary", side_effect=RuntimeError("test"))):
                ba.refresh_agreement_summary_best_effort("test")
            catalogue = json.loads((root / CATALOGUE_FILENAME).read_bytes())
            self.assertEqual(catalogue["file_count"], 2)
            self.assertEqual([entry["file"] for entry in catalogue["runs"]], [good.name])

    def test_agreement_only_and_metrics_only_generate_the_catalogue(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            metrics = root / "metrics"
            metrics.mkdir()
            write_run(metrics, "first")
            environment = {**os.environ, "DHAIBENCH_DATA_ROOT": str(root)}
            for flag, count in (("--agreement_only", 1), ("--metrics_only", 2)):
                completed = subprocess.run(
                    [sys.executable, str(ROOT / "benchmark_agent.py"), flag],
                    cwd=ROOT, env=environment, capture_output=True, text=True, timeout=60,
                )
                self.assertEqual(completed.returncode, 0, completed.stderr)
                self.assertTrue((metrics / "agreement_summary.json").is_file())
                self.assertTrue((metrics / "agreement_clusters.json").is_file())
                catalogue = json.loads((metrics / CATALOGUE_FILENAME).read_bytes())
                self.assertEqual(len(catalogue["runs"]), count)
                if count == 1:
                    write_run(metrics, "second")


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


@unittest.skipIf(sync_playwright is None, "Playwright is optional")
class MetricsCatalogueBrowserTests(unittest.TestCase):
    def test_catalogue_startup_lazy_details_and_actual_directory_fallback(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            web = root / "web"
            web.mkdir()
            for source in (ROOT / "web").iterdir():
                if source.is_file() and source.suffix in {".js", ".css", ".html"}:
                    shutil.copy2(source, web / source.name)
            metrics = root / "data" / "metrics"
            metrics.mkdir(parents=True)
            first = write_run(metrics, "first", legacy=True, temperature_override=False)
            second = write_run(metrics, "second", temperature_override=False)
            repeated = write_run(metrics, "first", prompt="Use a different definition.",
                                 timestamp="2026-12-21-12-01", temperature_override=False)
            for name in ("agreement_summary.json", "agreement_clusters.json"):
                (metrics / name).write_text(
                    json.dumps({"repeat_groups": [], "cross_model": {}}), encoding="utf-8"
                )
            generate_metrics_catalogue(metrics)
            server = ThreadingHTTPServer(("127.0.0.1", 0), partial(QuietHandler, directory=str(root)))
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                with sync_playwright() as p:
                    launch = {"headless": True}
                    if os.environ.get("DHAIBENCH_BROWSER_CHANNEL"):
                        launch["channel"] = os.environ["DHAIBENCH_BROWSER_CHANNEL"]
                    browser = p.chromium.launch(**launch)
                    page = browser.new_page(viewport={"width": 1440, "height": 900})
                    requests = []
                    errors = []
                    page.on("request", lambda request: requests.append(urlsplit(request.url).path))
                    page.on("pageerror", lambda error: errors.append(str(error)))
                    # Intercepting requests also disables cache during fixture
                    # publication, so changes in the same second are visible.
                    page.route("**/*", lambda route: route.abort() if "fonts.googleapis.com" in route.request.url
                               or "fonts.gstatic.com" in route.request.url else route.continue_())

                    url = f"http://127.0.0.1:{server.server_port}/web/"

                    def wait_for_runs(count, catalogue):
                        page.wait_for_function(
                            "([count, catalogue]) => typeof state !== 'undefined' && !state.isLoading"
                            " && state.runs.length === count && state.sourceCatalogue === catalogue",
                            arg=[count, catalogue],
                        )

                    page.goto(url)
                    wait_for_runs(3, True)
                    self.assertTrue(any(path.endswith("metrics-catalogue.json.gz") for path in requests))
                    self.assertFalse(any(path.endswith("_metrics.json") for path in requests))
                    self.assertFalse(any(path.endswith("agreement_clusters.json") for path in requests))
                    self.assertEqual(page.evaluate("state.runs.length"), 3)
                    # The normalizer must recover the historical Kappa from
                    # the same matrix in the compact and complete run.
                    legacy_kappa = page.evaluate(
                        "name => state.runs.find(run => run.fileName === name).cohenKappa", first.name
                    )

                    # The repeated model's distinct prompts must still prevent
                    # averaging its incompatible custom leaderboard scores.
                    page.locator("#customLeaderboardToggle").click()
                    self.assertIn("1 ranked models", page.locator(".custom-summary").inner_text())
                    page.locator("#customLeaderboardToggle").click()

                    page.get_by_role("button", name="Run table", exact=True).click()
                    row = page.locator(f'tr.clickable-row[data-run-path$="{first.name}"]')
                    row.click()
                    page.wait_for_function(
                        "() => [...document.querySelectorAll('#runModalContent pre')]"
                        ".some(pre => pre.textContent.includes('full metrics available'))"
                    )
                    self.assertEqual(page.evaluate(
                        "name => state.runs.find(run => run.fileName === name).fullDetails.cohenKappa",
                        first.name,
                    ), legacy_kappa)
                    self.assertEqual(sum(path.endswith(first.name) for path in requests), 1)
                    page.locator("#runModalClose").click()
                    row.click()
                    self.assertEqual(sum(path.endswith(first.name) for path in requests), 1)
                    page.locator("#runModalClose").click()

                    page.get_by_role("button", name="Agreement", exact=True).click()
                    page.wait_for_function("() => state.agreementClusters !== null")
                    self.assertTrue(any(path.endswith("agreement_clusters.json") for path in requests))

                    # Publishing a new run without regenerating the catalogue
                    # must display every actual metrics file.
                    manifest = web / "metrics-manifest.json"
                    manifest.write_text(json.dumps({
                        "metrics_files": ["../data/metrics/" + path.name
                                          for path in (first, second, repeated)],
                        "metrics_catalogue": "../data/metrics/" + CATALOGUE_FILENAME,
                    }), encoding="utf-8")
                    write_run(metrics, "new")
                    requests.clear()
                    page.reload()
                    wait_for_runs(4, False)
                    self.assertIn("1 missing", page.locator("#catalogueNotice").inner_text())
                    self.assertEqual(sum(path.endswith("_metrics.json") for path in requests), 4)

                    # Removal from the folder must also invalidate the catalogue.
                    generate_metrics_catalogue(metrics)
                    second.unlink()
                    page.reload()
                    wait_for_runs(3, False)
                    self.assertIn("1 unexpected", page.locator("#catalogueNotice").inner_text())

                    generate_metrics_catalogue(metrics)
                    (metrics / f"{CATALOGUE_FILENAME}.gz").write_bytes(b"invalid")
                    page.reload()
                    wait_for_runs(3, True)
                    (metrics / CATALOGUE_FILENAME).unlink()
                    (metrics / f"{CATALOGUE_FILENAME}.gz").unlink()
                    page.reload()
                    wait_for_runs(3, False)
                    self.assertIn("unavailable", page.locator("#catalogueNotice").inner_text())

                    # A published manifest can supply individual paths when the
                    # web server does not expose a directory listing.
                    generate_metrics_catalogue(metrics)
                    manifest.write_text(json.dumps({
                        "metrics_files": ["../data/metrics/" + path.name
                                          for path in metrics.glob("*_metrics.json")],
                        "metrics_catalogue": "../data/metrics/" + CATALOGUE_FILENAME,
                    }), encoding="utf-8")
                    page.route("**/data/metrics/", lambda route: route.fulfill(status=403, body=""))
                    page.reload()
                    wait_for_runs(3, False)
                    self.assertIn("Could not verify", page.locator("#catalogueNotice").inner_text())
                    self.assertEqual(errors, [])
                    browser.close()
            finally:
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
