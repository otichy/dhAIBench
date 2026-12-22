"""Exercise the Codex provider through the benchmark CLI without paid turns."""

import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import benchmark_agent as ba
import codex_provider as codex


ROOT = Path(__file__).resolve().parents[1]
MODEL = "gpt-6.2-sol"
FAKE_CODEX = r'''
import json
import os
import sys
import time
from pathlib import Path

assert "OPENAI_API_KEY" not in os.environ
assert "OPENAI_BASE_URL" not in os.environ
assert "CODEX_API_KEY" not in os.environ
if sys.argv[1:] == ["--version"]:
    print("codex-cli 0.176.0")
    sys.exit(0)

assert sys.argv[1:4] == ["app-server", "--listen", "stdio://"]
assert "features.shell_tool=false" in sys.argv
assert "features.code_mode_host=false" in sys.argv
assert "mcp_servers={}" in sys.argv
trace = Path(os.environ["DHAI_TEST_CODEX_TRACE"])

def send(payload):
    print(json.dumps(payload), flush=True)

def notify(method, **params):
    send({"method": method, "params": params})

model = ""
for line in sys.stdin:
    request = json.loads(line)
    method = request["method"]
    params = request.get("params", {})
    if "id" not in request:
        continue
    result = {}
    if method == "account/read":
        result["account"] = (
            {"type": "apiKey"} if os.environ.get("DHAI_TEST_CODEX_API_LOGIN")
            else {"type": "chatgpt", "email": "private-user@example.test"}
        )
    elif method == "model/list":
        entry = {"model": "gpt-6.1-sol" if params.get("cursor") else "gpt-6.2-sol"}
        entry["supportedReasoningEfforts"] = [{"reasoningEffort": "low"}, {"reasoningEffort": "ultra"}]
        result = {"data": [entry], "nextCursor": None if params.get("cursor") else "next"}
    elif method == "thread/start":
        assert params["ephemeral"] is True
        assert params["approvalPolicy"] == "never"
        assert params["sandbox"] == "read-only"
        assert "Classify by part of speech." in params["baseInstructions"]
        model = params["model"]
        result = {
            "model": model, "modelProvider": "openai", "approvalPolicy": "never",
            "thread": {"id": "test-thread", "ephemeral": True},
            "sandbox": {"type": "readOnly", "networkAccess": False},
            "reasoningEffort": params["config"]["model_reasoning_effort"],
        }
    elif method == "turn/start":
        assert params["threadId"] == "test-thread"
        assert params["effort"] == "low"
        assert params["serviceTierForTurn"] == "default"
        text = params["input"][0]["text"]
        schema = params["outputSchema"]["properties"]
        result = {"turn": {"id": "test-turn"}}
        with trace.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"input": text, "schema": schema}) + "\n")
    send({"id": request["id"], "result": result})
    if method != "turn/start":
        continue
    event = {"threadId": "test-thread", "turnId": "test-turn"}
    mode = os.environ.get("DHAI_TEST_CODEX_MODE")
    if mode == "timeout" and len(trace.read_text(encoding="utf-8").splitlines()) == 1:
        time.sleep(3)
    if mode == "quota" and "pony" in text:
        notify("error", **event, willRetry=False, error={"codexErrorInfo": "usageLimitExceeded"})
        continue
    if mode == "rerouted":
        notify("model/rerouted", **event, fromModel=model, toModel="gpt-5.6-luna")
    if mode == "tool-once" and len(trace.read_text(encoding="utf-8").splitlines()) == 1:
        notify("item/started", **event, item={"type": "dynamicToolCall"})
    if (mode == "tool-always" and "kůň" in text) or (mode == "tool-batch" and "results" in schema):
        notify("item/completed", **event, item={"type": "commandExecution"})
    def prediction(node, fields):
        prediction = {"label": "noun", "confidence": 0.9, "node_echo": node, "span_source": "node"}
        if "explanation" in fields:
            prediction["explanation"] = "The marked word names an animal."
        return prediction
    if "results" in schema:
        row_fields = schema["results"]["items"]["properties"]
        payload = {"results": [
            {"example_id": example_id, **prediction(node, row_fields)}
            for example_id, node in (("1", "kůň"), ("2", "pony"))
        ]}
    else:
        payload = prediction("pony" if "pony" in text else "kůň", schema)
    notify("item/completed", **event, item={"type": "agentMessage", "text": json.dumps(payload)})
    notify("thread/tokenUsage/updated", **event, tokenUsage={"total": {
        "inputTokens": 21, "cachedInputTokens": 7, "outputTokens": 9,
        "reasoningOutputTokens": 4, "totalTokens": 30,
    }})
    notify("turn/completed", threadId="test-thread", turn={"id": "test-turn", "status": "completed"})
'''

BENCHMARK_WITH_FAKE = r'''
import subprocess
import sys
from unittest.mock import patch
import benchmark_agent as ba
import codex_provider as codex

fake = sys.argv[1]
original_popen = subprocess.Popen
def popen(args, **kwargs):
    if args[0] == fake:
        args = [sys.executable, "-B", *args]
    return original_popen(args, **kwargs)

with patch.object(codex, "find_codex", return_value=fake), patch.object(subprocess, "Popen", popen):
    sys.exit(ba.main(sys.argv[2:]))
'''


class CodexDiscoveryTests(unittest.TestCase):
    def test_finds_winget_package_without_launcher_or_path_entry(self):
        with tempfile.TemporaryDirectory() as directory:
            local = Path(directory)
            package = local / "Microsoft" / "WinGet" / "Packages" / "OpenAI.Codex_Microsoft.Winget.Source"
            package.mkdir(parents=True)
            executable = package / "codex-x86_64-pc-windows-msvc.exe"
            executable.touch(mode=0o755)
            with (
                patch.object(Path, "home", return_value=local),
                patch.dict(os.environ, {"LOCALAPPDATA": directory, "APPDATA": directory,
                                        "ProgramFiles": "", "PATH": ""}),
            ):
                self.assertEqual(codex._find_windows_codex(local / "bin"), str(executable))

    def test_finds_npm_binary_without_using_shell_launcher(self):
        for layout in ("vendor", "sibling_package", "nested_package"):
            with self.subTest(layout=layout), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                scope = root / "npm" / "node_modules" / "@openai"
                package = {
                    "vendor": scope / "codex",
                    "sibling_package": scope / "codex-win32-x64",
                    "nested_package": scope / "codex" / "node_modules" / "@openai" / "codex-win32-x64",
                }[layout]
                executable = package / "vendor" / "x86_64-pc-windows-msvc" / "codex" / "codex.exe"
                executable.parent.mkdir(parents=True)
                executable.touch(mode=0o755)
                with (
                    patch.object(Path, "home", return_value=root),
                    patch.object(codex.platform, "machine", return_value="AMD64"),
                    patch.object(codex, "_read_version", return_value="0.174.0") as version,
                    patch.dict(os.environ, {"PATH": str(root / "npm"), "APPDATA": directory,
                                            "LOCALAPPDATA": directory, "ProgramFiles": ""}),
                ):
                    self.assertEqual(codex._find_windows_codex(root / "bin"), str(executable))
                    self.assertEqual(version.call_args.args[0], str(executable))

    def test_newer_editor_binary_is_found_without_editor_path_entry(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            older = root / "standalone" / "codex.exe"
            newest = root / ".vscode" / "extensions" / "openai.chatgpt-test" / "bin" / "windows-x86_64" / "codex.exe"
            for path in (older, newest):
                path.parent.mkdir(parents=True)
                path.touch(mode=0o755)
            with (
                patch.object(Path, "home", return_value=root),
                patch.object(codex.platform, "machine", return_value="AMD64"),
                patch.object(codex, "_read_version", side_effect=lambda executable, *_:
                             "0.46.0" if executable == str(older) else "0.179.0-alpha.5.1"),
                patch.dict(os.environ, {"PATH": str(older.parent), "APPDATA": directory,
                                        "LOCALAPPDATA": directory, "ProgramFiles": ""}),
            ):
                self.assertEqual(codex._find_windows_codex(root / "bin"), str(newest))

    def test_winget_rechecks_discovery_when_no_upgrade_is_available(self):
        executable = "installed-codex.exe"
        with (
            patch.object(codex, "find_codex", return_value=executable),
            patch.object(codex.subprocess, "run", return_value=subprocess.CompletedProcess([], 0x8A15002B)),
        ):
            self.assertEqual(codex._install_codex_with_winget("winget.exe", str(ROOT)), executable)


class CodexBenchmarkTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.fake = self.root / "fake_codex.py"
        self.fake.write_text(FAKE_CODEX, encoding="utf-8")
        self.source = self.root / "input.csv"
        self.source.write_text(
            "ID;leftContext;node;rightContext;truth\n1;;kůň;;noun\n2;;pony;;noun\n", encoding="utf-8"
        )
        self.output = self.root / "predictions.csv"
        self.trace = self.root / "calls.jsonl"

    def run_cli(self, *args, **env):
        return subprocess.run(
            [sys.executable, "-B", "-c", BENCHMARK_WITH_FAKE, str(self.fake), *args],
            cwd=ROOT, capture_output=True, encoding="utf-8", errors="replace", timeout=25,
            env={
                **os.environ,
                "DHAIBENCH_DATA_ROOT": str(self.root / "data"),
                "DHAI_TEST_CODEX_TRACE": str(self.trace),
                "PYTHONIOENCODING": "utf-8",
                "CODEX_API_KEY": "unused-test-key",
                "OPENAI_API_KEY": "unused-test-key",
                "OPENAI_BASE_URL": "https://example.test",
                **env,
            },
        )

    def run_fresh(self, *args, **env):
        return self.run_cli(
            "--provider", "codex", "--model", MODEL, "--reasoning_effort", "low",
            "--no-codex-setup", "--input", str(self.source), "--output", str(self.output),
            "--system_prompt", "Classify by part of speech. Allowed labels include noun and verb.",
            "--no-confusion_heatmap", *args, **env,
        )

    def rows(self):
        with self.output.open(encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle, delimiter=";"))

    def metrics(self):
        path, = (self.root / "data" / "metrics").glob("predictions__metrics.json")
        return json.loads(path.read_text(encoding="utf-8"))

    def prompt_log(self):
        path = self.root / "data" / "logs" / "predictions.log"
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

    def test_batch_uses_structured_output_and_retains_usage(self):
        result = self.run_fresh("--prompt-batch-size", "2")
        self.assertEqual(result.returncode, 0, result.stderr)
        call, = [json.loads(line) for line in self.trace.read_text(encoding="utf-8").splitlines()]
        self.assertIn("⟦kůň⟧", call["input"])
        self.assertIn("results", call["schema"])
        self.assertEqual([row["prediction"] for row in self.rows()], ["noun", "noun"])
        metrics = self.metrics()
        self.assertEqual(metrics["model_details"]["model_observed"], MODEL)
        self.assertEqual(metrics["model_details"]["codex_reasoning_efforts"], ["low"])
        self.assertEqual(metrics["token_usage_totals"]["thinking_tokens_total"], 4)

    def test_quota_stop_preserves_rows_and_resume_recovers_provider(self):
        result = self.run_fresh(DHAI_TEST_CODEX_MODE="quota")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual([row["ID"] for row in self.rows()], ["1"])
        self.assertEqual(self.metrics()["stop_reason"], "quota_or_rate_limit")
        result = self.run_cli("--resume", "--output", str(self.output))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual([row["ID"] for row in self.rows()], ["1", "2"])
        self.assertEqual(self.metrics()["model_details"]["provider"], "codex")
        self.assertEqual(len(self.trace.read_text(encoding="utf-8").splitlines()), 3)

    def test_rerouted_turn_stops_without_a_prediction(self):
        result = self.run_fresh(DHAI_TEST_CODEX_MODE="rerouted")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(self.rows(), [])
        self.assertEqual(self.metrics()["stop_reason"], "codex_model_changed")

    def test_timed_out_turn_can_retry(self):
        result = self.run_fresh(
            "--request_timeout_seconds", "1.5", "--max_retries", "2", "--retry_delay", "0",
            DHAI_TEST_CODEX_MODE="timeout",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual([row["ID"] for row in self.rows()], ["1", "2"])
        self.assertEqual(len(self.trace.read_text(encoding="utf-8").splitlines()), 3)

    def test_tool_activity_retries_the_affected_example(self):
        result = self.run_fresh("--max_retries", "2", "--retry_delay", "0", DHAI_TEST_CODEX_MODE="tool-once")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual([row["prediction"] for row in self.rows()], ["noun", "noun"])
        first, second = [record["attempts"] for record in self.prompt_log() if record["record_type"] == "example_result"]
        self.assertEqual([attempt["status"] for attempt in first], ["error", "success"])
        self.assertEqual(first[0]["error_category"], "codex_tool_activity")
        self.assertIn("dynamicToolCall", first[0]["error"])
        self.assertEqual([attempt["status"] for attempt in second], ["success"])

    def test_exhausted_tool_activity_leaves_one_unclassified_row(self):
        result = self.run_fresh(
            "--threads", "2", "--max_retries", "2", "--retry_delay", "0",
            DHAI_TEST_CODEX_MODE="tool-always",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        first, second = self.rows()
        self.assertEqual((first["ID"], first["prediction"], first["confidence"]), ("1", "unclassified", ""))
        self.assertEqual(first["validatorStatus"], "codex_tool_activity")
        self.assertEqual((second["ID"], second["prediction"]), ("2", "noun"))
        self.assertIsNone(self.metrics()["stop_reason"])
        first_log = next(record for record in self.prompt_log() if record.get("example_id") == "1")
        self.assertEqual([attempt["error_category"] for attempt in first_log["attempts"]], ["codex_tool_activity"] * 2)

    def test_exhausted_batch_tool_activity_falls_back_to_individual_rows(self):
        result = self.run_fresh(
            "--prompt-batch-size", "2", "--max_retries", "2", "--retry_delay", "0",
            DHAI_TEST_CODEX_MODE="tool-batch",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual([row["prediction"] for row in self.rows()], ["noun", "noun"])
        batch, = [record for record in self.prompt_log() if record["record_type"] == "batch_result"]
        self.assertEqual([attempt["error_category"] for attempt in batch["attempts"]], ["codex_tool_activity"] * 2)
        self.assertEqual(set(batch["individual_fallbacks"]), {"1", "2"})

    def test_api_login_and_active_sampling_controls_are_rejected(self):
        result = self.run_fresh(DHAI_TEST_CODEX_API_LOGIN="1")
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("codex login", result.stderr)
        self.assertFalse(self.output.exists())
        result = self.run_fresh("--temperature", "0", "--api_key_var", "OPENAI_API_KEY")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("Unsupported Codex controls", result.stderr)
        self.assertFalse(self.trace.exists())

    def test_model_update_merges_catalog_and_reads_efforts_without_turns(self):
        target = self.root / "config_models.js"
        ba.write_model_catalog_js({"openai": {"models": ["test-model"]}}, str(target))
        result = self.run_cli("--update", "--models-providers", "codex", "--models-output", str(target))
        self.assertEqual(result.returncode, 0, result.stderr)
        catalog = ba.load_model_catalog_js(str(target))
        self.assertEqual(catalog["openai"]["models"], ["test-model"])
        self.assertEqual(catalog["codex"]["models"], [MODEL, "gpt-6.1-sol"])
        self.assertEqual(catalog["codex"]["reasoning_efforts"][MODEL], ["low", "ultra"])
        self.assertNotIn("private-user@example.test", target.read_text(encoding="utf-8"))
        self.assertFalse(self.trace.exists())
        self.assertFalse((self.root / "config_prices.js").exists())
