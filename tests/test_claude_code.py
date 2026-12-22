import csv
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import claude_code_provider as cc
import benchmark_agent as ba


ROOT = Path(__file__).resolve().parents[1]
MODEL = "claude-sonnet-5-5"
PROMPT = "Přiřaď slovní druh.\nPoužij štítek NOUN."

FAKE_CLAUDE = r"""
import json
import os
from pathlib import Path
import sys
import time

args = sys.argv[1:]
for key in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL",
            "CLAUDE_CODE_USE_VERTEX", "CLAUDE_CODE_EFFORT_LEVEL", "CLAUDE_CODE_EXTRA_BODY"):
    assert key not in os.environ, key
if args == ["--version"]:
    print(os.environ.get("DHAI_TEST_CLAUDE_VERSION", "2.1.330") + " (Claude Code)")
    sys.exit(0)
if args == ["auth", "status"]:
    if os.environ.get("DHAI_TEST_NO_LOGIN"):
        print(json.dumps({"loggedIn": False}))
        sys.exit(1)
    print(json.dumps({"loggedIn": True, "authMethod": "claude.ai", "apiProvider": "firstParty",
                      "subscriptionType": "pro", "email": "private-account@example.test"}))
    sys.exit(0)

assert "--print" in args and "--restricted" in args and "--no-session-persistence" in args
assert args[args.index("--tools") + 1] == ""
assert args[args.index("--disallowedTools") + 1] == "mcp__*"
assert args[args.index("--output-format") + 1] == "stream-json"
if "--input-format" in args:
    assert args[args.index("--input-format") + 1] == "stream-json"
    assert "--system-prompt-file" not in args
    request = json.load(sys.stdin)
    assert request["type"] == "control_request"
    assert request["request"]["subtype"] == "initialize"
    models = [
        {"value": "default", "resolvedModel": "claude-sonnet-5-5"},
        {"value": "sonnet", "resolvedModel": "claude-sonnet-5-5"},
        {"value": "claude-haiku-4-5-20251001"},
        {"value": "opus"},
        {"value": "gateway", "resolvedModel": "custom-endpoint/claude-opus-5-5"},
    ]
    if os.environ.get("DHAI_TEST_NO_MODELS"):
        models = []
    print(json.dumps({"type": "system", "subtype": "init"}))
    print(json.dumps({
        "type": "control_response", "response": {
            "request_id": request["request_id"], "subtype": "success", "response": {
                "models": models, "account": {"email": "private-account@example.test"},
            },
        },
    }))
    sys.exit(0)
model = args[args.index("--model") + 1]
system = Path(args[args.index("--system-prompt-file") + 1]).read_bytes().decode("utf-8")
user = sys.stdin.buffer.read().decode("utf-8")
trace = Path(os.environ["DHAI_TEST_CLAUDE_TRACE"])
first = not trace.exists()
with trace.open("a", encoding="utf-8") as log:
    log.write(json.dumps({"argv": args, "system": system, "user": user, "cwd": os.getcwd()}) + "\n")

mode = os.environ.get("DHAI_TEST_CLAUDE_MODE")
if "hrad" in user and mode == "quota":
    print(json.dumps({"type": "rate_limit_event", "rate_limit_info": {"status": "rejected"}}))
    sys.exit(1)
if "hrad" in user and mode == "auth":
    print(json.dumps({"type": "assistant", "error": "authentication_failed"}))
    sys.exit(1)
if first and mode == "malformed":
    print("{incomplete:")
    sys.exit(0)
if first and mode == "timeout":
    time.sleep(2)
if mode == "fallback":
    model = "claude-opus-5-5"

def answer(payload):
    target = payload["classification_target"]
    response = {"label": "NOUN", "explanation": "A noun.", "confidence": 0.9,
                "node_echo": target["text"], "span_source": target["focus"]}
    if "example_id" in payload:
        response["example_id"] = payload["example_id"]
    return response

if "Now classify these examples:" in user:
    results = json.loads(user.split("Now classify these examples:", 1)[1])
    text = json.dumps({"results": [answer(item) for item in results]})
else:
    payload = json.loads(user.split("Now classify this example:", 1)[1])
    text = json.dumps(answer(payload))
print(json.dumps({"type": "assistant", "parent_tool_use_id": None, "message": {"model": model}}))
print(json.dumps({
    "type": "result", "subtype": "success", "is_error": False, "result": text, "total_cost_usd": 1.0,
    "usage": {"input_tokens": 17, "output_tokens": 9,
              "cache_read_input_tokens": 5, "cache_creation_input_tokens": 3},
    "modelUsage": {model: {"provider": "firstParty", "thinkingTokens": 4}},
}))
"""

BENCHMARK_WITH_FAKE = r"""
import subprocess
import sys
from unittest.mock import patch
from benchmark_agent import main

real_run = subprocess.run
def run_fake(args, **kwargs):
    if args[0] == "fake-claude":
        args = [sys.executable, "-B", sys.argv[1], *args[1:]]
    return real_run(args, **kwargs)

with (
    patch("claude_code_provider.find_claude_code", return_value="fake-claude"),
    patch("claude_code_provider.subprocess.run", side_effect=run_fake),
):
    sys.exit(main(sys.argv[2:]))
"""


class ClaudeCodeSetupTests(unittest.TestCase):
    def test_prefers_npm_native_binary_before_older_executable_on_path(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            npm = root / "npm"
            binary = npm / "node_modules" / "@anthropic-ai" / "claude-code" / "bin" / "claude.exe"
            binary.parent.mkdir(parents=True)
            binary.touch(mode=0o755)
            older = root / "winget" / "claude.exe"
            older.parent.mkdir()
            older.touch(mode=0o755)
            with (
                patch.object(cc, "os", wraps=os) as operating_system,
                patch.object(Path, "home", return_value=root),
                patch.dict(os.environ, {"PATH": os.pathsep.join((str(npm), str(older.parent))),
                                        "APPDATA": directory, "LOCALAPPDATA": directory,
                                        "ProgramFiles": ""}),
            ):
                operating_system.name = "nt"
                self.assertEqual(cc.find_claude_code(), str(binary))

    def test_finds_winget_package_without_launcher_or_path_entry(self):
        with tempfile.TemporaryDirectory() as directory:
            local = Path(directory)
            package = local / "Microsoft" / "WinGet" / "Packages" / f"{cc.WINGET_PACKAGE}_Microsoft.Winget.Source"
            package.mkdir(parents=True)
            executable = package / "claude.exe"
            executable.touch(mode=0o755)
            with (
                patch.object(cc, "os", wraps=os) as platform,
                patch.object(Path, "home", return_value=local),
                patch.dict(os.environ, {"LOCALAPPDATA": directory, "ProgramFiles": "", "PATH": ""}),
            ):
                platform.name = "nt"
                self.assertEqual(cc.find_claude_code(), str(executable))

    def test_windows_setup_continues_when_winget_finds_no_upgrade(self):
        executable = r"C:\Users\test\.local\bin\claude.exe"

        def launch_setup(argv, **kwargs):
            result = subprocess.CompletedProcess(argv, 0x8A15002B if argv[0] == "winget.exe" else 0)
            if kwargs.get("check"):
                result.check_returncode()
            return result

        with (
            patch.object(cc, "os", wraps=os) as platform,
            patch.object(cc, "sys", wraps=sys) as terminal,
            patch.object(cc, "find_claude_code", side_effect=[None, executable]),
            patch.object(cc, "_find_executable", return_value="winget.exe"),
            patch.object(cc, "_confirm", return_value=True),
            patch.object(cc, "_read_cli_version", return_value="2.1.330"),
            patch.object(cc, "_has_subscription", side_effect=[False, True]),
            patch.object(cc.subprocess, "run", side_effect=launch_setup) as launch,
        ):
            platform.name = "nt"
            terminal.stdin.isatty.return_value = True
            terminal.stdout.isatty.return_value = True
            installation = cc.prepare_claude_code(allow_setup=True)
        self.assertEqual(installation.executable, executable)
        self.assertEqual(
            [call.args[0] for call in launch.call_args_list],
            [
                ["winget.exe", "install", "--id", cc.WINGET_PACKAGE, "--exact", "--source", "winget"],
                [executable, "auth", "login"],
            ],
        )

    def test_cancelled_sign_in_stops(self):
        with (
            patch.object(cc, "sys", wraps=sys) as terminal,
            patch.object(cc, "find_claude_code", return_value="claude"),
            patch.object(cc, "_read_cli_version", return_value="2.1.330"),
            patch.object(cc, "_has_subscription", return_value=False),
            patch.object(cc, "_confirm", return_value=False) as confirm,
            patch.object(cc, "_run_setup_command") as launch,
        ):
            terminal.stdin.isatty.return_value = True
            terminal.stdout.isatty.return_value = True
            with self.assertRaisesRegex(cc.ClaudeCodeSetupError, "claude auth login"):
                cc.prepare_claude_code(allow_setup=True)
            confirm.assert_called_once()
            launch.assert_not_called()

    def test_console_login_does_not_pass_paid_subscription_check(self):
        status = {"loggedIn": True, "authMethod": "claude.ai", "apiProvider": "firstParty"}
        with patch.object(cc.subprocess, "run") as run:
            run.return_value = subprocess.CompletedProcess([], 0, json.dumps(status).encode(), b"")
            self.assertFalse(cc._has_subscription("claude", {}, "."))

    def test_update_all_discovers_claude_code_without_prompting(self):
        installation = cc.ClaudeCodeInstallation("claude", "2.1.330", {})
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(ba, "parse_env_file", return_value={}),
            patch.object(ba, "discover_provider_defaults", return_value={}),
            patch.object(cc, "prepare_claude_code", return_value=installation) as prepare,
            patch.object(cc, "fetch_claude_code_models", return_value=[MODEL]),
        ):
            path = Path(directory) / "config_models.js"
            self.assertEqual(ba.update_model_catalog(None, str(path)), 0)
            prepare.assert_called_once_with(allow_setup=False)
            self.assertEqual(ba.load_model_catalog_js(str(path))[cc.PROVIDER]["models"], [MODEL])
            self.assertFalse((path.parent / "config_prices.js").exists())

    def test_update_all_loads_public_suggestions_without_claude_code_installed(self):
        markdown = (
            b"| Claude API ID | `claude-opus-5-5` | `claude-sonnet-5-5` |\n"
            b"| Claude API alias | `sonnet` | `claude-snapshot-latest` |\n"
        )
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(ba, "parse_env_file", return_value={}),
            patch.object(ba, "discover_provider_defaults", return_value={}),
            patch.object(cc, "find_claude_code", return_value=None),
            patch.object(cc.urllib.request, "urlopen", return_value=io.BytesIO(markdown)) as fetch,
        ):
            path = Path(directory) / "config_models.js"
            self.assertEqual(ba.update_model_catalog(None, str(path)), 0)
            entry = ba.load_model_catalog_js(str(path))[cc.PROVIDER]
            self.assertEqual(entry["models"], ["claude-opus-5-5", MODEL])
            self.assertEqual(entry["source"], "public_docs")
            self.assertEqual(fetch.call_args.args[0].full_url, cc.PUBLIC_MODELS_DOC)
            self.assertFalse((path.parent / "config_prices.js").exists())


class ClaudeCodeBenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.fake = self.root / "fake_claude.py"
        self.fake.write_text(FAKE_CLAUDE, encoding="utf-8")
        self.data = self.root / "input.csv"
        self.data.write_text("ID;leftContext;node;rightContext;truth\n1;starý;kůň;běží;NOUN\n2;starý;hrad;stojí;NOUN\n", encoding="utf-8")
        self.output = self.root / "predictions.csv"
        self.trace = self.root / "trace.ndjson"

    def run_benchmark(self, *args, **env):
        return subprocess.run(
            [sys.executable, "-B", "-c", BENCHMARK_WITH_FAKE, str(self.fake), *args],
            cwd=ROOT,
            env={
                **os.environ,
                "DHAIBENCH_DATA_ROOT": str(self.root / "data"),
                "DHAI_TEST_CLAUDE_TRACE": str(self.trace),
                "ANTHROPIC_API_KEY": "unused-test-key",
                "ANTHROPIC_AUTH_TOKEN": "unused-test-token",
                "ANTHROPIC_BASE_URL": "https://example.test",
                "CLAUDE_CODE_USE_VERTEX": "1",
                "CLAUDE_CODE_EFFORT_LEVEL": "low",
                "CLAUDE_CODE_EXTRA_BODY": '{"temperature": 0}',
                **env,
            },
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )

    def run_fresh(self, *args, **env):
        return self.run_benchmark(
            "--provider", cc.PROVIDER, "--model", MODEL, "--effort", "xhigh",
            "--input", str(self.data), "--output", str(self.output), "--system_prompt", PROMPT,
            "--no-confusion_heatmap", "--prompt_log_detail", "compact", *args, **env,
        )

    def read_rows(self):
        with self.output.open(encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle, delimiter=";"))

    def read_trace(self):
        return [json.loads(line) for line in self.trace.read_text(encoding="utf-8").splitlines()]

    def read_metrics(self):
        path, = (self.root / "data" / "metrics").glob("predictions*metrics.json")
        return json.loads(path.read_text(encoding="utf-8"))

    def test_batch_uses_utf8_and_preserves_usage_and_provenance(self):
        result = self.run_fresh("--prompt-batch-size", "2")
        self.assertEqual(result.returncode, 0, result.stderr)
        call, = self.read_trace()
        self.assertTrue(call["system"].startswith(PROMPT + "\n\n"))
        self.assertIn("⟦kůň⟧", call["user"])
        self.assertIn("xhigh", call["argv"])
        self.assertFalse(Path(call["cwd"]).exists())
        first, second = self.read_rows()
        self.assertEqual([first["prediction"], second["prediction"]], ["NOUN", "NOUN"])
        self.assertEqual([first["totalTokens"], second["totalTokens"]], ["34", ""])
        metrics = self.read_metrics()
        self.assertEqual(metrics["model_details"]["provider"], cc.PROVIDER)
        self.assertEqual(metrics["model_details"]["model_observed"], MODEL)
        self.assertEqual(metrics["model_details"]["claude_code_version"], "2.1.330")
        self.assertEqual(metrics["run_config"]["effort"], "xhigh")
        self.assertEqual(metrics["token_usage_totals"]["input_tokens_total"], 25)
        self.assertEqual(metrics["token_usage_totals"]["output_tokens_total"], 9)

    def test_quota_and_auth_stops_save_progress_for_resume(self):
        for mode, reason in (("quota", "quota_or_rate_limit"), ("auth", "claude_code_authentication")):
            with self.subTest(mode=mode):
                result = self.run_fresh(DHAI_TEST_CLAUDE_MODE=mode)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertEqual([row["ID"] for row in self.read_rows()], ["1"])
                self.assertEqual(self.read_metrics()["stop_reason"], reason)
                prior_calls = len(self.read_trace())
                resumed = self.run_benchmark(
                    "--resume", "--output", str(self.output),
                    DHAI_TEST_CLAUDE_VERSION="2.1.331",
                )
                self.assertEqual(resumed.returncode, 0, resumed.stderr)
                self.assertEqual(len(self.read_trace()), prior_calls + 1)
                self.assertEqual([row["ID"] for row in self.read_rows()], ["1", "2"])
                self.assertEqual(
                    self.read_metrics()["model_details"]["claude_code_versions"],
                    ["2.1.330", "2.1.331"],
                )

    def test_model_substitution_stops_without_a_prediction(self):
        result = self.run_fresh(DHAI_TEST_CLAUDE_MODE="fallback")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(len(self.read_trace()), 1)
        self.assertEqual(self.read_rows(), [])
        self.assertEqual(self.read_metrics()["stop_reason"], "claude_code_model_changed")

    def test_malformed_output_and_timeout_can_retry(self):
        for mode in ("malformed", "timeout"):
            with self.subTest(mode=mode):
                self.trace.unlink(missing_ok=True)
                result = self.run_fresh(
                    "--request_timeout_seconds", "1", "--max_retries", "2", "--retry_delay", "0",
                    DHAI_TEST_CLAUDE_MODE=mode,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(len(self.read_trace()), 3)
                self.assertEqual([row["prediction"] for row in self.read_rows()], ["NOUN", "NOUN"])

    def test_unattended_missing_login_and_unsupported_options(self):
        result = self.run_fresh(DHAI_TEST_NO_LOGIN="1")
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("claude auth login", result.stderr)
        self.assertFalse(self.output.exists())
        result = self.run_fresh("--temperature", "0", "--logprobs", "--api_key_var", "ANTHROPIC_API_KEY")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("Unsupported Claude Code controls", result.stderr)
        self.assertFalse(self.trace.exists())

    def test_model_update_caches_resolved_ids_and_preserves_catalog_on_failure(self):
        catalog = self.root / "config_models.js"
        ba.write_model_catalog_js({"requesty": {"models": ["test-model"]}}, str(catalog))
        arguments = [
            "--update-models", "--models-providers", cc.PROVIDER, "--models-output", str(catalog),
            "--no-claude-code-setup",
        ]
        result = self.run_benchmark(*arguments)
        self.assertEqual(result.returncode, 0, result.stderr)
        contents = catalog.read_text(encoding="utf-8")
        payload = ba.load_model_catalog_js(str(catalog))
        self.assertEqual(payload["requesty"]["models"], ["test-model"])
        self.assertEqual(payload[cc.PROVIDER]["models"], [MODEL, "claude-haiku-4-5-20251001"])
        self.assertNotIn("private-account@example.test", contents)
        self.assertFalse(self.trace.exists())
        self.assertFalse((self.root / "config_prices.js").exists())

        failure = self.run_benchmark(*arguments, DHAI_TEST_NO_MODELS="1")
        self.assertEqual(failure.returncode, 1, failure.stderr)
        self.assertIn("no full model IDs", failure.stderr)
        self.assertEqual(catalog.read_text(encoding="utf-8"), contents)


if __name__ == "__main__":
    unittest.main()
