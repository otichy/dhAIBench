"""Verify Antigravity CLI integration using its documented streaming protocol."""

import csv
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import antigravity_provider as agy
import benchmark_agent as ba


ROOT = Path(__file__).resolve().parents[1]
MODEL = "gemini-4-hydrogen-medium"
FAKE_AGY = r'''
import json
import os
from pathlib import Path
import sys

assert not any(key in os.environ for key in ("GEMINI_API_KEY", "AGY_ADC_AUTH", "GOOGLE_GEMINI_BASE_URL"))
args = sys.argv[1:]
if args == ["--version"]:
    print("1.5.28")
    sys.exit(0)
if args[0] in {"usage", "models"} and os.environ.get("DHAI_TEST_AGY_MODE") == "signed-out":
    print("Error: Please sign in to view account usage.", file=sys.stderr)
    sys.exit(1)
if args == ["usage", "--json"]:
    print("{}")
    sys.exit(0)
if args == ["models"]:
    print("Gemini 4 Hydrogen (Medium): gemini-4-hydrogen-medium")
    print("Claude Sonnet 5.5 (High): claude-sonnet-5-5-high")
    print("Orchestrator: gemini-pro-orchestrator")
    sys.exit(0)

def flag(name):
    return args[args.index(name) + 1]

assert flag("--input-format") == "stream-json"
assert flag("--output-format") == "stream-json"
assert "--disable-slash-commands" in args
assert flag("--effort") == "medium"
agent = flag("--agent")
model = flag("--model")
instructions = (Path.cwd() / ".agents" / "agents" / agent / "agent.md").read_text(encoding="utf-8")
assert "tools: [finish]\n" in instructions and "Classify the marked word." in instructions
settings = json.loads(Path(flag("--settings")).read_text(encoding="utf-8"))
assert settings["modelProvider"] == "" and settings["toolPermission"] == "strict"
assert "command(*)" in settings["permissions"]["deny"]
schema = json.loads(Path(flag("--json-schema")).read_text(encoding="utf-8"))
request, = [json.loads(line) for line in sys.stdin]
assert request["event"] == "user"
prompt = request["message"]["content"]
with Path(os.environ["DHAI_TEST_AGY_TRACE"]).open("a", encoding="utf-8") as trace:
    trace.write(json.dumps({"user": prompt, "schema": schema}) + "\n")

def event(kind, value):
    print(json.dumps({"event": kind, kind: value}))

mode = os.environ.get("DHAI_TEST_AGY_MODE")
if mode == "quota" and "pony" in prompt:
    event("result", {"status": "ERROR", "error": "RESOURCE_EXHAUSTED: model quota exceeded"})
    sys.exit(1)
if mode == "changed":
    model = "gemini-4-neon-xhigh"
event("init", {"model": model, "agent": agent, "permission_mode": "request-review"})
def prediction(node):
    return {"node_echo": node, "span_source": "node", "label": "noun",
            "confidence": 0.9, "explanation": "Names an animal."}
if "results" in schema["properties"]:
    response = {"results": [
        {"example_id": example_id, **prediction(node)}
        for example_id, node in (("1", "kůň"), ("2", "pony"))
    ]}
else:
    response = prediction("pony" if "pony" in prompt else "kůň")
result = {
    "status": "SUCCESS", "structured_output": response,
    "usage": {"input_tokens": 20, "output_tokens": 10, "total_tokens": 30,
              "cache_read_tokens": 7, "thinking_tokens": 4},
}
if mode == "repeated-text":
    del result["structured_output"]
    result["response"] = "\n".join([json.dumps(response, ensure_ascii=False, indent=2)] * 4)
event("result", result)
'''

BENCHMARK_WITH_AGY = r'''
import subprocess
import sys
from unittest.mock import patch

import antigravity_provider
import benchmark_agent

fake = sys.argv[1]
real_popen = subprocess.Popen
def popen(args, **kwargs):
    if args[0] == fake:
        args = [sys.executable, "-B", *args]
    return real_popen(args, **kwargs)

with patch.object(antigravity_provider, "find_antigravity", return_value=fake):
    with patch.object(subprocess, "Popen", popen):
        sys.exit(benchmark_agent.main(sys.argv[2:]))
'''


class AntigravityCliTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.executable = self.root / "fake_agy.py"
        self.executable.write_text(FAKE_AGY, encoding="utf-8")
        self.source = self.root / "input.csv"
        self.source.write_text(
            "ID;leftContext;node;rightContext;truth\n1;;kůň;;noun\n2;;pony;;noun\n", encoding="utf-8",
        )
        self.output = self.root / "predictions.csv"
        self.trace = self.root / "calls.jsonl"

    def run_cli(self, *args, mode=""):
        return subprocess.run(
            [sys.executable, "-B", "-c", BENCHMARK_WITH_AGY, str(self.executable), *args],
            cwd=ROOT, capture_output=True, encoding="utf-8", errors="replace", timeout=30,
            env={
                **os.environ,
                "DHAIBENCH_DATA_ROOT": str(self.root / "data"),
                "DHAI_TEST_AGY_TRACE": str(self.trace),
                "DHAI_TEST_AGY_MODE": mode,
                "PYTHONIOENCODING": "utf-8",
                "GEMINI_API_KEY": "unused-test-key",
                "AGY_ADC_AUTH": "true",
                "GOOGLE_GEMINI_BASE_URL": "https://example.test",
            },
        )

    def run_fresh(self, *args, mode=""):
        return self.run_cli(
            "--provider", "antigravity", "--model", MODEL, "--effort", "medium",
            "--input", str(self.source), "--output", str(self.output), "--no-antigravity-setup",
            "--system_prompt", "Classify the marked word. Allowed labels include noun and verb.",
            "--no-confusion_heatmap", *args, mode=mode,
        )

    def rows(self):
        with self.output.open(encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle, delimiter=";"))

    def metrics(self):
        path = self.root / "data" / "metrics" / "predictions__metrics.json"
        return json.loads(path.read_text(encoding="utf-8"))

    @unittest.skipUnless(os.name == "nt", "requires Windows Command Prompt")
    def test_windows_installer_launches_google_cmd_script(self):
        directory = self.root / "installer directory"
        directory.mkdir()
        script = b'@echo installed>"installer-ran.txt"\r\n'
        command_prompt = agy._find_executable("cmd.exe")
        self.assertIsNotNone(command_prompt)
        with (
            patch.object(agy.urllib.request, "urlopen", return_value=BytesIO(script)) as download,
            patch.dict(os.environ, {"NoDefaultCurrentDirectoryInExePath": "1"}),
        ):
            agy._install_windows(command_prompt, directory)

        download.assert_called_once_with("https://antigravity.google/cli/install.cmd", timeout=20)
        self.assertEqual((directory / "installer-ran.txt").read_text().strip(), "installed")

    def test_batch_uses_separate_instructions_and_reports_token_usage(self):
        result = self.run_fresh("--prompt-batch-size", "2")
        self.assertEqual(result.returncode, 0, result.stderr)
        call, = [json.loads(line) for line in self.trace.read_text(encoding="utf-8").splitlines()]
        self.assertIn("⟦kůň⟧", call["user"])
        self.assertNotIn("Allowed labels include noun and verb.", call["user"])
        self.assertIn("results", call["schema"]["properties"])
        self.assertEqual([row["prediction"] for row in self.rows()], ["noun", "noun"])
        metrics = self.metrics()
        self.assertEqual(metrics["model_details"]["model_observed"], MODEL)
        self.assertEqual(metrics["model_details"]["antigravity_version"], "1.5.28")
        self.assertEqual(metrics["token_usage_totals"]["cached_input_tokens_total"], 7)
        self.assertEqual(metrics["token_usage_totals"]["thinking_tokens_total"], 4)

    def test_identical_repeated_json_answers_do_not_retry(self):
        result = self.run_fresh(mode="repeated-text")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual([row["prediction"] for row in self.rows()], ["noun", "noun"])
        self.assertEqual(len(self.trace.read_text(encoding="utf-8").splitlines()), 2)

    def test_conflicting_json_answers_are_rejected(self):
        response = '{"label":"noun"}\n{"label":"verb"}'
        with self.assertRaisesRegex(RuntimeError, "conflicting JSON answers"):
            agy._collapse_repeated_json_response(response)

    def test_quota_stop_and_resume_keep_completed_rows(self):
        result = self.run_fresh(mode="quota")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(self.metrics()["stop_reason"], "quota_or_rate_limit")
        self.assertEqual([row["ID"] for row in self.rows()], ["1"])
        result = self.run_cli("--resume", "--output", str(self.output))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual([row["ID"] for row in self.rows()], ["1", "2"])
        self.assertEqual(len(self.trace.read_text(encoding="utf-8").splitlines()), 3)

    def test_substituted_model_stops_without_a_prediction(self):
        result = self.run_fresh(mode="changed")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(self.metrics()["stop_reason"], "antigravity_model_changed")
        self.assertEqual(self.rows(), [])

    def test_signed_out_setup_stops_before_creating_output(self):
        result = self.run_fresh(mode="signed-out")
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("agy login", result.stderr)
        self.assertFalse(self.output.exists())

    def test_update_uses_signed_in_ids_or_public_suggestions(self):
        catalog = self.root / "config_models.js"
        ba.write_model_catalog_js({"codex": {"models": ["gpt-6.2-sol"]}}, str(catalog))
        args = ("--update", "--models-providers", "antigravity", "--models-output", str(catalog))
        result = self.run_cli(*args)
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = ba.load_model_catalog_js(str(catalog))
        self.assertEqual(payload["codex"]["models"], ["gpt-6.2-sol"])
        self.assertEqual(payload["antigravity"]["models"], [MODEL, "claude-sonnet-5-5-high"])
        result = self.run_cli(*args, mode="signed-out")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(ba.load_model_catalog_js(str(catalog))["antigravity"]["source"], "antigravity_public_docs")
        self.assertFalse(self.trace.exists())
        self.assertFalse((self.root / "config_prices.js").exists())
