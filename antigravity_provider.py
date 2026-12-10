"""Use the official Antigravity CLI with the user's Google Account."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Optional
import urllib.request


PROVIDER = "antigravity"
INSTALL_DOCS = "https://antigravity.google/docs/getting-started/?tab=cli"
WINDOWS_INSTALLER = "https://antigravity.google/cli/install.cmd"
SIGN_IN_HELP = (
    "Run 'agy login' on the machine running Python and sign in with your Google Account. "
    "On a remote machine use 'agy acp --login' under the same user as the benchmark."
)
MIN_VERSION = (1, 5, 28)
AGENT_NAME = "dhaibench-classifier"
# IDs shown in Google's headless and model selection documentation.
PUBLIC_MODEL_IDS = ("gemini-4-hydrogen-medium", "gemini-4-neon-xhigh")
MODEL_ID = re.compile(r"(?:gemini|claude|gpt-oss)-[a-z0-9]+(?:[.-][a-z0-9]+)*")


class AntigravitySetupError(RuntimeError):
    """Installation, sign-in or model discovery failed."""


class AntigravityRunStopped(RuntimeError):
    """A failure that should stop the benchmark without retrying the row."""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


@dataclass(frozen=True)
class AntigravityInstallation:
    executable: str
    version: str
    env: dict[str, str]


@dataclass(frozen=True)
class AntigravityReply:
    text: str
    model: str
    usage: dict[str, int]


def is_antigravity_model_id(value: Any) -> bool:
    return (
        isinstance(value, str)
        and MODEL_ID.fullmatch(value) is not None
        and "orchestrator" not in value
    )


def _find_executable(name: str, extra_dirs: tuple[Path, ...] = ()) -> Optional[str]:
    for entry in (*os.get_exec_path(), *extra_dirs):
        directory = Path(os.path.expandvars(str(entry).strip('"')))
        if directory.is_absolute() and (executable := shutil.which(str(directory / name))):
            return executable
    return None


def find_antigravity() -> Optional[str]:
    directories = (Path.home() / ".local" / "bin", Path.home() / ".gemini" / "bin")
    if os.name == "nt":
        if local_app_data := os.environ.get("LOCALAPPDATA"):
            directories += (Path(local_app_data) / "agy" / "bin",)
        return _find_executable("agy.exe", directories)
    return _find_executable("agy", directories)


def _child_environment() -> dict[str, str]:
    # Keep the CLI's own account store, while excluding API key, ADC and gateway overrides.
    return {
        key: value
        for key, value in os.environ.items()
        if not key.upper().startswith(("AGY_", "GEMINI_API_", "GOOGLE_CLOUD_", "GOOGLE_GEMINI_", "VERTEX_"))
        and key.upper() not in {
            "GOOGLE_API_KEY", "GOOGLE_APPLICATION_CREDENTIALS", "GOOGLE_GENAI_USE_VERTEXAI",
            "CLOUDSDK_AUTH_ACCESS_TOKEN",
        }
    }


def _confirm(prompt: str) -> bool:
    try:
        return input(f"{prompt} [y/N] ").strip().lower() in {"y", "yes"}
    except (EOFError, KeyboardInterrupt):
        return False


def _install_windows(command_prompt: str, directory: Path) -> None:
    script = directory / "install-agy.cmd"
    try:
        with urllib.request.urlopen(WINDOWS_INSTALLER, timeout=20) as response:
            script.write_bytes(response.read())
        subprocess.run([command_prompt, "/d", "/c", rf".\{script.name}"], cwd=directory, check=True)
    except (OSError, subprocess.CalledProcessError, KeyboardInterrupt):
        raise AntigravitySetupError(f"Antigravity CLI setup did not finish. {INSTALL_DOCS}") from None


def _installation(executable: str, directory: Path) -> AntigravityInstallation:
    env = _child_environment()
    try:
        result = subprocess.run(
            [executable, "--version"], env=env, cwd=directory, capture_output=True, timeout=15,
        )
    except (OSError, subprocess.TimeoutExpired):
        raise AntigravitySetupError("Unable to start Antigravity CLI. Check 'agy --version'.") from None
    match = re.fullmatch(rb"(\d+)\.(\d+)\.(\d+)", result.stdout.strip())
    if result.returncode or match is None:
        raise AntigravitySetupError("Unable to read the Antigravity CLI version. Check 'agy --version'.")
    if tuple(int(part) for part in match.groups()) < MIN_VERSION:
        minimum = ".".join(map(str, MIN_VERSION))
        raise AntigravitySetupError(f"Antigravity CLI {minimum} or newer is required. Run 'agy update'.")
    return AntigravityInstallation(executable, match.group().decode("ascii"), env)


def _is_sign_in_error(message: str) -> bool:
    return bool(re.search(
        r"sign in|not signed in|not logged in|not authenticated|unauthenticated|authentication required|\b401\b",
        message, re.IGNORECASE,
    ))


def _has_account(installation: AntigravityInstallation, directory: Path) -> bool:
    try:
        result = subprocess.run(
            [installation.executable, "usage", "--json"], env=installation.env, cwd=directory,
            capture_output=True, timeout=20,
        )
        if result.returncode and _is_sign_in_error(result.stderr.decode("utf-8", errors="replace")):
            return False
        if not result.returncode and isinstance(json.loads(result.stdout), (dict, list)):
            return True
    except (OSError, subprocess.TimeoutExpired, ValueError):
        pass
    raise AntigravitySetupError("Unable to check Antigravity account usage. Run 'agy usage --json' to diagnose it.")


def prepare_antigravity(allow_setup: bool) -> AntigravityInstallation:
    """Check the official CLI and offer its Google Account sign-in."""
    interactive = allow_setup and sys.stdin.isatty() and sys.stdout.isatty()
    executable = find_antigravity()
    if not executable:
        command_prompt = _find_executable("cmd.exe") if interactive and os.name == "nt" else None
        if command_prompt and _confirm("Install the official Antigravity CLI?"):
            # A process started by the installer can hold its working directory open.
            with tempfile.TemporaryDirectory(prefix="dhaibench-agy-install-", ignore_cleanup_errors=True) as cwd:
                _install_windows(command_prompt, Path(cwd))
            executable = find_antigravity()
        if not executable:
            raise AntigravitySetupError(
                f"Install Antigravity CLI on the machine running the benchmark. {INSTALL_DOCS}"
            )
    with tempfile.TemporaryDirectory(prefix="dhaibench-agy-setup-") as cwd:
        directory = Path(cwd)
        installation = _installation(executable, directory)
        if _has_account(installation, directory):
            return installation
        if interactive and _confirm("Launch Antigravity sign-in with Google?"):
            try:
                subprocess.run([executable, "login"], env=installation.env, cwd=cwd, check=True)
            except (OSError, subprocess.CalledProcessError, KeyboardInterrupt):
                raise AntigravitySetupError(SIGN_IN_HELP) from None
            if _has_account(installation, directory):
                return installation
        raise AntigravitySetupError(SIGN_IN_HELP)


def fetch_antigravity_model_catalog() -> dict[str, Any]:
    """Read account models, with Google's documented examples before sign-in."""
    public = {"models": list(PUBLIC_MODEL_IDS), "source": "antigravity_public_docs"}
    executable = find_antigravity()
    if not executable:
        return public
    with tempfile.TemporaryDirectory(prefix="dhaibench-agy-models-") as cwd:
        installation = _installation(executable, Path(cwd))
        try:
            result = subprocess.run(
                [executable, "models"], env=installation.env, cwd=cwd, capture_output=True, timeout=30,
            )
        except (OSError, subprocess.TimeoutExpired):
            raise AntigravitySetupError("Unable to read the Antigravity model catalog.") from None
    stderr = result.stderr.decode("utf-8", errors="replace")
    if result.returncode and _is_sign_in_error(stderr):
        return public
    if result.returncode:
        raise AntigravitySetupError("Antigravity could not list models. Check 'agy models' in a terminal.")
    text = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", result.stdout.decode("utf-8", errors="replace"))
    candidates = re.findall(rf"(?<![\w./:-])({MODEL_ID.pattern})(?![\w./:-])", text)
    models = list(dict.fromkeys(model for model in candidates if is_antigravity_model_id(model)))
    if not models:
        raise AntigravitySetupError("Antigravity returned no single-model IDs. Check 'agy models' in a terminal.")
    return {"models": models, "source": "antigravity", "antigravity_version": installation.version}


def _stop_or_retry(message: str) -> RuntimeError:
    if _is_sign_in_error(message):
        return AntigravityRunStopped("antigravity_authentication", SIGN_IN_HELP)
    if re.search(r"\b429\b|quota|rate limit|resource_exhausted|out of (?:ai )?credits", message, re.IGNORECASE):
        return AntigravityRunStopped("quota_or_rate_limit", "Antigravity reported a Google Account usage limit.")
    if re.search(r"invalid model|model.*not (?:recognized|supported|available)|invalid.*effort", message, re.IGNORECASE):
        return AntigravityRunStopped(
            "antigravity_request_rejected",
            "Antigravity rejected the selected model or effort. Check 'agy models'.",
        )
    if re.search(r"unknown (?:flag|agent)|agent.*not found|permission", message, re.IGNORECASE):
        return AntigravityRunStopped(
            "antigravity_request_rejected", "Antigravity could not start the restricted classification session."
        )
    return RuntimeError("Antigravity did not complete the classification request.")


def _collapse_repeated_json_response(text: str) -> str:
    """Recover a single answer when schema retries repeat the same JSON object."""
    decoder = json.JSONDecoder()
    content = text.strip()
    try:
        answer, end = decoder.raw_decode(content)
        remaining = content[end:].lstrip()
        if not isinstance(answer, dict) or not remaining.startswith("{"):
            return text
        while remaining:
            repeated, next_end = decoder.raw_decode(remaining)
            if repeated != answer:
                raise RuntimeError("Antigravity returned conflicting JSON answers for one classification request.")
            remaining = remaining[next_end:].lstrip()
    except json.JSONDecodeError:
        return text
    return content[:end]


def _parse_reply(stdout: bytes, stderr: bytes, returncode: int, model: str) -> AntigravityReply:
    configuration: dict[str, Any] = {}
    result: dict[str, Any] = {}
    for line in stdout.splitlines():
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except (UnicodeError, ValueError):
            if returncode:
                continue
            raise RuntimeError("Antigravity returned malformed JSON events.") from None
        if not isinstance(event, dict):
            continue
        if event.get("event") == "init" and isinstance(event.get("init"), dict):
            configuration = event["init"]
        elif event.get("event") == "step_update":
            step = event.get("step_update")
            if isinstance(step, dict) and step.get("step_type") == "tool":
                raise AntigravityRunStopped(
                    "antigravity_tool_activity", "Antigravity attempted tool use in a classification session."
                )
        elif event.get("event") == "result" and isinstance(event.get("result"), dict):
            if result:
                raise RuntimeError("Antigravity returned more than one result for a single request.")
            result = event["result"]
    if returncode or result.get("status") != "SUCCESS":
        raise _stop_or_retry(f"{result.get('error', '')}\n{stderr.decode('utf-8', errors='replace')}")
    if configuration.get("model") != model:
        raise AntigravityRunStopped("antigravity_model_changed", "Antigravity reported a different model configuration.")
    if configuration.get("agent") != AGENT_NAME or configuration.get("permission_mode") == "always-proceed":
        raise AntigravityRunStopped(
            "antigravity_request_rejected", "Antigravity did not use the restricted classification agent."
        )
    structured = result.get("structured_output")
    if isinstance(structured, dict):
        text = json.dumps(structured, ensure_ascii=False)
    else:
        response = result.get("response")
        if not isinstance(response, str) or not response.strip():
            raise RuntimeError("Antigravity returned an empty final response.")
        text = _collapse_repeated_json_response(response)
    raw_usage = result.get("usage")
    usage = {
        key: value
        for key, value in (raw_usage.items() if isinstance(raw_usage, dict) else [])
        if key in {"input_tokens", "output_tokens", "thinking_tokens", "cache_read_tokens", "total_tokens"}
        and type(value) is int and value >= 0
    }
    return AntigravityReply(text, model, usage)


def run_antigravity(
    installation: AntigravityInstallation,
    model: str,
    system_prompt: str,
    user_prompt: str,
    effort: Optional[str],
    output_schema: dict[str, Any],
    timeout: Optional[float],
) -> AntigravityReply:
    with tempfile.TemporaryDirectory(prefix="dhaibench-agy-") as cwd:
        path = Path(cwd)
        agent = path / ".agents" / "agents" / AGENT_NAME / "agent.md"
        agent.parent.mkdir(parents=True)
        # The CLI submits schema-conforming output through its built-in finish tool.
        agent.write_text(
            f"---\nname: {AGENT_NAME}\ndescription: Classify a marked text span.\n"
            "tools: [finish]\nskills: []\nmainAgent: true\nsubagent: false\n---\n\n"
            + system_prompt,
            encoding="utf-8",
        )
        settings = path / "settings.json"
        settings.write_text(json.dumps({
            "agentMode": "",
            "modelProvider": "",
            "toolPermission": "strict",
            "permissions": {
                "deny": [
                    "command(*)", "read_file(*)", "write_file(*)",
                    "read_url(*)", "execute_url(*)", "mcp(*)",
                ],
            },
        }), encoding="utf-8")
        schema = path / "response.json"
        schema.write_text(json.dumps(output_schema), encoding="utf-8")
        argv = [
            installation.executable, "--input-format", "stream-json", "--output-format", "stream-json",
            "--agent", AGENT_NAME, "--model", model, "--sandbox",
            "--settings", str(settings), "--json-schema", str(schema), "--disable-slash-commands",
            "--log-file", str(path / "agy.log"),
        ]
        if effort:
            argv.extend(("--effort", effort))
        event = {"event": "user", "message": {"content": user_prompt}}
        try:
            result = subprocess.run(
                argv, input=(json.dumps(event, ensure_ascii=False) + "\n").encode("utf-8"),
                env=installation.env, cwd=cwd, capture_output=True, timeout=timeout,
            )
        except subprocess.TimeoutExpired as exc:
            error = _stop_or_retry((exc.stderr or b"").decode("utf-8", errors="replace"))
            if isinstance(error, AntigravityRunStopped):
                raise error from None
            raise TimeoutError(f"Antigravity request timed out after {timeout:g} seconds.") from None
        except OSError:
            raise AntigravityRunStopped(
                "antigravity_launch_failed", "Unable to start Antigravity CLI. Check 'agy --version'."
            ) from None
    return _parse_reply(result.stdout, result.stderr, result.returncode, model)
