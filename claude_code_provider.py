"""Use the user's installed Claude Code CLI for subscription-backed completions."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Optional


PROVIDER = "claude-code"
MIN_VERSION = (2, 1, 248)  # First release with --restricted.
INSTALL_DOCS = "https://code.claude.com/docs/en/setup#install-claude-code"
PUBLIC_MODELS_DOC = "https://platform.claude.com/docs/en/models/overview.md"
WINGET_PACKAGE = "Anthropic.ClaudeCode"
PAID_SUBSCRIPTIONS = {"pro", "max", "ultra", "team", "enterprise"}


class ClaudeCodeSetupError(RuntimeError):
    """Claude Code setup or model discovery failed."""


class ClaudeCodeRunStopped(RuntimeError):
    """A failure that should stop the benchmark without retrying the row."""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


@dataclass(frozen=True)
class ClaudeCodeInstallation:
    executable: str
    version: str
    env: dict[str, str]


@dataclass(frozen=True)
class ClaudeCodeReply:
    text: str
    model: str
    usage: dict[str, int]


def is_full_claude_model_id(value: Any) -> bool:
    return (
        isinstance(value, str)
        and bool(re.fullmatch(r"claude-[a-z0-9]+(?:-[a-z0-9]+)*", value))
        and any(character.isdigit() for character in value)
        and not value.endswith("-latest")
    )


def _find_executable(name: str, extra_dirs: tuple[Path, ...] = ()) -> Optional[str]:
    # Search absolute directories. Older Python versions implicitly include the
    # current directory when shutil.which receives a bare name on Windows.
    directories = [Path(os.path.expandvars(entry.strip('"'))) for entry in os.get_exec_path()]
    for directory in (*directories, *extra_dirs):
        if directory.is_absolute():
            path = shutil.which(str(directory / name))
            if path:
                return path
            # npm puts a .cmd/.ps1 launcher on PATH rather than claude.exe.
            # Use its native binary directly, preserving the PATH order.
            if name == "claude.exe":
                binary = directory / "node_modules" / "@anthropic-ai" / "claude-code" / "bin" / name
                if binary.is_file():
                    return str(binary)
    return None


def find_claude_code() -> Optional[str]:
    native_dir = Path.home() / ".local" / "bin"
    if os.name != "nt":
        return _find_executable("claude", (native_dir,))
    winget_roots = tuple(
        Path(base) / suffix / "WinGet"
        for key, suffix in (("LOCALAPPDATA", ""), ("ProgramFiles", ""), ("LOCALAPPDATA", "Microsoft"))
        if (base := os.environ.get(key))
    )
    winget_links = tuple(root / "Links" for root in winget_roots)
    # WinGet can install the executable without creating a launcher in Links.
    winget_packages = tuple(
        directory
        for root in winget_roots
        for directory in sorted((root / "Packages").glob(f"{WINGET_PACKAGE}_*"))
    )
    npm_dirs = (Path(os.environ["APPDATA"]) / "npm",) if os.environ.get("APPDATA") else ()
    return _find_executable("claude.exe", (native_dir, *npm_dirs, *winget_links, *winget_packages))


def _child_environment() -> dict[str, str]:
    # Keep OS, network and profile settings. Discard inputs that can redirect
    # Claude to paid API credentials or alter the requested model configuration.
    env = {
        key: value
        for key, value in os.environ.items()
        if (
            not key.upper().startswith(("ANTHROPIC_", "CLAUDE_CODE_"))
            or key.upper() == "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"
        )
        and key.upper() not in {"MAX_THINKING_TOKENS", "ENABLE_PROMPT_CACHING_1H"}
    }
    if env.get("CLAUDE_CONFIG_DIR"):
        env["CLAUDE_CONFIG_DIR"] = str(Path(env["CLAUDE_CONFIG_DIR"]).expanduser().resolve())
    env.update(
        CLAUDE_CODE_RESTRICTED="1",
        CLAUDE_CODE_DISABLE_CLAUDE_MDS="1",
        CLAUDE_CODE_DISABLE_AUTO_MEMORY="1",
        CLAUDE_CODE_DISABLE_ATTACHMENTS="1",
        CLAUDE_CODE_DISABLE_ULTRATHINK="1",
        CLAUDE_CODE_DISABLE_FAST_MODE="1",
        CLAUDE_CODE_MAX_RETRIES="0",
        DISABLE_AUTOUPDATER="1",
    )
    return env


def _confirm(prompt: str) -> bool:
    try:
        return input(f"{prompt} [y/N] ").strip().lower() in {"y", "yes"}
    except (EOFError, KeyboardInterrupt):
        return False


def _run_setup_command(
    argv: list[str], env: dict[str, str], error: str, *, cwd: Optional[str] = None
) -> None:
    try:
        subprocess.run(argv, env=env, cwd=cwd, check=True)
    except (OSError, subprocess.CalledProcessError, KeyboardInterrupt):
        raise ClaudeCodeSetupError(error) from None


def _install_claude_code_with_winget(winget: str) -> str:
    try:
        result = subprocess.run([winget, "install", "--id", WINGET_PACKAGE, "--exact", "--source", "winget"])
    except (OSError, KeyboardInterrupt):
        raise ClaudeCodeSetupError(f"WinGet could not finish installing Claude Code. See {INSTALL_DOCS}") from None
    # WinGet can return a nonzero exit code when the installed release is current.
    if executable := find_claude_code():
        return executable
    raise ClaudeCodeSetupError(
        f"WinGet exited with code {result.returncode} and the Claude Code executable is unavailable. See {INSTALL_DOCS}"
    )


def _read_cli_version(executable: str, env: dict[str, str], cwd: str) -> str:
    result = subprocess.run(
        [executable, "--version"], env=env, cwd=cwd, capture_output=True, timeout=15
    )
    match = re.search(rb"(?m)^\s*(\d+)\.(\d+)\.(\d+)\b", result.stdout)
    if result.returncode or not match:
        raise ClaudeCodeSetupError("Unable to read the Claude Code version. Run `claude --version`.")
    if tuple(int(part) for part in match.groups()) < MIN_VERSION:
        minimum = ".".join(map(str, MIN_VERSION))
        raise ClaudeCodeSetupError(
            f"Claude Code {minimum} or newer is required. Update Claude Code and rerun. {INSTALL_DOCS}"
        )
    return match.group(0).strip().decode("ascii")


def _has_subscription(executable: str, env: dict[str, str], cwd: str) -> bool:
    result = subprocess.run(
        [executable, "auth", "status"], env=env, cwd=cwd, capture_output=True, timeout=15
    )
    if result.returncode:
        return False
    try:
        status = json.loads(result.stdout)
    except (UnicodeError, json.JSONDecodeError):
        return False
    # This JSON can contain the account's email and organization. Keep it out
    # of logs. A Console login can also use OAuth, so check the plan as well.
    return (
        isinstance(status, dict)
        and status.get("loggedIn") is True
        and status.get("authMethod") == "claude.ai"
        and status.get("apiProvider") == "firstParty"
        and str(status.get("subscriptionType", "")).lower() in PAID_SUBSCRIPTIONS
    )


def prepare_claude_code(allow_setup: bool) -> ClaudeCodeInstallation:
    """Verify the installation and, in an interactive terminal, offer setup."""
    interactive = allow_setup and sys.stdin.isatty() and sys.stdout.isatty()
    executable = find_claude_code()
    if not executable:
        winget = _find_executable("winget.exe") if interactive and os.name == "nt" else None
        if winget and _confirm("Install Claude Code with WinGet?"):
            executable = _install_claude_code_with_winget(winget)
        else:
            raise ClaudeCodeSetupError(
                f"Install Claude Code on the machine running the benchmark, then rerun. {INSTALL_DOCS}"
            )

    env = _child_environment()
    sign_in_help = (
        "Run `claude auth login` in a terminal on this machine and choose your paid "
        "Claude account. For Jupyter, use JupyterLab Terminal or SSH with the same "
        "user and environment as the kernel, then rerun the benchmark."
    )
    try:
        with tempfile.TemporaryDirectory(prefix="dhaibench-claude-setup-") as cwd:
            version = _read_cli_version(executable, env, cwd)
            if not _has_subscription(executable, env, cwd):
                if interactive and _confirm("Launch Claude Code subscription sign-in?"):
                    _run_setup_command([executable, "auth", "login"], env, sign_in_help, cwd=cwd)
                    if _has_subscription(executable, env, cwd):
                        return ClaudeCodeInstallation(executable, version, env)
                raise ClaudeCodeSetupError(f"Unable to verify a Claude subscription. {sign_in_help}")
    except (OSError, subprocess.TimeoutExpired):
        raise ClaudeCodeSetupError(
            "Claude Code did not respond to the setup checks. Check `claude --version` "
            "and `claude auth status` in a terminal and rerun."
        ) from None
    return ClaudeCodeInstallation(executable, version, env)


def _quota_stop(reset_at: Any = None) -> ClaudeCodeRunStopped:
    message = "Claude Code reported a subscription usage limit."
    if isinstance(reset_at, (int, float)) and not isinstance(reset_at, bool):
        try:
            reset = datetime.fromtimestamp(reset_at, timezone.utc).astimezone()
        except (OverflowError, OSError, ValueError):
            pass
        else:
            message += f" Reported reset time is {reset:%Y-%m-%d %H:%M %Z}."
    return ClaudeCodeRunStopped("quota_or_rate_limit", message)


def _auth_stop() -> ClaudeCodeRunStopped:
    return ClaudeCodeRunStopped(
        "claude_code_authentication",
        "Claude Code could not use your subscription. Run `claude auth login` "
        "in a terminal, then resume.",
    )


def _parse_reply(stdout: bytes, stderr: bytes, returncode: int, model: str) -> ClaudeCodeReply:
    message: dict[str, Any] = {}
    result: dict[str, Any] = {}
    error = ""
    malformed = False
    for line in stdout.splitlines():
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except (UnicodeError, json.JSONDecodeError):
            malformed = True
            continue
        if not isinstance(event, dict):
            malformed = True
            continue
        event_type = event.get("type")
        if event_type == "rate_limit_event":
            info = event.get("rate_limit_info")
            if isinstance(info, dict) and info.get("status") == "rejected":
                raise _quota_stop(info.get("resetsAt"))
        elif event_type == "system" and event.get("subtype") == "model_refusal_fallback":
            raise ClaudeCodeRunStopped(
                "claude_code_model_changed", "Claude Code switched to a fallback model."
            )
        elif event_type == "assistant" and event.get("parent_tool_use_id") is None:
            if isinstance(event.get("message"), dict):
                message = event["message"]
            if event.get("error"):
                error = str(event["error"])
        elif event_type == "result":
            result = event

    if error in {"authentication_failed", "oauth_org_not_allowed", "account_on_hold", "cloud_credential_error"}:
        raise _auth_stop()
    if error in {"rate_limit", "billing_error"}:
        raise _quota_stop()
    if error in {"model_not_found", "invalid_request"}:
        raise ClaudeCodeRunStopped(
            "claude_code_request_rejected",
            f"Claude Code rejected model {model!r} or its request settings ({error}).",
        )
    if returncode or error or result.get("is_error") or (result and result.get("subtype") != "success"):
        details = f"{result.get('result', '')} {result.get('errors', '')} {stderr.decode('utf-8', errors='replace')}"
        if not result:
            details += stdout.decode("utf-8", errors="replace")
        details = details.lower()
        if re.search(
            r"not logged in|/login|login (?:has )?expired|login reached its time limit|authentication failed",
            details,
        ):
            raise _auth_stop()
        if re.search(
            r"hit your .*limit|usage limit|rate limit|insufficient (?:credits|balance)|out of usage credits",
            details,
        ):
            raise _quota_stop()
        if "issue with the selected model" in details or "model not found" in details:
            raise ClaudeCodeRunStopped(
                "claude_code_request_rejected", f"Claude Code could not use model {model!r}."
            )
        if "unknown option" in details or "claude code cannot be launched" in details:
            raise ClaudeCodeRunStopped(
                "claude_code_launch_failed",
                "Claude Code could not start the benchmark. Check the CLI version and run from a regular terminal.",
            )
        if error in {"server_error", "overloaded"}:
            raise RuntimeError("Claude Code returned a transient server error.")
        raise RuntimeError(f"Claude Code failed to complete the request (exit status {returncode}).")
    if malformed or not result or not isinstance(result.get("result"), str):
        raise RuntimeError("Claude Code returned a malformed completion response.")

    actual_model = message.get("model")
    if actual_model != model:
        if not isinstance(actual_model, str) or not re.fullmatch(r"[a-zA-Z0-9._-]+", actual_model):
            actual_model = "unreported"
        raise ClaudeCodeRunStopped(
            "claude_code_model_changed",
            f"Claude Code reported model {actual_model!r} for requested model {model!r}. "
            "Use the full model ID available to your subscription.",
        )
    if not result["result"].strip():
        raise RuntimeError("Claude Code returned an empty model response.")

    model_usages = result.get("modelUsage")
    model_usage = model_usages.get(model) if isinstance(model_usages, dict) else None
    if isinstance(model_usage, dict) and model_usage.get("provider") not in {None, "firstParty"}:
        raise _auth_stop()
    raw_usage = result.get("usage") or message.get("usage")
    usage: dict[str, int] = {}
    if isinstance(raw_usage, dict):
        for key in (
            "input_tokens", "output_tokens", "cache_read_input_tokens",
            "cache_creation_input_tokens", "thinking_tokens",
        ):
            value = raw_usage.get(key)
            if type(value) is int and value >= 0:
                usage[key] = value
    if "thinking_tokens" not in usage and isinstance(model_usage, dict):
        thinking = model_usage.get("thinkingTokens")
        if type(thinking) is int and thinking >= 0:
            usage["thinking_tokens"] = thinking
    return ClaudeCodeReply(result["result"], actual_model, usage)


def _restricted_cli_args(directory: Path) -> list[str]:
    settings_path = directory / "settings.json"
    settings_path.write_text('{"disableAllHooks": true}', encoding="utf-8")
    mcp_path = directory / "mcp.json"
    mcp_path.write_text('{"mcpServers": {}}', encoding="utf-8")
    return [
        "--print", "--restricted", "--settings", str(settings_path), "--mcp-config", str(mcp_path),
        "--strict-mcp-config", "--tools", "", "--disallowedTools", "mcp__*",
        "--disable-slash-commands", "--no-chrome", "--no-session-persistence",
        "--output-format", "stream-json", "--verbose",
    ]


def fetch_claude_code_models(installation: ClaudeCodeInstallation) -> list[str]:
    """Read Claude Code's SDK initialization metadata without a model turn."""
    logging.info("Reading Claude Code models with version %s at %s.", installation.version, installation.executable)
    request_id = "dhaibench-models"
    request = {
        "type": "control_request",
        "request_id": request_id,
        "request": {"subtype": "initialize", "hooks": None},
    }
    with tempfile.TemporaryDirectory(prefix="dhaibench-claude-models-") as cwd:
        argv = [
            installation.executable, *_restricted_cli_args(Path(cwd)), "--input-format", "stream-json",
        ]
        try:
            result = subprocess.run(
                argv,
                input=(json.dumps(request) + "\n").encode("utf-8"),
                env=installation.env,
                cwd=cwd,
                capture_output=True,
                timeout=30,
            )
        except (OSError, subprocess.TimeoutExpired):
            raise ClaudeCodeSetupError("Unable to start Claude Code for model discovery.") from None
    if result.returncode:
        raise ClaudeCodeSetupError("Claude Code could not initialize for model discovery.")

    for line in result.stdout.splitlines():
        try:
            event = json.loads(line)
        except (UnicodeError, json.JSONDecodeError):
            continue
        if not isinstance(event, dict) or event.get("type") != "control_response":
            continue
        response = event.get("response")
        if not isinstance(response, dict) or response.get("request_id") != request_id:
            continue
        metadata = response.get("response")
        if response.get("subtype") != "success" or not isinstance(metadata, dict):
            break
        models = metadata.get("models")
        if not isinstance(models, list):
            break
        # The picker may list several aliases for the same model. Keep the
        # resolved ID and avoid writing the account or other initialization data.
        ids = []
        for model in models:
            if isinstance(model, dict):
                model_id = model.get("resolvedModel") or model.get("value")
                if is_full_claude_model_id(model_id):
                    ids.append(model_id)
        if ids:
            return list(dict.fromkeys(ids))
        break
    raise ClaudeCodeSetupError(
        "Claude Code returned no full model IDs. Update Claude Code or check its /model picker."
    )


def fetch_public_claude_models() -> list[str]:
    """Read the published IDs for Anthropic's current Claude models."""
    request = urllib.request.Request(
        PUBLIC_MODELS_DOC,
        headers={"Accept": "text/markdown", "User-Agent": "dhAIBench model catalog"},
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            markdown = response.read().decode("utf-8")
    except (OSError, UnicodeError) as exc:
        raise ClaudeCodeSetupError(f"Unable to read Anthropic's public model catalog. {exc}") from None

    row = re.search(r"^\|[ \t]*Claude API ID[ \t]*\|([^\r\n]+)", markdown, re.MULTILINE)
    if row:
        ids = [cell.strip().strip("`") for cell in row.group(1).split("|")]
        models = [model_id for model_id in ids if is_full_claude_model_id(model_id)]
        if models:
            return list(dict.fromkeys(models))
    raise ClaudeCodeSetupError("Anthropic's public model catalog did not contain full Claude model IDs.")


def fetch_claude_code_model_catalog() -> dict[str, Any]:
    """Prefer a signed-in picker and use public suggestions during setup."""
    try:
        installation = prepare_claude_code(allow_setup=False)
    except ClaudeCodeSetupError:
        return {
            "models": fetch_public_claude_models(),
            "source": "public_docs",
        }
    return {
        "models": fetch_claude_code_models(installation),
        "source": "claude_code",
        "claude_code_version": installation.version,
    }


def run_claude_code(
    installation: ClaudeCodeInstallation,
    model: str,
    system_prompt: str,
    user_prompt: str,
    effort: Optional[str],
    timeout: Optional[float],
) -> ClaudeCodeReply:
    with tempfile.TemporaryDirectory(prefix="dhaibench-claude-") as cwd:
        directory = Path(cwd)
        system_path = directory / "system.txt"
        system_path.write_bytes(system_prompt.encode("utf-8"))
        argv = [
            installation.executable, *_restricted_cli_args(directory),
            "--model", model, "--system-prompt-file", str(system_path),
            "--max-turns", "1",
        ]
        if effort:
            argv.extend(["--effort", effort])
        try:
            result = subprocess.run(
                argv,
                input=user_prompt.encode("utf-8"),
                env=installation.env,
                cwd=cwd,
                capture_output=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            raise TimeoutError(f"Claude Code request timed out after {timeout:g} seconds.") from None
        except OSError:
            raise ClaudeCodeRunStopped(
                "claude_code_launch_failed", "Claude Code could not start. Check `claude --version`."
            ) from None
    return _parse_reply(result.stdout, result.stderr, result.returncode, model)
