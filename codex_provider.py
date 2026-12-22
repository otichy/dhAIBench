"""Use the official Codex App Server with the user's ChatGPT sign-in."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from itertools import chain
import json
import logging
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from typing import Any, Iterator, Optional


PROVIDER = "codex"
INSTALL_DOCS = "https://learn.chatgpt.com/docs/codex-cli"
WINGET_PACKAGE = "OpenAI.Codex"
WINDOWS_EXECUTABLES = (
    "codex.exe",
    "codex-x86_64-pc-windows-msvc.exe",
    "codex-aarch64-pc-windows-msvc.exe",
)
SIGN_IN_HELP = (
    "Run 'codex login' on the machine running Python and sign in with ChatGPT. "
    "On a remote host use 'codex login --device-auth' under the same user as the benchmark."
)
REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra")
APP_SERVER_CONFIG = {
    "model_provider": '"openai"',
    "chatgpt_base_url": '"https://chatgpt.com/backend-api/"',
    "web_search": '"disabled"',
    "mcp_servers": "{}",
    "plugins": "{}",
    "project_doc_max_bytes": "0",
    "developer_instructions": '""',
    "features.shell_tool": "false",
    "features.shell_snapshot": "false",
    # A model can select Code Mode independently of the shell tool setting.
    "features.code_mode_host": "false",
    "features.apps": "false",
    "features.hooks": "false",
    "features.plugins": "false",
    "features.memories": "false",
    "features.multi_agent": "false",
    "features.multi_agent_v2": "false",
}


class CodexSetupError(RuntimeError):
    """Codex setup or model discovery failed."""


class CodexRunStopped(RuntimeError):
    """A failure that should stop the benchmark without retrying the row."""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


class CodexToolActivityError(RuntimeError):
    """A turn with tool activity that can be retried in a fresh thread."""


@dataclass(frozen=True)
class CodexInstallation:
    executable: str
    version: str
    env: dict[str, str]


@dataclass(frozen=True)
class CodexReply:
    text: str
    model: str
    reasoning_effort: Optional[str]
    usage: dict[str, int]


def is_codex_model_id(value: Any) -> bool:
    return isinstance(value, str) and bool(re.fullmatch(r"[a-z0-9][a-z0-9._-]*", value))


def _find_executable(name: str, extra_dirs: tuple[Path, ...] = ()) -> Optional[str]:
    for entry in (*os.get_exec_path(), *extra_dirs):
        directory = Path(os.path.expandvars(str(entry).strip('"')))
        if directory.is_absolute():
            path = shutil.which(str(directory / name))
            if path:
                return path
    return None


def _find_windows_codex(native_dir: Path) -> Optional[str]:
    winget_roots = tuple(
        Path(base) / suffix / "WinGet"
        for key, suffix in (("LOCALAPPDATA", "Microsoft"), ("LOCALAPPDATA", ""), ("ProgramFiles", ""))
        if (base := os.environ.get(key))
    )
    links = tuple(root / "Links" for root in winget_roots)
    # WinGet can leave the architecture-specific binary in its package directory
    # without creating the codex.exe launcher.
    packages = tuple(
        directory
        for root in winget_roots
        for directory in sorted((root / "Packages").glob(f"{WINGET_PACKAGE}_*"))
    )
    npm_dirs = (Path(os.environ["APPDATA"]) / "npm",) if os.environ.get("APPDATA") else ()
    architecture = "arm64" if platform.machine().lower() in {"arm64", "aarch64"} else "x64"
    target = "aarch64-pc-windows-msvc" if architecture == "arm64" else "x86_64-pc-windows-msvc"
    editor_dirs = tuple(
        directory / "bin" / f"windows-{'aarch64' if architecture == 'arm64' else 'x86_64'}"
        for editor in (".vscode", ".vscode-insiders")
        for directory in sorted((Path.home() / editor / "extensions").glob("openai.chatgpt-*"))
    )
    directories = (
        *os.get_exec_path(), native_dir, *links, *packages, *npm_dirs, *editor_dirs,
    )
    candidates = []
    for entry in directories:
        directory = Path(os.path.expandvars(str(entry).strip('"')))
        if not directory.is_absolute():
            continue
        paths = [directory / name for name in WINDOWS_EXECUTABLES]
        npm_root = directory / "node_modules" / "@openai"
        paths.extend((
            npm_root / "codex" / "vendor" / target / "codex" / "codex.exe",
            npm_root / f"codex-win32-{architecture}" / "vendor" / target / "codex" / "codex.exe",
            npm_root / "codex" / "node_modules" / "@openai" / f"codex-win32-{architecture}"
            / "vendor" / target / "codex" / "codex.exe",
        ))
        for path in paths:
            if path.is_file() and str(path) not in candidates:
                candidates.append(str(path))
    if not candidates:
        return None
    # The npm launcher and an editor can ship very different CLI releases.
    # Choose the newest working native copy without invoking a shell launcher.
    best = candidates[0]
    best_version = (-1, -1, -1, False)
    with tempfile.TemporaryDirectory(prefix="dhaibench-codex-discovery-") as cwd:
        for executable in candidates:
            try:
                version = _read_version(executable, _child_environment(), cwd)
            except (CodexSetupError, OSError, subprocess.TimeoutExpired):
                continue
            parts = re.match(r"(\d+)\.(\d+)\.(\d+)", version)
            if parts:
                rank = (*map(int, parts.groups()), "-" not in version)
                if rank > best_version:
                    best, best_version = executable, rank
    return best


def find_codex() -> Optional[str]:
    native_dir = Path.home() / ".local" / "bin"
    if os.name == "nt":
        return _find_windows_codex(native_dir)
    return _find_executable("codex", (native_dir,))


def _child_environment() -> dict[str, str]:
    # Keep the CLI's existing credential store and prevent API keys, gateway
    # overrides, and settings inherited from a parent Codex session taking over.
    return {
        key: value
        for key, value in os.environ.items()
        if key.upper() == "CODEX_HOME" or not key.upper().startswith(("CODEX_", "OPENAI_"))
    }


def _confirm(prompt: str) -> bool:
    try:
        return input(f"{prompt} [y/N] ").strip().lower() in {"y", "yes"}
    except (EOFError, KeyboardInterrupt):
        return False


def _run_setup_command(argv: list[str], env: dict[str, str], message: str, cwd: str) -> None:
    try:
        subprocess.run(argv, env=env, cwd=cwd, check=True)
    except (OSError, subprocess.CalledProcessError, KeyboardInterrupt):
        raise CodexSetupError(message) from None


def _auth_stop() -> CodexRunStopped:
    return CodexRunStopped("codex_authentication", f"Codex could not use your ChatGPT plan. {SIGN_IN_HELP}")


def _server_error(error: Any) -> RuntimeError:
    if not isinstance(error, dict):
        return RuntimeError("Codex returned an invalid error response.")
    info = error.get("codexErrorInfo") or error.get("data") or error.get("code")
    status = json.dumps(info).lower()
    message = str(error.get("message") or "").lower()
    if re.search(r"usage.?limit|rate.?limit|usagenotincluded|\b429\b", status) or re.search(
        r"usage limit|rate limit|out of credits|insufficient credits|quota exceeded", message
    ):
        return CodexRunStopped("quota_or_rate_limit", "Codex reported a ChatGPT usage limit.")
    if re.search(r"unauthori[sz]ed|\b401\b", status) or re.search(
        r"not logged in|token.*expired|authentication failed", message
    ):
        return _auth_stop()
    if (
        re.search(r"badrequest|sandboxerror|\b403\b", status)
        or info in (-32600, -32601, -32602)
        or re.search(r"model.*(?:not supported|not available|not found)", message)
    ):
        return CodexRunStopped(
            "codex_request_rejected",
            "Codex rejected the request. Check the selected model, reasoning effort, and CLI version.",
        )
    return RuntimeError("Codex did not complete the request.")


class _AppServer:
    """Drive one stdio connection. Server requests cannot authorize tools."""

    def __init__(self, process: subprocess.Popen[str]) -> None:
        self.process = process
        self.request_id = 0

    def send(self, message: dict[str, Any]) -> None:
        assert self.process.stdin is not None
        self.process.stdin.write(json.dumps(message, ensure_ascii=False) + "\n")
        self.process.stdin.flush()

    def receive(self) -> dict[str, Any]:
        assert self.process.stdout is not None
        while True:
            line = self.process.stdout.readline()
            if not line:
                raise RuntimeError("Codex App Server exited before completing the request.")
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                raise RuntimeError("Codex App Server returned an invalid protocol message.") from None
            if not isinstance(event, dict):
                raise RuntimeError("Codex App Server returned an invalid protocol message.")
            if "id" in event and "method" in event:
                self.send({
                    "id": event["id"],
                    "error": {"code": -32601, "message": "Unavailable in benchmark mode"},
                })
                continue
            return event

    def request(
        self,
        method: str,
        params: Optional[dict[str, Any]] = None,
        *,
        notifications: Optional[list[dict[str, Any]]] = None,
    ) -> dict[str, Any]:
        self.request_id += 1
        self.send({"method": method, "id": self.request_id, "params": params or {}})
        while True:
            event = self.receive()
            if event.get("id") != self.request_id:
                if notifications is not None:
                    notifications.append(event)
                continue
            if "error" in event:
                raise _server_error(event["error"])
            result = event.get("result")
            if not isinstance(result, dict):
                raise RuntimeError(f"Codex App Server returned an invalid {method} response.")
            return result

    def has_subscription(self) -> bool:
        account = self.request("account/read", {"refreshToken": False}).get("account")
        return isinstance(account, dict) and account.get("type") == "chatgpt"


@contextmanager
def _app_server(
    installation: CodexInstallation, cwd: str, timeout: Optional[float]
) -> Iterator[_AppServer]:
    argv = [installation.executable, "app-server", "--listen", "stdio://"]
    for key, value in APP_SERVER_CONFIG.items():
        argv.extend(("-c", f"{key}={value}"))
    try:
        process = subprocess.Popen(
            argv, env=installation.env, cwd=cwd,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            encoding="utf-8",
        )
    except OSError:
        raise CodexRunStopped("codex_launch_failed", "Unable to start Codex. Check 'codex --version'.") from None
    timed_out = threading.Event()

    def expire() -> None:
        timed_out.set()
        process.kill()

    with process:
        timer = threading.Timer(timeout, expire) if timeout is not None else None
        if timer is not None:
            timer.start()
        try:
            server = _AppServer(process)
            server.request("initialize", {"clientInfo": {"name": "dhaibench", "version": "1.0"}})
            server.send({"method": "initialized"})
            yield server
        except (RuntimeError, OSError, UnicodeError) as exc:
            if timed_out.is_set():
                raise TimeoutError(f"Codex request timed out after {timeout:g} seconds.") from None
            if not isinstance(exc, RuntimeError):
                raise RuntimeError("Unable to communicate with Codex App Server.") from None
            raise
        finally:
            if timer is not None:
                timer.cancel()
                timer.join()
            if process.poll() is None:
                process.kill()
            # Closing the input pipe after termination can report a broken pipe.
            if process.stdin is not None:
                try:
                    process.stdin.close()
                except BrokenPipeError:
                    pass


def _read_version(executable: str, env: dict[str, str], cwd: str) -> str:
    result = subprocess.run(
        [executable, "--version"], env=env, cwd=cwd, capture_output=True, timeout=15
    )
    match = re.search(rb"(?m)^codex-cli (\d+\.\d+\.\d+(?:[-.a-zA-Z0-9]+)?)\s*$", result.stdout)
    if result.returncode or not match:
        raise CodexSetupError("Unable to read the Codex CLI version. Run 'codex --version'.")
    return match.group(1).decode("ascii")


def _locate_codex(allow_setup: bool, cwd: str) -> CodexInstallation:
    executable = find_codex()
    if not executable:
        winget = _find_executable("winget.exe") if allow_setup and os.name == "nt" else None
        if winget and _confirm("Install Codex CLI with WinGet?"):
            executable = _install_codex_with_winget(winget, cwd)
        else:
            raise CodexSetupError(f"Install Codex CLI on the machine running the benchmark. {INSTALL_DOCS}")
    env = _child_environment()
    return CodexInstallation(executable, _read_version(executable, env, cwd), env)


def _install_codex_with_winget(winget: str, cwd: str) -> str:
    try:
        result = subprocess.run(
            [winget, "install", "--id", WINGET_PACKAGE, "--exact", "--source", "winget"],
            cwd=cwd,
        )
    except (OSError, KeyboardInterrupt):
        raise CodexSetupError(f"WinGet could not finish installing Codex CLI. {INSTALL_DOCS}") from None
    # WinGet can return a nonzero exit code when the current release is already installed.
    if executable := find_codex():
        return executable
    raise CodexSetupError(
        f"WinGet exited with code {result.returncode} and the Codex executable is unavailable. {INSTALL_DOCS}"
    )


def prepare_codex(allow_setup: bool) -> CodexInstallation:
    """Check ChatGPT authentication and offer sign-in in interactive terminals."""
    interactive = allow_setup and sys.stdin.isatty() and sys.stdout.isatty()
    try:
        with tempfile.TemporaryDirectory(prefix="dhaibench-codex-setup-") as cwd:
            installation = _locate_codex(interactive, cwd)
            with _app_server(installation, cwd, 20) as server:
                if server.has_subscription():
                    return installation
            if interactive and _confirm("Launch Codex sign-in with ChatGPT?"):
                _run_setup_command(
                    [installation.executable, "login", "-c", 'forced_login_method="chatgpt"'],
                    installation.env, SIGN_IN_HELP, cwd,
                )
                with _app_server(installation, cwd, 20) as server:
                    if server.has_subscription():
                        return installation
            raise CodexSetupError(SIGN_IN_HELP)
    except CodexSetupError:
        raise
    except (RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
        raise CodexSetupError(
            "Codex setup checks failed. Update Codex CLI and check 'codex login status'."
        ) from exc


def fetch_codex_model_catalog() -> dict[str, Any]:
    """Read the picker's IDs and effort options without starting a model turn."""
    try:
        with tempfile.TemporaryDirectory(prefix="dhaibench-codex-models-") as cwd:
            installation = _locate_codex(False, cwd)
            logging.info("Reading Codex models with version %s at %s.", installation.version, installation.executable)
            with _app_server(installation, cwd, 30) as server:
                signed_in = server.has_subscription()
                cursor = None
                efforts = {}
                while True:
                    payload = server.request("model/list", {"limit": 50, "cursor": cursor, "includeHidden": False})
                    for entry in payload.get("data") or []:
                        if not isinstance(entry, dict):
                            continue
                        model = entry.get("model")
                        if is_codex_model_id(model):
                            efforts[model] = [
                                option["reasoningEffort"]
                                for option in entry.get("supportedReasoningEfforts") or []
                                if isinstance(option, dict) and option.get("reasoningEffort") in REASONING_EFFORTS
                            ]
                    next_cursor = payload.get("nextCursor")
                    if not next_cursor or next_cursor == cursor:
                        break
                    cursor = next_cursor
    except CodexSetupError:
        raise
    except (RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
        raise CodexSetupError("Unable to read the Codex model picker. Update Codex CLI and retry.") from exc
    if not efforts:
        raise CodexSetupError("The Codex picker returned no model IDs.")
    return {
        "models": list(efforts),
        "reasoning_efforts": efforts,
        "source": "codex" if signed_in else "codex_local_catalog",
        "codex_version": installation.version,
    }


def _read_turn(
    server: _AppServer, thread_id: str, turn_id: str, initial_events: list[dict[str, Any]]
) -> tuple[str, dict[str, int]]:
    final_text = ""
    usage = {}
    for event in chain(initial_events, iter(server.receive, None)):
        method = event.get("method")
        params = event.get("params") or {}
        if params.get("threadId") not in (None, thread_id) or params.get("turnId") not in (None, turn_id):
            continue
        if method == "model/rerouted":
            actual_model = params.get("toModel")
            model_name = repr(actual_model) if is_codex_model_id(actual_model) else "another model"
            raise CodexRunStopped("codex_model_changed", f"Codex rerouted the request to {model_name}.")
        if method == "account/updated" and "authMode" in params and params["authMode"] != "chatgpt":
            raise _auth_stop()
        if method == "thread/tokenUsage/updated":
            reported = (params.get("tokenUsage") or {}).get("total") or {}
            for protocol_key, log_key in (
                ("inputTokens", "prompt_tokens"), ("outputTokens", "completion_tokens"),
                ("totalTokens", "total_tokens"), ("cachedInputTokens", "cached_input_tokens"),
                ("reasoningOutputTokens", "reasoning_tokens"),
            ):
                value = reported.get(protocol_key)
                if type(value) is int and value >= 0:
                    usage[log_key] = value
        if method in {"item/started", "item/completed"}:
            item = params.get("item") or {}
            item_type = item.get("type")
            if item_type in {
                "commandExecution", "fileChange", "mcpToolCall", "dynamicToolCall",
                "webSearch", "collabAgentToolCall", "imageGeneration",
            }:
                raise CodexToolActivityError(
                    f"Codex reported tool activity in a benchmark turn ({method}, {item_type})."
                )
            if method == "item/completed" and item_type == "agentMessage" and item.get("phase") != "commentary":
                final_text = item.get("text") or ""
        if method == "error" and not params.get("willRetry"):
            raise _server_error(params.get("error"))
        if method == "turn/completed":
            turn = params.get("turn") or {}
            if turn.get("id") != turn_id:
                continue
            if turn.get("status") != "completed":
                raise _server_error(turn.get("error"))
            if not isinstance(final_text, str) or not final_text.strip():
                raise RuntimeError("Codex returned an empty final response.")
            return final_text, usage
    raise RuntimeError("Codex did not finish the benchmark turn.")


def run_codex(
    installation: CodexInstallation,
    model: str,
    system_prompt: str,
    user_prompt: str,
    reasoning_effort: Optional[str],
    output_schema: dict[str, Any],
    timeout: Optional[float],
) -> CodexReply:
    with tempfile.TemporaryDirectory(prefix="dhaibench-codex-") as cwd:
        with _app_server(installation, cwd, timeout) as server:
            if not server.has_subscription():
                raise _auth_stop()
            thread_params = {
                "cwd": cwd,
                "model": model,
                "modelProvider": "openai",
                "ephemeral": True,
                "approvalPolicy": "never",
                "sandbox": "read-only",
                "personality": "none",
                "baseInstructions": system_prompt,
            }
            if reasoning_effort:
                thread_params["config"] = {"model_reasoning_effort": reasoning_effort}
            result = server.request("thread/start", thread_params)
            if result.get("modelProvider") != "openai":
                raise _auth_stop()
            if result.get("model") != model:
                actual_model = result.get("model")
                model_name = repr(actual_model) if is_codex_model_id(actual_model) else "another model"
                raise CodexRunStopped(
                    "codex_model_changed",
                    f"Codex resolved the requested model {model!r} to {model_name}.",
                )
            thread = result.get("thread") or {}
            sandbox = result.get("sandbox") or {}
            if (
                thread.get("ephemeral") is not True
                or result.get("approvalPolicy") != "never"
                or sandbox.get("type") != "readOnly"
                or sandbox.get("networkAccess") is True
                or result.get("instructionSources")
            ):
                raise CodexRunStopped("codex_request_rejected", "Codex could not start an isolated benchmark thread.")
            resolved_effort = result.get("reasoningEffort")
            if reasoning_effort and resolved_effort != reasoning_effort:
                raise CodexRunStopped("codex_request_rejected", "Codex did not apply the requested reasoning effort.")
            thread_id = thread.get("id")
            if not isinstance(thread_id, str) or not thread_id:
                raise RuntimeError("Codex did not return a thread ID.")
            turn_params = {
                "threadId": thread_id,
                "input": [{"type": "text", "text": user_prompt}],
                "outputSchema": output_schema,
                "serviceTierForTurn": "default",
            }
            if reasoning_effort:
                turn_params["effort"] = reasoning_effort
            notifications: list[dict[str, Any]] = []
            started = server.request("turn/start", turn_params, notifications=notifications)
            turn_id = (started.get("turn") or {}).get("id")
            if not isinstance(turn_id, str) or not turn_id:
                raise RuntimeError("Codex did not return a turn ID.")
            response_text, usage = _read_turn(server, thread_id, turn_id, notifications)
            return CodexReply(response_text, model, resolved_effort, usage)
