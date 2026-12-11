"""Translation through a locally installed AI CLI: Claude Code, Codex CLI or Antigravity (agy).

The CLI runs in non-interactive mode with streamed JSON output. It signs in with its own account
(no API key passes through LiveTrans), runs in an empty folder of its own with as few tools as it
allows, and keeps no session files where it can. The text to translate comes from speech
recognition and is not trusted: it always goes through stdin, never the command line.

Claude Code and Antigravity stay running and take one sentence after another (cli_session).
Codex CLI has no such mode and is started for each translation (run_cli): about 4-5 s per short
sentence with gpt-6-luna at effort low (Windows 11, 2026-12-11), process start included.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass

from translate import TranslateError

# Seconds a translation may take, process start included, before the CLI is stopped.
CLI_TIMEOUT = 90.0
# How much of the CLI's stderr an error message quotes.
STDERR_TAIL = 400

EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")


@dataclass(frozen=True)
class CliProvider:
    name: str  # shown in error messages
    exe: str  # command looked up on PATH
    parse: Callable[[dict], str | None]  # one JSON line -> text delta (None: nothing to show)
    install_hint: str
    # A CLI started once per translation (run_cli): (config, system, user) -> (args, stdin text).
    build: Callable[[dict, str, str], tuple[list[str], str | None]] | None = None
    # A CLI that stays running and takes one message after another (cli_session.CliPool):
    # (config, system) -> args, (system, user) -> one stdin line, and the event that ends a turn.
    session_args: Callable[[dict, str], list[str]] | None = None
    session_message: Callable[[str, str], str] | None = None
    turn_end: Callable[[dict], bool] | None = None


def _effort(config: dict) -> str:
    effort = (config.get("effort") or "").strip()
    return effort if effort in EFFORTS else ""


# Model names and aliases: "sonnet", "claude-sonnet-5-5[1m]", "gpt-6-luna", "gemini-4-neon-low"...
# Passed as one argument (no shell); a leading "-" would be read as an option.
MODEL_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/@\[\]-]*$")


def _model(config: dict) -> str:
    model = (config.get("model") or "").strip()
    if model and not MODEL_NAME.match(model):
        raise TranslateError(f"模型名无效：{model}")
    return model


def claude_args(config: dict, system: str) -> list[str]:
    args = [
        "-p",
        "--output-format", "stream-json",
        "--verbose",  # required by stream-json in print mode
        "--include-partial-messages",
        "--system-prompt", system,
        "--tools", "",  # no tools: the text to translate comes from speech and is not trusted
        "--strict-mcp-config",  # no MCP servers
        "--setting-sources", "",  # no user/project settings, hooks or CLAUDE.md
        "--no-session-persistence",
    ]
    if model := _model(config):
        args += ["--model", model]
    if effort := _effort(config):
        args += ["--effort", effort]
    return args


def claude_session_args(config: dict, system: str) -> list[str]:
    # One stream-json user message per line on stdin, one turn each, until stdin closes.
    return claude_args(config, system) + ["--input-format", "stream-json"]


def claude_message(system: str, user: str) -> str:
    # The system prompt was given at start (--system-prompt).
    return json.dumps({"type": "user", "message": {"role": "user", "content": user}}, ensure_ascii=False) + "\n"


def parse_claude(event: dict) -> str | None:
    kind = event.get("type")
    if kind == "stream_event":
        ev = event.get("event") or {}
        delta = ev.get("delta") or {}
        if ev.get("type") == "content_block_delta" and delta.get("type") == "text_delta":
            return delta.get("text") or None
    elif kind == "result" and event.get("is_error"):
        raise TranslateError(f"Claude Code：{str(event.get('result') or event.get('subtype') or '出错')[:300]}")
    return None


def build_codex(config: dict, system: str, user: str) -> tuple[list[str], str | None]:
    args = [
        "exec",
        "--json",
        "--ephemeral",  # keep no session files
        "--ignore-user-config",  # no MCP servers, plugins or connectors from ~/.codex/config.toml
        "--ignore-rules",
        "--skip-git-repo-check",
        "-s", "read-only",
        "-c", 'approval_policy="never"',
        # Codex can't switch its read-only shell off; the other tools it can.
        "-c", 'web_search="disabled"',
        "--disable", "apps",
        "--disable", "browser_use",
        "--disable", "browser_use_external",
        "--disable", "image_generation",
        "--color", "never",
    ]
    if model := _model(config):
        args += ["-m", model]
    if effort := _effort(config):
        args += ["-c", f'model_reasoning_effort="{effort}"']
    # Codex has no system prompt option: the instructions go first in the one prompt.
    return args + ["-"], f"{system}\n\n{user}"


def parse_codex(event: dict) -> str | None:
    kind = event.get("type")
    if kind == "item.completed":
        item = event.get("item") or {}
        if item.get("type") == "agent_message":
            return item.get("text") or None
        if item.get("type") == "error":
            raise TranslateError(f"Codex：{str(item.get('message') or '出错')[:300]}")
    elif kind in ("turn.failed", "error"):
        err = event.get("error") or {}
        msg = err.get("message") if isinstance(err, dict) else err
        raise TranslateError(f"Codex：{str(msg or event.get('message') or '出错')[:300]}")
    return None


# Antigravity has no switch to turn its tools off, but denies the ones named in "permissions".
# Its tools in agy 1.5.29 (the "init" event lists them); read_file / write_file / edit_file are
# denied as well, as the names it reports when it reads or writes a file. "finish" ends a turn.
# search_web is not affected by the list; with the file tools gone it has nothing local to send.
AGY_TOOLS = (
    "ask_custom_permission ask_permission ask_question browser_click_element browser_drag_pixel_to_pixel "
    "browser_get_dom browser_get_network_request browser_input browser_list_network_requests "
    "browser_mouse_down browser_mouse_up browser_move_mouse browser_press_key browser_refresh_page "
    "browser_resize_window browser_scroll browser_scroll_dom browser_select_option browser_subagent "
    "call_mcp_tool capture_browser_console_logs capture_browser_screenshot click_browser_pixel "
    "command_status define_subagent delete_knowledge execute_browser_javascript find_by_name "
    "generate_image grep_search invoke_subagent list_browser_pages list_dir list_permissions "
    "list_plugin_accounts list_resources manage_inbox manage_subagents manage_task "
    "multi_replace_file_content notebook_edit notebook_execution open_browser_url read_browser_page "
    "read_resource read_url_content replace_file_content run_command run_workflow schedule "
    "search_marketplace search_web sed_file send_command_input send_message view_file write_to_file "
    "read_file write_file edit_file"
).split()
AGY_SETTINGS = json.dumps({"permissions": {"deny": [f"{t}(*)" for t in AGY_TOOLS]}})


def agy_args(config: dict) -> list[str]:
    # Messages go through stdin in stream-json; "-p=" (empty) turns on print mode.
    args = [
        "--input-format", "stream-json",
        "--output-format", "stream-json",
        "-p=",
        "--settings", AGY_SETTINGS,
    ]
    if model := _model(config):
        args += ["--model", model]
    if effort := _effort(config):
        args += ["--effort", effort]
    return args


def agy_message(system: str, user: str) -> str:
    # No system prompt option: the instructions go first in every message.
    content = f"{system}\n\n{user}" if system else user
    message = {"event": "user", "message": {"role": "user", "content": content}}
    return json.dumps(message, ensure_ascii=False) + "\n"


def parse_agy(event: dict) -> str | None:
    kind = event.get("event")
    if kind == "step_update":
        step = event.get("step_update") or {}
        if step.get("step_type") == "agent_response":
            return step.get("text_delta") or None
    elif kind == "result":
        result = event.get("result") or {}
        if result.get("status") not in (None, "SUCCESS"):
            detail = result.get("error") or result.get("response") or result.get("status")
            raise TranslateError(f"Antigravity：{str(detail)[:300]}")
    elif kind == "error":
        err = event.get("error")
        msg = err.get("message") if isinstance(err, dict) else err
        raise TranslateError(f"Antigravity：{str(msg or '出错')[:300]}")
    return None


PROVIDERS: dict[str, CliProvider] = {
    "claude-cli": CliProvider(
        "Claude Code", "claude", parse_claude,
        "未找到 claude 命令，请先安装 Claude Code 并登录",
        session_args=claude_session_args,
        session_message=claude_message,
        turn_end=lambda e: e.get("type") == "result",
    ),
    "codex-cli": CliProvider(
        "Codex CLI", "codex", parse_codex,
        "未找到 codex 命令，请先安装 Codex CLI 并登录",
        build=build_codex,
    ),
    "agy-cli": CliProvider(
        "Antigravity", "agy", parse_agy,
        "未找到 agy 命令，请先安装 Antigravity CLI 并登录",
        session_args=lambda config, system: agy_args(config),
        session_message=agy_message,
        turn_end=lambda e: e.get("event") == "result",
    ),
}


def find_exe(provider: CliProvider) -> str:
    exe = shutil.which(provider.exe)
    if exe is None:
        raise TranslateError(provider.install_hint)
    if exe.lower().endswith((".cmd", ".bat")):
        # A batch wrapper (e.g. from npm) runs through cmd.exe, which would interpret characters
        # of the prompt on the command line: only start real executables.
        raise TranslateError(f"{provider.name} 是批处理脚本（{os.path.basename(exe)}），不支持；请安装原生版本（.exe）")
    return exe


def _kill_tree(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    if sys.platform == "win32":
        # The CLIs may start helper processes; /T stops those too.
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW,
                check=False,
                timeout=5,
            )
        except (OSError, subprocess.TimeoutExpired):
            pass
    try:
        proc.kill()
        proc.wait(timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        pass


def _spawn(argv: list[str], stdin_text: str | None, cwd: str) -> subprocess.Popen:
    """Start the CLI (a seam for tests)."""
    kwargs = {}
    if sys.platform == "win32":
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    return subprocess.Popen(
        argv,
        stdin=subprocess.PIPE if stdin_text is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=cwd,
        **kwargs,
    )


async def run_cli(provider_id: str, config: dict, system: str, user: str) -> AsyncIterator[str]:
    """Start the CLI for one translation (Codex) and yield its text deltas as it streams them."""
    provider = PROVIDERS[provider_id]
    exe = find_exe(provider)
    args, stdin_text = provider.build(config, system, user)

    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()
    stderr_buf = bytearray()
    # A fresh empty folder per call: the CLI sees no project files, and nothing one call might
    # leave there reaches the next.
    workdir = tempfile.TemporaryDirectory(prefix="livetrans-cli-", ignore_cleanup_errors=True)
    try:
        proc = _spawn([exe, *args], stdin_text, workdir.name)
    except OSError as e:
        workdir.cleanup()
        raise TranslateError(f"无法启动 {provider.name}：{e}") from e

    # Pipes are read in threads: this works on any event loop, and stderr can't fill up and
    # block the CLI while stdout is being read.
    def put(item: bytes | None) -> None:
        try:
            loop.call_soon_threadsafe(queue.put_nowait, item)
        except RuntimeError:
            pass  # the event loop has closed: nobody is reading any more

    def read_stdout() -> None:
        try:
            for line in proc.stdout:
                put(line)
        except (OSError, ValueError):
            pass  # the pipe broke (the CLI was stopped)
        finally:
            _close(proc.stdout)
            put(None)

    def read_stderr() -> None:
        try:
            for chunk in iter(lambda: proc.stderr.read(4096), b""):
                stderr_buf.extend(chunk)
                del stderr_buf[: max(0, len(stderr_buf) - 4 * STDERR_TAIL)]
        except (OSError, ValueError):
            pass
        finally:
            _close(proc.stderr)

    def write_stdin() -> None:
        try:
            proc.stdin.write(stdin_text.encode("utf-8"))
        except (OSError, ValueError):
            pass  # the CLI exited early; its exit code and stderr tell why
        finally:
            _close(proc.stdin)

    stderr_thread = threading.Thread(target=read_stderr, daemon=True)
    threads = [threading.Thread(target=read_stdout, daemon=True), stderr_thread]
    if stdin_text is not None:
        threads.append(threading.Thread(target=write_stdin, daemon=True))
    for t in threads:
        t.start()

    def stderr_tail() -> str:
        stderr_thread.join(timeout=1.0)  # the CLI has exited: let the rest of stderr arrive
        return _stderr_tail(bytes(stderr_buf))

    deadline = loop.time() + CLI_TIMEOUT
    got_text = False
    finished = False
    try:
        while True:
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise TranslateError(f"{provider.name} 超过 {int(CLI_TIMEOUT)} 秒没有完成翻译")
            try:
                line = await asyncio.wait_for(queue.get(), remaining)
            except TimeoutError:
                continue  # reported at the top of the loop
            if line is None:
                break
            line = line.decode("utf-8", "replace").strip()
            if not line.startswith("{"):
                continue  # not an event (e.g. a warning printed to stdout)
            try:
                event = json.loads(line)
            except ValueError:
                continue
            delta = provider.parse(event)
            if delta:
                got_text = True
                yield delta
        try:
            code = await asyncio.to_thread(proc.wait, max(0.0, deadline - loop.time()))
        except subprocess.TimeoutExpired as e:
            raise TranslateError(f"{provider.name} 超过 {int(CLI_TIMEOUT)} 秒没有退出") from e
        finished = True
        if code != 0:
            err = stderr_tail()
            raise TranslateError(f"{provider.name} 退出码 {code}" + (f"：{err}" if err else ""))
        if not got_text:
            err = stderr_tail()
            raise TranslateError(f"{provider.name} 没有返回译文" + (f"：{err}" if err else ""))
    finally:
        # Timed out, failed, or the client went away (the generator is closed): stop the CLI.
        if not finished:
            await asyncio.to_thread(_kill_tree, proc)
        # The threads close the pipes they use once the CLI is gone (closing one here could block
        # on a read in progress).
        workdir.cleanup()


def _close(pipe) -> None:
    if pipe is None:
        return
    try:
        pipe.close()
    except (OSError, ValueError):
        pass


def _stderr_tail(data: bytes) -> str:
    text = data.decode("utf-8", "replace").strip()
    lines = [ln for ln in text.splitlines() if ln.strip()]
    return " / ".join(lines)[-STDERR_TAIL:]
