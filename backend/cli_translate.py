"""Translation through a locally installed AI CLI: Claude Code, Codex CLI or Antigravity (agy).

The CLI runs in non-interactive mode with streamed JSON output. It signs in with its own account
(no API key passes through LiveTrans), runs in an empty folder of its own with as few tools as it
allows, and keeps no session files where it can. The text to translate comes from speech
recognition and is not trusted: it always goes through stdin, never the command line.

All three stay running and take one sentence after another (cli_session): Claude Code and
Antigravity in stream-json mode, Codex CLI as its experimental app server (with a new conversation
every CODEX_THREAD_TURNS sentences and a lean model catalog, to use fewer tokens). When the app server
can't be made safe (see codex_mcp_servers_off), Codex is started for each translation instead
(run_cli, `codex exec`): about 4-5 s per short sentence with gpt-6-luna at effort low (Windows 11,
2026-12-11), process start included.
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
import tomllib
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from pathlib import Path

from translate import TranslateError

# Seconds a translation may take, process start included, before the CLI is stopped.
CLI_TIMEOUT = 90.0
# How much of the CLI's stderr an error message quotes.
STDERR_TAIL = 400

EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")

# Sent to a running CLI whose conversation has grown long (see cli_session).
COMPACT_PROMPT = "/compact 只保留：课程主题、已确定的术语及其译法、说话人的用语习惯。不要保留逐句的原文和译文。"


@dataclass(frozen=True)
class CliProvider:
    name: str  # shown in error messages
    exe: str  # command looked up on PATH
    parse: Callable[[dict], str | None]  # one JSON line -> text delta (None: nothing to show)
    install_hint: str
    # A CLI started once per translation (run_cli): (config, system, user) -> (args, stdin text).
    build: Callable[[dict, str, str], tuple[list[str], str | None]] | None = None
    # A CLI that stays running and takes one message after another (cli_session.CliPool):
    # (config, system) -> (args, protocol for one running process), or None to use build instead.
    session: Callable[[dict, str], tuple[list[str], SessionProtocol] | None] | None = None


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


class SessionUnsafe(TranslateError):
    """The CLI can't be run as a session with the isolation it needs (use run_cli instead)."""


class SessionProtocol:
    """How one running CLI takes messages on stdin and answers on stdout (see cli_session).

    The default: one stream-json line per message, no state (Claude Code, Antigravity)."""

    def __init__(
        self,
        message: Callable[[str], str],
        compact: str,
        turn_end: Callable[[dict], bool],
        parse: Callable[[dict], str | None],
    ):
        self._message = message
        self._compact = compact
        self._turn_end = turn_end
        self._parse = parse
        self.key: tuple = ()  # settings sent over stdin rather than on the command line
        self.waits = False  # True: wait for ready() before the first message, even with no handshake
        self.compacts = True  # False: each sentence starts a new conversation, nothing to compact

    def handshake(self, cwd: str) -> list[str]:
        """Lines to send once the CLI has started; ready() then tells when it has answered."""
        return []

    def ready(self, event: dict) -> bool | str:
        """True once the CLI is ready for messages, False to keep waiting, or a line to send next.
        Raises SessionUnsafe if the CLI must not be used as a session."""
        return True

    def message(self, user: str) -> str:
        return self._message(user)

    def compact(self) -> str:
        return self._compact

    def turn_end(self, event: dict) -> bool:
        return self._turn_end(event)

    def parse(self, event: dict) -> str | None:
        """A text delta, or None; raises TranslateError on an error."""
        return self._parse(event)

    def check(self, event: dict) -> None:
        """Raise TranslateError on an event that means the session must not be used any more."""

    def respond(self, event: dict) -> str | None:
        """The answer to a request from the CLI, if the event is one."""
        return None


def claude_session(config: dict, system: str) -> tuple[list[str], SessionProtocol]:
    # One stream-json user message per line on stdin, one turn each, until stdin closes.
    args = claude_args(config, system) + ["--input-format", "stream-json"]
    proto = SessionProtocol(
        lambda user: claude_message(system, user),
        claude_message("", COMPACT_PROMPT),
        lambda e: e.get("type") == "result",
        parse_claude,
    )
    return args, proto


# Tools in agy's "init" event that are left allowed: they end the turn or wait.
AGY_HARMLESS = frozenset({"finish", "wait", "wait_5_seconds"})


class AgyProtocol(SessionProtocol):
    """agy reports its tools in an "init" event as soon as it starts, before any message. A tool
    LiveTrans doesn't know is not in AGY_TOOLS, so it isn't denied: then the session doesn't start
    (fail closed) and the text never reaches agy."""

    def __init__(self, *args):
        super().__init__(*args)
        self.waits = True

    def ready(self, event: dict) -> bool | str:
        if event.get("event") != "init":
            self.parse(event)  # raises on an error
            return False
        tools = (event.get("init") or {}).get("tools")
        if not isinstance(tools, list) or not all(isinstance(t, str) for t in tools):
            raise TranslateError("Antigravity：无法读取它的工具清单")
        unknown = sorted(set(tools) - set(AGY_TOOLS) - AGY_HARMLESS)
        if unknown:
            raise TranslateError(
                f"Antigravity 有 LiveTrans 不认识的工具（{'、'.join(unknown)}），无法确认已禁用，"
                "为安全不使用；请更新 LiveTrans 或换用别的服务商"
            )
        return True


def agy_session(config: dict, system: str) -> tuple[list[str], SessionProtocol]:
    proto = AgyProtocol(
        lambda user: agy_message(system, user),
        agy_message("", COMPACT_PROMPT),  # no instructions in front, or it isn't a command
        lambda e: e.get("event") == "result",
        parse_agy,
    )
    return agy_args(config), proto


# Codex's app server (experimental): JSON-RPC over stdin/stdout, one thread per process.
# Unlike `codex exec` it has no --ignore-user-config, so the user's config is loaded: the MCP
# servers in ~/.codex/config.toml (mail, calendar...) are switched off one by one by name, the
# other tools by feature flag. Before the thread starts (and with it any MCP server), the config
# Codex ended up with, from every source it reads, is checked (CodexProtocol.verify); if anything
# is left on, Codex runs as `codex exec --ignore-user-config` instead. Should an MCP server start
# anyway, the session is stopped (CodexProtocol.check).
CODEX_FEATURES_OFF = (
    "apps", "browser_use", "browser_use_external", "computer_use", "image_generation", "hooks",
    "plugins", "remote_plugin", "shell_tool", "multi_agent", "in_app_browser", "goals", "memories",
    "view_image",
)
CODEX_MCP_NAME = re.compile(r"^[A-Za-z0-9_-]+$")

# What Codex puts in front of every sentence besides our instructions: tool descriptions, the
# list of skills, multi-agent instructions. With gpt-6-luna that came to about 6,700 input tokens
# a sentence, of which our instructions and the sentence were about 800 (measured 2026-12-12,
# codex-cli 0.174.0). Most of it follows from the model's entry in Codex's model catalog
# ("tool_mode": "code_mode_only" adds an `exec` tool, "multi_agent_version" the sub-agent tools),
# which no feature flag switches off; a catalog of our own without them (codex_lean_catalog), the
# skill list left out and the image viewer off brought it to about 1,700. Set with -c rather than
# --enable/--disable: a key a later Codex doesn't know is ignored with a warning, while an unknown
# --enable stops it from starting.
CODEX_LEAN_OPTIONS = (
    "features.skip_host_skill_discovery=true",  # no list of the user's own skills
    "features.omit_skill_descriptions=true",
    "skills.bundled.enabled=false",
    "include_collaboration_mode_instructions=false",
    "tools.view_image=false",  # it could show the model an image file from this computer
)
# Fields of a model catalog entry that add tools a translation doesn't need, and their values in
# the catalog of our own.
CODEX_LEAN_MODEL = {
    "tool_mode": None,  # "code_mode_only": an `exec` tool
    "multi_agent_version": None,  # sub-agent tools
    "experimental_supported_tools": [],
    "apply_patch_tool_type": None,  # apply_patch (no -c option switches it off; it couldn't write in
    # the read-only sandbox anyway)
}

_lean_catalog: dict = {}  # source path, its mtime and the catalog written from it


def codex_lean_catalog() -> str | None:
    """A copy of Codex's own model catalog (models_cache.json) without the fields in
    CODEX_LEAN_MODEL, for -c model_catalog_json; None if there is no catalog to copy. Only costs
    tokens if missing: the tools it removes have nothing to work with in the session anyway."""
    src = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex") / "models_cache.json"
    try:
        mtime = src.stat().st_mtime
        if _lean_catalog.get("src") == (src, mtime) and Path(_lean_catalog["path"]).is_file():
            return _lean_catalog["path"]
        with open(src, encoding="utf-8") as f:
            models = json.load(f).get("models")
        if not isinstance(models, list) or not models or not all(isinstance(m, dict) for m in models):
            return None
        lean = {"models": [m | CODEX_LEAN_MODEL for m in models]}
        if "dir" not in _lean_catalog:
            # One folder for the backend's lifetime; a stale copy is replaced when Codex updates
            # its catalog.
            _lean_catalog["dir"] = tempfile.TemporaryDirectory(prefix="livetrans-codex-", ignore_cleanup_errors=True)
        path = os.path.join(_lean_catalog["dir"].name, "models.json")
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(lean, f, ensure_ascii=False)
        os.replace(tmp, path)
    except (OSError, ValueError, AttributeError):
        return None
    _lean_catalog.update(src=(src, mtime), path=path)
    return path


def codex_mcp_servers_off() -> list[str] | None:
    """-c options that switch off every MCP server in the user's Codex config; None if that can't
    be done safely (a name that can't be written as a bare key, a config that doesn't parse)."""
    home = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex")
    try:
        with open(home / "config.toml", "rb") as f:
            servers = tomllib.load(f).get("mcp_servers") or {}
    except FileNotFoundError:
        return []
    except (OSError, tomllib.TOMLDecodeError):
        return None
    if not isinstance(servers, dict) or not all(CODEX_MCP_NAME.match(n) for n in servers):
        return None
    return [a for n in servers for a in ("-c", f"mcp_servers.{n}.enabled=false")]


# Sentences per Codex conversation. Measured 2026-12-12 (gpt-6-luna, effort low, six sentences
# each): a sentence in a running conversation took 1.4 s (median), one in a new conversation 2.6 s
# (1.9 s with the conversation started 3 s before); each sentence adds about 115 input tokens to
# the ones after it in the same conversation. Ten: about 2,300 tokens a sentence on average, one
# slower sentence in ten.
CODEX_THREAD_TURNS = 10


class CodexProtocol(SessionProtocol):
    def __init__(self, model: str, effort: str, system: str):
        self.model, self.effort, self.system = model, effort, system
        self.key = (model, effort, system)
        self.waits = True
        # Every CODEX_THREAD_TURNS sentences a new conversation (thread) starts in the same process,
        # in place of compacting: each request carries its own context, so the conversation so far
        # only adds tokens to every sentence (and keeps text injected into one sentence around).
        self.compacts = False
        self.thread_id = ""
        self.cwd = ""
        self._next_id = 0
        self._waiting = 0  # id of the request whose error would end the turn
        self._config_read = 0  # id of the config/read request
        self._thread_start = 0  # id of the latest thread/start request
        self._turns = 0  # turns in the current thread
        self._pending: str | None = None  # the sentence waiting for its new thread

    def _request(self, method: str, params: dict) -> str:
        self._next_id += 1
        self._waiting = self._next_id
        return json.dumps({"jsonrpc": "2.0", "id": self._next_id, "method": method, "params": params}, ensure_ascii=False) + "\n"

    def handshake(self, cwd: str) -> list[str]:
        self.cwd = cwd
        init = self._request("initialize", {"clientInfo": {"name": "livetrans", "version": "1"}})
        initialized = json.dumps({"jsonrpc": "2.0", "method": "initialized"}) + "\n"
        read = self._request("config/read", {"cwd": cwd})
        self._config_read = self._next_id
        return [init, initialized, read]

    @staticmethod
    def verify(config: object) -> str:
        """Why the effective config is not safe to run translations with ("" if it is)."""
        if not isinstance(config, dict):
            return "无法读取配置"
        if config.get("profile"):
            return f"使用了 profile {config.get('profile')}"
        servers = config.get("mcp_servers") or {}
        if not isinstance(servers, dict):
            return "无法读取 MCP 服务器配置"
        on = [n for n, v in servers.items() if not (isinstance(v, dict) and v.get("enabled") is False)]
        if on:
            return "仍启用 MCP 服务器 " + "、".join(map(str, on))
        features = config.get("features")
        if not isinstance(features, dict):
            return "无法读取功能开关"
        on = [f for f in CODEX_FEATURES_OFF if features.get(f) is not False]
        if on:
            return "未能关闭 " + "、".join(on)
        expected = {"web_search": "disabled", "sandbox_mode": "read-only", "approval_policy": "never"}
        wrong = [k for k, v in expected.items() if config.get(k) != v]
        if wrong:
            return "设置未生效：" + "、".join(wrong)
        return ""

    def _start_thread(self) -> str:
        params = {
            "cwd": self.cwd,
            "ephemeral": True,  # keep no session files
            "sandbox": "read-only",
            "approvalPolicy": "never",
            "baseInstructions": self.system,  # in place of Codex's own instructions
        }
        if self.model:
            params["model"] = self.model
        line = self._request("thread/start", params)
        self._thread_start = self._next_id
        return line

    def ready(self, event: dict) -> bool | str:
        self.parse(event)  # raises on an error
        if event.get("id") != self._waiting or "method" in event:
            return False
        result = event.get("result")
        if not isinstance(result, dict):
            raise TranslateError("Codex：无法识别的回应")
        if self._waiting == self._config_read:
            if reason := self.verify(result.get("config")):
                raise SessionUnsafe(f"Codex app-server 不够安全（{reason}）")
            return self._start_thread()
        thread = result.get("thread")
        self.thread_id = thread.get("id") if isinstance(thread, dict) else ""
        if not self.thread_id or not isinstance(self.thread_id, str):
            raise TranslateError("Codex：没有返回会话编号")
        return True

    def _turn(self, user: str) -> str:
        self._turns += 1
        params = {"threadId": self.thread_id, "input": [{"type": "text", "text": user}]}
        if self.effort:
            params["effort"] = self.effort
        return self._request("turn/start", params)

    def message(self, user: str) -> str:
        if self._turns < CODEX_THREAD_TURNS:
            return self._turn(user)
        # The thread is let go (unloaded once unused) and a new one started; respond() sends the
        # sentence once it is there. thread/start is the request whose error ends the turn.
        release = self._request("thread/unsubscribe", {"threadId": self.thread_id})
        self.thread_id = ""
        self._turns = 0
        self._pending = user
        return release + self._start_thread()

    def compact(self) -> str:
        return self._request("thread/compact/start", {"threadId": self.thread_id})

    def turn_end(self, event: dict) -> bool:
        if event.get("method") == "turn/completed":
            return True
        if self._pending is not None:
            # A new thread failed to start: the session has no thread any more, so the turn doesn't
            # end cleanly and the pool stops the process (the next sentence starts a new one).
            return False
        return event.get("id") == self._waiting and "error" in event and "method" not in event

    def parse(self, event: dict) -> str | None:
        method = event.get("method")
        if method == "item/agentMessage/delta":
            return (event.get("params") or {}).get("delta") or None
        if method == "turn/completed":
            turn = (event.get("params") or {}).get("turn") or {}
            if turn.get("status") not in ("completed", None):
                err = turn.get("error")
                if isinstance(err, dict):
                    err = err.get("message")
                raise TranslateError(f"Codex：{str(err or turn.get('status'))[:300]}")
        elif method is None and "error" in event:
            if event.get("id") not in (None, self._waiting):
                return None  # a request nothing waits on (thread/unsubscribe): no matter
            err = event.get("error") or {}
            raise TranslateError(f"Codex：{str(err.get('message') if isinstance(err, dict) else err)[:300]}")
        return None

    def check(self, event: dict) -> None:
        # Every MCP server in the user's config was switched off: one starting means one got past.
        if event.get("method") == "mcpServer/startupStatus/updated":
            name = (event.get("params") or {}).get("name")
            raise TranslateError(f"Codex 启动了 MCP 服务器 {name}，为安全已停止；请检查 ~/.codex/config.toml")

    def respond(self, event: dict) -> str | None:
        if self._pending is not None and event.get("id") == self._thread_start and "result" in event:
            thread = (event.get("result") or {}).get("thread")
            self.thread_id = thread.get("id") if isinstance(thread, dict) else ""
            if not self.thread_id or not isinstance(self.thread_id, str):
                raise TranslateError("Codex：没有返回会话编号")
            user, self._pending = self._pending, None
            return self._turn(user)
        if "id" in event and event.get("method"):
            # Approvals and the like: refuse (with approvals off there should be none).
            reply = {"jsonrpc": "2.0", "id": event["id"], "error": {"code": -32601, "message": "not supported"}}
            return json.dumps(reply) + "\n"
        return None


def codex_session(config: dict, system: str) -> tuple[list[str], SessionProtocol] | None:
    model = _model(config)
    mcp_off = codex_mcp_servers_off()
    if mcp_off is None:
        return None  # `codex exec --ignore-user-config` once per translation instead
    args = ["app-server", "-c", 'web_search="disabled"', "-c", 'sandbox_mode="read-only"', "-c", 'approval_policy="never"']
    for feature in CODEX_FEATURES_OFF:
        args += ["--disable", feature]
    for option in CODEX_LEAN_OPTIONS:
        args += ["-c", option]
    if catalog := codex_lean_catalog():
        args += ["-c", f"model_catalog_json={json.dumps(catalog)}"]  # a TOML string: quotes, \ escaped
    return args + mcp_off, CodexProtocol(model, _effort(config), system)


PROVIDERS: dict[str, CliProvider] = {
    "claude-cli": CliProvider(
        "Claude Code", "claude", parse_claude,
        "未找到 claude 命令，请先安装 Claude Code 并登录",
        session=claude_session,
    ),
    "codex-cli": CliProvider(
        "Codex CLI", "codex", parse_codex,
        "未找到 codex 命令，请先安装 Codex CLI 并登录",
        build=build_codex,
        session=codex_session,
    ),
    "agy-cli": CliProvider(
        "Antigravity", "agy", parse_agy,
        "未找到 agy 命令，请先安装 Antigravity CLI 并登录",
        session=agy_session,
    ),
}


def find_exe(provider: CliProvider) -> str:
    exe = shutil.which(provider.exe)
    if exe is None:
        raise TranslateError(provider.install_hint)
    if sys.platform == "win32" and not exe.lower().endswith(".exe"):
        # Only real executables: a batch wrapper (e.g. from npm) runs through cmd.exe, which would
        # interpret characters on the command line, and .vbs/.js/.com and the like run elsewhere.
        raise TranslateError(f"{provider.name} 不是原生可执行文件（{os.path.basename(exe)}），不支持；请安装原生版本（.exe）")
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
    except (OSError, ValueError) as e:  # ValueError: a NUL in an argument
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

    async def stderr_tail() -> str:
        # The CLI has exited: let the rest of stderr arrive (waited for in a thread, not here).
        await asyncio.to_thread(stderr_thread.join, 1.0)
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
            err = await stderr_tail()
            raise TranslateError(f"{provider.name} 退出码 {code}" + (f"：{err}" if err else ""))
        if not got_text:
            err = await stderr_tail()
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
    except (OSError, ValueError, RuntimeError):
        pass


def _stderr_tail(data: bytes) -> str:
    text = data.decode("utf-8", "replace").strip()
    lines = [ln for ln in text.splitlines() if ln.strip()]
    return " / ".join(lines)[-STDERR_TAIL:]
