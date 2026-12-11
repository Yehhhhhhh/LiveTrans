"""Translation through local AI CLIs, with the CLI process replaced by a fake."""

import asyncio
import io
import json
import os

import pytest

import cli_translate
from translate import TranslateError, Translator


class FakeProc:
    def __init__(self, lines=(), code=0, stderr=b"", stdout=None):
        self.stdout = stdout if stdout is not None else io.BytesIO(
            b"".join((json.dumps(x, ensure_ascii=False) if isinstance(x, dict) else x).encode() + b"\n" for x in lines)
        )
        self.stderr = io.BytesIO(stderr)
        self.stdin = io.BytesIO()
        self.stdin.close = lambda: None  # keep what was written readable
        self.code = code
        self.pid = 4242
        self.killed = False

    def wait(self, timeout=None):
        return self.code

    def poll(self):
        return None if not self.killed else -9


@pytest.fixture
def cli(monkeypatch):
    """Run translations against a fake CLI; returns the list of (argv, stdin) it was started with."""
    calls = []
    state = {"proc": FakeProc()}
    monkeypatch.setattr(cli_translate.shutil, "which", lambda exe: f"C:/bin/{exe}.exe")

    def spawn(argv, stdin_text, cwd):
        assert os.path.isdir(cwd) and not os.listdir(cwd)
        state.setdefault("cwds", []).append(cwd)
        calls.append((argv, stdin_text))
        return state["proc"]

    monkeypatch.setattr(cli_translate, "_spawn", spawn)
    monkeypatch.setattr(cli_translate, "_kill_tree", lambda proc: setattr(proc, "killed", True))
    return calls, state


def translate(provider, config, text="ciao", context=(), glossary=()):
    async def go():
        t = Translator()
        try:
            return await t.translate(provider, config, text, list(context), list(glossary))
        finally:
            await t.close()

    return asyncio.run(go())


def claude_delta(text):
    return {"type": "stream_event", "event": {"type": "content_block_delta", "delta": {"type": "text_delta", "text": text}}}


def test_claude_cli_streams_text_and_passes_model_and_effort(cli):
    calls, state = cli
    state["proc"] = FakeProc([{"type": "system", "subtype": "init"}, claude_delta("你"), claude_delta("好"), {"type": "result", "is_error": False, "result": "你好"}])
    out = translate("claude-cli", {"model": "sonnet", "effort": "low"}, context=[{"src": "prima", "tgt": "第一"}])
    assert out == "你好"
    argv, stdin = calls[0]
    assert argv[0] == "C:/bin/claude.exe"
    assert argv[argv.index("--model") + 1] == "sonnet"
    assert argv[argv.index("--effort") + 1] == "low"
    assert argv[argv.index("--tools") + 1] == ""
    assert "--no-session-persistence" in argv
    assert "同声传译员" in argv[argv.index("--system-prompt") + 1]
    # The text goes through stdin, not the command line.
    assert "ciao" in stdin and "原文：prima" in stdin
    assert not any("ciao" in a for a in argv)


def test_empty_model_and_effort_leave_the_cli_defaults(cli):
    calls, state = cli
    state["proc"] = FakeProc([claude_delta("好")])
    translate("claude-cli", {"model": "", "effort": ""})
    argv, _ = calls[0]
    assert "--model" not in argv and "--effort" not in argv


def test_unknown_effort_is_not_passed(cli):
    calls, state = cli
    state["proc"] = FakeProc([claude_delta("好")])
    translate("claude-cli", {"effort": "turbo; rm -rf"})
    assert "--effort" not in calls[0][0]


def test_model_that_looks_like_an_option_is_refused(cli):
    with pytest.raises(TranslateError, match="模型名无效"):
        translate("claude-cli", {"model": "--dangerously-skip-permissions"})


def test_codex_cli(cli):
    calls, state = cli
    state["proc"] = FakeProc([
        {"type": "thread.started"},
        {"type": "item.completed", "item": {"type": "reasoning", "text": "thinking"}},
        {"type": "item.completed", "item": {"type": "agent_message", "text": "信噪比很低。"}},
        {"type": "turn.completed"},
    ])
    out = translate("codex-cli", {"model": "gpt-6-luna", "effort": "none"})
    assert out == "信噪比很低。"
    argv, stdin = calls[0]
    assert argv[1] == "exec" and argv[-1] == "-"
    assert argv[argv.index("-m") + 1] == "gpt-6-luna"
    assert 'model_reasoning_effort="none"' in argv
    assert "--ephemeral" in argv and "--ignore-user-config" in argv
    assert argv[argv.index("-s") + 1] == "read-only"
    assert stdin.startswith("你是一名专业的同声传译员") and stdin.endswith("ciao")


def test_codex_turn_failed(cli):
    _, state = cli
    state["proc"] = FakeProc([{"type": "turn.failed", "error": {"message": "usage limit reached"}}], code=1)
    with pytest.raises(TranslateError, match="Codex：usage limit reached"):
        translate("codex-cli", {})


def test_agy_cli_prompt_goes_through_stdin_and_tools_are_denied(cli):
    calls, state = cli
    state["proc"] = FakeProc([
        {"event": "init"},
        {"event": "step_update", "step_update": {"step_type": "user_input", "text_delta": "ignored"}},
        {"event": "step_update", "step_update": {"step_type": "agent_response", "text_delta": "那么，"}},
        {"event": "step_update", "step_update": {"step_type": "agent_response", "text_delta": "很低。\n"}},
        {"event": "result", "result": {"status": "SUCCESS", "response": "那么，很低。\n"}},
    ])
    out = translate("agy-cli", {"model": "gemini-4-hydrogen-low"}, text='-allora "x" \\ --model y')
    assert out == "那么，很低。"
    argv, stdin = calls[0]
    assert "-p=" in argv
    assert argv[argv.index("--input-format") + 1] == "stream-json"
    assert argv[argv.index("--model") + 1] == "gemini-4-hydrogen-low"
    assert not any("allora" in a for a in argv)
    msg = json.loads(stdin)
    assert msg["event"] == "user" and msg["message"]["role"] == "user"
    assert msg["message"]["content"].startswith("你是一名专业的同声传译员")
    assert msg["message"]["content"].endswith('-allora "x" \\ --model y')
    deny = json.loads(argv[argv.index("--settings") + 1])["permissions"]["deny"]
    for tool in ("read_file", "view_file", "write_to_file", "run_command", "read_url_content", "call_mcp_tool"):
        assert f"{tool}(*)" in deny
    assert "finish(*)" not in deny


def test_each_call_runs_in_its_own_empty_folder_which_is_removed(cli):
    _, state = cli
    state["proc"] = FakeProc([claude_delta("好")])
    translate("claude-cli", {})
    state["proc"] = FakeProc([claude_delta("好")])
    translate("claude-cli", {})
    first, second = state["cwds"]
    assert first != second
    assert not os.path.exists(first) and not os.path.exists(second)


def test_codex_tools_are_turned_off(cli):
    calls, state = cli
    state["proc"] = FakeProc([{"type": "item.completed", "item": {"type": "agent_message", "text": "好"}}])
    translate("codex-cli", {})
    argv, _ = calls[0]
    assert 'web_search="disabled"' in argv
    for feature in ("apps", "browser_use", "browser_use_external", "image_generation"):
        assert argv[argv.index(feature) - 1] == "--disable"


def test_agy_failed_result(cli):
    _, state = cli
    state["proc"] = FakeProc([{"event": "result", "result": {"status": "ERROR", "error": "quota exhausted"}}])
    with pytest.raises(TranslateError, match="quota exhausted"):
        translate("agy-cli", {})


@pytest.mark.parametrize("model", ["gpt-6 & calc", 'x"y', "a\nb"])
def test_model_with_odd_characters_is_refused(cli, model):
    with pytest.raises(TranslateError, match="模型名无效"):
        translate("codex-cli", {"model": model})


def test_batch_wrapper_is_refused(monkeypatch):
    monkeypatch.setattr(cli_translate.shutil, "which", lambda exe: f"C:/npm/{exe}.CMD")
    with pytest.raises(TranslateError, match="批处理脚本"):
        translate("agy-cli", {})


def test_missing_cli(monkeypatch):
    monkeypatch.setattr(cli_translate.shutil, "which", lambda exe: None)
    with pytest.raises(TranslateError, match="未找到 codex 命令"):
        translate("codex-cli", {})


def test_nonzero_exit_quotes_stderr(cli):
    _, state = cli
    state["proc"] = FakeProc(["not json"], code=2, stderr=b"warning\nError: not logged in\n")
    with pytest.raises(TranslateError, match="Claude Code 退出码 2：warning / Error: not logged in"):
        translate("claude-cli", {})


def test_no_text_is_an_error(cli):
    _, state = cli
    state["proc"] = FakeProc([{"type": "result", "is_error": False}])
    with pytest.raises(TranslateError, match="没有返回译文"):
        translate("claude-cli", {})


def test_claude_error_result(cli):
    _, state = cli
    state["proc"] = FakeProc([{"type": "result", "is_error": True, "result": "Invalid model"}], code=1)
    with pytest.raises(TranslateError, match="Claude Code：Invalid model"):
        translate("claude-cli", {})


def test_timeout_stops_the_cli(cli, monkeypatch):
    _, state = cli
    r, w = os.pipe()  # stdout that never ends
    proc = FakeProc(stdout=os.fdopen(r, "rb"))
    state["proc"] = proc
    monkeypatch.setattr(cli_translate, "CLI_TIMEOUT", 0.2)
    try:
        with pytest.raises(TranslateError, match="超过 0 秒"):
            translate("claude-cli", {})
        assert proc.killed
    finally:
        os.close(w)  # lets the reader thread finish


def test_closing_the_stream_early_stops_the_cli(cli):
    _, state = cli
    proc = FakeProc([claude_delta("你"), claude_delta("好")])
    state["proc"] = proc

    async def go():
        t = Translator()
        gen = t.translate_stream("claude-cli", {}, "ciao", [], [])
        first = await gen.__anext__()
        await gen.aclose()  # the client went away
        await t.close()
        return first

    assert asyncio.run(go()) == "你"
    assert proc.killed
