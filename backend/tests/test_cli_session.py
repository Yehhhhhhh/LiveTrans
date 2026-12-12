"""Claude Code and Antigravity kept running between translations, with the CLI replaced by a fake."""

import asyncio
import io
import json
import os
import threading

import pytest

import cli_session
import cli_translate
from translate import TranslateError, Translator


def claude_delta(text):
    return {"type": "stream_event", "event": {"type": "content_block_delta", "delta": {"type": "text_delta", "text": text}}}


def claude_reply(*parts):
    return [{"type": "system", "subtype": "init"}, *map(claude_delta, parts), {"type": "result", "is_error": False}]


def agy_init(tools=None):
    tools = sorted(cli_translate.AGY_TOOLS) + sorted(cli_translate.AGY_HARMLESS) if tools is None else tools
    return {"event": "init", "conversation_id": "c1", "init": {"model": "m", "tools": tools}}


def agy_reply(*parts):
    steps = [{"event": "step_update", "step_update": {"step_type": "agent_response", "text_delta": p}} for p in parts]
    return [*steps, {"event": "result", "result": {"status": "SUCCESS"}}]


class FakeCli:
    """A running CLI: each stdin line is a message; reply(message, process) gives the events to
    print for it (None: exit)."""

    def __init__(self, reply, stderr=b""):
        self.reply = reply
        r, w = os.pipe()
        self.stdout = os.fdopen(r, "rb")
        self._out = os.fdopen(w, "wb")
        self.stderr = io.BytesIO(stderr)
        self.stdin = self
        self.messages = []
        self.code = None
        self.pid = 4242
        self.killed = False
        self._lock = threading.Lock()

    # stdin
    def write(self, data):
        if self.code is not None:
            raise BrokenPipeError
        for line in data.decode("utf-8").splitlines():
            msg = json.loads(line)
            self.messages.append(msg)
            events = self.reply(msg, self)
            if events is None:
                self.exit(1)
                return
            self.emit(events)

    def flush(self):
        pass

    def close(self):
        self.exit(0)

    def emit(self, events):
        with self._lock:
            if self.code is None:
                self._out.write(b"".join(json.dumps(e, ensure_ascii=False).encode() + b"\n" for e in events))
                self._out.flush()

    def exit(self, code):
        with self._lock:
            if self.code is None:
                self.code = code
                self._out.close()

    def poll(self):
        return self.code

    def wait(self, timeout=None):
        return self.code


def text_of(msg):
    return msg["message"]["content"]


@pytest.fixture
def cli(monkeypatch):
    """Fake CLIs: state["reply"] answers messages; returns (spawned FakeClis, argv list, state)."""
    procs, argvs = [], []
    state = {"reply": lambda msg, proc: claude_reply("你好"), "cwds": []}
    monkeypatch.setattr(cli_translate.shutil, "which", lambda exe: f"C:/bin/{exe}.exe")

    def spawn(argv, stdin_text, cwd):
        assert stdin_text == ""  # stdin stays open for the messages
        assert os.path.isdir(cwd) and not os.listdir(cwd)
        state["cwds"].append(cwd)
        argvs.append(argv)
        proc = FakeCli(lambda msg, p: state["reply"](msg, p), state.get("stderr", b""))
        procs.append(proc)
        if argv[0].endswith("agy.exe"):  # agy reports its tools as soon as it starts
            proc.emit([state.get("agy_init", agy_init())])
        return proc

    def kill(proc):
        proc.killed = True
        proc.exit(-9)

    monkeypatch.setattr(cli_translate, "_spawn", spawn)
    monkeypatch.setattr(cli_translate, "_kill_tree", kill)
    return procs, argvs, state


def run(coro_fn):
    """Run coro_fn(translator) with a Translator that is closed afterwards."""

    async def go():
        t = Translator()
        try:
            return await coro_fn(t)
        finally:
            await t.close()

    return asyncio.run(go())


def tr(t, provider="claude-cli", config=None, text="ciao", context=()):
    return t.translate(provider, config or {}, text, list(context), [])


def test_claude_session_args_and_message(cli):
    procs, argvs, _ = cli
    out = run(lambda t: tr(t, config={"model": "sonnet", "effort": "low"}, text='-x "y"', context=[{"src": "prima", "tgt": "第一"}]))
    assert out == "你好"
    argv = argvs[0]
    assert argv[0] == "C:/bin/claude.exe"
    assert argv[argv.index("--input-format") + 1] == "stream-json"
    assert argv[argv.index("--output-format") + 1] == "stream-json"
    assert argv[argv.index("--model") + 1] == "sonnet"
    assert argv[argv.index("--effort") + 1] == "low"
    assert argv[argv.index("--tools") + 1] == ""
    assert "--no-session-persistence" in argv
    assert "同声传译员" in argv[argv.index("--system-prompt") + 1]
    msg = procs[0].messages[0]
    assert msg["type"] == "user" and msg["message"]["role"] == "user"
    assert text_of(msg).endswith('-x "y"') and "原文：prima" in text_of(msg)
    assert not any("-x \"y\"" in a for a in argv)


def test_one_process_serves_one_translation_after_another(cli):
    procs, _, state = cli
    state["reply"] = lambda msg, p: claude_reply("译文", str(len(p.messages)))

    async def go(t):
        return [await tr(t, text="uno"), await tr(t, text="due"), await tr(t, text="tre")]

    assert run(go) == ["译文1", "译文2", "译文3"]
    assert len(procs) == 1
    assert [text_of(m)[-3:] for m in procs[0].messages] == ["uno", "due", "tre"]


def test_agy_session(cli):
    procs, argvs, state = cli
    state["reply"] = lambda msg, p: agy_reply("那么，", "很低。\n")
    out = run(lambda t: tr(t, "agy-cli", {"model": "gemini-4-hydrogen-low"}, text="-allora --model y"))
    assert out == "那么，很低。"
    argv = argvs[0]
    assert argv[0] == "C:/bin/agy.exe"
    assert "-p=" in argv and "--print-timeout" not in argv
    assert argv[argv.index("--input-format") + 1] == "stream-json"
    assert argv[argv.index("--model") + 1] == "gemini-4-hydrogen-low"
    assert not any("allora" in a for a in argv)
    deny = json.loads(argv[argv.index("--settings") + 1])["permissions"]["deny"]
    for tool in ("read_file", "view_file", "write_to_file", "run_command", "read_url_content", "call_mcp_tool"):
        assert f"{tool}(*)" in deny
    assert "finish(*)" not in deny
    msg = procs[0].messages[0]
    assert msg["event"] == "user" and msg["message"]["role"] == "user"
    assert text_of(msg).startswith("你是一名专业的同声传译员") and text_of(msg).endswith("-allora --model y")


def test_parallel_translations_get_sessions_of_their_own(cli, monkeypatch):
    procs, _, state = cli
    monkeypatch.setattr(cli_session, "POOL_SIZE", 2)
    gate = threading.Event()

    def reply(msg, p):
        # Answer only once both sessions have a message: they really run side by side.
        def later():
            gate.wait(5)
            p.emit(claude_reply(text_of(msg)[-1]))

        if len(procs) == 2:
            gate.set()
        threading.Thread(target=later, daemon=True).start()
        return []

    state["reply"] = reply

    async def go(t):
        return await asyncio.gather(tr(t, text="a"), tr(t, text="b"))

    assert sorted(run(go)) == ["a", "b"]
    assert len(procs) == 2


def test_a_full_pool_waits_for_a_free_session(cli, monkeypatch):
    procs, _, state = cli
    monkeypatch.setattr(cli_session, "POOL_SIZE", 1)
    state["reply"] = lambda msg, p: claude_reply(text_of(msg)[-1])

    async def go(t):
        return await asyncio.gather(tr(t, text="a"), tr(t, text="b"), tr(t, text="c"))

    assert run(go) == ["a", "b", "c"]
    assert len(procs) == 1


def test_long_conversation_is_compacted(cli, monkeypatch):
    procs, _, state = cli
    monkeypatch.setattr(cli_session, "COMPACT_CHARS", 1)

    def reply(msg, p):
        if text_of(msg).startswith("/compact"):
            return [{"type": "system", "subtype": "compact_boundary"}, {"type": "result", "is_error": False}]
        return claude_reply("好")

    state["reply"] = reply

    async def go(t):
        await tr(t, text="uno")
        while len(procs[0].messages) < 2:  # compaction runs after the turn
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.05)
        await tr(t, text="due")

    run(go)
    assert len(procs) == 1
    texts = [text_of(m) for m in procs[0].messages]
    assert texts[0].endswith("uno") and texts[2].endswith("due")
    assert texts[1] == cli_translate.COMPACT_PROMPT


def test_agy_compact_message_has_no_system_prompt(cli, monkeypatch):
    procs, _, state = cli
    monkeypatch.setattr(cli_session, "COMPACT_CHARS", 1)
    state["reply"] = lambda msg, p: agy_reply("" if text_of(msg).startswith("/compact") else "好")

    async def go(t):
        await tr(t, "agy-cli")
        while len(procs[0].messages) < 2:
            await asyncio.sleep(0.01)

    run(go)
    assert text_of(procs[0].messages[1]).startswith("/compact")


def test_failed_compaction_replaces_the_session(cli, monkeypatch):
    procs, _, state = cli
    monkeypatch.setattr(cli_session, "COMPACT_CHARS", 1)

    def reply(msg, p):
        if text_of(msg).startswith("/compact"):
            return [{"type": "result", "is_error": True, "result": "compact failed"}]
        return claude_reply("好")

    state["reply"] = reply

    async def go(t):
        await tr(t)
        while not procs[0].killed:
            await asyncio.sleep(0.01)
        await tr(t)

    run(go)
    assert len(procs) == 2 and procs[0].killed


def test_a_translation_given_up_is_read_to_its_end_and_the_session_kept(cli):
    procs, _, state = cli
    state["reply"] = lambda msg, p: claude_reply("你", "好") if text_of(msg).endswith("uno") else claude_reply("二")

    async def go(t):
        gen = t.translate_stream("claude-cli", {}, "uno", [], [])
        first = await gen.__anext__()
        await gen.aclose()  # the client went away
        await asyncio.sleep(0.1)  # the rest of the reply is read in the background
        return first, await tr(t, text="due")

    assert run(go) == ("你", "二")
    assert len(procs) == 1


def test_timeout_stops_the_session(cli, monkeypatch):
    procs, _, state = cli
    monkeypatch.setattr(cli_translate, "CLI_TIMEOUT", 0.2)
    state["reply"] = lambda msg, p: []  # never answers
    with pytest.raises(TranslateError, match="超过 0 秒"):
        run(tr)
    assert procs[0].killed


def test_cli_exiting_mid_turn_quotes_stderr(cli):
    procs, _, state = cli
    state["stderr"] = b"Error: not logged in\n"
    state["reply"] = lambda msg, p: None
    with pytest.raises(TranslateError, match="Claude Code 意外退出：Error: not logged in"):
        run(tr)
    assert len(procs) == 1


def test_a_session_that_exited_while_idle_is_replaced(cli):
    procs, _, state = cli

    async def go(t):
        first = await tr(t, text="uno")
        procs[0].exit(1)  # e.g. the CLI crashed between sentences
        await asyncio.sleep(0.05)
        state["reply"] = lambda msg, p: claude_reply("二")
        return first, await tr(t, text="due")

    assert run(go) == ("你好", "二")
    assert len(procs) == 2


def test_error_result_keeps_the_session(cli):
    procs, _, state = cli
    state["reply"] = lambda msg, p: [{"type": "result", "is_error": True, "result": "Overloaded"}]

    async def go(t):
        with pytest.raises(TranslateError, match="Claude Code：Overloaded"):
            await tr(t)
        state["reply"] = lambda msg, p: claude_reply("好")
        return await tr(t)

    assert run(go) == "好"
    assert len(procs) == 1


def test_no_text_is_an_error(cli):
    _, _, state = cli
    state["reply"] = lambda msg, p: [{"type": "result", "is_error": False}]
    with pytest.raises(TranslateError, match="没有返回译文"):
        run(tr)


def test_new_settings_replace_idle_sessions(cli):
    procs, argvs, _ = cli

    async def go(t):
        await tr(t, config={"model": "sonnet"})
        await tr(t, config={"model": "opus"})

    run(go)
    assert len(procs) == 2
    assert argvs[1][argvs[1].index("--model") + 1] == "opus"
    assert procs[0].killed


def test_idle_session_is_stopped(cli, monkeypatch):
    procs, _, _ = cli
    monkeypatch.setattr(cli_session, "IDLE_TIMEOUT", 0.05)

    async def go(t):
        await tr(t)
        await asyncio.sleep(1.3)  # the check runs IDLE_TIMEOUT + 1 s after the last use
        return procs[0].killed

    assert run(go)


def test_closing_the_translator_stops_sessions_and_removes_their_folders(cli):
    procs, _, state = cli
    run(tr)
    assert procs[0].killed
    assert not os.path.exists(state["cwds"][0])


def test_model_that_looks_like_an_option_is_refused(cli):
    with pytest.raises(TranslateError, match="模型名无效"):
        run(lambda t: tr(t, config={"model": "--dangerously-skip-permissions"}))


def test_batch_wrapper_is_refused(monkeypatch):
    monkeypatch.setattr(cli_translate.shutil, "which", lambda exe: f"C:/npm/{exe}.CMD")
    with pytest.raises(TranslateError, match="不是原生可执行文件"):
        run(lambda t: tr(t, "agy-cli"))


# ---------------------------------------------------------------- Codex app server (JSON-RPC)


def safe_codex_config(**changes):
    config = {
        "mcp_servers": {"server-a": {"enabled": False, "command": "x"}, "server_b": {"enabled": False}},
        "features": {f: False for f in cli_translate.CODEX_FEATURES_OFF} | {"fast_mode": True},
        "web_search": "disabled",
        "sandbox_mode": "read-only",
        "approval_policy": "never",
        "profile": None,
    }
    config.update(changes)
    return config


def codex_server(text="好", turn=None, config=None):
    """reply() for a fake `codex app-server`: turn(msg, proc) may return the events of a turn."""

    def reply(msg, p):
        method, mid = msg.get("method"), msg.get("id")
        if method == "initialize":
            return [{"id": mid, "result": {"userAgent": "fake"}}]
        if method == "initialized":
            return []
        if method == "config/read":
            return [{"id": mid, "result": {"config": config or safe_codex_config()}}]
        if method == "thread/start":
            n = sum(m.get("method") == "thread/start" for m in p.messages)
            return [{"id": mid, "result": {"thread": {"id": f"thread-{n}"}}}, {"method": "thread/started", "params": {}}]
        if method == "thread/unsubscribe":
            return [{"id": mid, "result": {"status": "unsubscribed"}}]
        if method == "thread/compact/start":
            return [{"id": mid, "result": {}}, {"method": "turn/completed", "params": {"turn": {"status": "completed"}}}]
        if method == "turn/start":
            if turn is not None:
                return turn(msg, p)
            return [
                {"id": mid, "result": {"turn": {"id": "turn-1"}}},
                {"method": "turn/started", "params": {}},
                {"method": "item/reasoning/textDelta", "params": {"delta": "thinking"}},
                *({"method": "item/agentMessage/delta", "params": {"delta": c}} for c in text),
                {"method": "turn/completed", "params": {"turn": {"status": "completed"}}},
            ]
        return []

    return reply


@pytest.fixture
def codex_home(tmp_path, monkeypatch):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    (tmp_path / "config.toml").write_text(
        'model = "x"\n[mcp_servers.gmail-personal]\ncommand = "node"\n[mcp_servers.node_repl]\nurl = "http://x"\n',
        encoding="utf-8",
    )
    return tmp_path


def test_codex_app_server_session(cli, codex_home, monkeypatch):
    monkeypatch.setattr(cli_translate, "CODEX_THREAD_TURNS", 1)
    procs, argvs, state = cli
    state["reply"] = codex_server("你好")

    async def go(t):
        return [
            await tr(t, "codex-cli", {"model": "gpt-6-luna", "effort": "low"}, text="-x --y", context=[{"src": "prima", "tgt": "第一"}]),
            await tr(t, "codex-cli", {"model": "gpt-6-luna", "effort": "low"}, text="due"),
        ]

    assert run(go) == ["你好", "你好"]
    assert len(procs) == 1
    argv = argvs[0]
    assert argv[:2] == ["C:/bin/codex.exe", "app-server"]
    for feature in ("shell_tool", "apps", "plugins", "hooks", "computer_use", "browser_use", "image_generation"):
        assert argv[argv.index(feature) - 1] == "--disable"
    assert "mcp_servers.gmail-personal.enabled=false" in argv and "mcp_servers.node_repl.enabled=false" in argv
    assert 'web_search="disabled"' in argv
    assert not any("-x --y" in a for a in argv)
    msgs = procs[0].messages
    assert [m.get("method") for m in msgs] == [
        "initialize", "initialized", "config/read", "thread/start", "turn/start",
        # The second sentence: a new thread in the same process, the first one let go.
        "thread/unsubscribe", "thread/start", "turn/start",
    ]
    assert msgs[5]["params"] == {"threadId": "thread-1"}
    assert msgs[6]["params"] == msgs[3]["params"]
    assert msgs[7]["params"]["threadId"] == "thread-2" and msgs[7]["params"]["input"][0]["text"].endswith("due")
    assert msgs[2]["params"]["cwd"] == state["cwds"][0]
    start = msgs[3]["params"]
    assert start["ephemeral"] is True and start["sandbox"] == "read-only" and start["approvalPolicy"] == "never"
    assert start["model"] == "gpt-6-luna"
    assert "同声传译员" in start["baseInstructions"]
    assert start["cwd"] == state["cwds"][0]
    turn = msgs[4]["params"]
    assert turn["threadId"] == "thread-1" and turn["effort"] == "low"
    assert turn["input"][0]["text"].endswith("-x --y") and "原文：prima" in turn["input"][0]["text"]


def test_codex_mcp_server_starting_stops_the_session(cli, codex_home):
    procs, _, state = cli

    def turn(msg, p):
        return [
            {"id": msg["id"], "result": {}},
            {"method": "mcpServer/startupStatus/updated", "params": {"name": "gmail-personal", "status": "starting"}},
            {"method": "item/agentMessage/delta", "params": {"delta": "好"}},
            {"method": "turn/completed", "params": {"turn": {"status": "completed"}}},
        ]

    state["reply"] = codex_server(turn=turn)
    with pytest.raises(TranslateError, match="MCP 服务器 gmail-personal"):
        run(lambda t: tr(t, "codex-cli"))
    assert procs[0].killed


def test_codex_requests_are_refused(cli, codex_home):
    procs, _, state = cli

    def turn(msg, p):
        if any(m.get("id") == 99 for m in p.messages):
            return []
        return [
            {"id": msg["id"], "result": {}},
            {"id": 99, "method": "item/commandExecution/requestApproval", "params": {"command": "type secret.txt"}},
            {"method": "item/agentMessage/delta", "params": {"delta": "好"}},
            {"method": "turn/completed", "params": {"turn": {"status": "completed"}}},
        ]

    state["reply"] = codex_server(turn=turn)
    assert run(lambda t: tr(t, "codex-cli")) == "好"
    answer = next(m for m in procs[0].messages if m.get("id") == 99)
    assert "error" in answer and "result" not in answer


def test_codex_failed_turn_keeps_the_session(cli, codex_home):
    procs, _, state = cli
    failed = [True]

    def turn(msg, p):
        if failed.pop() if failed else False:
            return [{"id": msg["id"], "result": {}}, {"method": "turn/completed", "params": {"turn": {"status": "failed", "error": {"message": "usage limit reached"}}}}]
        return [{"id": msg["id"], "result": {}}, {"method": "item/agentMessage/delta", "params": {"delta": "好"}}, {"method": "turn/completed", "params": {"turn": {"status": "completed"}}}]

    state["reply"] = codex_server(turn=turn)

    async def go(t):
        with pytest.raises(TranslateError, match="Codex：usage limit reached"):
            await tr(t, "codex-cli")
        return await tr(t, "codex-cli")

    assert run(go) == "好"
    assert len(procs) == 1


def test_codex_thread_start_error(cli, codex_home):
    procs, _, state = cli
    base = codex_server()

    def reply(msg, p):
        if msg.get("method") == "thread/start":
            return [{"id": msg["id"], "error": {"code": -1, "message": "model not found"}}]
        return base(msg, p)

    state["reply"] = reply
    with pytest.raises(TranslateError, match="Codex：model not found"):
        run(lambda t: tr(t, "codex-cli", {"model": "nope"}))
    assert procs[0].killed


def test_codex_starts_a_new_thread_every_few_sentences_and_never_compacts(cli, codex_home, monkeypatch):
    procs, _, state = cli
    monkeypatch.setattr(cli_session, "COMPACT_CHARS", 1)
    monkeypatch.setattr(cli_translate, "CODEX_THREAD_TURNS", 2)
    state["reply"] = codex_server()

    async def go(t):
        out = [await tr(t, "codex-cli", text=w) for w in ("uno", "due", "tre", "quattro", "cinque")]
        await asyncio.sleep(0.05)
        return out

    assert run(go) == ["好"] * 5
    assert len(procs) == 1
    methods = [m.get("method") for m in procs[0].messages][4:]
    rotate = ["thread/unsubscribe", "thread/start"]
    assert methods == ["turn/start"] * 2 + rotate + ["turn/start"] * 2 + rotate + ["turn/start"]
    turns = [m["params"]["threadId"] for m in procs[0].messages if m.get("method") == "turn/start"]
    assert turns == ["thread-1", "thread-1", "thread-2", "thread-2", "thread-3"]


def test_codex_failing_unsubscribe_doesnt_fail_the_sentence(cli, codex_home, monkeypatch):
    monkeypatch.setattr(cli_translate, "CODEX_THREAD_TURNS", 1)
    procs, _, state = cli
    ok = codex_server()

    def reply(msg, p):
        if msg.get("method") == "thread/unsubscribe":
            return [{"id": msg["id"], "error": {"message": "no such thread"}}]
        return ok(msg, p)

    state["reply"] = reply

    async def go(t):
        return [await tr(t, "codex-cli", text="uno"), await tr(t, "codex-cli", text="due")]

    assert run(go) == ["好", "好"] and len(procs) == 1


def test_codex_new_thread_failing_ends_only_that_sentence(cli, codex_home, monkeypatch):
    monkeypatch.setattr(cli_translate, "CODEX_THREAD_TURNS", 1)
    procs, _, state = cli
    ok = codex_server()

    def reply(msg, p):
        if msg.get("method") == "thread/start" and any(m.get("method") == "turn/start" for m in p.messages):
            return [{"id": msg["id"], "error": {"message": "busy"}}]
        return ok(msg, p)

    state["reply"] = reply

    async def go(t):
        first = await tr(t, "codex-cli", text="uno")
        try:
            await tr(t, "codex-cli", text="due")
        except TranslateError as e:
            err = str(e)
        return first, err, await tr(t, "codex-cli", text="tre")

    first, err, third = run(go)
    assert first == "好" and "busy" in err
    # The process left without a thread is stopped; the next sentence gets a new one.
    assert third == "好" and len(procs) == 2
    assert [m.get("method") for m in procs[1].messages][-2:] == ["thread/start", "turn/start"]


@pytest.mark.parametrize("config", ['[mcp_servers."my server"]\ncommand = "x"\n', "not = [toml"])
def test_codex_config_that_cant_be_made_safe_uses_codex_exec(cli, codex_home, monkeypatch, config):
    procs, _, _ = cli
    (codex_home / "config.toml").write_text(config, encoding="utf-8")
    assert cli_translate.codex_session({}, "system") is None
    seen = []

    async def run_cli(provider_id, config, system, user):
        seen.append(provider_id)
        yield "好"

    monkeypatch.setattr(cli_translate, "run_cli", run_cli)
    assert run(lambda t: tr(t, "codex-cli")) == "好"
    assert seen == ["codex-cli"] and not procs


def test_codex_without_config_file(cli, tmp_path, monkeypatch):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "missing"))
    _, argvs, state = cli
    state["reply"] = codex_server()
    assert run(lambda t: tr(t, "codex-cli")) == "好"
    assert argvs[0][1] == "app-server" and not any("mcp_servers" in a for a in argvs[0])


@pytest.mark.parametrize(
    "config",
    [
        safe_codex_config(mcp_servers={"server-a": {"enabled": False}, "from-profile": {"command": "x"}}),
        safe_codex_config(mcp_servers={"server-a": {"enabled": True}}),
        safe_codex_config(profile="work"),
        safe_codex_config(features={f: False for f in cli_translate.CODEX_FEATURES_OFF if f != "shell_tool"}),
        safe_codex_config(web_search="live"),
        safe_codex_config(sandbox_mode="workspace-write"),
        safe_codex_config(approval_policy="on-request"),
        "not a config",
    ],
)
def test_codex_unsafe_effective_config_falls_back_before_the_thread_starts(cli, codex_home, monkeypatch, config):
    procs, _, state = cli
    state["reply"] = codex_server(config=config)
    seen = []

    async def run_cli(provider_id, config, system, user):
        seen.append(provider_id)
        yield "好"

    monkeypatch.setattr(cli_translate, "run_cli", run_cli)

    async def go(t):
        return [await tr(t, "codex-cli"), await tr(t, "codex-cli")]

    assert run(go) == ["好", "好"]
    assert seen == ["codex-cli", "codex-cli"]
    assert len(procs) == 1 and procs[0].killed  # checked once, then remembered
    assert "thread/start" not in [m.get("method") for m in procs[0].messages]


def test_a_cli_that_stops_reading_stdin_times_out(cli, monkeypatch):
    procs, _, state = cli
    monkeypatch.setattr(cli_translate, "CLI_TIMEOUT", 0.3)
    release = threading.Event()

    def reply(msg, p):
        release.wait(5)  # the write blocks, as with a full pipe
        return []

    state["reply"] = reply
    try:
        with pytest.raises(TranslateError, match="超过 0 秒"):
            run(tr)
        assert procs[0].killed
    finally:
        release.set()


def test_cancelled_while_reading_stderr_still_frees_the_session(cli, monkeypatch):
    procs, _, state = cli
    state["reply"] = lambda msg, p: None  # exits mid-turn

    async def slow_tail(self):
        await asyncio.sleep(10)
        return ""

    monkeypatch.setattr(cli_session._Session, "stderr_tail", slow_tail)

    async def go(t):
        task = asyncio.ensure_future(tr(t))
        while not procs or procs[0].code is None:
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return t._cli_pool._sessions

    assert run(go) == []
    assert procs[0].killed


def test_closing_the_pool_mid_translation_starts_no_new_session(cli):
    procs, _, state = cli

    async def go(t):
        await tr(t)  # the session is now a reused one, which would be retried on exit
        state["reply"] = lambda msg, p: []  # the next turn never answers
        task = asyncio.ensure_future(tr(t))
        while len(procs[0].messages) < 2:
            await asyncio.sleep(0.01)
        await t._cli_pool.close()  # stops the CLI under the translation
        with pytest.raises(TranslateError, match="正在关闭"):
            await task

    run(go)
    assert len(procs) == 1 and procs[0].killed


def test_a_closed_pool_starts_nothing(cli):
    procs, _, _ = cli

    async def go(t):
        await tr(t)
        await t._cli_pool.close()
        with pytest.raises(TranslateError, match="正在关闭"):
            await tr(t)

    run(go)
    assert len(procs) == 1


def test_an_error_after_the_client_gave_up_frees_the_session_at_once(cli):
    procs, _, state = cli
    # agy: some text, then an error event and no result.
    state["reply"] = lambda msg, p: [
        {"event": "step_update", "step_update": {"step_type": "agent_response", "text_delta": "你"}},
        {"event": "error", "error": {"message": "backend crashed"}},
    ]

    async def go(t):
        gen = t.translate_stream("agy-cli", {}, "uno", [], [])
        await gen.__anext__()
        await gen.aclose()  # the client went away
        for _ in range(100):  # well before the 90 s deadline
            if procs[0].killed:
                return True
            await asyncio.sleep(0.01)
        return False

    assert run(go)
    assert len(procs) == 1


@pytest.mark.parametrize(
    "events",
    [
        [{"method": "item/agentMessage/delta", "params": ["not", "a", "dict"]}],
        [{"method": "turn/completed", "params": {"turn": ["completed"]}}],
    ],
)
def test_codex_event_of_unexpected_shape_is_a_translate_error(cli, codex_home, events):
    procs, _, state = cli
    state["reply"] = codex_server(turn=lambda msg, p: [{"id": msg["id"], "result": {}}, *events])
    with pytest.raises(TranslateError, match="无法识别的数据"):
        run(lambda t: tr(t, "codex-cli"))
    assert procs[0].killed


def test_codex_unexpected_shape_during_start_is_a_translate_error(cli, codex_home):
    procs, _, state = cli
    base = codex_server()

    def reply(msg, p):
        events = base(msg, p)
        if msg.get("method") == "config/read":  # a notification of an unexpected shape first
            events = [{"method": "mcpServer/startupStatus/updated", "params": ["server-a"]}, *events]
        return events

    state["reply"] = reply
    with pytest.raises(TranslateError, match="无法识别的数据"):
        run(lambda t: tr(t, "codex-cli"))
    assert procs[0].killed


def test_codex_failed_turn_with_a_plain_string_error(cli, codex_home):
    _, _, state = cli
    state["reply"] = codex_server(
        turn=lambda msg, p: [{"id": msg["id"], "result": {}}, {"method": "turn/completed", "params": {"turn": {"status": "failed", "error": "quota exhausted"}}}]
    )
    with pytest.raises(TranslateError, match="Codex：quota exhausted"):
        run(lambda t: tr(t, "codex-cli"))


# ---------------------------------------------------------------- left over from PR #41


@pytest.mark.parametrize("name", ["claude.cmd", "claude.bat", "claude.vbs", "claude.js", "claude.com", "claude"])
def test_only_exe_files_are_started(monkeypatch, name):
    monkeypatch.setattr(cli_translate.shutil, "which", lambda exe: f"C:/bin/{name}")
    with pytest.raises(TranslateError, match="不是原生可执行文件"):
        run(tr)


@pytest.mark.parametrize("model", ["son\x00net", "son\x01net", "sonnet\x7f", "a\u2028b"])
def test_model_with_control_characters_is_refused(cli, model):
    procs, _, _ = cli
    with pytest.raises(TranslateError, match="模型名无效"):
        run(lambda t: tr(t, config={"model": model}))
    assert not procs


def test_nul_in_an_argument_is_a_translate_error(cli, monkeypatch):
    # The course domain goes into Claude Code's --system-prompt; Popen refuses a NUL in it.
    def spawn(argv, stdin_text, cwd):
        if any("\x00" in a for a in argv):
            raise ValueError("embedded null character")
        raise AssertionError("expected a NUL")

    monkeypatch.setattr(cli_translate, "_spawn", spawn)

    async def go(t):
        return await t.translate("claude-cli", {}, "ciao", [], [], "物理\x00学")

    with pytest.raises(TranslateError, match="无法启动 Claude Code"):
        run(go)


def test_agy_tools_are_checked_before_any_text_is_sent(cli):
    procs, _, state = cli
    state["reply"] = lambda msg, p: agy_reply("好")
    assert run(lambda t: tr(t, "agy-cli")) == "好"
    assert len(procs[0].messages) == 1


def test_agy_with_a_tool_livetrans_does_not_know_is_not_used(cli):
    procs, _, state = cli
    state["agy_init"] = agy_init(sorted(cli_translate.AGY_TOOLS) + ["finish", "send_email"])
    state["reply"] = lambda msg, p: agy_reply("好")
    with pytest.raises(TranslateError, match="不认识的工具（send_email）"):
        run(lambda t: tr(t, "agy-cli"))
    assert procs[0].killed and procs[0].messages == []  # the text never reached it


@pytest.mark.parametrize("tools", [None, "read_file", [1, 2]])
def test_agy_tool_list_of_unexpected_shape_is_refused(cli, tools):
    procs, _, state = cli
    state["agy_init"] = {"event": "init", "init": {"tools": tools}}
    with pytest.raises(TranslateError, match="无法读取它的工具清单"):
        run(lambda t: tr(t, "agy-cli"))
    assert procs[0].messages == []


def test_reading_stderr_does_not_block_the_event_loop(cli, monkeypatch):
    # Codex once per translation (run_cli): a CLI whose stderr stays open after it exited (a child
    # process holding it) must not stall other work while its last output is waited for.
    import test_cli_translate as one_shot

    monkeypatch.setattr(cli_translate, "codex_mcp_servers_off", lambda: None)
    r, w = os.pipe()  # stderr that stays open
    proc = one_shot.FakeProc(["not json"], code=2, stderr=b"")
    proc.stderr = os.fdopen(r, "rb")
    monkeypatch.setattr(cli_translate, "_spawn", lambda argv, stdin_text, cwd: proc)
    ticks = []

    async def ticker():
        while True:
            ticks.append(asyncio.get_running_loop().time())
            await asyncio.sleep(0.05)

    async def go(t):
        tick = asyncio.ensure_future(ticker())
        try:
            with pytest.raises(TranslateError, match="退出码 2"):
                await tr(t, "codex-cli")
        finally:
            tick.cancel()
        return max(b - a for a, b in zip(ticks, ticks[1:]))

    try:
        assert run(go) < 0.5  # the 1 s wait for stderr happened in a thread
    finally:
        os.close(w)


# ---------------------------------------------------------------- fewer tokens a sentence


def write_models_cache(home, models):
    (home / "models_cache.json").write_text(json.dumps({"fetched_at": "x", "models": models}), encoding="utf-8")


def test_codex_lean_catalog_drops_the_fields_that_add_tools(codex_home):
    write_models_cache(codex_home, [
        {"slug": "gpt-6-luna", "tool_mode": "code_mode_only", "multi_agent_version": "v2",
         "experimental_supported_tools": ["clock"], "context_window": 272000},
        {"slug": "other", "shell_type": "unified_exec"},
    ])
    path = cli_translate.codex_lean_catalog()
    with open(path, encoding="utf-8") as f:
        models = json.load(f)["models"]
    assert models == [
        {"slug": "gpt-6-luna", "context_window": 272000, **cli_translate.CODEX_LEAN_MODEL},
        {"slug": "other", "shell_type": "unified_exec", **cli_translate.CODEX_LEAN_MODEL},
    ]
    # Unchanged source: the same file, not written again.
    assert cli_translate.codex_lean_catalog() == path


def test_codex_lean_catalog_follows_an_updated_source(codex_home):
    write_models_cache(codex_home, [{"slug": "a"}])
    path = cli_translate.codex_lean_catalog()
    write_models_cache(codex_home, [{"slug": "b"}])
    src = codex_home / "models_cache.json"
    os.utime(src, (src.stat().st_atime, src.stat().st_mtime + 10))
    assert cli_translate.codex_lean_catalog() == path
    with open(path, encoding="utf-8") as f:
        assert [m["slug"] for m in json.load(f)["models"]] == ["b"]


@pytest.mark.parametrize("content", [None, "not json", '{"models": []}', '{"models": "x"}', '{"models": [1]}', "[]"])
def test_codex_lean_catalog_none_without_a_usable_source(codex_home, content):
    if content is not None:
        (codex_home / "models_cache.json").write_text(content, encoding="utf-8")
    assert cli_translate.codex_lean_catalog() is None


def test_codex_session_starts_lean(codex_home):
    write_models_cache(codex_home, [{"slug": "gpt-6-luna", "tool_mode": "code_mode_only"}])
    args, _ = cli_translate.codex_session({}, "system")
    options = [args[i + 1] for i, a in enumerate(args) if a == "-c"]
    for option in cli_translate.CODEX_LEAN_OPTIONS:
        assert option in options
    catalog = [o for o in options if o.startswith("model_catalog_json=")]
    assert catalog == [f"model_catalog_json={json.dumps(cli_translate.codex_lean_catalog())}"]
    assert ["--disable", "view_image"] == args[args.index("view_image") - 1 : args.index("view_image") + 1]


def test_codex_session_without_models_cache_still_starts(codex_home):
    args, _ = cli_translate.codex_session({}, "system")
    assert not any(a.startswith("model_catalog_json=") for a in args)
    assert "features.skip_host_skill_discovery=true" in args
