"""AI CLIs kept running between sentences (see cli_translate for the CLIs themselves).

Starting a CLI costs 1-3 s per sentence. Here a CLI stays running and gets one message per
sentence on stdin, so only the first sentence waits for the start. Claude Code and Antigravity
take stream-json messages; Codex CLI runs its (experimental) app server, spoken to in JSON-RPC.
Measured 2026-12-11, one short sentence after the first (first text / whole sentence): Claude Code
sonnet about 0.6-1 s / 1 s, Antigravity hydrogen-low about 2 s / 2 s, Codex gpt-6-luna about
0.6 s / 0.8 s, against 2-3 s, 4-7 s and 4-5 s with a fresh process each time.

A running CLI keeps the conversation, which grows with every sentence. Once the text sent and
received since the last compaction passes COMPACT_CHARS, the session is compacted (/compact for
Claude Code and Antigravity, thread/compact/start for Codex), keeping the course topic and the
terms settled so far. Every message still carries its own context and glossary, so no
translation depends on what the summary kept.

Sessions are pooled per CLI and settings: final translations run two at a time and live drafts
next to them, so up to POOL_SIZE sessions run side by side. A session left idle for IDLE_TIMEOUT
is stopped, and so is one that times out, exits or fails mid-turn; a translation the client gives
up on is read to its end in the background so the session stays usable.
"""

from __future__ import annotations

import asyncio
import json
import logging
import subprocess
import tempfile
import threading
from collections.abc import AsyncIterator, Callable

import cli_translate as ct
from translate import TranslateError

log = logging.getLogger("livetrans")

# Characters sent and received since the last compaction (or the start) that trigger compaction.
COMPACT_CHARS = 30_000
COMPACT_TIMEOUT = 120.0
# Sessions per CLI and settings.
POOL_SIZE = 3
# Seconds a session may sit unused before it is stopped.
IDLE_TIMEOUT = 300.0


class _Exited(Exception):
    """The CLI exited (its stdout closed)."""


# What reading an event of an unexpected shape raises (a field of another type, say: the CLI's
# output format changed). Turned into a TranslateError; the session is stopped.
_MALFORMED = (AttributeError, TypeError, KeyError, IndexError, ValueError)


def _malformed(name: str) -> TranslateError:
    return TranslateError(f"{name} 返回了无法识别的数据（版本更新后格式可能变了）")


class _Session:
    def __init__(self, provider_id: str, key: tuple, proto: ct.SessionProtocol) -> None:
        self.provider = ct.PROVIDERS[provider_id]
        self.key = key
        self.proto = proto
        self.loop = asyncio.get_running_loop()
        self.queue: asyncio.Queue = asyncio.Queue()
        self.stderr = bytearray()
        self.proc: subprocess.Popen | None = None
        self.workdir: tempfile.TemporaryDirectory | None = None
        self.stderr_thread: threading.Thread | None = None
        self.chars = 0  # since the start or the last compaction
        self.turns = 0
        self.busy = True
        self.closed = False
        self.last_used = self.loop.time()

    def start(self, exe: str, args: list[str]) -> None:
        # Its own empty folder for as long as it runs: it sees no project files.
        self.workdir = tempfile.TemporaryDirectory(prefix="livetrans-cli-", ignore_cleanup_errors=True)
        try:
            self.proc = ct._spawn([exe, *args], "", self.workdir.name)
        except (OSError, ValueError) as e:  # ValueError: a NUL in an argument
            self.workdir.cleanup()
            raise TranslateError(f"无法启动 {self.provider.name}：{e}") from e
        proc, loop, queue = self.proc, self.loop, self.queue

        def put(item: bytes | None) -> None:
            try:
                loop.call_soon_threadsafe(queue.put_nowait, item)
            except RuntimeError:
                pass  # the event loop has closed

        def read_stdout() -> None:
            try:
                for line in proc.stdout:
                    put(line)
            except (OSError, ValueError):
                pass
            finally:
                ct._close(proc.stdout)
                put(None)

        def read_stderr() -> None:
            try:
                for chunk in iter(lambda: proc.stderr.read(4096), b""):
                    self.stderr.extend(chunk)
                    del self.stderr[: max(0, len(self.stderr) - 4 * ct.STDERR_TAIL)]
            except (OSError, ValueError):
                pass
            finally:
                ct._close(proc.stderr)

        self.stderr_thread = threading.Thread(target=read_stderr, daemon=True)
        threading.Thread(target=read_stdout, daemon=True).start()
        self.stderr_thread.start()

    async def open(self, deadline: float) -> None:
        """Send the protocol's opening lines and wait until the CLI is ready for messages."""
        lines = self.proto.handshake(self.workdir.name)
        if not lines and not self.proto.waits:
            return
        for line in lines:
            await self.send(line, deadline)
        while True:
            step = self.proto.ready(await self.event(deadline))
            if step is True:
                return
            if isinstance(step, str):
                await self.send(step, deadline)

    @property
    def alive(self) -> bool:
        return not self.closed and self.proc is not None and self.proc.poll() is None

    def discard_pending(self) -> None:
        """Drop lines left over from an earlier turn (an EOF is kept, and checked ones still are)."""
        while not self.queue.empty():
            line = self.queue.get_nowait()
            if line is None:
                self.queue.put_nowait(None)
                return
            if (event := _decode(line)) is not None:
                self.proto.check(event)

    async def send(self, line: str, deadline: float) -> None:
        """Write one line to the CLI; TimeoutError if it doesn't take it by the deadline (a CLI
        that stopped reading stdin; stopping it unblocks the write)."""

        def write() -> None:
            self.proc.stdin.write(line.encode("utf-8"))
            self.proc.stdin.flush()

        remaining = deadline - self.loop.time()
        if remaining <= 0:
            raise TimeoutError
        try:
            await asyncio.wait_for(asyncio.to_thread(write), remaining)
        except TimeoutError:
            raise  # (a subclass of OSError, which means the pipe broke)
        except (OSError, ValueError, RuntimeError) as e:
            raise _Exited() from e
        self.chars += len(line)

    async def event(self, deadline: float) -> dict:
        """The next JSON event (requests from the CLI are answered on the way); TimeoutError past
        the deadline, _Exited once the CLI has exited."""
        while True:
            remaining = deadline - self.loop.time()
            if remaining <= 0:
                raise TimeoutError
            line = await asyncio.wait_for(self.queue.get(), remaining)
            if line is None:
                self.queue.put_nowait(None)  # later reads see the exit too
                raise _Exited()
            event = _decode(line)
            if event is None:
                continue
            self.proto.check(event)  # raises on something that must stop the session
            if (answer := self.proto.respond(event)) is not None:
                await self.send(answer, deadline)
                continue
            return event

    async def stderr_tail(self) -> str:
        if self.stderr_thread is not None:
            await asyncio.to_thread(self.stderr_thread.join, 1.0)
        return ct._stderr_tail(bytes(self.stderr))

    def stop(self) -> None:
        """Stop the CLI and remove its folder (blocking: run in a thread)."""
        if self.proc is not None:
            # Stopped first: that breaks the pipe under a write that may be blocked on it.
            ct._kill_tree(self.proc)
            ct._close(self.proc.stdin)
        if self.workdir is not None:
            self.workdir.cleanup()


def _decode(line: bytes) -> dict | None:
    line = line.decode("utf-8", "replace").strip()
    if not line.startswith("{"):
        return None  # not an event (e.g. a warning printed to stdout)
    try:
        event = json.loads(line)
    except ValueError:
        return None
    return event if isinstance(event, dict) else None


class CliPool:
    """Running CLI sessions, reused from one translation to the next."""

    def __init__(self) -> None:
        self._sessions: list[_Session] = []
        self._changed = asyncio.Event()  # set (and replaced) whenever a session frees up or goes
        self._tasks: set[asyncio.Task] = set()  # drains and compactions
        self._stopping: set[asyncio.Future] = set()  # sessions being stopped
        self._unsafe: set[tuple] = set()  # keys found unsafe to run as a session (see SessionUnsafe)
        self._closed = False

    async def run(self, provider_id: str, config: dict, system: str, user: str) -> AsyncIterator[str]:
        """Yield the translation's text deltas, as cli_translate.run_cli does."""
        provider = ct.PROVIDERS[provider_id]
        exe = ct.find_exe(provider)
        spec = provider.session(config, system)
        key = (provider_id, exe, tuple(spec[0]), spec[1].key) if spec else None
        if spec is None or key in self._unsafe:
            # Can't run this one safely as a session: a process per translation.
            async for delta in ct.run_cli(provider_id, config, system, user):
                yield delta
            return
        args = spec[0]

        def make() -> ct.SessionProtocol:
            again = provider.session(config, system)
            if again is None:
                raise ct.SessionUnsafe(f"{provider.name}：配置已变化")
            return again[1]

        loop = asyncio.get_running_loop()
        deadline = loop.time() + ct.CLI_TIMEOUT

        for attempt in range(2):
            try:
                session = await self._acquire(provider_id, key, exe, args, make, deadline)
            except ct.SessionUnsafe as e:
                log.warning("%s; using one process per translation", e)
                self._unsafe.add(key)
                async for delta in ct.run_cli(provider_id, config, system, user):
                    yield delta
                return
            reused = session.turns > 0
            got_text = False
            sent = False
            ended = False
            exited = False
            try:
                session.discard_pending()
                await session.send(session.proto.message(user), deadline)
                sent = True
                session.turns += 1
                while True:
                    event = await session.event(deadline)
                    ended = session.proto.turn_end(event)
                    delta = session.proto.parse(event)  # raises on an error
                    if delta:
                        got_text = True
                        session.chars += len(delta)
                        yield delta
                    if ended:
                        break
            except _Exited:
                exited = True
            except TimeoutError:
                self._discard(session)
                raise TranslateError(f"{provider.name} 超过 {int(ct.CLI_TIMEOUT)} 秒没有完成翻译") from None
            except TranslateError:
                # An error that ends the turn leaves the session usable; any other leaves it in an
                # unknown state.
                if ended:
                    self._release(session)
                else:
                    self._discard(session)
                raise
            except _MALFORMED:
                self._discard(session)
                raise _malformed(provider.name) from None
            except BaseException:
                # The client went away (the generator was closed or cancelled) mid-turn.
                if sent and session.alive:
                    self._spawn_task(self._drain(session, deadline))
                else:
                    self._discard(session)
                raise

            if exited:
                try:
                    err = await session.stderr_tail()
                finally:
                    self._discard(session)  # even if cancelled while waiting
                if reused and not got_text and attempt == 0:
                    continue  # it had stopped while idle: once more with a new one
                raise TranslateError(f"{provider.name} 意外退出" + (f"：{err}" if err else ""))
            self._release(session)
            if not got_text:
                raise TranslateError(f"{provider.name} 没有返回译文")
            return

    async def close(self) -> None:
        self._closed = True  # no session starts after this (see _acquire, _new_session)
        sessions, self._sessions = self._sessions, []
        for s in sessions:
            s.closed = True
        tasks = list(self._tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await asyncio.gather(*(asyncio.to_thread(s.stop) for s in sessions), *self._stopping)

    # ------------------------------------------------------------------ sessions

    async def _acquire(
        self,
        provider_id: str,
        key: tuple,
        exe: str,
        args: list[str],
        make: Callable[[], ct.SessionProtocol],
        deadline: float,
    ) -> _Session:
        loop = asyncio.get_running_loop()
        while True:
            if self._closed:
                raise TranslateError("翻译服务正在关闭")
            changed = self._changed
            # Sessions of other settings (another model, say) that are idle are no longer needed.
            for s in list(self._sessions):
                if s.key != key and not s.busy:
                    self._discard(s)
            for s in list(self._sessions):
                if s.key == key and not s.busy:
                    if not s.alive:
                        self._discard(s)
                        continue
                    s.busy = True
                    return s
            if sum(s.key == key for s in self._sessions) < POOL_SIZE:
                return await self._new_session(provider_id, key, exe, args, make(), deadline)
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise TranslateError(f"{ct.PROVIDERS[provider_id].name} 超过 {int(ct.CLI_TIMEOUT)} 秒没有空闲会话")
            try:
                await asyncio.wait_for(changed.wait(), remaining)
            except TimeoutError:
                pass

    async def _new_session(
        self, provider_id: str, key: tuple, exe: str, args: list[str], proto: ct.SessionProtocol, deadline: float
    ) -> _Session:
        s = _Session(provider_id, key, proto)
        s.start(exe, args)
        self._sessions.append(s)
        name = s.provider.name
        try:
            await s.open(deadline)
            if self._closed:  # closed while it was starting: close() didn't see it
                raise TranslateError("翻译服务正在关闭")
        except TimeoutError:
            self._discard(s)
            raise TranslateError(f"{name} 超过 {int(ct.CLI_TIMEOUT)} 秒没有启动完成") from None
        except _Exited:
            try:
                err = await s.stderr_tail()
            finally:
                self._discard(s)
            raise TranslateError(f"{name} 启动后退出" + (f"：{err}" if err else "")) from None
        except _MALFORMED:
            self._discard(s)
            raise _malformed(name) from None
        except BaseException:
            self._discard(s)
            raise
        return s

    def _notify(self) -> None:
        self._changed.set()
        self._changed = asyncio.Event()

    def _release(self, session: _Session) -> None:
        if session.closed:
            return
        if session.proto.compacts and session.chars >= COMPACT_CHARS:
            self._spawn_task(self._compact(session))  # stays busy until compacted
            return
        session.busy = False
        session.last_used = session.loop.time()
        session.loop.call_later(IDLE_TIMEOUT + 1, self._reap)
        self._notify()

    def _discard(self, session: _Session) -> None:
        if session.closed:
            return
        session.closed = True
        if session in self._sessions:
            self._sessions.remove(session)
        # Started in a thread right away (a task could be cancelled before it ran).
        stopping = asyncio.get_running_loop().run_in_executor(None, session.stop)
        self._stopping.add(stopping)
        stopping.add_done_callback(self._stopping.discard)
        self._notify()

    def _reap(self) -> None:
        loop = asyncio.get_running_loop()
        for s in list(self._sessions):
            if not s.busy and loop.time() - s.last_used >= IDLE_TIMEOUT:
                self._discard(s)

    def _spawn_task(self, coro) -> None:
        task = asyncio.ensure_future(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _drain(self, session: _Session, deadline: float) -> None:
        """Read the rest of a turn nobody waits for any more, then free the session."""
        try:
            while True:
                event = await session.event(deadline)
                ended = session.proto.turn_end(event)
                try:
                    session.proto.parse(event)
                except TranslateError:
                    if not ended:
                        raise  # an error that doesn't end the turn: don't wait out the deadline
                if ended:
                    break
        except (TimeoutError, _Exited, TranslateError, *_MALFORMED):
            self._discard(session)
            return
        except asyncio.CancelledError:
            self._discard(session)
            raise
        self._release(session)

    async def _compact(self, session: _Session) -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + COMPACT_TIMEOUT
        proto = session.proto
        try:
            session.discard_pending()
            await session.send(proto.compact(), deadline)
            while True:
                event = await session.event(deadline)
                ended = proto.turn_end(event)
                proto.parse(event)  # raises if the compaction failed
                if ended:
                    break
        except (TimeoutError, _Exited, TranslateError, *_MALFORMED):
            self._discard(session)  # the next translation starts a new one
            return
        except asyncio.CancelledError:
            self._discard(session)
            raise
        session.chars = 0
        self._release(session)
