"""Claude Code and Antigravity kept running between sentences (see cli_translate for the CLIs).

Starting a CLI costs 1-3 s per sentence. Here a CLI stays running and gets one stream-json message
per sentence on stdin, so only the first sentence waits for the start (measured 2026-12-11, one
short sentence after the first: Claude Code sonnet about 1-3 s, Antigravity hydrogen-low about
2 s, against 2-3 s and 4-7 s with a fresh process each time).

A running CLI keeps the conversation, which grows with every sentence. Once the text sent and
received since the last compaction passes COMPACT_CHARS, the session is told to /compact (both
CLIs have the command) and keeps only the course topic and the terms settled so far. Every
message still carries its own context and glossary, so no translation depends on what the summary
kept.

Sessions are pooled per CLI and settings: final translations run two at a time and live drafts
next to them, so up to POOL_SIZE sessions run side by side. A session left idle for IDLE_TIMEOUT
is stopped, and so is one that times out, exits or fails mid-turn; a translation the client gives
up on is read to its end in the background so the session stays usable.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import tempfile
import threading
from collections.abc import AsyncIterator

import cli_translate as ct
from translate import TranslateError

# Characters sent and received since the last compaction (or the start) that trigger /compact.
COMPACT_CHARS = 30_000
COMPACT_TIMEOUT = 120.0
COMPACT_PROMPT = "/compact 只保留：课程主题、已确定的术语及其译法、说话人的用语习惯。不要保留逐句的原文和译文。"
# Sessions per CLI and settings.
POOL_SIZE = 3
# Seconds a session may sit unused before it is stopped.
IDLE_TIMEOUT = 300.0


class _Exited(Exception):
    """The CLI exited (its stdout closed)."""


class _Session:
    def __init__(self, provider_id: str, key: tuple) -> None:
        self.provider = ct.PROVIDERS[provider_id]
        self.key = key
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
        except OSError as e:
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

    @property
    def alive(self) -> bool:
        return not self.closed and self.proc is not None and self.proc.poll() is None

    def discard_pending(self) -> None:
        """Drop lines left over from an earlier turn (an EOF is kept)."""
        while not self.queue.empty():
            if self.queue.get_nowait() is None:
                self.queue.put_nowait(None)
                return

    async def send(self, line: str) -> None:
        def write() -> None:
            self.proc.stdin.write(line.encode("utf-8"))
            self.proc.stdin.flush()

        try:
            await asyncio.to_thread(write)
        except (OSError, ValueError) as e:
            raise _Exited() from e
        self.chars += len(line)

    async def next_event(self, deadline: float) -> dict:
        """The next JSON event; TimeoutError past the deadline, _Exited once the CLI has exited."""
        while True:
            remaining = deadline - self.loop.time()
            if remaining <= 0:
                raise TimeoutError
            line = await asyncio.wait_for(self.queue.get(), remaining)
            if line is None:
                self.queue.put_nowait(None)  # later reads see the exit too
                raise _Exited()
            line = line.decode("utf-8", "replace").strip()
            if not line.startswith("{"):
                continue
            try:
                return json.loads(line)
            except ValueError:
                continue

    async def stderr_tail(self) -> str:
        if self.stderr_thread is not None:
            await asyncio.to_thread(self.stderr_thread.join, 1.0)
        return ct._stderr_tail(bytes(self.stderr))

    def stop(self) -> None:
        """Stop the CLI and remove its folder (blocking: run in a thread)."""
        if self.proc is not None:
            ct._close(self.proc.stdin)
            ct._kill_tree(self.proc)
        if self.workdir is not None:
            self.workdir.cleanup()


class CliPool:
    """Running CLI sessions, reused from one translation to the next."""

    def __init__(self) -> None:
        self._sessions: list[_Session] = []
        self._changed = asyncio.Event()  # set (and replaced) whenever a session frees up or goes
        self._tasks: set[asyncio.Task] = set()  # drains and compactions
        self._stopping: set[asyncio.Future] = set()  # sessions being stopped

    async def run(self, provider_id: str, config: dict, system: str, user: str) -> AsyncIterator[str]:
        """Yield the translation's text deltas, as cli_translate.run_cli does."""
        provider = ct.PROVIDERS[provider_id]
        exe = ct.find_exe(provider)
        args = provider.session_args(config, system)
        key = (provider_id, exe, tuple(args))
        message = provider.session_message(system, user)
        loop = asyncio.get_running_loop()
        deadline = loop.time() + ct.CLI_TIMEOUT

        for attempt in range(2):
            session = await self._acquire(provider_id, key, exe, args, deadline)
            reused = session.turns > 0
            session.discard_pending()
            got_text = False
            sent = False
            ended = False
            exited = False
            try:
                await session.send(message)
                sent = True
                session.turns += 1
                while True:
                    event = await session.next_event(deadline)
                    ended = provider.turn_end(event)
                    delta = provider.parse(event)  # raises on an error result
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
                # An error result ends the turn and leaves the session usable; any other error
                # leaves it in an unknown state.
                if ended:
                    self._release(session)
                else:
                    self._discard(session)
                raise
            except BaseException:
                # The client went away (the generator was closed or cancelled) mid-turn.
                if sent and session.alive:
                    self._spawn_task(self._drain(session, deadline))
                else:
                    self._discard(session)
                raise

            if exited:
                err = await session.stderr_tail()
                self._discard(session)
                if reused and not got_text and attempt == 0:
                    continue  # it had stopped while idle: once more with a new one
                raise TranslateError(f"{provider.name} 意外退出" + (f"：{err}" if err else ""))
            self._release(session)
            if not got_text:
                raise TranslateError(f"{provider.name} 没有返回译文")
            return

    async def close(self) -> None:
        sessions, self._sessions = self._sessions, []
        for s in sessions:
            s.closed = True
        for task in list(self._tasks):
            task.cancel()
        await asyncio.gather(*(asyncio.to_thread(s.stop) for s in sessions), *self._stopping)

    # ------------------------------------------------------------------ sessions

    async def _acquire(self, provider_id: str, key: tuple, exe: str, args: list[str], deadline: float) -> _Session:
        loop = asyncio.get_running_loop()
        while True:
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
                s = _Session(provider_id, key)
                s.start(exe, args)
                self._sessions.append(s)
                return s
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise TranslateError(f"{ct.PROVIDERS[provider_id].name} 超过 {int(ct.CLI_TIMEOUT)} 秒没有空闲会话")
            try:
                await asyncio.wait_for(changed.wait(), remaining)
            except TimeoutError:
                pass

    def _notify(self) -> None:
        self._changed.set()
        self._changed = asyncio.Event()

    def _release(self, session: _Session) -> None:
        if session.closed:
            return
        if session.chars >= COMPACT_CHARS:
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
            while not session.provider.turn_end(await session.next_event(deadline)):
                pass
        except (TimeoutError, _Exited):
            self._discard(session)
            return
        except asyncio.CancelledError:
            self._discard(session)
            raise
        self._release(session)

    async def _compact(self, session: _Session) -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + COMPACT_TIMEOUT
        provider = session.provider
        try:
            session.discard_pending()
            await session.send(provider.session_message("", COMPACT_PROMPT))
            while True:
                event = await session.next_event(deadline)
                if provider.turn_end(event):
                    provider.parse(event)  # raises if the compaction failed
                    break
        except (TimeoutError, _Exited, TranslateError):
            self._discard(session)  # the next translation starts a new one
            return
        except asyncio.CancelledError:
            self._discard(session)
            raise
        session.chars = 0
        self._release(session)
