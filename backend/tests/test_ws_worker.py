"""The /ws transcription worker, with the VAD and Whisper replaced by fakes."""

from contextlib import contextmanager

import numpy as np
import pytest
from fastapi.testclient import TestClient

import server
from vad import Segment


class FakeSegmenter:
    """Every audio message is one finished 1 s segment."""

    def __init__(self, model, params=None):
        self.params = params
        self.index = 0
        self.speaking = False
        self.frames_seen = 0

    def reset(self):
        self.index = 0

    def feed(self, pcm):
        self.index += 1
        return [Segment(start=float(self.index), audio=np.zeros(16000, np.float32), index=self.index)]

    def flush(self):
        return []

    def take_dropped(self):
        return []

    def take_peak_prob(self):
        return 0.0

    def current_audio(self):
        return None

    def committed_frames(self):
        return 0


class FakeTranscriber:
    def __init__(self, status):
        self.status = status
        self.error = ""
        self.model_name = "fake"
        self.device = "cpu"
        self.compute_type = "int8"
        self.calls = 0

    def transcribe(self, audio, language="auto", prompt="", context="", context_lang=""):
        self.calls += 1
        return {"lang": "it", "lang_prob": 1.0, "text": f"testo {self.calls}", "asr_ms": 1}


@pytest.fixture
def fake(monkeypatch):
    t = FakeTranscriber("loading")
    monkeypatch.setattr(server, "transcriber", t)
    monkeypatch.setattr(server, "Segmenter", FakeSegmenter)
    monkeypatch.setattr(server, "SileroModel", lambda: None)
    monkeypatch.setattr(server, "load_model_in_background", lambda: None)
    monkeypatch.setattr(server, "MODEL_WAIT_POLL_S", 0.01, raising=False)
    return t


@contextmanager
def session():
    """A started /ws session; always closed, so a failing assertion can't hang TestClient."""
    # Host as the browser sends it (TestClient's default "testserver" is refused by guard.py).
    with TestClient(server.app, base_url="http://127.0.0.1:8765") as client, client.websocket_connect("ws://127.0.0.1:8765/ws") as sock:
        assert sock.receive_json()["type"] == "status"
        sock.send_json({"type": "config", "asr": {"partial": False}})
        sock.send_json({"type": "start"})
        yield sock


def read_until(sock, pred, limit=200):
    """Messages up to and including the first one matching pred."""
    seen = []
    for _ in range(limit):
        m = sock.receive_json()
        seen.append(m)
        if pred(m):
            return seen
    raise AssertionError(f"no matching message in {seen}")


def test_speech_during_model_load_is_kept_and_transcribed_once_ready(fake):
    with session() as sock:
        for _ in range(3):
            sock.send_bytes(b"\0" * 3200)
        seen = read_until(sock, lambda m: m["type"] == "error" or (m["type"] == "backlog" and m["pending"] == 3))
        assert not [m for m in seen if m["type"] in ("segment", "error")]
        assert fake.calls == 0

        fake.status = "ready"
        seen = read_until(sock, lambda m: m["type"] == "segment")
        segment = seen[-1]
        # All three waited and are caught up in one merged pass.
        assert segment["merged"] == 3
        assert segment["index"] == 3
        assert read_until(sock, lambda m: m["type"] == "backlog")[-1]["pending"] == 0


def test_failed_model_reports_an_error_per_batch(fake):
    fake.status = "error"
    with session() as sock:
        sock.send_bytes(b"\0" * 3200)
        err = read_until(sock, lambda m: m["type"] == "error")[-1]
        assert "模型加载失败" in err["message"]


def test_worker_survives_an_unexpected_error(fake, monkeypatch):
    fake.status = "ready"
    real = server.take_batch
    calls = []

    def flaky(first, queue):
        calls.append(first.index)
        if len(calls) == 1:
            raise RuntimeError("boom")
        return real(first, queue)

    monkeypatch.setattr(server, "take_batch", flaky)
    with session() as sock:
        sock.send_bytes(b"\0" * 3200)  # segment 1: the worker hits the error
        read_until(sock, lambda m: m["type"] == "backlog")
        sock.send_bytes(b"\0" * 3200)  # segment 2: must still be transcribed
        seg = read_until(sock, lambda m: m["type"] == "segment")[-1]
        assert seg["index"] == 2
        assert seg["text"] == "testo 1"


def test_results_carry_their_capture_run_after_a_restart(fake):
    """Speech of run 1 still queued when run 2 starts is transcribed and labelled as run 1."""
    with session() as sock:
        sock.send_json({"type": "start", "run": 1})
        sock.send_bytes(b"\0" * 3200)
        read_until(sock, lambda m: m["type"] == "backlog" and m["pending"] == 1)
        sock.send_json({"type": "stop"})
        sock.send_json({"type": "start", "run": 2})
        sock.send_bytes(b"\0" * 3200)
        read_until(sock, lambda m: m["type"] == "backlog" and m["pending"] == 2)

        fake.status = "ready"
        segs = []
        for _ in range(2):
            segs.append(read_until(sock, lambda m: m["type"] == "segment")[-1])
        # Never merged across runs, and each result names its own run.
        assert [(s["run"], s["merged"]) for s in segs] == [(1, 1), (2, 1)]


def test_partial_of_a_dropped_segment_is_not_sent_after_the_drop(fake, monkeypatch):
    """A noise burst: its live transcription is still running when the segment is discarded as
    too short. The text must not reach the page afterwards, where nothing would replace it."""
    import threading

    release = threading.Event()

    class NoiseThenSpeech(FakeSegmenter):
        def feed(self, pcm):
            self.calls = getattr(self, "calls", 0) + 1
            self.frames_seen += 100
            if self.calls == 1:  # the burst begins: a partial is started
                self.index, self.speaking = 1, True
                return []
            if self.calls == 2:  # too little speech: segment 1 is dropped
                self.speaking, self.dropped = False, [1]
                return []
            self.index = 2
            return [Segment(start=2.0, audio=np.zeros(16000, np.float32), index=2)]

        def take_dropped(self):
            out, self.dropped = getattr(self, "dropped", []), []
            return out

        def current_audio(self):
            return np.zeros(16000, np.float32) if self.speaking else None

    def transcribe_partial(audio, lang, prompt=""):
        release.wait(5)
        return "I'm going to go to the next level of"

    fake.status = "ready"
    fake.transcribe_partial = transcribe_partial
    monkeypatch.setattr(server, "Segmenter", NoiseThenSpeech)
    with session() as sock:
        sock.send_json({"type": "config", "asr": {"partial": True, "language": "en"}})
        sock.send_bytes(b"\0" * 3200)
        sock.send_bytes(b"\0" * 3200)
        seen = read_until(sock, lambda m: m["type"] == "partial_drop")
        release.set()
        sock.send_bytes(b"\0" * 3200)
        seen += read_until(sock, lambda m: m["type"] == "segment")
        assert not [m for m in seen if m["type"] == "partial"]


def hint_for(items, run=1, index=3, lang="en", prob=0.95):
    import threading
    from types import SimpleNamespace

    s = SimpleNamespace(run=run, lang_lock=threading.Lock(), detected_index=index, detected_lang=lang, detected_prob=prob)
    return server.AudioSession.lang_hint(s, items)


def seg(index, run=1):
    return Segment(start=0.0, audio=np.zeros(16000, np.float32), index=index, run=run)


def test_the_final_pass_gets_the_language_its_partials_detected():
    assert hint_for([seg(3)]) == ("en", 0.95)


@pytest.mark.parametrize(
    "items, kw",
    [
        ([seg(4)], {}),  # detected for another segment
        ([seg(3, run=0)], {}),  # the same index in an older run
        ([seg(3), seg(4)], {}),  # merged: the partials never saw this audio together
        ([seg(3)], {"lang": ""}),  # nothing detected (yet, or the mode changed)
    ],
)
def test_no_language_hint_when_it_may_not_be_this_audios(items, kw):
    assert hint_for(items, **kw) is None


def context_for(seg_start_frame, **kw):
    from types import SimpleNamespace

    s = SimpleNamespace(use_context=True, ctx_text="Prima frase.", ctx_lang="it", ctx_run=1, ctx_end=10.0, run=1,
                        bases={1: 0}, seg=SimpleNamespace(seg_start_frame=seg_start_frame))
    for k, v in kw.items():
        setattr(s, k, v)
    return server.AudioSession.partial_context(s)


def test_partials_get_the_context_their_final_will_get():
    frame = 12.0 * 16000 / server.FRAME  # the segment starts at 12 s, 2 s after the last final ended
    assert context_for(frame) == ("Prima frase.", "it")


@pytest.mark.parametrize(
    "start_s, kw",
    [
        (30.0, {}),  # too long after the last final
        (9.0, {}),  # starts before the last final's audio ended (it is still being answered)
        (12.0, {"use_context": False}),
        (12.0, {"ctx_run": 0}),  # the context is from an earlier run
        (12.0, {"ctx_text": ""}),
    ],
)
def test_no_partial_context_when_the_final_would_get_none(start_s, kw):
    assert context_for(start_s * 16000 / server.FRAME, **kw) == ("", "")
