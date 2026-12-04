"""The live partials' context: the previous sentence, as the final pass gets it."""

from types import SimpleNamespace

import numpy as np
import pytest

from asr import Transcriber

SR = 16000
T = np.arange(2 * SR) / SR


def tone(hz, amp):
    return (amp * np.sin(2 * np.pi * hz * T)).astype(np.float32)


class Model:
    """Records what Whisper is given."""

    def __init__(self, text=" Seconda parte della frase"):
        self.text = text
        self.calls = []
        self.audio = []
        self.hf_tokenizer = SimpleNamespace(encode=lambda s, add_special_tokens=False: SimpleNamespace(ids=s.split()))

    def detect_language(self, audio):
        self.audio.append(audio)
        return "it", 0.9, [("it", 0.9), ("en", 0.1)]

    def transcribe(self, audio, **kw):
        self.audio.append(audio)
        self.calls.append(kw)
        seg = SimpleNamespace(text=self.text, compression_ratio=1.1, avg_logprob=-0.2, no_speech_prob=0.0)
        return iter([seg]), None


@pytest.fixture
def tr():
    t = Transcriber()
    t.model = Model()
    t.status = "ready"
    return t


def test_a_partial_gets_the_previous_sentence_as_its_prompt(tr):
    tr.transcribe_partial(tone(300, 0.1), "it", "", context="Questa è la prima parte.")
    assert tr.model.calls[-1]["initial_prompt"] == "Questa è la prima parte."


def test_a_partial_without_context_has_no_prompt(tr):
    tr.transcribe_partial(tone(300, 0.1), "it")
    assert tr.model.calls[-1]["initial_prompt"] is None


def test_a_partial_that_only_recites_its_context_is_not_shown(tr):
    tr.model.text = " la prima parte della lezione"
    assert tr.transcribe_partial(tone(300, 0.1), "it", context="Oggi vediamo la prima parte della lezione.") == ""
