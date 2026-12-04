"""Audio conditioning before Whisper (asr.condition_audio) and the live partials' context."""

from types import SimpleNamespace

import numpy as np
import pytest

import asr
from asr import Transcriber, condition_audio

SR = 16000
T = np.arange(2 * SR) / SR


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def tone(hz, amp):
    return (amp * np.sin(2 * np.pi * hz * T)).astype(np.float32)


def test_quiet_speech_is_raised_toward_the_target_level():
    out = condition_audio(tone(300, 0.01))
    assert rms(out) == pytest.approx(asr.TARGET_RMS, rel=0.05)


def test_the_gain_is_capped():
    out = condition_audio(tone(300, 0.001))
    assert rms(out) / rms(tone(300, 0.001)) == pytest.approx(asr.MAX_GAIN, rel=0.05)


def test_loud_audio_is_never_turned_down():
    loud = tone(300, 0.5)
    assert rms(condition_audio(loud)) == pytest.approx(rms(loud), rel=0.01)


def test_the_gain_stops_before_clipping():
    x = tone(300, 0.01)
    x[SR] = 0.5  # a click
    assert np.max(np.abs(condition_audio(x))) <= asr.PEAK_LIMIT + 1e-6


def test_pauses_between_words_dont_count_as_quietness():
    """Half speech, half silence: the speech is what is brought to the target."""
    x = tone(300, 0.03)
    x[SR:] = 0
    out = condition_audio(x)
    assert rms(out[: SR - 2000]) == pytest.approx(asr.TARGET_RMS, rel=0.1)


def test_rumble_is_removed_and_voice_kept():
    rumble, voice = tone(30, 0.2), tone(300, 0.2)
    out = condition_audio(rumble + voice)
    # Gain 1 here (already loud): compare the bands directly.
    spec = np.abs(np.fft.rfft(out))
    freqs = np.fft.rfftfreq(len(out), 1 / SR)
    assert spec[np.argmin(np.abs(freqs - 30))] < 0.01 * spec[np.argmin(np.abs(freqs - 300))]
    assert rms(out) == pytest.approx(rms(voice), rel=0.05)


def test_silence_and_tiny_inputs_stay_as_they_are():
    assert not np.any(condition_audio(np.zeros(SR, np.float32)))
    short = np.full(100, 0.001, np.float32)
    assert np.array_equal(condition_audio(short), short)
    assert condition_audio(np.zeros(SR, np.float32)).dtype == np.float32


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


def test_whisper_hears_the_conditioned_audio(tr):
    quiet = tone(300, 0.01)
    tr.transcribe(quiet, "it_en")
    tr.transcribe_partial(quiet, "it")
    assert len(tr.model.audio) == 3  # detection, final, partial
    for heard in tr.model.audio:
        assert rms(heard) == pytest.approx(asr.TARGET_RMS, rel=0.05)


def test_a_partial_gets_the_previous_sentence_as_its_prompt(tr):
    tr.transcribe_partial(tone(300, 0.1), "it", "", context="Questa è la prima parte.")
    assert tr.model.calls[-1]["initial_prompt"] == "Questa è la prima parte."


def test_a_partial_without_context_has_no_prompt(tr):
    tr.transcribe_partial(tone(300, 0.1), "it")
    assert tr.model.calls[-1]["initial_prompt"] is None


def test_a_partial_that_only_recites_its_context_is_not_shown(tr):
    tr.model.text = " la prima parte della lezione"
    assert tr.transcribe_partial(tone(300, 0.1), "it", context="Oggi vediamo la prima parte della lezione.") == ""
