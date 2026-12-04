from types import SimpleNamespace

import numpy as np
import pytest

from asr import ANY, IT_EN, Transcriber, all_languages, detect_among, is_fixed, normalize_language

AUDIO = np.zeros(16000, dtype=np.float32)


def test_modes_and_codes_are_accepted():
    assert normalize_language("any") == ANY
    assert normalize_language("it_en") == IT_EN
    assert normalize_language("it") == "it"
    assert normalize_language("fr") == "fr"
    assert normalize_language("zh") == "zh"


def test_old_auto_setting_keeps_meaning_italian_or_english():
    assert normalize_language("auto") == IT_EN


@pytest.mark.parametrize("bad", ["", "xx", "french", None, 3, "IT"])
def test_invalid_values_are_rejected(bad):
    assert normalize_language(bad) is None


def test_whisper_language_list():
    langs = all_languages()
    assert len(langs) >= 99
    assert {"it", "en", "fr", "de", "es", "zh", "ja"} <= set(langs)


def test_detection_scope():
    assert detect_among(IT_EN) == ("it", "en")
    assert detect_among(ANY) is None
    assert not is_fixed(ANY) and not is_fixed(IT_EN)
    assert is_fixed("it") and is_fixed("fr")


class FakeModel:
    """French is most likely overall; between Italian and English, Italian wins."""

    def __init__(self):
        self.calls = []

    def detect_language(self, audio):
        return "fr", 0.6, [("fr", 0.6), ("it", 0.25), ("en", 0.1), ("es", 0.05)]

    def transcribe(self, audio, **kw):
        self.calls.append(kw)
        seg = SimpleNamespace(text=" bonjour à tous les étudiants", compression_ratio=1.1, avg_logprob=-0.2, no_speech_prob=0.0)
        return iter([seg]), None


@pytest.fixture
def t():
    tr = Transcriber()
    tr.model = FakeModel()
    tr.status = "ready"
    return tr


def test_pick_language_any_takes_the_overall_best(t):
    assert t.pick_language(AUDIO, None) == ("fr", 0.6)


def test_pick_language_it_en_ignores_other_languages(t):
    lang, p = t.pick_language(AUDIO, ("it", "en"))
    assert lang == "it"
    assert p == pytest.approx(0.25 / 0.35)


@pytest.mark.parametrize(
    "setting, decoded_as",
    [("any", "fr"), ("it_en", "it"), ("auto", "it"), ("en", "en"), ("de", "de"), ("garbage", "it")],
)
def test_transcribe_uses_the_mode(t, setting, decoded_as):
    res = t.transcribe(AUDIO, setting)
    assert t.model.calls[-1]["language"] == decoded_as
    assert res["lang"] == decoded_as


def test_partial_drops_what_the_final_pass_would_reject():
    """Noise decoded as a fluent sentence (low confidence, probably not speech) isn't shown live."""
    from types import SimpleNamespace

    def piece(text, logprob, no_speech):
        return SimpleNamespace(text=text, avg_logprob=logprob, no_speech_prob=no_speech, compression_ratio=1.0)

    class Model:
        def transcribe(self, audio, **kw):
            return [piece("Allora cominciamo", -0.2, 0.1), piece("I'm going to go to the next level of", -0.8, 0.9)], None

    tr = Transcriber()
    tr.model = Model()
    assert tr.transcribe_partial(np.zeros(16000, np.float32), "it") == "Allora cominciamo"


class CountingModel(FakeModel):
    def __init__(self):
        super().__init__()
        self.detections = 0

    def detect_language(self, audio):
        self.detections += 1
        return super().detect_language(audio)


@pytest.fixture
def counted():
    tr = Transcriber()
    tr.model = CountingModel()
    tr.status = "ready"
    return tr


def test_a_sure_hint_from_the_partials_skips_detecting_again(counted):
    """Detecting is a whole extra pass of the encoder: the final reuses what the partials found."""
    res = counted.transcribe(AUDIO, "it_en", lang_hint=("en", 0.97))
    assert counted.model.detections == 0
    assert counted.model.calls[-1]["language"] == "en"
    assert (res["lang"], res["lang_prob"]) == ("en", 0.97)


@pytest.mark.parametrize(
    "setting, hint",
    [
        ("it_en", ("en", 0.6)),  # not sure enough
        ("it_en", ("fr", 0.99)),  # not one this mode chooses between
        ("it_en", ("", 0.99)),
        ("any", ("fr", 0.5)),
    ],
)
def test_an_unusable_hint_is_ignored(counted, setting, hint):
    counted.transcribe(AUDIO, setting, lang_hint=hint)
    assert counted.model.detections == 1


def test_any_mode_reuses_any_language(counted):
    counted.transcribe(AUDIO, "any", lang_hint=("de", 0.95))
    assert counted.model.detections == 0
    assert counted.model.calls[-1]["language"] == "de"


def test_a_fixed_language_ignores_the_hint(counted):
    res = counted.transcribe(AUDIO, "it", lang_hint=("en", 0.99))
    assert counted.model.detections == 0
    assert res["lang"] == "it"


def test_the_final_pass_caps_the_temperature_fallback(t):
    """faster-whisper's default goes up to 1.0 in six steps: on unclear audio that is six decodes."""
    t.transcribe(AUDIO, "it")
    assert t.model.calls[-1]["temperature"] == [0.0, 0.2, 0.4]
