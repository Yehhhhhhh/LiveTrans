"""faster-whisper wrapper: Italian / English by default, any Whisper language on request."""

from __future__ import annotations

import logging
import os
import re
import site
import time
from pathlib import Path

import numpy as np

log = logging.getLogger("livetrans.asr")

LANGS = ("it", "en")

# Recognition-language setting: ANY (detect among all of Whisper's languages), IT_EN (each
# segment either Italian or English, the default), or one fixed language code.
ANY, IT_EN = "any", "it_en"


def all_languages() -> tuple[str, ...]:
    """Language codes Whisper (multilingual models) can recognise."""
    try:
        from faster_whisper.tokenizer import _LANGUAGE_CODES
    except ImportError:  # private name; fall back to the pair this app is built around
        return LANGS
    return tuple(_LANGUAGE_CODES)


def normalize_language(value: object) -> str | None:
    """The setting as used here, or None if it isn't valid. "auto" is the old name of IT_EN."""
    if value == "auto":
        return IT_EN
    if value in (ANY, IT_EN) or (isinstance(value, str) and value in all_languages()):
        return value
    return None


def detect_among(mode: str) -> tuple[str, ...] | None:
    """Languages to choose between when detecting (None = all), for a non-fixed mode."""
    return LANGS if mode == IT_EN else None


def is_fixed(mode: str) -> bool:
    return mode not in (ANY, IT_EN)

# Subtitle credits and video outros Whisper hallucinates on noise or silence. A lecturer doesn't
# say them, so an output containing one is dropped whole. Phrases a lecturer might say too
# ("grazie per l'attenzione", "iscriviti", a web address) are in STOCK_PHRASES / _URL instead.
HALLUCINATIONS = re.compile(
    r"(amara\.org|sottotitoli (creati|a cura|e revisione)|grazie per (la visione|aver guardato)"
    r"|thanks? (you )?for watching)",
    re.I,
)

# Whole outputs Whisper produces on noise / silence (outro-subtitle habits). Matched against
# each clause of the segment text, after repeats are collapsed: the segment is dropped only when
# every clause is one, so real sentences containing them survive ("Grazie per l'attenzione, ci
# vediamo giovedì", "Iscriviti all'esame entro venerdì", "Subscribe to the mailing list").
STOCK_PHRASES = re.compile(
    r"^(grazie( a tutti| mille| ancora| a voi)?|thank you( (very much|all|everyone|so much))?|thanks"
    r"|ciao( a tutti)?|bye( bye)?|wtf|you|buona (visione|serata|giornata)|alla prossima"
    r"|grazie per l[' ]?attenzione|(please )?subscribe( to (my|our|the) channel)?|like and subscribe"
    r"|iscriviti( al (mio |nostro )?canale)?)$",
    re.I,
)

# A web address, with its path, query or fragment. An output that is nothing but one is a credit
# line ("www.fema.gov", "example.com/course"); a sentence mentioning one ("Le slide sono su
# www.polimi.it") is speech.
_URL = re.compile(r"(?:https?://|www\.)\S+|\b[\w-]+(?:\.[\w-]+)*\.(?:com|org|net|gov)\b(?:[/?#]\S*)?", re.I)

# Ignored when deciding whether an output only echoes the prompt.
FUNCTION_WORDS = {"e", "di", "a", "la", "il", "le", "and", "the", "of", "to"}
_CLAUSE = re.compile(r"[.,;:!?…]+")

_WORD = re.compile(r"[\w']+", re.U)


def _norm(token: str) -> str:
    return " ".join(_WORD.findall(token.lower()))


def collapse_repeats(text: str) -> str:
    """Collapse Whisper repeat loops to one copy: a word or phrase repeated 3+ times
    ("ruota, ruota, ruota" -> "ruota,"), or a sentence of 8+ words repeated 2+ times.
    A truncated copy of the unit trailing the loop is dropped too."""
    tokens = text.split()
    norm = [_norm(t) for t in tokens]
    out: list[str] = []
    i = 0
    while i < len(tokens):
        best_n, best_count = 0, 1
        for n in range(1, (len(tokens) - i) // 2 + 1):
            min_repeats = 2 if n >= 8 else 3
            if i + n * min_repeats > len(tokens):
                continue
            unit = norm[i : i + n]
            if not any(unit):
                continue
            count = 1
            while norm[i + count * n : i + (count + 1) * n] == unit:
                count += 1
            if count >= min_repeats and count * n > best_count * best_n:
                best_n, best_count = n, count
        if best_n:
            out.extend(tokens[i : i + best_n])
            i += best_n * best_count
            # A partial result often ends mid-way through yet another copy.
            unit = norm[i - best_n : i]
            tail = 0
            while tail < best_n and i + tail < len(norm) and norm[i + tail] == unit[tail]:
                tail += 1
            if tail >= 2 and i + tail == len(norm):
                i += tail
        else:
            out.append(tokens[i])
            i += 1
    return " ".join(out)


def split_prompt(prompt: str) -> tuple[set[str], set[str]]:
    """Words of the course hint and of the glossary terms in a Whisper prompt.

    app.js builds the prompt as "<course hint>. <term>, <term>, ..." (the hint is set in
    设置 → 识别, blank by default), or just
    "<term>, <term>, ..." when the hint is empty, or "<course hint>. " when there are no terms:
    the hint is everything before the first ". ".
    """
    if not prompt:
        return set(), set()
    hint, sep, terms = prompt.partition(". ")
    if not sep:
        hint, terms = "", prompt
    hint_words = set(_WORD.findall(hint.lower()))
    return hint_words, set(_WORD.findall(terms.lower())) - hint_words


def clean_text(text: str, prompt: str = "") -> str:
    """Return the text with repeat loops collapsed, or "" if it looks like a hallucination."""
    return clean_text_why(text, prompt)[0]


def clean_text_why(text: str, prompt: str = "") -> tuple[str, str]:
    """clean_text's result, and why it is "" when the text had something in it: "phrase: <the
    phrase it matched>", "url only", "filler", "stock phrase", "no words", "hint echo" or
    "glossary echo". The reason is "" when the text is kept (or was empty). For tools/replay.py."""
    raw = text.strip()
    text = collapse_repeats(raw)
    if not text:
        return "", ""
    phrase = HALLUCINATIONS.search(text)
    if phrase:
        return "", f"phrase: {phrase.group(0).lower()}"
    if _URL.search(text):
        rest = _WORD.findall(_URL.sub(" ", text).lower())
        if all(w in FUNCTION_WORDS for w in rest):
            return "", "url only"
    words = _WORD.findall(text.lower())
    # A loop of one or two filler words ("e e e e", "si si si") has nothing worth showing.
    if len(words) <= 2 and text != raw:
        return "", "filler"
    # Every clause a stock phrase ("Grazie, grazie.", "Grazie. Grazie a tutti.").
    clauses = [" ".join(_WORD.findall(c)) for c in _CLAUSE.split(text.lower())]
    if all(STOCK_PHRASES.match(c) for c in clauses if c):
        return "", "stock phrase" if words else "no words"
    # Echo of the glossary prompt: content words that all come from the prompt (or its course
    # hint) are Whisper reciting its prompt, not the lecturer speaking.
    content = [w for w in words if w not in FUNCTION_WORDS]
    hint, vocab = split_prompt(prompt)
    # Only a real echo of the hint: at least two of its content words (a hint with a single content
    # word can't be told apart). A lecturer saying just "Economics." under the hint
    # "Economics lecture" is speech, not an echo.
    hint_content = hint - FUNCTION_WORDS
    echo_min = min(2, len(hint_content))
    if hint and content and all(w in hint for w in content) and len(set(content)) >= echo_min:
        return "", "hint echo"
    if vocab and len(content) >= 3 and all(w in vocab or w in hint for w in content):
        return "", "glossary echo"
    return text, ""


def note_dropped(dropped: list | None, text: str, why: str) -> None:
    """Add (text, reason) to `dropped` (see Transcriber.transcribe) when text was thrown away."""
    text = " ".join(text.split())
    if why and text and dropped is not None:
        dropped.append((text, why))


# The final pass's temperature fallback. faster-whisper's default goes up to 1.0 in six steps, each
# sampled best_of times: on audio it can't make out, a single segment is decoded six times over,
# a delay spike, and what the high temperatures produce is mostly thrown away by unreliable().
FINAL_TEMPERATURES = (0.0, 0.2, 0.4)

# A language the live partials already detected for a segment (on at least
# server.PARTIAL_LANG_LOCK_S of its audio) is reused by its final pass when it was this sure:
# detecting again costs a whole extra pass of the encoder, the larger part of a final's time.
LANG_REUSE_MIN_PROB = 0.9

# Audio conditioning before Whisper (condition_audio). The VAD has its own level control
# (vad.SegmenterParams.agc_*), but Whisper used to get the raw capture: a lecturer far from the
# microphone reaches it at a small fraction of the level it was trained on, under the room's
# low-frequency rumble (ventilation, projector fans, traffic).
SR = 16000
HIGHPASS_HZ = 80.0  # below the lowest voice fundamentals; only rumble lives there
HIGHPASS_RAMP_HZ = 40.0  # a smooth edge, so the filter doesn't ring
TARGET_RMS = 0.06  # about -24 dBFS: the level of close, clear speech
MAX_GAIN = 10.0  # quiet speech is raised up to 20 dB; louder audio is never turned down
PEAK_LIMIT = 0.95  # the gain stops where the loudest sample would clip
LEVEL_FRAME = 512  # 32 ms frames for measuring the speech level
SILENT_RMS = 1e-4  # a segment this quiet has nothing to raise


def condition_audio(audio: np.ndarray) -> np.ndarray:
    """The segment as Whisper should hear it: rumble below HIGHPASS_HZ removed, and quiet speech
    raised toward TARGET_RMS. The level is measured on the louder half of the 32 ms frames, so
    the pauses between words don't count as quietness. Loud audio keeps its level."""
    x = np.asarray(audio, dtype=np.float32)
    if len(x) < LEVEL_FRAME:
        return x
    spec = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(len(x), 1 / SR)
    lo = HIGHPASS_HZ - HIGHPASS_RAMP_HZ
    ramp = np.clip((freqs - lo) / HIGHPASS_RAMP_HZ, 0.0, 1.0)
    spec *= 0.5 - 0.5 * np.cos(np.pi * ramp)  # raised-cosine edge from lo to HIGHPASS_HZ
    x = np.fft.irfft(spec, n=len(x)).astype(np.float32)
    n = len(x) // LEVEL_FRAME
    frames = x[: n * LEVEL_FRAME].reshape(n, LEVEL_FRAME)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    loud = rms[rms >= np.median(rms)]
    level = float(np.sqrt(np.mean(loud * loud)))
    if level < SILENT_RMS:
        return x
    peak = float(np.max(np.abs(x))) or 1.0
    gain = min(MAX_GAIN, TARGET_RMS / level, PEAK_LIMIT / peak)
    return x * gain if gain > 1.0 else x


# faster-whisper keeps only the last 223 tokens of a prompt (half of Whisper's 448-token window,
# see WhisperModel.get_prompt) and silently drops what comes before; stay a little under that.
PROMPT_TOKENS = 215


def prompt_parts(prompt: str) -> tuple[str, list[str]]:
    """The course hint and the glossary terms of the page's prompt (built as split_prompt says)."""
    hint, sep, rest = prompt.partition(". ")
    if not sep:
        hint, rest = "", prompt
    return hint.strip(), [t.strip() for t in rest.strip().rstrip(".").split(", ") if t.strip()]


def fit_prompt(count, prompt: str, context: str = "") -> str:
    """The Whisper prompt for one segment: `prompt` (see split_prompt) followed by `context`, the
    text recognized just before, cut down to PROMPT_TOKENS so that nothing is dropped silently.

    The previous sentence goes last because Whisper reads its prompt as the transcript so far:
    it continues in that spelling, casing and vocabulary. What gives way when it doesn't all fit:
    first the glossary terms from the end (app.js lists the newest terms first), then the start
    of the context. The course hint always stays. `count` returns the number of tokens of a text.
    """
    context = context.strip()
    if not prompt and not context:
        return ""
    hint, terms = prompt_parts(prompt)
    head = f"{hint}. " if hint else ""

    budget = PROMPT_TOKENS - (count(head) if head else 0)
    while context and count(context) > budget:
        words = context.split()
        if len(words) > 1:
            context = " ".join(words[max(1, len(words) // 8):])
        else:  # Chinese, Japanese…: no spaces to cut at
            context = context[max(1, len(context) // 8):]
    budget -= count(context) if context else 0

    kept = []
    for term in terms:
        budget -= count(term + ",")
        if budget < 0:
            break
        kept.append(term)
    text = head + (", ".join(kept) + "." if kept else "")
    return f"{text.rstrip()} {context}".strip() if context else text


def reusable_hint(hint: tuple[str, float] | None, mode: str) -> bool:
    """Whether a language the partials detected (see Transcriber.transcribe) can stand in for
    detecting it again under the recognition-language `mode` (not a fixed one)."""
    if not hint:
        return False
    lang, prob = hint
    among = detect_among(mode)
    return bool(lang) and (among is None or lang in among) and prob >= LANG_REUSE_MIN_PROB


def echoes_context(text: str, context: str) -> bool:
    """Whether `text` is just the end of `context` again. On noise or a breath Whisper sometimes
    recites the end of its prompt instead of transcribing; a real sentence repeated word for word
    is much rarer, and short ones ("Va bene.") are left alone."""
    words = _WORD.findall(text.lower())
    before = _WORD.findall(context.lower())
    if len(words) >= 4:
        return before[-len(words):] == words
    # Chinese, Japanese…: written without spaces, a whole clause is one "word" here, so
    # compare the characters instead.
    flat = "".join(words)
    unspaced = any(ord(c) >= 0x2E80 for c in flat)
    return unspaced and len(flat) >= 8 and "".join(before).endswith(flat)


def unreliable(s) -> bool:
    """Whether a decoded Whisper segment should be thrown away: still a repeat loop, very unsure,
    or probably not speech at all. On noise, music or a breath Whisper writes a fluent sentence
    anyway ("I'm going to go to the next level of..."); these scores are what gives it away."""
    return bool(unreliable_why(s))


def unreliable_why(s) -> str:
    """Why unreliable(s) holds ("repeats: …", "unsure: …", "no speech: …", with the score), or ""."""
    if s.compression_ratio > 2.4:
        return f"repeats: compression ratio {s.compression_ratio:.2f}"
    if s.avg_logprob < -1.0:
        return f"unsure: avg logprob {s.avg_logprob:.2f}"
    if s.no_speech_prob > 0.5 and s.avg_logprob < -0.5:
        return f"no speech: probability {s.no_speech_prob:.2f}"
    return ""


def setup_cuda_dlls() -> None:
    """Make the pip-installed CUDA/cuDNN DLLs (nvidia-*-cu12) loadable on Windows."""
    if os.name != "nt":
        return
    roots = [Path(p) for p in site.getsitepackages()]
    try:
        roots.append(Path(site.getusersitepackages()))
    except Exception:
        pass
    found = []
    for root in roots:
        for bin_dir in (root / "nvidia").glob("*/bin"):
            if bin_dir.is_dir():
                found.append(str(bin_dir))
    for d in found:
        os.add_dll_directory(d)
    if found:
        os.environ["PATH"] = os.pathsep.join(found + [os.environ.get("PATH", "")])


# The files of a faster-whisper model (as faster_whisper.utils.download_model fetches them).
MODEL_FILES = ["config.json", "preprocessor_config.json", "model.bin", "tokenizer.json", "vocabulary.*"]
PROGRESS_INTERVAL_S = 0.5


class _NoOutput:
    """Where the download's progress bars print: nowhere."""

    def write(self, text: str) -> None:
        pass

    def flush(self) -> None:
        pass


def fetch_model(name: str, report) -> str:
    """Download the model's files (or find them in the cache) and return their folder.

    faster-whisper downloads a model by itself, but with the progress bars switched off, and a
    3 GB download that shows nothing looks like a hang. This does the same download with bars
    that call `report(done, total, rate)` (bytes, bytes, bytes per second or None) instead of
    printing, at most every PROGRESS_INTERVAL_S. Nothing is reported for a model already cached.
    """
    import huggingface_hub
    from faster_whisper.utils import _MODELS
    from tqdm import tqdm

    repo = name if "/" in name else _MODELS[name]
    bars: list = []
    last = [0.0]

    class Bar(tqdm):
        def __init__(self, *args, **kwargs):
            kwargs["file"] = _NoOutput()
            kwargs["disable"] = False
            super().__init__(*args, **kwargs)
            if self.unit == "B":
                bars.append(self)

        def update(self, n=1):
            out = super().update(n)
            # Two byte bars: received from the network, and written to disk (which lags behind,
            # in bursts). The first to move shows progress; the smaller total is the real size,
            # the other one is stretched by the library when more bytes arrive than expected.
            totals = [b.total for b in bars if b.total]
            now = time.monotonic()
            if self.unit == "B" and totals and now - last[0] >= PROGRESS_INTERVAL_S:
                last[0] = now
                total = min(totals)
                report(min(max(b.n for b in bars), total), total, self.format_dict.get("rate"))
            return out

    return huggingface_hub.snapshot_download(repo, allow_patterns=MODEL_FILES, tqdm_class=Bar)


class Transcriber:
    def __init__(self) -> None:
        self.model = None
        self.status = "idle"  # idle | loading | ready | error
        self.error = ""
        self.device = ""
        self.compute_type = ""
        self.model_name = ""
        # (model, compute type) the loaded model was asked for with; compute_type above is the
        # one in use ("auto" resolved). None while nothing is loaded.
        self.choice: tuple[str, str] | None = None
        # (done, total, rate) of the model download in progress, in bytes (rate: per second or
        # None); None when nothing is being downloaded. on_progress is called when it changes.
        self.progress: tuple[int, int, float | None] | None = None
        self.on_progress = lambda: None

    def load(
        self,
        model_name: str,
        device: str = "auto",
        compute_type: str = "auto",
        fallback: tuple[str, str] | None = None,
    ) -> None:
        """Load a model. `fallback` is a (model, compute type) to load instead when that fails.

        The status stays "loading" until the outcome of both is known: whatever waits for the
        model (see server.wait_for_model) must not act on a failure that is about to be repaired.
        """
        self.status = "loading"
        error = self._load(model_name, device, compute_type)
        if error and fallback and fallback != (model_name, compute_type):
            first = error
            error = self._load(fallback[0], device, fallback[1])
            if error:
                error = f"{first}; {error}"
            else:
                self.error = f"{model_name}（{compute_type}）加载失败，已换回 {fallback[0]}（{fallback[1]}）。{first}"
        if error:
            self.model, self.choice = None, None
            self.error = "模型加载失败：" + error
            self.status = "error"
        else:
            self.status = "ready"

    @property
    def engine(self):
        """The AlignAtt model (alignatt.py) when one is loaded, which then answers the calls below."""
        return self.model if getattr(self.model, "alignatt", False) else None

    def _load_alignatt(self, model_name: str, device: str) -> str:
        from alignatt import AlignAttModel, available

        if not available():
            return "AlignAtt 需要先安装 PyTorch 版 Whisper：.venv\\Scripts\\python -m pip install -r backend\\requirements-alignatt.txt"
        errors = []
        for dev in [d for d in ("cuda", "cpu") if device in ("auto", d)]:
            try:
                t0 = time.time()
                model = AlignAttModel(model_name, dev, self._report)
                self.model, self.device, self.compute_type = model, dev, model.compute_type
                self.error = "" if dev == "cuda" or device == "cpu" else "未能使用 GPU，已回退到 CPU：" + "; ".join(errors)
                log.info("Loaded %s on %s/%s in %.1fs", model_name, dev, model.compute_type, time.time() - t0)
                return ""
            except Exception as e:  # noqa: BLE001 - report any failure and try the next device
                log.exception("Failed to load %s on %s", model_name, dev)
                errors.append(f"{dev}: {e}")
            finally:
                self.progress = None
                self.on_progress()
        return "; ".join(errors)

    def _load(self, model_name: str, device: str, compute_type: str) -> str:
        """Try to load a model: "" when it is loaded, else what went wrong."""
        if model_name.startswith("alignatt-"):
            self.model_name = model_name
            error = self._load_alignatt(model_name, device)
            if not error:
                # Its precision is fixed (float16 on a GPU); the compute-type choice doesn't apply.
                self.choice = (model_name, compute_type)
            return error

        from faster_whisper import WhisperModel

        self.model_name = model_name
        path = model_name
        if not os.path.isdir(model_name):
            try:
                path = fetch_model(model_name, self._report)
            except Exception:  # noqa: BLE001 - let faster-whisper try, and report its error
                log.exception("Downloading %s with progress failed", model_name)
            finally:
                self.progress = None
                self.on_progress()
        attempts = []
        if device in ("auto", "cuda"):
            attempts.append(("cuda", "float16" if compute_type == "auto" else compute_type))
        if device in ("auto", "cpu"):
            attempts.append(("cpu", "int8" if compute_type == "auto" else compute_type))
        errors = []
        for dev, ct in attempts:
            try:
                t0 = time.time()
                model = WhisperModel(path, device=dev, compute_type=ct)
                # Warm up so the first real segment doesn't pay CUDA init / kernel load.
                list(model.transcribe(np.zeros(16000, dtype=np.float32), language="en", beam_size=1)[0])
                self.model, self.device, self.compute_type = model, dev, ct
                self.choice = (model_name, compute_type)
                self.error = "" if dev == "cuda" or device == "cpu" else "未能使用 GPU，已回退到 CPU：" + "; ".join(errors)
                log.info("Loaded %s on %s/%s in %.1fs", model_name, dev, ct, time.time() - t0)
                return ""
            except Exception as e:  # noqa: BLE001 - report any backend failure and try the next one
                log.exception("Failed to load %s on %s/%s", model_name, dev, ct)
                errors.append(f"{dev}: {e}")
        return "; ".join(errors)

    def _report(self, done: int, total: int, rate: float | None) -> None:
        self.progress = (int(done), int(total), rate)
        self.on_progress()

    def pick_language(self, audio: np.ndarray, among: tuple[str, ...] | None = LANGS) -> tuple[str, float]:
        """Most likely language of the audio, restricted to `among` (None = any), and its
        probability relative to those candidates."""
        return self._pick_language(condition_audio(audio), among)

    def _pick_language(self, audio: np.ndarray, among: tuple[str, ...] | None) -> tuple[str, float]:
        """pick_language on audio already conditioned (condition_audio)."""
        if self.engine:
            return self.engine.pick_language(audio, among)
        _, _, probs = self.model.detect_language(audio)
        if among is None:
            lang, p = max(probs, key=lambda lp: lp[1])
            return lang, p
        scores = {lang: p for lang, p in probs if lang in among}
        lang = max(among, key=lambda k: scores.get(k, 0.0))
        total = sum(scores.values()) or 1.0
        return lang, scores.get(lang, 0.0) / total

    def count_tokens(self, text: str) -> int:
        if self.engine:
            return self.engine.count_tokens(text)
        # As faster-whisper encodes a prompt: a leading space, no special tokens.
        return len(self.model.hf_tokenizer.encode(" " + text.strip(), add_special_tokens=False).ids)

    def transcribe_partial(self, audio: np.ndarray, lang: str, prompt: str = "", state=None, context: str = "") -> str:
        """Fast greedy pass over a segment still being spoken; the final pass redoes it properly.
        `state` (an alignatt.StreamState, kept per segment) is only used by the AlignAtt engine.
        `context`: the text recognized just before, in `lang` (the caller checks), given to Whisper
        as the final pass gives it (see transcribe), so the live words are decoded with the same
        spelling and vocabulary as the final text that replaces them."""
        audio = condition_audio(audio)
        if self.engine:
            if context:
                return self.engine.transcribe_partial(audio, lang, prompt, state, context)
            return self.engine.transcribe_partial(audio, lang, prompt, state)
        context = context.strip()
        initial_prompt = fit_prompt(self.count_tokens, prompt, context) if prompt or context else ""
        segments, _ = self.model.transcribe(
            audio,
            language=lang,
            beam_size=1,
            temperature=0.0,
            vad_filter=False,
            condition_on_previous_text=False,
            without_timestamps=True,
            initial_prompt=initial_prompt or None,
        )
        # Same checks as the final pass: a hallucination must not be shown (and translated) live.
        text = clean_text(" ".join(s.text.strip() for s in segments if s.text.strip() and not unreliable(s)), prompt)
        if context and echoes_context(text, context):
            text = ""
        # Whisper ends cut-off audio with "..." or "."; dropping it keeps the last word stable on screen.
        return re.sub(r"[.…]+$", "", text).strip()

    def transcribe(
        self,
        audio: np.ndarray,
        language: str = IT_EN,
        prompt: str = "",
        context: str = "",
        context_lang: str = "",
        state=None,
        *,
        dropped: list | None = None,
        lang_hint: tuple[str, float] | None = None,
    ) -> dict:
        """`context` is the text recognized just before this audio, in `context_lang`. It is given
        to Whisper as the transcript so far (see fit_prompt), but only when this audio is in the
        same language: text in another language pulls the decoding toward that language.
        `state`: the segment's live state, see transcribe_partial. `dropped`, when given, collects
        what the hallucination checks threw away, as (decoded text, reason) pairs (see
        clean_text_why, unreliable_why; tools/replay.py reports them). `lang_hint`: (language,
        probability) the live partials detected for this audio; used instead of detecting again
        when it is one this mode can choose and at least LANG_REUSE_MIN_PROB sure (the AlignAtt
        engine needs no hint: it detects on the encoding it decodes from)."""
        t0 = time.time()
        audio = condition_audio(audio)
        if self.engine:
            return self.engine.transcribe(audio, language, prompt, context, context_lang, state, dropped=dropped)
        mode = normalize_language(language) or IT_EN
        if is_fixed(mode):
            lang, lang_prob = mode, 1.0
        elif reusable_hint(lang_hint, mode):
            lang, lang_prob = lang_hint
        else:
            lang, lang_prob = self._pick_language(audio, detect_among(mode))
        if context_lang != lang:
            context = ""
        initial_prompt = fit_prompt(self.count_tokens, prompt, context) if prompt or context else ""
        segments, _ = self.model.transcribe(
            audio,
            language=lang,
            beam_size=5,
            temperature=list(FINAL_TEMPERATURES),
            vad_filter=False,
            condition_on_previous_text=False,
            without_timestamps=True,
            initial_prompt=initial_prompt or None,
            no_speech_threshold=0.6,
            log_prob_threshold=-1.0,
            compression_ratio_threshold=2.4,
        )
        parts = []
        for s in segments:
            # Even after temperature fallback Whisper returns its last attempt; reject it here.
            why = unreliable_why(s)
            if not why:
                text, why = clean_text_why(s.text, prompt)
                if text:
                    parts.append(text)
            note_dropped(dropped, s.text, why)
        text, why = clean_text_why(" ".join(parts), prompt)
        note_dropped(dropped, " ".join(parts), why)
        if context and echoes_context(text, context):
            note_dropped(dropped, text, "context echo")
            text = ""
        return {
            "lang": lang,
            "lang_prob": round(lang_prob, 3),
            "text": text,
            "asr_ms": int((time.time() - t0) * 1000),
        }
