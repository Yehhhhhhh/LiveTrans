"""Translation providers: any OpenAI-compatible endpoint, Claude via the Anthropic SDK, a local
Ollama model, or a locally installed AI CLI (see cli_translate.py)."""

from __future__ import annotations

import json
import os
import re
from collections.abc import AsyncIterator

import anthropic
import httpx

SYSTEM_PROMPT_TEMPLATE = """你是一名专业的同声传译员，正在为<COURSE>做实时字幕翻译。
讲者通常混用意大利语和英语，也可能使用其他语言；无论原文是什么语言，你都要把每一段讲话翻译成自然、准确、简洁的简体中文。

要求：
- 只输出译文本身，不要解释、注释、引号或任何前缀。
- 原文来自语音识别，可能有误识别、断句不完整或同音错词；请结合上文和专业知识理解原意后翻译，不要逐字硬译。
- 原文识别得再乱，也一定要给出中文译文，绝不留空，不输出省略号或任何占位符。认不出的词，按读音找最接近的意大利语或英语词，结合上文猜出最可能的意思再翻译；能认出的词（哪怕只有一个）照常翻译；仍然猜不出的个别词照原样保留在译文里。绝对不要评论识别质量、道歉、向听众说话，或编造原文里没有的内容（如“我们继续看下一个要点”）。
- 术语优先使用给出的术语表译法；常见缩写（如 OFDM、MIMO、SNR、QAM）保留英文缩写。
- 公式、变量和数字按原样保留，例如 "E b su N zero" 写作 Eb/N0。
- 念出来的希腊字母写成符号：rho→ρ，lambda→λ，mu→μ，sigma→σ，alpha→α，beta→β，tau→τ，theta→θ，phi→φ，omega→ω，delta→δ，pi→π 等。
- 念出来的公式写成数学式，不要用文字复述运算：例如 "rho divided by 1 minus rho" / "rho fratto uno meno rho" 写作 ρ/(1−ρ)，"lambda over mu" 写作 λ/μ，"e to the minus x" 写作 e^(−x)，"x squared" 写作 x²，"uno meno rho per rho alla n" 写作 (1−ρ)ρⁿ。
- 简单式子用上面的纯文本写法；求和、积分、复杂分式、上下标较多的公式改用 LaTeX，并且只用 \\( 和 \\) 包裹（界面会渲染），例如 "the sum for i from 10 to 150 of p i" 写作 \\(\\sum_{i=10}^{150} p_i\\)。不要使用其他 Markdown 格式。
- 如果这一段只是口头语（如 "allora"、"ok"、"quindi"），给出简短的对应中文即可。
- 上文只用于理解语境，不要重复翻译上文。"""

# The course the lecture belongs to (设置 → 翻译 → 课程领域); blank by default, i.e. unspecified.
DEFAULT_DOMAIN = ""


def system_prompt(domain: str | None = DEFAULT_DOMAIN) -> str:
    """The system prompt for a course domain such as "通信工程"; empty means unspecified."""
    d = " ".join((domain or "").split())[:100]  # one line, bounded
    course = f"一门「{d}」大学课程" if d else "一门大学课程"
    return SYSTEM_PROMPT_TEMPLATE.replace("<COURSE>", course)


# Models that accept output_config.effort and the server-side refusal fallback.
EFFORT_MODEL = re.compile(r"^claude-(opus|sonnet|haiku|fable|mythos)-5")
FALLBACK_MODEL = re.compile(r"^claude-(opus-5|sonnet-5-5|fable-5)")


# Gemini (via an OpenAI-compatible endpoint) thinks by default, which only adds latency to a
# subtitle. Ask for no thinking; models that can't switch it off (2.5 Pro, Gemini 3 Pro...) reject
# that, so step down to the lowest level they take, and finally leave the parameter out.
GEMINI_MODEL = re.compile(r"gemini", re.I)
GEMINI_EFFORTS = ("none", "minimal", "low")
# A 400 caused by reasoning_effort mentions one of these.
EFFORT_ERROR = re.compile(r"reasoning|thinking|budget|effort", re.I)

OLLAMA_URL = "http://127.0.0.1:11434"
# Glossary + context + sentence fit easily; a small window keeps VRAM free for Whisper.
OLLAMA_CTX = 4096
OLLAMA_KEEP_ALIVE = "1h"
# Threads the local model gets when it runs on the CPU: few. Ollama's default is one per physical
# core, which gains nothing (generation is limited by memory speed: 18-20 tokens/s from 2 to 16
# threads, qwen3 4B on 16 cores / 32 threads) and slows Whisper down although that runs on the
# GPU: while the model generated, an 8 s segment took 2.0-2.6 s with 8 threads, 1.2-1.3 s with
# 2 or 4, 0.75-1.0 s with none. It also keeps the rest of the PC responsive.
OLLAMA_CPU_THREADS = max(2, min(4, (os.cpu_count() or 8) // 8))


class TranslateError(Exception):
    pass


def ollama_error(status: int, text: str, model: str) -> str:
    if status == 404 and "not found" in text:
        return f"本地没有模型 {model}，请先运行：ollama pull {model}"
    return f"Ollama HTTP {status}：{text[:300]}"


def build_user_message(text: str, context: list[dict], glossary: list[dict]) -> str:
    parts = []
    if glossary:
        lines = [f"- {g.get('it') or '-'} / {g.get('en') or '-'} → {g.get('zh') or '-'}" for g in glossary]
        parts.append("术语表（意大利语 / 英语 → 中文）：\n" + "\n".join(lines))
    if context:
        lines = []
        for c in context:
            lines.append(f"原文：{c.get('src', '')}")
            # Earlier segments still being translated (translations run in parallel) come without one.
            if c.get("tgt"):
                lines.append(f"译文：{c['tgt']}")
        parts.append("上文（仅供参考）：\n" + "\n".join(lines))
    parts.append("请翻译这一段：\n" + text)
    return "\n\n".join(parts)


def clean_output(text: str) -> str:
    # Reasoning models served via Ollama etc. may inline their thoughts.
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = text.strip()
    for prefix in ("译文：", "译文:", "翻译：", "翻译:"):
        if text.startswith(prefix):
            text = text[len(prefix) :].strip()
    return text


def clean_partial(text: str) -> str:
    """clean_output for a stream still in progress: hide an unfinished <think> block."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    if "<think>" in text:
        text = text[: text.index("<think>")]
    stripped = text.lstrip()
    if stripped and "<think>".startswith(stripped):
        return ""
    return clean_output(text)


class Translator:
    def __init__(self) -> None:
        self.http = httpx.AsyncClient(timeout=httpx.Timeout(60.0, connect=10.0))
        self._claude_clients: dict[str, anthropic.AsyncAnthropic] = {}
        self._no_temperature: set[tuple[str, str]] = set()
        # (base, model) of a Gemini model -> index into GEMINI_EFFORTS of the level it accepts
        # (len(GEMINI_EFFORTS): none of them, send no reasoning_effort).
        self._gemini_effort: dict[tuple[str, str], int] = {}
        self._cli_pool = None  # cli_session.CliPool, made on first use

    async def close(self) -> None:
        await self.http.aclose()
        for c in self._claude_clients.values():
            await c.close()
        if self._cli_pool is not None:
            await self._cli_pool.close()

    async def translate(
        self,
        provider: str,
        config: dict,
        text: str,
        context: list[dict],
        glossary: list[dict],
        domain: str | None = DEFAULT_DOMAIN,
    ) -> str:
        out = "".join([d async for d in self.translate_stream(provider, config, text, context, glossary, domain)])
        return clean_output(out)

    def translate_stream(
        self,
        provider: str,
        config: dict,
        text: str,
        context: list[dict],
        glossary: list[dict],
        domain: str | None = DEFAULT_DOMAIN,
    ) -> AsyncIterator[str]:
        """Yield raw text deltas of the translation as the model produces them."""
        system = system_prompt(domain)
        user = build_user_message(text, context, glossary)
        if provider == "claude":
            return self._claude(config, system, user)
        if provider == "openai":
            return self._openai(config, system, user)
        if provider == "ollama":
            return self._ollama(config, system, user)
        # Imported here: cli_translate and cli_session import TranslateError from this module.
        from cli_translate import PROVIDERS, run_cli

        if provider in PROVIDERS:
            if PROVIDERS[provider].session_args is None:
                return run_cli(provider, config, system, user)  # Codex: a new process each time
            if self._cli_pool is None:
                from cli_session import CliPool

                self._cli_pool = CliPool()
            return self._cli_pool.run(provider, config, system, user)
        raise TranslateError(f"未知服务商：{provider}")

    @staticmethod
    def _ollama_base(config: dict) -> str:
        # Accept the OpenAI-style URL too; the native API lives at the root.
        return re.sub(r"/v1/?$", "", (config.get("baseUrl") or OLLAMA_URL).rstrip("/"))

    @staticmethod
    def _ollama_options(config: dict) -> dict:
        options = {"num_ctx": OLLAMA_CTX}
        if config.get("cpu"):
            # No layers on the GPU: slower, but the model no longer shares it with Whisper, which
            # takes about three times as long for a segment while a translation is generated there.
            options["num_gpu"] = 0
            options["num_thread"] = OLLAMA_CPU_THREADS
        return options

    async def warmup(self, config: dict, reload: bool = False) -> None:
        """Load the local model now and keep it loaded, so the first sentence isn't slow.

        `reload` unloads it first. Needed after the "cpu" setting was switched off: Ollama keeps
        a model that is loaded on the CPU there, whatever later requests ask for.
        """
        model = config.get("model") or ""
        if not model:
            raise TranslateError("请填写本地模型名")
        url = f"{self._ollama_base(config)}/api/generate"
        try:
            if reload:
                await self.http.post(url, json={"model": model, "keep_alive": 0})
            r = await self.http.post(
                url,
                json={"model": model, "keep_alive": OLLAMA_KEEP_ALIVE, "options": self._ollama_options(config)},
            )
        except httpx.HTTPError as e:
            raise TranslateError(f"无法连接 Ollama（{e}），请确认 Ollama 已安装并在运行") from e
        if r.status_code >= 400:
            raise TranslateError(ollama_error(r.status_code, r.text, model))

    async def _ollama(self, config: dict, system: str, user: str) -> AsyncIterator[str]:
        model = config.get("model") or ""
        if not model:
            raise TranslateError("请填写本地模型名")
        body = {
            "model": model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "stream": True,
            "think": False,
            # Stay loaded between sentences: a reload adds seconds; freed after an hour idle.
            "keep_alive": OLLAMA_KEEP_ALIVE,
            "options": {"temperature": 0.2, **self._ollama_options(config)},
        }
        url = f"{self._ollama_base(config)}/api/chat"
        try:
            for _ in range(2):
                async with self.http.stream("POST", url, json=body) as r:
                    if r.status_code >= 400:
                        err = (await r.aread()).decode("utf-8", "replace")
                        if r.status_code == 400 and "think" in body and "think" in err:
                            del body["think"]  # Older Ollama or a model without a thinking switch.
                            continue
                        raise TranslateError(ollama_error(r.status_code, err, model))
                    async for line in r.aiter_lines():
                        if not line.strip():
                            continue
                        try:
                            data = json.loads(line)
                        except ValueError as e:
                            raise TranslateError(f"无法解析返回：{line[:300]}") from e
                        if data.get("error"):
                            raise TranslateError(f"Ollama：{data['error']}")
                        delta = (data.get("message") or {}).get("content")
                        if delta:
                            yield delta
                        if data.get("done"):
                            return
                    return
        except httpx.HTTPError as e:
            raise TranslateError(f"无法连接 Ollama（{e}），请确认 Ollama 已安装并在运行") from e

    async def _openai(self, config: dict, system: str, user: str) -> AsyncIterator[str]:
        base = (config.get("baseUrl") or "").rstrip("/")
        model = config.get("model") or ""
        if not base or not model:
            raise TranslateError("请在设置中填写 Base URL 和模型名")
        headers = {"Content-Type": "application/json"}
        if config.get("apiKey"):
            headers["Authorization"] = f"Bearer {config['apiKey']}"
        body = {
            "model": model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "stream": True,
        }
        key = (base, model)
        if key not in self._no_temperature:
            body["temperature"] = 0.2
        if GEMINI_MODEL.search(model):
            level = self._gemini_effort.setdefault(key, 0)
            if level < len(GEMINI_EFFORTS):
                body["reasoning_effort"] = GEMINI_EFFORTS[level]
        try:
            for _ in range(2 + len(GEMINI_EFFORTS)):
                async with self.http.stream("POST", f"{base}/chat/completions", json=body, headers=headers) as r:
                    if r.status_code >= 400:
                        err = (await r.aread()).decode("utf-8", "replace")
                        if r.status_code == 400 and "temperature" in body and "temperature" in err:
                            # Some models (e.g. reasoning models) only accept the default temperature.
                            self._no_temperature.add(key)
                            del body["temperature"]
                            continue
                        if r.status_code == 400 and "reasoning_effort" in body and EFFORT_ERROR.search(err):
                            # This model can't go that low: try the next level up, or none at all.
                            level = self._gemini_effort[key] = self._gemini_effort[key] + 1
                            if level < len(GEMINI_EFFORTS):
                                body["reasoning_effort"] = GEMINI_EFFORTS[level]
                            else:
                                del body["reasoning_effort"]
                            continue
                        raise TranslateError(f"HTTP {r.status_code}：{err[:300]}")
                    async for line in r.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            return
                        try:
                            choices = json.loads(data).get("choices") or []
                        except ValueError as e:
                            raise TranslateError(f"无法解析返回：{data[:300]}") from e
                        # Reasoning text (delta.reasoning_content) is skipped; only the answer is shown.
                        delta = (choices[0].get("delta") or {}).get("content") if choices else None
                        if delta:
                            yield delta
                    return
        except httpx.HTTPError as e:
            raise TranslateError(f"连接失败：{e}") from e

    def _claude_client(self, api_key: str) -> anthropic.AsyncAnthropic:
        client = self._claude_clients.get(api_key)
        if client is None:
            client = anthropic.AsyncAnthropic(api_key=api_key, timeout=60.0, max_retries=1)
            self._claude_clients[api_key] = client
        return client

    async def _claude(self, config: dict, system: str, user: str) -> AsyncIterator[str]:
        api_key = config.get("apiKey") or ""
        model = config.get("model") or "claude-opus-5-5"
        if not api_key:
            raise TranslateError("请在设置中填写 Claude API Key")
        client = self._claude_client(api_key)
        kwargs = dict(
            model=model,
            max_tokens=8000,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        if EFFORT_MODEL.match(model):
            kwargs["output_config"] = {"effort": config.get("effort") or "low"}
        if FALLBACK_MODEL.match(model):
            stream = client.beta.messages.stream(**kwargs, betas=["server-side-fallback-2026-07-01"], fallbacks="default")
        else:
            stream = client.messages.stream(**kwargs)
        try:
            async with stream as s:
                async for delta in s.text_stream:
                    yield delta
                resp = await s.get_final_message()
        except anthropic.AuthenticationError as e:
            raise TranslateError("Claude API Key 无效") from e
        except anthropic.RateLimitError as e:
            raise TranslateError("Claude 请求过于频繁（429），请稍后重试") from e
        except anthropic.APIStatusError as e:
            raise TranslateError(f"Claude HTTP {e.status_code}：{e.message}") from e
        except anthropic.APIConnectionError as e:
            raise TranslateError(f"连接 Claude 失败：{e}") from e
        if resp.stop_reason == "refusal":
            raise TranslateError("Claude 拒绝了这段内容")
