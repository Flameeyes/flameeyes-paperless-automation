# SPDX-FileCopyrightText: 2026 Diego Elio Pettenò
#
# SPDX-License-Identifier: MIT

"""Backends to talk to LLM servers: Ollama, or anything OpenAI-compatible."""

import abc
import base64
import contextlib
import dataclasses
import json
from collections.abc import AsyncIterator, Generator, Mapping, Sequence
from typing import Any, Final, Literal

import httpx
import ollama

from .config import Config
from .metrics import (
    vlm_eval_seconds,
    vlm_eval_tokens,
    vlm_load_seconds,
    vlm_prompt_eval_seconds,
    vlm_prompt_tokens,
)
from .utils import LOGGER

# Limit on the tokens generated for each response, including any reasoning.
# Without it, a model stuck repeating itself would never complete a response.
MAX_RESPONSE_TOKENS: Final[int] = 16 * 1024


class LLMError(Exception):
    """Base class for failures communicating with an LLM server."""


class LLMTimeoutError(LLMError):
    """The server did not respond in time."""


class LLMConnectionError(LLMError):
    """The server could not be reached, or the connection was lost."""


class LLMResponseError(LLMError):
    """The server responded with an error."""


class LLMModelUnavailableError(LLMResponseError):
    """The server does not know about the requested model."""


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class ChatMessage:
    role: Literal["system", "user", "assistant"]
    content: str
    # PNG-encoded images.
    images: Sequence[bytes] = ()


@dataclasses.dataclass(slots=True, kw_only=True)
class VlmTimings:
    """Server-reported timing breakdown for one response, in seconds and tokens.

    Values the server does not report are None: only Ollama reports the load
    time, and among OpenAI-compatible servers only llama.cpp is known to report
    timings at all.
    """

    load_seconds: float | None = None
    prompt_eval_seconds: float | None = None
    eval_seconds: float | None = None
    prompt_tokens: int | None = None
    eval_tokens: int | None = None

    def observe(self, model: str) -> None:
        for metric, value in (
            (vlm_load_seconds, self.load_seconds),
            (vlm_prompt_eval_seconds, self.prompt_eval_seconds),
            (vlm_eval_seconds, self.eval_seconds),
            (vlm_prompt_tokens, self.prompt_tokens),
            (vlm_eval_tokens, self.eval_tokens),
        ):
            if value is not None:
                metric.labels(model=model).observe(value)

    def summary(self) -> str:
        def phase(name: str, tokens: int | None, seconds: float | None) -> str:
            text = f"{name} {'?' if tokens is None else tokens} tok"
            if seconds is not None:
                text += f" in {seconds:.1f}s"
                if tokens is not None and seconds:
                    text += f" ({tokens / seconds:.1f} tok/s)"
            return text

        parts = [
            phase("prompt", self.prompt_tokens, self.prompt_eval_seconds),
            phase("eval", self.eval_tokens, self.eval_seconds),
        ]
        if self.load_seconds is not None:
            parts.insert(0, f"load {self.load_seconds:.1f}s")
        return ", ".join(parts)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class ChatResult:
    text: str
    timings: VlmTimings | None


@contextlib.contextmanager
def _translate_transport_errors() -> Generator[None]:
    # Many httpx exceptions have an empty message, so keep the full repr.
    try:
        yield
    except httpx.TimeoutException as e:
        raise LLMTimeoutError(repr(e)) from e
    # The Ollama client turns some httpx.ConnectError into ConnectionError.
    except (httpx.TransportError, ConnectionError) as e:
        raise LLMConnectionError(repr(e)) from e


def _warn_truncated(model: str, num_ctx: int) -> None:
    LOGGER.warning(
        "Response from %s was truncated: either it reached the limit of %d "
        "tokens, or the context size is too small (estimated need: %d tokens)",
        model,
        MAX_RESPONSE_TOKENS,
        num_ctx,
    )


class LLMBackend(abc.ABC):
    @abc.abstractmethod
    async def chat(
        self,
        *,
        model: str,
        messages: Sequence[ChatMessage],
        schema: Mapping[str, object],
        schema_name: str,
        num_ctx: int,
        timeout: float | None,
    ) -> ChatResult:
        """Send a chat request, and collect the whole response.

        The schema is a hint: backends may be unable to enforce it, so callers
        need to validate the response.  num_ctx is likewise only applied by
        servers that can size the context window per request.

        The timeout, in seconds, applies to the wait for each piece of the
        response, not to the response as a whole.

        Responses are cut short after MAX_RESPONSE_TOKENS tokens.

        Raises a subclass of LLMError on failure.
        """


class OllamaBackend(LLMBackend):
    def __init__(self, url: str, *, structured_output: bool | None = None) -> None:
        self._url = url
        self._structured_output = structured_output

    def _use_format(self, model: str) -> bool:
        if self._structured_output is not None:
            return self._structured_output
        # Some models (e.g. qwen3-vl, thinking models) don't support Ollama's
        # grammar-constrained JSON output well.
        return "qwen3" not in model.lower()

    async def chat(
        self,
        *,
        model: str,
        messages: Sequence[ChatMessage],
        schema: Mapping[str, object],
        schema_name: str,
        num_ctx: int,
        timeout: float | None,
    ) -> ChatResult:
        client = ollama.AsyncClient(
            host=self._url,
            timeout=httpx.Timeout(connect=30.0, read=timeout, write=None, pool=None),
        )

        chunks: list[str] = []
        timings: VlmTimings | None = None

        with _translate_transport_errors():
            try:
                # Verify the model exists before sending the expensive request.
                try:
                    await client.show(model)
                except ollama.ResponseError as e:
                    raise LLMModelUnavailableError(str(e)) from e

                stream = await client.chat(
                    model=model,
                    messages=[
                        ollama.Message(
                            role=message.role,
                            content=message.content,
                            images=[ollama.Image(value=img) for img in message.images]
                            or None,
                        )
                        for message in messages
                    ],
                    format=dict(schema) if self._use_format(model) else None,
                    options=ollama.Options(
                        temperature=0.0,
                        num_ctx=num_ctx,
                        num_predict=MAX_RESPONSE_TOKENS,
                    ),
                    stream=True,
                )
                async for chunk in stream:
                    if chunk.message.content:
                        chunks.append(chunk.message.content)
                    if chunk.done:
                        # Only the final chunk carries the timing breakdown.
                        timings = self._timings(chunk)
                        if chunk.done_reason == "length":
                            _warn_truncated(model, num_ctx)
            except ollama.ResponseError as e:
                raise LLMResponseError(str(e)) from e
            finally:
                await client.close()

        return ChatResult(text="".join(chunks), timings=timings)

    @staticmethod
    def _timings(response: ollama.ChatResponse) -> VlmTimings:
        def seconds(nanoseconds: int | None) -> float:
            return (nanoseconds or 0) / 1e9

        return VlmTimings(
            load_seconds=seconds(response.load_duration),
            prompt_eval_seconds=seconds(response.prompt_eval_duration),
            eval_seconds=seconds(response.eval_duration),
            prompt_tokens=response.prompt_eval_count or 0,
            eval_tokens=response.eval_count or 0,
        )


class OpenAIBackend(LLMBackend):
    """Backend for the OpenAI chat completions API.

    This is meant for local servers such as llama-swap and llama.cpp's
    llama-server, so it also understands llama.cpp's "timings" extension.
    """

    def __init__(
        self,
        base_url: str,
        *,
        api_key: str | None = None,
        structured_output: bool | None = None,
    ) -> None:
        self._url = base_url.rstrip("/") + "/chat/completions"
        self._headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._structured_output = structured_output is not False

    async def chat(
        self,
        *,
        model: str,
        messages: Sequence[ChatMessage],
        schema: Mapping[str, object],
        schema_name: str,
        num_ctx: int,
        timeout: float | None,
    ) -> ChatResult:
        # There is no equivalent to num_ctx in this API: the context window is
        # part of the server's configuration.
        payload: dict[str, object] = {
            "model": model,
            "messages": [self._message(message) for message in messages],
            "temperature": 0.0,
            # Deprecated by OpenAI in favour of max_completion_tokens, but more
            # widely supported by local servers.
            "max_tokens": MAX_RESPONSE_TOKENS,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if self._structured_output:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": schema_name, "schema": schema},
            }

        chunks: list[str] = []
        usage: dict[str, Any] = {}
        llama_timings: dict[str, Any] = {}

        with _translate_transport_errors():
            async with (
                httpx.AsyncClient(
                    headers=self._headers,
                    timeout=httpx.Timeout(
                        connect=30.0, read=timeout, write=None, pool=None
                    ),
                ) as client,
                client.stream("POST", self._url, json=payload) as response,
            ):
                if not response.is_success:
                    await response.aread()
                    # There is no point in checking /models ahead of time, as
                    # llama-swap omits aliases and unlisted models from it.
                    error_class = (
                        LLMModelUnavailableError
                        if response.status_code == httpx.codes.NOT_FOUND
                        else LLMResponseError
                    )
                    raise error_class(
                        f"HTTP {response.status_code} from {self._url}: {response.text}"
                    )

                async for event in _iter_sse_json(response):
                    if error := event.get("error"):
                        raise LLMResponseError(f"Error in response stream: {error}")
                    usage = event.get("usage") or usage
                    llama_timings = event.get("timings") or llama_timings
                    for choice in event.get("choices") or ():
                        # Reasoning, if any, is in separate fields we ignore.
                        if content := (choice.get("delta") or {}).get("content"):
                            chunks.append(content)
                        if choice.get("finish_reason") == "length":
                            _warn_truncated(model, num_ctx)

        return ChatResult(
            text="".join(chunks), timings=self._timings(usage, llama_timings)
        )

    @staticmethod
    def _message(message: ChatMessage) -> dict[str, object]:
        if not message.images:
            return {"role": message.role, "content": message.content}

        parts: list[dict[str, object]] = [{"type": "text", "text": message.content}]
        for image in message.images:
            encoded = base64.b64encode(image).decode("ascii")
            parts.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{encoded}"},
                }
            )
        return {"role": message.role, "content": parts}

    @staticmethod
    def _timings(
        usage: Mapping[str, Any], llama_timings: Mapping[str, Any]
    ) -> VlmTimings | None:
        if llama_timings:

            def seconds(milliseconds: float | None) -> float | None:
                return None if milliseconds is None else milliseconds / 1e3

            return VlmTimings(
                prompt_eval_seconds=seconds(llama_timings.get("prompt_ms")),
                eval_seconds=seconds(llama_timings.get("predicted_ms")),
                prompt_tokens=llama_timings.get("prompt_n"),
                eval_tokens=llama_timings.get("predicted_n"),
            )

        if usage:
            prompt_tokens = usage.get("prompt_tokens")
            if prompt_tokens is not None:
                # Only count tokens that were evaluated, as Ollama does.
                details = usage.get("prompt_tokens_details") or {}
                prompt_tokens -= details.get("cached_tokens") or 0
            return VlmTimings(
                prompt_tokens=prompt_tokens,
                eval_tokens=usage.get("completion_tokens"),
            )

        return None


async def _iter_sse_json(response: httpx.Response) -> AsyncIterator[dict[str, Any]]:
    """Iterate over the JSON events of an OpenAI-style event stream."""
    async for line in _iter_lines(response):
        field, _, value = line.partition(b":")
        value = value.strip()
        # Some llama.cpp versions report failures as an "error" field.
        if field == b"error":
            raise LLMResponseError(
                f"Error in response stream: {value.decode(errors='replace')}"
            )
        if field != b"data":
            continue
        if value == b"[DONE]":
            return
        try:
            event = json.loads(value)
        except ValueError as e:
            raise LLMResponseError(f"Invalid event in response stream: {e}") from e
        if not isinstance(event, dict):
            raise LLMResponseError(f"Unexpected event in response stream: {event!r}")
        yield event


async def _iter_lines(response: httpx.Response) -> AsyncIterator[bytes]:
    # Not using response.aiter_lines() because it also splits on characters such
    # as U+2028, which can be present unescaped within the JSON strings.
    buffer = b""
    async for data in response.aiter_bytes():
        *lines, buffer = (buffer + data).split(b"\n")
        for line in lines:
            yield line
    if buffer:
        yield buffer


def create_backend(config: Config) -> LLMBackend:
    """Instantiate the LLM backend selected by the configuration."""
    match config.vision_backend:
        case "ollama":
            return OllamaBackend(
                config.vision_ollama_url,
                structured_output=config.vision_structured_output,
            )
        case "openai":
            return OpenAIBackend(
                config.vision_openai_url,
                api_key=config.vision_openai_api_key,
                structured_output=config.vision_structured_output,
            )
        case unknown:
            raise ValueError(
                f"Unknown vision backend {unknown!r}: expected 'ollama' or 'openai'"
            )
