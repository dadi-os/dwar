"""Provider-agnostic inference entry. Routers call these functions; they never import an SDK."""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator

from config import ChatEndpoint, get_config
from errors import DwarError, TransportError
from inference.anthropic import AnthropicAdapter
from inference.deepgram import DeepgramAdapter
from inference.gemini import GeminiAdapter
from inference.openai import OpenAIAdapter
from inference.types import (
    ChatRequest,
    ChatResponse,
    CreateResult,
    DescribeResult,
    EmbedResult,
    StreamDelta,
    TranscribeResult,
)
from prompts import agent_prompt_block, describe_instruction
from logutil import caller_var, log_extra, request_id_var

logger = logging.getLogger("dwar")


def _log_inference(
    route: str,
    provider: str,
    model: str,
    started: float,
    *,
    request_id: str | None = None,
    caller: str | None = None,
    **fields: object,
) -> None:
    """Emit one `inference` line per served call: who asked, which model, what it cost.
    `request_id` and `caller` default to the request being served; a stream passes the ones it
    captured when it opened, since its body is read outside the request's context."""
    logger.info(
        "inference",
        extra=log_extra(
            request_id=request_id if request_id is not None else request_id_var.get(),
            caller=caller if caller is not None else caller_var.get(),
            route=route,
            provider=provider,
            model=model,
            duration_ms=int((time.perf_counter() - started) * 1000),
            **fields,
        ),
    )


def _require_key(value: str, name: str) -> str:
    if not value:
        raise DwarError(503, "provider_unconfigured", f"{name} is not set")
    return value


def _chat_adapter(endpoint: ChatEndpoint) -> AnthropicAdapter | GeminiAdapter:
    cfg = get_config()
    timeout = cfg.retry.timeout_seconds
    if endpoint.provider == "anthropic":
        return AnthropicAdapter(
            api_key=_require_key(cfg.env.anthropic_api_key, "ANTHROPIC_API_KEY"),
            model=endpoint.model,
            max_tokens=endpoint.max_tokens,
            effort=endpoint.effort,
            timeout_seconds=timeout,
        )
    if endpoint.provider == "gemini":
        return GeminiAdapter(
            api_key=_require_key(cfg.env.gemini_api_key, "GEMINI_API_KEY"),
            model=endpoint.model,
            max_tokens=endpoint.max_tokens,
            timeout_ms=int(timeout * 1000),
        )
    raise RuntimeError(f"unsupported chat provider: {endpoint.provider}")


def _embed_adapter() -> OpenAIAdapter:
    cfg = get_config()
    embed = cfg.embed
    if embed.provider != "openai":
        raise RuntimeError(f"unsupported embed provider: {embed.provider}")
    return OpenAIAdapter(
        api_key=_require_key(cfg.env.openai_api_key, "OPENAI_API_KEY"),
        model=embed.model,
        dimensions=embed.dimensions,
        timeout_seconds=cfg.retry.timeout_seconds,
    )


def _describe_adapter() -> GeminiAdapter:
    cfg = get_config()
    endpoint = cfg.image.describe
    if endpoint.provider != "gemini":
        raise RuntimeError(f"unsupported image describe provider: {endpoint.provider}")
    return GeminiAdapter(
        api_key=_require_key(cfg.env.gemini_api_key, "GEMINI_API_KEY"),
        model=endpoint.model,
        max_tokens=endpoint.max_tokens,
        timeout_ms=int(cfg.retry.timeout_seconds * 1000),
    )


def _create_adapter() -> GeminiAdapter:
    cfg = get_config()
    endpoint = cfg.image.create
    if endpoint.provider != "gemini":
        raise RuntimeError(f"unsupported image create provider: {endpoint.provider}")
    return GeminiAdapter(
        api_key=_require_key(cfg.env.gemini_api_key, "GEMINI_API_KEY"),
        model=endpoint.model,
        max_tokens=None,
        timeout_ms=int(cfg.retry.timeout_seconds * 1000),
    )


def _transcribe_adapter() -> DeepgramAdapter:
    cfg = get_config()
    endpoint = cfg.speech.transcribe
    if endpoint.provider != "deepgram":
        raise RuntimeError(f"unsupported speech transcribe provider: {endpoint.provider}")
    return DeepgramAdapter(
        api_key=_require_key(cfg.env.deepgram_api_key, "DEEPGRAM_API_KEY"),
        model=endpoint.model,
        language=endpoint.language,
        timeout_seconds=cfg.retry.timeout_seconds,
    )


def _with_retry(call):
    retry = get_config().retry
    for attempt in range(retry.attempts):
        try:
            return call()
        except TransportError as exc:
            if attempt + 1 == retry.attempts:
                raise DwarError(exc.status_code, exc.type, exc.message) from exc
            delay = retry.backoff_seconds[min(attempt, len(retry.backoff_seconds) - 1)]
            time.sleep(delay)


def _check_effort(endpoint: ChatEndpoint, request: ChatRequest) -> None:
    """A request's `effort` applies to Anthropic endpoints only; on any other it is a 422."""
    if request.effort is not None and endpoint.provider != "anthropic":
        raise DwarError(422, "invalid_request", f"effort applies only to anthropic, not {endpoint.provider}")


def complete_agent(request: ChatRequest) -> ChatResponse:
    """Run one agent-loop chat turn on the agent model, with Dwar's agent prompt ahead of the caller's system prompt."""
    return _logged_chat("chat.agent", get_config().chat.agent, request, agent_prompt_block())


def complete_text(request: ChatRequest) -> ChatResponse:
    """Run chat with the caller's system prompt only — no Dwar agent prompt."""
    return _logged_chat("chat.complete", get_config().chat.complete, request, None)


def _logged_chat(
    route: str,
    endpoint: ChatEndpoint,
    request: ChatRequest,
    agent_block: str | None,
) -> ChatResponse:
    """Run one chat call with retries on the endpoint's provider and log its usage."""
    _check_effort(endpoint, request)
    adapter = _chat_adapter(endpoint)
    started = time.perf_counter()
    response = _with_retry(lambda: adapter.complete(request, agent_block))
    _log_inference(
        route,
        endpoint.provider,
        endpoint.model,
        started,
        effort=request.effort or endpoint.effort,
        stop_reason=response.stop_reason,
        provider_stop_reason=response.provider_stop_reason,
        **response.usage.model_dump(),
    )
    return response


def stream_agent(request: ChatRequest) -> Iterator[StreamDelta | ChatResponse]:
    """Stream one agent-loop chat turn: `complete_agent`, relayed as it is generated."""
    return _logged_stream("chat.agent", get_config().chat.agent, request, agent_prompt_block())


def stream_text(request: ChatRequest) -> Iterator[StreamDelta | ChatResponse]:
    """Stream one chat turn with the caller's system prompt only: `complete_text`, relayed."""
    return _logged_stream("chat.complete", get_config().chat.complete, request, None)


def _logged_stream(
    route: str,
    endpoint: ChatEndpoint,
    request: ChatRequest,
    agent_block: str | None,
) -> Iterator[StreamDelta | ChatResponse]:
    """Open the endpoint's provider stream now, with the same retries as a plain call, so every
    failure to open is an ordinary HTTP error; return the iterator of its deltas, which ends with
    the normalized response and logs the call's usage. A failure after it opened raises from the
    iterator and is not retried: deltas already went out. Only Anthropic endpoints stream; any
    other provider is `501 streaming_unsupported`, never a silent non-streaming call."""
    if endpoint.provider != "anthropic":
        raise DwarError(501, "streaming_unsupported", f"{route} streaming is not supported on {endpoint.provider}")
    _check_effort(endpoint, request)
    adapter = _chat_adapter(endpoint)
    request_id, caller = request_id_var.get(), caller_var.get()
    started = time.perf_counter()
    stream = _with_retry(lambda: adapter.stream(request, agent_block))

    def relay() -> Iterator[StreamDelta | ChatResponse]:
        try:
            yield from stream
            response = stream.response
            if response is None:
                raise DwarError(502, "provider", "the provider stream ended without a message")
            _log_inference(
                route,
                endpoint.provider,
                endpoint.model,
                started,
                request_id=request_id,
                caller=caller,
                effort=request.effort or endpoint.effort,
                stop_reason=response.stop_reason,
                provider_stop_reason=response.provider_stop_reason,
                **response.usage.model_dump(),
            )
            yield response
        finally:
            stream.close()

    return relay()


def embed(texts: list[str]) -> EmbedResult:
    """Embed a batch of texts with the configured embedding model."""
    endpoint = get_config().embed
    started = time.perf_counter()
    result = _with_retry(lambda: _embed_adapter().embed(texts))
    _log_inference("embed", endpoint.provider, endpoint.model, started, input_tokens=result.input_tokens)
    return result


def describe_image(
    image: bytes, media_type: str, prompt: str | None
) -> DescribeResult:
    """Describe an image, using `prompt` or the default describe instruction."""
    instruction = prompt if prompt is not None else describe_instruction()
    endpoint = get_config().image.describe
    started = time.perf_counter()
    result = _with_retry(
        lambda: _describe_adapter().describe_image(image, media_type, instruction)
    )
    _log_inference("image.describe", endpoint.provider, endpoint.model, started, **result.usage.model_dump())
    return result


def create_image(prompt: str) -> CreateResult:
    """Generate one image from a text prompt."""
    endpoint = get_config().image.create
    started = time.perf_counter()
    result = _with_retry(lambda: _create_adapter().create_image(prompt))
    _log_inference("image.create", endpoint.provider, endpoint.model, started, **result.usage.model_dump())
    return result


def transcribe(audio: bytes, media_type: str) -> TranscribeResult:
    """Transcribe an audio clip to text."""
    endpoint = get_config().speech.transcribe
    started = time.perf_counter()
    result = _with_retry(lambda: _transcribe_adapter().transcribe(audio, media_type))
    _log_inference(
        "speech.transcribe",
        endpoint.provider,
        endpoint.model,
        started,
        audio_seconds=result.duration_seconds,
    )
    return result
