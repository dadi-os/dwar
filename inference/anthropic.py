"""Anthropic adapter. This is the only module that imports the Anthropic SDK."""

from __future__ import annotations

import base64
from collections.abc import Iterator
from typing import Any

import anthropic
import httpx2

from errors import DwarError, TransportError
from inference.history import foreign_turns_as_text, merge_turns
from inference.images import b64, normalize_for_anthropic
from inference.types import (
    ChatRequest,
    ChatResponse,
    ContentBlock,
    ImageBlock,
    Message,
    RedactedThinkingBlock,
    ResponseBlock,
    StopReason,
    StreamDelta,
    TextBlock,
    TextDelta,
    ThinkingBlock,
    ThinkingDelta,
    Tool,
    ToolUseBlock,
    ToolUseStart,
    Usage,
)

_LONG_LIVED = {"type": "ephemeral", "ttl": "1h"}
"""Cache entry for prefixes reused across loops: the system prompt (its last block) and a cache_breakpoint turn.

A request holds at most four breakpoints (two system blocks, cache_breakpoint turn, newest message), Anthropic's limit.
"""

_SHORT_LIVED = {"type": "ephemeral"}
"""Five-minute cache entry on the newest message, read by the loop's next step."""

_STOP_REASONS: dict[str, StopReason] = {
    "end_turn": "end_turn",
    "tool_use": "tool_use",
    "max_tokens": "max_tokens",
    "stop_sequence": "end_turn",
    "pause_turn": "end_turn",
    "refusal": "error",
}


class AnthropicAdapter:
    """Chat completions on the Anthropic Messages API, mapping provider failures to Dwar errors."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        max_tokens: int,
        effort: str,
        timeout_seconds: float,
    ) -> None:
        self._model = model
        self._max_tokens = max_tokens
        self._effort = effort
        self._client = anthropic.Anthropic(
            api_key=api_key,
            max_retries=0,
            timeout=timeout_seconds,
        )

    def complete(self, request: ChatRequest) -> ChatResponse:
        try:
            response = self._client.messages.create(**self._kwargs(request))
        except _PROVIDER_ERRORS as exc:
            raise _mapped(exc) from exc
        return _to_response(response)

    def stream(self, request: ChatRequest) -> AnthropicStream:
        """stream opens the provider stream for one chat turn: the HTTP request is made here, so a
        failure to open raises the same errors as `complete` (and is retried the same way), and the
        returned stream yields deltas once it is open."""
        manager = self._client.messages.stream(**self._kwargs(request))
        try:
            opened = manager.__enter__()
        except _PROVIDER_ERRORS as exc:
            raise _mapped(exc) from exc
        return AnthropicStream(manager, opened)

    def _kwargs(self, request: ChatRequest) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": self._model,
            "max_tokens": self._max_tokens,
            "thinking": {"type": "adaptive", "display": "summarized"},
            "output_config": {"effort": self._effort},
            "system": _system(request),
            "messages": _with_breakpoints(_shape_history(request.messages)),
        }
        if request.tools:
            kwargs["tools"] = [_to_tool(tool) for tool in request.tools]
            kwargs["tool_choice"] = {"type": request.tool_choice}
        return kwargs


def _system(request: ChatRequest) -> list[dict[str, Any]]:
    """_system renders the system blocks in order with their one-hour cache entries: every block the
    caller marked `cache`, or, when none is, the last block if it has text. So a plain string renders
    as it always has, and Hath's `[{text: S}, {text: doctrine, cache: true}]` renders as the removed
    /chat/agent route rendered S with its agent prompt."""
    texts = request.system_texts()
    system: list[dict[str, Any]] = [{"type": "text", "text": text} for text, _ in texts]
    marked = [index for index, (_, cache) in enumerate(texts) if cache]
    if not marked and system[-1]["text"]:
        marked = [len(system) - 1]
    for index in marked:
        system[index]["cache_control"] = _LONG_LIVED
    return system


class AnthropicStream:
    """One open Anthropic stream: iterating yields its thinking and text deltas and tool call
    starts in provider order; once exhausted, `response` is the normalized turn, the same one
    `complete` returns. A provider failure while streaming raises a Dwar error (TransportError
    for a retryable one); it is never retried here, since deltas already went out. `close` ends
    the provider connection and is safe to call more than once."""

    def __init__(self, manager: Any, stream: Any) -> None:
        self._manager = manager
        self._stream = stream
        self._closed = False
        self.response: ChatResponse | None = None

    def __iter__(self) -> Iterator[StreamDelta]:
        try:
            for event in self._stream:
                delta = _to_delta(event)
                if delta is not None:
                    yield delta
            self.response = _to_response(self._stream.get_final_message())
        except _PROVIDER_ERRORS as exc:
            raise _mapped(exc, streaming=True) from exc

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._manager.__exit__(None, None, None)


def _to_delta(event: Any) -> StreamDelta | None:
    """_to_delta is the relayed form of one raw stream event: a thinking or text delta, or the
    start of a tool call; None for every other event (signatures, tool input JSON, message
    bookkeeping), which reach the caller only in the final response."""
    if event.type == "content_block_delta":
        if event.delta.type == "thinking_delta":
            return ThinkingDelta(type="thinking", index=event.index, text=event.delta.thinking)
        if event.delta.type == "text_delta":
            return TextDelta(type="text", index=event.index, text=event.delta.text)
        return None
    if event.type == "content_block_start" and event.content_block.type == "tool_use":
        return ToolUseStart(
            type="tool_use", index=event.index, id=event.content_block.id, name=event.content_block.name
        )
    return None


_PROVIDER_ERRORS = (anthropic.APIError, httpx2.TimeoutException, httpx2.RequestError)
"""What the SDK and its transport raise for a failed call; anything else is a bug and propagates."""


def _mapped(exc: Exception, *, streaming: bool = False) -> DwarError | TransportError:
    """_mapped is the Dwar error for a provider failure: TransportError when a retry may help,
    DwarError when it cannot. An error event inside an open stream (status 200 on the SDK's
    error, e.g. overloaded) is a retryable provider failure."""
    if isinstance(exc, anthropic.RateLimitError):
        return TransportError(429, "rate_limit", str(exc))
    if isinstance(exc, anthropic.APITimeoutError):
        return TransportError(504, "upstream_timeout", str(exc))
    if isinstance(exc, anthropic.APIConnectionError):
        return TransportError(502, "upstream_unreachable", str(exc))
    if isinstance(exc, anthropic.APIStatusError):
        if exc.status_code == 429:
            return TransportError(429, "rate_limit", str(exc))
        if exc.status_code in (408, 504):
            return TransportError(504, "upstream_timeout", str(exc))
        if exc.status_code >= 500 or (streaming and exc.status_code < 400):
            return TransportError(502, "provider", str(exc))
        return DwarError(502, "provider", str(exc))
    if isinstance(exc, httpx2.TimeoutException):
        return TransportError(504, "upstream_timeout", str(exc))
    if isinstance(exc, httpx2.RequestError):
        return TransportError(502, "upstream_unreachable", str(exc))
    if streaming:
        return TransportError(502, "provider", str(exc))
    return DwarError(502, "provider", str(exc))


def _to_response(response: Any) -> ChatResponse:
    """_to_response normalizes one Anthropic message into Dwar's turn, keeping block order."""
    content: list[ResponseBlock] = []
    for block in response.content:
        if block.type == "thinking":
            content.append(
                ThinkingBlock(type="thinking", thinking=block.thinking, signature=block.signature)
            )
        elif block.type == "redacted_thinking":
            content.append(RedactedThinkingBlock(type="redacted_thinking", data=block.data))
        elif block.type == "text":
            content.append(TextBlock(type="text", text=block.text))
        elif block.type == "tool_use":
            content.append(
                ToolUseBlock(
                    type="tool_use",
                    id=block.id,
                    name=block.name,
                    input=dict(block.input) if block.input is not None else {},
                )
            )

    stop = _STOP_REASONS.get(response.stop_reason or "", "error")
    return ChatResponse(
        provider="anthropic",
        content=content,
        stop_reason=stop,
        provider_stop_reason=response.stop_reason,
        usage=_usage_of(response.usage),
    )


def _usage_of(usage: Any) -> Usage:
    """_usage_of normalizes Anthropic usage, with cache_creation split by entry lifetime (0 when absent)."""
    split = getattr(usage, "cache_creation", None)
    return Usage(
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        cache_read_input_tokens=usage.cache_read_input_tokens or 0,
        cache_creation_input_tokens=usage.cache_creation_input_tokens or 0,
        ephemeral_5m_input_tokens=getattr(split, "ephemeral_5m_input_tokens", 0) or 0,
        ephemeral_1h_input_tokens=getattr(split, "ephemeral_1h_input_tokens", 0) or 0,
    )


def _with_breakpoints(messages: list[Message]) -> list[dict[str, Any]]:
    """Render the history with its cache breakpoints.

    Agent loops resend the whole history every step. The last message keeps a
    five-minute entry the loop's next step reads. A cache_breakpoint turn keeps a
    one-hour entry: it ends the prefix the caller's next loop starts from too (an
    agent's next wake opens on the same transcript), so the steps in between keep
    it warm and the next loop reads it instead of rewriting it. Anthropic wants
    longer-lived entries ahead of shorter ones, which is why the system prompt's
    last block is one-hour as well.
    """
    rendered = [_to_message(message) for message in messages]
    for index, message in enumerate(messages):
        if message.cache_breakpoint:
            rendered[index] = _cached(rendered[index], _LONG_LIVED, message._cache_through)
    if messages and (not messages[-1].cache_breakpoint or messages[-1]._cache_through is not None):
        rendered[-1] = _cached(rendered[-1], _SHORT_LIVED)
    return rendered


def _cached(message: dict[str, Any], cache_control: dict[str, str], through: int | None = None) -> dict[str, Any]:
    """_cached returns `message` with `cache_control` on its block number `through` - 1, default the last.
    Turns folded in behind a marked turn (the wake header) stay after the mark."""
    content = message["content"]
    if isinstance(content, str):
        blocks: list[dict[str, Any]] = [{"type": "text", "text": content}]
    else:
        blocks = [dict(block) for block in content]
    blocks[-1 if through is None else through - 1]["cache_control"] = cache_control
    return {"role": message["role"], "content": blocks}


def _shape_history(messages: list[Message]) -> list[Message]:
    """Keep Anthropic's own turns verbatim (thinking must be replayed unchanged
    inside a tool loop); another provider's tool calls and thinking become
    labelled text."""
    return merge_turns(
        foreign_turns_as_text(messages, "anthropic"), split_before_thinking=True
    )


def _to_tool(tool: Tool) -> dict[str, Any]:
    return {
        "name": tool.name,
        "description": tool.description,
        "input_schema": tool.input_schema,
    }


def _to_message(message: Message) -> dict[str, Any]:
    if isinstance(message.content, str):
        return {"role": message.role, "content": message.content}
    return {
        "role": message.role,
        "content": [_to_block(block) for block in message.content],
    }


def _to_block(block: ContentBlock) -> dict[str, Any]:
    if isinstance(block, TextBlock):
        return {"type": "text", "text": block.text}
    if isinstance(block, ImageBlock):
        return _to_image(block)
    if isinstance(block, ThinkingBlock):
        if block.signature is None:
            raise DwarError(422, "invalid_request", "anthropic thinking block is missing its signature")
        return {"type": "thinking", "thinking": block.thinking, "signature": block.signature}
    if isinstance(block, RedactedThinkingBlock):
        return {"type": "redacted_thinking", "data": block.data}
    if isinstance(block, ToolUseBlock):
        return {
            "type": "tool_use",
            "id": block.id,
            "name": block.name,
            "input": block.input,
        }
    content = (
        block.content
        if isinstance(block.content, str)
        else [_to_block(part) for part in block.content]
    )
    payload: dict[str, Any] = {
        "type": "tool_result",
        "tool_use_id": block.tool_use_id,
        "content": content,
    }
    if block.is_error:
        payload["is_error"] = True
    return payload


def _to_image(block: ImageBlock) -> dict[str, Any]:
    """_to_image is the Anthropic image block for `block`, normalized to Anthropic's image limits."""
    data, media_type = normalize_for_anthropic(base64.b64decode(block.data), block.media_type)
    return {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": b64(data)}}
