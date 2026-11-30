"""Behavior tests for the streaming chat routes and the Anthropic stream adapter (no network)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import anthropic
import httpx
import pytest
from fastapi.testclient import TestClient

from config import get_config
from errors import DwarError, TransportError
from inference.types import (
    ChatRequest,
    ChatResponse,
    TextBlock,
    TextDelta,
    ThinkingBlock,
    ThinkingDelta,
    ToolUseBlock,
    ToolUseStart,
    Usage,
)

BODY = {"system": "sys", "tool_choice": "auto", "messages": [{"role": "user", "content": "hi"}]}

FINAL = ChatResponse(
    provider="anthropic",
    content=[
        ThinkingBlock(type="thinking", thinking="Reading the page first.", signature="sig"),
        TextBlock(type="text", text="On it."),
        ToolUseBlock(type="tool_use", id="tu_1", name="read_file", input={"path": "/a.md"}),
    ],
    stop_reason="tool_use",
    provider_stop_reason="tool_use",
    usage=Usage(input_tokens=5, output_tokens=9, cache_read_input_tokens=100, cache_creation_input_tokens=3),
)


class _FakeStream:
    """An opened stream that yields `deltas`, then raises `fail` (if any) or ends with FINAL."""

    def __init__(self, deltas: list, fail: Exception | None = None) -> None:
        self._deltas = deltas
        self._fail = fail
        self.response: ChatResponse | None = None
        self.closed = 0

    def __iter__(self):
        yield from self._deltas
        if self._fail is not None:
            raise self._fail
        self.response = FINAL

    def close(self) -> None:
        self.closed += 1


class _FakeAdapter:
    def __init__(self, streams: list) -> None:
        self.streams = streams
        self.opened: list = []
        """The system of each request opened."""

    def stream(self, request: ChatRequest):
        self.opened.append(request.system)
        next_stream = self.streams.pop(0)
        if isinstance(next_stream, Exception):
            raise next_stream
        return next_stream


@pytest.fixture()
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    get_config.cache_clear()
    from app import create_app

    return TestClient(create_app(), headers={"X-Dadi-Caller": "tests/stream"})


def _events(text: str) -> list[tuple[str, dict]]:
    events = []
    for chunk in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in chunk.split("\n"))
        events.append((lines["event"], json.loads(lines["data"])))
    return events


def _use(monkeypatch: pytest.MonkeyPatch, adapter: _FakeAdapter) -> None:
    monkeypatch.setattr("inference._chat_adapter", lambda endpoint: adapter)
    monkeypatch.setattr("time.sleep", lambda seconds: None)


DELTAS = [
    ThinkingDelta(type="thinking", index=0, text="Reading "),
    ThinkingDelta(type="thinking", index=0, text="the page first."),
    TextDelta(type="text", index=1, text="On it."),
    ToolUseStart(type="tool_use", index=2, id="tu_1", name="read_file"),
]


def test_agent_stream_relays_deltas_and_ends_with_the_plain_body(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    stream = _FakeStream(DELTAS)
    adapter = _FakeAdapter([stream])
    _use(monkeypatch, adapter)
    caplog.set_level("INFO", logger="dwar")

    response = client.post("/chat/complete/stream", json=BODY, headers={"X-Request-Id": "req-s1"})

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["x-request-id"] == "req-s1"
    events = _events(response.text)
    assert [name for name, _ in events] == ["thinking", "thinking", "text", "tool_use", "message"]
    assert events[0][1] == {"index": 0, "text": "Reading "}
    assert events[3][1] == {"index": 2, "id": "tu_1", "name": "read_file"}
    message = events[-1][1]
    assert message == json.loads(FINAL.model_dump_json(exclude={"provider_stop_reason"}))
    assert adapter.opened == ["sys"]
    assert stream.closed == 1

    lines = [r for r in caplog.records if r.getMessage() == "inference"]
    assert len(lines) == 1
    assert (lines[0].route, lines[0].caller, lines[0].request_id) == ("chat.complete", "tests/stream", "req-s1")
    assert (lines[0].output_tokens, lines[0].cache_read_input_tokens) == (9, 100)


def test_complete_stream_passes_system_blocks_through(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = _FakeAdapter([_FakeStream([])])
    _use(monkeypatch, adapter)

    blocks = [{"type": "text", "text": "own"}, {"type": "text", "text": "doctrine", "cache": True}]
    response = client.post("/chat/complete/stream", json={**BODY, "system": blocks})

    assert [name for name, _ in _events(response.text)] == ["message"]
    assert [(block.text, block.cache) for block in adapter.opened[0]] == [("own", False), ("doctrine", True)]


def test_failure_to_open_is_retried_then_an_http_error(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = _FakeAdapter([TransportError(502, "upstream_unreachable", "down")] * 3)
    _use(monkeypatch, adapter)

    response = client.post("/chat/complete/stream", json=BODY)

    assert response.status_code == 502
    assert response.json()["error"]["type"] == "upstream_unreachable"
    assert len(adapter.opened) == 3


def test_open_retry_recovers(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = _FakeAdapter([TransportError(429, "rate_limit", "slow"), _FakeStream(DELTAS[:1])])
    _use(monkeypatch, adapter)

    response = client.post("/chat/complete/stream", json=BODY)

    assert [name for name, _ in _events(response.text)] == ["thinking", "message"]
    assert len(adapter.opened) == 2


def test_failure_mid_stream_is_one_error_event_and_no_message(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    stream = _FakeStream(DELTAS[:2], fail=TransportError(502, "provider", "overloaded"))
    adapter = _FakeAdapter([stream])
    _use(monkeypatch, adapter)
    caplog.set_level("INFO", logger="dwar")

    response = client.post("/chat/complete/stream", json=BODY)

    events = _events(response.text)
    assert [name for name, _ in events] == ["thinking", "thinking", "error"]
    assert events[-1][1] == {"error": {"type": "provider", "message": "overloaded"}, "status": 502}
    assert len(adapter.opened) == 1
    assert stream.closed == 1
    assert not [r for r in caplog.records if r.getMessage() == "inference"]
    assert [r.code for r in caplog.records if getattr(r, "code", None) == "provider"]


def test_stream_validates_like_the_plain_route(client: TestClient) -> None:
    response = client.post("/chat/complete/stream", json={**BODY, "model": "x"})
    assert response.status_code == 422
    assert response.json()["error"]["type"] == "invalid_request"

    missing_caller = TestClient(client.app).post("/chat/complete/stream", json=BODY)
    assert missing_caller.status_code == 422


def test_stream_without_key_is_provider_unconfigured(client: TestClient) -> None:
    response = client.post("/chat/complete/stream", json=BODY)
    assert response.status_code == 503
    assert response.json()["error"]["type"] == "provider_unconfigured"


def test_non_anthropic_endpoint_is_streaming_unsupported(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    from config import ChatEndpoint

    gemini = ChatEndpoint(provider="gemini", model="g", max_tokens=10, effort=None)
    monkeypatch.setattr(get_config().chat, "complete", gemini)

    response = client.post("/chat/complete/stream", json=BODY)

    assert response.status_code == 501
    assert response.json()["error"]["type"] == "streaming_unsupported"


def _raw(kind: str, **fields):
    return SimpleNamespace(type=kind, **fields)


class _SdkStream:
    """The SDK's MessageStream: raw events, then the accumulated message."""

    def __init__(self, events: list, fail: Exception | None = None) -> None:
        self._events = events
        self._fail = fail

    def __iter__(self):
        yield from self._events
        if self._fail is not None:
            raise self._fail

    def get_final_message(self):
        return SimpleNamespace(
            content=[
                SimpleNamespace(type="thinking", thinking="Hm.", signature="sig"),
                SimpleNamespace(type="tool_use", id="tu_9", name="yield", input={}),
            ],
            stop_reason="tool_use",
            usage=SimpleNamespace(
                input_tokens=1, output_tokens=2, cache_read_input_tokens=None, cache_creation_input_tokens=None
            ),
        )


class _Manager:
    def __init__(self, stream=None, fail: Exception | None = None) -> None:
        self._stream = stream
        self._fail = fail
        self.exited = 0

    def __enter__(self):
        if self._fail is not None:
            raise self._fail
        return self._stream

    def __exit__(self, *exc) -> None:
        self.exited += 1


def _adapter(manager: _Manager, seen: dict):
    from inference.anthropic import AnthropicAdapter

    adapter = AnthropicAdapter(api_key="k", model="m", max_tokens=100, effort="high", timeout_seconds=5)

    def stream(**kwargs):
        seen.update(kwargs)
        return manager

    adapter._client = SimpleNamespace(messages=SimpleNamespace(stream=stream))
    return adapter


def _request() -> ChatRequest:
    return ChatRequest.model_validate(BODY)


def test_anthropic_stream_maps_raw_events_and_normalizes_the_final_message() -> None:
    events = [
        _raw("message_start", message=None),
        _raw("content_block_start", index=0, content_block=SimpleNamespace(type="thinking")),
        _raw("content_block_delta", index=0, delta=SimpleNamespace(type="thinking_delta", thinking="Hm.")),
        _raw("content_block_delta", index=0, delta=SimpleNamespace(type="signature_delta", signature="sig")),
        _raw("thinking", thinking="Hm.", snapshot="Hm."),
        _raw("content_block_start", index=1, content_block=SimpleNamespace(type="tool_use", id="tu_9", name="yield")),
        _raw("content_block_delta", index=1, delta=SimpleNamespace(type="input_json_delta", partial_json="{}")),
        _raw("message_stop"),
    ]
    manager = _Manager(_SdkStream(events))
    seen: dict = {}
    stream = _adapter(manager, seen).stream(
        ChatRequest.model_validate({**BODY, "system": [{"type": "text", "text": "sys"}, {"type": "text", "text": "agent block", "cache": True}]})
    )

    deltas = list(stream)

    assert deltas == [
        ThinkingDelta(type="thinking", index=0, text="Hm."),
        ToolUseStart(type="tool_use", index=1, id="tu_9", name="yield"),
    ]
    assert stream.response is not None
    assert stream.response.stop_reason == "tool_use"
    assert stream.response.content[0] == ThinkingBlock(type="thinking", thinking="Hm.", signature="sig")
    assert stream.response.usage.cache_read_input_tokens == 0
    assert seen["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert seen["system"][-1]["text"] == "agent block"
    stream.close()
    stream.close()
    assert manager.exited == 1


def _status_error(status: int) -> anthropic.APIStatusError:
    response = httpx.Response(status, request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"))
    return anthropic.APIStatusError("boom", response=response, body=None)


def test_anthropic_stream_open_errors_map_like_the_plain_call() -> None:
    adapter = _adapter(_Manager(fail=_status_error(529)), {})
    with pytest.raises(TransportError) as retryable:
        adapter.stream(_request())
    assert (retryable.value.status_code, retryable.value.type) == (502, "provider")

    adapter = _adapter(_Manager(fail=_status_error(400)), {})
    with pytest.raises(DwarError) as final:
        adapter.stream(_request())
    assert (final.value.status_code, final.value.type) == (502, "provider")


def test_anthropic_error_event_mid_stream_is_retryable_provider_failure() -> None:
    manager = _Manager(_SdkStream([], fail=_status_error(200)))
    stream = _adapter(manager, {}).stream(_request())

    with pytest.raises(TransportError) as failed:
        list(stream)

    assert (failed.value.status_code, failed.value.type) == (502, "provider")
    assert stream.response is None
