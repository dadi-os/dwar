"""Behavior tests for the chat request's block-list `system` and the configured effort (no network)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from config import get_config
from inference.anthropic import AnthropicAdapter
from inference.types import ChatRequest, ChatResponse, TextBlock, Usage

MESSAGES = [{"role": "user", "content": "hi"}]
ONE_HOUR = {"type": "ephemeral", "ttl": "1h"}


def _adapter(effort: str) -> AnthropicAdapter:
    return AnthropicAdapter(api_key="k", model="m", max_tokens=100, effort=effort, timeout_seconds=5)


def _request(**fields) -> ChatRequest:
    return ChatRequest.model_validate({"tool_choice": "auto", "messages": MESSAGES, **fields})


def test_a_plain_string_renders_as_before() -> None:
    kwargs = _adapter("xhigh")._kwargs(_request(system="sys"))
    assert kwargs["system"] == [{"type": "text", "text": "sys", "cache_control": ONE_HOUR}]

    empty = _adapter("xhigh")._kwargs(_request(system=""))
    assert empty["system"] == [{"type": "text", "text": ""}]


def test_an_agent_step_renders_as_the_removed_agent_route_did() -> None:
    """Hath's agent step, [its system, its doctrine (cache)], renders as /chat/agent rendered that
    system with agent.txt: the doctrine last with the one-hour entry, at the configured effort xhigh."""
    endpoint = get_config().chat.complete
    kwargs = _adapter(endpoint.effort)._kwargs(
        _request(system=[{"type": "text", "text": "hath system"}, {"type": "text", "text": "doctrine", "cache": True}])
    )
    assert kwargs["system"] == [{"type": "text", "text": "hath system"}, {"type": "text", "text": "doctrine", "cache_control": ONE_HOUR}]
    assert kwargs["output_config"] == {"effort": "xhigh"}
    assert (endpoint.model, endpoint.max_tokens) == ("claude-haiku-5-5", 32768), "the model and budget the agent route used"


def test_marked_blocks_get_the_one_hour_entry_and_unmarked_lists_cache_their_last_block() -> None:
    marked = _adapter("high")._kwargs(
        _request(
            system=[
                {"type": "text", "text": "shared", "cache": True},
                {"type": "text", "text": "own", "cache": True},
                {"type": "text", "text": "tail"},
            ]
        ),
    )
    assert marked["system"] == [
        {"type": "text", "text": "shared", "cache_control": ONE_HOUR},
        {"type": "text", "text": "own", "cache_control": ONE_HOUR},
        {"type": "text", "text": "tail"},
    ]
    unmarked = _adapter("high")._kwargs(_request(system=[{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]))
    assert unmarked["system"] == [{"type": "text", "text": "a"}, {"type": "text", "text": "b", "cache_control": ONE_HOUR}]


def test_two_marked_system_blocks_with_the_thread_breakpoints_make_four_cache_controls() -> None:
    """Hath's agent step: [shared (cache), own (cache)] then a frozen-thread turn and the newest message."""
    kwargs = _adapter("xhigh")._kwargs(
        _request(
            system=[{"type": "text", "text": "shared", "cache": True}, {"type": "text", "text": "own", "cache": True}],
            messages=[
                {"role": "user", "content": "old", "cache_breakpoint": True},
                {"role": "assistant", "content": "mid"},
                {"role": "user", "content": "new"},
            ],
        )
    )
    marks = [b["cache_control"] for b in kwargs["system"] if "cache_control" in b]
    for message in kwargs["messages"]:
        marks += [b["cache_control"] for b in message["content"] if isinstance(b, dict) and "cache_control" in b]
    assert marks == [ONE_HOUR, ONE_HOUR, ONE_HOUR, {"type": "ephemeral"}]


def test_a_third_marked_system_block_is_refused() -> None:
    with pytest.raises(ValueError):
        _request(system=[{"type": "text", "text": t, "cache": True} for t in "abc"])


@pytest.fixture()
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    get_config.cache_clear()
    from app import create_app

    return TestClient(create_app(), headers={"X-Dadi-Caller": "tests/blocks"})


@pytest.mark.parametrize(
    "fields",
    [
        {"system": "s", "effort": "xhigh"},
        {"system": []},
        {"system": [{"type": "text", "text": ""}]},
        {"system": [{"type": "text", "text": "a", "cache": True, "ttl": "1h"}]},
        {"system": [{"type": "text", "text": t, "cache": True} for t in "abc"]},
    ],
)
def test_an_effort_field_or_bad_system_blocks_are_invalid_requests(client: TestClient, fields: dict) -> None:
    for path in ("/chat/complete", "/chat/complete/stream"):
        response = client.post(path, json={"tool_choice": "auto", "messages": MESSAGES, **fields})
        assert response.status_code == 422, (path, fields)
        assert response.json()["error"]["type"] == "invalid_request"


def test_system_blocks_reach_the_adapter_and_the_inference_line_records_the_configured_effort(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    seen: list[ChatRequest] = []

    class _Adapter:
        def complete(self, request: ChatRequest) -> ChatResponse:
            seen.append(request)
            return ChatResponse(
                provider="anthropic",
                content=[TextBlock(type="text", text="ok")],
                stop_reason="end_turn",
                provider_stop_reason="end_turn",
                usage=Usage(input_tokens=1, output_tokens=1, cache_read_input_tokens=0, cache_creation_input_tokens=0),
            )

    monkeypatch.setattr("inference._chat_adapter", lambda endpoint: _Adapter())
    caplog.set_level("INFO", logger="dwar")

    blocks = [{"type": "text", "text": "own"}, {"type": "text", "text": "doctrine", "cache": True}]
    assert client.post("/chat/complete", json={"tool_choice": "auto", "messages": MESSAGES, "system": blocks}).status_code == 200

    assert seen[0].system_texts() == [("own", False), ("doctrine", True)]
    lines = [r for r in caplog.records if r.getMessage() == "inference"]
    assert [(line.route, line.effort) for line in lines] == [("chat.complete", "xhigh")]
