"""Behavior tests for the chat request's `effort` and block-list `system` (no network)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from config import ChatEndpoint, get_config
from inference.anthropic import AnthropicAdapter
from inference.types import ChatRequest, ChatResponse, TextBlock, Usage
from prompts import agent_prompt_block

MESSAGES = [{"role": "user", "content": "hi"}]
ONE_HOUR = {"type": "ephemeral", "ttl": "1h"}


def _adapter(effort: str) -> AnthropicAdapter:
    return AnthropicAdapter(api_key="k", model="m", max_tokens=100, effort=effort, timeout_seconds=5)


def _request(**fields) -> ChatRequest:
    return ChatRequest.model_validate({"tool_choice": "auto", "messages": MESSAGES, **fields})


def test_a_plain_string_renders_as_before() -> None:
    kwargs = _adapter("high")._kwargs(_request(system="sys"), None)
    assert kwargs["system"] == [{"type": "text", "text": "sys", "cache_control": ONE_HOUR}]
    assert kwargs["output_config"] == {"effort": "high"}

    empty = _adapter("high")._kwargs(_request(system=""), None)
    assert empty["system"] == [{"type": "text", "text": ""}]


def test_complete_with_xhigh_and_the_doctrine_as_a_cached_block_is_exactly_the_old_agent_call() -> None:
    hath_system = "system.md\n\ncharter\n\nlineage\n\ndirectory"
    old = _adapter(get_config().chat.agent.effort)._kwargs(_request(system=hath_system), agent_prompt_block())
    new = _adapter(get_config().chat.complete.effort)._kwargs(
        _request(
            system=[{"type": "text", "text": hath_system}, {"type": "text", "text": agent_prompt_block(), "cache": True}],
            effort="xhigh",
        ),
        None,
    )
    assert new == old
    assert old["output_config"] == {"effort": "xhigh"}
    assert get_config().chat.agent.model == get_config().chat.complete.model
    assert get_config().chat.agent.max_tokens == get_config().chat.complete.max_tokens


def test_marked_blocks_get_the_one_hour_entry_and_unmarked_lists_cache_their_last_block() -> None:
    marked = _adapter("high")._kwargs(
        _request(
            system=[
                {"type": "text", "text": "shared", "cache": True},
                {"type": "text", "text": "own", "cache": True},
                {"type": "text", "text": "tail"},
            ]
        ),
        None,
    )
    assert marked["system"] == [
        {"type": "text", "text": "shared", "cache_control": ONE_HOUR},
        {"type": "text", "text": "own", "cache_control": ONE_HOUR},
        {"type": "text", "text": "tail"},
    ]
    unmarked = _adapter("high")._kwargs(_request(system=[{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]), None)
    assert unmarked["system"] == [{"type": "text", "text": "a"}, {"type": "text", "text": "b", "cache_control": ONE_HOUR}]


@pytest.fixture()
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    get_config.cache_clear()
    from app import create_app

    return TestClient(create_app(), headers={"X-Dadi-Caller": "tests/blocks"})


@pytest.mark.parametrize(
    "fields",
    [
        {"system": "s", "effort": "max"},
        {"system": "s", "effort": "low"},
        {"system": []},
        {"system": [{"type": "text", "text": ""}]},
        {"system": [{"type": "text", "text": "a", "cache": True, "ttl": "1h"}]},
        {"system": [{"type": "text", "text": t, "cache": True} for t in "abc"]},
    ],
)
def test_bad_effort_or_system_blocks_are_invalid_requests(client: TestClient, fields: dict) -> None:
    for path in ("/chat/complete", "/chat/complete/stream"):
        response = client.post(path, json={"tool_choice": "auto", "messages": MESSAGES, **fields})
        assert response.status_code == 422, (path, fields)
        assert response.json()["error"]["type"] == "invalid_request"


def test_effort_reaches_the_adapter_and_the_inference_line(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    seen: list[ChatRequest] = []

    class _Adapter:
        def complete(self, request: ChatRequest, agent_block: str | None) -> ChatResponse:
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
    assert client.post("/chat/complete", json={"tool_choice": "auto", "messages": MESSAGES, "system": blocks, "effort": "xhigh"}).status_code == 200
    assert client.post("/chat/complete", json={"tool_choice": "auto", "messages": MESSAGES, "system": "s"}).status_code == 200

    assert seen[0].effort == "xhigh"
    assert seen[0].system_texts() == [("own", False), ("doctrine", True)]
    assert seen[1].effort is None
    lines = [r for r in caplog.records if r.getMessage() == "inference"]
    assert [(line.route, line.effort) for line in lines] == [("chat.complete", "xhigh"), ("chat.complete", "high")]


def test_effort_on_a_non_anthropic_endpoint_is_invalid(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(get_config().chat, "complete", ChatEndpoint(provider="gemini", model="g", max_tokens=10, effort=None))
    response = client.post("/chat/complete", json={"tool_choice": "auto", "messages": MESSAGES, "system": "s", "effort": "xhigh"})
    assert response.status_code == 422
    assert "effort applies only to anthropic" in response.json()["error"]["message"]
