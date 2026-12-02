"""Where the Anthropic adapter puts cache_control when Hath's wake header merges into the marked thread turn (no network)."""

from __future__ import annotations

from types import SimpleNamespace

from inference.anthropic import AnthropicAdapter, _usage_of
from inference.types import ChatRequest

ONE_HOUR = {"type": "ephemeral", "ttl": "1h"}
FIVE_MIN = {"type": "ephemeral"}


def _kwargs(messages: list[dict]) -> dict:
    adapter = AnthropicAdapter(api_key="k", model="m", max_tokens=100, effort="xhigh", timeout_seconds=5)
    request = ChatRequest.model_validate(
        {
            "tool_choice": "auto",
            "system": [{"type": "text", "text": "shared"}, {"type": "text", "text": "own", "cache": True}],
            "messages": messages,
        }
    )
    return adapter._kwargs(request)


def _marks(kwargs: dict) -> list[tuple[str, int, int, str]]:
    """(where, message index, block index, ttl) of every cache_control in the rendered request."""
    found = [("system", i, 0, b["cache_control"].get("ttl", "5m")) for i, b in enumerate(kwargs["system"]) if "cache_control" in b]
    for m, message in enumerate(kwargs["messages"]):
        for b, block in enumerate(message["content"]):
            if "cache_control" in block:
                found.append(("message", m, b, block["cache_control"].get("ttl", "5m")))
    return found


def test_header_merged_into_the_marked_turn_stays_outside_the_one_hour_entry() -> None:
    kwargs = _kwargs(
        [
            {"role": "user", "content": "earlier"},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "incoming message", "cache_breakpoint": True},
            {"role": "user", "content": "[Now] 12:00\n24h activity ..."},
        ]
    )
    last = kwargs["messages"][-1]
    assert [b["text"] for b in last["content"]] == ["incoming message", "[Now] 12:00\n24h activity ..."]
    assert last["content"][0]["cache_control"] == ONE_HOUR
    assert last["content"][1]["cache_control"] == FIVE_MIN
    assert _marks(kwargs) == [("system", 1, 0, "1h"), ("message", 2, 0, "1h"), ("message", 2, 1, "5m")]


def test_tool_results_still_lead_and_the_mark_follows_the_marked_turns_blocks() -> None:
    kwargs = _kwargs(
        [
            {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "x", "input": {}}], "provider": "anthropic"},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "r"}], "cache_breakpoint": True},
            {"role": "user", "content": "header"},
        ]
    )
    content = kwargs["messages"][-1]["content"]
    assert [b["type"] for b in content] == ["tool_result", "text"]
    assert "cache_control" in content[0] and content[0]["cache_control"] == ONE_HOUR
    assert content[1]["cache_control"] == FIVE_MIN


def test_a_mark_with_nothing_folded_behind_it_is_unchanged() -> None:
    kwargs = _kwargs(
        [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "a", "cache_breakpoint": True},
        ]
    )
    assert _marks(kwargs)[-1] == ("message", 1, 0, "1h")
    assert len([m for m in _marks(kwargs) if m[0] == "message"]) == 1


def test_usage_carries_the_cache_creation_split() -> None:
    usage = SimpleNamespace(
        input_tokens=1,
        output_tokens=2,
        cache_read_input_tokens=3,
        cache_creation_input_tokens=30,
        cache_creation=SimpleNamespace(ephemeral_5m_input_tokens=10, ephemeral_1h_input_tokens=20),
    )
    out = _usage_of(usage)
    assert (out.ephemeral_5m_input_tokens, out.ephemeral_1h_input_tokens) == (10, 20)
    bare = _usage_of(SimpleNamespace(input_tokens=1, output_tokens=2, cache_read_input_tokens=None, cache_creation_input_tokens=None))
    assert (bare.ephemeral_5m_input_tokens, bare.ephemeral_1h_input_tokens) == (0, 0)
