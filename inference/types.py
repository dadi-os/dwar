"""Version-agnostic inference types. HTTP contracts live with their version routers."""

from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, model_validator

StopReason = Literal["end_turn", "tool_use", "max_tokens", "error"]
Role = Literal["user", "assistant"]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


Provider = Literal["anthropic", "gemini"]
ToolChoice = Literal["auto", "any"]

MAX_CACHED_SYSTEM_BLOCKS = 2
"""How many system blocks a caller may mark `cache`: with the cache_breakpoint turn and the newest
message that is four breakpoints, Anthropic's limit."""


class SystemBlock(_Model):
    """One block of a system prompt given as a list. `cache` ends a prefix the caller sends unchanged
    across requests (the shared agent doctrine, an agent's own part): Anthropic keeps a one-hour
    entry there. When no block of a request is marked, the last one is, as for a plain string."""

    type: Literal["text"]
    text: str = Field(min_length=1)
    cache: bool = False


class TextBlock(_Model):
    type: Literal["text"]
    text: str
    thought_signature: str | None = None
    """Opaque provider state (Gemini signs a trailing text part). Round-trip unchanged."""


class ThinkingBlock(_Model):
    type: Literal["thinking"]
    thinking: str
    signature: str | None = None
    """Anthropic's thinking signature, or Gemini's signature on a thought part."""


class RedactedThinkingBlock(_Model):
    type: Literal["redacted_thinking"]
    data: str


class ToolUseBlock(_Model):
    type: Literal["tool_use"]
    id: str
    name: str
    input: dict[str, Any]
    thought_signature: str | None = None
    """Opaque provider state (Gemini thought signatures). Round-trip unchanged."""


class ImageBlock(_Model):
    """A native image the model sees: base64 `data` with no data-URL prefix. The HTTP contract
    validates media type, base64 and size; adapters normalize it for their provider."""

    type: Literal["image"]
    media_type: str
    data: str


ToolResultContent = Annotated[Union[TextBlock, ImageBlock], Field(discriminator="type")]


class ToolResultBlock(_Model):
    type: Literal["tool_result"]
    tool_use_id: str
    content: str | list[ToolResultContent]
    """A plain string, or text and image blocks."""
    is_error: bool = False


ContentBlock = Annotated[
    Union[TextBlock, ImageBlock, ThinkingBlock, RedactedThinkingBlock, ToolUseBlock, ToolResultBlock],
    Field(discriminator="type"),
]

ResponseBlock = Annotated[
    Union[TextBlock, ThinkingBlock, RedactedThinkingBlock, ToolUseBlock],
    Field(discriminator="type"),
]

_ASSISTANT_ONLY = {"thinking", "redacted_thinking", "tool_use"}
_USER_ONLY = {"tool_result", "image"}


class Message(_Model):
    role: Role
    content: str | list[ContentBlock]
    provider: Provider | None = None
    """Who produced an assistant turn. Adapters replay their own provider's turns
    verbatim (thinking, signatures) and translate the other provider's turns. None is
    plain text with no provider state (a transcript line).
    """
    cache_breakpoint: bool = False
    """Ends a prefix the caller resends unchanged across requests beyond the one in
    flight. Adapters that cache by prefix keep a long-lived entry here; merging or
    translating the turn carries the mark onto the turn it lands in.
    """
    _cache_through: int | None = PrivateAttr(default=None)
    """Set by merge_turns when later turns were folded into a marked turn: the count of leading
    blocks that are the stable part, so the mark lands on block `_cache_through - 1`. None is the last block."""


class Tool(_Model):
    name: str
    description: str
    input_schema: dict[str, Any]


class Usage(_Model):
    input_tokens: int
    output_tokens: int
    cache_read_input_tokens: int
    cache_creation_input_tokens: int
    ephemeral_5m_input_tokens: int = 0
    ephemeral_1h_input_tokens: int = 0
    """Split of cache_creation_input_tokens by entry lifetime (one-hour writes cost more)."""


class ChatRequest(_Model):
    system: str | list[SystemBlock]
    """A plain string is one block; a list is sent as its blocks, in order (see SystemBlock)."""
    messages: list[Message]
    tools: list[Tool] = Field(default_factory=list)
    tool_choice: ToolChoice
    """auto lets the model think and write before (or instead of) a tool call; any
    forces a tool call on every turn and leaves no room to think.
    """

    def system_texts(self) -> list[tuple[str, bool]]:
        """The system as (text, cache) pairs in order: a plain string is one unmarked pair."""
        if isinstance(self.system, str):
            return [(self.system, False)]
        return [(block.text, block.cache) for block in self.system]

    @model_validator(mode="after")
    def check_block_roles(self) -> "ChatRequest":
        if isinstance(self.system, list):
            if not self.system:
                raise ValueError("system must not be an empty list")
            if sum(block.cache for block in self.system) > MAX_CACHED_SYSTEM_BLOCKS:
                raise ValueError(f"at most {MAX_CACHED_SYSTEM_BLOCKS} system blocks set cache")
        if sum(message.cache_breakpoint for message in self.messages) > 1:
            raise ValueError("at most one message sets cache_breakpoint")
        for message in self.messages:
            if message.role != "assistant" and message.provider is not None:
                raise ValueError("provider appears only on assistant messages")
            if isinstance(message.content, str):
                continue
            for block in message.content:
                if block.type in _ASSISTANT_ONLY and message.role != "assistant":
                    raise ValueError(f"{block.type} blocks appear only in assistant messages")
                if block.type in _USER_ONLY and message.role != "user":
                    raise ValueError(f"{block.type} blocks appear only in user messages")
        return self


class ChatResponse(_Model):
    content: list[ResponseBlock]
    stop_reason: StopReason
    usage: Usage
    provider: Provider
    provider_stop_reason: str | None
    """The provider's own stop reason (e.g. Gemini's MALFORMED_FUNCTION_CALL) before it is
    mapped to `stop_reason`; logged on the inference line, never part of the HTTP contract."""


class ThinkingDelta(_Model):
    """A piece of a thinking block as the provider streams it (Anthropic: the summarized text)."""

    type: Literal["thinking"]
    index: int
    """The content block it belongs to, in the final response's order."""
    text: str


class TextDelta(_Model):
    """A piece of a text block as the provider streams it."""

    type: Literal["text"]
    index: int
    text: str


class ToolUseStart(_Model):
    """A tool call begins; its input arrives only in the final response."""

    type: Literal["tool_use"]
    index: int
    id: str
    name: str


StreamDelta = Annotated[ThinkingDelta | TextDelta | ToolUseStart, Field(discriminator="type")]
"""What a chat stream relays before its final response."""


class EmbedResult(_Model):
    embeddings: list[list[float]]
    dimensions: int
    input_tokens: int


class DescribeResult(_Model):
    description: str
    usage: Usage


class CreateResult(_Model):
    media_type: str
    image: bytes
    usage: Usage


class TranscribeResult(_Model):
    text: str
    duration_seconds: float
