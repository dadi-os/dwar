"""Behavior tests for native chat images: contract validation, Anthropic shaping and normalization."""

from __future__ import annotations

import base64
import io
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from config import get_config
from errors import DwarError
from inference.anthropic import AnthropicAdapter
from inference.images import normalize_for_anthropic
from inference.types import ChatRequest


def _image(size: tuple[int, int], fmt: str = "PNG", mode: str = "RGB") -> bytes:
    pixels = Image.effect_noise(size, 60).convert(mode)
    out = io.BytesIO()
    pixels.save(out, fmt)
    return out.getvalue()


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


def _block(data: bytes, media_type: str = "image/png") -> dict[str, str]:
    return {"type": "image", "media_type": media_type, "data": _b64(data)}


def _body(messages: list[dict[str, object]]) -> dict[str, object]:
    return {"system": "sys", "tool_choice": "auto", "messages": messages}


@pytest.fixture()
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    for key in ("ANTHROPIC_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY", "DEEPGRAM_API_KEY"):
        monkeypatch.setenv(key, "")
    get_config.cache_clear()
    from app import create_app

    return TestClient(create_app(), headers={"X-Dadi-Caller": "tests/images"})


def _post(client: TestClient, messages: list[dict[str, object]]):
    return client.post("/chat/complete", json=_body(messages))


def test_describe_max_tokens_is_8192() -> None:
    assert get_config().image.describe.max_tokens == 8192


def test_user_image_and_tool_result_list_pass_validation(client: TestClient) -> None:
    png = _image((8, 8))
    messages = [
        {"role": "user", "content": [{"type": "text", "text": "look"}, _block(png)]},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "shot", "input": {}}]},
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "t1",
                    "content": [{"type": "text", "text": "page"}, _block(png)],
                }
            ],
        },
    ]
    response = _post(client, messages)
    assert response.status_code == 503
    assert response.json()["error"]["type"] == "provider_unconfigured"


def test_assistant_image_is_rejected(client: TestClient) -> None:
    response = _post(client, [{"role": "assistant", "content": [_block(_image((8, 8)))]}])
    assert response.status_code == 422
    assert "image blocks appear only in user messages" in response.json()["error"]["message"]


@pytest.mark.parametrize(
    ("block", "fragment"),
    [
        ({"type": "image", "media_type": "image/bmp", "data": "AAAA"}, "messages[0].content[0].media_type"),
        (
            {"type": "image", "media_type": "image/png", "data": "not base64!"},
            "messages[0].content[0].data is not valid base64",
        ),
        ({"type": "image", "media_type": "image/png", "data": ""}, "must not be empty"),
    ],
)
def test_bad_image_is_rejected_naming_the_block(client: TestClient, block: dict[str, str], fragment: str) -> None:
    response = _post(client, [{"role": "user", "content": [block]}])
    assert response.status_code == 422
    assert response.json()["error"]["type"] == "invalid_request"
    assert fragment in response.json()["error"]["message"]


def test_oversize_image_in_tool_result_is_rejected(client: TestClient) -> None:
    limit = get_config().image.chat.max_bytes
    big = {"type": "image", "media_type": "image/png", "data": _b64(b"\0" * (limit + 1))}
    messages = [
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "t1", "content": [big]}],
        }
    ]
    response = _post(client, messages)
    assert response.status_code == 422
    assert "messages[0].content[0].content[0] exceeds max size" in response.json()["error"]["message"]


def test_tool_result_content_rejects_other_blocks(client: TestClient) -> None:
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "t1",
                    "content": [{"type": "tool_use", "id": "x", "name": "n", "input": {}}],
                }
            ],
        }
    ]
    assert _post(client, messages).status_code == 422


def _adapter(sent: dict[str, object]) -> AnthropicAdapter:
    def create(**kwargs: object) -> SimpleNamespace:
        sent.update(kwargs)
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text="ok")],
            stop_reason="end_turn",
            usage=SimpleNamespace(
                input_tokens=1, output_tokens=1, cache_read_input_tokens=0, cache_creation_input_tokens=0
            ),
        )

    adapter = AnthropicAdapter(api_key="k", model="m", max_tokens=10, effort="medium", timeout_seconds=1)
    adapter._client = SimpleNamespace(messages=SimpleNamespace(create=create))
    return adapter


def test_anthropic_request_shape_for_user_image_and_tool_result_image() -> None:
    png = _image((8, 8))
    request = ChatRequest.model_validate(
        _body(
            [
                {"role": "user", "content": [{"type": "text", "text": "look"}, _block(png)]},
                {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "shot", "input": {}}]},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "t1",
                            "content": [{"type": "text", "text": "page"}, _block(png)],
                        },
                        {"type": "tool_result", "tool_use_id": "t2", "content": "plain"},
                    ],
                },
            ]
        )
    )
    sent: dict[str, object] = {}
    _adapter(sent).complete(request)

    image = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": _b64(png)}}
    messages = sent["messages"]
    assert messages[0]["content"] == [{"type": "text", "text": "look"}, image]
    result = messages[2]["content"][0]
    assert result["content"] == [{"type": "text", "text": "page"}, image]
    assert messages[2]["content"][1]["content"] == "plain"
    assert messages[2]["content"][-1]["cache_control"] == {"type": "ephemeral"}


def test_small_image_passes_through_byte_for_byte() -> None:
    for fmt, media_type in (("PNG", "image/png"), ("JPEG", "image/jpeg"), ("GIF", "image/gif"), ("WEBP", "image/webp")):
        data = _image((64, 48), fmt)
        assert normalize_for_anthropic(data, media_type) == (data, media_type)


def test_large_image_is_downscaled_to_the_long_edge_limit() -> None:
    data = _image((3136, 1000), "JPEG")
    out, media_type = normalize_for_anthropic(data, "image/jpeg")
    image = Image.open(io.BytesIO(out))
    assert media_type == "image/jpeg"
    assert image.size == (1568, 500)


def test_normalization_is_deterministic() -> None:
    data = _image((2000, 1500), "PNG")
    assert normalize_for_anthropic(data, "image/png") == normalize_for_anthropic(data, "image/png")


def test_alpha_png_keeps_alpha_when_downscaled() -> None:
    data = _image((2000, 1000), "PNG", "RGBA")
    out, media_type = normalize_for_anthropic(data, "image/png")
    image = Image.open(io.BytesIO(out))
    assert media_type == "image/png"
    assert image.mode == "RGBA"
    assert image.size == (1568, 784)


def test_oversized_png_within_the_edge_limit_becomes_jpeg() -> None:
    data = _image((1500, 1500), "PNG")
    assert len(data) > get_config().image.chat.provider_max_bytes
    out, media_type = normalize_for_anthropic(data, "image/png")
    assert media_type == "image/jpeg"
    assert Image.open(io.BytesIO(out)).size == (1500, 1500)


def test_large_webp_becomes_a_jpeg_still() -> None:
    out, media_type = normalize_for_anthropic(_image((2000, 1000), "WEBP"), "image/webp")
    assert media_type == "image/jpeg"
    assert Image.open(io.BytesIO(out)).size == (1568, 784)


def test_exif_rotation_is_applied() -> None:
    img = Image.new("RGB", (40, 20), "red")
    exif = Image.Exif()
    exif[0x0112] = 6
    out = io.BytesIO()
    img.save(out, "JPEG", exif=exif)
    data, _ = normalize_for_anthropic(out.getvalue(), "image/jpeg")
    assert Image.open(io.BytesIO(data)).size == (20, 40)


def test_corrupt_image_is_a_422_invalid_image() -> None:
    with pytest.raises(DwarError) as raised:
        normalize_for_anthropic(b"definitely not an image", "image/png")
    assert (raised.value.status_code, raised.value.type) == (422, "invalid_image")


def test_foreign_tool_result_images_become_labelled_text() -> None:
    from inference.history import foreign_turns_as_text

    png = _image((8, 8))
    request = ChatRequest.model_validate(
        _body(
            [
                {
                    "role": "assistant",
                    "provider": "gemini",
                    "content": [{"type": "tool_use", "id": "t1", "name": "shot", "input": {}}],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "t1",
                            "content": [{"type": "text", "text": "page"}, _block(png)],
                        }
                    ],
                },
            ]
        )
    )
    shaped = foreign_turns_as_text(request.messages, "anthropic")
    text = shaped[1].content[0].text
    assert text.startswith("[other model shot result]\npage\n[image: image/png, ")
    assert text.endswith(" KB]")


def test_gemini_rejects_images_in_tool_results_and_sends_user_images_inline() -> None:
    from inference.gemini import _to_contents

    png = _image((8, 8))
    user = ChatRequest.model_validate(_body([{"role": "user", "content": [_block(png)]}]))
    part = _to_contents(user.messages)[0].parts[0]
    assert part.inline_data.data == png

    results = ChatRequest.model_validate(
        _body(
            [
                {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "shot", "input": {}}]},
                {
                    "role": "user",
                    "content": [{"type": "tool_result", "tool_use_id": "t1", "content": [_block(png)]}],
                },
            ]
        )
    )
    with pytest.raises(DwarError) as raised:
        _to_contents(results.messages)
    assert (raised.value.status_code, raised.value.type) == (501, "image_unsupported")
