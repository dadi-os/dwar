import json
import logging
from collections.abc import Iterator

from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from errors import DwarError, TransportError
from inference import complete_agent, complete_text, stream_agent, stream_text
from inference.types import ChatRequest as InternalChatRequest
from inference.types import ChatResponse as InternalChatResponse
from inference.types import StreamDelta
from logutil import log_extra, request_id_var
from routers.v1.schemas import ChatRequest, ChatResponse

router = APIRouter()
logger = logging.getLogger("dwar")


def _to_internal(request: ChatRequest) -> InternalChatRequest:
    return InternalChatRequest.model_validate(request.model_dump())


def _to_http(response: InternalChatResponse) -> ChatResponse:
    return ChatResponse.model_validate(response.model_dump(exclude={"provider_stop_reason"}))


@router.post("/agent", response_model=ChatResponse)
def agent(body: ChatRequest) -> ChatResponse:
    return _to_http(complete_agent(_to_internal(body)))


@router.post("/complete", response_model=ChatResponse)
def complete(body: ChatRequest) -> ChatResponse:
    return _to_http(complete_text(_to_internal(body)))


@router.post("/agent/stream")
def agent_stream(body: ChatRequest) -> StreamingResponse:
    return _sse(stream_agent(_to_internal(body)))


@router.post("/complete/stream")
def complete_stream(body: ChatRequest) -> StreamingResponse:
    return _sse(stream_text(_to_internal(body)))


def _sse(events: Iterator[StreamDelta | InternalChatResponse]) -> StreamingResponse:
    """_sse serves an opened chat stream as Server-Sent Events: `thinking`, `text` and `tool_use`
    deltas, then `message` with the plain route's body. A failure after the stream opened is one
    `error` event, `{error: {type, message}, status}` with the status the plain route would have
    answered, and ends the stream with no `message`."""
    request_id = request_id_var.get()

    def body() -> Iterator[str]:
        try:
            for event in events:
                if isinstance(event, InternalChatResponse):
                    yield _event("message", _to_http(event).model_dump())
                else:
                    yield _event(event.type, event.model_dump(exclude={"type"}))
        except (DwarError, TransportError) as exc:
            logger.log(
                logging.ERROR if exc.status_code >= 500 else logging.WARNING,
                exc.message,
                extra=log_extra(code=exc.type, request_id=request_id, status=exc.status_code),
            )
            yield _event("error", {"error": {"type": exc.type, "message": exc.message}, "status": exc.status_code})

    return StreamingResponse(body(), media_type="text/event-stream", headers={"cache-control": "no-cache"})


def _event(name: str, data: object) -> str:
    return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
