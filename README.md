# Dwar

Stateless inference gateway for dadi. It takes a request, calls a model provider, returns a normalized response (or relays the provider's stream of it), and keeps nothing. Every chat caller uses `/chat/complete` (Hath's agent steps on `/chat/complete/stream` with its own agent doctrine as a cached system block; its router, Nas helpers, Yaad and Ghar on the plain route); the other routes serve embeddings, images, speech and web tools. It lives on the private mesh and must never be published to a host interface.

## Dependencies

- Provider APIs: Anthropic, Gemini, OpenAI, Deepgram (keys in `.env`)
- Nas for mesh DNS (`dwar.dadi`), compose/prod networking, and the shared logging contract

Dwar is unauthenticated by design. Device auth is not this module’s job.

## Layout

```
dwar/
  app.py              ASGI app, middleware, exception handlers
  config.py           models, budgets and limits in code; keys from env
  logutil.py          JSON logging (nas contract)
  errors.py           DwarError / TransportError
  prompts.py          prompt loader (image describe instruction)
  inference/          provider adapters; images.py normalizes chat images
  routers/v1/         HTTP routes + schemas
  prompts/            prompt text (describe.txt)
  tests/              pytest behavior suite
```

Dwar holds no agent prompt: Hath sends its agent doctrine (`hath/prompts/agent.md`) as a cached system block of each agent step.

## Config vs env

`config.py` holds every model ID (the chat endpoint `chat.complete`), token limit, Anthropic effort level, size cap, retry and timeout as constants. Changing a model or an effort is a push to Dwar; nothing on the box overrides them.

`.env` holds provider keys only: `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `OPENAI_API_KEY`, `DEEPGRAM_API_KEY`. Host/port come from Nas.

Dwar boots with empty keys allowed. Each route requires only its own key and returns `503` with `error.type` = `provider_unconfigured` if that key is unset.

## Local run

```sh
cp .env.example .env
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
uvicorn app:app --reload --host 127.0.0.1 --port 8080
pytest
```

Container listens on `8080` (internal). Do not publish that port to the host.

## CI / CD

| Workflow | When | What |
| --- | --- | --- |
| `ci.yml` → `ci` | PR + push to `main` | `pytest`, build `dev` + `production` images |
| `ci.yml` → `publish` | `main` after `ci` | Push `ghcr.io/<owner>/dwar:{latest,sha}` |

Concurrency cancels superseded runs on the same ref.

## Logging / error codes

Logs follow the nas JSON contract (`time`, `level`, `service=dwar`, `msg`, plus `code`, `request_id`, request summary fields). Uvicorn access logs and the provider SDKs' per-call info lines (`httpx`, `google_genai`) are off; one structured `request` line per call is emitted instead (healthy `/health` probes are not logged).

Every served inference call also emits one `inference` line: `caller`, `route` (`chat.complete`, `embed`, `image.describe`, `image.create`, `speech.transcribe`), `provider`, `model`, `effort` (chat), `duration_ms`, `request_id`, and the call's cost fields (`input_tokens`, `output_tokens`, `cache_read_input_tokens`, `cache_creation_input_tokens`, `stop_reason`; `audio_seconds` for speech). Prompt and response content are never logged. Dwar stays stateless — cost reporting is a LogQL query over these lines in Loki.

Every route except `/health` requires `X-Dadi-Caller` naming the service and actor that pays for the call (`hath/<agent id>`, `hath/router`, `yaad/ingest`, …); missing or blank is `invalid_request` (422).

HTTP errors: `{ "error": { "type": "<code>", "message": "..." } }`.

| Code | When |
| --- | --- |
| `invalid_request` | Validation / bad input (422) |
| `provider_unconfigured` | Required provider key missing (503) |
| `upstream_timeout` | Provider timeout after retries |
| `upstream_unreachable` | Provider connection failure after retries |
| `rate_limit` | Provider 429 after retries |
| `provider` | Non-retryable provider error |
| `invalid_image` | Chat image data that is valid base64 but not a decodable image (422) |
| `image_unsupported` | An image block the chat provider cannot take, e.g. inside a Gemini tool result (501) |
| `streaming_unsupported` | A `/stream` route on an endpoint whose provider has no stream adapter (501) |

See nas README for the shared infra catalog.

## Routes

| Method | Path | Model |
| --- | --- | --- |
| `GET` | `/health` | |
| `POST` | `/chat/complete` | Claude Haiku 5.5, effort `xhigh` |
| `POST` | `/chat/complete/stream` | `/chat/complete`, relayed as Server-Sent Events |
| `POST` | `/embed` | OpenAI text-embedding-3-small |
| `POST` | `/image/describe` | Gemini 3.6 Flash |
| `POST` | `/image/create` | Gemini 3.1 Flash Image |
| `POST` | `/speech/transcribe` | Deepgram |
| `POST` | `/web/search` | Claude Haiku 5.5 with web search (Hath's web tools) |
| `POST` | `/web/fetch` | Fetches public pages as text (Hath's web tools) |

Unknown top-level fields are a 422. There is no model, effort, temperature, or provider field on any request.

### Chat

`/chat/complete` is the one chat route: the caller's `system` is the whole instruction. The former `/chat/agent` routes (Dwar's `agent.txt` appended as a last cached block, effort `xhigh`) are gone; Hath sends the same request as `system: [{type: "text", text: <system>}, {type: "text", text: <agent doctrine>, cache: true}]`, and the chat endpoint's configured effort is `xhigh`.

Effort is Dwar's, not the caller's: `config.py` sets one effort for the chat endpoint, `xhigh`, the agent loop's, so agent steps are unchanged. Yaad, Ghar, Nas's helpers and Hath's router, which ran at `high`, now run at `xhigh` too; if that costs too much latency or money it is a one-line change to `chat.complete` in `config.py`. The `inference` line records the configured effort.

Chat endpoints share this body:

```json
{
  "system": "opaque agent system prompt",
  "messages": [
    { "role": "user", "content": "string or an array of blocks" }
  ],
  "tools": [
    {
      "name": "example",
      "description": "what it does",
      "input_schema": { "type": "object", "properties": {}, "required": [] }
    }
  ],
  "tool_choice": "auto"
}
```

`system` is a string, or a list of text blocks sent in order: `[{ "type": "text", "text": "...", "cache": true }]` (non-empty text; at most two blocks set `cache`, so with the `cache_breakpoint` turn and the newest message a request stays within Anthropic's four breakpoints). A block with `cache: true` ends a prefix the caller resends unchanged across requests, and gets a one-hour cache entry; when no block is marked, the last block gets it if it has text, which is exactly how a plain string has always been sent. Gemini receives the blocks as parts of its system instruction and ignores `cache`.

`tools` may be omitted or empty. `tool_choice` is required: `auto` lets the model think and write before, alongside, or instead of a tool call; `any` forces a tool call every turn, which leaves no room to think (use it for one-shot structured extraction, not agent loops).

Message `content` is a string or a list of `text` / `image` / `thinking` / `redacted_thinking` / `tool_use` / `tool_result` blocks. `thinking`, `redacted_thinking` and `tool_use` only on `assistant`; `tool_result` only on `user`. An assistant message may carry `provider` (`anthropic` | `gemini`) naming who produced it; send back exactly what a response returned, with its `provider`. At most one message may set `cache_breakpoint: true` to end a prefix the caller resends unchanged across loops (Hath marks the transcript a wake starts from); a merged turn carries the mark.

Each adapter replays its own provider's turns verbatim — thinking and signatures included, as Anthropic requires inside a tool loop — and translates the other provider's turns: Anthropic sees them as labelled text (`[other model thinking]`, `[other model called <tool>] {…}`, and the matching results), Gemini sees the other provider's thinking as labelled text and its tool calls as function calls carrying Google's `skip_thought_signature_validator` placeholder signature. Consecutive same-role turns are merged (tool results first); an assistant turn that opens with thinking stays whole behind a `[continue]` user turn.

#### Images

Agents see images natively. An `image` block is `{ "type": "image", "media_type": "image/jpeg" | "image/png" | "image/webp" | "image/gif", "data": "<base64, no data-URL prefix>" }`. It is allowed in `user` messages and inside tool results, never in `assistant` messages. A `tool_result`'s `content` is a string (as before) or a list of `text` and `image` blocks only.

Validation (422 `invalid_request`, the message names the block, e.g. `messages[2].content[0].content[1]`): the media type must be one of the four above, `data` must be non-empty valid base64, and the decoded image at most 10 MiB (`IMAGE.chat.max_bytes` in `config.py`). Data that is valid base64 but not a decodable image is `invalid_image` (422).

Anthropic takes at most 5 MB per image and downsizes above about 1568 px on the long edge, so the adapter normalizes each image (`inference/images.py`). An image with a long edge of at most 1568 px, a decoded size of at most 3.5 MB, no EXIF rotation and content matching its media type is sent byte for byte. Any other is re-encoded: EXIF orientation applied, first frame only (GIF, WebP), long edge downscaled to 1568 px with Lanczos resampling, then PNG when it has transparency or when it is a PNG that stays under 3.5 MB, else JPEG at quality 85. The output depends only on the input bytes, so the prompt prefix stays identical across requests and the prompt cache keeps hitting.

Gemini chat takes user-message images as inline data and rejects an image inside a tool result with `501 image_unsupported`. A tool result that holds images, replayed to the other provider as labelled text, reads `[image: image/png, 123 KB]` in place of each image.

`/image/describe` and `/image/create` are standalone plumbing: chat does not use them.

Response:

```json
{
  "provider": "anthropic",
  "content": [
    { "type": "thinking", "thinking": "...", "signature": "..." },
    { "type": "text", "text": "..." },
    { "type": "tool_use", "id": "...", "name": "...", "input": {} }
  ],
  "stop_reason": "tool_use",
  "usage": {
    "input_tokens": 0,
    "output_tokens": 0,
    "cache_read_input_tokens": 0,
    "cache_creation_input_tokens": 0
  }
}
```

`stop_reason`: `end_turn` | `tool_use` | `max_tokens` | `error`. `content` keeps the provider's block order: thinking (Anthropic adaptive thinking requested with `display: "summarized"`, since current Claude models return empty thinking text by default; or Gemini thought summaries), text and tool calls, in one turn. On Anthropic, the last message block is a five-minute prompt-cache breakpoint, so an agent loop resending its history pays cache-read price for everything up to the previous step; the system prompt (the blocks marked `cache`, else its last block) and the `cache_breakpoint` turn are one-hour breakpoints, so the next loop reads the tools, the system and its shared transcript instead of rewriting them; a request has at most four breakpoints (two system blocks, the turn, the newest message), Anthropic's limit. `input_tokens` counts only the uncached remainder.

### Chat streams

`/chat/complete/stream` takes the same body, validation and `X-Dadi-Caller` as `/chat/complete`, which is unchanged. Dwar opens the provider stream before it answers, with the same bounded retries, so every failure to open is the plain route's HTTP error. Once open it answers `200 text/event-stream` (with `X-Request-Id`) and relays, as `event: <name>` / `data: <json>`:

| event | data |
| --- | --- |
| `thinking` | `{ "index", "text" }`: a piece of summarized thinking (nothing beyond what `display: "summarized"` returns) |
| `text` | `{ "index", "text" }`: a piece of text |
| `tool_use` | `{ "index", "id", "name" }`: a tool call starts; its input comes only in `message` |
| `message` | the plain route's response body; the last event of a stream that worked |
| `error` | `{ "error": { "type", "message" }, "status" }`: a failure after the stream opened, with the code and HTTP status the plain route would have used; the last event, no `message` follows, and Dwar does not retry it |

`index` is the block's position in `message.content`. A stream logs one `inference` line, like a plain call, when its `message` is sent. Only Anthropic endpoints stream (`inference/anthropic.py` `AnthropicStream`); an endpoint on any other provider is `501 streaming_unsupported`, never a silent plain call. When the caller disconnects Dwar stops relaying; whether the provider stops generating is best-effort.

### Embed

```json
{ "texts": ["string", "..."] }
```

```json
{
  "embeddings": [[0.0]],
  "dimensions": 1536,
  "usage": { "input_tokens": 0 }
}
```

Empty `texts`, oversized batches, or overlong strings are 422. Nothing is truncated.

### Image describe / create / speech

Describe: `{ "image": { "media_type", "data" }, "prompt"? }` → `{ "description", "usage" }`.

Create: `{ "prompt" }` → `{ "image": { "media_type", "data" }, "usage" }`.

Transcribe: `{ "audio": { "media_type", "data" } }` → `{ "text", "duration_seconds" }`.

Invalid media, empty/base64 failures, or size caps are 422.

Transport failures are retried with bounded backoff, then returned as HTTP errors — never a partial 200.
