# Mock LLM Server

A simple mock LLM server for end-to-end testing. Provides request/response mocking for OpenAI and Anthropic APIs using their official SDK types.

## Features

- OpenAI Chat Completions API (streaming and non-streaming)
- OpenAI Responses API (streaming and non-streaming)
- OpenAI Embeddings API
- Anthropic Messages API (streaming and non-streaming)
- Exact and contains matching
- Optional header matching (e.g., tenant ID, API key, custom headers)
- Multi-turn matching on tool call ids, tool presence and the Nth call of a conversation
- Streams split the way the real APIs split them, with usage and token details
- Provider-format errors, scripted failures and mid-stream failures
- Recorded requests for comparison with client telemetry
- Optional fixed delays
- Tool/function calls support
- JSON configuration files

## Architecture

- **Server**: HTTP server with Gorilla mux router
- **Providers**: Separate handlers for OpenAI and Anthropic
- **Matching**: Linear search through mocks with exact/contains matching
- **SDK Integration**: Uses official OpenAI and Anthropic SDK types directly

## Key Types

Current implementation uses these core types:

### Configuration

- `Config`: Root configuration containing arrays of OpenAI and Anthropic mocks
- `OpenAIMock`, `OpenAIResponseMock`, and `OpenAIEmbeddingMock` Maps OpenAI requests to responses using official SDK types
- `AnthropicMock`: Maps Anthropic requests to responses using official SDK types
- `MockBehavior`: The `error`, `stream_error` and `delay` fields shared by the chat-like mocks

### Matching

- `MatchType`: Enum for matching strategies (`exact`, `contains`)
- `HeaderMatch`: Defines a header matching rule (name, value, match type)
- `OpenAIRequestMatch` and `OpenAIResponseRequestMatch`: Defines how to match OpenAI requests (match type + message + optional headers)
- `AnthropicRequestMatch`: Defines how to match Anthropic requests (match type + message + optional headers, system substrings, and advertised tool names)
- `ConversationMatch`: The `tool_call_id`, `has_tools` and `call` matchers shared by the chat-like match types
- `CallMatch`: Matches the Nth call of a conversation keyed by a header or a body field

## API Coverage

### OpenAI Chat Completions

- **Endpoint**: `POST /v1/chat/completions`
- **Auth**: `Authorization: Bearer <token>` (presence check only)
- **Request**: `openai.ChatCompletionNewParams`
- **Response**: `openai.ChatCompletion` (streaming: `openai.ChatCompletionChunk`)
- **Matching**: Exact or contains on last message

### OpenAI Responses API

- **Endpoint**: `POST /v1/responses`
- **Auth**: `Authorization: Bearer <token>` (presence check only)
- **Request**: `responses.ResponseNewParams`
- **Response**: `responses.Response`
- **Matching**: Exact or contains on input field
- **Features**: Supports text output and function call outputs

### OpenAI Embeddings API

- **Endpoint**: `POST /v1/embeddings`
- **Auth**: `Authorization: Bearer <token>` (presence check only)
- **Request**: `openai.EmbeddingNewParams`
- **Response**: `openai.CreateEmbeddingResponse`
- **Matching**: Exact or contains on input field

### Anthropic Messages API

- **Endpoint**: `POST /v1/messages`
- **Auth**: `x-api-key` (presence check only)
- **Headers**: `anthropic-version` required
- **Request**: `anthropic.MessageNewParams`
- **Response**: `anthropic.Message`
- **Matching**: Exact or contains on last message, with optional request-level system-text and tool-name constraints

## Configuration

## Running as an Executable

You can run MockLLM directly from this repo:

```bash
go run ./cmd/mockllm --config ./testdata/example_config.json
```

Or build a standalone binary:

```bash
go build -o mockllm ./cmd/mockllm
./mockllm --config ./path/to/mocks.json --listen-addr 127.0.0.1:8080
```

The process prints its base URL to stdout once the server is healthy, then keeps serving until it receives `SIGINT` or `SIGTERM`.

### Config Go Structs

```go
config := mockllm.Config{
    OpenAI: []mockllm.OpenAIMock{
        {
            Name: "simple-response",
            Match: mockllm.OpenAIRequestMatch{
                MatchType: mockllm.MatchTypeExact,
                Message: /* openai.ChatCompletionMessageParamUnion */,
            },
            Response: /* openai.ChatCompletion */,
        },
    },
    OpenAIResponse: []mockllm.OpenAIResponseMock{
        {
            Name: "haiku-response",
            Match: mockllm.OpenAIResponseRequestMatch{
                MatchType: mockllm.MatchTypeContains,
                Input: /* responses.ResponseNewParamsInputUnion */,
            },
            Response: /* responses.Response */,
        },
    },
    OpenAIEmbeddings: []mockllm.OpenAIEmbeddingMock{
        {
            Name: "embedding-response",
            Match: mockllm.OpenAIEmbeddingRequestMatch{
                MatchType: mockllm.MatchTypeExact,
                Input: /* openai.EmbeddingNewParamsInputUnion */,
            },
            Response: /* openai.CreateEmbeddingResponse */,
        },
    },
    Anthropic: []mockllm.AnthropicMock{/* ... */},
}
```

### Config JSON Files

```json
{
  "openai": [
    {
      "name": "initial_request",
      "match": {
        "match_type": "exact",
        "message" : {
          "content": "List all nodes in the cluster",
          "role": "user"
        }
      },
      "response": {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1677652288,
        "model": "gpt-4.1-mini",
        "choices": [
          {
            "index": 0,
            "role": "assistant",
            "message": {
              "content": "",
              "tool_calls": [
                ...
              ]
            },
            "finish_reason": "tool_calls"
          }
        ]
      }
    },
    {
      "name": "k8s_get_resources_response",
      "match": {
        "match_type": "contains",
        "message" : {
          "content": "kagent-control-plane",
          "role": "tool",
          "tool_call_id": "call_1"
        }
      },
      "response": {
        "id": "call_1",
        "object": "chat.completion.tool_message",
        "created": 1677652288,
        "model": "gpt-4.1-mini",
        "choices": [
          ...
        ]
      }
    }
  ],
  "openai_response": [
    /* ... */
  ],
  "openai_embeddings": [
    /* ... */
  ],
  "anthropic": [
    /* ... */
  ]
}
```

### Generating Embeddings

When configuring mocks, you need to specify the embedding vectors for the input strings. You can do so using the OpenAI embeddings API (with your API key) or use a local option like `ollama` (e.g. `ollama run embeddinggemma "Hello world"`). MockLLM works with embeddings of any dimension, so you can use any embedding model you like.

### Header Matching

Mocks can optionally require specific HTTP headers to match. When `headers` is specified, all header rules must match (AND semantics) in addition to the body match. Header matching is optional — mocks without `headers` continue to work identically.

#### Go Header Structs

```go
mock := mockllm.OpenAIMock{
    Name: "tenant-a-response",
    Match: mockllm.OpenAIRequestMatch{
        MatchType: mockllm.MatchTypeContains,
        Message:   /* ... */,
        Headers: []mockllm.HeaderMatch{
            {Name: "X-Tenant-ID", Value: "tenant-a", MatchType: mockllm.MatchTypeExact},
        },
    },
    Response: /* ... */,
}
```

#### JSON Header Objects

```json
{
  "name": "tenant-a-response",
  "match": {
    "match_type": "contains",
    "message": { "role": "user", "content": "Hello" },
    "headers": [
      { "name": "X-Tenant-ID", "value": "tenant-a", "match_type": "exact" },
      { "name": "Authorization", "value": "Bearer", "match_type": "contains" }
    ]
  },
  "response": {}
}
```

- `name`: Header name (case-insensitive, per HTTP spec)
- `value`: Value to match against
- `match_type`: `"exact"` (default if omitted) or `"contains"`

### Anthropic Request Fields

Anthropic mocks can additionally require text in the top-level system prompt and
exact names in the advertised tool list. Every configured value must be present,
and these constraints are combined with the message and header match:

```json
{
  "match_type": "contains",
  "message": {
    "role": "user",
    "content": [{"type": "text", "text": "add 3 and 5"}]
  },
  "system_contains": ["Use the arithmetic skill"],
  "tool_names": ["mcp__calculator__add_numbers"]
}
```

### Multi-turn matching

Agent tests often send the same prompt several times while the conversation
grows. These criteria match without depending on the prompt's wording. They
work for OpenAI Chat Completions, OpenAI Responses and Anthropic, and combine
with every other criterion (all must match). To match on them alone, leave out
`match_type` and `message` (or `input`).

- `tool_call_id`: the request answers this tool call. It matches when one of
  the tool results that end the conversation has this id: a trailing
  `role: "tool"` message (Chat Completions), a `tool_result` block in the last
  message (Anthropic, by `tool_use_id`) or a trailing `function_call_output`
  item (Responses, by `call_id`). With parallel tool calls, any of the trailing
  results can match.
- `has_tools`: `true` matches requests that offer at least one tool, `false`
  requests that offer none.
- `call`: the Nth request of a conversation. `n` counts from 1. The
  conversation is identified by the value of `conversation_header` or of
  `conversation_field` (a dot path into the JSON body, such as
  `metadata.user_id`; array elements by index). With neither, all requests to
  the endpoint form one conversation. A request without the key does not match.

```json
[
  {
    "name": "plan",
    "match": {"has_tools": true, "call": {"n": 1, "conversation_header": "X-Conversation-Id"}},
    "response": {"...": "a tool call with id call_weather"}
  },
  {
    "name": "answer-after-tool",
    "match": {"tool_call_id": "call_weather"},
    "response": {"...": "the final answer"}
  },
  {
    "name": "second-session-turn",
    "match": {"call": {"n": 2, "conversation_field": "metadata.user_id"}},
    "response": {"...": "..."}
  }
]
```

Calls are counted over the requests the server has recorded (see
[Inspecting received requests](#inspecting-received-requests)), so
`ResetRequests` or `DELETE /mockllm/requests` also restarts every count.
Providers created on their own with `NewOpenAIProvider` and friends, outside
a `Server`, have no record, so `call` never matches there.

### Matching Algorithm

Simple linear search through mocks:

1. Parse incoming request into appropriate SDK type
2. Iterate through provider-specific mocks in order
3. For each mock, check if the match criteria are met:
   - **Body**: Exact JSON comparison or string contains check on last message/input
   - **Headers** (optional): All specified header rules must match
4. Return the response from the first matching mock
5. Return a 404 in the provider's error format if no mock matches (see [Errors](#errors))

## Response Types

- **Non-streaming**: JSON responses using SDK types
- **Streaming**: Server-Sent Events (SSE) for Chat Completions, Responses, and Anthropic Messages APIs
- Uses official SDK response types directly

## Streaming

You configure one final response per mock. When a request sets `"stream": true`,
mockllm turns that response into the events the real API would stream, so a
client that accumulates the stream (for example openai-go's
`ChatCompletionAccumulator`) rebuilds the configured response exactly. Every
split is deterministic: the same mock always produces the same bytes.

Text is split on word boundaries: each fragment is one word together with the
whitespace before it. Tool-call arguments are split into fragments of at most 4
characters (runes, never bytes).

### OpenAI Chat Completions

For each choice the stream sends:

1. A first delta with `role: "assistant"`, `content: ""` and `refusal: null`.
   When the message has no text and only tool calls, `content` is `null` and
   this delta also announces the first tool call, as the API does.
2. One delta per word of `content`, then of `refusal`.
3. Per tool call, a delta with `index`, `id`, `type: "function"`,
   `function.name` and `function.arguments: ""`, then deltas that carry only
   `index` and an `arguments` fragment.
4. A chunk with an empty delta and the choice's `finish_reason`.

`service_tier` and `system_fingerprint` are repeated on every chunk when the
response configures them.

Usage follows `stream_options.include_usage`:

- When the request sets `"stream_options": {"include_usage": true}`, every chunk
  carries `"usage": null`, and one extra chunk with `"choices": []` and the
  configured `usage` (including `prompt_tokens_details` and
  `completion_tokens_details`) comes right before `data: [DONE]`.
- Without the option, no chunk has a `usage` field.
- If the configured response has no `usage`, no usage chunk is sent even when
  the request asks for one. mockllm never invents token counts. Non-streaming
  responses still marshal a missing `usage` as zeros, as before.

### Anthropic Messages

The stream sends, in order:

1. `message_start` with the configured message, `content: []`,
   `stop_reason: null` and the configured `usage` with `output_tokens: 0`. This
   is where `input_tokens`, `cache_read_input_tokens`,
   `cache_creation_input_tokens`, `cache_creation` and `service_tier` arrive,
   which is also where the SDKs read them.
2. One `ping`.
3. Per content block, `content_block_start`, its deltas and `content_block_stop`:
   - `text`: one `citations_delta` per configured citation, then one `text_delta` per word.
   - `thinking`: one `thinking_delta` per word, then one `signature_delta`.
   - `tool_use` and `server_tool_use`: the block opens with `"input": {}`, then
     an empty `input_json_delta` (as the API sends) and the compacted input in
     fragments.
   - Any other block type, such as `redacted_thinking`, arrives whole in
     `content_block_start`.
4. `message_delta` with `stop_reason`, `stop_sequence` and the cumulative usage
   (`input_tokens`, both cache counts, `output_tokens`, `server_tool_use`).
5. `message_stop`.

### OpenAI Responses

`response.created` and `response.in_progress` carry the response with
`status: "in_progress"`, no output and `usage: null`. Each output text arrives
as one `response.output_text.delta` per word (an empty text still gets one
empty delta), and each function call's arguments as several
`response.function_call_arguments.delta` fragments. `response.completed`
carries the configured response, including its `usage`.

## Response metadata

Clients that follow the [OpenTelemetry GenAI semantic conventions](https://github.com/open-telemetry/semantic-conventions-genai)
record attributes from the response. mockllm returns what you configure and
fills in only what a real response always has and the mock left out:

- **`id`**: if the configured response has no `id`, every call gets a new one
  (`chatcmpl-…`, `resp_…`, `msg_01…`), so `gen_ai.response.id` differs between
  calls. A configured `id` is returned unchanged. All chunks of one stream share
  one id.
- **`model`**: if the configured response has no `model`, the requested model is
  echoed. To make `gen_ai.response.model` differ from `gen_ai.request.model`,
  configure the dated snapshot the API would answer with, for example a
  request for `gpt-4o-mini` and `"model": "gpt-4o-mini-2024-07-18"` in the
  response.
- **`created`** (Chat Completions) and **`created_at`** (Responses) default to
  the current time. Configure them, together with `id`, when you need
  byte-identical streams.
- **`service_tier`** and **`system_fingerprint`** are returned when configured,
  streamed or not. When they are not configured they are sent as `null` rather
  than an empty string, so a client does not record an empty
  `gen_ai.response.service_tier`. For Anthropic the service tier is
  `usage.service_tier`.

| Attribute | OpenAI Chat Completions | OpenAI Responses | Anthropic Messages |
| --- | --- | --- | --- |
| `gen_ai.response.id` | `id` | `id` | `id` |
| `gen_ai.response.model` | `model` | `model` | `model` |
| `gen_ai.response.finish_reasons` | `choices[].finish_reason` | | `stop_reason` |
| `gen_ai.response.service_tier` | `service_tier` | `service_tier` | `usage.service_tier` |
| `openai.response.system_fingerprint` | `system_fingerprint` | | |
| `gen_ai.usage.input_tokens` | `usage.prompt_tokens` | `usage.input_tokens` | `usage.input_tokens` + both cache counts |
| `gen_ai.usage.output_tokens` | `usage.completion_tokens` | `usage.output_tokens` | `usage.output_tokens` |
| `gen_ai.usage.cache_read.input_tokens` | `usage.prompt_tokens_details.cached_tokens` | `usage.input_tokens_details.cached_tokens` | `usage.cache_read_input_tokens` |
| `gen_ai.usage.cache_write.input_tokens` | `usage.prompt_tokens_details.cache_write_tokens` | | `usage.cache_creation_input_tokens` |
| `gen_ai.usage.reasoning.output_tokens` | `usage.completion_tokens_details.reasoning_tokens` | `usage.output_tokens_details.reasoning_tokens` | |

### Cached and reasoning tokens

Token details pass through unchanged, in streamed responses as well (the
Chat Completions usage chunk, Anthropic's `message_start`, the Responses
`response.completed` event).

OpenAI Chat Completions:

```json
"usage": {
  "prompt_tokens": 2000, "completion_tokens": 300, "total_tokens": 2300,
  "prompt_tokens_details": {"cached_tokens": 1920},
  "completion_tokens_details": {"reasoning_tokens": 256}
}
```

OpenAI Responses:

```json
"usage": {
  "input_tokens": 1500, "input_tokens_details": {"cached_tokens": 1024},
  "output_tokens": 600, "output_tokens_details": {"reasoning_tokens": 512},
  "total_tokens": 2100
}
```

Anthropic, where `input_tokens` excludes cached tokens:

```json
"usage": {
  "input_tokens": 25, "output_tokens": 48,
  "cache_read_input_tokens": 1024, "cache_creation_input_tokens": 300,
  "cache_creation": {"ephemeral_5m_input_tokens": 300, "ephemeral_1h_input_tokens": 0},
  "service_tier": "standard"
}
```

openai-go's `ChatCompletionAccumulator` (v3.64) does not accumulate
`prompt_tokens_details.cache_write_tokens`; mockllm sends it in the usage
chunk, but a client that relies on the accumulator will not see it.

## Errors

Every error mockllm returns uses the provider's JSON error format and the
HTTP status the provider would use, so SDKs decode it into their typed API
error (`*openai.Error`, `*anthropic.Error`, `openai.APIStatusError`, ...).

- OpenAI endpoints answer `{"error": {"message", "type", "param", "code"}}`
  and set an `x-request-id` header on every response.
- The Anthropic endpoint answers
  `{"type": "error", "error": {"type", "message"}, "request_id"}` and sets the
  same id in a `request-id` header on every response.
- Unknown endpoints and wrong methods get a 404 or 405 with
  `{"type": "error", "error": {...}}`, which both SDKs decode.

### No matching mock

A request that no mock matches gets a 404 (OpenAI code `mock_not_found`,
Anthropic `not_found_error`). The message says what was received and which mock
came closest, that is, which one satisfied the most match criteria:

```text
mockllm: no OpenAI Chat Completions mock matched POST /v1/chat/completions (model "gpt-4o-mini",
stream false, 1 messages, last message role "user" and content "Hello world").
Closest mock: "hello-tenant-a", which matched message; did not match headers.
```

### Scripted errors

Set `error` on a mock to return an error instead of `response`. Streaming
requests get the same HTTP error before any event, as with the real APIs.

```json
{
  "name": "rate-limited",
  "match": {"match_type": "contains", "message": {"role": "user", "content": "Hello"}},
  "error": {"kind": "rate_limit", "retry_after": 20}
}
```

`kind` fills in the provider's defaults:

| `kind` | OpenAI | Anthropic |
| --- | --- | --- |
| `rate_limit` | 429, type `requests`, code `rate_limit_exceeded` | 429 `rate_limit_error` |
| `context_length_exceeded` | 400 `invalid_request_error`, code `context_length_exceeded`, param `messages` | 400 `invalid_request_error`, `prompt is too long: 210000 tokens > 200000 maximum` |
| `authentication` | 401 `invalid_request_error`, code `invalid_api_key` | 401 `authentication_error` |
| `server_error` | 500 `server_error` | 500 `api_error` |
| `overloaded` | 503 `service_unavailable_error`, code `server_is_overloaded` | 529 `overloaded_error` |

Other fields override the defaults or describe an error without a kind:

- `status`: HTTP status. Required when `kind` is not set. On Anthropic the
  error type then follows the status (for example 413 gives `request_too_large`).
- `type`, `message`: the error's type and message.
- `code`, `param`: OpenAI only.
- `retry_after`: seconds, sent as the `retry-after` header.
- `headers`: extra response headers, for example `{"x-should-retry": "false"}`.

The SDKs retry 429 and 5xx responses on their own, and every retry gets the
same error. Turn retries off in tests with `option.WithMaxRetries(0)`, or
combine the error with the `call` matcher so that the first call fails and the
retry succeeds:

```json
[
  {"name": "throttled", "match": {"call": {"n": 1}}, "error": {"kind": "rate_limit", "headers": {"retry-after-ms": "10"}}},
  {"name": "recovered", "match": {"call": {"n": 2}}, "response": {"...": "..."}}
]
```

### Failing streams

`stream_error` lets a streamed response start normally and fail part way.
`after_chunks` is the number of SSE events sent before the failure; the stream
always fails before its final event, so it never looks complete.

```json
{
  "name": "drops-mid-stream",
  "match": {"match_type": "contains", "message": {"role": "user", "content": "Hello"}},
  "response": {"...": "..."},
  "stream_error": {"after_chunks": 3, "error": {"kind": "overloaded"}}
}
```

- OpenAI Chat Completions cuts the connection: no `data: [DONE]`, and the
  client sees an unexpected EOF. `error` is ignored.
- Anthropic sends `event: error` with
  `{"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}`
  (or the configured `error`) and ends the stream.
- The Responses API sends an `error` event with the configured `code` and
  `message` (default `server_error`) instead of `response.completed`.

Non-streaming requests to a mock with `stream_error` get the normal response.

## Usage

```go
config := mockllm.Config{/* mocks */}
server := mockllm.NewServer(config)
baseURL, err := server.Start(context.Background())
defer server.Stop(context.Background())

// Use baseURL for API calls in tests
client := openai.NewClient(
    option.WithBaseURL(baseURL+"/v1/"),
    option.WithAPIKey("test-key"),
)
```

## Delays

By default mockllm answers immediately. A mock can add fixed latency so that
`gen_ai.client.inference.duration` and time-to-first-chunk measurements see
stable values:

```json
{
  "name": "slow-stream",
  "match": {"match_type": "contains", "message": {"role": "user", "content": "Hello"}},
  "response": {"...": "..."},
  "delay": {"first_byte_ms": 150, "between_chunks_ms": 20}
}
```

- `first_byte_ms`: waited before anything is written, headers included. It
  also applies to scripted errors.
- `between_chunks_ms`: waited between two SSE events of a stream. Non-streaming
  responses ignore it.

Both default to 0. A client that cancels during a delay ends the request.

A stream then takes `first_byte_ms + (events - 1) × between_chunks_ms`. The
semantic conventions measure time to first chunk up to the first event that
carries output (text, reasoning, tool-call names or arguments), not up to the
first byte. With these delays that is `first_byte_ms + k × between_chunks_ms`,
where k is the number of events before it:

| Stream | First event with output | k |
| --- | --- | --- |
| Chat Completions, text | first content delta, after the role chunk | 1 |
| Chat Completions, tool calls only | first chunk, which names the first tool | 0 |
| Anthropic, text or thinking first | first `text_delta` / `thinking_delta`, after `message_start`, `ping` and `content_block_start` | 3 |
| Anthropic, `tool_use` first | `content_block_start` naming the tool | 2 |
| Responses, text | first `response.output_text.delta`, after `response.created`, `response.in_progress`, `response.output_item.added` and `response.content_part.added` | 4 |
| Responses, function call first | `response.output_item.added` naming the function | 2 |

## Inspecting received requests

The server records every request it receives on a provider endpoint, in
order: the provider (`openai` or `anthropic`), method, path, headers, raw body,
and whether a mock matched and which one. A test can compare them with the
spans its client recorded, for example request parameters such as
`temperature`, `max_tokens` or tool definitions, and the `traceparent` header.

From Go:

```go
server := mockllm.NewServer(config)
baseURL, _ := server.Start(ctx)

// ... exercise the client ...

for _, req := range server.Requests() {
    fmt.Println(req.Provider, req.Path, req.MatchedMock, req.Headers.Get("traceparent"))
    var body struct {
        Temperature float64 `json:"temperature"`
    }
    _ = req.DecodeBody(&body)
}
server.ResetRequests()
```

Over HTTP, which also works for the `mockllm` binary:

```bash
curl -s http://127.0.0.1:8080/mockllm/requests     # list, oldest first
curl -s -X DELETE http://127.0.0.1:8080/mockllm/requests   # reset
```

Each entry looks like this:

```json
{
  "provider": "openai",
  "method": "POST",
  "path": "/v1/chat/completions",
  "headers": {"Traceparent": ["00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"]},
  "body": {"model": "gpt-4o-mini", "temperature": 0.2, "messages": []},
  "matched": true,
  "matched_mock": "weather",
  "received_at": "2026-12-08T10:00:00Z"
}
```

A body that is not valid JSON is recorded as a JSON string. Requests to
`/health` and `/mockllm/requests` are not recorded.

## Project Structure

- `server.go` — HTTP server, routing, lifecycle
- `types.go` — Configuration types
- `headers.go` — Shared header matching logic
- `openai.go` — OpenAI handler (Chat Completions)
- `openai_response.go` — OpenAI handler (Responses API)
- `openai_embeddings.go` — OpenAI handler (Embeddings API)
- `anthropic.go` — Anthropic handler
- `openai_stream.go`, `anthropic_stream.go` — Translate a configured response into the provider's stream events
- `sse.go` — SSE writing, deterministic text and argument splitting, mid-stream failures
- `matching.go`, `match_options.go` — Match evaluation, closest-mock reporting, multi-turn matchers
- `errors.go` — Provider error formats, scripted error kinds, request ids
- `response_metadata.go` — Per-response ids, model echo and optional fields
- `requests.go` — Received-request log and its HTTP endpoint
- `delay.go` — Fixed delays
- `*_test.go` — Behavior tests through the official SDKs
- `testdata/` — Test fixtures

## Dependencies

- `github.com/openai/openai-go/v3`
- `github.com/anthropics/anthropic-sdk-go`
- `github.com/gorilla/mux`

## Limitations

- Matching is exact/contains on the last message or input, plus headers, tool call ids, tool presence and call position
- **Does not mock hosted tools (e.g. OpenAI file search, code execution) calls, reasoning, and MCP calls**
- Conversations are tracked only by counting calls; mockllm keeps no other conversation state
