# Mock LLM Server

A simple mock LLM server for end-to-end testing. Provides request/response mocking for OpenAI and Anthropic APIs using their official SDK types.

## Features

- OpenAI Chat Completions API (streaming and non-streaming)
- OpenAI Responses API (streaming and non-streaming)
- OpenAI Embeddings API
- Anthropic Messages API (streaming and non-streaming)
- Exact and contains matching
- Optional header matching (e.g., tenant ID, API key, custom headers)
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

### Matching

- `MatchType`: Enum for matching strategies (`exact`, `contains`)
- `HeaderMatch`: Defines a header matching rule (name, value, match type)
- `OpenAIRequestMatch` and `OpenAIResponseRequestMatch`: Defines how to match OpenAI requests (match type + message + optional headers)
- `AnthropicRequestMatch`: Defines how to match Anthropic requests (match type + message + optional headers, system substrings, and advertised tool names)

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

### Matching Algorithm

Simple linear search through mocks:

1. Parse incoming request into appropriate SDK type
2. Iterate through provider-specific mocks in order
3. For each mock, check if the match criteria are met:
   - **Body**: Exact JSON comparison or string contains check on last message/input
   - **Headers** (optional): All specified header rules must match
4. Return the response from the first matching mock
5. Return 404 if no match found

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

## Project Structure

- `server.go` — HTTP server, routing, lifecycle
- `types.go` — Configuration types
- `headers.go` — Shared header matching logic
- `openai.go` — OpenAI handler (Chat Completions)
- `openai_response.go` — OpenAI handler (Responses API)
- `openai_embeddings.go` — OpenAI handler (Embeddings API)
- `anthropic.go` — Anthropic handler
- `server_test.go` — Integration tests
- `testdata/` — Test fixtures

## Dependencies

- `github.com/openai/openai-go/v3`
- `github.com/anthropics/anthropic-sdk-go`
- `github.com/gorilla/mux`

## Limitations

- Simple matching only (exact/contains on last message/input and optional headers)
- **Does not mock hosted tools (e.g. OpenAI file search, code execution) calls, reasoning, and MCP calls**
- No stateful conversation tracking
- No latency simulation
- No error injection
