package mockllm_test

import (
	"encoding/json"
	"io"
	"net/http"
	"testing"

	"github.com/anthropics/anthropic-sdk-go"
	"github.com/kagent-dev/mockllm"
	"github.com/openai/openai-go/v3"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func chatErrorMock(t *testing.T, prompt, errorJSON string) mockllm.OpenAIMock {
	t.Helper()
	var mock mockllm.OpenAIMock
	mockJSON := `{"name": "` + prompt + `", "match": {"match_type": "contains", "message": {"role": "user", "content": "` + prompt + `"}}, "error": ` + errorJSON + `}`
	require.NoError(t, json.Unmarshal([]byte(mockJSON), &mock))
	return mock
}

func anthropicErrorMock(t *testing.T, prompt, errorJSON string) mockllm.AnthropicMock {
	t.Helper()
	var mock mockllm.AnthropicMock
	mockJSON := `{"name": "` + prompt + `", "match": {"match_type": "contains", "message": {"role": "user", "content": [{"type": "text", "text": "` + prompt + `"}]}}, "error": ` + errorJSON + `}`
	require.NoError(t, json.Unmarshal([]byte(mockJSON), &mock))
	return mock
}

type anthropicErrorBody struct {
	Type  string `json:"type"`
	Error struct {
		Type    string `json:"type"`
		Message string `json:"message"`
	} `json:"error"`
	RequestID string `json:"request_id"`
}

func TestOpenAIScriptedErrors(t *testing.T) {
	cases := []struct {
		name, prompt, errorJSON       string
		status                        int
		errType, code, param, message string
	}{
		{"Given a rate_limit mock, when the SDK calls it, assert that it returns a typed 429 rate_limit_exceeded error", "rate limit", `{"kind": "rate_limit", "retry_after": 20}`,
			429, "requests", "rate_limit_exceeded", "", "Rate limit reached for requests per min (RPM). Please try again later."},
		{"Given a context_length_exceeded mock, when the SDK calls it, assert that it returns a typed 400 error on messages", "too long", `{"kind": "context_length_exceeded"}`,
			400, "invalid_request_error", "context_length_exceeded", "messages", "This model's maximum context length is 128000 tokens. However, your messages resulted in 130000 tokens. Please reduce the length of the messages."},
		{"Given an authentication mock, when the SDK calls it, assert that it returns a typed 401 invalid_api_key error", "bad key", `{"kind": "authentication"}`,
			401, "invalid_request_error", "invalid_api_key", "", "Incorrect API key provided. You can find your API key at https://platform.openai.com/account/api-keys."},
		{"Given a server_error mock, when the SDK calls it, assert that it returns a typed 500 server_error", "server error", `{"kind": "server_error"}`,
			500, "server_error", "", "", "The server had an error while processing your request. Sorry about that!"},
		{"Given an overloaded mock, when the SDK calls it, assert that it returns a typed 503 server_is_overloaded error", "overloaded", `{"kind": "overloaded"}`,
			503, "service_unavailable_error", "server_is_overloaded", "", "The server is overloaded or not ready yet."},
		{"Given a mock that overrides a kind, when the SDK calls it, assert that the overrides replace the defaults", "custom", `{"kind": "rate_limit", "type": "tokens", "message": "Rate limit reached for tokens per min (TPM)."}`,
			429, "tokens", "rate_limit_exceeded", "", "Rate limit reached for tokens per min (TPM)."},
		{"Given a mock with only a status, when the SDK calls it, assert that it returns that status as an invalid_request_error", "status only", `{"status": 409, "message": "conflict"}`,
			409, "invalid_request_error", "", "", "conflict"},
	}

	var mocks []mockllm.OpenAIMock
	for _, tc := range cases {
		mocks = append(mocks, chatErrorMock(t, tc.prompt, tc.errorJSON))
	}
	baseURL, cleanup := startTestServer(t, mockllm.Config{OpenAI: mocks})
	defer cleanup()
	client := newTestOpenAIClient(baseURL)

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := client.Chat.Completions.New(t.Context(), chatRequest(tc.prompt))
			var apiErr *openai.Error
			require.ErrorAs(t, err, &apiErr)
			assert.Equal(t, tc.status, apiErr.StatusCode)
			assert.Equal(t, tc.errType, apiErr.Type)
			assert.Equal(t, tc.code, apiErr.Code)
			assert.Equal(t, tc.param, apiErr.Param)
			assert.Equal(t, tc.message, apiErr.Message)
			assert.NotEmpty(t, apiErr.Response.Header.Get("x-request-id"))
		})
	}

	t.Run("Given a rate_limit mock with retry_after, when it is called, assert that the response carries the retry-after header", func(t *testing.T) {
		resp := postRaw(t, baseURL+"/v1/chat/completions", rawChatStreamRequest("rate limit", false), nil)
		assert.Equal(t, http.StatusTooManyRequests, resp.StatusCode)
		assert.Equal(t, "20", resp.Header.Get("retry-after"))
	})

	t.Run("Given an error mock, when a streaming request hits it, assert that the error comes back as an HTTP error before any event", func(t *testing.T) {
		stream := client.Chat.Completions.NewStreaming(t.Context(), chatRequest("overloaded"))
		assert.False(t, stream.Next())
		var apiErr *openai.Error
		require.ErrorAs(t, stream.Err(), &apiErr)
		assert.Equal(t, http.StatusServiceUnavailable, apiErr.StatusCode)
	})
}

func TestAnthropicScriptedErrors(t *testing.T) {
	cases := []struct {
		name, prompt, errorJSON string
		status                  int
		errType, message        string
	}{
		{"Given a rate_limit mock, when the SDK calls it, assert that it returns a typed 429 rate_limit_error", "rate limit", `{"kind": "rate_limit", "retry_after": 7}`,
			429, "rate_limit_error", "This request would exceed the rate limit for your organization. Please try again later."},
		{"Given a context_length_exceeded mock, when the SDK calls it, assert that it returns a typed 400 prompt is too long error", "too long", `{"kind": "context_length_exceeded"}`,
			400, "invalid_request_error", "prompt is too long: 210000 tokens > 200000 maximum"},
		{"Given an authentication mock, when the SDK calls it, assert that it returns a typed 401 authentication_error", "bad key", `{"kind": "authentication"}`,
			401, "authentication_error", "invalid x-api-key"},
		{"Given a server_error mock, when the SDK calls it, assert that it returns a typed 500 api_error", "server error", `{"kind": "server_error"}`,
			500, "api_error", "Internal server error"},
		{"Given an overloaded mock, when the SDK calls it, assert that it returns a typed 529 overloaded_error", "overloaded", `{"kind": "overloaded"}`,
			529, "overloaded_error", "Overloaded"},
		{"Given a mock with only a status, when the SDK calls it, assert that the type follows the status", "status only", `{"status": 413, "message": "too big"}`,
			413, "request_too_large", "too big"},
	}

	var mocks []mockllm.AnthropicMock
	for _, tc := range cases {
		mocks = append(mocks, anthropicErrorMock(t, tc.prompt, tc.errorJSON))
	}
	baseURL, cleanup := startTestServer(t, mockllm.Config{Anthropic: mocks})
	defer cleanup()
	client := newTestAnthropicClient(baseURL)

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := client.Messages.New(t.Context(), anthropicRequest(tc.prompt))
			var apiErr *anthropic.Error
			require.ErrorAs(t, err, &apiErr)
			assert.Equal(t, tc.status, apiErr.StatusCode)

			var body anthropicErrorBody
			require.NoError(t, json.Unmarshal([]byte(apiErr.RawJSON()), &body))
			assert.Equal(t, "error", body.Type)
			assert.Equal(t, tc.errType, body.Error.Type)
			assert.Equal(t, tc.message, body.Error.Message)
			assert.NotEmpty(t, apiErr.RequestID)
			assert.Equal(t, apiErr.RequestID, body.RequestID)
		})
	}

	t.Run("Given a rate_limit mock with retry_after, when it is called, assert that the response carries the retry-after header", func(t *testing.T) {
		resp := postRaw(t, baseURL+"/v1/messages", rawAnthropicStreamRequest("rate limit"), anthropicHeaders)
		assert.Equal(t, http.StatusTooManyRequests, resp.StatusCode)
		assert.Equal(t, "7", resp.Header.Get("retry-after"))
	})

	t.Run("Given no x-api-key, when a request arrives, assert that it gets an Anthropic authentication_error", func(t *testing.T) {
		resp := postRaw(t, baseURL+"/v1/messages", rawAnthropicStreamRequest("rate limit"), map[string]string{"anthropic-version": "2023-06-01"})
		assert.Equal(t, http.StatusUnauthorized, resp.StatusCode)
		var body anthropicErrorBody
		require.NoError(t, json.NewDecoder(resp.Body).Decode(&body))
		assert.Equal(t, "authentication_error", body.Error.Type)
	})
}

func TestNoMatchingMockErrors(t *testing.T) {
	helloMock := chatMock(t, "Hello", chatTextResponse)
	helloMock.Name = "hello-tenant-a"
	helloMock.Match.Headers = []mockllm.HeaderMatch{{Name: "X-Tenant", Value: "a"}}
	otherMock := chatMock(t, "Goodbye", chatTextResponse)

	anthropicHello := anthropicMockFromJSON(t, "Hello", anthropicTextResponse)
	anthropicHello.Name = "hello-with-tools"
	anthropicHello.Match.ToolNames = []string{"get_weather"}

	baseURL, cleanup := startTestServer(t, mockllm.Config{
		OpenAI:    []mockllm.OpenAIMock{otherMock, helloMock},
		Anthropic: []mockllm.AnthropicMock{anthropicHello},
	})
	defer cleanup()
	openaiClient := newTestOpenAIClient(baseURL)
	anthropicClient := newTestAnthropicClient(baseURL)

	t.Run("Given a mock that matches everything but a header, when the OpenAI SDK sends the request, assert that the typed 404 names the request and the closest mock", func(t *testing.T) {
		_, err := openaiClient.Chat.Completions.New(t.Context(), chatRequest("Hello world"))
		var apiErr *openai.Error
		require.ErrorAs(t, err, &apiErr)
		assert.Equal(t, http.StatusNotFound, apiErr.StatusCode)
		assert.Equal(t, "mock_not_found", apiErr.Code)
		assert.Equal(t,
			`mockllm: no OpenAI Chat Completions mock matched POST /v1/chat/completions (model "gpt-4o-mini", stream false, 1 messages, last message role "user" and content "Hello world"). `+
				`Closest mock: "hello-tenant-a", which matched message; did not match headers.`,
			apiErr.Message)
	})

	t.Run("Given no mock that satisfies any criterion, when the OpenAI SDK sends the request, assert that the error says so", func(t *testing.T) {
		_, err := openaiClient.Chat.Completions.New(t.Context(), chatRequest("Something else"))
		var apiErr *openai.Error
		require.ErrorAs(t, err, &apiErr)
		assert.Contains(t, apiErr.Message, `content "Something else"`)
		assert.Contains(t, apiErr.Message, "None of the 2 configured mocks satisfied any of its criteria.")
	})

	t.Run("Given a mock that matches everything but the tools, when the Anthropic SDK sends the request, assert that the typed 404 names the closest mock", func(t *testing.T) {
		_, err := anthropicClient.Messages.New(t.Context(), anthropicRequest("Hello"))
		var apiErr *anthropic.Error
		require.ErrorAs(t, err, &apiErr)
		assert.Equal(t, http.StatusNotFound, apiErr.StatusCode)
		var body anthropicErrorBody
		require.NoError(t, json.Unmarshal([]byte(apiErr.RawJSON()), &body))
		assert.Equal(t, "not_found_error", body.Error.Type)
		assert.Contains(t, body.Error.Message, `last message role "user" and text "Hello"`)
		assert.Contains(t, body.Error.Message, `Closest mock: "hello-with-tools", which matched message; did not match tool_names.`)
	})

	t.Run("Given an unknown endpoint, when the OpenAI SDK calls it, assert that it decodes a typed 404 instead of failing to unmarshal", func(t *testing.T) {
		client := newTestOpenAIClient(baseURL + "/wrong-prefix")
		_, err := client.Chat.Completions.New(t.Context(), chatRequest("Hello"))
		var apiErr *openai.Error
		require.ErrorAs(t, err, &apiErr)
		assert.Equal(t, http.StatusNotFound, apiErr.StatusCode)
		assert.Contains(t, apiErr.Message, "unknown endpoint POST /wrong-prefix/v1/chat/completions")
	})

	t.Run("Given a wrong method, when a client calls a known endpoint, assert that it gets a JSON 405", func(t *testing.T) {
		resp, err := http.Get(baseURL + "/v1/chat/completions")
		require.NoError(t, err)
		defer resp.Body.Close() //nolint:errcheck
		assert.Equal(t, http.StatusMethodNotAllowed, resp.StatusCode)
		var body map[string]any
		require.NoError(t, json.NewDecoder(resp.Body).Decode(&body))
		assert.Contains(t, body["error"].(map[string]any)["message"], "method GET is not allowed")
	})
}

func TestStreamFailures(t *testing.T) {
	chatFailing := chatMock(t, "fail chat", chatTextResponse)
	chatFailing.StreamError = &mockllm.StreamError{AfterChunks: 3}
	chatLate := chatMock(t, "fail late", chatTextResponse)
	chatLate.StreamError = &mockllm.StreamError{AfterChunks: 1000}

	anthropicFailing := anthropicMockFromJSON(t, "fail anthropic", anthropicTextResponse)
	anthropicFailing.StreamError = &mockllm.StreamError{AfterChunks: 4}

	responsesFailing := responsesMockFromJSON(t, "fail responses", responsesTextAndToolResponse)
	responsesFailing.StreamError = &mockllm.StreamError{AfterChunks: 5, Error: &mockllm.MockError{Kind: mockllm.ErrorKindRateLimit}}

	baseURL, cleanup := startTestServer(t, mockllm.Config{
		OpenAI:         []mockllm.OpenAIMock{chatFailing, chatLate},
		Anthropic:      []mockllm.AnthropicMock{anthropicFailing},
		OpenAIResponse: []mockllm.OpenAIResponseMock{responsesFailing},
	})
	defer cleanup()

	t.Run("Given an OpenAI stream that fails after 3 chunks, when the SDK reads it, assert that it gets 3 chunks and then a stream error", func(t *testing.T) {
		client := newTestOpenAIClient(baseURL)
		stream := client.Chat.Completions.NewStreaming(t.Context(), chatRequest("fail chat"))
		received := 0
		for stream.Next() {
			received++
		}
		assert.Equal(t, 3, received)
		require.Error(t, stream.Err())
	})

	t.Run("Given an OpenAI stream that fails after more chunks than it has, when it is read, assert that it is cut before data: [DONE]", func(t *testing.T) {
		resp := postRaw(t, baseURL+"/v1/chat/completions", rawChatStreamRequest("fail late", true), nil)
		frames, err := readSSEFrames(resp.Body)
		require.ErrorIs(t, err, io.ErrUnexpectedEOF, "the connection is cut, not closed cleanly")
		require.NotEmpty(t, frames)
		assert.NotEqual(t, "[DONE]", frames[len(frames)-1].Data)
		var usageChunk map[string]any
		require.NoError(t, json.Unmarshal([]byte(frames[len(frames)-1].Data), &usageChunk))
		assert.Equal(t, []any{}, usageChunk["choices"], "every chunk up to the usage chunk was sent")
	})

	t.Run("Given an Anthropic stream that fails after 4 events, when the SDK reads it, assert that it reports the overloaded_error event", func(t *testing.T) {
		resp := postRaw(t, baseURL+"/v1/messages", rawAnthropicStreamRequest("fail anthropic"), anthropicHeaders)
		frames := readSSE(t, resp.Body)
		require.Len(t, frames, 5)
		assert.Equal(t, "error", frames[4].Event)
		assert.JSONEq(t, `{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}`, frames[4].Data)

		client := newTestAnthropicClient(baseURL)
		stream := client.Messages.NewStreaming(t.Context(), anthropicRequest("fail anthropic"))
		for stream.Next() {
		}
		require.Error(t, stream.Err())
		assert.Contains(t, stream.Err().Error(), "overloaded_error")
	})

	t.Run("Given a Responses stream that fails after 5 events, when it is read, assert that an error event replaces the rest of the stream", func(t *testing.T) {
		request := map[string]any{"model": "gpt-4.1", "stream": true, "input": "fail responses"}
		resp := postRaw(t, baseURL+"/v1/responses", request, nil)
		frames := readSSE(t, resp.Body)
		require.Len(t, frames, 6)
		assert.Equal(t, "error", frames[5].Event)
		assert.JSONEq(t, `{"type":"error","sequence_number":5,"code":"rate_limit_exceeded","message":"Rate limit reached for requests per min (RPM). Please try again later.","param":null}`, frames[5].Data)
		for _, frame := range frames {
			assert.NotEqual(t, "response.completed", frame.Event)
		}
	})
}
