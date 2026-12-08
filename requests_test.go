package mockllm_test

import (
	"context"
	"encoding/json"
	"net/http"
	"strings"
	"testing"

	"github.com/anthropics/anthropic-sdk-go"
	anthropicoption "github.com/anthropics/anthropic-sdk-go/option"
	"github.com/kagent-dev/mockllm"
	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/option"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

const traceparent = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"

func startServer(t *testing.T, config mockllm.Config) (*mockllm.Server, string) {
	t.Helper()
	server := mockllm.NewServer(config)
	baseURL, err := server.Start(t.Context())
	require.NoError(t, err)
	t.Cleanup(func() { _ = server.Stop(context.Background()) })
	return server, baseURL
}

func TestRequestInspection(t *testing.T) {
	server, baseURL := startServer(t, mockllm.Config{
		OpenAI:    []mockllm.OpenAIMock{chatMock(t, "weather", chatOneToolResponse)},
		Anthropic: []mockllm.AnthropicMock{anthropicMockFromJSON(t, "weather", anthropicOneToolResponse)},
	})
	openaiClient := newTestOpenAIClient(baseURL)
	anthropicClient := newTestAnthropicClient(baseURL)

	weatherTool := openai.ChatCompletionFunctionTool(openai.FunctionDefinitionParam{
		Name:       "get_weather",
		Parameters: openai.FunctionParameters{"type": "object", "properties": map[string]any{"location": map[string]any{"type": "string"}}},
	})

	t.Run("Given an OpenAI call with parameters and a traceparent, when the requests are listed, assert that they carry the exact headers, parameters and matched mock", func(t *testing.T) {
		server.ResetRequests()
		params := chatRequest("weather")
		params.Temperature = openai.Float(0.2)
		params.MaxCompletionTokens = openai.Int(256)
		params.Tools = []openai.ChatCompletionToolUnionParam{weatherTool}
		_, err := openaiClient.Chat.Completions.New(t.Context(), params, option.WithHeader("traceparent", traceparent))
		require.NoError(t, err)

		requests := server.Requests()
		require.Len(t, requests, 1)
		recorded := requests[0]
		assert.Equal(t, "openai", recorded.Provider)
		assert.Equal(t, http.MethodPost, recorded.Method)
		assert.Equal(t, "/v1/chat/completions", recorded.Path)
		assert.Equal(t, traceparent, recorded.Headers.Get("traceparent"))
		assert.True(t, recorded.Matched)
		assert.Equal(t, "weather", recorded.MatchedMock)

		var body struct {
			Model               string  `json:"model"`
			Temperature         float64 `json:"temperature"`
			MaxCompletionTokens int64   `json:"max_completion_tokens"`
			Tools               []struct {
				Type     string `json:"type"`
				Function struct {
					Name string `json:"name"`
				} `json:"function"`
			} `json:"tools"`
		}
		require.NoError(t, recorded.DecodeBody(&body))
		assert.Equal(t, "gpt-4o-mini", body.Model)
		assert.Equal(t, 0.2, body.Temperature)
		assert.Equal(t, int64(256), body.MaxCompletionTokens)
		require.Len(t, body.Tools, 1)
		assert.Equal(t, "get_weather", body.Tools[0].Function.Name)
	})

	t.Run("Given an Anthropic call, when the requests are listed, assert that it is recorded with its provider, parameters and mock", func(t *testing.T) {
		server.ResetRequests()
		params := anthropicRequest("weather")
		params.Temperature = anthropic.Float(0.7)
		_, err := anthropicClient.Messages.New(t.Context(), params, anthropicoption.WithHeader("traceparent", traceparent))
		require.NoError(t, err)

		requests := server.Requests()
		require.Len(t, requests, 1)
		assert.Equal(t, "anthropic", requests[0].Provider)
		assert.Equal(t, "/v1/messages", requests[0].Path)
		assert.Equal(t, traceparent, requests[0].Headers.Get("traceparent"))
		assert.Equal(t, "weather", requests[0].MatchedMock)
		var body struct {
			MaxTokens   int64   `json:"max_tokens"`
			Temperature float64 `json:"temperature"`
		}
		require.NoError(t, requests[0].DecodeBody(&body))
		assert.Equal(t, int64(1024), body.MaxTokens)
		assert.Equal(t, 0.7, body.Temperature)
	})

	t.Run("Given a request no mock matches, when the requests are listed, assert that it is recorded as unmatched", func(t *testing.T) {
		server.ResetRequests()
		_, err := openaiClient.Chat.Completions.New(t.Context(), chatRequest("nothing matches this"))
		require.Error(t, err)

		requests := server.Requests()
		require.Len(t, requests, 1)
		assert.False(t, requests[0].Matched)
		assert.Empty(t, requests[0].MatchedMock)
	})

	t.Run("Given several requests, when they are listed, assert that they come oldest first", func(t *testing.T) {
		server.ResetRequests()
		_, err := openaiClient.Chat.Completions.New(t.Context(), chatRequest("weather"))
		require.NoError(t, err)
		_, err = anthropicClient.Messages.New(t.Context(), anthropicRequest("weather"))
		require.NoError(t, err)

		requests := server.Requests()
		require.Len(t, requests, 2)
		assert.Equal(t, "openai", requests[0].Provider)
		assert.Equal(t, "anthropic", requests[1].Provider)
	})

	t.Run("Given a body that is not JSON, when it is recorded, assert that the body is kept as a JSON string", func(t *testing.T) {
		server.ResetRequests()
		req, err := http.NewRequestWithContext(t.Context(), http.MethodPost, baseURL+"/v1/chat/completions", strings.NewReader("not json"))
		require.NoError(t, err)
		resp, err := http.DefaultClient.Do(req)
		require.NoError(t, err)
		resp.Body.Close() //nolint:errcheck
		assert.Equal(t, http.StatusBadRequest, resp.StatusCode)

		var body string
		require.NoError(t, server.Requests()[0].DecodeBody(&body))
		assert.Equal(t, "not json", body)
	})

	t.Run("Given recorded requests, when the HTTP endpoint lists and then deletes them, assert that it returns them and resets the list", func(t *testing.T) {
		server.ResetRequests()
		_, err := openaiClient.Chat.Completions.New(t.Context(), chatRequest("weather"), option.WithHeader("traceparent", traceparent))
		require.NoError(t, err)

		resp, err := http.Get(baseURL + "/mockllm/requests")
		require.NoError(t, err)
		var listed []mockllm.RecordedRequest
		require.NoError(t, json.NewDecoder(resp.Body).Decode(&listed))
		resp.Body.Close() //nolint:errcheck
		require.Len(t, listed, 1)
		assert.Equal(t, "weather", listed[0].MatchedMock)
		assert.Equal(t, traceparent, listed[0].Headers.Get("traceparent"))

		req, err := http.NewRequestWithContext(t.Context(), http.MethodDelete, baseURL+"/mockllm/requests", nil)
		require.NoError(t, err)
		resp, err = http.DefaultClient.Do(req)
		require.NoError(t, err)
		resp.Body.Close() //nolint:errcheck
		assert.Equal(t, http.StatusNoContent, resp.StatusCode)
		assert.Empty(t, server.Requests())
	})

	t.Run("Given the request endpoints themselves, when they are called, assert that they are not recorded", func(t *testing.T) {
		server.ResetRequests()
		resp, err := http.Get(baseURL + "/mockllm/requests")
		require.NoError(t, err)
		resp.Body.Close() //nolint:errcheck
		assert.Empty(t, server.Requests())
	})
}
