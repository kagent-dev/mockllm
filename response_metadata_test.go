package mockllm_test

import (
	"bytes"
	"encoding/json"
	"io"
	"regexp"
	"testing"

	"github.com/kagent-dev/mockllm"
	"github.com/openai/openai-go/v3"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// A response without id or model, as a mock that wants per-call ids writes it.
const chatAnonymousResponse = `{
	"object": "chat.completion",
	"choices": [{"index": 0, "message": {"role": "assistant", "content": "Hi"}, "finish_reason": "stop"}]
}`

const chatTierResponse = `{
	"object": "chat.completion", "created": 1700000000, "model": "gpt-4o-mini-2024-07-18",
	"service_tier": "priority", "system_fingerprint": "fp_50cad350e4",
	"choices": [{"index": 0, "message": {"role": "assistant", "content": "Hi"}, "finish_reason": "stop"}],
	"usage": {"prompt_tokens": 2000, "completion_tokens": 300, "total_tokens": 2300,
		"prompt_tokens_details": {"cached_tokens": 1920}, "completion_tokens_details": {"reasoning_tokens": 256}}
}`

const anthropicAnonymousResponse = `{
	"type": "message", "role": "assistant",
	"content": [{"type": "text", "text": "Hi"}], "stop_reason": "end_turn",
	"usage": {"input_tokens": 10, "output_tokens": 2}
}`

const responsesAnonymousResponse = `{
	"object": "response", "status": "completed", "parallel_tool_calls": false, "tools": [],
	"service_tier": "flex",
	"output": [{"id": "msg_1", "type": "message", "status": "completed", "role": "assistant",
		"content": [{"type": "output_text", "text": "Hi", "annotations": []}]}],
	"usage": {"input_tokens": 1500, "input_tokens_details": {"cached_tokens": 1024},
	          "output_tokens": 600, "output_tokens_details": {"reasoning_tokens": 512}, "total_tokens": 2100}
}`

func TestResponseMetadata(t *testing.T) {
	baseURL, cleanup := startTestServer(t, mockllm.Config{
		OpenAI: []mockllm.OpenAIMock{
			chatMock(t, "anonymous", chatAnonymousResponse),
			chatMock(t, "tier", chatTierResponse),
			chatMock(t, "plain", chatNoUsageResponse),
		},
		Anthropic: []mockllm.AnthropicMock{
			anthropicMockFromJSON(t, "anonymous", anthropicAnonymousResponse),
			anthropicMockFromJSON(t, "dated", anthropicTextResponse),
		},
		OpenAIResponse: []mockllm.OpenAIResponseMock{
			responsesMockFromJSON(t, "anonymous", responsesAnonymousResponse),
		},
	})
	defer cleanup()
	openaiClient := newTestOpenAIClient(baseURL)
	anthropicClient := newTestAnthropicClient(baseURL)

	t.Run("Given a chat mock without an id, when it is called twice, assert that each response has its own chatcmpl id", func(t *testing.T) {
		first, err := openaiClient.Chat.Completions.New(t.Context(), chatRequest("anonymous"))
		require.NoError(t, err)
		second, err := openaiClient.Chat.Completions.New(t.Context(), chatRequest("anonymous"))
		require.NoError(t, err)
		assert.Regexp(t, regexp.MustCompile(`^chatcmpl-[0-9A-Za-z]{29}$`), first.ID)
		assert.NotEqual(t, first.ID, second.ID)
		assert.NotZero(t, first.Created)
	})

	t.Run("Given a chat mock without an id, when it is streamed, assert that every chunk shares one fresh id", func(t *testing.T) {
		params := chatRequest("anonymous")
		stream := openaiClient.Chat.Completions.NewStreaming(t.Context(), params)
		ids := map[string]bool{}
		for stream.Next() {
			ids[stream.Current().ID] = true
		}
		require.NoError(t, stream.Err())
		require.Len(t, ids, 1)
		for id := range ids {
			assert.Regexp(t, `^chatcmpl-`, id)
		}
	})

	t.Run("Given a chat mock without a model, when it is called, assert that the response echoes the requested model", func(t *testing.T) {
		completion, err := openaiClient.Chat.Completions.New(t.Context(), chatRequest("anonymous"))
		require.NoError(t, err)
		assert.Equal(t, "gpt-4o-mini", completion.Model)
	})

	t.Run("Given a chat mock with a dated model, service tier and fingerprint, when it is called with and without streaming, assert that all three come back", func(t *testing.T) {
		completion, err := openaiClient.Chat.Completions.New(t.Context(), chatRequest("tier"))
		require.NoError(t, err)
		assert.Equal(t, "gpt-4o-mini-2024-07-18", completion.Model, "gen_ai.response.model differs from gen_ai.request.model")
		assert.Equal(t, openai.ChatCompletionServiceTier("priority"), completion.ServiceTier)
		assert.Equal(t, "fp_50cad350e4", completion.SystemFingerprint) //nolint:staticcheck // deprecated in the SDK, but the API still sends it and clients record it as openai.response.system_fingerprint
		assert.Equal(t, int64(1920), completion.Usage.PromptTokensDetails.CachedTokens)
		assert.Equal(t, int64(256), completion.Usage.CompletionTokensDetails.ReasoningTokens)

		params := chatRequest("tier")
		params.StreamOptions = openai.ChatCompletionStreamOptionsParam{IncludeUsage: openai.Bool(true)}
		streamed := accumulateChatStream(t, openaiClient, params)
		assert.Equal(t, "gpt-4o-mini-2024-07-18", streamed.Model)
		assert.Equal(t, openai.ChatCompletionServiceTier("priority"), streamed.ServiceTier)
		assert.Equal(t, "fp_50cad350e4", streamed.SystemFingerprint) //nolint:staticcheck // deprecated in the SDK, but the API still sends it and clients record it as openai.response.system_fingerprint
		assert.Equal(t, int64(1920), streamed.Usage.PromptTokensDetails.CachedTokens)
		assert.Equal(t, int64(256), streamed.Usage.CompletionTokensDetails.ReasoningTokens)
	})

	t.Run("Given a chat mock without service tier or fingerprint, when it is called, assert that both are null rather than empty strings", func(t *testing.T) {
		request := rawChatStreamRequest("plain", false)
		request["stream"] = false
		resp := postRaw(t, baseURL+"/v1/chat/completions", request, nil)
		var body map[string]any
		require.NoError(t, json.NewDecoder(resp.Body).Decode(&body))
		assert.Contains(t, body, "service_tier")
		assert.Nil(t, body["service_tier"])
		assert.Nil(t, body["system_fingerprint"])
	})

	t.Run("Given an Anthropic mock without an id or model, when it is called twice, assert that each message has its own msg id and the requested model", func(t *testing.T) {
		first, err := anthropicClient.Messages.New(t.Context(), anthropicRequest("anonymous"))
		require.NoError(t, err)
		second, err := anthropicClient.Messages.New(t.Context(), anthropicRequest("anonymous"))
		require.NoError(t, err)
		assert.Regexp(t, `^msg_01[0-9A-Za-z]{22}$`, first.ID)
		assert.NotEqual(t, first.ID, second.ID)
		assert.Equal(t, "claude-sonnet-4-5", string(first.Model))

		streamed := accumulateAnthropicStream(t, anthropicClient, anthropicRequest("anonymous"))
		assert.Regexp(t, `^msg_01`, streamed.ID)
		assert.NotEqual(t, first.ID, streamed.ID)
	})

	t.Run("Given an Anthropic mock without a service tier, when it is called, assert that usage.service_tier is null rather than an empty string", func(t *testing.T) {
		request := rawAnthropicStreamRequest("anonymous")
		request["stream"] = false
		resp := postRaw(t, baseURL+"/v1/messages", request, anthropicHeaders)
		var body map[string]any
		require.NoError(t, json.NewDecoder(resp.Body).Decode(&body))
		usage := body["usage"].(map[string]any)
		assert.Contains(t, usage, "service_tier")
		assert.Nil(t, usage["service_tier"])
	})

	t.Run("Given an Anthropic mock with a dated model, service tier and cache usage, when it is called, assert that they come back by value", func(t *testing.T) {
		message, err := anthropicClient.Messages.New(t.Context(), anthropicRequest("dated"))
		require.NoError(t, err)
		assert.Equal(t, "claude-sonnet-4-5-20250929", string(message.Model))
		assert.Equal(t, "standard", string(message.Usage.ServiceTier))
		assert.Equal(t, int64(25), message.Usage.InputTokens)
		assert.Equal(t, int64(1024), message.Usage.CacheReadInputTokens)
		assert.Equal(t, int64(300), message.Usage.CacheCreationInputTokens)

		streamed := accumulateAnthropicStream(t, anthropicClient, anthropicRequest("dated"))
		assert.Equal(t, "standard", string(streamed.Usage.ServiceTier))
		assert.Equal(t, int64(1024), streamed.Usage.CacheReadInputTokens)
		assert.Equal(t, int64(300), streamed.Usage.CacheCreationInputTokens)
	})

	t.Run("Given a Responses mock without an id or model, when it is called with and without streaming, assert fresh ids, the requested model, the service tier and token details", func(t *testing.T) {
		first, err := openaiClient.Responses.New(t.Context(), responsesRequest("anonymous"))
		require.NoError(t, err)
		second, err := openaiClient.Responses.New(t.Context(), responsesRequest("anonymous"))
		require.NoError(t, err)
		assert.Regexp(t, `^resp_[0-9a-f]{48}$`, first.ID)
		assert.NotEqual(t, first.ID, second.ID)
		assert.Equal(t, "gpt-4.1", string(first.Model))
		assert.Equal(t, "flex", string(first.ServiceTier))
		assert.Equal(t, int64(1024), first.Usage.InputTokensDetails.CachedTokens)
		assert.Equal(t, int64(512), first.Usage.OutputTokensDetails.ReasoningTokens)

		request := map[string]any{"model": "gpt-4.1", "stream": true, "input": "anonymous"}
		resp := postRaw(t, baseURL+"/v1/responses", request, nil)
		raw, err := io.ReadAll(resp.Body)
		require.NoError(t, err)
		frames, err := readSSEFrames(bytes.NewReader(raw))
		require.NoError(t, err)
		var completed struct {
			Response struct {
				ID          string `json:"id"`
				Model       string `json:"model"`
				ServiceTier string `json:"service_tier"`
				Usage       struct {
					InputTokensDetails struct {
						CachedTokens int64 `json:"cached_tokens"`
					} `json:"input_tokens_details"`
					OutputTokensDetails struct {
						ReasoningTokens int64 `json:"reasoning_tokens"`
					} `json:"output_tokens_details"`
				} `json:"usage"`
			} `json:"response"`
		}
		require.Equal(t, "response.completed", frames[len(frames)-2].Event)
		require.NoError(t, json.Unmarshal([]byte(frames[len(frames)-2].Data), &completed))
		assert.Regexp(t, `^resp_`, completed.Response.ID)
		assert.NotEqual(t, first.ID, completed.Response.ID)
		assert.Equal(t, "gpt-4.1", completed.Response.Model)
		assert.Equal(t, "flex", completed.Response.ServiceTier)
		assert.Equal(t, int64(1024), completed.Response.Usage.InputTokensDetails.CachedTokens)
		assert.Equal(t, int64(512), completed.Response.Usage.OutputTokensDetails.ReasoningTokens)
	})
}
