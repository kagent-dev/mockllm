package mockllm_test

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/anthropics/anthropic-sdk-go"
	anthropicoption "github.com/anthropics/anthropic-sdk-go/option"
	"github.com/kagent-dev/mockllm"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

const anthropicUsage = `{
	"input_tokens": 25, "output_tokens": 48,
	"cache_read_input_tokens": 1024, "cache_creation_input_tokens": 300,
	"cache_creation": {"ephemeral_5m_input_tokens": 300, "ephemeral_1h_input_tokens": 0},
	"service_tier": "standard"
}`

const anthropicTextResponse = `{
	"id": "msg_01text", "type": "message", "role": "assistant", "model": "claude-sonnet-4-5-20250929",
	"content": [{"type": "text", "text": "The weather in Paris is mild today, around 18 degrees."}],
	"stop_reason": "end_turn", "stop_sequence": null, "usage": ` + anthropicUsage + `
}`

const anthropicOneToolResponse = `{
	"id": "msg_01tool", "type": "message", "role": "assistant", "model": "claude-sonnet-4-5-20250929",
	"content": [
		{"type": "text", "text": "Let me check that."},
		{"type": "tool_use", "id": "toolu_01weather", "name": "get_weather", "input": {"location": "San Francisco, CA", "unit": "celsius"}}
	],
	"stop_reason": "tool_use", "stop_sequence": null, "usage": ` + anthropicUsage + `
}`

const anthropicTwoToolsResponse = `{
	"id": "msg_01tools", "type": "message", "role": "assistant", "model": "claude-sonnet-4-5-20250929",
	"content": [
		{"type": "tool_use", "id": "toolu_01paris", "name": "get_weather", "input": {"location": "Paris"}},
		{"type": "tool_use", "id": "toolu_01tokyo", "name": "get_time", "input": {"timezone": "Asia/Tokyo"}}
	],
	"stop_reason": "tool_use", "stop_sequence": null, "usage": ` + anthropicUsage + `
}`

const anthropicThinkingResponse = `{
	"id": "msg_01think", "type": "message", "role": "assistant", "model": "claude-sonnet-4-5-20250929",
	"content": [
		{"type": "thinking", "thinking": "The user wants a short greeting.", "signature": "EqQBCgIYAhIM1gbcDa9GJwZA2b3hGgxBdjrkzLoky3dl1pkiMOYds"},
		{"type": "redacted_thinking", "data": "EmwKAhgBEgy3va3pzix/LafPsn4aDFIT2Xlxh0L5L8rLVyIw"},
		{"type": "text", "text": "Hi there!"}
	],
	"stop_reason": "end_turn", "stop_sequence": null, "usage": ` + anthropicUsage + `
}`

func anthropicMockFromJSON(t *testing.T, prompt, responseJSON string) mockllm.AnthropicMock {
	t.Helper()
	var mock mockllm.AnthropicMock
	mockJSON := `{"name": "` + prompt + `", "match": {"match_type": "contains", "message": {"role": "user", "content": [{"type": "text", "text": "` + prompt + `"}]}}, "response": ` + responseJSON + `}`
	require.NoError(t, json.Unmarshal([]byte(mockJSON), &mock))
	return mock
}

func anthropicRequest(prompt string) anthropic.MessageNewParams {
	return anthropic.MessageNewParams{
		Model:     "claude-sonnet-4-5",
		MaxTokens: 1024,
		Messages:  []anthropic.MessageParam{anthropic.NewUserMessage(anthropic.NewTextBlock(prompt))},
	}
}

func newTestAnthropicClient(baseURL string) anthropic.Client {
	return anthropic.NewClient(
		anthropicoption.WithBaseURL(baseURL),
		anthropicoption.WithAPIKey("test-key"),
		anthropicoption.WithMaxRetries(0),
	)
}

func accumulateAnthropicStream(t *testing.T, client anthropic.Client, params anthropic.MessageNewParams) anthropic.Message {
	t.Helper()
	stream := client.Messages.NewStreaming(t.Context(), params)
	defer stream.Close() //nolint:errcheck
	var message anthropic.Message
	for stream.Next() {
		require.NoError(t, message.Accumulate(stream.Current()))
	}
	require.NoError(t, stream.Err())
	return message
}

func marshalJSON(t *testing.T, v any) string {
	t.Helper()
	data, err := json.Marshal(v)
	require.NoError(t, err)
	return string(data)
}

func rawAnthropicStreamRequest(prompt string) map[string]any {
	return map[string]any{
		"model": "claude-sonnet-4-5", "max_tokens": 1024, "stream": true,
		"messages": []any{map[string]any{"role": "user", "content": []any{map[string]any{"type": "text", "text": prompt}}}},
	}
}

var anthropicHeaders = map[string]string{"x-api-key": "test-key", "anthropic-version": "2023-06-01"}

func decodeAnthropicEvents(t *testing.T, frames []sseFrame) []map[string]any {
	t.Helper()
	events := make([]map[string]any, len(frames))
	for i, frame := range frames {
		require.NoError(t, json.Unmarshal([]byte(frame.Data), &events[i]))
		assert.Equal(t, frame.Event, events[i]["type"], "the SSE event name matches the payload type")
	}
	return events
}

func TestAnthropicStreaming(t *testing.T) {
	config := mockllm.Config{Anthropic: []mockllm.AnthropicMock{
		anthropicMockFromJSON(t, "text only", anthropicTextResponse),
		anthropicMockFromJSON(t, "one tool", anthropicOneToolResponse),
		anthropicMockFromJSON(t, "two tools", anthropicTwoToolsResponse),
		anthropicMockFromJSON(t, "thinking", anthropicThinkingResponse),
	}}
	baseURL, cleanup := startTestServer(t, config)
	defer cleanup()
	client := newTestAnthropicClient(baseURL)

	roundTrips := []struct {
		name, prompt, response string
	}{
		{"Given a text response, when it is streamed, assert that Message.Accumulate rebuilds the configured message", "text only", anthropicTextResponse},
		{"Given text and one tool call, when they are streamed, assert that Message.Accumulate rebuilds the configured message", "one tool", anthropicOneToolResponse},
		{"Given two parallel tool calls, when they are streamed, assert that Message.Accumulate rebuilds the configured message", "two tools", anthropicTwoToolsResponse},
		{"Given thinking, redacted thinking and text, when they are streamed, assert that Message.Accumulate rebuilds the configured message", "thinking", anthropicThinkingResponse},
	}
	for _, tc := range roundTrips {
		t.Run(tc.name, func(t *testing.T) {
			var configured anthropic.Message
			require.NoError(t, json.Unmarshal([]byte(tc.response), &configured))

			streamed := accumulateAnthropicStream(t, client, anthropicRequest(tc.prompt))
			assert.JSONEq(t, marshalJSON(t, configured), marshalJSON(t, streamed))

			unstreamed, err := client.Messages.New(t.Context(), anthropicRequest(tc.prompt))
			require.NoError(t, err)
			assert.JSONEq(t, marshalJSON(t, configured), marshalJSON(t, unstreamed))
		})
	}

	t.Run("Given configured cache usage, when the stream starts, assert that message_start carries input and cache usage and no output tokens", func(t *testing.T) {
		resp := postRaw(t, baseURL+"/v1/messages", rawAnthropicStreamRequest("text only"), anthropicHeaders)
		events := decodeAnthropicEvents(t, readSSE(t, resp.Body))

		require.Equal(t, "message_start", events[0]["type"])
		message := events[0]["message"].(map[string]any)
		assert.Equal(t, []any{}, message["content"])
		assert.Nil(t, message["stop_reason"])
		usage := message["usage"].(map[string]any)
		assert.Equal(t, float64(25), usage["input_tokens"])
		assert.Equal(t, float64(1024), usage["cache_read_input_tokens"])
		assert.Equal(t, float64(300), usage["cache_creation_input_tokens"])
		assert.Equal(t, "standard", usage["service_tier"])
		assert.Equal(t, float64(0), usage["output_tokens"])
		assert.Equal(t, "ping", events[1]["type"])
	})

	t.Run("Given a text response, when it is streamed, assert that the text arrives in several text deltas", func(t *testing.T) {
		resp := postRaw(t, baseURL+"/v1/messages", rawAnthropicStreamRequest("text only"), anthropicHeaders)
		events := decodeAnthropicEvents(t, readSSE(t, resp.Body))

		var fragments []string
		for _, event := range events {
			if event["type"] == "content_block_delta" {
				delta := event["delta"].(map[string]any)
				assert.Equal(t, "text_delta", delta["type"])
				fragments = append(fragments, delta["text"].(string))
			}
		}
		assert.Greater(t, len(fragments), 1)
		assert.Equal(t, "The weather in Paris is mild today, around 18 degrees.", strings.Join(fragments, ""))
	})

	t.Run("Given parallel tool calls, when they are streamed, assert that each input arrives as several input_json_delta fragments", func(t *testing.T) {
		resp := postRaw(t, baseURL+"/v1/messages", rawAnthropicStreamRequest("two tools"), anthropicHeaders)
		events := decodeAnthropicEvents(t, readSSE(t, resp.Body))

		fragments := map[float64][]string{}
		for _, event := range events {
			switch event["type"] {
			case "content_block_start":
				block := event["content_block"].(map[string]any)
				assert.Equal(t, "tool_use", block["type"])
				assert.Equal(t, map[string]any{}, block["input"])
			case "content_block_delta":
				delta := event["delta"].(map[string]any)
				assert.Equal(t, "input_json_delta", delta["type"])
				index := event["index"].(float64)
				fragments[index] = append(fragments[index], delta["partial_json"].(string))
			}
		}
		require.Len(t, fragments, 2)
		for index, want := range map[float64]string{0: `{"location":"Paris"}`, 1: `{"timezone":"Asia/Tokyo"}`} {
			assert.Equal(t, "", fragments[index][0], "the input stream opens with an empty fragment")
			assert.Greater(t, len(fragments[index]), 2, "the input arrives in more than one non-empty fragment")
			assert.Equal(t, want, strings.Join(fragments[index], ""))
		}
	})

	t.Run("Given a stop reason and usage, when the stream ends, assert that message_delta carries them and message_stop follows", func(t *testing.T) {
		resp := postRaw(t, baseURL+"/v1/messages", rawAnthropicStreamRequest("one tool"), anthropicHeaders)
		events := decodeAnthropicEvents(t, readSSE(t, resp.Body))

		require.GreaterOrEqual(t, len(events), 2)
		messageDelta := events[len(events)-2]
		assert.Equal(t, "message_delta", messageDelta["type"])
		assert.Equal(t, map[string]any{"stop_reason": "tool_use", "stop_sequence": nil}, messageDelta["delta"])
		usage := messageDelta["usage"].(map[string]any)
		assert.Equal(t, float64(48), usage["output_tokens"])
		assert.Equal(t, float64(25), usage["input_tokens"])
		assert.Equal(t, float64(1024), usage["cache_read_input_tokens"])
		assert.Equal(t, float64(300), usage["cache_creation_input_tokens"])
		assert.Equal(t, "message_stop", events[len(events)-1]["type"])
	})
}
