package mockllm_test

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/kagent-dev/mockllm"
	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/responses"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

const responsesTextAndToolResponse = `{
	"id": "resp_text_tool", "object": "response", "created_at": 1700000000, "model": "gpt-4.1-2025-04-14",
	"status": "completed", "parallel_tool_calls": true, "tools": [],
	"output": [
		{"id": "msg_1", "type": "message", "status": "completed", "role": "assistant",
		 "content": [{"type": "output_text", "text": "Checking the weather for you now.", "annotations": []}]},
		{"id": "fc_1", "type": "function_call", "status": "completed", "call_id": "call_weather",
		 "name": "get_weather", "arguments": "{\"location\":\"San Francisco, CA\"}"}
	],
	"usage": {"input_tokens": 120, "input_tokens_details": {"cached_tokens": 64},
	          "output_tokens": 30, "output_tokens_details": {"reasoning_tokens": 8}, "total_tokens": 150}
}`

func responsesMockFromJSON(t *testing.T, prompt, responseJSON string) mockllm.OpenAIResponseMock {
	t.Helper()
	var mock mockllm.OpenAIResponseMock
	mockJSON := `{"name": "` + prompt + `", "match": {"match_type": "contains", "input": "` + prompt + `"}, "response": ` + responseJSON + `}`
	require.NoError(t, json.Unmarshal([]byte(mockJSON), &mock))
	return mock
}

func responsesRequest(prompt string) responses.ResponseNewParams {
	return responses.ResponseNewParams{
		Model: "gpt-4.1",
		Input: responses.ResponseNewParamsInputUnion{OfString: openai.String(prompt)},
	}
}

func TestOpenAIResponsesStreaming(t *testing.T) {
	config := mockllm.Config{OpenAIResponse: []mockllm.OpenAIResponseMock{
		responsesMockFromJSON(t, "weather", responsesTextAndToolResponse),
	}}
	baseURL, cleanup := startTestServer(t, config)
	defer cleanup()
	client := newTestOpenAIClient(baseURL)

	t.Run("Given text and a function call, when they are streamed through the SDK, assert that both arrive in several deltas that join to the configured values", func(t *testing.T) {
		stream := client.Responses.NewStreaming(t.Context(), responsesRequest("weather"))
		defer stream.Close() //nolint:errcheck

		var textDeltas, argumentDeltas []string
		var completed responses.Response
		for stream.Next() {
			event := stream.Current()
			switch event.Type {
			case "response.output_text.delta":
				textDeltas = append(textDeltas, event.Delta)
			case "response.function_call_arguments.delta":
				argumentDeltas = append(argumentDeltas, event.Delta)
			case "response.created", "response.in_progress":
				assert.Zero(t, event.Response.Usage.TotalTokens, "usage is unknown before the response completes")
			case "response.completed":
				completed = event.Response
			}
		}
		require.NoError(t, stream.Err())

		assert.Greater(t, len(textDeltas), 1)
		assert.Equal(t, "Checking the weather for you now.", strings.Join(textDeltas, ""))
		assert.Greater(t, len(argumentDeltas), 1)
		assert.Equal(t, `{"location":"San Francisco, CA"}`, strings.Join(argumentDeltas, ""))

		assert.Equal(t, "resp_text_tool", completed.ID)
		assert.Equal(t, int64(120), completed.Usage.InputTokens)
		assert.Equal(t, int64(64), completed.Usage.InputTokensDetails.CachedTokens)
		assert.Equal(t, int64(30), completed.Usage.OutputTokens)
		assert.Equal(t, int64(8), completed.Usage.OutputTokensDetails.ReasoningTokens)
		assert.Equal(t, "Checking the weather for you now.", completed.OutputText())
	})
}
