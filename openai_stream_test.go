package mockllm_test

import (
	"bufio"
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"slices"
	"strings"
	"testing"

	"github.com/kagent-dev/mockllm"
	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/option"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

const chatTextResponse = `{
	"id": "chatcmpl-text", "object": "chat.completion", "created": 1700000000,
	"model": "gpt-4o-mini-2024-07-18", "service_tier": "default", "system_fingerprint": "fp_44709d6fcb",
	"choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello there! How can I help you today?"}, "finish_reason": "stop"}],
	"usage": {
		"prompt_tokens": 19, "completion_tokens": 10, "total_tokens": 29,
		"prompt_tokens_details": {"cached_tokens": 12, "audio_tokens": 0},
		"completion_tokens_details": {"reasoning_tokens": 3, "audio_tokens": 0, "accepted_prediction_tokens": 0, "rejected_prediction_tokens": 0}
	}
}`

const chatOneToolResponse = `{
	"id": "chatcmpl-tool", "object": "chat.completion", "created": 1700000000, "model": "gpt-4o-mini",
	"choices": [{"index": 0, "message": {"role": "assistant", "content": null, "tool_calls": [
		{"id": "call_weather", "type": "function", "function": {"name": "get_weather", "arguments": "{\"location\":\"San Francisco, CA\",\"unit\":\"celsius\"}"}}
	]}, "finish_reason": "tool_calls"}],
	"usage": {"prompt_tokens": 80, "completion_tokens": 21, "total_tokens": 101,
		"prompt_tokens_details": {"cached_tokens": 64}, "completion_tokens_details": {"reasoning_tokens": 0}}
}`

const chatTwoToolsResponse = `{
	"id": "chatcmpl-tools", "object": "chat.completion", "created": 1700000000, "model": "gpt-4o-mini",
	"choices": [{"index": 0, "message": {"role": "assistant", "content": null, "tool_calls": [
		{"id": "call_paris", "type": "function", "function": {"name": "get_weather", "arguments": "{\"location\":\"Paris\"}"}},
		{"id": "call_tokyo", "type": "function", "function": {"name": "get_time", "arguments": "{\"timezone\":\"Asia/Tokyo\"}"}}
	]}, "finish_reason": "tool_calls"}],
	"usage": {"prompt_tokens": 90, "completion_tokens": 40, "total_tokens": 130}
}`

const chatNoUsageResponse = `{
	"id": "chatcmpl-nousage", "object": "chat.completion", "created": 1700000000, "model": "gpt-4o-mini",
	"choices": [{"index": 0, "message": {"role": "assistant", "content": "No usage was scripted."}, "finish_reason": "stop"}]
}`

// chatMock builds a mock the way a JSON config file would declare it.
func chatMock(t *testing.T, prompt, responseJSON string) mockllm.OpenAIMock {
	t.Helper()
	var mock mockllm.OpenAIMock
	mockJSON := `{"name": "` + prompt + `", "match": {"match_type": "contains", "message": {"role": "user", "content": "` + prompt + `"}}, "response": ` + responseJSON + `}`
	require.NoError(t, json.Unmarshal([]byte(mockJSON), &mock))
	return mock
}

func chatRequest(prompt string) openai.ChatCompletionNewParams {
	return openai.ChatCompletionNewParams{
		Model:    "gpt-4o-mini",
		Messages: []openai.ChatCompletionMessageParamUnion{openai.UserMessage(prompt)},
	}
}

type chatToolCallSummary struct {
	ID, Type, Name, Arguments string
}

type chatChoiceSummary struct {
	Index                          int64
	Role, Content, Refusal, Finish string
	ToolCalls                      []chatToolCallSummary
}

type chatUsageSummary struct {
	Prompt, Completion, Total                         int64
	Cached, AudioIn                                   int64
	Reasoning, AudioOut, AcceptedPrediction, Rejected int64
}

type chatSummary struct {
	ID, Model, ServiceTier, SystemFingerprint string
	Created                                   int64
	Choices                                   []chatChoiceSummary
	Usage                                     chatUsageSummary
}

// summarizeChat keeps every field a client derives telemetry from, so that a
// streamed and an unstreamed completion can be compared field by field.
func summarizeChat(completion openai.ChatCompletion) chatSummary {
	summary := chatSummary{
		ID: completion.ID, Model: completion.Model, Created: completion.Created,
		ServiceTier:       string(completion.ServiceTier),
		SystemFingerprint: completion.SystemFingerprint, //nolint:staticcheck // deprecated in the SDK, but the API still sends it and clients record it as openai.response.system_fingerprint
		Usage: chatUsageSummary{
			Prompt: completion.Usage.PromptTokens, Completion: completion.Usage.CompletionTokens, Total: completion.Usage.TotalTokens,
			Cached: completion.Usage.PromptTokensDetails.CachedTokens, AudioIn: completion.Usage.PromptTokensDetails.AudioTokens,
			Reasoning: completion.Usage.CompletionTokensDetails.ReasoningTokens, AudioOut: completion.Usage.CompletionTokensDetails.AudioTokens,
			AcceptedPrediction: completion.Usage.CompletionTokensDetails.AcceptedPredictionTokens,
			Rejected:           completion.Usage.CompletionTokensDetails.RejectedPredictionTokens,
		},
	}
	for _, choice := range completion.Choices {
		choiceSummary := chatChoiceSummary{
			Index: choice.Index, Role: string(choice.Message.Role), Content: choice.Message.Content,
			Refusal: choice.Message.Refusal, Finish: choice.FinishReason,
		}
		for _, toolCall := range choice.Message.ToolCalls {
			choiceSummary.ToolCalls = append(choiceSummary.ToolCalls, chatToolCallSummary{
				ID: toolCall.ID, Type: toolCall.Type, Name: toolCall.Function.Name, Arguments: toolCall.Function.Arguments,
			})
		}
		summary.Choices = append(summary.Choices, choiceSummary)
	}
	return summary
}

func newTestOpenAIClient(baseURL string) openai.Client {
	return openai.NewClient(
		option.WithBaseURL(baseURL+"/v1/"),
		option.WithAPIKey("test-key"),
		option.WithMaxRetries(0),
	)
}

func accumulateChatStream(t *testing.T, client openai.Client, params openai.ChatCompletionNewParams) openai.ChatCompletion {
	t.Helper()
	stream := client.Chat.Completions.NewStreaming(t.Context(), params)
	defer stream.Close() //nolint:errcheck
	var accumulator openai.ChatCompletionAccumulator
	for stream.Next() {
		require.True(t, accumulator.AddChunk(stream.Current()), "the accumulator rejected a chunk")
	}
	require.NoError(t, stream.Err())
	return accumulator.ChatCompletion
}

type sseFrame struct {
	Event string
	Data  string
}

// readSSE parses a raw event stream into frames.
func readSSE(t *testing.T, body io.Reader) []sseFrame {
	t.Helper()
	frames, err := readSSEFrames(body)
	require.NoError(t, err)
	return frames
}

// readSSEFrames parses frames until the body ends and returns the read error,
// so that a test can tell a cut connection from a complete stream.
func readSSEFrames(body io.Reader) ([]sseFrame, error) {
	var frames []sseFrame
	var current sseFrame
	scanner := bufio.NewScanner(body)
	scanner.Buffer(make([]byte, 1024*1024), 1024*1024)
	for scanner.Scan() {
		line := scanner.Text()
		switch {
		case line == "":
			if current.Data != "" || current.Event != "" {
				frames = append(frames, current)
			}
			current = sseFrame{}
		case strings.HasPrefix(line, "event: "):
			current.Event = strings.TrimPrefix(line, "event: ")
		case strings.HasPrefix(line, "data: "):
			current.Data = strings.TrimPrefix(line, "data: ")
		}
	}
	return frames, scanner.Err()
}

// postRaw sends a JSON body and returns the raw response.
func postRaw(t *testing.T, url string, body any, headers map[string]string) *http.Response {
	t.Helper()
	payload, err := json.Marshal(body)
	require.NoError(t, err)
	req, err := http.NewRequestWithContext(t.Context(), http.MethodPost, url, bytes.NewReader(payload))
	require.NoError(t, err)
	req.Header.Set("Content-Type", "application/json")
	for name, value := range headers {
		req.Header.Set(name, value)
	}
	resp, err := http.DefaultClient.Do(req)
	require.NoError(t, err)
	t.Cleanup(func() { resp.Body.Close() }) //nolint:errcheck
	return resp
}

func rawChatStreamRequest(prompt string, includeUsage bool) map[string]any {
	request := map[string]any{
		"model":    "gpt-4o-mini",
		"stream":   true,
		"messages": []any{map[string]any{"role": "user", "content": prompt}},
	}
	if includeUsage {
		request["stream_options"] = map[string]any{"include_usage": true}
	}
	return request
}

func decodeChunks(t *testing.T, frames []sseFrame) ([]map[string]any, string) {
	t.Helper()
	require.NotEmpty(t, frames)
	last := frames[len(frames)-1].Data
	var chunks []map[string]any
	for _, frame := range frames[:len(frames)-1] {
		var chunk map[string]any
		require.NoError(t, json.Unmarshal([]byte(frame.Data), &chunk), frame.Data)
		chunks = append(chunks, chunk)
	}
	return chunks, last
}

func TestOpenAIChatStreaming(t *testing.T) {
	config := mockllm.Config{OpenAI: []mockllm.OpenAIMock{
		chatMock(t, "text only", chatTextResponse),
		chatMock(t, "one tool", chatOneToolResponse),
		chatMock(t, "two tools", chatTwoToolsResponse),
		chatMock(t, "no usage", chatNoUsageResponse),
	}}
	baseURL, cleanup := startTestServer(t, config)
	defer cleanup()
	client := newTestOpenAIClient(baseURL)

	roundTrips := []struct {
		name, prompt, response string
	}{
		{"Given a text response, when it is streamed with include_usage, assert that the accumulator rebuilds the configured completion", "text only", chatTextResponse},
		{"Given one tool call, when it is streamed with include_usage, assert that the accumulator rebuilds the configured completion", "one tool", chatOneToolResponse},
		{"Given two parallel tool calls, when they are streamed with include_usage, assert that the accumulator rebuilds the configured completion", "two tools", chatTwoToolsResponse},
	}
	for _, tc := range roundTrips {
		t.Run(tc.name, func(t *testing.T) {
			var configured openai.ChatCompletion
			require.NoError(t, json.Unmarshal([]byte(tc.response), &configured))

			params := chatRequest(tc.prompt)
			params.StreamOptions = openai.ChatCompletionStreamOptionsParam{IncludeUsage: openai.Bool(true)}
			streamed := accumulateChatStream(t, client, params)
			assert.Equal(t, summarizeChat(configured), summarizeChat(streamed))

			unstreamed, err := client.Chat.Completions.New(t.Context(), chatRequest(tc.prompt))
			require.NoError(t, err)
			assert.Equal(t, summarizeChat(configured), summarizeChat(*unstreamed))
		})
	}

	t.Run("Given a response with usage, when it is streamed without include_usage, assert that everything but usage is rebuilt and usage stays zero", func(t *testing.T) {
		var configured openai.ChatCompletion
		require.NoError(t, json.Unmarshal([]byte(chatTextResponse), &configured))

		streamed := accumulateChatStream(t, client, chatRequest("text only"))
		want := summarizeChat(configured)
		want.Usage = chatUsageSummary{}
		assert.Equal(t, want, summarizeChat(streamed))
	})

	t.Run("Given include_usage, when the stream is read, assert that only one final chunk without choices carries the configured usage", func(t *testing.T) {
		resp := postRaw(t, baseURL+"/v1/chat/completions", rawChatStreamRequest("text only", true), nil)
		chunks, last := decodeChunks(t, readSSE(t, resp.Body))
		assert.Equal(t, "[DONE]", last)

		usageChunk := chunks[len(chunks)-1]
		assert.Equal(t, []any{}, usageChunk["choices"])
		usage := usageChunk["usage"].(map[string]any)
		assert.Equal(t, float64(19), usage["prompt_tokens"])
		assert.Equal(t, float64(10), usage["completion_tokens"])
		assert.Equal(t, float64(29), usage["total_tokens"])
		assert.Equal(t, float64(12), usage["prompt_tokens_details"].(map[string]any)["cached_tokens"])
		assert.Equal(t, float64(3), usage["completion_tokens_details"].(map[string]any)["reasoning_tokens"])

		for _, chunk := range chunks[:len(chunks)-1] {
			assert.Contains(t, chunk, "usage")
			assert.Nil(t, chunk["usage"], "every chunk before the usage chunk carries usage: null")
		}
	})

	t.Run("Given no include_usage, when the stream is read, assert that no chunk carries a usage field", func(t *testing.T) {
		resp := postRaw(t, baseURL+"/v1/chat/completions", rawChatStreamRequest("text only", false), nil)
		chunks, _ := decodeChunks(t, readSSE(t, resp.Body))
		for _, chunk := range chunks {
			assert.NotContains(t, chunk, "usage")
			assert.NotEmpty(t, chunk["choices"])
		}
	})

	t.Run("Given a response without usage, when it is streamed with include_usage, assert that no usage chunk is invented", func(t *testing.T) {
		resp := postRaw(t, baseURL+"/v1/chat/completions", rawChatStreamRequest("no usage", true), nil)
		chunks, last := decodeChunks(t, readSSE(t, resp.Body))
		assert.Equal(t, "[DONE]", last)
		for _, chunk := range chunks {
			assert.NotEmpty(t, chunk["choices"])
			assert.Nil(t, chunk["usage"])
		}
	})

	t.Run("Given a text response, when it is streamed, assert that the content arrives in several word deltas after a role chunk and before an empty finish delta", func(t *testing.T) {
		resp := postRaw(t, baseURL+"/v1/chat/completions", rawChatStreamRequest("text only", false), nil)
		chunks, _ := decodeChunks(t, readSSE(t, resp.Body))

		first := chunks[0]["choices"].([]any)[0].(map[string]any)
		assert.Equal(t, map[string]any{"role": "assistant", "content": "", "refusal": nil}, first["delta"])
		assert.Nil(t, first["finish_reason"])

		var contentDeltas []string
		for _, chunk := range chunks[1 : len(chunks)-1] {
			delta := chunk["choices"].([]any)[0].(map[string]any)["delta"].(map[string]any)
			assert.Equal(t, []string{"content"}, keysOf(delta))
			contentDeltas = append(contentDeltas, delta["content"].(string))
		}
		assert.Greater(t, len(contentDeltas), 1)
		assert.Equal(t, []string{"Hello", " there!", " How", " can", " I", " help", " you", " today?"}, contentDeltas)

		finish := chunks[len(chunks)-1]["choices"].([]any)[0].(map[string]any)
		assert.Equal(t, map[string]any{}, finish["delta"])
		assert.Equal(t, "stop", finish["finish_reason"])
	})

	t.Run("Given parallel tool calls, when they are streamed, assert that each call has one header delta and several argument fragments", func(t *testing.T) {
		resp := postRaw(t, baseURL+"/v1/chat/completions", rawChatStreamRequest("two tools", false), nil)
		chunks, _ := decodeChunks(t, readSSE(t, resp.Body))

		headers := map[float64]map[string]any{}
		fragments := map[float64][]string{}
		for _, chunk := range chunks {
			delta := chunk["choices"].([]any)[0].(map[string]any)["delta"].(map[string]any)
			toolCalls, ok := delta["tool_calls"].([]any)
			if !ok {
				continue
			}
			require.Len(t, toolCalls, 1)
			toolCall := toolCalls[0].(map[string]any)
			index := toolCall["index"].(float64)
			if _, isHeader := toolCall["id"]; isHeader {
				assert.Equal(t, "function", toolCall["type"])
				assert.Equal(t, "", toolCall["function"].(map[string]any)["arguments"])
				headers[index] = toolCall
				continue
			}
			assert.Equal(t, []string{"function", "index"}, keysOf(toolCall), "a fragment delta carries only index and arguments")
			assert.Equal(t, []string{"arguments"}, keysOf(toolCall["function"].(map[string]any)))
			fragments[index] = append(fragments[index], toolCall["function"].(map[string]any)["arguments"].(string))
		}

		require.Len(t, headers, 2)
		assert.Equal(t, "call_paris", headers[0]["id"])
		assert.Equal(t, "get_weather", headers[0]["function"].(map[string]any)["name"])
		assert.Equal(t, "call_tokyo", headers[1]["id"])
		assert.Equal(t, "get_time", headers[1]["function"].(map[string]any)["name"])
		assert.Greater(t, len(fragments[0]), 1)
		assert.Greater(t, len(fragments[1]), 1)
		assert.Equal(t, `{"location":"Paris"}`, strings.Join(fragments[0], ""))
		assert.Equal(t, `{"timezone":"Asia/Tokyo"}`, strings.Join(fragments[1], ""))

		firstDelta := chunks[0]["choices"].([]any)[0].(map[string]any)["delta"].(map[string]any)
		assert.Equal(t, "assistant", firstDelta["role"])
		assert.Nil(t, firstDelta["content"])
		assert.Contains(t, firstDelta, "tool_calls", "the first tool call is announced together with the role")
	})

	t.Run("Given a response with a fixed id, when it is streamed twice, assert that both streams are byte for byte identical", func(t *testing.T) {
		read := func() []byte {
			resp := postRaw(t, baseURL+"/v1/chat/completions", rawChatStreamRequest("one tool", true), nil)
			body, err := io.ReadAll(resp.Body)
			require.NoError(t, err)
			return body
		}
		assert.Equal(t, string(read()), string(read()))
	})
}

func keysOf(m map[string]any) []string {
	keys := make([]string, 0, len(m))
	for key := range m {
		keys = append(keys, key)
	}
	slices.Sort(keys)
	return keys
}
