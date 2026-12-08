package mockllm

import (
	"encoding/json"
	"fmt"

	"github.com/openai/openai-go/v3"
)

type chatChunk struct {
	ID                string            `json:"id"`
	Object            string            `json:"object"`
	Created           int64             `json:"created"`
	Model             string            `json:"model"`
	ServiceTier       string            `json:"service_tier,omitempty"`
	SystemFingerprint string            `json:"system_fingerprint,omitempty"`
	Choices           []chatChunkChoice `json:"choices"`
	// Usage is omitted unless the request set stream_options.include_usage, in
	// which case it is null on every chunk except the last one.
	Usage any `json:"usage,omitempty"`
}

type chatChunkChoice struct {
	Index        int64          `json:"index"`
	Delta        map[string]any `json:"delta"`
	Logprobs     any            `json:"logprobs"`
	FinishReason *string        `json:"finish_reason"`
}

var jsonNull = json.RawMessage("null")

// chatCompletionUsageConfigured reports whether the mock configured a usage
// object, so that a stream never reports token counts nobody scripted.
func chatCompletionUsageConfigured(response openai.ChatCompletion) bool {
	usage := response.Usage
	return response.JSON.Usage.Valid() || usage.PromptTokens != 0 || usage.CompletionTokens != 0 || usage.TotalTokens != 0
}

// buildChatCompletionStream translates a configured ChatCompletion into the
// chunks the Chat Completions API streams for it, ending with data: [DONE].
//
// Per choice it sends a first delta with the role, the content split on word
// boundaries, the refusal split the same way, and per tool call a delta with
// its id, type, name and empty arguments followed by argument fragments. A
// final chunk per choice has an empty delta and the finish reason. With
// includeUsage, one more chunk with no choices carries the configured usage.
func buildChatCompletionStream(response openai.ChatCompletion, includeUsage bool) ([]sseEvent, error) {
	var events []sseEvent
	var usageField any
	if includeUsage {
		usageField = jsonNull
	}

	add := func(choices []chatChunkChoice, usage any) error {
		chunk := chatChunk{
			ID:                response.ID,
			Object:            "chat.completion.chunk",
			Created:           response.Created,
			Model:             response.Model,
			ServiceTier:       string(response.ServiceTier),
			SystemFingerprint: response.SystemFingerprint, //nolint:staticcheck // deprecated in the SDK, but the API still sends it and clients record it as openai.response.system_fingerprint
			Choices:           choices,
			Usage:             usage,
		}
		data, err := json.Marshal(chunk)
		if err != nil {
			return fmt.Errorf("marshal chat completion chunk: %w", err)
		}
		events = append(events, sseEvent{data: data})
		return nil
	}
	addDelta := func(index int64, delta map[string]any) error {
		return add([]chatChunkChoice{{Index: index, Delta: delta}}, usageField)
	}

	for _, choice := range response.Choices {
		message := choice.Message
		toolCalls := message.ToolCalls

		first := map[string]any{"role": "assistant", "refusal": nil}
		if message.Content == "" && (len(toolCalls) > 0 || message.Refusal != "") {
			first["content"] = nil
		} else {
			first["content"] = ""
		}
		// The API announces the first tool call together with the role when the
		// message has no text before it.
		headerSent := 0
		if message.Content == "" && message.Refusal == "" && len(toolCalls) > 0 {
			first["tool_calls"] = []any{toolCallHeader(0, toolCalls[0])}
			headerSent = 1
		}
		if err := addDelta(choice.Index, first); err != nil {
			return nil, err
		}

		for _, fragment := range splitWords(message.Content) {
			if err := addDelta(choice.Index, map[string]any{"content": fragment}); err != nil {
				return nil, err
			}
		}
		for _, fragment := range splitWords(message.Refusal) {
			if err := addDelta(choice.Index, map[string]any{"refusal": fragment}); err != nil {
				return nil, err
			}
		}

		for i, toolCall := range toolCalls {
			if i >= headerSent {
				header := map[string]any{"tool_calls": []any{toolCallHeader(i, toolCall)}}
				if err := addDelta(choice.Index, header); err != nil {
					return nil, err
				}
			}
			for _, fragment := range splitRunes(toolCall.Function.Arguments, argumentFragmentRunes) {
				delta := map[string]any{"tool_calls": []any{toolCallArgumentsDelta(i, fragment)}}
				if err := addDelta(choice.Index, delta); err != nil {
					return nil, err
				}
			}
		}

		var finishReason *string
		if choice.FinishReason != "" {
			finishReason = &choice.FinishReason
		}
		finish := []chatChunkChoice{{Index: choice.Index, Delta: map[string]any{}, FinishReason: finishReason}}
		if err := add(finish, usageField); err != nil {
			return nil, err
		}
	}

	if includeUsage && chatCompletionUsageConfigured(response) {
		if err := add([]chatChunkChoice{}, response.Usage); err != nil {
			return nil, err
		}
	}

	events = append(events, sseEvent{data: []byte("[DONE]")})
	return events, nil
}

func toolCallHeader(index int, toolCall openai.ChatCompletionMessageToolCallUnion) map[string]any {
	return map[string]any{
		"index": index, "id": toolCall.ID, "type": "function",
		"function": map[string]any{"name": toolCall.Function.Name, "arguments": ""},
	}
}

func toolCallArgumentsDelta(index int, fragment string) map[string]any {
	return map[string]any{"index": index, "function": map[string]any{"arguments": fragment}}
}
