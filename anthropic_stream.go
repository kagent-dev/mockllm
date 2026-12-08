package mockllm

import (
	"bytes"
	"encoding/json"
	"fmt"

	"github.com/anthropics/anthropic-sdk-go"
)

// buildAnthropicStream translates a configured Message into the events the
// Messages API streams for it.
//
// message_start carries the message without content, with the configured
// input and cache usage and output_tokens 0. Each content block is opened
// empty, filled by deltas (words for text and thinking, fragments for tool
// input) and closed. message_delta carries the stop reason and the final,
// cumulative usage.
func buildAnthropicStream(response anthropic.Message) ([]sseEvent, error) {
	var events []sseEvent
	add := func(name string, payload any) error {
		data, err := json.Marshal(payload)
		if err != nil {
			return fmt.Errorf("marshal %s: %w", name, err)
		}
		events = append(events, sseEvent{name: name, data: data})
		return nil
	}

	startMessage, err := anthropicStartMessage(response)
	if err != nil {
		return nil, err
	}
	if err := add("message_start", map[string]any{"type": "message_start", "message": startMessage}); err != nil {
		return nil, err
	}
	if err := add("ping", map[string]any{"type": "ping"}); err != nil {
		return nil, err
	}

	for index, block := range response.Content {
		blockEvents, err := anthropicBlockEvents(index, block)
		if err != nil {
			return nil, fmt.Errorf("content[%d]: %w", index, err)
		}
		for _, event := range blockEvents {
			if err := add(event.name, event.payload); err != nil {
				return nil, err
			}
		}
	}

	usage := response.Usage
	if err := add("message_delta", map[string]any{
		"type": "message_delta",
		"delta": map[string]any{
			"stop_reason":   nullIfEmpty(string(response.StopReason)),
			"stop_sequence": nullIfEmpty(response.StopSequence),
		},
		"usage": map[string]any{
			"input_tokens":                usage.InputTokens,
			"cache_creation_input_tokens": usage.CacheCreationInputTokens,
			"cache_read_input_tokens":     usage.CacheReadInputTokens,
			"output_tokens":               usage.OutputTokens,
			"server_tool_use":             usage.ServerToolUse,
		},
	}); err != nil {
		return nil, err
	}
	if err := add("message_stop", map[string]any{"type": "message_stop"}); err != nil {
		return nil, err
	}
	return events, nil
}

// anthropicStartMessage is the configured message as message_start sends it:
// every field kept, content empty, no stop reason yet and no output tokens.
func anthropicStartMessage(response anthropic.Message) (map[string]any, error) {
	message, err := toJSONObject(response)
	if err != nil {
		return nil, fmt.Errorf("marshal message_start: %w", err)
	}
	message["type"] = "message"
	message["role"] = "assistant"
	message["content"] = []any{}
	message["stop_reason"] = nil
	message["stop_sequence"] = nil
	usage, _ := message["usage"].(map[string]any)
	if usage == nil {
		usage = map[string]any{}
		message["usage"] = usage
	}
	usage["output_tokens"] = 0
	for _, path := range anthropicOptionalStrings {
		nullEmptyString(message, path)
	}
	return message, nil
}

type namedPayload struct {
	name    string
	payload any
}

func anthropicBlockEvents(index int, block anthropic.ContentBlockUnion) ([]namedPayload, error) {
	start := func(contentBlock any) namedPayload {
		return namedPayload{"content_block_start", map[string]any{"type": "content_block_start", "index": index, "content_block": contentBlock}}
	}
	delta := func(d map[string]any) namedPayload {
		return namedPayload{"content_block_delta", map[string]any{"type": "content_block_delta", "index": index, "delta": d}}
	}
	stop := namedPayload{"content_block_stop", map[string]any{"type": "content_block_stop", "index": index}}

	var events []namedPayload
	switch block.Type {
	case "text":
		events = append(events, start(map[string]any{"type": "text", "text": ""}))
		for _, citation := range block.Citations {
			events = append(events, delta(map[string]any{"type": "citations_delta", "citation": rawOrMarshal(citation.RawJSON(), citation)}))
		}
		for _, fragment := range splitWords(block.Text) {
			events = append(events, delta(map[string]any{"type": "text_delta", "text": fragment}))
		}
	case "thinking":
		events = append(events, start(map[string]any{"type": "thinking", "thinking": "", "signature": ""}))
		for _, fragment := range splitWords(block.Thinking) {
			events = append(events, delta(map[string]any{"type": "thinking_delta", "thinking": fragment}))
		}
		if block.Signature != "" {
			events = append(events, delta(map[string]any{"type": "signature_delta", "signature": block.Signature}))
		}
	case "tool_use", "server_tool_use":
		input, err := compactJSONObject(block.Input)
		if err != nil {
			return nil, fmt.Errorf("%s input: %w", block.Type, err)
		}
		events = append(events, start(map[string]any{"type": block.Type, "id": block.ID, "name": block.Name, "input": map[string]any{}}))
		// The API opens every input stream with an empty fragment.
		events = append(events, delta(map[string]any{"type": "input_json_delta", "partial_json": ""}))
		for _, fragment := range splitRunes(input, argumentFragmentRunes) {
			events = append(events, delta(map[string]any{"type": "input_json_delta", "partial_json": fragment}))
		}
	default:
		// Blocks without deltas, such as redacted_thinking and server tool
		// results, arrive whole in content_block_start.
		events = append(events, start(rawOrMarshal(block.RawJSON(), block)))
	}
	return append(events, stop), nil
}

func compactJSONObject(raw json.RawMessage) (string, error) {
	if len(bytes.TrimSpace(raw)) == 0 {
		return "{}", nil
	}
	var compacted bytes.Buffer
	if err := json.Compact(&compacted, raw); err != nil {
		return "", err
	}
	return compacted.String(), nil
}

func rawOrMarshal(raw string, value any) any {
	if raw != "" {
		return json.RawMessage(raw)
	}
	return value
}

func nullIfEmpty(s string) any {
	if s == "" {
		return nil
	}
	return s
}

// toJSONObject marshals v and decodes it into a generic object, keeping
// numbers exact.
func toJSONObject(v any) (map[string]any, error) {
	data, err := json.Marshal(v)
	if err != nil {
		return nil, err
	}
	decoder := json.NewDecoder(bytes.NewReader(data))
	decoder.UseNumber()
	var object map[string]any
	if err := decoder.Decode(&object); err != nil {
		return nil, err
	}
	return object, nil
}
