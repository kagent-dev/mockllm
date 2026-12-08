package mockllm

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"

	"github.com/anthropics/anthropic-sdk-go"
)

// AnthropicProvider handles Anthropic request/response mocking
type AnthropicProvider struct {
	mocks []AnthropicMock
}

// NewAnthropicProvider creates a new Anthropic AnthropicProvider with the given mocks
func NewAnthropicProvider(mocks []AnthropicMock) *AnthropicProvider {
	return &AnthropicProvider{mocks: mocks}
}

// Handle processes an Anthropic messages request
func (p *AnthropicProvider) Handle(w http.ResponseWriter, r *http.Request) {
	if r.Header.Get("x-api-key") == "" {
		writeAnthropicError(w, resolvedError{status: http.StatusUnauthorized, errType: "authentication_error", text: "x-api-key header is required"})
		return
	}

	if r.Header.Get("anthropic-version") == "" {
		writeAnthropicError(w, anthropicInvalidRequest("anthropic-version: header is required"))
		return
	}

	// Read the raw request so we can inspect fields that are not represented by
	// MessageNewParams (notably stream) and normalize API shorthand before the
	// SDK decodes it.
	bodyBytes, err := io.ReadAll(r.Body)
	if err != nil {
		writeAnthropicError(w, anthropicInvalidRequest(fmt.Sprintf("failed to read body: %v", err)))
		return
	}

	var rawMap map[string]any
	if err := json.Unmarshal(bodyBytes, &rawMap); err != nil {
		writeAnthropicError(w, anthropicInvalidRequest(fmt.Sprintf("invalid JSON body: %v", err)))
		return
	}

	normalizedBody, err := normalizeAnthropicShorthand(bodyBytes)
	if err != nil {
		writeAnthropicError(w, anthropicInvalidRequest(fmt.Sprintf("invalid JSON body: %v", err)))
		return
	}

	// Parse the normalized request into the SDK type.
	var requestBody anthropic.MessageNewParams
	if err := json.Unmarshal(normalizedBody, &requestBody); err != nil {
		writeAnthropicError(w, anthropicInvalidRequest(fmt.Sprintf("invalid request body: %v", err)))
		return
	}

	mock, closest := p.findMatchingMock(requestBody, r)
	if mock == nil {
		writeAnthropicError(w, resolvedError{
			status: http.StatusNotFound, errType: "not_found_error",
			text: noMatchMessage("Anthropic Messages", r, summarizeAnthropicRequest(requestBody, rawMap), len(p.mocks), closest),
		})
		return
	}

	markMatched(r, mock.Name)

	if !sleepContext(r.Context(), mock.Delay.firstByte()) {
		return
	}

	if mock.Error != nil {
		resolved, err := resolveAnthropicError(*mock.Error)
		if err != nil {
			writeAnthropicError(w, anthropicInternalError(fmt.Sprintf("mockllm: invalid error in mock: %v", err)))
			return
		}
		writeAnthropicError(w, resolved)
		return
	}

	response := fillAnthropicMessage(mock.Response, requestBody.Model)
	if stream, _ := rawMap["stream"].(bool); stream {
		p.handleStreamingResponse(w, r, response, mock.StreamError, mock.Delay)
	} else {
		p.handleNonStreamingResponse(w, response)
	}
}

func summarizeAnthropicRequest(request anthropic.MessageNewParams, rawRequest map[string]any) string {
	stream, _ := rawRequest["stream"].(bool)
	summary := fmt.Sprintf("model %q, stream %t, %d messages", request.Model, stream, len(request.Messages))
	if len(request.Messages) == 0 {
		return summary
	}
	last := request.Messages[len(request.Messages)-1]
	summary += fmt.Sprintf(", last message role %q", last.Role)
	for _, part := range last.Content {
		switch {
		case part.OfText != nil:
			return summary + " and text " + quote(part.OfText.Text)
		case part.OfToolResult != nil:
			return summary + fmt.Sprintf(" with tool_result for tool_use_id %q", part.OfToolResult.ToolUseID)
		}
	}
	return summary
}

// normalizeAnthropicShorthand converts the string form of tool_result.content
// into the block-list form expected by anthropic-sdk-go.
// Both forms are supported by the Anthropic API, but the Go SDK type models this field only as array not the string format
func normalizeAnthropicShorthand(body []byte) ([]byte, error) {
	var request map[string]any
	if err := json.Unmarshal(body, &request); err != nil {
		return nil, err
	}

	messages, _ := request["messages"].([]any)
	for _, messageValue := range messages {
		message, _ := messageValue.(map[string]any)
		content, _ := message["content"].([]any)
		for _, blockValue := range content {
			block, _ := blockValue.(map[string]any)
			if block["type"] != "tool_result" {
				continue
			}
			if text, ok := block["content"].(string); ok {
				block["content"] = []any{map[string]any{
					"type": "text",
					"text": text,
				}}
			}
		}
	}

	return json.Marshal(request)
}

// findMatchingMock returns the first mock that matches the request or, when
// none does, the evaluation of the one that came closest.
func (p *AnthropicProvider) findMatchingMock(request anthropic.MessageNewParams, r *http.Request) (*AnthropicMock, *mockEvaluation) {
	toolUseIDs := anthropicToolResultIDs(request)
	evaluations := make([]mockEvaluation, len(p.mocks))
	for i, mock := range p.mocks {
		var checks []matchCheck
		if mock.Match.MatchType != "" || mock.Match.Message.Role != "" || len(mock.Match.Message.Content) > 0 {
			checks = append(checks, matchCheck{name: "message", ok: p.messageMatches(mock.Match, request)})
		}
		if len(mock.Match.SystemContains) > 0 {
			checks = append(checks, matchCheck{name: "system_contains", ok: anthropicSystemContains(mock.Match.SystemContains, request)})
		}
		if len(mock.Match.ToolNames) > 0 {
			checks = append(checks, matchCheck{name: "tool_names", ok: anthropicHasToolNames(mock.Match.ToolNames, request)})
		}
		checks = append(checks, headerChecks(mock.Match.Headers, r.Header)...)
		checks = append(checks, conversationChecks(r, mock.Match.ToolCallID, toolUseIDs, mock.Match.HasTools, len(request.Tools) > 0, mock.Match.Call)...)
		evaluations[i] = mockEvaluation{name: mock.Name, checks: checks}
	}
	index, closest := pickMock(evaluations)
	if index < 0 {
		return nil, closest
	}
	return &p.mocks[index], nil
}

// anthropicToolResultIDs returns the tool_use ids that the last message
// answers with tool_result blocks.
func anthropicToolResultIDs(request anthropic.MessageNewParams) []string {
	if len(request.Messages) == 0 {
		return nil
	}
	var ids []string
	for _, part := range request.Messages[len(request.Messages)-1].Content {
		if part.OfToolResult != nil {
			ids = append(ids, part.OfToolResult.ToolUseID)
		}
	}
	return ids
}

// requestsMatch checks if two requests are equivalent.
//
// Note: For MatchTypeContains, this function only supports a single content part
// in the expected message. Text blocks match by substring; tool_result blocks match
// only by tool_use_id.
func (p *AnthropicProvider) requestsMatch(expected AnthropicRequestMatch, actual anthropic.MessageNewParams) bool {
	return anthropicRequestFieldsMatch(expected, actual) && p.messageMatches(expected, actual)
}

// messageMatches compares the last message of the request with the mock's message.
func (p *AnthropicProvider) messageMatches(expected AnthropicRequestMatch, actual anthropic.MessageNewParams) bool {
	switch expected.MatchType {
	case MatchTypeExact:
		// get Last message from actual
		if len(actual.Messages) == 0 {
			return false
		}
		lastMessage := actual.Messages[len(actual.Messages)-1]
		// Check json is equal
		jsonExpected, err := json.Marshal(expected.Message)
		if err != nil {
			return false
		}
		jsonActual, err := json.Marshal(lastMessage)
		if err != nil {
			return false
		}
		return bytes.Equal(jsonExpected, jsonActual)
	case MatchTypeContains:
		if len(actual.Messages) == 0 {
			return false
		}

		// For simplicity, only support single content part in expected.
		if len(expected.Message.Content) != 1 {
			return false
		}

		lastMessage := actual.Messages[len(actual.Messages)-1]
		if lastMessage.Role != expected.Message.Role {
			return false
		}

		expectedPart := expected.Message.Content[0]
		if expectedPart.OfText != nil {
			for _, part := range lastMessage.Content {
				if part.OfText != nil && strings.Contains(part.OfText.Text, expectedPart.OfText.Text) {
					return true
				}
			}
		}

		if expectedPart.OfToolResult != nil {
			for _, part := range lastMessage.Content {
				if part.OfToolResult != nil &&
					part.OfToolResult.ToolUseID == expectedPart.OfToolResult.ToolUseID {
					return true
				}
			}
		}
	}
	return false
}

// anthropicRequestFieldsMatch checks optional constraints outside the messages
// array. Every configured system substring and tool name must be present.
func anthropicRequestFieldsMatch(expected AnthropicRequestMatch, actual anthropic.MessageNewParams) bool {
	return anthropicSystemContains(expected.SystemContains, actual) && anthropicHasToolNames(expected.ToolNames, actual)
}

func anthropicSystemContains(expected []string, actual anthropic.MessageNewParams) bool {
	for _, expectedText := range expected {
		found := false
		for _, block := range actual.System {
			if strings.Contains(block.Text, expectedText) {
				found = true
				break
			}
		}
		if !found {
			return false
		}
	}
	return true
}

func anthropicHasToolNames(expected []string, actual anthropic.MessageNewParams) bool {
	for _, expectedName := range expected {
		found := false
		for _, tool := range actual.Tools {
			name := tool.GetName()
			if name != nil && *name == expectedName {
				found = true
				break
			}
		}
		if !found {
			return false
		}
	}
	return true
}

// handleNonStreamingResponse sends a JSON response
func (p *AnthropicProvider) handleNonStreamingResponse(w http.ResponseWriter, response anthropic.Message) {
	writeJSONResponse(w, writeAnthropicError, response, anthropicOptionalStrings...)
}

// handleStreamingResponse streams the configured Message as Messages API
// events. A stream error ends the stream with an error event, as the API does.
func (p *AnthropicProvider) handleStreamingResponse(w http.ResponseWriter, r *http.Request, response anthropic.Message, streamError *StreamError, delay *Delay) {
	events, err := buildAnthropicStream(response)
	if err != nil {
		writeAnthropicError(w, anthropicInternalError(fmt.Sprintf("mockllm: invalid streaming response in mock: %v", err)))
		return
	}
	var failure *sseFailure
	if streamError != nil {
		mockError := MockError{Kind: ErrorKindOverloaded}
		if streamError.Error != nil {
			mockError = *streamError.Error
		}
		resolved, err := resolveAnthropicError(mockError)
		if err != nil {
			writeAnthropicError(w, anthropicInternalError(fmt.Sprintf("mockllm: invalid stream error in mock: %v", err)))
			return
		}
		data, _ := json.Marshal(map[string]any{
			"type":  "error",
			"error": map[string]any{"type": resolved.errType, "message": resolved.text},
		})
		failure = &sseFailure{afterEvents: streamError.AfterChunks, event: &sseEvent{name: "error", data: data}}
	}
	writeSSE(w, r, events, failure, delay.betweenChunks())
}
