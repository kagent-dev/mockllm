package mockllm

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"

	"github.com/openai/openai-go/v3"
)

// OpenAIProvider handles OpenAI Chat Completions API request/response mocking
type OpenAIProvider struct {
	mocks []OpenAIMock
}

// NewOpenAIProvider creates a new OpenAI provider with the given mocks
func NewOpenAIProvider(mocks []OpenAIMock) *OpenAIProvider {
	return &OpenAIProvider{
		mocks: mocks,
	}
}

// Handle processes an OpenAI chat completion request
func (p *OpenAIProvider) Handle(w http.ResponseWriter, r *http.Request) {
	// Parse request body to check for stream
	// This is due to a limitation on the ChatCompletionNewParams type in the SDK
	bodyBytes, err := io.ReadAll(r.Body)
	if err != nil {
		writeOpenAIError(w, openAIInvalidRequest(fmt.Sprintf("Failed to read body: %v", err)))
		return
	}
	r.Body = io.NopCloser(bytes.NewBuffer(bodyBytes))

	// Check for stream: true in raw JSON
	var rawMap map[string]interface{}
	if err := json.Unmarshal(bodyBytes, &rawMap); err != nil {
		writeOpenAIError(w, openAIInvalidRequest(fmt.Sprintf("We could not parse the JSON body of your request: %v", err)))
		return
	}

	// Parse the incoming request into SDK type
	var requestBody openai.ChatCompletionNewParams
	if err := json.NewDecoder(bytes.NewBuffer(bodyBytes)).Decode(&requestBody); err != nil {
		writeOpenAIError(w, openAIInvalidRequest(fmt.Sprintf("We could not parse the JSON body of your request: %v", err)))
		return
	}

	mock, closest := p.findMatchingMock(requestBody, r)
	if mock == nil {
		writeOpenAIError(w, resolvedError{
			status: http.StatusNotFound, errType: "invalid_request_error", code: "mock_not_found",
			text: noMatchMessage("OpenAI Chat Completions", r, summarizeChatRequest(requestBody, rawMap), len(p.mocks), closest),
		})
		return
	}

	markMatched(r, mock.Name)

	if !sleepContext(r.Context(), mock.Delay.firstByte()) {
		return
	}

	if mock.Error != nil {
		writeOpenAIMockError(w, *mock.Error)
		return
	}

	response := fillChatCompletion(mock.Response, requestBody.Model)
	isStream, _ := rawMap["stream"].(bool)
	if isStream {
		p.handleStreamingResponse(w, r, response, streamIncludesUsage(rawMap), mock.StreamError, mock.Delay)
	} else {
		p.handleNonStreamingResponse(w, response)
	}
}

func writeOpenAIMockError(w http.ResponseWriter, mockError MockError) {
	resolved, err := resolveOpenAIError(mockError)
	if err != nil {
		writeOpenAIError(w, openAIInternalError(fmt.Sprintf("mockllm: invalid error in mock: %v", err)))
		return
	}
	writeOpenAIError(w, resolved)
}

// findMatchingMock returns the first mock that matches the request or, when
// none does, the evaluation of the one that came closest.
func (p *OpenAIProvider) findMatchingMock(request openai.ChatCompletionNewParams, r *http.Request) (*OpenAIMock, *mockEvaluation) {
	toolCallIDs := trailingChatToolCallIDs(request)
	evaluations := make([]mockEvaluation, len(p.mocks))
	for i, mock := range p.mocks {
		var checks []matchCheck
		if mock.Match.MatchType != "" || mock.Match.Message.GetRole() != nil {
			checks = append(checks, matchCheck{name: "message", ok: p.requestsMatch(mock.Match, request)})
		}
		checks = append(checks, headerChecks(mock.Match.Headers, r.Header)...)
		checks = append(checks, conversationChecks(r, mock.Match.ToolCallID, toolCallIDs, mock.Match.HasTools, len(request.Tools) > 0, mock.Match.Call)...)
		evaluations[i] = mockEvaluation{name: mock.Name, checks: checks}
	}
	index, closest := pickMock(evaluations)
	if index < 0 {
		return nil, closest
	}
	return &p.mocks[index], nil
}

// trailingChatToolCallIDs returns the ids of the tool results that end the
// conversation, which are the calls the request answers.
func trailingChatToolCallIDs(request openai.ChatCompletionNewParams) []string {
	var ids []string
	for i := len(request.Messages) - 1; i >= 0 && request.Messages[i].OfTool != nil; i-- {
		ids = append(ids, request.Messages[i].OfTool.ToolCallID)
	}
	return ids
}

func summarizeChatRequest(request openai.ChatCompletionNewParams, rawRequest map[string]any) string {
	stream, _ := rawRequest["stream"].(bool)
	summary := fmt.Sprintf("model %q, stream %t, %d messages", request.Model, stream, len(request.Messages))
	if len(request.Messages) == 0 {
		return summary
	}
	last := request.Messages[len(request.Messages)-1]
	role := "unknown"
	if r := last.GetRole(); r != nil {
		role = *r
	}
	summary += fmt.Sprintf(", last message role %q", role)
	if last.OfTool != nil {
		summary += fmt.Sprintf(" with tool_call_id %q", last.OfTool.ToolCallID)
	}
	if text, ok := last.GetContent().AsAny().(*string); ok && text != nil {
		summary += " and content " + quote(*text)
	}
	return summary
}

// requestsMatch checks if two requests are equivalent
func (p *OpenAIProvider) requestsMatch(expected OpenAIRequestMatch, actual openai.ChatCompletionNewParams) bool {
	// Simple deep equal comparison for now
	// In the future, we could add more sophisticated matching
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
		// Check if the last message contains the expected message
		if len(actual.Messages) == 0 {
			return false
		}
		lastMessage := actual.Messages[len(actual.Messages)-1]
		if *lastMessage.GetRole() != *expected.Message.GetRole() {
			return false
		}
		strExpected, ok := expected.Message.GetContent().AsAny().(*string)
		if !ok {
			return false
		}
		strActual, ok := lastMessage.GetContent().AsAny().(*string)
		if !ok {
			return false
		}
		return strings.Contains(*strActual, *strExpected)
	default:
		return false
	}
}

// handleNonStreamingResponse sends a JSON response
func (p *OpenAIProvider) handleNonStreamingResponse(w http.ResponseWriter, response openai.ChatCompletion) {
	writeJSONResponse(w, writeOpenAIError, response, chatOptionalStrings...)
}

// handleStreamingResponse streams the configured response as Chat Completions
// chunks. A stream error cuts the connection, as a dropped OpenAI stream does.
func (p *OpenAIProvider) handleStreamingResponse(w http.ResponseWriter, r *http.Request, response openai.ChatCompletion, includeUsage bool, streamError *StreamError, delay *Delay) {
	events, err := buildChatCompletionStream(response, includeUsage)
	if err != nil {
		writeOpenAIError(w, openAIInternalError(fmt.Sprintf("mockllm: invalid streaming response in mock: %v", err)))
		return
	}
	var failure *sseFailure
	if streamError != nil {
		failure = &sseFailure{afterEvents: streamError.AfterChunks}
	}
	writeSSE(w, r, events, failure, delay.betweenChunks())
}

func streamIncludesUsage(rawRequest map[string]any) bool {
	options, _ := rawRequest["stream_options"].(map[string]any)
	includeUsage, _ := options["include_usage"].(bool)
	return includeUsage
}
