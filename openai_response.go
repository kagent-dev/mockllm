package mockllm

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"

	"github.com/openai/openai-go/v3/responses"
)

// OpenAIResponseProvider handles OpenAI Responses API request/response mocking
type OpenAIResponseProvider struct {
	mocks []OpenAIResponseMock
}

// NewOpenAIResponseProvider creates a new OpenAI Responses API provider with the given mocks
func NewOpenAIResponseProvider(mocks []OpenAIResponseMock) *OpenAIResponseProvider {
	return &OpenAIResponseProvider{
		mocks: mocks,
	}
}

// Handle processes an OpenAI Responses API request
func (p *OpenAIResponseProvider) Handle(w http.ResponseWriter, r *http.Request) {
	// Parse request body to check for stream
	bodyBytes, err := io.ReadAll(r.Body)
	if err != nil {
		writeOpenAIError(w, openAIInvalidRequest(fmt.Sprintf("Failed to read body: %v", err)))
		return
	}
	r.Body = io.NopCloser(bytes.NewBuffer(bodyBytes))

	// Check for stream: true in raw JSON
	// ResponseNewParams type also does not contain streaming field like ChatCompletionNewParams
	var rawMap map[string]interface{}
	if err := json.Unmarshal(bodyBytes, &rawMap); err != nil {
		writeOpenAIError(w, openAIInvalidRequest(fmt.Sprintf("We could not parse the JSON body of your request: %v", err)))
		return
	}

	// Patch input items to add "type" field if missing
	// This works around upstream SDK bug: https://github.com/openai/openai-go/issues/465
	patchResponseInputType(rawMap)

	// Re-marshal the patched JSON
	patchedBytes, err := json.Marshal(rawMap)
	if err != nil {
		writeOpenAIError(w, openAIInternalError(fmt.Sprintf("Failed to marshal patched request: %v", err)))
		return
	}

	// Parse the patched request into SDK type
	var requestBody responses.ResponseNewParams
	if err := json.Unmarshal(patchedBytes, &requestBody); err != nil {
		writeOpenAIError(w, openAIInvalidRequest(fmt.Sprintf("We could not parse the JSON body of your request: %v", err)))
		return
	}

	mock, closest := p.findMatchingResponseMock(requestBody, rawMap, r)
	if mock == nil {
		writeOpenAIError(w, resolvedError{
			status: http.StatusNotFound, errType: "invalid_request_error", code: "mock_not_found",
			text: noMatchMessage("OpenAI Responses", r, summarizeResponsesRequest(rawMap), len(p.mocks), closest),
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

	requestModel, _ := rawMap["model"].(string)
	response := fillResponse(mock.Response, requestModel)
	isStream, _ := rawMap["stream"].(bool)
	if isStream {
		p.handleResponsesStreamingResponse(w, r, response, mock.StreamError, mock.Delay)
	} else {
		p.handleNonStreamingResponse(w, response)
	}
}

func summarizeResponsesRequest(rawRequest map[string]any) string {
	stream, _ := rawRequest["stream"].(bool)
	summary := fmt.Sprintf("model %q, stream %t", rawRequest["model"], stream)
	switch input := rawRequest["input"].(type) {
	case string:
		summary += ", input " + quote(input)
	case []any:
		summary += fmt.Sprintf(", %d input items", len(input))
		if len(input) > 0 {
			last, _ := json.Marshal(input[len(input)-1])
			summary += ", last item " + quote(string(last))
		}
	}
	return summary
}

// patchResponseInputType adds "type": "message" to input items that are missing it
// This is necessary since without this type field, the SDK will not be able to unmarshal the input into the ResponseNewParams type
func patchResponseInputType(rawMap map[string]interface{}) {
	input, ok := rawMap["input"]
	if !ok {
		return
	}

	inputList, ok := input.([]interface{})
	if !ok {
		return
	}

	for _, item := range inputList {
		itemMap, ok := item.(map[string]interface{})
		if !ok {
			continue
		}
		// Add type field if missing and item looks like a message (has role and content)
		if _, hasType := itemMap["type"]; !hasType {
			if _, hasRole := itemMap["role"]; hasRole {
				if _, hasContent := itemMap["content"]; hasContent {
					itemMap["type"] = "message"
				}
			}
		}
	}
}

// findMatchingResponseMock returns the first mock that matches the request
// or, when none does, the evaluation of the one that came closest.
func (p *OpenAIResponseProvider) findMatchingResponseMock(request responses.ResponseNewParams, rawRequest map[string]any, r *http.Request) (*OpenAIResponseMock, *mockEvaluation) {
	callIDs := trailingFunctionCallOutputIDs(rawRequest)
	tools, _ := rawRequest["tools"].([]any)
	evaluations := make([]mockEvaluation, len(p.mocks))
	for i, mock := range p.mocks {
		var checks []matchCheck
		if mock.Match.MatchType != "" || mock.Match.Input.OfString.Valid() || len(mock.Match.Input.OfInputItemList) > 0 {
			checks = append(checks, matchCheck{name: "input", ok: p.responseRequestsMatch(mock.Match, request)})
		}
		checks = append(checks, headerChecks(mock.Match.Headers, r.Header)...)
		checks = append(checks, conversationChecks(r, mock.Match.ToolCallID, callIDs, mock.Match.HasTools, len(tools) > 0, mock.Match.Call)...)
		evaluations[i] = mockEvaluation{name: mock.Name, checks: checks}
	}
	index, closest := pickMock(evaluations)
	if index < 0 {
		return nil, closest
	}
	return &p.mocks[index], nil
}

// trailingFunctionCallOutputIDs returns the call ids of the function call
// outputs that end the input list, which are the calls the request answers.
func trailingFunctionCallOutputIDs(rawRequest map[string]any) []string {
	input, _ := rawRequest["input"].([]any)
	var ids []string
	for i := len(input) - 1; i >= 0; i-- {
		item, _ := input[i].(map[string]any)
		if item["type"] != "function_call_output" {
			break
		}
		if callID, ok := item["call_id"].(string); ok {
			ids = append(ids, callID)
		}
	}
	return ids
}

// responseRequestsMatch checks if two Responses API requests are equivalent
func (p *OpenAIResponseProvider) responseRequestsMatch(expected OpenAIResponseRequestMatch, actual responses.ResponseNewParams) bool {
	switch expected.MatchType {
	case MatchTypeExact:
		// Check if Input fields match exactly using JSON comparison
		jsonExpected, err := json.Marshal(expected.Input)
		if err != nil {
			return false
		}
		jsonActual, err := json.Marshal(actual.Input)
		if err != nil {
			return false
		}
		return bytes.Equal(jsonExpected, jsonActual)
	case MatchTypeContains:
		// Input is a union type, either OfString or OfInputItemList will be set
		// Check if expected is OfString
		if expected.Input.OfString.Valid() {
			// Expected is a string, check if actual contains it
			if actual.Input.OfString.Valid() {
				// Both are strings, do simple contains check
				return strings.Contains(actual.Input.OfString.Value, expected.Input.OfString.Value)
			}

			// Some agent frameworks like OpenAI Agents SDK will format the user input as a list of messages to be compatible with Chat Completion API
			// Therefore we also need to match a string against the last message in the input (similar to chat completion matching)
			if len(actual.Input.OfInputItemList) > 0 {
				lastItem := actual.Input.OfInputItemList[len(actual.Input.OfInputItemList)-1]
				actualBytes, err := json.Marshal(lastItem)
				if err == nil {
					return strings.Contains(string(actualBytes), expected.Input.OfString.Value)
				}
			}

			return false
		}

		// Check if expected is OfInputItemList and non empty
		expectedBytes, err := json.Marshal(expected.Input.OfInputItemList)
		if err == nil && len(expectedBytes) > 0 && string(expectedBytes) != "null" && string(expectedBytes) != "{}" {
			actualBytes, err := json.Marshal(actual.Input.OfInputItemList)
			if err != nil || len(actualBytes) == 0 || string(actualBytes) == "null" || string(actualBytes) == "{}" {
				return false
			}
			// For contains matching on item lists, check if the actual JSON contains the expected JSON
			// Ideally we would use a deep equal comparison, but ResponseInputParam is another union type so it will be complex
			return strings.Contains(string(actualBytes), string(expectedBytes))
		}

		// Neither field is set in expected, cannot match
		return false
	default:
		return false
	}
}

// handleNonStreamingResponse sends a JSON response
func (p *OpenAIResponseProvider) handleNonStreamingResponse(w http.ResponseWriter, response responses.Response) {
	writeJSONResponse(w, writeOpenAIError, response, responsesOptionalStrings...)
}

// handleResponsesStreamingResponse sends a streaming SSE response for
// Responses API. A stream error ends the stream with an error event before
// response.completed.
func (p *OpenAIResponseProvider) handleResponsesStreamingResponse(w http.ResponseWriter, r *http.Request, response responses.Response, streamError *StreamError, delay *Delay) {
	built, err := buildResponseStream(response)
	if err != nil {
		writeOpenAIError(w, openAIInternalError(fmt.Sprintf("Invalid streaming response fixture: %v", err)))
		return
	}

	events := make([]sseEvent, 0, len(built)+1)
	for _, event := range built {
		events = append(events, sseEvent{name: event.eventType, data: event.data})
	}
	events = append(events, sseEvent{data: []byte("[DONE]")})

	var failure *sseFailure
	if streamError != nil {
		mockError := MockError{Kind: ErrorKindServerError}
		if streamError.Error != nil {
			mockError = *streamError.Error
		}
		resolved, err := resolveOpenAIError(mockError)
		if err != nil {
			writeOpenAIError(w, openAIInternalError(fmt.Sprintf("mockllm: invalid stream error in mock: %v", err)))
			return
		}
		// The last two events are response.completed and [DONE].
		after := max(0, min(streamError.AfterChunks, len(events)-2))
		data, _ := json.Marshal(map[string]any{
			"type": "error", "sequence_number": after,
			"code": nullIfEmpty(resolved.code), "message": resolved.text, "param": nullIfEmpty(resolved.param),
		})
		failure = &sseFailure{afterEvents: after, event: &sseEvent{name: "error", data: data}}
	}
	writeSSE(w, r, events, failure, delay.betweenChunks())
}

// streamEvent separates semantic event construction from SSE framing.
type streamEvent struct {
	eventType string
	data      json.RawMessage
}

type outputItemStreamPayload struct {
	Type           string `json:"type"`
	SequenceNumber int64  `json:"sequence_number"`
	OutputIndex    int64  `json:"output_index"`
	Item           any    `json:"item"`
}

type contentPartStreamPayload struct {
	Type           string `json:"type"`
	SequenceNumber int64  `json:"sequence_number"`
	ItemID         string `json:"item_id"`
	OutputIndex    int64  `json:"output_index"`
	ContentIndex   int64  `json:"content_index"`
	Part           any    `json:"part"`
}

type messageStreamItem struct {
	ID      string `json:"id"`
	Type    string `json:"type"`
	Status  string `json:"status"`
	Role    string `json:"role"`
	Content any    `json:"content"`
}

type functionCallStreamItem struct {
	ID        string `json:"id"`
	Type      string `json:"type"`
	Status    string `json:"status"`
	CallID    string `json:"call_id"`
	Name      string `json:"name"`
	Namespace string `json:"namespace,omitempty"`
	Arguments string `json:"arguments"`
}

// Keep the function name in the stream even when the SDK event type omits it.
type functionCallArgumentsDoneStreamPayload struct {
	Type           string `json:"type"`
	SequenceNumber int64  `json:"sequence_number"`
	ItemID         string `json:"item_id"`
	OutputIndex    int64  `json:"output_index"`
	Arguments      string `json:"arguments"`
	Name           string `json:"name"`
}

type outputTextStreamPart struct {
	Type        string                                        `json:"type"`
	Text        string                                        `json:"text"`
	Annotations []responses.ResponseOutputTextAnnotationUnion `json:"annotations"`
	Logprobs    []responses.ResponseOutputTextLogprob         `json:"logprobs,omitempty"`
}

// buildResponseStream translates one final Responses API fixture into the
// lifecycle events emitted by the real streaming API. It never changes response.
func buildResponseStream(response responses.Response) ([]streamEvent, error) {
	if response.ID == "" {
		return nil, fmt.Errorf("response id is required")
	}

	inProgress, err := toJSONObject(response)
	if err != nil {
		return nil, fmt.Errorf("marshal response snapshot: %w", err)
	}
	inProgress["status"] = string(responses.ResponseStatusInProgress)
	inProgress["output"] = []any{}
	// Usage is only known once the response completes.
	inProgress["usage"] = nil

	completed := response
	completed.Status = responses.ResponseStatusCompleted

	sequence := int64(0)
	events := make([]streamEvent, 0)
	add := func(eventType string, payload any) error {
		data, err := json.Marshal(payload)
		if err != nil {
			return fmt.Errorf("marshal %s: %w", eventType, err)
		}
		events = append(events, streamEvent{eventType: eventType, data: data})
		sequence++
		return nil
	}

	for _, eventType := range []string{"response.created", "response.in_progress"} {
		if err := add(eventType, map[string]any{"type": eventType, "sequence_number": sequence, "response": inProgress}); err != nil {
			return nil, err
		}
	}

	for outputIndex, outputItem := range response.Output {
		switch outputItem.Type {
		case "message":
			message := outputItem.AsMessage()
			if message.ID == "" {
				return nil, fmt.Errorf("output[%d] message id is required", outputIndex)
			}
			for contentIndex, contentItem := range message.Content {
				if contentItem.Type != "output_text" {
					return nil, fmt.Errorf("output[%d].content[%d] type %q is unsupported", outputIndex, contentIndex, contentItem.Type)
				}
			}

			addedItem := messageStreamItem{ID: message.ID, Type: "message", Status: "in_progress", Role: "assistant", Content: []any{}}
			if err := add("response.output_item.added", outputItemStreamPayload{Type: "response.output_item.added", SequenceNumber: sequence, OutputIndex: int64(outputIndex), Item: addedItem}); err != nil {
				return nil, err
			}

			for contentIndex, contentItem := range message.Content {
				content := contentItem.AsOutputText()
				addedPart := outputTextStreamPart{Type: "output_text", Text: "", Annotations: []responses.ResponseOutputTextAnnotationUnion{}}
				if err := add("response.content_part.added", contentPartStreamPayload{Type: "response.content_part.added", SequenceNumber: sequence, ItemID: message.ID, OutputIndex: int64(outputIndex), ContentIndex: int64(contentIndex), Part: addedPart}); err != nil {
					return nil, err
				}
				for _, fragment := range textDeltaFragments(content.Text) {
					if err := add("response.output_text.delta", responses.ResponseTextDeltaEvent{SequenceNumber: sequence, ItemID: message.ID, OutputIndex: int64(outputIndex), ContentIndex: int64(contentIndex), Delta: fragment, Logprobs: []responses.ResponseTextDeltaEventLogprob{}}); err != nil {
						return nil, err
					}
				}
				if err := add("response.output_text.done", responses.ResponseTextDoneEvent{SequenceNumber: sequence, ItemID: message.ID, OutputIndex: int64(outputIndex), ContentIndex: int64(contentIndex), Text: content.Text, Logprobs: []responses.ResponseTextDoneEventLogprob{}}); err != nil {
					return nil, err
				}
				donePart := outputTextStreamPart{Type: "output_text", Text: content.Text, Annotations: content.Annotations, Logprobs: content.Logprobs}
				if err := add("response.content_part.done", contentPartStreamPayload{Type: "response.content_part.done", SequenceNumber: sequence, ItemID: message.ID, OutputIndex: int64(outputIndex), ContentIndex: int64(contentIndex), Part: donePart}); err != nil {
					return nil, err
				}
			}

			doneItem := messageStreamItem{ID: message.ID, Type: "message", Status: "completed", Role: "assistant", Content: message.Content}
			if err := add("response.output_item.done", outputItemStreamPayload{Type: "response.output_item.done", SequenceNumber: sequence, OutputIndex: int64(outputIndex), Item: doneItem}); err != nil {
				return nil, err
			}

		case "function_call":
			functionCall := outputItem.AsFunctionCall()
			var rawFunctionCall struct {
				Namespace string `json:"namespace"`
			}
			if err := json.Unmarshal([]byte(outputItem.RawJSON()), &rawFunctionCall); err != nil {
				return nil, fmt.Errorf("decode output[%d] function call: %w", outputIndex, err)
			}
			if functionCall.ID == "" {
				return nil, fmt.Errorf("output[%d] function call id is required", outputIndex)
			}
			if functionCall.CallID == "" || functionCall.Name == "" {
				return nil, fmt.Errorf("output[%d] function call requires call_id and name", outputIndex)
			}
			if !json.Valid([]byte(functionCall.Arguments)) {
				return nil, fmt.Errorf("output[%d] function call arguments must be valid JSON", outputIndex)
			}

			addedItem := functionCallStreamItem{ID: functionCall.ID, Type: "function_call", Status: "in_progress", CallID: functionCall.CallID, Name: functionCall.Name, Namespace: rawFunctionCall.Namespace, Arguments: ""}
			if err := add("response.output_item.added", outputItemStreamPayload{Type: "response.output_item.added", SequenceNumber: sequence, OutputIndex: int64(outputIndex), Item: addedItem}); err != nil {
				return nil, err
			}
			for _, fragment := range splitRunes(functionCall.Arguments, argumentFragmentRunes) {
				if err := add("response.function_call_arguments.delta", responses.ResponseFunctionCallArgumentsDeltaEvent{SequenceNumber: sequence, ItemID: functionCall.ID, OutputIndex: int64(outputIndex), Delta: fragment}); err != nil {
					return nil, err
				}
			}
			if err := add("response.function_call_arguments.done", functionCallArgumentsDoneStreamPayload{Type: "response.function_call_arguments.done", SequenceNumber: sequence, ItemID: functionCall.ID, OutputIndex: int64(outputIndex), Arguments: functionCall.Arguments, Name: functionCall.Name}); err != nil {
				return nil, err
			}
			doneItem := functionCallStreamItem{ID: functionCall.ID, Type: "function_call", Status: "completed", CallID: functionCall.CallID, Name: functionCall.Name, Namespace: rawFunctionCall.Namespace, Arguments: functionCall.Arguments}
			if err := add("response.output_item.done", outputItemStreamPayload{Type: "response.output_item.done", SequenceNumber: sequence, OutputIndex: int64(outputIndex), Item: doneItem}); err != nil {
				return nil, err
			}

		case "tool_search_call":
			rawToolSearchCall := json.RawMessage(outputItem.RawJSON())
			var toolSearchCall struct {
				ID     string `json:"id"`
				CallID string `json:"call_id"`
			}
			if err := json.Unmarshal(rawToolSearchCall, &toolSearchCall); err != nil {
				return nil, fmt.Errorf("decode output[%d] tool search call: %w", outputIndex, err)
			}
			if toolSearchCall.ID == "" || toolSearchCall.CallID == "" {
				return nil, fmt.Errorf("output[%d] tool search call requires id and call_id", outputIndex)
			}
			if err := add("response.output_item.done", outputItemStreamPayload{Type: "response.output_item.done", SequenceNumber: sequence, OutputIndex: int64(outputIndex), Item: rawToolSearchCall}); err != nil {
				return nil, err
			}

		default:
			return nil, fmt.Errorf("output[%d] type %q is unsupported for streaming", outputIndex, outputItem.Type)
		}
	}

	if err := add("response.completed", responses.ResponseCompletedEvent{SequenceNumber: sequence, Response: completed}); err != nil {
		return nil, err
	}
	return events, nil
}

// textDeltaFragments splits output text on word boundaries. Empty text still
// gets one empty delta so that every content part has a delta event.
func textDeltaFragments(text string) []string {
	if fragments := splitWords(text); len(fragments) > 0 {
		return fragments
	}
	return []string{""}
}
