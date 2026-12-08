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

// OpenAIEmbeddingProvider handles OpenAI Embeddings API request/response mocking
type OpenAIEmbeddingProvider struct {
	mocks []OpenAIEmbeddingMock
}

// NewOpenAIEmbeddingProvider creates a new provider with the given mocks
func NewOpenAIEmbeddingProvider(mocks []OpenAIEmbeddingMock) *OpenAIEmbeddingProvider {
	return &OpenAIEmbeddingProvider{
		mocks: mocks,
	}
}

// Handle processes an OpenAI embeddings request
func (p *OpenAIEmbeddingProvider) Handle(w http.ResponseWriter, r *http.Request) {
	bodyBytes, err := io.ReadAll(r.Body)
	if err != nil {
		writeOpenAIError(w, openAIInvalidRequest(fmt.Sprintf("Failed to read body: %v", err)))
		return
	}
	r.Body = io.NopCloser(bytes.NewBuffer(bodyBytes))

	var requestBody openai.EmbeddingNewParams
	if err := json.NewDecoder(bytes.NewBuffer(bodyBytes)).Decode(&requestBody); err != nil {
		writeOpenAIError(w, openAIInvalidRequest(fmt.Sprintf("We could not parse the JSON body of your request: %v", err)))
		return
	}

	mock, closest := p.findMatchingMock(requestBody, r.Header)
	if mock == nil {
		input, _ := json.Marshal(requestBody.Input)
		request := fmt.Sprintf("model %q, input %s", requestBody.Model, quote(string(input)))
		writeOpenAIError(w, resolvedError{
			status: http.StatusNotFound, errType: "invalid_request_error", code: "mock_not_found",
			text: noMatchMessage("OpenAI Embeddings", r, request, len(p.mocks), closest),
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

	response := fillEmbedding(mock.Response, requestBody.Model)
	if requestBody.Dimensions.Value > 0 {
		newData := make([]openai.Embedding, len(response.Data))
		for i, data := range response.Data {
			newData[i] = data
			if int64(len(data.Embedding)) > requestBody.Dimensions.Value {
				newData[i].Embedding = data.Embedding[:requestBody.Dimensions.Value]
			}
		}
		response.Data = newData
	}

	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	_ = json.NewEncoder(w).Encode(response)
}

func (p *OpenAIEmbeddingProvider) findMatchingMock(request openai.EmbeddingNewParams, headers http.Header) (*OpenAIEmbeddingMock, *mockEvaluation) {
	evaluations := make([]mockEvaluation, len(p.mocks))
	for i, mock := range p.mocks {
		evaluations[i] = mockEvaluation{name: mock.Name, checks: append(
			[]matchCheck{{name: "input", ok: p.requestsMatch(mock.Match, request)}},
			headerChecks(mock.Match.Headers, headers)...,
		)}
	}
	index, closest := pickMock(evaluations)
	if index < 0 {
		return nil, closest
	}
	return &p.mocks[index], nil
}

func (p *OpenAIEmbeddingProvider) requestsMatch(expected OpenAIEmbeddingRequestMatch, actual openai.EmbeddingNewParams) bool {
	jsonExpected, err := json.Marshal(expected.Input)
	if err != nil {
		return false
	}
	jsonActual, err := json.Marshal(actual.Input)
	if err != nil {
		return false
	}

	switch expected.MatchType {
	case MatchTypeExact:
		return bytes.Equal(jsonExpected, jsonActual)
	case MatchTypeContains:
		strExp := strings.Trim(string(jsonExpected), `"`)
		return strings.Contains(string(jsonActual), strExp)
	default:
		return false
	}
}
