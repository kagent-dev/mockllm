package mockllm

import (
	"encoding/json"
	"net/http"
	"time"

	"github.com/anthropics/anthropic-sdk-go"
	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/responses"
)

// The fill* functions give a configured response the per-request metadata a
// real response always has, without overriding anything the mock sets: a
// fresh id, the requested model and the current time.

func fillChatCompletion(response openai.ChatCompletion, requestModel string) openai.ChatCompletion {
	if response.ID == "" {
		response.ID = "chatcmpl-" + randomString(base62, 29)
	}
	if response.Model == "" {
		response.Model = requestModel
	}
	if response.Created == 0 {
		response.Created = time.Now().Unix()
	}
	return response
}

func fillResponse(response responses.Response, requestModel string) responses.Response {
	if response.ID == "" {
		response.ID = "resp_" + randomString("0123456789abcdef", 48)
	}
	if response.Model == "" {
		response.Model = requestModel
	}
	if response.CreatedAt == 0 {
		response.CreatedAt = float64(time.Now().Unix())
	}
	return response
}

func fillAnthropicMessage(response anthropic.Message, requestModel anthropic.Model) anthropic.Message {
	if response.ID == "" {
		response.ID = "msg_01" + randomString(base62, 22)
	}
	if response.Model == "" {
		response.Model = requestModel
	}
	return response
}

func fillEmbedding(response openai.CreateEmbeddingResponse, requestModel string) openai.CreateEmbeddingResponse {
	if response.Model == "" {
		response.Model = requestModel
	}
	return response
}

// writeJSONResponse writes response with the given optional string fields as
// null when they are empty, so that a client does not record an empty
// service tier or fingerprint. Each path is a list of object keys.
func writeJSONResponse(w http.ResponseWriter, writeError func(http.ResponseWriter, resolvedError), response any, optionalStrings ...[]string) {
	body, err := toJSONObject(response)
	if err != nil {
		writeError(w, resolvedError{status: http.StatusInternalServerError, errType: "api_error", text: "mockllm: failed to encode response: " + err.Error()})
		return
	}
	for _, path := range optionalStrings {
		nullEmptyString(body, path)
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	_ = json.NewEncoder(w).Encode(body)
}

func nullEmptyString(object map[string]any, path []string) {
	for _, key := range path[:len(path)-1] {
		next, ok := object[key].(map[string]any)
		if !ok {
			return
		}
		object = next
	}
	last := path[len(path)-1]
	if value, ok := object[last].(string); ok && value == "" {
		object[last] = nil
	}
}

var (
	chatOptionalStrings      = [][]string{{"service_tier"}, {"system_fingerprint"}}
	responsesOptionalStrings = [][]string{{"service_tier"}}
	anthropicOptionalStrings = [][]string{{"usage", "service_tier"}}
)
