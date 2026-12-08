package mockllm

import (
	"crypto/rand"
	"encoding/json"
	"fmt"
	"net/http"
	"strconv"
)

// ErrorKind names a failure that mockllm knows how to script for each provider.
type ErrorKind string

const (
	// ErrorKindRateLimit is a 429 rate-limit error.
	ErrorKindRateLimit ErrorKind = "rate_limit"
	// ErrorKindContextLengthExceeded is a 400 error for a prompt longer than the context window.
	ErrorKindContextLengthExceeded ErrorKind = "context_length_exceeded"
	// ErrorKindAuthentication is a 401 error for a bad API key.
	ErrorKindAuthentication ErrorKind = "authentication"
	// ErrorKindServerError is a 500 internal error.
	ErrorKindServerError ErrorKind = "server_error"
	// ErrorKindOverloaded is Anthropic's 529 overloaded_error and OpenAI's 503 server_is_overloaded.
	ErrorKindOverloaded ErrorKind = "overloaded"
)

// MockError scripts an error response. Kind fills in the provider's status,
// type, code and message; any other field set here overrides that default. A
// MockError without Kind must set at least Status.
type MockError struct {
	Kind    ErrorKind `json:"kind,omitempty"`
	Status  int       `json:"status,omitempty"`
	Type    string    `json:"type,omitempty"`
	Code    string    `json:"code,omitempty"`  // OpenAI only
	Param   string    `json:"param,omitempty"` // OpenAI only
	Message string    `json:"message,omitempty"`
	// RetryAfter sets the retry-after header, in seconds.
	RetryAfter int `json:"retry_after,omitempty"`
	// Headers are added to the error response, for example x-should-retry or
	// x-ratelimit-remaining-requests.
	Headers map[string]string `json:"headers,omitempty"`
}

// StreamError makes a streaming response fail part way. The stream sends the
// first AfterChunks events of the configured response, then fails: OpenAI
// Chat Completions cuts the connection, Anthropic sends an error event and the
// Responses API sends an error event. The stream always fails before its last
// event, however large AfterChunks is. Non-streaming requests ignore it.
type StreamError struct {
	AfterChunks int `json:"after_chunks"`
	// Error is the error the event reports. Anthropic defaults to
	// overloaded_error and the Responses API to server_error. OpenAI Chat
	// Completions ignores it.
	Error *MockError `json:"error,omitempty"`
}

type resolvedError struct {
	status                     int
	errType, code, param, text string
	headers                    map[string]string
}

var openAIErrorDefaults = map[ErrorKind]resolvedError{
	ErrorKindRateLimit: {
		status: http.StatusTooManyRequests, errType: "requests", code: "rate_limit_exceeded",
		text: "Rate limit reached for requests per min (RPM). Please try again later.",
	},
	ErrorKindContextLengthExceeded: {
		status: http.StatusBadRequest, errType: "invalid_request_error", code: "context_length_exceeded", param: "messages",
		text: "This model's maximum context length is 128000 tokens. However, your messages resulted in 130000 tokens. Please reduce the length of the messages.",
	},
	ErrorKindAuthentication: {
		status: http.StatusUnauthorized, errType: "invalid_request_error", code: "invalid_api_key",
		text: "Incorrect API key provided. You can find your API key at https://platform.openai.com/account/api-keys.",
	},
	ErrorKindServerError: {
		status: http.StatusInternalServerError, errType: "server_error",
		text: "The server had an error while processing your request. Sorry about that!",
	},
	ErrorKindOverloaded: {
		status: http.StatusServiceUnavailable, errType: "service_unavailable_error", code: "server_is_overloaded",
		text: "The server is overloaded or not ready yet.",
	},
}

var anthropicErrorDefaults = map[ErrorKind]resolvedError{
	ErrorKindRateLimit: {
		status: http.StatusTooManyRequests, errType: "rate_limit_error",
		text: "This request would exceed the rate limit for your organization. Please try again later.",
	},
	ErrorKindContextLengthExceeded: {
		status: http.StatusBadRequest, errType: "invalid_request_error",
		text: "prompt is too long: 210000 tokens > 200000 maximum",
	},
	ErrorKindAuthentication: {
		status: http.StatusUnauthorized, errType: "authentication_error", text: "invalid x-api-key",
	},
	ErrorKindServerError: {
		status: http.StatusInternalServerError, errType: "api_error", text: "Internal server error",
	},
	ErrorKindOverloaded: {
		status: 529, errType: "overloaded_error", text: "Overloaded",
	},
}

// anthropicErrorTypes maps statuses to Anthropic's error types, for a scripted
// error that sets a status but no type.
var anthropicErrorTypes = map[int]string{
	400: "invalid_request_error", 401: "authentication_error", 402: "billing_error",
	403: "permission_error", 404: "not_found_error", 409: "conflict_error",
	413: "request_too_large", 429: "rate_limit_error", 500: "api_error",
	504: "timeout_error", 529: "overloaded_error",
}

func resolveError(e MockError, defaults map[ErrorKind]resolvedError, fallback resolvedError) (resolvedError, error) {
	resolved := fallback
	if e.Kind != "" {
		known, ok := defaults[e.Kind]
		if !ok {
			return resolvedError{}, fmt.Errorf("unknown error kind %q", e.Kind)
		}
		resolved = known
	}
	if e.Status != 0 {
		resolved.status = e.Status
	}
	if e.Type != "" {
		resolved.errType = e.Type
	}
	if e.Code != "" {
		resolved.code = e.Code
	}
	if e.Param != "" {
		resolved.param = e.Param
	}
	if e.Message != "" {
		resolved.text = e.Message
	}
	if resolved.status == 0 {
		return resolvedError{}, fmt.Errorf("error needs a kind or a status")
	}
	resolved.headers = map[string]string{}
	for name, value := range e.Headers {
		resolved.headers[name] = value
	}
	if e.RetryAfter > 0 {
		resolved.headers["retry-after"] = strconv.Itoa(e.RetryAfter)
	}
	return resolved, nil
}

func resolveOpenAIError(e MockError) (resolvedError, error) {
	return resolveError(e, openAIErrorDefaults, resolvedError{errType: "invalid_request_error", text: "mockllm scripted error"})
}

func resolveAnthropicError(e MockError) (resolvedError, error) {
	resolved, err := resolveError(e, anthropicErrorDefaults, resolvedError{text: "mockllm scripted error"})
	if err == nil && resolved.errType == "" {
		resolved.errType = anthropicErrorTypes[resolved.status]
		if resolved.errType == "" {
			resolved.errType = "api_error"
		}
	}
	return resolved, err
}

// writeOpenAIError writes {"error": {...}} as the OpenAI API does.
func writeOpenAIError(w http.ResponseWriter, e resolvedError) {
	writeJSONError(w, e, map[string]any{"error": openAIErrorObject(e)})
}

func openAIErrorObject(e resolvedError) map[string]any {
	return map[string]any{
		"message": e.text,
		"type":    e.errType,
		"param":   nullIfEmpty(e.param),
		"code":    nullIfEmpty(e.code),
	}
}

// writeAnthropicError writes {"type": "error", "error": {...}, "request_id": ...}
// as the Anthropic API does.
func writeAnthropicError(w http.ResponseWriter, e resolvedError) {
	writeJSONError(w, e, map[string]any{
		"type":       "error",
		"error":      map[string]any{"type": e.errType, "message": e.text},
		"request_id": w.Header().Get(anthropicRequestIDHeader),
	})
}

func writeJSONError(w http.ResponseWriter, e resolvedError, body any) {
	for name, value := range e.headers {
		w.Header().Set(name, value)
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(e.status)
	_ = json.NewEncoder(w).Encode(body)
}

func writeOpenAIMockError(w http.ResponseWriter, mockError MockError) {
	resolved, err := resolveOpenAIError(mockError)
	if err != nil {
		writeOpenAIError(w, openAIInternalError(fmt.Sprintf("mockllm: invalid error in mock: %v", err)))
		return
	}
	writeOpenAIError(w, resolved)
}

func writeAnthropicMockError(w http.ResponseWriter, mockError MockError) {
	resolved, err := resolveAnthropicError(mockError)
	if err != nil {
		writeAnthropicError(w, anthropicInternalError(fmt.Sprintf("mockllm: invalid error in mock: %v", err)))
		return
	}
	writeAnthropicError(w, resolved)
}

// resolveStreamError resolves the error a failing stream reports, which is
// defaultKind unless the mock sets one.
func resolveStreamError(streamError StreamError, defaultKind ErrorKind, resolve func(MockError) (resolvedError, error)) (resolvedError, error) {
	if streamError.Error != nil {
		return resolve(*streamError.Error)
	}
	return resolve(MockError{Kind: defaultKind})
}

func openAIInvalidRequest(message string) resolvedError {
	return resolvedError{status: http.StatusBadRequest, errType: "invalid_request_error", text: message}
}

func openAIInternalError(message string) resolvedError {
	return resolvedError{status: http.StatusInternalServerError, errType: "server_error", text: message}
}

func anthropicInvalidRequest(message string) resolvedError {
	return resolvedError{status: http.StatusBadRequest, errType: "invalid_request_error", text: message}
}

func anthropicInternalError(message string) resolvedError {
	return resolvedError{status: http.StatusInternalServerError, errType: "api_error", text: message}
}

const (
	openAIRequestIDHeader    = "x-request-id"
	anthropicRequestIDHeader = "request-id"
)

const base62 = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"

func randomString(alphabet string, n int) string {
	buf := make([]byte, n)
	_, _ = rand.Read(buf)
	for i, b := range buf {
		buf[i] = alphabet[int(b)%len(alphabet)]
	}
	return string(buf)
}

// withRequestID gives every response the request id header its provider sends.
func withRequestID(header string, generate func() string, next http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set(header, generate())
		next(w, r)
	}
}

func newOpenAIRequestID() string {
	return "req_" + randomString("0123456789abcdef", 32)
}

func newAnthropicRequestID() string {
	return "req_011C" + randomString(base62, 20)
}
