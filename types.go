package mockllm

import (
	"github.com/anthropics/anthropic-sdk-go"
	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/responses"
)

// Very simple mock configuration - just maps requests to responses using official SDK types

// Config holds all the mock responses
type Config struct {
	OpenAI           []OpenAIMock          `json:"openai,omitempty"`
	OpenAIResponse   []OpenAIResponseMock  `json:"openai_response,omitempty"`
	OpenAIEmbeddings []OpenAIEmbeddingMock `json:"openai_embeddings,omitempty"`
	Anthropic        []AnthropicMock       `json:"anthropic,omitempty"`
	// ListenAddr is the address to listen on. Defaults to 0.0.0.0:0 (any IP address and ephemeral port)
	ListenAddr string `json:"listen_addr,omitempty"`
}

type MatchType string

const (
	MatchTypeExact    MatchType = "exact"
	MatchTypeContains MatchType = "contains"
)

type HeaderMatch struct {
	Name      string    `json:"name"`                 // Header name (case-insensitive per HTTP spec)
	Value     string    `json:"value"`                // Value to match against
	MatchType MatchType `json:"match_type,omitempty"` // "exact" (default) or "contains"
}

type OpenAIRequestMatch struct {
	// MatchType and Message match the last message. Leave both empty to match
	// on the other criteria only.
	MatchType MatchType                              `json:"match_type"`
	Message   openai.ChatCompletionMessageParamUnion `json:"message"`
	Headers   []HeaderMatch                          `json:"headers,omitempty"`
	// ToolCallID matches when the request answers this tool call, that is,
	// when one of the tool results at the end of the conversation has this id.
	ToolCallID string `json:"tool_call_id,omitempty"`
	// HasTools matches on whether the request offers any tools.
	HasTools *bool `json:"has_tools,omitempty"`
	// Call matches the Nth request of a conversation.
	Call *CallMatch `json:"call,omitempty"`
}

// OpenAIMock maps an OpenAI request to a response using official SDK types
type OpenAIMock struct {
	Name     string                `json:"name"`     // identifier for this mock
	Match    OpenAIRequestMatch    `json:"match"`    // Match type and value
	Response openai.ChatCompletion `json:"response"` // OpenAI response to return (ChatCompletion or ChatCompletionChunk)
	// Error, when set, is returned instead of Response.
	Error *MockError `json:"error,omitempty"`
	// StreamError makes a streamed Response fail part way.
	StreamError *StreamError `json:"stream_error,omitempty"`
	// Delay adds fixed latency before the first byte and between stream events.
	Delay *Delay `json:"delay,omitempty"`
}

type OpenAIResponseRequestMatch struct {
	// MatchType and Input match the input. Leave both empty to match on the
	// other criteria only.
	MatchType MatchType                             `json:"match_type"`
	Input     responses.ResponseNewParamsInputUnion `json:"input"` // Input to match against (typically OfString)
	Headers   []HeaderMatch                         `json:"headers,omitempty"`
	// ToolCallID matches when the request answers this tool call, that is,
	// when one of the tool results at the end of the conversation has this id.
	ToolCallID string `json:"tool_call_id,omitempty"`
	// HasTools matches on whether the request offers any tools.
	HasTools *bool `json:"has_tools,omitempty"`
	// Call matches the Nth request of a conversation.
	Call *CallMatch `json:"call,omitempty"`
}

// OpenAIResponseMock maps an OpenAI Responses API request to a response using official SDK types
type OpenAIResponseMock struct {
	Name     string                     `json:"name"`     // identifier for this mock
	Match    OpenAIResponseRequestMatch `json:"match"`    // Match type and value
	Response responses.Response         `json:"response"` // OpenAI Responses API response to return
	// Error, when set, is returned instead of Response.
	Error *MockError `json:"error,omitempty"`
	// StreamError makes a streamed Response fail part way.
	StreamError *StreamError `json:"stream_error,omitempty"`
	// Delay adds fixed latency before the first byte and between stream events.
	Delay *Delay `json:"delay,omitempty"`
}

type AnthropicRequestMatch struct {
	// MatchType and Message match the last message. Leave both empty to match
	// on the other criteria only.
	MatchType      MatchType              `json:"match_type"`
	Message        anthropic.MessageParam `json:"message"`
	Headers        []HeaderMatch          `json:"headers,omitempty"`
	SystemContains []string               `json:"system_contains,omitempty"`
	ToolNames      []string               `json:"tool_names,omitempty"`
	// ToolCallID matches when the request answers this tool call, that is,
	// when one of the tool results at the end of the conversation has this id.
	ToolCallID string `json:"tool_call_id,omitempty"`
	// HasTools matches on whether the request offers any tools.
	HasTools *bool `json:"has_tools,omitempty"`
	// Call matches the Nth request of a conversation.
	Call *CallMatch `json:"call,omitempty"`
}

// AnthropicMock maps an Anthropic request to a response using official SDK types
type AnthropicMock struct {
	Name     string                `json:"name"`     // identifier for this mock
	Match    AnthropicRequestMatch `json:"match"`    // Match type and value
	Response anthropic.Message     `json:"response"` // Anthropic response to return (Message or streaming event)
	// Error, when set, is returned instead of Response.
	Error *MockError `json:"error,omitempty"`
	// StreamError makes a streamed Response fail part way.
	StreamError *StreamError `json:"stream_error,omitempty"`
	// Delay adds fixed latency before the first byte and between stream events.
	Delay *Delay `json:"delay,omitempty"`
}

type OpenAIEmbeddingRequestMatch struct {
	MatchType MatchType                           `json:"match_type"`
	Input     openai.EmbeddingNewParamsInputUnion `json:"input"`
	Headers   []HeaderMatch                       `json:"headers,omitempty"`
}

// OpenAIEmbeddingMock maps an OpenAI embeddings request to a response using official SDK types
type OpenAIEmbeddingMock struct {
	Name     string                         `json:"name"`     // identifier for this mock
	Match    OpenAIEmbeddingRequestMatch    `json:"match"`    // Match type and value
	Response openai.CreateEmbeddingResponse `json:"response"` // OpenAI embeddings response to return
	// Error, when set, is returned instead of Response.
	Error *MockError `json:"error,omitempty"`
	// Delay adds fixed latency before the first byte. BetweenChunksMS does not apply.
	Delay *Delay `json:"delay,omitempty"`
}
