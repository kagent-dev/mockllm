package mockllm_test

import (
	"encoding/json"
	"testing"

	"github.com/anthropics/anthropic-sdk-go"
	anthropicoption "github.com/anthropics/anthropic-sdk-go/option"
	"github.com/kagent-dev/mockllm"
	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/option"
	"github.com/openai/openai-go/v3/responses"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// chatMockMatching builds a chat mock from a match object and a reply text.
func chatMockMatching(t *testing.T, name, matchJSON, reply string) mockllm.OpenAIMock {
	t.Helper()
	var mock mockllm.OpenAIMock
	mockJSON := `{"name": "` + name + `", "match": ` + matchJSON + `, "response": {"id": "chatcmpl-` + name + `", "object": "chat.completion", "created": 1700000000, "model": "gpt-4o-mini",
		"choices": [{"index": 0, "message": {"role": "assistant", "content": "` + reply + `"}, "finish_reason": "stop"}]}}`
	require.NoError(t, json.Unmarshal([]byte(mockJSON), &mock))
	return mock
}

func toolRoundTrip(toolResults ...[2]string) openai.ChatCompletionNewParams {
	var calls []openai.ChatCompletionMessageToolCallUnionParam
	for _, result := range toolResults {
		calls = append(calls, openai.ChatCompletionMessageToolCallUnionParam{OfFunction: &openai.ChatCompletionMessageFunctionToolCallParam{
			ID: result[0], Function: openai.ChatCompletionMessageFunctionToolCallFunctionParam{Name: "lookup", Arguments: "{}"},
		}})
	}
	messages := []openai.ChatCompletionMessageParamUnion{
		openai.UserMessage("Whatever the user happened to say"),
		{OfAssistant: &openai.ChatCompletionAssistantMessageParam{ToolCalls: calls}},
	}
	for _, result := range toolResults {
		messages = append(messages, openai.ToolMessage(result[1], result[0]))
	}
	return openai.ChatCompletionNewParams{Model: "gpt-4o-mini", Messages: messages}
}

func TestMatchOptions(t *testing.T) {
	server, baseURL := startServer(t, mockllm.Config{
		OpenAI: []mockllm.OpenAIMock{
			chatMockMatching(t, "answers-paris", `{"tool_call_id": "call_paris"}`, "Paris answered"),
			chatMockMatching(t, "answers-tokyo", `{"tool_call_id": "call_tokyo"}`, "Tokyo answered"),
			chatMockMatching(t, "first-turn", `{"call": {"n": 1, "conversation_header": "X-Conversation-Id"}, "has_tools": true}`, "first turn"),
			chatMockMatching(t, "second-turn", `{"call": {"n": 2, "conversation_header": "X-Conversation-Id"}, "has_tools": true}`, "second turn"),
			chatMockMatching(t, "with-tools", `{"has_tools": true, "headers": [{"name": "X-Case", "value": "tools"}]}`, "tools offered"),
			chatMockMatching(t, "without-tools", `{"has_tools": false, "headers": [{"name": "X-Case", "value": "tools"}]}`, "no tools offered"),
			chatMockMatching(t, "by-field-1", `{"call": {"n": 1, "conversation_field": "metadata.session"}}`, "field call one"),
			chatMockMatching(t, "by-field-2", `{"call": {"n": 2, "conversation_field": "metadata.session"}}`, "field call two"),
		},
	})
	client := newTestOpenAIClient(baseURL)
	reply := func(t *testing.T, params openai.ChatCompletionNewParams, opts ...option.RequestOption) string {
		t.Helper()
		completion, err := client.Chat.Completions.New(t.Context(), params, opts...)
		require.NoError(t, err)
		return completion.Choices[0].Message.Content
	}
	weatherTool := []openai.ChatCompletionToolUnionParam{openai.ChatCompletionFunctionTool(openai.FunctionDefinitionParam{Name: "lookup"})}

	t.Run("Given mocks keyed by tool_call_id, when a tool result comes back, assert that the mock for that call matches whatever the prompt said", func(t *testing.T) {
		assert.Equal(t, "Paris answered", reply(t, toolRoundTrip([2]string{"call_paris", "18 degrees"})))
		assert.Equal(t, "Tokyo answered", reply(t, toolRoundTrip([2]string{"call_tokyo", "22:00"})))
	})

	t.Run("Given parallel tool results, when they come back together, assert that any trailing result can select the mock", func(t *testing.T) {
		assert.Equal(t, "Tokyo answered", reply(t, toolRoundTrip([2]string{"call_unknown", "x"}, [2]string{"call_tokyo", "22:00"})))
	})

	t.Run("Given a tool result earlier in the conversation, when a user message follows it, assert that tool_call_id no longer matches", func(t *testing.T) {
		params := toolRoundTrip([2]string{"call_paris", "18 degrees"})
		params.Messages = append(params.Messages, openai.UserMessage("thanks"))
		_, err := client.Chat.Completions.New(t.Context(), params)
		var apiErr *openai.Error
		require.ErrorAs(t, err, &apiErr)
		assert.Equal(t, 404, apiErr.StatusCode)
	})

	t.Run("Given mocks for has_tools true and false, when requests with and without tools arrive, assert that each gets its mock", func(t *testing.T) {
		withTools := chatRequest("anything")
		withTools.Tools = weatherTool
		header := option.WithHeader("X-Case", "tools")
		assert.Equal(t, "tools offered", reply(t, withTools, header))
		assert.Equal(t, "no tools offered", reply(t, chatRequest("anything"), header))
	})

	t.Run("Given mocks for the first and second call of a conversation, when two conversations interleave, assert that each counts its own calls", func(t *testing.T) {
		server.ResetRequests()
		params := chatRequest("same words every time")
		params.Tools = weatherTool
		conversationA := option.WithHeader("X-Conversation-Id", "a")
		conversationB := option.WithHeader("X-Conversation-Id", "b")

		assert.Equal(t, "first turn", reply(t, params, conversationA))
		assert.Equal(t, "first turn", reply(t, params, conversationB))
		assert.Equal(t, "second turn", reply(t, params, conversationA))
		assert.Equal(t, "second turn", reply(t, params, conversationB))

		_, err := client.Chat.Completions.New(t.Context(), params, conversationA)
		var apiErr *openai.Error
		require.ErrorAs(t, err, &apiErr)
		assert.Contains(t, apiErr.Message, `did not match call 1 (conversation header X-Conversation-Id; this request is call 3)`)
	})

	t.Run("Given a conversation keyed by a body field, when it is called twice, assert that the calls are counted by that field", func(t *testing.T) {
		server.ResetRequests()
		params := chatRequest("no tools here")
		params.Metadata = map[string]string{"session": "s-1"}
		assert.Equal(t, "field call one", reply(t, params))
		assert.Equal(t, "field call two", reply(t, params))
	})

	t.Run("Given a conversation that was counted, when the requests are reset, assert that the count starts again", func(t *testing.T) {
		params := chatRequest("no tools here")
		params.Metadata = map[string]string{"session": "s-reset"}
		assert.Equal(t, "field call one", reply(t, params))
		server.ResetRequests()
		assert.Equal(t, "field call one", reply(t, params))
	})
}

func TestMatchOptionsAcrossAPIs(t *testing.T) {
	var anthropicFirst, anthropicSecond, anthropicToolResult mockllm.AnthropicMock
	require.NoError(t, json.Unmarshal([]byte(`{"name": "first", "match": {"call": {"n": 1, "conversation_field": "metadata.user_id"}}, "response": `+anthropicOneToolResponse+`}`), &anthropicFirst))
	require.NoError(t, json.Unmarshal([]byte(`{"name": "second", "match": {"call": {"n": 2, "conversation_field": "metadata.user_id"}}, "response": `+anthropicTextResponse+`}`), &anthropicSecond))
	require.NoError(t, json.Unmarshal([]byte(`{"name": "tool-result", "match": {"tool_call_id": "toolu_01weather"}, "response": `+anthropicTextResponse+`}`), &anthropicToolResult))

	var responsesToolResult mockllm.OpenAIResponseMock
	require.NoError(t, json.Unmarshal([]byte(`{"name": "fc-result", "match": {"tool_call_id": "call_weather", "has_tools": false}, "response": `+responsesAnonymousResponse+`}`), &responsesToolResult))

	retrying := []mockllm.OpenAIMock{
		chatErrorMock(t, "retry me", `{"kind": "rate_limit", "headers": {"retry-after-ms": "10"}}`),
		chatMockMatching(t, "retry-succeeds", `{"call": {"n": 2, "conversation_header": "X-Test"}}`, "succeeded after retry"),
	}
	retrying[0].Match.Call = &mockllm.CallMatch{N: 1, ConversationHeader: "X-Test"}

	_, baseURL := startServer(t, mockllm.Config{
		Anthropic:      []mockllm.AnthropicMock{anthropicToolResult, anthropicFirst, anthropicSecond},
		OpenAIResponse: []mockllm.OpenAIResponseMock{responsesToolResult},
		OpenAI:         retrying,
	})

	t.Run("Given Anthropic mocks for the first and second call of a user, when the user calls twice, assert that the calls are told apart by metadata.user_id", func(t *testing.T) {
		client := newTestAnthropicClient(baseURL)
		params := anthropicRequest("identical prompt")
		params.Metadata = anthropic.MetadataParam{UserID: anthropic.String("user-42")}
		first, err := client.Messages.New(t.Context(), params)
		require.NoError(t, err)
		assert.Equal(t, "msg_01tool", first.ID)
		second, err := client.Messages.New(t.Context(), params)
		require.NoError(t, err)
		assert.Equal(t, "msg_01text", second.ID)
	})

	t.Run("Given an Anthropic mock keyed by tool_call_id, when the tool_result arrives, assert that it matches by tool_use_id", func(t *testing.T) {
		client := newTestAnthropicClient(baseURL)
		params := anthropicRequest("unused")
		params.Messages = append(params.Messages,
			anthropic.NewAssistantMessage(anthropic.NewToolUseBlock("toolu_01weather", map[string]any{"location": "Paris"}, "get_weather")),
			anthropic.NewUserMessage(anthropic.NewToolResultBlock("toolu_01weather", "18 degrees", false)),
		)
		message, err := client.Messages.New(t.Context(), params, anthropicoption.WithHeader("X-Unused", "1"))
		require.NoError(t, err)
		assert.Equal(t, "msg_01text", message.ID)
	})

	t.Run("Given a Responses mock keyed by tool_call_id, when a function_call_output ends the input, assert that it matches", func(t *testing.T) {
		client := newTestOpenAIClient(baseURL)
		output := responses.ResponseInputItemParamOfFunctionCallOutput("18 degrees")
		output.OfFunctionCallOutput.CallID = openai.String("call_weather")
		params := responses.ResponseNewParams{Model: "gpt-4.1", Input: responses.ResponseNewParamsInputUnion{OfInputItemList: responses.ResponseInputParam{
			responses.ResponseInputItemParamOfMessage("anything", responses.EasyInputMessageRoleUser),
			responses.ResponseInputItemParamOfFunctionCall(`{"location":"Paris"}`, "call_weather", "get_weather"),
			output,
		}}}
		response, err := client.Responses.New(t.Context(), params)
		require.NoError(t, err)
		assert.Equal(t, "Hi", response.OutputText())
	})

	t.Run("Given a first call that is rate limited and a second that succeeds, when the SDK retries, assert that the retry gets the response", func(t *testing.T) {
		client := openai.NewClient(option.WithBaseURL(baseURL+"/v1/"), option.WithAPIKey("test-key"), option.WithMaxRetries(1))
		completion, err := client.Chat.Completions.New(t.Context(), chatRequest("retry me"), option.WithHeader("X-Test", "retry"))
		require.NoError(t, err)
		assert.Equal(t, "succeeded after retry", completion.Choices[0].Message.Content)
	})
}
