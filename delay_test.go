package mockllm_test

import (
	"context"
	"testing"
	"time"

	"github.com/kagent-dev/mockllm"
	"github.com/openai/openai-go/v3"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// slack bounds how much later than scripted a delayed event may arrive, so
// that the tests stay stable on a loaded machine.
const slack = 400 * time.Millisecond

func TestDelays(t *testing.T) {
	delayed := func(mock mockllm.OpenAIMock, firstByte, between int) mockllm.OpenAIMock {
		mock.Delay = &mockllm.Delay{FirstByteMS: firstByte, BetweenChunksMS: between}
		return mock
	}
	_, baseURL := startServer(t, mockllm.Config{
		OpenAI: []mockllm.OpenAIMock{
			delayed(chatMock(t, "slow text", chatTextResponse), 150, 20),
			delayed(chatErrorMock(t, "slow error", `{"kind": "server_error"}`), 150, 0),
			delayed(chatMock(t, "very slow", chatTextResponse), 5000, 0),
			chatMock(t, "fast", chatTextResponse),
		},
		Anthropic: []mockllm.AnthropicMock{func() mockllm.AnthropicMock {
			mock := anthropicMockFromJSON(t, "slow anthropic", anthropicTextResponse)
			mock.Delay = &mockllm.Delay{FirstByteMS: 100, BetweenChunksMS: 30}
			return mock
		}()},
	})
	client := newTestOpenAIClient(baseURL)

	t.Run("Given a first-byte delay, when a non-streaming call is made, assert that it takes at least that long", func(t *testing.T) {
		start := time.Now()
		_, err := client.Chat.Completions.New(t.Context(), chatRequest("slow text"))
		require.NoError(t, err)
		elapsed := time.Since(start)
		assert.GreaterOrEqual(t, elapsed, 150*time.Millisecond)
		assert.Less(t, elapsed, 150*time.Millisecond+slack)
	})

	t.Run("Given a first-byte and a between-chunks delay, when a chat stream is read, assert that the first content arrives after the first byte and one interval", func(t *testing.T) {
		start := time.Now()
		stream := client.Chat.Completions.NewStreaming(t.Context(), chatRequest("slow text"))
		var firstContent time.Duration
		events := 0
		for stream.Next() {
			events++
			chunk := stream.Current()
			if firstContent == 0 && len(chunk.Choices) > 0 && chunk.Choices[0].Delta.Content != "" {
				firstContent = time.Since(start)
			}
		}
		require.NoError(t, stream.Err())
		total := time.Since(start)

		// The role chunk carries no output, so the first content is the second event.
		assert.GreaterOrEqual(t, firstContent, 170*time.Millisecond)
		assert.Less(t, firstContent, 170*time.Millisecond+slack)
		// events counts the chunks the SDK yields; [DONE] is one more interval.
		minimum := 150*time.Millisecond + time.Duration(events)*20*time.Millisecond
		assert.GreaterOrEqual(t, total, minimum)
	})

	t.Run("Given an Anthropic stream with delays, when it is read, assert that the first text delta arrives after the first byte and three intervals", func(t *testing.T) {
		anthropicClient := newTestAnthropicClient(baseURL)
		start := time.Now()
		stream := anthropicClient.Messages.NewStreaming(t.Context(), anthropicRequest("slow anthropic"))
		var firstText time.Duration
		for stream.Next() {
			if event := stream.Current(); firstText == 0 && event.Type == "content_block_delta" && event.Delta.Text != "" {
				firstText = time.Since(start)
			}
		}
		require.NoError(t, stream.Err())
		// message_start, ping and content_block_start come before the first text_delta.
		assert.GreaterOrEqual(t, firstText, 190*time.Millisecond)
		assert.Less(t, firstText, 190*time.Millisecond+slack)
	})

	t.Run("Given a first-byte delay on an error mock, when it is called, assert that the error also waits", func(t *testing.T) {
		start := time.Now()
		_, err := client.Chat.Completions.New(t.Context(), chatRequest("slow error"))
		var apiErr *openai.Error
		require.ErrorAs(t, err, &apiErr)
		assert.GreaterOrEqual(t, time.Since(start), 150*time.Millisecond)
	})

	t.Run("Given a long first-byte delay, when the client gives up, assert that the call ends when the client cancels", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(t.Context(), 100*time.Millisecond)
		defer cancel()
		start := time.Now()
		_, err := client.Chat.Completions.New(ctx, chatRequest("very slow"))
		require.Error(t, err)
		assert.Less(t, time.Since(start), time.Second)
	})

	t.Run("Given a mock without a delay, when it is called, assert that no latency is added", func(t *testing.T) {
		start := time.Now()
		stream := client.Chat.Completions.NewStreaming(t.Context(), chatRequest("fast"))
		for stream.Next() {
		}
		require.NoError(t, stream.Err())
		assert.Less(t, time.Since(start), 100*time.Millisecond)
	})
}
