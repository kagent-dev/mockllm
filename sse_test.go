package mockllm

import (
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/stretchr/testify/assert"
)

func TestStreamSplitting(t *testing.T) {
	texts := []string{
		"",
		"Hello",
		"Hello! How can I help you today?",
		"  leading and trailing  ",
		"line one\nline two\n\n- item",
		"Hello, 世界 👋",
	}

	t.Run("Given any text, when it is split on word boundaries, assert that the fragments join back to the text", func(t *testing.T) {
		for _, text := range texts {
			assert.Equal(t, text, strings.Join(splitWords(text), ""), text)
		}
	})

	t.Run("Given a sentence, when it is split on word boundaries, assert that each fragment is one word with the whitespace before it", func(t *testing.T) {
		assert.Equal(t, []string{"Hello,", " 世界", " 👋"}, splitWords("Hello, 世界 👋"))
		assert.Equal(t, []string{"line", " one", "\nline", " two", "\n\n-", " item"}, splitWords("line one\nline two\n\n- item"))
		assert.Empty(t, splitWords(""))
	})

	t.Run("Given multi-byte text, when it is split into rune fragments, assert that no fragment cuts a rune and the fragments join back", func(t *testing.T) {
		text := `{"city":"東京","emoji":"👋🏽"}`
		fragments := splitRunes(text, argumentFragmentRunes)
		assert.Greater(t, len(fragments), 1)
		for _, fragment := range fragments {
			assert.True(t, utf8.ValidString(fragment), fragment)
			assert.LessOrEqual(t, utf8.RuneCountInString(fragment), argumentFragmentRunes)
		}
		assert.Equal(t, text, strings.Join(fragments, ""))
	})

	t.Run("Given the same input, when it is split twice, assert that the fragments are identical", func(t *testing.T) {
		for _, text := range texts {
			assert.Equal(t, splitWords(text), splitWords(text))
			assert.Equal(t, splitRunes(text, 4), splitRunes(text, 4))
		}
	})
}
