package mockllm

import (
	"fmt"
	"net/http"
	"unicode"
	"unicode/utf8"
)

// sseEvent is one server-sent event. An empty name writes a data-only event,
// which is how OpenAI Chat Completions frames its chunks.
type sseEvent struct {
	name string
	data []byte
}

// writeSSE writes events in order and flushes after each one.
func writeSSE(w http.ResponseWriter, events []sseEvent) {
	flusher, ok := w.(http.Flusher)
	if !ok {
		http.Error(w, "Streaming not supported by server", http.StatusInternalServerError)
		return
	}

	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	w.WriteHeader(http.StatusOK)

	for _, event := range events {
		if err := writeSSEEvent(w, event); err != nil {
			return
		}
		flusher.Flush()
	}
}

// writeSSEEvent writes one event; an error means the client has gone away.
func writeSSEEvent(w http.ResponseWriter, event sseEvent) error {
	if event.name != "" {
		if _, err := fmt.Fprintf(w, "event: %s\n", event.name); err != nil {
			return err
		}
	}
	_, err := fmt.Fprintf(w, "data: %s\n\n", event.data)
	return err
}

// argumentFragmentRunes is the size of the pieces that tool-call arguments are
// streamed in. It is small enough that any realistic argument object arrives in
// several fragments.
const argumentFragmentRunes = 4

// splitWords splits s into fragments that each hold one word and the
// whitespace before it, so that joining the fragments gives back s.
func splitWords(s string) []string {
	var fragments []string
	start := 0
	inWord := false
	for i, r := range s {
		space := unicode.IsSpace(r)
		if space && inWord {
			fragments = append(fragments, s[start:i])
			start = i
		}
		inWord = !space
	}
	if start < len(s) {
		fragments = append(fragments, s[start:])
	}
	return fragments
}

// splitRunes splits s into fragments of at most n runes, never inside a rune.
func splitRunes(s string, n int) []string {
	var fragments []string
	for len(s) > 0 {
		end := 0
		for count := 0; count < n && end < len(s); count++ {
			_, size := utf8.DecodeRuneInString(s[end:])
			end += size
		}
		fragments = append(fragments, s[:end])
		s = s[end:]
	}
	return fragments
}
