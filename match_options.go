package mockllm

import (
	"encoding/json"
	"fmt"
	"net/http"
	"slices"
	"strconv"
	"strings"
)

// CallMatch matches the Nth call of a conversation. A conversation is the set
// of requests to the same endpoint that share the value of
// ConversationHeader or of ConversationField. With neither set, every request
// to the endpoint belongs to one conversation.
type CallMatch struct {
	// N is the 1-based position of the request within its conversation.
	N int `json:"n"`
	// ConversationHeader names the request header that identifies the conversation.
	ConversationHeader string `json:"conversation_header,omitempty"`
	// ConversationField is a dot-separated path into the JSON request body that
	// identifies the conversation, for example "metadata.user_id". Array
	// elements are addressed by index.
	ConversationField string `json:"conversation_field,omitempty"`
}

// describe names the criterion and, for error messages, the position the
// request actually had.
func (c CallMatch) describe(position int, found bool) string {
	var conversation string
	switch {
	case c.ConversationHeader != "":
		conversation = "conversation header " + c.ConversationHeader
	case c.ConversationField != "":
		conversation = "conversation field " + c.ConversationField
	default:
		conversation = "all requests to the endpoint"
	}
	actual := fmt.Sprintf("this request is call %d", position)
	if !found {
		actual = "this request has no conversation key"
	}
	return fmt.Sprintf("call %d (%s; %s)", c.N, conversation, actual)
}

// conversationKey returns the value that identifies the conversation a request
// belongs to, or false when the request does not carry it.
func (c CallMatch) conversationKey(headers http.Header, body json.RawMessage) (string, bool) {
	switch {
	case c.ConversationHeader != "":
		values := headers.Values(c.ConversationHeader)
		if len(values) == 0 {
			return "", false
		}
		return values[0], true
	case c.ConversationField != "":
		return jsonPathValue(body, c.ConversationField)
	default:
		return "", true
	}
}

// jsonPathValue follows a dot-separated path through objects and arrays and
// returns the value it ends at: strings as they are, anything else as JSON.
func jsonPathValue(body json.RawMessage, path string) (string, bool) {
	var current any
	if err := json.Unmarshal(body, &current); err != nil {
		return "", false
	}
	for _, segment := range strings.Split(path, ".") {
		switch node := current.(type) {
		case map[string]any:
			value, ok := node[segment]
			if !ok {
				return "", false
			}
			current = value
		case []any:
			index, err := strconv.Atoi(segment)
			if err != nil || index < 0 || index >= len(node) {
				return "", false
			}
			current = node[index]
		default:
			return "", false
		}
	}
	switch value := current.(type) {
	case nil:
		return "", false
	case string:
		return value, true
	default:
		encoded, _ := json.Marshal(value)
		return string(encoded), true
	}
}

// callNumber returns the position of r within its conversation, counted over
// the requests the server has recorded. Requests that did not come through a
// Server, or that do not carry the conversation key, have no position.
func callNumber(r *http.Request, call CallMatch) (int, bool) {
	ref, ok := r.Context().Value(recordedRequestKey{}).(recordedRequestRef)
	if !ok {
		return 0, false
	}
	key, ok := call.conversationKey(ref.entry.Headers, ref.entry.Body)
	if !ok {
		return 0, false
	}

	ref.log.mu.Lock()
	defer ref.log.mu.Unlock()
	position := 0
	for _, entry := range ref.log.requests {
		if entry.Path != ref.entry.Path {
			continue
		}
		if entryKey, ok := call.conversationKey(entry.Headers, entry.Body); ok && entryKey == key {
			position++
		}
		if entry == ref.entry {
			return position, true
		}
	}
	return 0, false
}

// checks evaluates the conversation matchers against a request that answers
// the tool calls toolCallIDs and offers tools when hasTools is true.
func (m ConversationMatch) checks(r *http.Request, toolCallIDs []string, hasTools bool) []matchCheck {
	var checks []matchCheck
	if m.ToolCallID != "" {
		checks = append(checks, matchCheck{name: "tool_call_id", ok: slices.Contains(toolCallIDs, m.ToolCallID)})
	}
	if m.HasTools != nil {
		checks = append(checks, matchCheck{name: "has_tools", ok: *m.HasTools == hasTools})
	}
	if m.Call != nil {
		position, found := callNumber(r, *m.Call)
		checks = append(checks, matchCheck{name: m.Call.describe(position, found), ok: found && position == m.Call.N})
	}
	return checks
}
