package mockllm

import (
	"fmt"
	"net/http"
	"strings"
	"unicode/utf8"
)

// matchCheck is the result of one match criterion of a mock.
type matchCheck struct {
	name string
	ok   bool
}

// mockEvaluation records which of a mock's criteria a request satisfied.
type mockEvaluation struct {
	name   string
	checks []matchCheck
}

func (e mockEvaluation) matched() bool {
	for _, check := range e.checks {
		if !check.ok {
			return false
		}
	}
	return true
}

func (e mockEvaluation) score() int {
	score := 0
	for _, check := range e.checks {
		if check.ok {
			score++
		}
	}
	return score
}

func (e mockEvaluation) describe() string {
	var matched, failed []string
	for _, check := range e.checks {
		if check.ok {
			matched = append(matched, check.name)
		} else {
			failed = append(failed, check.name)
		}
	}
	return fmt.Sprintf("matched %s; did not match %s", listOrNone(matched), listOrNone(failed))
}

func listOrNone(items []string) string {
	if len(items) == 0 {
		return "nothing"
	}
	return strings.Join(items, ", ")
}

// pickMock returns the first mock whose evaluation matched or, when none did,
// the evaluation that satisfied the most criteria, if any satisfied at least
// one. evaluations[i] belongs to mocks[i].
func pickMock[T any](mocks []T, evaluations []mockEvaluation) (*T, *mockEvaluation) {
	var closest *mockEvaluation
	for i := range evaluations {
		if evaluations[i].matched() {
			return &mocks[i], nil
		}
		if evaluations[i].score() > 0 && (closest == nil || evaluations[i].score() > closest.score()) {
			closest = &evaluations[i]
		}
	}
	return nil, closest
}

// beginMockResponse records which mock matched, waits for its first-byte
// delay and writes its scripted error, if any. It reports whether the handler
// should go on to write the response.
func beginMockResponse(w http.ResponseWriter, r *http.Request, name string, delay *Delay, mockError *MockError, writeMockError func(http.ResponseWriter, MockError)) bool {
	markMatched(r, name)
	if !sleepContext(r.Context(), delay.firstByte()) {
		return false
	}
	if mockError != nil {
		writeMockError(w, *mockError)
		return false
	}
	return true
}

func headerChecks(expected []HeaderMatch, actual http.Header) []matchCheck {
	if len(expected) == 0 {
		return nil
	}
	return []matchCheck{{name: "headers", ok: headersMatch(expected, actual)}}
}

// noMatchMessage explains a request that no mock matched: what was received
// and which mock came closest.
func noMatchMessage(api string, r *http.Request, request string, mockCount int, closest *mockEvaluation) string {
	message := fmt.Sprintf("mockllm: no %s mock matched %s %s (%s).", api, r.Method, r.URL.Path, request)
	switch {
	case mockCount == 0:
		message += fmt.Sprintf(" No %s mocks are configured.", api)
	case closest != nil:
		message += fmt.Sprintf(" Closest mock: %q, which %s.", closest.name, closest.describe())
	default:
		message += fmt.Sprintf(" None of the %d configured mocks satisfied any of its criteria.", mockCount)
	}
	return message
}

// quote truncates s for an error message and quotes it.
func quote(s string) string {
	const limit = 200
	if len(s) > limit {
		cut := limit
		for cut > 0 && !utf8.RuneStart(s[cut]) {
			cut--
		}
		s = s[:cut] + "…"
	}
	return fmt.Sprintf("%q", s)
}
