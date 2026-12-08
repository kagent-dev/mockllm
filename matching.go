package mockllm

import (
	"fmt"
	"net/http"
	"strings"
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

// pickMock returns the index of the first matching evaluation, or -1 and the
// evaluation that satisfied the most criteria, if any satisfied at least one.
func pickMock(evaluations []mockEvaluation) (int, *mockEvaluation) {
	var closest *mockEvaluation
	for i := range evaluations {
		if evaluations[i].matched() {
			return i, nil
		}
		if evaluations[i].score() > 0 && (closest == nil || evaluations[i].score() > closest.score()) {
			closest = &evaluations[i]
		}
	}
	return -1, closest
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
		for cut > 0 && !isRuneStart(s[cut]) {
			cut--
		}
		s = s[:cut] + "…"
	}
	return fmt.Sprintf("%q", s)
}

func isRuneStart(b byte) bool {
	return b&0xC0 != 0x80
}
