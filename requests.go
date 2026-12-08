package mockllm

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"slices"
	"sync"
	"time"
)

// RecordedRequest is a request the server received on a provider endpoint.
type RecordedRequest struct {
	// Provider is "openai" or "anthropic".
	Provider string      `json:"provider"`
	Method   string      `json:"method"`
	Path     string      `json:"path"`
	Headers  http.Header `json:"headers"`
	// Body is the request body as received. A body that is not valid JSON is
	// kept as a JSON string.
	Body json.RawMessage `json:"body"`
	// Matched reports whether a mock matched the request, and MatchedMock
	// names it.
	Matched     bool      `json:"matched"`
	MatchedMock string    `json:"matched_mock,omitempty"`
	ReceivedAt  time.Time `json:"received_at"`
}

// DecodeBody unmarshals the recorded body into v.
func (r RecordedRequest) DecodeBody(v any) error {
	return json.Unmarshal(r.Body, v)
}

type requestLog struct {
	mu       sync.Mutex
	requests []*RecordedRequest
}

type recordedRequestKey struct{}

type recordedRequestRef struct {
	log   *requestLog
	entry *RecordedRequest
}

// record wraps a provider handler so that every request is logged before the
// provider sees it.
func (l *requestLog) record(provider string, next http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		body, err := io.ReadAll(r.Body)
		if err != nil {
			body = nil
		}
		r.Body = io.NopCloser(bytes.NewReader(body))

		recordedBody := json.RawMessage(body)
		if !json.Valid(body) {
			recordedBody, _ = json.Marshal(string(body))
		}
		entry := &RecordedRequest{
			Provider:   provider,
			Method:     r.Method,
			Path:       r.URL.Path,
			Headers:    r.Header.Clone(),
			Body:       recordedBody,
			ReceivedAt: time.Now(),
		}

		l.mu.Lock()
		l.requests = append(l.requests, entry)
		l.mu.Unlock()

		ref := recordedRequestRef{log: l, entry: entry}
		next(w, r.WithContext(context.WithValue(r.Context(), recordedRequestKey{}, ref)))
	}
}

func (l *requestLog) list() []RecordedRequest {
	l.mu.Lock()
	defer l.mu.Unlock()
	out := make([]RecordedRequest, len(l.requests))
	for i, entry := range l.requests {
		out[i] = *entry
		out[i].Headers = entry.Headers.Clone()
		out[i].Body = slices.Clone(entry.Body)
	}
	return out
}

func (l *requestLog) reset() {
	l.mu.Lock()
	defer l.mu.Unlock()
	l.requests = nil
}

// markMatched records which mock matched the request. Requests that did not
// come through a Server's log are left alone.
func markMatched(r *http.Request, mockName string) {
	ref, ok := r.Context().Value(recordedRequestKey{}).(recordedRequestRef)
	if !ok {
		return
	}
	ref.log.mu.Lock()
	defer ref.log.mu.Unlock()
	ref.entry.Matched = true
	ref.entry.MatchedMock = mockName
}

// Requests returns the requests the server has received on provider
// endpoints, oldest first.
func (s *Server) Requests() []RecordedRequest {
	return s.requests.list()
}

// ResetRequests clears the list of received requests.
func (s *Server) ResetRequests() {
	s.requests.reset()
}

const requestsPath = "/mockllm/requests"

func (s *Server) handleListRequests(w http.ResponseWriter, _ *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	if err := json.NewEncoder(w).Encode(s.Requests()); err != nil {
		writeEndpointError(w, http.StatusInternalServerError, "api_error", fmt.Sprintf("mockllm: failed to encode requests: %v", err))
	}
}

func (s *Server) handleResetRequests(w http.ResponseWriter, _ *http.Request) {
	s.ResetRequests()
	w.WriteHeader(http.StatusNoContent)
}
