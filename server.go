package mockllm

import (
	"context"
	"encoding/json"
	"fmt"
	"io/fs"
	"net"
	"net/http"
	"os"
	"slices"
	"time"

	"github.com/gorilla/mux"
)

// Server is the main mock LLM server
type Server struct {
	config                  Config
	openaiProvider          *OpenAIProvider
	openaiResponseProvider  *OpenAIResponseProvider
	openaiEmbeddingProvider *OpenAIEmbeddingProvider
	anthropicProvider       *AnthropicProvider
	requests                *requestLog
	router                  *mux.Router
	listener                net.Listener
	httpServer              *http.Server
}

// NewServer creates a new mock LLM server with the given config
func NewServer(config Config) *Server {
	return &Server{
		config:                  config,
		openaiProvider:          NewOpenAIProvider(slices.Clone(config.OpenAI)),
		openaiResponseProvider:  NewOpenAIResponseProvider(slices.Clone(config.OpenAIResponse)),
		openaiEmbeddingProvider: NewOpenAIEmbeddingProvider(slices.Clone(config.OpenAIEmbeddings)),
		anthropicProvider:       NewAnthropicProvider(slices.Clone(config.Anthropic)),
		requests:                &requestLog{},
	}
}

// LoadConfigFromFile loads configuration from a JSON file
func LoadConfigFromFile(path string, filesys fs.ReadFileFS) (Config, error) {
	data, err := filesys.ReadFile(path)
	if err != nil {
		return Config{}, fmt.Errorf("failed to read config file: %w", err)
	}

	var config Config
	if err := json.Unmarshal(data, &config); err != nil {
		return Config{}, fmt.Errorf("failed to parse config JSON: %w", err)
	}

	return config, nil
}

// LoadConfig loads configuration from a JSON file on the local filesystem.
func LoadConfig(path string) (Config, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return Config{}, fmt.Errorf("failed to read config file: %w", err)
	}

	var config Config
	if err := json.Unmarshal(data, &config); err != nil {
		return Config{}, fmt.Errorf("failed to parse config JSON: %w", err)
	}

	return config, nil
}

// Start starts the server on a random available port and returns the base URL
func (s *Server) Start(ctx context.Context) (string, error) {
	s.setupRoutes()

	listenAddr := s.config.ListenAddr
	if listenAddr == "" {
		listenAddr = "0.0.0.0:0"
	}

	listener, err := net.Listen("tcp", listenAddr)
	if err != nil {
		return "", fmt.Errorf("failed to create listener: %w", err)
	}

	s.listener = listener
	s.httpServer = &http.Server{Handler: s.router}

	go func() {
		if err := s.httpServer.Serve(listener); err != nil && err != http.ErrServerClosed {
			fmt.Printf("Server error: %v\n", err)
		}
	}()

	if err := RetryWithBackoff(
		ctx, 5, 500*time.Millisecond, 5*time.Second, func() error {
			resp, err := http.Get(fmt.Sprintf("http://%s/health", listener.Addr().String()))
			if err != nil {
				return err
			}
			defer resp.Body.Close() //nolint:errcheck
			if resp.StatusCode != http.StatusOK {
				return fmt.Errorf("health check failed: %d", resp.StatusCode)
			}
			return nil
		}); err != nil {
		return "", fmt.Errorf("failed to health check server: %w", err)
	}

	baseURL := fmt.Sprintf("http://%s", listener.Addr().String())
	return baseURL, nil
}

// Stop stops the server
func (s *Server) Stop(ctx context.Context) error {
	if s.httpServer != nil {
		return s.httpServer.Shutdown(ctx)
	}
	return nil
}

func (s *Server) setupRoutes() {
	r := mux.NewRouter()

	// Health check
	r.HandleFunc("/health", s.handleHealth).Methods("GET")

	openaiRoute := func(handler http.HandlerFunc) http.HandlerFunc {
		return s.requests.record("openai", withRequestID(openAIRequestIDHeader, newOpenAIRequestID, handler))
	}

	// OpenAI Chat Completions API
	r.HandleFunc("/v1/chat/completions", openaiRoute(s.openaiProvider.Handle)).Methods("POST")

	// OpenAI Responses API
	r.HandleFunc("/v1/responses", openaiRoute(s.openaiResponseProvider.Handle)).Methods("POST")

	// OpenAI Embeddings API
	r.HandleFunc("/v1/embeddings", openaiRoute(s.openaiEmbeddingProvider.Handle)).Methods("POST")

	// Anthropic Messages API
	r.HandleFunc("/v1/messages", s.requests.record("anthropic", withRequestID(anthropicRequestIDHeader, newAnthropicRequestID, s.anthropicProvider.Handle))).Methods("POST")

	// Received requests, for tests that compare them with the client's telemetry
	r.HandleFunc(requestsPath, s.handleListRequests).Methods("GET")
	r.HandleFunc(requestsPath, s.handleResetRequests).Methods("DELETE")

	r.NotFoundHandler = http.HandlerFunc(s.handleNotFound)
	r.MethodNotAllowedHandler = http.HandlerFunc(s.handleMethodNotAllowed)

	s.router = r
}

func (s *Server) handleHealth(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)

	if err := json.NewEncoder(w).Encode(map[string]any{
		"status":            "healthy",
		"service":           "mock-llm",
		"openai":            len(s.config.OpenAI),
		"openai_response":   len(s.config.OpenAIResponse),
		"openai_embeddings": len(s.config.OpenAIEmbeddings),
		"anthropic":         len(s.config.Anthropic),
	}); err != nil {
		http.Error(w, fmt.Sprintf("Failed to encode response: %v", err), http.StatusInternalServerError)
	}
}

const supportedEndpoints = "POST /v1/chat/completions, POST /v1/responses, POST /v1/embeddings (OpenAI) and POST /v1/messages (Anthropic)"

// handleNotFound answers unknown endpoints with a body that both the OpenAI
// and the Anthropic SDKs decode as their API error.
func (s *Server) handleNotFound(w http.ResponseWriter, r *http.Request) {
	writeEndpointError(w, http.StatusNotFound, "not_found_error",
		fmt.Sprintf("mockllm: unknown endpoint %s %s. Supported: %s.", r.Method, r.URL.Path, supportedEndpoints))
}

func (s *Server) handleMethodNotAllowed(w http.ResponseWriter, r *http.Request) {
	writeEndpointError(w, http.StatusMethodNotAllowed, "invalid_request_error",
		fmt.Sprintf("mockllm: method %s is not allowed on %s. Supported: %s.", r.Method, r.URL.Path, supportedEndpoints))
}

func writeEndpointError(w http.ResponseWriter, status int, errType, message string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(map[string]any{
		"type":  "error",
		"error": map[string]any{"type": errType, "message": message, "param": nil, "code": nil},
	})
}
