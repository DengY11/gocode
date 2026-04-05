package llm

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"minicodex/internal/tools"
)

func TestRunAgentExecutesToolLoop(t *testing.T) {
	requestCount := 0

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		requestCount++

		body, err := io.ReadAll(r.Body)
		if err != nil {
			t.Fatalf("read body: %v", err)
		}

		var payload map[string]any
		if err := json.Unmarshal(body, &payload); err != nil {
			t.Fatalf("decode request: %v", err)
		}

		w.Header().Set("Content-Type", "application/json")
		if requestCount == 1 {
			io.WriteString(w, `{
				"id":"resp_1",
				"output":[
					{
						"type":"function_call",
						"name":"readfile",
						"arguments":"{\"path\":\"go.mod\"}",
						"call_id":"call_1"
					}
				]
			}`)
			return
		}

		if payload["previous_response_id"] != "resp_1" {
			t.Fatalf("expected previous_response_id resp_1, got %#v", payload["previous_response_id"])
		}

		io.WriteString(w, `{
			"id":"resp_2",
			"output":[
				{
					"type":"message",
					"role":"assistant",
					"content":[
						{"type":"output_text","text":"module inspected"}
					]
				}
			]
		}`)
	}))
	defer server.Close()

	client := &Client{
		apiKey:     "test-key",
		baseURL:    server.URL,
		model:      "test-model",
		httpClient: server.Client(),
	}

	registry := tools.NewRegistry(tools.NewReadFileTool())
	response, err := client.RunAgent(context.Background(), AgentRequest{
		System: "test system",
		Input:  "inspect go.mod",
		Tools:  registry.Definitions(),
	})
	if err != nil {
		t.Fatalf("RunAgent returned error: %v", err)
	}

	if response.Text != "module inspected" {
		t.Fatalf("unexpected response text: %q", response.Text)
	}

	if len(response.ToolCalls) != 1 {
		t.Fatalf("expected 1 tool call, got %d", len(response.ToolCalls))
	}

	if response.ToolCalls[0].Name != "readfile" {
		t.Fatalf("unexpected tool call name: %q", response.ToolCalls[0].Name)
	}

	if !strings.Contains(response.ToolCalls[0].Args, "go.mod") {
		t.Fatalf("unexpected tool args: %q", response.ToolCalls[0].Args)
	}
}

func TestCompleteTextRetriesGatewayErrors(t *testing.T) {
	requestCount := 0

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		requestCount++
		w.Header().Set("Content-Type", "application/json")

		if requestCount < 3 {
			w.WriteHeader(http.StatusBadGateway)
			_, _ = io.WriteString(w, `error code: 502`)
			return
		}

		_, _ = io.WriteString(w, `{
			"id":"resp_ok",
			"output":[
				{
					"type":"message",
					"role":"assistant",
					"content":[
						{"type":"output_text","text":"ok after retry"}
					]
				}
			]
		}`)
	}))
	defer server.Close()

	client := &Client{
		apiKey:     "test-key",
		baseURL:    server.URL,
		model:      "test-model",
		httpClient: server.Client(),
	}

	text, err := client.CompleteText(context.Background(), TextRequest{
		System: "test system",
		Input:  "hello",
	})
	if err != nil {
		t.Fatalf("CompleteText returned error: %v", err)
	}
	if text != "ok after retry" {
		t.Fatalf("unexpected text: %q", text)
	}
	if requestCount != 3 {
		t.Fatalf("expected 3 requests, got %d", requestCount)
	}
}

func TestCompleteTextFallsBackToChatCompletionsAfterGatewayErrors(t *testing.T) {
	responsesCalls := 0
	chatCalls := 0

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")

		switch r.URL.Path {
		case "/responses":
			responsesCalls++
			w.WriteHeader(http.StatusBadGateway)
			_, _ = io.WriteString(w, `error code: 502`)
		case "/chat/completions":
			chatCalls++
			_, _ = io.WriteString(w, `{
				"choices":[
					{
						"message":{
							"role":"assistant",
							"content":"fallback ok"
						}
					}
				]
			}`)
		default:
			http.NotFound(w, r)
		}
	}))
	defer server.Close()

	client := &Client{
		apiKey:     "test-key",
		baseURL:    server.URL,
		model:      "test-model",
		httpClient: server.Client(),
	}

	text, err := client.CompleteText(context.Background(), TextRequest{
		System: "test system",
		Input:  "hello",
	})
	if err != nil {
		t.Fatalf("CompleteText returned error: %v", err)
	}
	if text != "fallback ok" {
		t.Fatalf("unexpected text: %q", text)
	}
	if responsesCalls != maxRequestRetries {
		t.Fatalf("expected %d responses api attempts, got %d", maxRequestRetries, responsesCalls)
	}
	if chatCalls != 1 {
		t.Fatalf("expected 1 chat completions fallback call, got %d", chatCalls)
	}
}

func TestNewClientFromEnvFallsBackToCodexFiles(t *testing.T) {
	home := t.TempDir()
	codexDir := filepath.Join(home, ".codex")
	if err := os.MkdirAll(codexDir, 0o755); err != nil {
		t.Fatalf("mkdir .codex: %v", err)
	}

	if err := os.WriteFile(filepath.Join(codexDir, "auth.json"), []byte(`{"OPENAI_API_KEY":"codex-key"}`), 0o644); err != nil {
		t.Fatalf("write auth.json: %v", err)
	}

	config := `
model_provider = "OpenAI"
model = "gpt-5.4"

[model_providers.OpenAI]
base_url = "https://timicc.com"
`
	if err := os.WriteFile(filepath.Join(codexDir, "config.toml"), []byte(config), 0o644); err != nil {
		t.Fatalf("write config.toml: %v", err)
	}

	t.Setenv("HOME", home)
	t.Setenv("OPENAI_API_KEY", "")
	t.Setenv("OPENAI_MODEL", "")
	t.Setenv("OPENAI_BASE_URL", "")

	client := NewClientFromEnv()
	if client.apiKey != "codex-key" {
		t.Fatalf("expected codex api key, got %q", client.apiKey)
	}
	if client.model != "gpt-5.4" {
		t.Fatalf("expected codex model, got %q", client.model)
	}
	if client.baseURL != "https://timicc.com/v1" {
		t.Fatalf("expected normalized base url, got %q", client.baseURL)
	}
}

func TestNewClientFromEnvPrefersEnvironment(t *testing.T) {
	home := t.TempDir()
	codexDir := filepath.Join(home, ".codex")
	if err := os.MkdirAll(codexDir, 0o755); err != nil {
		t.Fatalf("mkdir .codex: %v", err)
	}

	if err := os.WriteFile(filepath.Join(codexDir, "auth.json"), []byte(`{"OPENAI_API_KEY":"codex-key"}`), 0o644); err != nil {
		t.Fatalf("write auth.json: %v", err)
	}

	config := `
model = "gpt-5.4"

[model_providers.OpenAI]
base_url = "https://timicc.com"
`
	if err := os.WriteFile(filepath.Join(codexDir, "config.toml"), []byte(config), 0o644); err != nil {
		t.Fatalf("write config.toml: %v", err)
	}

	t.Setenv("HOME", home)
	t.Setenv("OPENAI_API_KEY", "env-key")
	t.Setenv("OPENAI_MODEL", "env-model")
	t.Setenv("OPENAI_BASE_URL", "https://example.com/v1")

	client := NewClientFromEnv()
	if client.apiKey != "env-key" {
		t.Fatalf("expected env api key, got %q", client.apiKey)
	}
	if client.model != "env-model" {
		t.Fatalf("expected env model, got %q", client.model)
	}
	if client.baseURL != "https://example.com/v1" {
		t.Fatalf("expected env base url, got %q", client.baseURL)
	}
}
