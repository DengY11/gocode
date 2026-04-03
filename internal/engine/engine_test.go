package engine

import (
	"context"
	"net/http"
	"net/http/httptest"
	"testing"

	"minimalclaudecode/internal/agent"
	"minimalclaudecode/internal/llm"
	"minimalclaudecode/internal/tools"
)

type stubWorker struct {
	histories [][]llm.Message
}

func (s *stubWorker) Execute(_ context.Context, input string, history []llm.Message) (agent.RunResult, error) {
	snapshot := make([]llm.Message, len(history))
	copy(snapshot, history)
	s.histories = append(s.histories, snapshot)
	return agent.RunResult{Reply: "echo: " + input}, nil
}

func TestQueryEnginePersistsConversationHistory(t *testing.T) {
	t.Setenv("HOME", t.TempDir())

	registry := tools.NewRegistry()
	worker := &stubWorker{}
	coordinator := agent.NewCoordinator(nil, worker)
	engine, err := NewQueryEngine(registry, coordinator, nil)
	if err != nil {
		t.Fatalf("NewQueryEngine failed: %v", err)
	}

	if _, err := engine.Submit(context.Background(), "hello"); err != nil {
		t.Fatalf("first submit failed: %v", err)
	}
	if _, err := engine.Submit(context.Background(), "what did I just say?"); err != nil {
		t.Fatalf("second submit failed: %v", err)
	}

	if len(worker.histories) != 2 {
		t.Fatalf("expected 2 worker calls, got %d", len(worker.histories))
	}
	if got := len(worker.histories[0]); got != 0 {
		t.Fatalf("expected no history on first turn, got %d", got)
	}

	second := worker.histories[1]
	if len(second) != 2 {
		t.Fatalf("expected 2 history messages on second turn, got %d", len(second))
	}
	if second[0].Role != "user" || second[0].Text != "hello" {
		t.Fatalf("unexpected second-turn history[0]: %#v", second[0])
	}
	if second[1].Role != "assistant" || second[1].Text != "echo: hello" {
		t.Fatalf("unexpected second-turn history[1]: %#v", second[1])
	}
}

func TestQueryEngineClearSessionStartsFreshTranscript(t *testing.T) {
	t.Setenv("HOME", t.TempDir())

	registry := tools.NewRegistry()
	worker := &stubWorker{}
	coordinator := agent.NewCoordinator(nil, worker)
	engine, err := NewQueryEngine(registry, coordinator, nil)
	if err != nil {
		t.Fatalf("NewQueryEngine failed: %v", err)
	}

	firstID := engine.SessionInfo().ID
	if _, err := engine.Submit(context.Background(), "hello"); err != nil {
		t.Fatalf("submit failed: %v", err)
	}

	engine.ClearSession()
	secondID := engine.SessionInfo().ID
	if firstID == secondID {
		t.Fatalf("expected clear to start a new session id")
	}

	if _, err := engine.Submit(context.Background(), "fresh start"); err != nil {
		t.Fatalf("submit after clear failed: %v", err)
	}

	if len(worker.histories) != 2 {
		t.Fatalf("expected 2 worker calls, got %d", len(worker.histories))
	}
	if got := len(worker.histories[1]); got != 0 {
		t.Fatalf("expected cleared history, got %d items", got)
	}
}

func TestQueryEngineForkAndResume(t *testing.T) {
	t.Setenv("HOME", t.TempDir())

	registry := tools.NewRegistry()
	worker := &stubWorker{}
	coordinator := agent.NewCoordinator(nil, worker)
	engine, err := NewQueryEngine(registry, coordinator, nil)
	if err != nil {
		t.Fatalf("NewQueryEngine failed: %v", err)
	}

	if _, err := engine.Submit(context.Background(), "hello"); err != nil {
		t.Fatalf("submit failed: %v", err)
	}
	originalID := engine.SessionInfo().ID

	if err := engine.ForkSession(); err != nil {
		t.Fatalf("ForkSession failed: %v", err)
	}
	forkID := engine.SessionInfo().ID
	if forkID == originalID {
		t.Fatalf("expected fork to create a new session id")
	}

	if err := engine.ResumeSession(originalID); err != nil {
		t.Fatalf("ResumeSession failed: %v", err)
	}
	if engine.SessionInfo().ID != originalID {
		t.Fatalf("expected resumed id %q, got %q", originalID, engine.SessionInfo().ID)
	}
}

func TestSessionCompactionRewritesHistory(t *testing.T) {
	t.Setenv("HOME", t.TempDir())

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{
			"id":"resp_compact",
			"output":[
				{
					"type":"message",
					"role":"assistant",
					"content":[
						{"type":"output_text","text":"summary text"}
					]
				}
			]
		}`))
	}))
	defer server.Close()

	t.Setenv("OPENAI_API_KEY", "test-key")
	t.Setenv("OPENAI_BASE_URL", server.URL)
	t.Setenv("OPENAI_MODEL", "test-model")
	client := llm.NewClientFromEnv()

	store, err := NewStore()
	if err != nil {
		t.Fatalf("NewStore failed: %v", err)
	}
	session, err := store.Create(client, "", nil)
	if err != nil {
		t.Fatalf("Create failed: %v", err)
	}
	session.compactThreshold = 4
	session.keepLast = 2

	for _, message := range []llm.Message{
		{Role: "user", Text: "u1"},
		{Role: "assistant", Text: "a1"},
		{Role: "user", Text: "u2"},
		{Role: "assistant", Text: "a2"},
		{Role: "user", Text: "u3"},
		{Role: "assistant", Text: "a3"},
	} {
		if err := session.Append(message.Role, message.Text); err != nil {
			t.Fatalf("Append failed: %v", err)
		}
	}

	if err := session.MaybeCompact(context.Background()); err != nil {
		t.Fatalf("MaybeCompact failed: %v", err)
	}

	messages := session.Snapshot()
	if len(messages) != 3 {
		t.Fatalf("expected compacted message count 3, got %d", len(messages))
	}
	if messages[0].Role != "system" {
		t.Fatalf("expected first compacted message to be system, got %#v", messages[0])
	}
	if messages[1].Text != "u3" || messages[2].Text != "a3" {
		t.Fatalf("expected last two messages preserved, got %#v", messages)
	}
}
