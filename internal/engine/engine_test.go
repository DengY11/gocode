package engine

import (
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"minicodex/internal/agent"
	"minicodex/internal/llm"
	"minicodex/internal/tools"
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
	if len(second) != 3 {
		t.Fatalf("expected 3 history messages on second turn, got %d", len(second))
	}
	if second[0].Role != "system" || !strings.HasPrefix(second[0].Text, "Working memory:\nActive task") {
		t.Fatalf("unexpected second-turn history[0]: %#v", second[0])
	}
	if second[1].Role != "user" || second[1].Text != "hello" {
		t.Fatalf("unexpected second-turn history[1]: %#v", second[1])
	}
	if second[2].Role != "assistant" || second[2].Text != "echo: hello" {
		t.Fatalf("unexpected second-turn history[2]: %#v", second[2])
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

func TestSessionCompactionProjectsPromptHistoryBehindBoundary(t *testing.T) {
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

	uiMessages := session.Snapshot()
	if len(uiMessages) != 6 {
		t.Fatalf("expected full UI history to keep 6 messages, got %d", len(uiMessages))
	}
	if uiMessages[0].Text != "u1" || uiMessages[5].Text != "a3" {
		t.Fatalf("expected original scrollback to be preserved, got %#v", uiMessages)
	}

	promptHistory := session.PromptHistory()
	if len(promptHistory) != 3 {
		t.Fatalf("expected compacted prompt history count 3, got %d", len(promptHistory))
	}
	if promptHistory[0].Role != "system" || promptHistory[0].Text != "Conversation summary:\nsummary text" {
		t.Fatalf("expected prompt history to start with boundary summary, got %#v", promptHistory[0])
	}
	if promptHistory[1].Text != "u3" || promptHistory[2].Text != "a3" {
		t.Fatalf("expected last two prompt messages preserved, got %#v", promptHistory)
	}
}

func TestSessionResumePreservesCompactBoundaryProjection(t *testing.T) {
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

	resumed, err := store.Load(client, session.Info().ID)
	if err != nil {
		t.Fatalf("Load failed: %v", err)
	}

	promptHistory := resumed.PromptHistory()
	if len(promptHistory) != 3 {
		t.Fatalf("expected resumed prompt history count 3, got %d", len(promptHistory))
	}
	if promptHistory[0].Role != "system" || promptHistory[0].Text != "Conversation summary:\nsummary text" {
		t.Fatalf("expected resumed boundary summary, got %#v", promptHistory[0])
	}
	if promptHistory[1].Text != "u3" || promptHistory[2].Text != "a3" {
		t.Fatalf("expected resumed recent prompt messages, got %#v", promptHistory)
	}
}

func TestSessionMemoryAndProgrammaticWorkingMemoryProjectIntoPrompt(t *testing.T) {
	t.Setenv("HOME", t.TempDir())

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{
			"id":"resp_memory",
			"output":[
				{
					"type":"message",
					"role":"assistant",
					"content":[
						{"type":"output_text","text":"{\"session_memory\":\"Project: gocode local agent\\nConstraint: keep changes small\"}"}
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

	if err := session.Append("user", "add memory support"); err != nil {
		t.Fatalf("Append failed: %v", err)
	}
	if err := session.Append("assistant", "implemented compact boundary first"); err != nil {
		t.Fatalf("Append failed: %v", err)
	}
	if err := session.UpdateWorkingMemory("add memory support", "implemented compact boundary first", []string{
		"leader chose direct mode",
		"worker answered without tool use",
	}); err != nil {
		t.Fatalf("UpdateWorkingMemory failed: %v", err)
	}
	if err := session.UpdateSessionMemory(context.Background()); err != nil {
		t.Fatalf("UpdateSessionMemory failed: %v", err)
	}

	promptHistory := session.PromptHistory()
	if len(promptHistory) != 4 {
		t.Fatalf("expected 4 prompt messages with memory prefixes, got %d", len(promptHistory))
	}
	if promptHistory[0].Role != "system" || !strings.HasPrefix(promptHistory[0].Text, "Session memory:\nProject: gocode local agent") {
		t.Fatalf("expected session memory prefix, got %#v", promptHistory[0])
	}
	if promptHistory[1].Role != "system" || !strings.HasPrefix(promptHistory[1].Text, "Working memory:\nActive task") {
		t.Fatalf("expected working memory prefix, got %#v", promptHistory[1])
	}
	if !strings.Contains(promptHistory[1].Text, "- current user request: add memory support") {
		t.Fatalf("expected working memory to include current request, got %#v", promptHistory[1])
	}
	if !strings.Contains(promptHistory[1].Text, "- latest assistant outcome: implemented compact boundary first") {
		t.Fatalf("expected working memory to include latest assistant outcome, got %#v", promptHistory[1])
	}

	uiMessages := session.Snapshot()
	if len(uiMessages) != 2 {
		t.Fatalf("expected UI transcript to stay at 2 visible messages, got %d", len(uiMessages))
	}

	resumed, err := store.Load(client, session.Info().ID)
	if err != nil {
		t.Fatalf("Load failed: %v", err)
	}
	resumedPromptHistory := resumed.PromptHistory()
	if len(resumedPromptHistory) != 4 {
		t.Fatalf("expected resumed prompt history with memory prefixes, got %d", len(resumedPromptHistory))
	}
	if !strings.HasPrefix(resumedPromptHistory[0].Text, "Session memory:\nProject: gocode local agent") {
		t.Fatalf("expected resumed session memory, got %#v", resumedPromptHistory[0])
	}
	if !strings.HasPrefix(resumedPromptHistory[1].Text, "Working memory:\nActive task") {
		t.Fatalf("expected resumed working memory, got %#v", resumedPromptHistory[1])
	}
}

func TestQueryEngineSecondTurnIncludesSessionAndWorkingMemory(t *testing.T) {
	t.Setenv("HOME", t.TempDir())

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{
			"id":"resp_memory",
			"output":[
				{
					"type":"message",
					"role":"assistant",
					"content":[
						{"type":"output_text","text":"{\"session_memory\":\"Remembered: user is extending the agent\"}"}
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

	registry := tools.NewRegistry()
	worker := &stubWorker{}
	coordinator := agent.NewCoordinator(nil, worker)
	engine, err := NewQueryEngine(registry, coordinator, client)
	if err != nil {
		t.Fatalf("NewQueryEngine failed: %v", err)
	}

	if _, err := engine.Submit(context.Background(), "first turn"); err != nil {
		t.Fatalf("first submit failed: %v", err)
	}
	if _, err := engine.Submit(context.Background(), "second turn"); err != nil {
		t.Fatalf("second submit failed: %v", err)
	}

	if len(worker.histories) != 2 {
		t.Fatalf("expected 2 worker calls, got %d", len(worker.histories))
	}
	second := worker.histories[1]
	if len(second) != 4 {
		t.Fatalf("expected 4 history messages on second turn, got %d", len(second))
	}
	if second[0].Role != "system" || !strings.HasPrefix(second[0].Text, "Session memory:\nRemembered: user is extending the agent") {
		t.Fatalf("expected second-turn session memory, got %#v", second[0])
	}
	if second[1].Role != "system" || !strings.HasPrefix(second[1].Text, "Working memory:\nActive task") {
		t.Fatalf("expected second-turn working memory, got %#v", second[1])
	}
	if !strings.Contains(second[1].Text, "- current user request: first turn") {
		t.Fatalf("expected second-turn working memory to include current request, got %#v", second[1])
	}
	if !strings.Contains(second[1].Text, "- execution mode: direct") {
		t.Fatalf("expected second-turn working memory to include execution mode, got %#v", second[1])
	}
	if !strings.Contains(second[1].Text, "- latest assistant outcome: echo: first turn") {
		t.Fatalf("expected second-turn working memory to include latest outcome, got %#v", second[1])
	}
	if second[2].Role != "user" || second[2].Text != "first turn" {
		t.Fatalf("unexpected second-turn history[2]: %#v", second[2])
	}
	if second[3].Role != "assistant" || second[3].Text != "echo: first turn" {
		t.Fatalf("unexpected second-turn history[3]: %#v", second[3])
	}
}
