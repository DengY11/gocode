package engine

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"

	"minicodex/internal/llm"
)

const (
	defaultCompactThreshold = 14
	defaultCompactKeepLast  = 6
	memoryLookbackMessages  = 8
	workingMemoryTraceItems = 6
	workingMemoryUserItems  = 3
	workingMemoryTextLimit  = 240

	transcriptKindMessage         = "message"
	transcriptKindCompactBoundary = "compact_boundary"
)

type sessionMeta struct {
	ID            string    `json:"id"`
	ParentID      string    `json:"parent_id,omitempty"`
	CreatedAt     time.Time `json:"created_at"`
	UpdatedAt     time.Time `json:"updated_at"`
	SessionMemory string    `json:"session_memory,omitempty"`
	WorkingMemory string    `json:"working_memory,omitempty"`
}

type transcriptEntry struct {
	Kind      string    `json:"kind,omitempty"`
	Role      string    `json:"role,omitempty"`
	Text      string    `json:"text,omitempty"`
	Summary   string    `json:"summary,omitempty"`
	Timestamp time.Time `json:"timestamp"`
}

type promptHistoryMessage struct {
	Message           llm.Message
	FullIndex         int
	SyntheticBoundary bool
}

type SessionInfo struct {
	ID        string
	ParentID  string
	CreatedAt time.Time
	UpdatedAt time.Time
}

type Store struct {
	root       string
	latestPath string
}

type Session struct {
	mu               sync.RWMutex
	store            *Store
	client           *llm.Client
	id               string
	parentID         string
	entries          []transcriptEntry
	sessionMemory    string
	workingMemory    string
	compactThreshold int
	keepLast         int
	createdAt        time.Time
	updatedAt        time.Time
}

type sessionMemoryUpdate struct {
	SessionMemory string `json:"session_memory"`
}

func NewStore() (*Store, error) {
	homeDir, err := os.UserHomeDir()
	if err != nil {
		return nil, err
	}

	root := filepath.Join(homeDir, ".gocode", "sessions")
	if err := os.MkdirAll(root, 0o755); err != nil {
		return nil, err
	}

	return &Store{
		root:       root,
		latestPath: filepath.Join(root, "latest"),
	}, nil
}

func NewSession(store *Store, client *llm.Client) (*Session, error) {
	if store == nil {
		return nil, fmt.Errorf("session store is nil")
	}

	if session, err := store.LoadLatest(client); err == nil && session != nil {
		return session, nil
	}

	return store.Create(client, "", nil)
}

func (s *Store) Create(client *llm.Client, parentID string, messages []llm.Message) (*Session, error) {
	now := time.Now().UTC()
	id := now.Format("20060102-150405.000000000")
	entries := messageEntriesFromMessages(messages, now)
	if err := s.writeSession(id, parentID, entries, now, now, "", ""); err != nil {
		return nil, err
	}
	if err := s.setLatest(id); err != nil {
		return nil, err
	}

	out := &Session{
		store:            s,
		client:           client,
		id:               id,
		parentID:         parentID,
		entries:          cloneEntries(entries),
		sessionMemory:    "",
		workingMemory:    "",
		compactThreshold: defaultCompactThreshold,
		keepLast:         defaultCompactKeepLast,
		createdAt:        now,
		updatedAt:        now,
	}
	return out, nil
}

func (s *Store) LoadLatest(client *llm.Client) (*Session, error) {
	data, err := os.ReadFile(s.latestPath)
	if err != nil {
		return nil, err
	}
	return s.Load(client, strings.TrimSpace(string(data)))
}

func (s *Store) Load(client *llm.Client, id string) (*Session, error) {
	id = strings.TrimSpace(id)
	if id == "" {
		return nil, fmt.Errorf("empty session id")
	}

	meta, err := s.readMeta(id)
	if err != nil {
		return nil, err
	}
	entries, err := s.readTranscript(id)
	if err != nil {
		return nil, err
	}
	if err := s.setLatest(id); err != nil {
		return nil, err
	}

	return &Session{
		store:            s,
		client:           client,
		id:               meta.ID,
		parentID:         meta.ParentID,
		entries:          entries,
		sessionMemory:    strings.TrimSpace(meta.SessionMemory),
		workingMemory:    strings.TrimSpace(meta.WorkingMemory),
		compactThreshold: defaultCompactThreshold,
		keepLast:         defaultCompactKeepLast,
		createdAt:        meta.CreatedAt,
		updatedAt:        meta.UpdatedAt,
	}, nil
}

func (s *Store) List(limit int) ([]SessionInfo, error) {
	entries, err := filepath.Glob(filepath.Join(s.root, "*.meta.json"))
	if err != nil {
		return nil, err
	}

	out := make([]SessionInfo, 0, len(entries))
	for _, path := range entries {
		data, err := os.ReadFile(path)
		if err != nil {
			continue
		}

		var meta sessionMeta
		if err := json.Unmarshal(data, &meta); err != nil {
			continue
		}

		out = append(out, SessionInfo{
			ID:        meta.ID,
			ParentID:  meta.ParentID,
			CreatedAt: meta.CreatedAt,
			UpdatedAt: meta.UpdatedAt,
		})
	}

	sort.Slice(out, func(i, j int) bool {
		return out[i].UpdatedAt.After(out[j].UpdatedAt)
	})

	if limit > 0 && len(out) > limit {
		out = out[:limit]
	}
	return out, nil
}

func (s *Store) metaPath(id string) string {
	return filepath.Join(s.root, id+".meta.json")
}

func (s *Store) transcriptPath(id string) string {
	return filepath.Join(s.root, id+".jsonl")
}

func (s *Store) setLatest(id string) error {
	return os.WriteFile(s.latestPath, []byte(id), 0o644)
}

func (s *Store) writeSession(id, parentID string, entries []transcriptEntry, createdAt, updatedAt time.Time, sessionMemory, workingMemory string) error {
	meta := sessionMeta{
		ID:            id,
		ParentID:      parentID,
		CreatedAt:     createdAt,
		UpdatedAt:     updatedAt,
		SessionMemory: strings.TrimSpace(sessionMemory),
		WorkingMemory: strings.TrimSpace(workingMemory),
	}
	metaData, err := json.MarshalIndent(meta, "", "  ")
	if err != nil {
		return err
	}
	if err := os.WriteFile(s.metaPath(id), metaData, 0o644); err != nil {
		return err
	}

	lines := make([]string, 0, len(entries))
	for _, entry := range entries {
		entryData, err := json.Marshal(entry)
		if err != nil {
			return err
		}
		lines = append(lines, string(entryData))
	}

	content := ""
	if len(lines) > 0 {
		content = strings.Join(lines, "\n") + "\n"
	}
	return os.WriteFile(s.transcriptPath(id), []byte(content), 0o644)
}

func (s *Store) appendEntry(id string, entry transcriptEntry, updatedAt time.Time) error {
	entryData, err := json.Marshal(entry)
	if err != nil {
		return err
	}
	file, err := os.OpenFile(s.transcriptPath(id), os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		return err
	}
	defer file.Close()

	if _, err := file.WriteString(string(entryData) + "\n"); err != nil {
		return err
	}

	meta, err := s.readMeta(id)
	if err != nil {
		return err
	}
	meta.UpdatedAt = updatedAt
	metaData, err := json.MarshalIndent(meta, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(s.metaPath(id), metaData, 0o644)
}

func (s *Store) readMeta(id string) (sessionMeta, error) {
	data, err := os.ReadFile(s.metaPath(id))
	if err != nil {
		return sessionMeta{}, err
	}

	var meta sessionMeta
	if err := json.Unmarshal(data, &meta); err != nil {
		return sessionMeta{}, err
	}
	return meta, nil
}

func (s *Store) readTranscript(id string) ([]transcriptEntry, error) {
	data, err := os.ReadFile(s.transcriptPath(id))
	if err != nil {
		if os.IsNotExist(err) {
			return nil, nil
		}
		return nil, err
	}

	lines := strings.Split(strings.TrimSpace(string(data)), "\n")
	out := make([]transcriptEntry, 0, len(lines))
	for _, line := range lines {
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}

		var entry transcriptEntry
		if err := json.Unmarshal([]byte(line), &entry); err != nil {
			continue
		}
		out = append(out, normalizeTranscriptEntry(entry))
	}
	return out, nil
}

func (s *Session) Snapshot() []llm.Message {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return visibleMessagesFromEntries(s.entries)
}

func (s *Session) PromptHistory() []llm.Message {
	s.mu.RLock()
	defer s.mu.RUnlock()
	projected := projectPromptMessages(s.entries)
	memoryMessages := memoryPromptMessages(s.sessionMemory, s.workingMemory)
	out := make([]llm.Message, 0, len(memoryMessages)+len(projected))
	out = append(out, memoryMessages...)
	for _, item := range projected {
		out = append(out, item.Message)
	}
	return out
}

func (s *Session) UpdateSessionMemory(ctx context.Context) error {
	s.mu.RLock()
	client := s.client
	entries := cloneEntries(s.entries)
	info := s.Info()
	existingSessionMemory := s.sessionMemory
	workingMemory := s.workingMemory
	s.mu.RUnlock()

	if client == nil {
		return nil
	}

	recent := recentPromptMessages(entries, memoryLookbackMessages)
	if len(recent) == 0 {
		return nil
	}

	raw, err := client.CompleteText(ctx, llm.TextRequest{
		System: `You maintain concise session memory for a coding agent.
Return strict JSON only with this exact shape:
{"session_memory":"..."}
Rules:
- session_memory stores durable facts, decisions, constraints, preferences, important files, and project context that remain useful in later turns
- do not repeat transient step-by-step status that belongs in working memory
- keep the memory concise and information-dense
- merge with existing memory when still relevant
- use an empty string when session memory should be empty`,
		Input: buildSessionMemoryUpdateInput(existingSessionMemory, workingMemory, recent),
	})
	if err != nil {
		return nil
	}

	update, ok := parseSessionMemoryUpdate(raw)
	if !ok {
		return nil
	}

	sessionMemory := strings.TrimSpace(update.SessionMemory)
	if sessionMemory == strings.TrimSpace(existingSessionMemory) {
		return nil
	}

	s.mu.Lock()
	defer s.mu.Unlock()
	s.sessionMemory = sessionMemory
	s.updatedAt = time.Now().UTC()
	return s.store.writeSession(
		info.ID,
		info.ParentID,
		s.entries,
		info.CreatedAt,
		s.updatedAt,
		s.sessionMemory,
		s.workingMemory,
	)
}

func (s *Session) UpdateWorkingMemory(input, reply string, trace []string) error {
	s.mu.RLock()
	info := s.Info()
	entries := cloneEntries(s.entries)
	existing := s.workingMemory
	s.mu.RUnlock()

	next := buildWorkingMemory(input, reply, trace, entries)
	if next == strings.TrimSpace(existing) {
		return nil
	}

	s.mu.Lock()
	defer s.mu.Unlock()
	s.workingMemory = next
	s.updatedAt = time.Now().UTC()
	return s.store.writeSession(
		info.ID,
		info.ParentID,
		s.entries,
		info.CreatedAt,
		s.updatedAt,
		s.sessionMemory,
		s.workingMemory,
	)
}

func (s *Session) Append(role, text string) error {
	s.mu.Lock()
	defer s.mu.Unlock()

	entry := transcriptEntry{
		Kind:      transcriptKindMessage,
		Role:      role,
		Text:      text,
		Timestamp: time.Now().UTC(),
	}
	s.entries = append(s.entries, entry)
	s.updatedAt = entry.Timestamp
	return s.store.appendEntry(s.id, entry, s.updatedAt)
}

func (s *Session) Clear(ctx context.Context) error {
	fresh, err := s.store.Create(s.client, s.id, nil)
	if err != nil {
		return err
	}

	s.mu.Lock()
	defer s.mu.Unlock()
	s.id = fresh.id
	s.parentID = fresh.parentID
	s.entries = nil
	s.sessionMemory = ""
	s.workingMemory = ""
	s.createdAt = fresh.createdAt
	s.updatedAt = fresh.updatedAt
	return nil
}

func (s *Session) Fork() error {
	s.mu.RLock()
	entries := cloneEntries(s.entries)
	parentID := s.id
	s.mu.RUnlock()

	fresh, err := s.store.Create(s.client, parentID, visibleMessagesFromEntries(entries))
	if err != nil {
		return err
	}
	fresh.entries = entries
	fresh.sessionMemory = s.sessionMemory
	fresh.workingMemory = s.workingMemory
	fresh.updatedAt = time.Now().UTC()
	if err := s.store.writeSession(
		fresh.id,
		fresh.parentID,
		fresh.entries,
		fresh.createdAt,
		fresh.updatedAt,
		fresh.sessionMemory,
		fresh.workingMemory,
	); err != nil {
		return err
	}

	s.mu.Lock()
	defer s.mu.Unlock()
	s.id = fresh.id
	s.parentID = fresh.parentID
	s.entries = cloneEntries(fresh.entries)
	s.sessionMemory = fresh.sessionMemory
	s.workingMemory = fresh.workingMemory
	s.createdAt = fresh.createdAt
	s.updatedAt = fresh.updatedAt
	return nil
}

func (s *Session) Resume(id string) error {
	loaded, err := s.store.Load(s.client, id)
	if err != nil {
		return err
	}

	s.mu.Lock()
	defer s.mu.Unlock()
	s.id = loaded.id
	s.parentID = loaded.parentID
	s.entries = cloneEntries(loaded.entries)
	s.sessionMemory = loaded.sessionMemory
	s.workingMemory = loaded.workingMemory
	s.createdAt = loaded.createdAt
	s.updatedAt = loaded.updatedAt
	return nil
}

func (s *Session) Info() SessionInfo {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return SessionInfo{
		ID:        s.id,
		ParentID:  s.parentID,
		CreatedAt: s.createdAt,
		UpdatedAt: s.updatedAt,
	}
}

func (s *Session) List(limit int) ([]SessionInfo, error) {
	return s.store.List(limit)
}

func (s *Session) MaybeCompact(ctx context.Context) error {
	s.mu.RLock()
	client := s.client
	entries := cloneEntries(s.entries)
	threshold := s.compactThreshold
	keepLast := s.keepLast
	info := s.Info()
	s.mu.RUnlock()

	if client == nil || keepLast <= 0 {
		return nil
	}

	projected := projectPromptMessages(entries)
	if len(projected) <= threshold || len(projected) <= keepLast {
		return nil
	}

	older := projected[:len(projected)-keepLast]
	insertAt, summaryInput := compactableOlderSegment(older)
	if insertAt < 0 || len(summaryInput) == 0 {
		return nil
	}

	summary, err := client.CompleteText(ctx, llm.TextRequest{
		System: `Summarize the earlier conversation for future turns.
Preserve user goals, constraints, decisions, file paths, and unresolved questions.
Return concise plain text.`,
		Input: formatMessagesForSummary(summaryInput),
	})
	if err != nil {
		return nil
	}

	summary = strings.TrimSpace(summary)
	if summary == "" {
		return nil
	}

	boundary := transcriptEntry{
		Kind:      transcriptKindCompactBoundary,
		Summary:   summary,
		Timestamp: time.Now().UTC(),
	}
	nextEntries := insertTranscriptEntry(entries, insertAt+1, boundary)

	s.mu.Lock()
	defer s.mu.Unlock()
	s.entries = nextEntries
	s.updatedAt = boundary.Timestamp
	return s.store.writeSession(
		info.ID,
		info.ParentID,
		nextEntries,
		info.CreatedAt,
		s.updatedAt,
		s.sessionMemory,
		s.workingMemory,
	)
}

func cloneEntries(entries []transcriptEntry) []transcriptEntry {
	out := make([]transcriptEntry, len(entries))
	copy(out, entries)
	return out
}

func messageEntriesFromMessages(messages []llm.Message, timestamp time.Time) []transcriptEntry {
	out := make([]transcriptEntry, 0, len(messages))
	for _, message := range messages {
		out = append(out, transcriptEntry{
			Kind:      transcriptKindMessage,
			Role:      message.Role,
			Text:      message.Text,
			Timestamp: timestamp,
		})
	}
	return out
}

func visibleMessagesFromEntries(entries []transcriptEntry) []llm.Message {
	out := make([]llm.Message, 0, len(entries))
	for _, entry := range entries {
		if !isMessageEntry(entry) {
			continue
		}
		out = append(out, llm.Message{
			Role: entry.Role,
			Text: entry.Text,
		})
	}
	return out
}

func projectPromptMessages(entries []transcriptEntry) []promptHistoryMessage {
	if len(entries) == 0 {
		return nil
	}

	lastBoundary := -1
	for i := len(entries) - 1; i >= 0; i-- {
		if isCompactBoundaryEntry(entries[i]) {
			lastBoundary = i
			break
		}
	}

	out := make([]promptHistoryMessage, 0, len(entries))
	if lastBoundary >= 0 {
		summary := strings.TrimSpace(entries[lastBoundary].Summary)
		if summary != "" {
			out = append(out, promptHistoryMessage{
				Message: llm.Message{
					Role: "system",
					Text: "Conversation summary:\n" + summary,
				},
				FullIndex:         lastBoundary,
				SyntheticBoundary: true,
			})
		}
	}

	for i, entry := range entries {
		if i <= lastBoundary || !isMessageEntry(entry) {
			continue
		}
		out = append(out, promptHistoryMessage{
			Message: llm.Message{
				Role: entry.Role,
				Text: entry.Text,
			},
			FullIndex: i,
		})
	}
	return out
}

func memoryPromptMessages(sessionMemory, workingMemory string) []llm.Message {
	out := make([]llm.Message, 0, 2)
	if text := strings.TrimSpace(sessionMemory); text != "" {
		out = append(out, llm.Message{
			Role: "system",
			Text: "Session memory:\n" + text,
		})
	}
	if text := strings.TrimSpace(workingMemory); text != "" {
		out = append(out, llm.Message{
			Role: "system",
			Text: "Working memory:\n" + text,
		})
	}
	return out
}

func recentPromptMessages(entries []transcriptEntry, limit int) []llm.Message {
	projected := projectPromptMessages(entries)
	if len(projected) == 0 {
		return nil
	}
	if limit > 0 && len(projected) > limit {
		projected = projected[len(projected)-limit:]
	}
	out := make([]llm.Message, 0, len(projected))
	for _, item := range projected {
		out = append(out, item.Message)
	}
	return out
}

func buildSessionMemoryUpdateInput(sessionMemory, workingMemory string, recent []llm.Message) string {
	var builder strings.Builder
	builder.WriteString("Existing session memory:\n")
	builder.WriteString(firstNonEmpty(strings.TrimSpace(sessionMemory), "(empty)"))
	builder.WriteString("\n\nExisting working memory:\n")
	builder.WriteString(firstNonEmpty(strings.TrimSpace(workingMemory), "(empty)"))
	builder.WriteString("\n\nRecent conversation context:\n")
	builder.WriteString(formatMessagesForSummary(recent))
	return builder.String()
}

func parseSessionMemoryUpdate(raw string) (sessionMemoryUpdate, bool) {
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return sessionMemoryUpdate{}, false
	}

	var update sessionMemoryUpdate
	if err := json.Unmarshal([]byte(raw), &update); err == nil {
		return update, true
	}

	start := strings.Index(raw, "{")
	end := strings.LastIndex(raw, "}")
	if start < 0 || end <= start {
		return sessionMemoryUpdate{}, false
	}
	if err := json.Unmarshal([]byte(raw[start:end+1]), &update); err != nil {
		return sessionMemoryUpdate{}, false
	}
	return update, true
}

func buildWorkingMemory(input, reply string, trace []string, entries []transcriptEntry) string {
	var builder strings.Builder
	builder.WriteString("Active task\n")
	builder.WriteString("- current user request: ")
	builder.WriteString(truncateInline(input, workingMemoryTextLimit))
	builder.WriteString("\n")
	builder.WriteString("- execution mode: ")
	builder.WriteString(detectExecutionMode(trace))
	builder.WriteString("\n")
	builder.WriteString("- latest assistant outcome: ")
	builder.WriteString(truncateInline(firstLine(reply), workingMemoryTextLimit))

	userRequests := recentUserRequests(entries, workingMemoryUserItems)
	if len(userRequests) > 0 {
		builder.WriteString("\n\nRecent user requests")
		for _, item := range userRequests {
			builder.WriteString("\n- ")
			builder.WriteString(truncateInline(item, workingMemoryTextLimit))
		}
	}

	traceItems := lastTraceItems(trace, workingMemoryTraceItems)
	if len(traceItems) > 0 {
		builder.WriteString("\n\nRecent process")
		for _, item := range traceItems {
			builder.WriteString("\n- ")
			builder.WriteString(truncateInline(item, workingMemoryTextLimit))
		}
	}

	return strings.TrimSpace(builder.String())
}

func compactableOlderSegment(messages []promptHistoryMessage) (int, []llm.Message) {
	out := make([]llm.Message, 0, len(messages))
	insertAt := -1
	for _, item := range messages {
		out = append(out, item.Message)
		if !item.SyntheticBoundary {
			insertAt = item.FullIndex
		}
	}
	return insertAt, out
}

func insertTranscriptEntry(entries []transcriptEntry, index int, entry transcriptEntry) []transcriptEntry {
	if index < 0 {
		index = 0
	}
	if index > len(entries) {
		index = len(entries)
	}

	out := make([]transcriptEntry, 0, len(entries)+1)
	out = append(out, entries[:index]...)
	out = append(out, entry)
	out = append(out, entries[index:]...)
	return out
}

func normalizeTranscriptEntry(entry transcriptEntry) transcriptEntry {
	switch entry.Kind {
	case "", transcriptKindMessage:
		entry.Kind = transcriptKindMessage
	case transcriptKindCompactBoundary:
	default:
		if strings.TrimSpace(entry.Role) != "" || strings.TrimSpace(entry.Text) != "" {
			entry.Kind = transcriptKindMessage
		}
	}
	return entry
}

func isMessageEntry(entry transcriptEntry) bool {
	return normalizeTranscriptEntry(entry).Kind == transcriptKindMessage
}

func isCompactBoundaryEntry(entry transcriptEntry) bool {
	return normalizeTranscriptEntry(entry).Kind == transcriptKindCompactBoundary
}

func detectExecutionMode(trace []string) string {
	for _, item := range trace {
		if strings.Contains(strings.ToLower(item), "started planning") ||
			strings.Contains(strings.ToLower(item), "plan step") ||
			strings.Contains(strings.ToLower(item), "switched to plan mode") {
			return "planned"
		}
	}
	return "direct"
}

func recentUserRequests(entries []transcriptEntry, limit int) []string {
	if limit <= 0 {
		return nil
	}

	out := make([]string, 0, limit)
	for i := len(entries) - 1; i >= 0; i-- {
		entry := entries[i]
		if !isMessageEntry(entry) || entry.Role != "user" {
			continue
		}
		text := strings.TrimSpace(entry.Text)
		if text == "" {
			continue
		}
		out = append(out, text)
		if len(out) >= limit {
			break
		}
	}
	for i, j := 0, len(out)-1; i < j; i, j = i+1, j-1 {
		out[i], out[j] = out[j], out[i]
	}
	return out
}

func lastTraceItems(trace []string, limit int) []string {
	if limit <= 0 || len(trace) == 0 {
		return nil
	}
	if len(trace) > limit {
		trace = trace[len(trace)-limit:]
	}
	out := make([]string, 0, len(trace))
	for _, item := range trace {
		item = strings.TrimSpace(item)
		if item == "" {
			continue
		}
		out = append(out, item)
	}
	return out
}

func firstLine(text string) string {
	text = strings.TrimSpace(text)
	if text == "" {
		return ""
	}
	if idx := strings.Index(text, "\n"); idx >= 0 {
		return text[:idx]
	}
	return text
}

func truncateInline(text string, limit int) string {
	text = strings.Join(strings.Fields(strings.TrimSpace(text)), " ")
	if limit <= 0 || len([]rune(text)) <= limit {
		return text
	}
	runes := []rune(text)
	if limit <= 1 {
		return string(runes[:limit])
	}
	return string(runes[:limit-1]) + "…"
}

func formatMessagesForSummary(messages []llm.Message) string {
	var builder strings.Builder
	for _, message := range messages {
		role := strings.TrimSpace(message.Role)
		text := strings.TrimSpace(message.Text)
		if role == "" || text == "" {
			continue
		}
		builder.WriteString(role)
		builder.WriteString(": ")
		builder.WriteString(text)
		builder.WriteString("\n\n")
	}
	return builder.String()
}

func firstNonEmpty(values ...string) string {
	for _, value := range values {
		if strings.TrimSpace(value) != "" {
			return value
		}
	}
	return ""
}
