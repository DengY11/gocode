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

	"minimalclaudecode/internal/llm"
)

const (
	defaultCompactThreshold = 14
	defaultCompactKeepLast  = 6
)

type sessionMeta struct {
	ID        string    `json:"id"`
	ParentID  string    `json:"parent_id,omitempty"`
	CreatedAt time.Time `json:"created_at"`
	UpdatedAt time.Time `json:"updated_at"`
}

type transcriptEntry struct {
	Role      string    `json:"role"`
	Text      string    `json:"text"`
	Timestamp time.Time `json:"timestamp"`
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
	messages         []llm.Message
	compactThreshold int
	keepLast         int
	createdAt        time.Time
	updatedAt        time.Time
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
	if err := s.writeSession(id, parentID, messages, now, now); err != nil {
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
		messages:         cloneMessages(messages),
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
	messages, err := s.readTranscript(id)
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
		messages:         messages,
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

func (s *Store) writeSession(id, parentID string, messages []llm.Message, createdAt, updatedAt time.Time) error {
	meta := sessionMeta{
		ID:        id,
		ParentID:  parentID,
		CreatedAt: createdAt,
		UpdatedAt: updatedAt,
	}
	metaData, err := json.MarshalIndent(meta, "", "  ")
	if err != nil {
		return err
	}
	if err := os.WriteFile(s.metaPath(id), metaData, 0o644); err != nil {
		return err
	}

	lines := make([]string, 0, len(messages))
	for _, message := range messages {
		entryData, err := json.Marshal(transcriptEntry{
			Role:      message.Role,
			Text:      message.Text,
			Timestamp: updatedAt,
		})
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

func (s *Store) appendMessage(id string, message llm.Message, updatedAt time.Time) error {
	entryData, err := json.Marshal(transcriptEntry{
		Role:      message.Role,
		Text:      message.Text,
		Timestamp: updatedAt,
	})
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

func (s *Store) readTranscript(id string) ([]llm.Message, error) {
	data, err := os.ReadFile(s.transcriptPath(id))
	if err != nil {
		if os.IsNotExist(err) {
			return nil, nil
		}
		return nil, err
	}

	lines := strings.Split(strings.TrimSpace(string(data)), "\n")
	out := make([]llm.Message, 0, len(lines))
	for _, line := range lines {
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}

		var entry transcriptEntry
		if err := json.Unmarshal([]byte(line), &entry); err != nil {
			continue
		}
		out = append(out, llm.Message{
			Role: entry.Role,
			Text: entry.Text,
		})
	}
	return out, nil
}

func (s *Session) Snapshot() []llm.Message {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return cloneMessages(s.messages)
}

func (s *Session) Append(role, text string) error {
	s.mu.Lock()
	defer s.mu.Unlock()

	message := llm.Message{
		Role: role,
		Text: text,
	}
	s.messages = append(s.messages, message)
	s.updatedAt = time.Now().UTC()
	return s.store.appendMessage(s.id, message, s.updatedAt)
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
	s.messages = nil
	s.createdAt = fresh.createdAt
	s.updatedAt = fresh.updatedAt
	return nil
}

func (s *Session) Fork() error {
	s.mu.RLock()
	messages := cloneMessages(s.messages)
	parentID := s.id
	s.mu.RUnlock()

	fresh, err := s.store.Create(s.client, parentID, messages)
	if err != nil {
		return err
	}

	s.mu.Lock()
	defer s.mu.Unlock()
	s.id = fresh.id
	s.parentID = fresh.parentID
	s.messages = cloneMessages(fresh.messages)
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
	s.messages = cloneMessages(loaded.messages)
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
	messages := cloneMessages(s.messages)
	threshold := s.compactThreshold
	keepLast := s.keepLast
	info := s.Info()
	s.mu.RUnlock()

	if client == nil || len(messages) <= threshold || keepLast <= 0 || len(messages) <= keepLast {
		return nil
	}

	older := messages[:len(messages)-keepLast]
	recent := messages[len(messages)-keepLast:]
	summary, err := client.CompleteText(ctx, llm.TextRequest{
		System: `Summarize the earlier conversation for future turns.
Preserve user goals, constraints, decisions, file paths, and unresolved questions.
Return concise plain text.`,
		Input: formatMessagesForSummary(older),
	})
	if err != nil {
		return nil
	}

	compacted := append([]llm.Message{{
		Role: "system",
		Text: "Conversation summary:\n" + strings.TrimSpace(summary),
	}}, recent...)

	s.mu.Lock()
	defer s.mu.Unlock()
	s.messages = compacted
	s.updatedAt = time.Now().UTC()
	return s.store.writeSession(info.ID, info.ParentID, compacted, info.CreatedAt, s.updatedAt)
}

func cloneMessages(messages []llm.Message) []llm.Message {
	out := make([]llm.Message, len(messages))
	copy(out, messages)
	return out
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
