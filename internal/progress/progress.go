package progress

import (
	"context"
	"database/sql"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	_ "modernc.org/sqlite"
)

type Event struct {
	RunID     string
	SessionID string
	Sequence  int64
	Stage     string
	Message   string
	CreatedAt time.Time
}

type Reporter func(Event)

type reporterKey struct{}

type Store struct {
	mu   sync.Mutex
	db   *sql.DB
	path string
}

func WithReporter(ctx context.Context, reporter Reporter) context.Context {
	if reporter == nil {
		return ctx
	}
	return context.WithValue(ctx, reporterKey{}, reporter)
}

func Report(ctx context.Context, stage, message string) {
	if ctx == nil {
		return
	}
	reporter, _ := ctx.Value(reporterKey{}).(Reporter)
	if reporter == nil {
		return
	}

	message = strings.TrimSpace(message)
	if message == "" {
		return
	}

	reporter(Event{
		Stage:     strings.TrimSpace(stage),
		Message:   message,
		CreatedAt: time.Now().UTC(),
	})
}

func NewStore() (*Store, error) {
	homeDir, err := os.UserHomeDir()
	if err != nil {
		return nil, err
	}

	root := filepath.Join(homeDir, ".gocode")
	if err := os.MkdirAll(root, 0o755); err != nil {
		return nil, err
	}

	path := filepath.Join(root, "process_logs.db")
	db, err := sql.Open("sqlite", path)
	if err != nil {
		return nil, err
	}

	store := &Store{
		db:   db,
		path: path,
	}
	if err := store.init(); err != nil {
		_ = db.Close()
		return nil, err
	}
	return store, nil
}

func (s *Store) Path() string {
	if s == nil {
		return ""
	}
	return s.path
}

func (s *Store) Close() error {
	if s == nil || s.db == nil {
		return nil
	}
	return s.db.Close()
}

func (s *Store) Append(event Event) error {
	if s == nil || s.db == nil {
		return nil
	}

	event.Message = strings.TrimSpace(event.Message)
	if event.Message == "" {
		return nil
	}
	if event.CreatedAt.IsZero() {
		event.CreatedAt = time.Now().UTC()
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	_, err := s.db.Exec(`
		INSERT INTO process_logs (run_id, session_id, sequence, stage, message, created_at)
		VALUES (?, ?, ?, ?, ?, ?)
	`,
		event.RunID,
		event.SessionID,
		event.Sequence,
		event.Stage,
		event.Message,
		event.CreatedAt.Format(time.RFC3339Nano),
	)
	return err
}

func (s *Store) ListRun(runID string) ([]Event, error) {
	if s == nil || s.db == nil {
		return nil, nil
	}

	rows, err := s.db.Query(`
		SELECT run_id, session_id, sequence, stage, message, created_at
		FROM process_logs
		WHERE run_id = ?
		ORDER BY sequence ASC
	`, runID)
	if err != nil {
		return nil, err
	}
	defer rows.Close()

	var out []Event
	for rows.Next() {
		var (
			event     Event
			createdAt string
		)
		if err := rows.Scan(
			&event.RunID,
			&event.SessionID,
			&event.Sequence,
			&event.Stage,
			&event.Message,
			&createdAt,
		); err != nil {
			return nil, err
		}
		if createdAt != "" {
			parsed, err := time.Parse(time.RFC3339Nano, createdAt)
			if err == nil {
				event.CreatedAt = parsed
			}
		}
		out = append(out, event)
	}
	return out, rows.Err()
}

func (s *Store) init() error {
	if s == nil || s.db == nil {
		return fmt.Errorf("progress store is not initialized")
	}

	statements := []string{
		`PRAGMA journal_mode = WAL;`,
		`CREATE TABLE IF NOT EXISTS process_logs (
			id INTEGER PRIMARY KEY AUTOINCREMENT,
			run_id TEXT NOT NULL,
			session_id TEXT NOT NULL,
			sequence INTEGER NOT NULL,
			stage TEXT NOT NULL,
			message TEXT NOT NULL,
			created_at TEXT NOT NULL
		);`,
		`CREATE INDEX IF NOT EXISTS idx_process_logs_run_sequence
			ON process_logs(run_id, sequence);`,
		`CREATE INDEX IF NOT EXISTS idx_process_logs_session_created_at
			ON process_logs(session_id, created_at);`,
	}
	for _, statement := range statements {
		if _, err := s.db.Exec(statement); err != nil {
			return err
		}
	}
	return nil
}
