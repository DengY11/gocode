package progress

import (
	"testing"
	"time"
)

func TestStoreAppendAndListRun(t *testing.T) {
	t.Setenv("HOME", t.TempDir())

	store, err := NewStore()
	if err != nil {
		t.Fatalf("NewStore failed: %v", err)
	}
	defer store.Close()

	now := time.Now().UTC()
	for i, message := range []string{"started request", "leader started planning"} {
		if err := store.Append(Event{
			RunID:     "run-1",
			SessionID: "session-1",
			Sequence:  int64(i + 1),
			Stage:     "test",
			Message:   message,
			CreatedAt: now.Add(time.Duration(i) * time.Second),
		}); err != nil {
			t.Fatalf("Append failed: %v", err)
		}
	}

	events, err := store.ListRun("run-1")
	if err != nil {
		t.Fatalf("ListRun failed: %v", err)
	}
	if len(events) != 2 {
		t.Fatalf("expected 2 events, got %d", len(events))
	}
	if events[0].Message != "started request" || events[1].Message != "leader started planning" {
		t.Fatalf("unexpected events: %#v", events)
	}
	if store.Path() == "" {
		t.Fatalf("expected sqlite path to be set")
	}
}
