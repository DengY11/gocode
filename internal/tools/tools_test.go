package tools

import (
	"context"
	"encoding/json"
	"errors"
	"testing"
)

func TestShellToolRequiresApprovalForRM(t *testing.T) {
	definition := NewShellTool()
	payload, err := json.Marshal(map[string]any{
		"command": "rm -rf tmp",
	})
	if err != nil {
		t.Fatalf("marshal payload: %v", err)
	}

	_, err = definition.Handler.Handle(context.Background(), payload)
	if err == nil {
		t.Fatal("expected approval error, got nil")
	}

	var approvalErr *ApprovalRequiredError
	if !errors.As(err, &approvalErr) {
		t.Fatalf("expected ApprovalRequiredError, got %T", err)
	}
	if approvalErr.Tool != "shell" {
		t.Fatalf("unexpected tool: %q", approvalErr.Tool)
	}
}
