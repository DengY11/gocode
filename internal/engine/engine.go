package engine

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"

	"minimalclaudecode/internal/agent"
	"minimalclaudecode/internal/llm"
	"minimalclaudecode/internal/tools"
)

type QueryEngine struct {
	registry    *tools.Registry
	coordinator *agent.Coordinator
	session     *Session
	pending     *PendingApproval
}

type Result struct {
	Reply string
	Trace []string
}

type PendingApproval struct {
	Tool    string
	Summary string
	Payload json.RawMessage
}

func NewQueryEngine(registry *tools.Registry, coordinator *agent.Coordinator, client *llm.Client) (*QueryEngine, error) {
	store, err := NewStore()
	if err != nil {
		return nil, err
	}
	session, err := NewSession(store, client)
	if err != nil {
		return nil, err
	}

	return &QueryEngine{
		registry:    registry,
		coordinator: coordinator,
		session:     session,
	}, nil
}

func (e *QueryEngine) Submit(ctx context.Context, input string) (Result, error) {
	history := e.session.Snapshot()
	run, err := e.coordinator.Run(ctx, input, history)
	if err != nil {
		var approvalErr *tools.ApprovalRequiredError
		if errors.As(err, &approvalErr) {
			e.pending = &PendingApproval{
				Tool:    approvalErr.Tool,
				Summary: approvalErr.Summary,
				Payload: approvalErr.Payload,
			}
		}
		return Result{}, err
	}
	e.pending = nil

	if err := e.session.Append("user", input); err != nil {
		return Result{}, err
	}
	if err := e.session.Append("assistant", run.Reply); err != nil {
		return Result{}, err
	}
	_ = e.session.MaybeCompact(ctx)

	return Result{
		Reply: run.Reply,
		Trace: run.Trace,
	}, nil
}

func (e *QueryEngine) ToolNames() []string {
	names := e.registry.Names()
	slices.Sort(names)
	return names
}

func (e *QueryEngine) ClearSession() {
	_ = e.session.Clear(context.Background())
	e.pending = nil
}

func (e *QueryEngine) ForkSession() error {
	return e.session.Fork()
}

func (e *QueryEngine) ResumeSession(id string) error {
	return e.session.Resume(id)
}

func (e *QueryEngine) SessionMessages() []llm.Message {
	return e.session.Snapshot()
}

func (e *QueryEngine) SessionInfo() SessionInfo {
	return e.session.Info()
}

func (e *QueryEngine) ListSessions(limit int) ([]SessionInfo, error) {
	return e.session.List(limit)
}

func (e *QueryEngine) SessionSummary() string {
	info := e.session.Info()
	parent := info.ParentID
	if parent == "" {
		parent = "-"
	}
	return fmt.Sprintf("session %s  parent %s", shortenID(info.ID), shortenID(parent))
}

func (e *QueryEngine) PendingApproval() *PendingApproval {
	if e.pending == nil {
		return nil
	}
	copy := *e.pending
	return &copy
}

func (e *QueryEngine) ApprovePending(ctx context.Context) (string, error) {
	if e.pending == nil {
		return "", fmt.Errorf("no pending approval")
	}

	pending := *e.pending
	e.pending = nil

	if pending.Tool != "shell" {
		return "", fmt.Errorf("unsupported approval tool: %s", pending.Tool)
	}

	definition, ok := e.registry.Get("shell")
	if !ok {
		return "", fmt.Errorf("shell tool is not registered")
	}

	var payload map[string]any
	if err := json.Unmarshal(pending.Payload, &payload); err != nil {
		return "", err
	}
	payload["confirmed"] = true
	raw, err := json.Marshal(payload)
	if err != nil {
		return "", err
	}

	output, err := definition.Handler.Handle(ctx, raw)
	if err != nil {
		return "", err
	}
	return output, nil
}

func (e *QueryEngine) RejectPending() string {
	if e.pending == nil {
		return "no pending approval"
	}
	summary := e.pending.Summary
	e.pending = nil
	return "rejected: " + summary
}

func (r Result) Render() string {
	if len(r.Trace) == 0 {
		return r.Reply
	}

	out := r.Reply + "\ntrace:"
	for _, step := range r.Trace {
		out += "\n- " + step
	}
	return out
}

func shortenID(id string) string {
	id = strings.TrimSpace(id)
	if id == "" {
		return "-"
	}
	if len(id) <= 12 {
		return id
	}
	return id[:12]
}
