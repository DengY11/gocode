package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"

	"minicodex/internal/llm"
)

const (
	planToolName = "plan"
)

type PlanItem struct {
	Title       string `json:"title"`
	Description string `json:"description,omitempty"`
	Status      string `json:"status,omitempty"`
}

type Plan struct {
	Goal  string     `json:"goal,omitempty"`
	Items []PlanItem `json:"items"`
}

type Planner interface {
	CreatePlan(ctx context.Context, input string, history []llm.Message) (Plan, error)
}

type StructuredPlanner struct {
	client *llm.Client
}

func NewStructuredPlanner(client *llm.Client) *StructuredPlanner {
	return &StructuredPlanner{client: client}
}

func (p *StructuredPlanner) CreatePlan(ctx context.Context, input string, history []llm.Message) (Plan, error) {
	if p == nil || p.client == nil {
		return fallbackPlan(input), nil
	}

	raw, err := p.client.CompleteText(ctx, llm.TextRequest{
		System: `You are a planning subsystem inside a local coding agent.
Create a short execution plan for the user's task so the agent can solve larger work across multiple calls.
Return strict JSON only with this shape:
{"goal":"short goal","items":[{"title":"step title","description":"short detail"}]}
Rules:
- produce 1 to 6 steps
- keep titles concrete and action-oriented
- prefer ordered steps that can be executed one after another
- include verification or wrap-up when useful
- do not include markdown fences`,
		Input:   input,
		History: history,
	})
	if err != nil {
		return fallbackPlan(input), nil
	}

	var plan Plan
	if err := json.Unmarshal([]byte(raw), &plan); err != nil {
		return fallbackPlan(input), nil
	}
	plan.normalize(input)
	if len(plan.Items) == 0 {
		return fallbackPlan(input), nil
	}
	return plan, nil
}

func fallbackPlan(input string) Plan {
	goal := strings.TrimSpace(input)
	if goal == "" {
		goal = "complete the requested task"
	}
	return Plan{
		Goal: goal,
		Items: []PlanItem{
			{Title: "inspect current state", Description: "read relevant files and understand constraints", Status: "pending"},
			{Title: "implement targeted changes", Description: "make the smallest useful code updates", Status: "pending"},
			{Title: "verify results", Description: "run tests or checks and summarize outcomes", Status: "pending"},
		},
	}
}

func (p *Plan) normalize(goal string) {
	p.Goal = strings.TrimSpace(firstNonEmpty(p.Goal, goal))
	items := make([]PlanItem, 0, len(p.Items))
	for _, item := range p.Items {
		title := strings.TrimSpace(item.Title)
		if title == "" {
			continue
		}
		status := normalizePlanStatus(item.Status)
		if status == "" {
			status = "pending"
		}
		items = append(items, PlanItem{
			Title:       title,
			Description: strings.TrimSpace(item.Description),
			Status:      status,
		})
		if len(items) >= 6 {
			break
		}
	}
	p.Items = items
}

func normalizePlanStatus(status string) string {
	switch strings.ToLower(strings.TrimSpace(status)) {
	case "done", "completed":
		return "completed"
	case "in_progress", "in-progress", "active":
		return "in_progress"
	case "pending", "todo", "planned", "":
		return "pending"
	default:
		return "pending"
	}
}

func RenderPlan(plan Plan) string {
	plan.normalize(plan.Goal)
	if len(plan.Items) == 0 {
		return "no plan"
	}

	var b strings.Builder
	b.WriteString("Plan")
	if strings.TrimSpace(plan.Goal) != "" {
		b.WriteString(": ")
		b.WriteString(plan.Goal)
	}
	for i, item := range plan.Items {
		b.WriteString(fmt.Sprintf("\n%d. [%s] %s", i+1, item.Status, item.Title))
		if item.Description != "" {
			b.WriteString(" — ")
			b.WriteString(item.Description)
		}
	}
	return b.String()
}

func firstNonEmpty(values ...string) string {
	for _, value := range values {
		if strings.TrimSpace(value) != "" {
			return value
		}
	}
	return ""
}
