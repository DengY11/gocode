package agent

import (
	"context"
	"fmt"
	"strings"
	"testing"

	"minicodex/internal/llm"
)

type stubPlanner struct {
	plan Plan
	err  error
}

func (p stubPlanner) CreatePlan(context.Context, string, []llm.Message) (Plan, error) {
	if p.err != nil {
		return Plan{}, p.err
	}
	return p.plan, nil
}

type scriptedWorker struct {
	calls             []string
	failFor           map[string]int
	planRequired      bool
	directReply       string
	planDecisionCalls int
}

func (w *scriptedWorker) Execute(_ context.Context, input string, _ []llm.Message) (RunResult, error) {
	w.calls = append(w.calls, input)
	if !strings.Contains(input, "Current step:\n") {
		if w.planRequired {
			w.planDecisionCalls++
			return RunResult{
				Reply: planRequiredPrefix + " requires multiple coordinated steps",
				Trace: []string{"worker requested planning"},
			}, nil
		}
		reply := w.directReply
		if strings.TrimSpace(reply) == "" {
			reply = "direct answer"
		}
		return RunResult{
			Reply: reply,
			Trace: []string{"worker answered without tool use"},
		}, nil
	}
	step := detectStep(input)
	if remaining := w.failFor[step]; remaining > 0 {
		w.failFor[step] = remaining - 1
		return RunResult{}, fmt.Errorf("%s failed", step)
	}
	return RunResult{
		Reply: fmt.Sprintf("%s ok", step),
		Trace: []string{"worker finished"},
	}, nil
}

func detectStep(input string) string {
	switch {
	case strings.Contains(input, "Current step:\ninspect"):
		return "inspect"
	case strings.Contains(input, "Current step:\nimplement"):
		return "implement"
	default:
		return "unknown"
	}
}

func TestCoordinatorRunExecutesPlanSequentiallyWithRetries(t *testing.T) {
	worker := &scriptedWorker{
		planRequired: true,
		failFor: map[string]int{
			"inspect": 1,
		},
	}
	coordinator := &Coordinator{
		client: &llm.Client{},
		worker: worker,
		planner: stubPlanner{plan: Plan{
			Goal: "ship change",
			Items: []PlanItem{
				{Title: "inspect"},
				{Title: "implement"},
			},
		}},
	}

	result, err := coordinator.Run(context.Background(), "ship change", nil)
	if err != nil {
		t.Fatalf("Run returned error: %v", err)
	}

	if len(worker.calls) != 4 {
		t.Fatalf("expected 4 worker calls, got %d", len(worker.calls))
	}
	if worker.planDecisionCalls != 1 {
		t.Fatalf("expected 1 plan decision call, got %d", worker.planDecisionCalls)
	}
	if !strings.Contains(worker.calls[3], "Completed steps so far:\nStep 1 - inspect\ninspect ok") {
		t.Fatalf("expected later step to include prior step context, got %q", worker.calls[3])
	}
	if !strings.Contains(result.Reply, "Completed plan: ship change") {
		t.Fatalf("expected local summary reply, got %q", result.Reply)
	}
	if !containsTrace(result.Trace, "leader switched to plan mode") {
		t.Fatalf("expected plan mode decision trace, got %#v", result.Trace)
	}
	if !containsTrace(result.Trace, "step 1/2 attempt 1 failed") {
		t.Fatalf("expected retry trace, got %#v", result.Trace)
	}
}

func TestCoordinatorRunStopsAfterFiveAttempts(t *testing.T) {
	worker := &scriptedWorker{
		planRequired: true,
		failFor: map[string]int{
			"inspect": 5,
		},
	}
	coordinator := &Coordinator{
		client: &llm.Client{},
		worker: worker,
		planner: stubPlanner{plan: Plan{
			Goal: "ship change",
			Items: []PlanItem{
				{Title: "inspect"},
			},
		}},
	}

	_, err := coordinator.Run(context.Background(), "ship change", nil)
	if err == nil {
		t.Fatalf("expected Run to fail")
	}

	if len(worker.calls) != maxStepRetries+1 {
		t.Fatalf("expected %d worker calls, got %d", maxStepRetries+1, len(worker.calls))
	}
	if !strings.Contains(err.Error(), "failed after 5 attempts") {
		t.Fatalf("expected final retry error, got %v", err)
	}
}

func TestCoordinatorRunAnswersSimpleRequestDirectly(t *testing.T) {
	worker := &scriptedWorker{
		directReply: "hello there",
	}
	coordinator := &Coordinator{
		client:  &llm.Client{},
		worker:  worker,
		planner: stubPlanner{plan: Plan{Goal: "unused"}},
	}

	result, err := coordinator.Run(context.Background(), "hello", nil)
	if err != nil {
		t.Fatalf("Run returned error: %v", err)
	}

	if result.Reply != "hello there" {
		t.Fatalf("unexpected direct reply: %q", result.Reply)
	}
	if len(worker.calls) != 1 {
		t.Fatalf("expected 1 worker call, got %d", len(worker.calls))
	}
	if containsTrace(result.Trace, "leader started planning") {
		t.Fatalf("did not expect planning trace for direct reply, got %#v", result.Trace)
	}
	if !containsTrace(result.Trace, "leader chose direct mode") {
		t.Fatalf("expected direct mode trace, got %#v", result.Trace)
	}
}

func containsTrace(trace []string, want string) bool {
	for _, item := range trace {
		if strings.Contains(item, want) {
			return true
		}
	}
	return false
}
