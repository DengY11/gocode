package agent

import (
	"context"
	"errors"
	"fmt"
	"strings"

	"minicodex/internal/llm"
	"minicodex/internal/progress"
	"minicodex/internal/tools"
)

const (
	defaultSystemPrompt = `You are a minimal local coding agent.

You can inspect the workspace, list files, search text, read files, and write files.
Use tools when they materially help. Keep answers concise and task-focused.

Decide whether the request should be handled directly or with an execution plan:
- answer directly for greetings, simple explanations, straightforward Q&A, and small single-step tasks
- only require planning for larger, multi-step, ambiguous, or implementation-heavy requests that will likely need multiple coordinated actions
- if planning is required, do not start the work yet; respond with exactly [[PLAN_REQUIRED]] followed by one short sentence explaining why`

	summarizerPrompt = `You are a lead agent.

Given the execution plan and the step results, produce a single concise final answer for the user.
Mention important failures, retries, conflicts, or unfinished work explicitly.`

	maxStepRetries = 5
)

const planRequiredPrefix = "[[PLAN_REQUIRED]]"

type RunResult struct {
	Reply string
	Trace []string
}

type RunError struct {
	Err   error
	Trace []string
}

func (e *RunError) Error() string {
	if e == nil || e.Err == nil {
		return ""
	}
	if len(e.Trace) == 0 {
		return e.Err.Error()
	}
	return e.Err.Error() + "\nprocess:\n- " + strings.Join(e.Trace, "\n- ")
}

func (e *RunError) Unwrap() error {
	if e == nil {
		return nil
	}
	return e.Err
}

type Worker interface {
	Execute(ctx context.Context, input string, history []llm.Message) (RunResult, error)
}

type Coordinator struct {
	client  *llm.Client
	worker  Worker
	planner Planner
}

func NewCoordinator(client *llm.Client, worker Worker) *Coordinator {
	return &Coordinator{
		client:  client,
		worker:  worker,
		planner: NewStructuredPlanner(client),
	}
}

func (c *Coordinator) Run(ctx context.Context, input string, history []llm.Message) (RunResult, error) {
	trace := []string{"leader accepted task"}
	progress.Report(ctx, "leader", "leader accepted task")
	trimmed := strings.TrimSpace(input)
	lowered := strings.ToLower(trimmed)

	if strings.HasPrefix(lowered, planToolName+":") {
		task := strings.TrimSpace(trimmed[len(planToolName)+1:])
		plan, err := c.planner.CreatePlan(ctx, task, history)
		if err != nil {
			return RunResult{}, &RunError{
				Err:   err,
				Trace: appendTraceWithProgress(ctx, trace, "plan", "planner request failed"),
			}
		}
		trace = appendTraceWithProgress(ctx, trace, "plan", fmt.Sprintf("planner created %d step(s)", len(plan.Items)))
		return RunResult{
			Reply: RenderPlan(plan),
			Trace: trace,
		}, nil
	}

	if strings.HasPrefix(lowered, "team:") {
		trimmed = strings.TrimSpace(trimmed[len("team:"):])
		progress.Report(ctx, "decision", "leader forced plan mode from team: prefix")
		return c.runPlanned(ctx, trimmed, history, trace)
	}

	return c.runDirectOrPlanned(ctx, trimmed, history, trace)
}

func (c *Coordinator) runDirectOrPlanned(ctx context.Context, input string, history []llm.Message, trace []string) (RunResult, error) {
	if c == nil || c.worker == nil {
		return RunResult{}, &RunError{
			Err:   fmt.Errorf("worker is not configured"),
			Trace: trace,
		}
	}
	if c.client == nil || c.planner == nil {
		trace = appendTraceWithProgress(ctx, trace, "decision", "planner unavailable; ran single worker task")
		result, err := c.worker.Execute(ctx, input, history)
		if err != nil {
			return RunResult{}, &RunError{
				Err:   err,
				Trace: trace,
			}
		}
		result.Trace = append(trace, result.Trace...)
		return result, nil
	}

	trace = appendTraceWithProgress(ctx, trace, "decision", "leader evaluating whether planning is needed")
	result, err := c.worker.Execute(ctx, input, history)
	if err != nil {
		return RunResult{}, &RunError{
			Err:   err,
			Trace: trace,
		}
	}
	if !requiresPlan(result.Reply) {
		trace = appendTraceWithProgress(ctx, trace, "decision", "leader chose direct mode")
		result.Trace = append(trace, result.Trace...)
		return result, nil
	}

	trace = appendTraceWithProgress(ctx, trace, "decision", explainPlanDecision(result.Reply))
	return c.runPlanned(ctx, input, history, trace)
}

func (c *Coordinator) runPlanned(ctx context.Context, input string, history []llm.Message, trace []string) (RunResult, error) {
	trace = appendTraceWithProgress(ctx, trace, "leader", "leader started planning")
	plan, err := c.planner.CreatePlan(ctx, input, history)
	if err != nil {
		trace = appendTraceWithProgress(ctx, trace, "plan", "planner failed; falling back to built-in plan")
		plan = fallbackPlan(input)
	}
	plan.normalize(input)
	trace = appendTraceWithProgress(ctx, trace, "plan", fmt.Sprintf("leader prepared %d plan step(s)", len(plan.Items)))
	for _, item := range prefixPlanTrace(plan) {
		trace = appendTraceWithProgress(ctx, trace, "plan", item)
	}

	results, executionTrace, err := c.executePlan(ctx, plan, history)
	trace = append(trace, executionTrace...)
	if err != nil {
		return RunResult{}, &RunError{
			Err:   err,
			Trace: trace,
		}
	}

	reply, summaryTrace, err := c.summarize(ctx, input, history, plan, results)
	trace = append(trace, summaryTrace...)
	if err != nil {
		trace = appendTraceWithProgress(ctx, trace, "leader", fmt.Sprintf("leader summarization failed: %v", err))
		return RunResult{
			Reply: summarizeLocally(plan, results),
			Trace: appendTraceWithProgress(ctx, trace, "leader", "leader used local summary"),
		}, nil
	}

	return RunResult{
		Reply: reply,
		Trace: trace,
	}, nil
}

func (c *Coordinator) executePlan(ctx context.Context, plan Plan, history []llm.Message) ([]RunResult, []string, error) {
	results := make([]RunResult, 0, len(plan.Items))
	trace := make([]string, 0, len(plan.Items)*3)
	stepContext := ""

	for i, item := range plan.Items {
		trace = appendTraceWithProgress(ctx, trace, "step", fmt.Sprintf("step %d/%d started: %s", i+1, len(plan.Items), item.Title))

		var lastErr error
		for attempt := 1; attempt <= maxStepRetries; attempt++ {
			progress.Report(ctx, "step", fmt.Sprintf("step %d/%d attempt %d running", i+1, len(plan.Items), attempt))
			result, err := c.worker.Execute(ctx, buildStepPrompt(plan, i, item, stepContext), history)
			if err == nil {
				results = append(results, result)
				trace = appendTraceWithProgress(ctx, trace, "step", fmt.Sprintf("step %d/%d completed on attempt %d", i+1, len(plan.Items), attempt))
				for _, item := range prefixTrace(fmt.Sprintf("step %d", i+1), result.Trace) {
					trace = appendTraceWithProgress(ctx, trace, "worker", item)
				}
				stepContext = appendStepContext(stepContext, i, item, result.Reply)
				lastErr = nil
				break
			}

			var approvalErr *tools.ApprovalRequiredError
			if errors.As(err, &approvalErr) {
				trace = appendTraceWithProgress(ctx, trace, "step", fmt.Sprintf("step %d/%d paused for approval: %s", i+1, len(plan.Items), approvalErr.Summary))
				return results, trace, err
			}

			lastErr = err
			trace = appendTraceWithProgress(ctx, trace, "step", fmt.Sprintf("step %d/%d attempt %d failed: %v", i+1, len(plan.Items), attempt, err))
		}

		if lastErr != nil {
			trace = appendTraceWithProgress(ctx, trace, "step", fmt.Sprintf("step %d/%d exhausted %d attempts", i+1, len(plan.Items), maxStepRetries))
			return results, trace, fmt.Errorf("step %d %q failed after %d attempts: %w", i+1, item.Title, maxStepRetries, lastErr)
		}
	}

	return results, trace, nil
}

func (c *Coordinator) summarize(ctx context.Context, originalInput string, history []llm.Message, plan Plan, results []RunResult) (string, []string, error) {
	if c == nil || c.client == nil {
		progress.Report(ctx, "leader", "leader used local summary")
		return summarizeLocally(plan, results), []string{"leader used local summary"}, nil
	}

	var builder strings.Builder
	builder.WriteString("Original request:\n")
	builder.WriteString(originalInput)
	builder.WriteString("\n\nExecution plan:\n")
	for i, item := range plan.Items {
		builder.WriteString(fmt.Sprintf("%d. %s", i+1, item.Title))
		if item.Description != "" {
			builder.WriteString(" - ")
			builder.WriteString(item.Description)
		}
		builder.WriteString("\n")
	}
	builder.WriteString("\nWorker results:\n")

	for i, result := range results {
		builder.WriteString(fmt.Sprintf("Step %d:\n%s\n\n", i+1, result.Reply))
	}

	reply, err := c.client.CompleteText(ctx, llm.TextRequest{
		System:  summarizerPrompt,
		Input:   builder.String(),
		History: history,
	})
	if err != nil {
		return "", nil, err
	}

	progress.Report(ctx, "leader", "leader summarized plan results")
	return reply, []string{"leader summarized plan results"}, nil
}

func buildStepPrompt(plan Plan, index int, item PlanItem, stepContext string) string {
	var builder strings.Builder
	builder.WriteString(fmt.Sprintf("You are executing plan step %d of %d.\n", index+1, len(plan.Items)))
	builder.WriteString("User goal:\n")
	builder.WriteString(plan.Goal)
	builder.WriteString("\n\nCurrent step:\n")
	builder.WriteString(item.Title)
	if item.Description != "" {
		builder.WriteString("\n")
		builder.WriteString(item.Description)
	}
	if strings.TrimSpace(stepContext) != "" {
		builder.WriteString("\n\nCompleted steps so far:\n")
		builder.WriteString(stepContext)
	}
	builder.WriteString("\n\nDo the current step. Use tools when needed. Return concise concrete progress, outputs, and blockers.")
	return builder.String()
}

func appendStepContext(existing string, index int, item PlanItem, reply string) string {
	var builder strings.Builder
	if strings.TrimSpace(existing) != "" {
		builder.WriteString(existing)
		builder.WriteString("\n\n")
	}
	builder.WriteString(fmt.Sprintf("Step %d - %s\n", index+1, item.Title))
	builder.WriteString(strings.TrimSpace(reply))
	return builder.String()
}

func prefixTrace(prefix string, trace []string) []string {
	if len(trace) == 0 {
		return nil
	}
	out := make([]string, 0, len(trace))
	for _, item := range trace {
		out = append(out, fmt.Sprintf("%s: %s", prefix, item))
	}
	return out
}

func prefixPlanTrace(plan Plan) []string {
	out := make([]string, 0, len(plan.Items))
	for i, item := range plan.Items {
		line := fmt.Sprintf("plan step %d: %s", i+1, item.Title)
		if item.Description != "" {
			line += " - " + item.Description
		}
		out = append(out, line)
	}
	return out
}

func summarizeLocally(plan Plan, results []RunResult) string {
	var builder strings.Builder
	builder.WriteString("Completed plan")
	if strings.TrimSpace(plan.Goal) != "" {
		builder.WriteString(": ")
		builder.WriteString(plan.Goal)
	}
	for i, result := range results {
		builder.WriteString(fmt.Sprintf("\n\nStep %d result:\n%s", i+1, strings.TrimSpace(result.Reply)))
	}
	return builder.String()
}

type LLMWorker struct {
	client   *llm.Client
	registry *tools.Registry
}

func NewLLMWorker(client *llm.Client, registry *tools.Registry) *LLMWorker {
	return &LLMWorker{
		client:   client,
		registry: registry,
	}
}

func (w *LLMWorker) Execute(ctx context.Context, input string, history []llm.Message) (RunResult, error) {
	progress.Report(ctx, "worker", "worker sent model request")
	response, err := w.client.RunAgent(ctx, llm.AgentRequest{
		System:  defaultSystemPrompt,
		Input:   input,
		Tools:   w.registry.Definitions(),
		History: history,
	})
	if err != nil {
		var approvalErr *tools.ApprovalRequiredError
		if errors.As(err, &approvalErr) {
			return RunResult{}, approvalErr
		}
		return RunResult{}, err
	}

	trace := make([]string, 0, len(response.ToolCalls)+1)
	if len(response.ToolCalls) == 0 {
		trace = append(trace, "worker answered without tool use")
		progress.Report(ctx, "worker", "worker answered without tool use")
	} else {
		for _, call := range response.ToolCalls {
			trace = append(trace, fmt.Sprintf("worker called tool %q", call.Name))
			progress.Report(ctx, "worker", fmt.Sprintf("worker called tool %q", call.Name))
		}
	}

	return RunResult{
		Reply: response.Text,
		Trace: trace,
	}, nil
}

func requiresPlan(reply string) bool {
	return strings.HasPrefix(strings.TrimSpace(reply), planRequiredPrefix)
}

func explainPlanDecision(reply string) string {
	trimmed := strings.TrimSpace(reply)
	if !strings.HasPrefix(trimmed, planRequiredPrefix) {
		return "leader switched to plan mode"
	}
	reason := strings.TrimSpace(strings.TrimPrefix(trimmed, planRequiredPrefix))
	if reason == "" {
		return "leader switched to plan mode"
	}
	return "leader switched to plan mode: " + reason
}
