package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"sync"

	"minimalclaudecode/internal/llm"
	"minimalclaudecode/internal/tools"
)

const (
	defaultSystemPrompt = `You are a minimal local coding agent.

You can inspect the workspace, list files, search text, read files, and write files.
Use tools when they materially help. Keep answers concise and task-focused.`

	plannerPrompt = `You are a planning agent.

Break the user's request into 2 to 4 independent worker tasks when parallelism is useful.
If the work is small or tightly coupled, return a single task.
Return strict JSON only:
{"tasks":[{"title":"short title","prompt":"worker instruction"}]}`

	summarizerPrompt = `You are a lead agent.

Given worker outputs, produce a single concise final answer for the user.
Mention important conflicts or failures explicitly.`
)

type RunResult struct {
	Reply string
	Trace []string
}

type Worker interface {
	Execute(ctx context.Context, input string, history []llm.Message) (RunResult, error)
}

type Coordinator struct {
	client *llm.Client
	worker Worker
}

type WorkerTask struct {
	Title  string `json:"title"`
	Prompt string `json:"prompt"`
}

type taskPlan struct {
	Tasks []WorkerTask `json:"tasks"`
}

func NewCoordinator(client *llm.Client, worker Worker) *Coordinator {
	return &Coordinator{
		client: client,
		worker: worker,
	}
}

func (c *Coordinator) Run(ctx context.Context, input string, history []llm.Message) (RunResult, error) {
	trace := []string{"leader accepted task"}
	if strings.HasPrefix(strings.ToLower(strings.TrimSpace(input)), "team:") {
		task := strings.TrimSpace(input[len("team:"):])
		return c.runTeam(ctx, task, history, trace)
	}

	result, err := c.worker.Execute(ctx, input, history)
	if err != nil {
		return RunResult{}, err
	}

	result.Trace = append(trace, result.Trace...)
	return result, nil
}

func (c *Coordinator) runTeam(ctx context.Context, input string, history []llm.Message, trace []string) (RunResult, error) {
	trace = append(trace, "leader started team planning")

	plan, planTrace, err := c.planTasks(ctx, input, history)
	if err != nil {
		return RunResult{}, err
	}
	trace = append(trace, planTrace...)

	results, workerTrace, err := c.executeTasks(ctx, plan.Tasks, history)
	if err != nil {
		return RunResult{}, err
	}
	trace = append(trace, workerTrace...)

	reply, summaryTrace, err := c.summarize(ctx, input, history, results)
	if err != nil {
		return RunResult{}, err
	}

	trace = append(trace, summaryTrace...)
	return RunResult{
		Reply: reply,
		Trace: trace,
	}, nil
}

func (c *Coordinator) planTasks(ctx context.Context, input string, history []llm.Message) (taskPlan, []string, error) {
	raw, err := c.client.CompleteText(ctx, llm.TextRequest{
		System:  plannerPrompt,
		Input:   input,
		History: history,
	})
	if err != nil {
		return taskPlan{}, nil, err
	}

	var plan taskPlan
	if err := json.Unmarshal([]byte(raw), &plan); err != nil || len(plan.Tasks) == 0 {
		return taskPlan{
			Tasks: []WorkerTask{{
				Title:  "main task",
				Prompt: input,
			}},
		}, []string{"planner returned no valid JSON plan; fell back to one worker task"}, nil
	}

	for i := range plan.Tasks {
		if strings.TrimSpace(plan.Tasks[i].Title) == "" {
			plan.Tasks[i].Title = fmt.Sprintf("task-%d", i+1)
		}
		if strings.TrimSpace(plan.Tasks[i].Prompt) == "" {
			plan.Tasks[i].Prompt = input
		}
	}

	return plan, []string{fmt.Sprintf("planner produced %d worker task(s)", len(plan.Tasks))}, nil
}

func (c *Coordinator) executeTasks(ctx context.Context, tasks []WorkerTask, history []llm.Message) ([]RunResult, []string, error) {
	results := make([]RunResult, len(tasks))
	trace := make([]string, 0, len(tasks))

	var (
		wg    sync.WaitGroup
		mu    sync.Mutex
		errCh = make(chan error, len(tasks))
	)

	for i := range tasks {
		i := i
		wg.Add(1)
		go func() {
			defer wg.Done()

			task := tasks[i]
			prompt := fmt.Sprintf("Worker task: %s\n\n%s", task.Title, task.Prompt)
			result, err := c.worker.Execute(ctx, prompt, history)
			if err != nil {
				errCh <- fmt.Errorf("%s: %w", task.Title, err)
				return
			}

			mu.Lock()
			results[i] = result
			trace = append(trace, fmt.Sprintf("worker %d completed %q", i+1, task.Title))
			mu.Unlock()
		}()
	}

	wg.Wait()
	close(errCh)

	for err := range errCh {
		if err != nil {
			return nil, nil, err
		}
	}

	return results, trace, nil
}

func (c *Coordinator) summarize(ctx context.Context, originalInput string, history []llm.Message, results []RunResult) (string, []string, error) {
	var builder strings.Builder
	builder.WriteString("Original team request:\n")
	builder.WriteString(originalInput)
	builder.WriteString("\n\nWorker results:\n")

	for i, result := range results {
		builder.WriteString(fmt.Sprintf("Worker %d:\n%s\n\n", i+1, result.Reply))
	}

	reply, err := c.client.CompleteText(ctx, llm.TextRequest{
		System:  summarizerPrompt,
		Input:   builder.String(),
		History: history,
	})
	if err != nil {
		return "", nil, err
	}

	return reply, []string{"leader summarized worker outputs"}, nil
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
	response, err := w.client.RunAgent(ctx, llm.AgentRequest{
		System:  defaultSystemPrompt,
		Input:   input,
		Tools:   w.registry.Definitions(), //here second tool definations to model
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
	} else {
		for _, call := range response.ToolCalls {
			trace = append(trace, fmt.Sprintf("worker called tool %q", call.Name))
		}
	}

	return RunResult{
		Reply: response.Text,
		Trace: trace,
	}, nil
}
