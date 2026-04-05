package app

import (
	"context"
	"io"

	tea "github.com/charmbracelet/bubbletea"

	"minicodex/internal/agent"
	"minicodex/internal/engine"
	"minicodex/internal/llm"
	"minicodex/internal/tools"
)

type App struct {
	in     io.Reader
	out    io.Writer
	engine *engine.QueryEngine
	client *llm.Client
}

func New(in io.Reader, out io.Writer) *App {
	registry := tools.NewRegistry(
		tools.NewShellTool(),
		tools.NewListFilesTool(),
		tools.NewReadFileTool(),
		tools.NewSearchTextTool(),
		tools.NewWriteFileTool(),
	)

	client := llm.NewClientFromEnv()
	worker := agent.NewLLMWorker(client, registry)
	coordinator := agent.NewCoordinator(client, worker)

	queryEngine, err := engine.NewQueryEngine(registry, coordinator, client)
	if err != nil {
		panic(err)
	}

	return &App{
		in:     in,
		out:    out,
		engine: queryEngine,
		client: client,
	}
}

func (a *App) Run(ctx context.Context) error {
	model := newTUIModel(ctx, a.engine, a.client)
	program := tea.NewProgram(
		model,
		tea.WithInput(a.in),
		tea.WithOutput(a.out),
		tea.WithAltScreen(),
		tea.WithMouseCellMotion(),
	)
	_, err := program.Run()
	return err
}
