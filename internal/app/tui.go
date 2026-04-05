package app

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/atotto/clipboard"
	"github.com/charmbracelet/bubbles/textinput"
	"github.com/charmbracelet/bubbles/viewport"
	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"
	"github.com/charmbracelet/x/ansi"

	"minicodex/internal/engine"
	"minicodex/internal/llm"
	"minicodex/internal/progress"
)

var (
	pageStyle = lipgloss.NewStyle().
			Foreground(lipgloss.Color("#F8F3EA"))

	mutedStyle     = lipgloss.NewStyle().Foreground(lipgloss.Color("#8D8892"))
	accentStyle    = lipgloss.NewStyle().Foreground(lipgloss.Color("#2EA8FF"))
	userStyle      = lipgloss.NewStyle().Foreground(lipgloss.Color("#F8F3EA")).Bold(true)
	assistantStyle = lipgloss.NewStyle().Foreground(lipgloss.Color("#F8F3EA"))
	errorStyle     = lipgloss.NewStyle().Foreground(lipgloss.Color("#FF7F7F")).Bold(true)
	headerStyle    = lipgloss.NewStyle().Padding(0, 1)
	promptStyle    = lipgloss.NewStyle().Foreground(lipgloss.Color("#F8F3EA")).Bold(true)
	cardStyle      = lipgloss.NewStyle().
			Border(lipgloss.RoundedBorder()).
			BorderForeground(lipgloss.Color("#9B9B9B")).
			Padding(1, 1).
			MarginBottom(1)
	oldInputStyle = lipgloss.NewStyle().
			Foreground(lipgloss.Color("#F5F5F5")).
			Padding(1, 1)
	commandHintStyle = lipgloss.NewStyle().
				PaddingLeft(2)
	selectedItemStyle = lipgloss.NewStyle().
				Foreground(lipgloss.Color("#95D7FF")).
				Bold(true).
				Underline(true).
				Padding(0, 1)
)

var slashCommands = []commandDef{
	{Name: "/help", Description: "show examples and command help"},
	{Name: "/copy", Description: "copy last/session/visible content"},
	{Name: "/tools", Description: "list local tools exposed to the model"},
	{Name: "/model", Description: "open model picker or run /model <name>"},
	{Name: "/approve", Description: "approve a pending dangerous command"},
	{Name: "/reject", Description: "reject a pending dangerous command"},
	{Name: "/sessions", Description: "list recent saved sessions"},
	{Name: "/resume", Description: "resume a saved session by id"},
	{Name: "/fork", Description: "branch the current session into a new one"},
	{Name: "/clear", Description: "clear the transcript"},
	{Name: "/quit", Description: "exit the app"},
}

type commandDef struct {
	Name        string
	Description string
}

type chatMessage struct {
	role string
	body string
}

type queryResultMsg struct {
	prompt string
	reply  string
	err    error
}

type queryProgressMsg struct {
	event progress.Event
}

type selectionPoint struct {
	line int
	col  int
}

type tuiModel struct {
	ctx            context.Context
	engine         *engine.QueryEngine
	client         *llm.Client
	input          textinput.Model
	viewport       viewport.Model
	width          int
	height         int
	messages       []chatMessage
	pending        bool
	pendingProcess []string
	pendingStream  <-chan tea.Msg
	requestCancel  context.CancelFunc
	autoScroll     bool
	selecting      bool
	selectStart    selectionPoint
	selectEnd      selectionPoint
	showModelMenu  bool
	modelIndex     int
	commandMatches []commandDef
	models         []string
}

func newTUIModel(ctx context.Context, engine *engine.QueryEngine, client *llm.Client) tuiModel {
	ti := textinput.New()
	ti.Placeholder = "Explain this codebase"
	ti.Focus()
	ti.Prompt = "> "
	ti.CharLimit = 0

	vp := viewport.New(0, 0)
	vp.SetContent("")

	models := uniqueStrings([]string{
		client.Model(),
		"gpt-5.4",
		"gpt-5.4-mini",
		"gpt-4.1",
		"gpt-4.1-mini",
	})

	return tuiModel{
		ctx:        ctx,
		engine:     engine,
		client:     client,
		input:      ti,
		viewport:   vp,
		autoScroll: true,
		models:     models,
		messages:   toChatMessages(engine.SessionMessages()),
	}
}

func (m tuiModel) Init() tea.Cmd {
	return textinput.Blink
}

func (m tuiModel) Update(msg tea.Msg) (tea.Model, tea.Cmd) {
	switch msg := msg.(type) {
	case tea.WindowSizeMsg:
		m.width = msg.Width
		m.height = msg.Height
		m.viewport.Width = max(20, msg.Width-4)
		m.viewport.Height = max(8, msg.Height-8-inputAreaHeight(m))
		m.syncViewport()
		return m, nil

	case tea.MouseMsg:
		if next, handled := m.handleSelectionMouse(msg); handled {
			next.syncViewport()
			return next, nil
		}
		var cmd tea.Cmd
		m.viewport, cmd = m.viewport.Update(msg)
		m.autoScroll = m.viewport.AtBottom()
		m.syncViewport()
		return m, cmd

	case tea.KeyMsg:
		if m.showModelMenu {
			return m.updateModelMenu(msg)
		}

		switch msg.String() {
		case "ctrl+c":
			if m.pending && m.requestCancel != nil {
				m.requestCancel()
				m.requestCancel = nil
				m.messages = append(m.messages, chatMessage{
					role: "system",
					body: "Canceling active request...",
				})
				m.syncViewport()
				return m, nil
			}
			m.messages = append(m.messages, chatMessage{
				role: "system",
				body: "No active request to cancel. Use /quit to exit.",
			})
			m.syncViewport()
			return m, nil
		case "ctrl+y":
			next := m.copyLatestAssistantMessage()
			next.syncViewport()
			return next, nil
		case "enter":
			if m.pending {
				return m, nil
			}

			value := strings.TrimSpace(m.input.Value())
			if value == "" {
				return m, nil
			}

			if strings.HasPrefix(value, "/") {
				next, cmd := m.handleSlashCommand(value)
				next.input.SetValue("")
				next.refreshCommandHints()
				next.syncViewport()
				return next, cmd
			}

			m.pending = true
			m.pendingProcess = []string{"starting request"}
			m.autoScroll = true
			m.messages = append(m.messages, chatMessage{role: "user", body: value})
			m.input.SetValue("")
			m.refreshCommandHints()
			m.syncViewport()
			requestCtx, cancel := context.WithCancel(m.ctx)
			stream := makeQueryStream(requestCtx, m.engine, value)
			m.pendingStream = stream
			m.requestCancel = cancel
			return m, waitQueryStreamCmd(stream)
		}

	case queryProgressMsg:
		if msg.event.Message != "" {
			m.pendingProcess = append(m.pendingProcess, msg.event.Message)
			if len(m.pendingProcess) > 16 {
				m.pendingProcess = m.pendingProcess[len(m.pendingProcess)-16:]
			}
		}
		m.syncViewport()
		if m.pendingStream != nil {
			return m, waitQueryStreamCmd(m.pendingStream)
		}
		return m, nil

	case queryResultMsg:
		m.pending = false
		m.pendingProcess = nil
		m.pendingStream = nil
		m.requestCancel = nil
		if msg.err != nil {
			if errors.Is(msg.err, context.Canceled) {
				m.messages = append(m.messages, chatMessage{
					role: "system",
					body: "Request canceled.",
				})
				m.syncViewport()
				return m, nil
			}
			if pending := m.engine.PendingApproval(); pending != nil {
				m.messages = append(m.messages, chatMessage{
					role: "system",
					body: pending.Summary + "\nRun /approve to execute it or /reject to cancel.",
				})
			} else {
				m.messages = append(m.messages, chatMessage{role: "error", body: msg.err.Error()})
			}
		} else {
			m.messages = append(m.messages, chatMessage{role: "assistant", body: msg.reply})
		}
		m.syncViewport()
		return m, nil
	}

	var cmd tea.Cmd
	m.input, cmd = m.input.Update(msg)
	m.refreshCommandHints()
	return m, cmd
}

func (m tuiModel) View() string {
	header := m.renderHeader()
	body := m.viewport.View()
	inputArea := m.renderInputArea()
	footer := mutedStyle.Render(fmt.Sprintf("%s  •  100%% left  •  %s  •  %s", m.client.Model(), shortDir(), m.engine.SessionSummary()))
	if m.selecting {
		footer = mutedStyle.Render(fmt.Sprintf("%s  •  selecting text  •  release mouse to copy", m.client.Model()))
	}

	parts := []string{header, "", body, "", inputArea, "", footer}
	return pageStyle.Width(m.width).Height(m.height).Render(lipgloss.JoinVertical(lipgloss.Left, parts...))
}

func (m tuiModel) updateModelMenu(msg tea.KeyMsg) (tea.Model, tea.Cmd) {
	switch msg.String() {
	case "esc":
		m.showModelMenu = false
		return m, nil
	case "up", "k":
		if m.modelIndex > 0 {
			m.modelIndex--
		}
		return m, nil
	case "down", "j":
		if m.modelIndex < len(m.models)-1 {
			m.modelIndex++
		}
		return m, nil
	case "enter":
		if len(m.models) > 0 {
			m.client.SetModel(m.models[m.modelIndex])
			m.messages = append(m.messages, chatMessage{
				role: "system",
				body: fmt.Sprintf("Model switched to %s", m.client.Model()),
			})
			m.showModelMenu = false
			m.syncViewport()
		}
		return m, nil
	}
	return m, nil
}

func (m tuiModel) handleSlashCommand(input string) (tuiModel, tea.Cmd) {
	fields := strings.Fields(input)
	if len(fields) == 0 {
		return m, nil
	}

	switch fields[0] {
	case "/quit", "/exit":
		return m, tea.Quit
	case "/help":
		m.messages = append(m.messages, chatMessage{
			role: "system",
			body: "Commands: /help, /copy [last|session|visible], /tools, /model, /approve, /reject, /sessions, /resume <id>, /fork, /clear, /quit. Shortcuts: Ctrl+Y copies the latest assistant reply. Ctrl+C cancels the active request. Drag with the left mouse button over the transcript to copy selected text.",
		})
	case "/copy":
		target := "last"
		if len(fields) > 1 {
			target = strings.ToLower(strings.TrimSpace(fields[1]))
		}
		switch target {
		case "last":
			m = m.copyLatestAssistantMessage()
		case "session", "all":
			m = m.copySessionText()
		case "visible", "view":
			m = m.copyVisibleText()
		default:
			m.messages = append(m.messages, chatMessage{
				role: "error",
				body: "usage: /copy [last|session|visible]",
			})
		}
	case "/tools":
		m.messages = append(m.messages, chatMessage{
			role: "system",
			body: "Tools: " + strings.Join(m.engine.ToolNames(), ", "),
		})
	case "/sessions":
		sessions, err := m.engine.ListSessions(8)
		if err != nil {
			m.messages = append(m.messages, chatMessage{
				role: "error",
				body: err.Error(),
			})
			break
		}

		lines := make([]string, 0, len(sessions)+1)
		lines = append(lines, "Recent sessions:")
		for _, session := range sessions {
			line := session.ID
			if session.ParentID != "" {
				line += "  parent=" + session.ParentID
			}
			lines = append(lines, line)
		}
		m.messages = append(m.messages, chatMessage{
			role: "system",
			body: strings.Join(lines, "\n"),
		})
	case "/approve":
		output, err := m.engine.ApprovePending(m.ctx)
		if err != nil {
			m.messages = append(m.messages, chatMessage{
				role: "error",
				body: err.Error(),
			})
			break
		}
		m.messages = append(m.messages, chatMessage{
			role: "assistant",
			body: output,
		})
	case "/reject":
		m.messages = append(m.messages, chatMessage{
			role: "system",
			body: m.engine.RejectPending(),
		})
	case "/resume":
		if len(fields) < 2 {
			m.messages = append(m.messages, chatMessage{
				role: "error",
				body: "usage: /resume <session-id>",
			})
			break
		}
		if err := m.engine.ResumeSession(fields[1]); err != nil {
			m.messages = append(m.messages, chatMessage{
				role: "error",
				body: err.Error(),
			})
			break
		}
		m.messages = toChatMessages(m.engine.SessionMessages())
		m.messages = append(m.messages, chatMessage{
			role: "system",
			body: "Resumed session " + m.engine.SessionInfo().ID,
		})
	case "/fork":
		if err := m.engine.ForkSession(); err != nil {
			m.messages = append(m.messages, chatMessage{
				role: "error",
				body: err.Error(),
			})
			break
		}
		m.messages = toChatMessages(m.engine.SessionMessages())
		m.messages = append(m.messages, chatMessage{
			role: "system",
			body: "Forked into session " + m.engine.SessionInfo().ID,
		})
	case "/clear":
		m.engine.ClearSession()
		m.messages = nil
	case "/model":
		if len(fields) == 1 {
			m.showModelMenu = true
			m.modelIndex = indexOf(m.models, m.client.Model())
			if m.modelIndex < 0 {
				m.modelIndex = 0
			}
			return m, nil
		}

		modelName := fields[1]
		m.client.SetModel(modelName)
		m.models = uniqueStrings(append([]string{modelName}, m.models...))
		m.messages = append(m.messages, chatMessage{
			role: "system",
			body: fmt.Sprintf("Model switched to %s", modelName),
		})
	default:
		m.messages = append(m.messages, chatMessage{
			role: "error",
			body: "Unknown command. Try /help.",
		})
	}

	return m, nil
}

func (m *tuiModel) refreshCommandHints() {
	value := strings.TrimSpace(m.input.Value())
	if !strings.HasPrefix(value, "/") {
		m.commandMatches = nil
		return
	}

	m.commandMatches = nil
	for _, command := range slashCommands {
		if strings.HasPrefix(command.Name, value) || value == "/" {
			m.commandMatches = append(m.commandMatches, command)
		}
	}
}

func (m *tuiModel) syncViewport() {
	wasAtBottom := m.viewport.AtBottom()
	prevOffset := m.viewport.YOffset

	var builder strings.Builder
	for i, message := range m.messages {
		if i > 0 {
			builder.WriteString("\n\n")
		}
		builder.WriteString(renderMessage(message))
	}
	if m.pending {
		if builder.Len() > 0 {
			builder.WriteString("\n\n")
		}
		builder.WriteString(renderPendingProcess(m.pendingProcess))
	}
	m.viewport.SetContent(builder.String())
	if m.autoScroll || wasAtBottom {
		m.viewport.GotoBottom()
		m.autoScroll = true
		return
	}
	m.viewport.SetYOffset(prevOffset)
}

func (m tuiModel) handleSelectionMouse(msg tea.MouseMsg) (tuiModel, bool) {
	switch {
	case msg.Button == tea.MouseButtonLeft && msg.Action == tea.MouseActionPress:
		point, ok := m.mouseSelectionPoint(msg)
		if !ok {
			return m, false
		}
		m.selecting = true
		m.selectStart = point
		m.selectEnd = point
		m.autoScroll = false
		return m, true
	case msg.Button == tea.MouseButtonLeft && msg.Action == tea.MouseActionMotion:
		if !m.selecting {
			return m, false
		}
		point, ok := m.mouseSelectionPoint(msg)
		if ok {
			m.selectEnd = point
		}
		return m, true
	case msg.Action == tea.MouseActionRelease:
		if !m.selecting {
			return m, false
		}
		point, ok := m.mouseSelectionPoint(msg)
		if ok {
			m.selectEnd = point
		}
		selected := m.currentSelectionText()
		m.selecting = false
		if strings.TrimSpace(selected) == "" {
			return m, true
		}
		return m.copyText(selected, "Copied selected text to clipboard."), true
	default:
		return m, false
	}
}

func (m tuiModel) renderHeader() string {
	topBar := lipgloss.JoinHorizontal(
		lipgloss.Top,
		accentStyle.Render(shortDir()),
		"  ",
		userStyle.Render("gocode"),
	)

	info := cardStyle.Width(max(32, min(68, m.width-6))).Render(
		userStyle.Render(">_ OpenAI Codex") + mutedStyle.Render(" (v0.107.0)") + "\n\n" +
			mutedStyle.Render("model:    ") + userStyle.Render(m.client.Model()) + "    " + accentStyle.Render("/model") + mutedStyle.Render(" to change") + "\n" +
			mutedStyle.Render("directory: ") + shortDir(),
	)

	release := cardStyle.Width(max(32, min(72, m.width-6))).Render(
		"See full release notes:\n" + accentStyle.Render("https://github.com/openai/codex/releases/latest"),
	)

	tip := "Tip: " + userStyle.Render("New Build faster with Codex.")
	return headerStyle.Render(lipgloss.JoinVertical(lipgloss.Left, topBar, "", release, info, "", tip))
}

func (m tuiModel) renderInputArea() string {
	inputWidth := max(20, m.width-4)
	m.input.Width = inputWidth - 4

	currentInput := oldInputStyle.Width(inputWidth).Render(m.input.View())
	sections := []string{currentInput}

	if len(m.commandMatches) > 0 {
		sections = append(sections, m.renderCommandHints())
	}
	if m.showModelMenu {
		sections = append(sections, m.renderModelMenu())
	}

	return lipgloss.JoinVertical(lipgloss.Left, sections...)
}

func (m tuiModel) renderCommandHints() string {
	lines := make([]string, 0, len(m.commandMatches))
	for _, command := range m.commandMatches {
		lines = append(lines, mutedStyle.Render(command.Name+"  "+command.Description))
	}
	return commandHintStyle.Render(strings.Join(lines, "\n"))
}

func (m tuiModel) renderModelMenu() string {
	lines := []string{mutedStyle.Render("select model with ↑/↓ and enter")}
	for i, model := range m.models {
		line := model
		if model == m.client.Model() {
			line += "  (current)"
		}
		if i == m.modelIndex {
			lines = append(lines, selectedItemStyle.Render(line))
		} else {
			lines = append(lines, line)
		}
	}
	return commandHintStyle.Render(strings.Join(lines, "\n"))
}

func renderMessage(message chatMessage) string {
	switch message.role {
	case "user":
		return oldInputStyle.Width(max(20, lipgloss.Width(message.body)+4)).Render(promptStyle.Render("> ") + message.body)
	case "assistant":
		return renderAssistantMessage(message.body)
	case "error":
		return renderErrorMessage(message.body)
	default:
		return mutedStyle.Render(message.body)
	}
}

func (m tuiModel) mouseSelectionPoint(msg tea.MouseMsg) (selectionPoint, bool) {
	bodyTop := lipgloss.Height(m.renderHeader()) + 1
	bodyBottom := bodyTop + m.viewport.Height - 1
	if msg.Y < bodyTop || msg.Y > bodyBottom {
		return selectionPoint{}, false
	}

	lines := renderedTranscriptLines(m.messages, m.pending, m.pendingProcess)
	if len(lines) == 0 {
		return selectionPoint{}, false
	}

	lineIndex := m.viewport.YOffset + (msg.Y - bodyTop)
	if lineIndex < 0 {
		lineIndex = 0
	}
	if lineIndex >= len(lines) {
		lineIndex = len(lines) - 1
	}

	col := clampInt(msg.X, 0, len([]rune(lines[lineIndex])))
	return selectionPoint{line: lineIndex, col: col}, true
}

func (m tuiModel) currentSelectionText() string {
	lines := renderedTranscriptLines(m.messages, m.pending, m.pendingProcess)
	if len(lines) == 0 {
		return ""
	}

	start, end := normalizeSelection(m.selectStart, m.selectEnd)
	if start.line < 0 || end.line >= len(lines) {
		return ""
	}

	var selected []string
	for i := start.line; i <= end.line; i++ {
		runes := []rune(lines[i])
		switch {
		case start.line == end.line:
			left := clampInt(start.col, 0, len(runes))
			right := clampInt(end.col, 0, len(runes))
			selected = append(selected, string(runes[left:right]))
		case i == start.line:
			left := clampInt(start.col, 0, len(runes))
			selected = append(selected, string(runes[left:]))
		case i == end.line:
			right := clampInt(end.col, 0, len(runes))
			selected = append(selected, string(runes[:right]))
		default:
			selected = append(selected, string(runes))
		}
	}
	return strings.TrimRight(strings.Join(selected, "\n"), "\n")
}

func (m tuiModel) copyLatestAssistantMessage() tuiModel {
	for i := len(m.messages) - 1; i >= 0; i-- {
		if m.messages[i].role != "assistant" {
			continue
		}
		return m.copyText(m.messages[i].body, "Copied latest assistant reply to clipboard.")
	}
	m.messages = append(m.messages, chatMessage{
		role: "error",
		body: "no assistant reply available to copy",
	})
	return m
}

func (m tuiModel) copySessionText() tuiModel {
	text := buildPlainTranscript(m.messages, m.pending, m.pendingProcess)
	if strings.TrimSpace(text) == "" {
		m.messages = append(m.messages, chatMessage{
			role: "error",
			body: "no session content available to copy",
		})
		return m
	}
	return m.copyText(text, "Copied full session transcript to clipboard.")
}

func (m tuiModel) copyVisibleText() tuiModel {
	text := visibleTranscriptWindow(
		buildPlainTranscript(m.messages, m.pending, m.pendingProcess),
		m.viewport.YOffset,
		m.viewport.Height,
	)
	if strings.TrimSpace(text) == "" {
		m.messages = append(m.messages, chatMessage{
			role: "error",
			body: "no visible content available to copy",
		})
		return m
	}
	return m.copyText(text, "Copied visible viewport content to clipboard.")
}

func (m tuiModel) copyText(text, successMessage string) tuiModel {
	if err := clipboard.WriteAll(text); err != nil {
		m.messages = append(m.messages, chatMessage{
			role: "error",
			body: "clipboard copy failed: " + err.Error(),
		})
		return m
	}
	m.messages = append(m.messages, chatMessage{
		role: "system",
		body: successMessage,
	})
	return m
}

func toChatMessages(messages []llm.Message) []chatMessage {
	out := make([]chatMessage, 0, len(messages))
	for _, message := range messages {
		out = append(out, chatMessage{
			role: message.Role,
			body: message.Text,
		})
	}
	return out
}

func pendingLabel(pending bool) string {
	if pending {
		return "working"
	}
	return "ready"
}

func makeQueryStream(ctx context.Context, engine *engine.QueryEngine, prompt string) <-chan tea.Msg {
	stream := make(chan tea.Msg, 128)
	go func() {
		defer close(stream)

		start := time.Now()
		result, err := engine.SubmitWithProgress(ctx, prompt, func(event progress.Event) {
			stream <- queryProgressMsg{event: event}
		})
		if err != nil {
			stream <- queryResultMsg{prompt: prompt, err: err}
			return
		}

		reply := result.Render()
		if elapsed := time.Since(start).Round(time.Millisecond); elapsed > 0 {
			reply += fmt.Sprintf("\n\ncompleted in %s", elapsed)
		}
		stream <- queryResultMsg{prompt: prompt, reply: reply}
	}()
	return stream
}

func waitQueryStreamCmd(stream <-chan tea.Msg) tea.Cmd {
	return func() tea.Msg {
		msg, ok := <-stream
		if !ok {
			return nil
		}
		return msg
	}
}

func shortDir() string {
	wd, err := filepath.Abs(".")
	if err != nil {
		return "."
	}
	home, err := os.UserHomeDir()
	if err == nil && home != "" && strings.HasPrefix(wd, home) {
		return "~" + strings.TrimPrefix(wd, home)
	}
	return wd
}

func uniqueStrings(items []string) []string {
	seen := map[string]bool{}
	out := make([]string, 0, len(items))
	for _, item := range items {
		item = strings.TrimSpace(item)
		if item == "" || seen[item] {
			continue
		}
		seen[item] = true
		out = append(out, item)
	}
	return out
}

func indexOf(items []string, target string) int {
	for i, item := range items {
		if item == target {
			return i
		}
	}
	return -1
}

func max(a, b int) int {
	if a > b {
		return a
	}
	return b
}

func inputAreaHeight(m tuiModel) int {
	height := 3
	if len(m.commandMatches) > 0 {
		height += len(m.commandMatches) + 2
	}
	if m.showModelMenu {
		height += len(m.models) + 3
	}
	return height
}

func renderAssistantMessage(body string) string {
	lines := strings.Split(strings.TrimSpace(body), "\n")
	if len(lines) == 0 {
		return "•"
	}

	var out []string
	for i, line := range lines {
		line = strings.TrimRight(line, " ")
		if line == "" {
			out = append(out, "")
			continue
		}
		prefix := "  "
		if i == 0 {
			prefix = "• "
		}
		out = append(out, assistantStyle.Render(prefix+line))
	}
	return strings.Join(out, "\n")
}

func renderErrorMessage(body string) string {
	lines := strings.Split(strings.TrimSpace(body), "\n")
	if len(lines) == 0 {
		return errorStyle.Render("• error")
	}

	var out []string
	for i, line := range lines {
		line = strings.TrimRight(line, " ")
		if line == "" {
			out = append(out, "")
			continue
		}
		prefix := "  "
		if i == 0 {
			prefix = "• "
			line = "error: " + line
		}
		out = append(out, errorStyle.Render(prefix+line))
	}
	return strings.Join(out, "\n")
}

func buildPlainTranscript(messages []chatMessage, pending bool, pendingProcess []string) string {
	var sections []string
	for _, message := range messages {
		body := strings.TrimSpace(message.body)
		if body == "" {
			continue
		}
		switch message.role {
		case "user":
			sections = append(sections, "> "+body)
		case "assistant":
			sections = append(sections, body)
		case "error":
			sections = append(sections, "error: "+body)
		default:
			sections = append(sections, body)
		}
	}
	if pending {
		if process := strings.TrimSpace(strings.Join(pendingProcess, "\n")); process != "" {
			sections = append(sections, "process:\n"+process)
		}
	}
	return strings.Join(sections, "\n\n")
}

func visibleTranscriptWindow(text string, offset, height int) string {
	lines := strings.Split(strings.ReplaceAll(text, "\r\n", "\n"), "\n")
	if len(lines) == 0 || height <= 0 {
		return ""
	}
	if offset < 0 {
		offset = 0
	}
	if offset >= len(lines) {
		return ""
	}
	end := offset + height
	if end > len(lines) {
		end = len(lines)
	}
	return strings.Join(lines[offset:end], "\n")
}

func renderedTranscriptLines(messages []chatMessage, pending bool, pendingProcess []string) []string {
	var builder strings.Builder
	for i, message := range messages {
		if i > 0 {
			builder.WriteString("\n\n")
		}
		builder.WriteString(ansi.Strip(renderMessage(message)))
	}
	if pending {
		if builder.Len() > 0 {
			builder.WriteString("\n\n")
		}
		builder.WriteString(ansi.Strip(renderPendingProcess(pendingProcess)))
	}
	return strings.Split(strings.ReplaceAll(builder.String(), "\r\n", "\n"), "\n")
}

func normalizeSelection(a, b selectionPoint) (selectionPoint, selectionPoint) {
	if a.line > b.line || (a.line == b.line && a.col > b.col) {
		return b, a
	}
	return a, b
}

func clampInt(value, low, high int) int {
	if value < low {
		return low
	}
	if value > high {
		return high
	}
	return value
}

func renderPendingProcess(lines []string) string {
	if len(lines) == 0 {
		return mutedStyle.Render("• thinking...")
	}

	var out []string
	out = append(out, mutedStyle.Render("• process"))
	for _, line := range lines {
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		out = append(out, mutedStyle.Render("  ")+assistantStyle.Render(line))
	}
	return strings.Join(out, "\n")
}

func min(a, b int) int {
	if a < b {
		return a
	}
	return b
}
