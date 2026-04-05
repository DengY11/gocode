package llm

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"minicodex/internal/tools"
)

type Client struct {
	mu         sync.RWMutex
	apiKey     string
	baseURL    string
	model      string
	httpClient *http.Client
}

const maxRequestRetries = 5

type apiError struct {
	StatusCode int
	Body       string
}

func (e *apiError) Error() string {
	if strings.TrimSpace(e.Body) == "" {
		return fmt.Sprintf("responses api error: status %d", e.StatusCode)
	}
	return fmt.Sprintf("responses api error: status %d: %s", e.StatusCode, e.Body)
}

type TextRequest struct {
	System  string
	Input   string
	History []Message
}

type AgentRequest struct {
	System  string
	Input   string
	Tools   []tools.Definition
	History []Message
}

type Message struct {
	Role string
	Text string
}

type AgentResponse struct {
	Text      string
	ToolCalls []ToolCall
}

type ToolCall struct {
	Name string
	Args string
}

type requestBody struct {
	Model              string           `json:"model"`
	Input              any              `json:"input"`
	Tools              []toolDefinition `json:"tools,omitempty"`
	PreviousResponseID string           `json:"previous_response_id,omitempty"`
	ParallelToolCalls  bool             `json:"parallel_tool_calls"`
}

type chatCompletionsRequest struct {
	Model             string                  `json:"model"`
	Messages          []chatCompletionMessage `json:"messages"`
	Tools             []chatToolDefinition    `json:"tools,omitempty"`
	ToolChoice        string                  `json:"tool_choice,omitempty"`
	ParallelToolCalls bool                    `json:"parallel_tool_calls,omitempty"`
}

type chatCompletionMessage struct {
	Role       string         `json:"role"`
	Content    string         `json:"content,omitempty"`
	ToolCallID string         `json:"tool_call_id,omitempty"`
	ToolCalls  []chatToolCall `json:"tool_calls,omitempty"`
}

type chatToolDefinition struct {
	Type     string           `json:"type"`
	Function chatToolFunction `json:"function"`
}

type chatToolFunction struct {
	Name        string         `json:"name"`
	Description string         `json:"description,omitempty"`
	Parameters  map[string]any `json:"parameters,omitempty"`
}

type chatToolCall struct {
	ID       string               `json:"id"`
	Type     string               `json:"type"`
	Function chatToolFunctionCall `json:"function"`
}

type chatToolFunctionCall struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

type chatCompletionsResponse struct {
	Choices []chatChoice `json:"choices"`
}

type chatChoice struct {
	Message chatCompletionMessage `json:"message"`
}

type toolDefinition struct {
	Type        string         `json:"type"`
	Name        string         `json:"name"`
	Description string         `json:"description"`
	Parameters  map[string]any `json:"parameters"`
	Strict      bool           `json:"strict"`
}

type responseBody struct {
	ID     string       `json:"id"`
	Output []outputItem `json:"output"`
}

type outputItem struct {
	Type      string         `json:"type"`
	Name      string         `json:"name"`
	Arguments string         `json:"arguments"`
	CallID    string         `json:"call_id"`
	Content   []contentItem  `json:"content"`
	Role      string         `json:"role"`
	Status    string         `json:"status"`
	Extra     map[string]any `json:"-"`
}

type contentItem struct {
	Type string `json:"type"`
	Text string `json:"text"`
}

type inputMessage struct {
	Role    string         `json:"role,omitempty"`
	Type    string         `json:"type,omitempty"`
	Content []contentItem  `json:"content,omitempty"`
	CallID  string         `json:"call_id,omitempty"`
	Output  string         `json:"output,omitempty"`
	Extra   map[string]any `json:"-"`
}

func NewClientFromEnv() *Client {
	config := loadConfig()

	baseURL := strings.TrimRight(strings.TrimSpace(firstNonEmpty(
		os.Getenv("OPENAI_BASE_URL"),
		config.BaseURL,
	)), "/")
	if baseURL == "" {
		baseURL = "https://api.openai.com/v1"
	}

	model := strings.TrimSpace(firstNonEmpty(
		os.Getenv("OPENAI_MODEL"),
		config.Model,
	))
	if model == "" {
		model = "gpt-4.1-mini"
	}

	return &Client{
		apiKey:  strings.TrimSpace(firstNonEmpty(os.Getenv("OPENAI_API_KEY"), config.APIKey)),
		baseURL: baseURL,
		model:   model,
		httpClient: &http.Client{
			Timeout: 90 * time.Second,
		},
	}
}

func (c *Client) RunAgent(ctx context.Context, request AgentRequest) (AgentResponse, error) {
	if err := c.validate(); err != nil {
		return AgentResponse{}, err
	}

	model := c.Model()

	toolDefs := make([]toolDefinition, 0, len(request.Tools))
	for _, definition := range request.Tools {
		toolDefs = append(toolDefs, toolDefinition{
			Type:        "function",
			Name:        definition.Name,
			Description: definition.Description,
			Parameters:  definition.Schema,
			Strict:      true,
		})
	}

	body := requestBody{
		Model:             model,
		Input:             append(buildHistoryInput(request.History, request.System), userMessage(request.Input)),
		Tools:             toolDefs,
		ParallelToolCalls: true,
	}

	traceCalls := []ToolCall{}
	for turn := 0; turn < 8; turn++ {
		response, err := c.createResponse(ctx, body)
		if err != nil {
			if shouldFallbackToChatCompletions(err) {
				return c.runAgentWithChatCompletions(ctx, request)
			}
			return AgentResponse{}, err
		}

		text := extractText(response.Output)
		functionCalls := extractFunctionCalls(response.Output)
		if len(functionCalls) == 0 {
			return AgentResponse{
				Text:      strings.TrimSpace(text),
				ToolCalls: traceCalls,
			}, nil
		}

		outputs := make([]inputMessage, 0, len(functionCalls))
		for _, call := range functionCalls {
			traceCalls = append(traceCalls, ToolCall{Name: call.Name, Args: call.Arguments})

			definition, ok := findTool(request.Tools, call.Name)
			if !ok {
				return AgentResponse{}, fmt.Errorf("model requested unknown tool: %s", call.Name)
			}

			result, err := definition.Handler.Handle(ctx, json.RawMessage(call.Arguments))
			if err != nil {
				result = "tool error: " + err.Error()
			}

			outputs = append(outputs, inputMessage{
				Type:   "function_call_output",
				CallID: call.CallID,
				Output: result,
			})
		}

		body = requestBody{
			Model:              model,
			Input:              outputs,
			Tools:              toolDefs,
			PreviousResponseID: response.ID,
			ParallelToolCalls:  true,
		}
	}

	return AgentResponse{}, fmt.Errorf("agent exceeded maximum tool-call turns")
}

func (c *Client) CompleteText(ctx context.Context, request TextRequest) (string, error) {
	if err := c.validate(); err != nil {
		return "", err
	}

	response, err := c.createResponse(ctx, requestBody{
		Model:             c.Model(),
		Input:             append(buildHistoryInput(request.History, request.System), userMessage(request.Input)),
		ParallelToolCalls: false,
	})
	if err != nil {
		if shouldFallbackToChatCompletions(err) {
			return c.completeTextWithChatCompletions(ctx, request)
		}
		return "", err
	}

	text := strings.TrimSpace(extractText(response.Output))
	if text == "" {
		return "", fmt.Errorf("model returned no text")
	}
	return text, nil
}

func (c *Client) runAgentWithChatCompletions(ctx context.Context, request AgentRequest) (AgentResponse, error) {
	model := c.Model()
	messages := buildChatMessages(request.History, request.System, request.Input)
	tools := make([]chatToolDefinition, 0, len(request.Tools))
	for _, definition := range request.Tools {
		tools = append(tools, chatToolDefinition{
			Type: "function",
			Function: chatToolFunction{
				Name:        definition.Name,
				Description: definition.Description,
				Parameters:  definition.Schema,
			},
		})
	}

	traceCalls := []ToolCall{}
	for turn := 0; turn < 8; turn++ {
		response, err := c.createChatCompletion(ctx, chatCompletionsRequest{
			Model:             model,
			Messages:          messages,
			Tools:             tools,
			ToolChoice:        "auto",
			ParallelToolCalls: true,
		})
		if err != nil {
			return AgentResponse{}, err
		}
		if len(response.Choices) == 0 {
			return AgentResponse{}, fmt.Errorf("chat completions returned no choices")
		}

		message := response.Choices[0].Message
		if len(message.ToolCalls) == 0 {
			return AgentResponse{
				Text:      strings.TrimSpace(message.Content),
				ToolCalls: traceCalls,
			}, nil
		}

		messages = append(messages, message)
		for _, call := range message.ToolCalls {
			traceCalls = append(traceCalls, ToolCall{
				Name: call.Function.Name,
				Args: call.Function.Arguments,
			})

			definition, ok := findTool(request.Tools, call.Function.Name)
			if !ok {
				return AgentResponse{}, fmt.Errorf("model requested unknown tool: %s", call.Function.Name)
			}

			result, err := definition.Handler.Handle(ctx, json.RawMessage(call.Function.Arguments))
			if err != nil {
				result = "tool error: " + err.Error()
			}

			messages = append(messages, chatCompletionMessage{
				Role:       "tool",
				ToolCallID: call.ID,
				Content:    result,
			})
		}
	}

	return AgentResponse{}, fmt.Errorf("chat completions agent exceeded maximum tool-call turns")
}

func (c *Client) completeTextWithChatCompletions(ctx context.Context, request TextRequest) (string, error) {
	response, err := c.createChatCompletion(ctx, chatCompletionsRequest{
		Model:    c.Model(),
		Messages: buildChatMessages(request.History, request.System, request.Input),
	})
	if err != nil {
		return "", err
	}
	if len(response.Choices) == 0 {
		return "", fmt.Errorf("chat completions returned no choices")
	}
	text := strings.TrimSpace(response.Choices[0].Message.Content)
	if text == "" {
		return "", fmt.Errorf("chat completions returned no text")
	}
	return text, nil
}

func (c *Client) validate() error {
	c.mu.RLock()
	defer c.mu.RUnlock()
	if c.apiKey == "" {
		return fmt.Errorf("missing OPENAI_API_KEY")
	}
	return nil
}

func (c *Client) Model() string {
	c.mu.RLock()
	defer c.mu.RUnlock()
	return c.model
}

func (c *Client) SetModel(model string) {
	model = strings.TrimSpace(model)
	if model == "" {
		return
	}

	c.mu.Lock()
	c.model = model
	c.mu.Unlock()
}

func (c *Client) createResponse(ctx context.Context, body requestBody) (responseBody, error) {
	payload, err := json.Marshal(body)
	if err != nil {
		return responseBody{}, err
	}

	var lastErr error
	for attempt := 0; attempt < maxRequestRetries; attempt++ {
		req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.baseURL+"/responses", bytes.NewReader(payload))
		if err != nil {
			return responseBody{}, err
		}

		req.Header.Set("Authorization", "Bearer "+c.apiKey)
		req.Header.Set("Content-Type", "application/json")

		resp, err := c.httpClient.Do(req)
		if err != nil {
			lastErr = err
		} else {
			data, readErr := io.ReadAll(resp.Body)
			resp.Body.Close()
			if readErr != nil {
				return responseBody{}, readErr
			}

			if resp.StatusCode < 300 {
				var decoded responseBody
				if err := json.Unmarshal(data, &decoded); err != nil {
					return responseBody{}, err
				}
				return decoded, nil
			}

			lastErr = &apiError{
				StatusCode: resp.StatusCode,
				Body:       truncateErrorBody(string(data)),
			}
			if !isRetryableStatus(resp.StatusCode) {
				return responseBody{}, lastErr
			}
		}

		if attempt < maxRequestRetries-1 {
			select {
			case <-ctx.Done():
				return responseBody{}, ctx.Err()
			case <-time.After(time.Duration(attempt+1) * 700 * time.Millisecond):
			}
		}
	}

	return responseBody{}, lastErr
}

func (c *Client) createChatCompletion(ctx context.Context, body chatCompletionsRequest) (chatCompletionsResponse, error) {
	payload, err := json.Marshal(body)
	if err != nil {
		return chatCompletionsResponse{}, err
	}

	var lastErr error
	for attempt := 0; attempt < maxRequestRetries; attempt++ {
		req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.baseURL+"/chat/completions", bytes.NewReader(payload))
		if err != nil {
			return chatCompletionsResponse{}, err
		}

		req.Header.Set("Authorization", "Bearer "+c.apiKey)
		req.Header.Set("Content-Type", "application/json")

		resp, err := c.httpClient.Do(req)
		if err != nil {
			lastErr = err
		} else {
			data, readErr := io.ReadAll(resp.Body)
			resp.Body.Close()
			if readErr != nil {
				return chatCompletionsResponse{}, readErr
			}

			if resp.StatusCode < 300 {
				var decoded chatCompletionsResponse
				if err := json.Unmarshal(data, &decoded); err != nil {
					return chatCompletionsResponse{}, err
				}
				return decoded, nil
			}

			lastErr = &apiError{
				StatusCode: resp.StatusCode,
				Body:       truncateErrorBody(string(data)),
			}
			if !isRetryableStatus(resp.StatusCode) {
				return chatCompletionsResponse{}, lastErr
			}
		}

		if attempt < maxRequestRetries-1 {
			select {
			case <-ctx.Done():
				return chatCompletionsResponse{}, ctx.Err()
			case <-time.After(time.Duration(attempt+1) * 700 * time.Millisecond):
			}
		}
	}

	return chatCompletionsResponse{}, lastErr
}

func systemMessage(text string) inputMessage {
	return inputMessage{
		Role: "system",
		Content: []contentItem{{
			Type: "input_text",
			Text: text,
		}},
	}
}

func userMessage(text string) inputMessage {
	return inputMessage{
		Role: "user",
		Content: []contentItem{{
			Type: "input_text",
			Text: text,
		}},
	}
}

func buildHistoryInput(history []Message, system string) []inputMessage {
	if len(history) == 0 {
		return []inputMessage{systemMessage(system)}
	}

	var transcript strings.Builder
	for _, item := range history {
		role := strings.TrimSpace(item.Role)
		text := strings.TrimSpace(item.Text)
		if role == "" || text == "" {
			continue
		}
		if role != "system" && role != "user" && role != "assistant" {
			continue
		}
		transcript.WriteString(role)
		transcript.WriteString(": ")
		transcript.WriteString(text)
		transcript.WriteString("\n\n")
	}

	systemWithContext := strings.TrimSpace(system)
	if transcript.Len() > 0 {
		systemWithContext += "\n\nConversation context:\n" + strings.TrimSpace(transcript.String())
	}
	return []inputMessage{systemMessage(systemWithContext)}
}

func isRetryableStatus(statusCode int) bool {
	return statusCode == http.StatusBadGateway ||
		statusCode == http.StatusServiceUnavailable ||
		statusCode == http.StatusGatewayTimeout
}

func truncateErrorBody(body string) string {
	body = strings.TrimSpace(body)
	if len(body) <= 300 {
		return body
	}
	return body[:300] + "..."
}

func shouldFallbackToChatCompletions(err error) bool {
	var apiErr *apiError
	return errors.As(err, &apiErr) && isRetryableStatus(apiErr.StatusCode)
}

func buildChatMessages(history []Message, system, input string) []chatCompletionMessage {
	systemWithContext := system
	if transcript := historyTranscript(history); transcript != "" {
		systemWithContext = strings.TrimSpace(system) + "\n\nConversation context:\n" + transcript
	}

	return []chatCompletionMessage{
		{Role: "system", Content: systemWithContext},
		{Role: "user", Content: input},
	}
}

func historyTranscript(history []Message) string {
	var transcript strings.Builder
	for _, item := range history {
		role := strings.TrimSpace(item.Role)
		text := strings.TrimSpace(item.Text)
		if role == "" || text == "" {
			continue
		}
		if role != "system" && role != "user" && role != "assistant" {
			continue
		}
		transcript.WriteString(role)
		transcript.WriteString(": ")
		transcript.WriteString(text)
		transcript.WriteString("\n\n")
	}
	return strings.TrimSpace(transcript.String())
}

func findTool(definitions []tools.Definition, name string) (tools.Definition, bool) {
	for _, definition := range definitions {
		if definition.Name == name {
			return definition, true
		}
	}
	return tools.Definition{}, false
}

func extractText(items []outputItem) string {
	var builder strings.Builder
	for _, item := range items {
		if item.Type != "message" {
			continue
		}
		for _, content := range item.Content {
			if content.Type == "output_text" || content.Type == "text" {
				builder.WriteString(content.Text)
			}
		}
	}
	return builder.String()
}

type functionCall struct {
	Name      string
	Arguments string
	CallID    string
}

func extractFunctionCalls(items []outputItem) []functionCall {
	calls := []functionCall{}
	for _, item := range items {
		if item.Type != "function_call" {
			continue
		}
		calls = append(calls, functionCall{
			Name:      item.Name,
			Arguments: item.Arguments,
			CallID:    item.CallID,
		})
	}
	return calls
}

type localConfig struct {
	APIKey  string
	Model   string
	BaseURL string
}

type codexAuthFile struct {
	APIKey string `json:"OPENAI_API_KEY"`
}

func loadConfig() localConfig {
	homeDir, err := os.UserHomeDir()
	if err != nil || homeDir == "" {
		return localConfig{}
	}

	codexDir := filepath.Join(homeDir, ".codex")
	auth := readAuthFile(filepath.Join(codexDir, "auth.json"))
	model, baseURL := readConfigToml(filepath.Join(codexDir, "config.toml"))

	return localConfig{
		APIKey:  auth,
		Model:   model,
		BaseURL: baseURL,
	}
}

func readAuthFile(path string) string {
	data, err := os.ReadFile(path)
	if err != nil {
		return ""
	}

	var decoded codexAuthFile
	if err := json.Unmarshal(data, &decoded); err != nil {
		return ""
	}

	return strings.TrimSpace(decoded.APIKey)
}

func readConfigToml(path string) (model string, baseURL string) {
	data, err := os.ReadFile(path)
	if err != nil {
		return "", ""
	}

	lines := strings.Split(string(data), "\n")
	currentSection := ""
	for _, rawLine := range lines {
		line := strings.TrimSpace(rawLine)
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}

		if idx := strings.Index(line, "#"); idx >= 0 {
			line = strings.TrimSpace(line[:idx])
		}
		if line == "" {
			continue
		}

		if strings.HasPrefix(line, "[") && strings.HasSuffix(line, "]") {
			currentSection = strings.TrimSpace(line[1 : len(line)-1])
			continue
		}

		key, value, ok := parseTomlKV(line)
		if !ok {
			continue
		}

		switch {
		case currentSection == "" && key == "model":
			model = value
		case currentSection == "model_providers.OpenAI" && key == "base_url":
			baseURL = normalizeBaseURL(value)
		}
	}

	return strings.TrimSpace(model), strings.TrimSpace(baseURL)
}

func parseTomlKV(line string) (key string, value string, ok bool) {
	idx := strings.Index(line, "=")
	if idx < 0 {
		return "", "", false
	}

	key = strings.TrimSpace(line[:idx])
	value = strings.TrimSpace(line[idx+1:])
	value = strings.Trim(value, `"`)
	if key == "" {
		return "", "", false
	}
	return key, value, true
}

func normalizeBaseURL(value string) string {
	trimmed := strings.TrimRight(strings.TrimSpace(value), "/")
	if trimmed == "" {
		return ""
	}
	if strings.HasSuffix(trimmed, "/v1") {
		return trimmed
	}
	return trimmed + "/v1"
}

func firstNonEmpty(values ...string) string {
	for _, value := range values {
		if strings.TrimSpace(value) != "" {
			return value
		}
	}
	return ""
}
