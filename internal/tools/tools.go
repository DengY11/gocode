package tools

import (
	"context"
	"encoding/json"
	"fmt"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
)

type Definition struct {
	Name        string
	Description string
	Schema      map[string]any
	Handler     Handler
}

type Handler interface {
	Handle(ctx context.Context, args json.RawMessage) (string, error)
}

type Registry struct {
	definitions map[string]Definition
}

type ApprovalRequiredError struct {
	Tool    string
	Summary string
	Payload json.RawMessage
}

func (e *ApprovalRequiredError) Error() string {
	return e.Summary
}

func NewRegistry(definitions ...Definition) *Registry {
	items := make(map[string]Definition, len(definitions))
	for _, definition := range definitions {
		items[definition.Name] = definition
	}
	return &Registry{definitions: items}
}

func (r *Registry) Get(name string) (Definition, bool) {
	definition, ok := r.definitions[name]
	return definition, ok
}

func (r *Registry) Names() []string {
	names := make([]string, 0, len(r.definitions))
	for name := range r.definitions {
		names = append(names, name)
	}
	return names
}

func (r *Registry) Definitions() []Definition {
	out := make([]Definition, 0, len(r.definitions))
	for _, definition := range r.definitions {
		out = append(out, definition)
	}
	return out
}

type shellArgs struct {
	Command   string `json:"command"`
	Confirmed bool   `json:"confirmed,omitempty"`
}

type ShellTool struct{}

func NewShellTool() Definition {
	return Definition{
		Name:        "shell",
		Description: "Run a shell command in the current workspace. Dangerous delete commands require explicit user approval.",
		Schema: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"command": map[string]any{
					"type":        "string",
					"description": "Command to run with zsh -lc.",
				},
			},
			"required":             []string{"command"},
			"additionalProperties": false,
		},
		Handler: &ShellTool{},
	}
}

func (t *ShellTool) Handle(ctx context.Context, args json.RawMessage) (string, error) {
	var payload shellArgs
	if err := json.Unmarshal(args, &payload); err != nil {
		return "", fmt.Errorf("invalid shell args: %w", err)
	}
	if strings.TrimSpace(payload.Command) == "" {
		return "", fmt.Errorf("shell command is empty")
	}

	if !payload.Confirmed && requiresApproval(payload.Command) {
		raw, _ := json.Marshal(payload)
		return "", &ApprovalRequiredError{
			Tool:    "shell",
			Summary: fmt.Sprintf("shell command requires approval: %s", payload.Command),
			Payload: raw,
		}
	}

	cmd := exec.CommandContext(ctx, "zsh", "-lc", payload.Command)
	output, err := cmd.CombinedOutput()
	if err != nil {
		return "", fmt.Errorf("shell failed: %w\n%s", err, strings.TrimSpace(string(output)))
	}
	return strings.TrimSpace(string(output)), nil
}

func requiresApproval(command string) bool {
	fields := strings.Fields(strings.ToLower(command))
	for _, field := range fields {
		if field == "rm" || strings.HasPrefix(field, "rm") {
			return true
		}
	}
	return false
}

type listFilesArgs struct {
	Path      string `json:"path"`
	Recursive bool   `json:"recursive"`
	Limit     int    `json:"limit"`
}

type ListFilesTool struct{}

func NewListFilesTool() Definition {
	return Definition{
		Name:        "listfiles",
		Description: "List files and directories in the workspace.",
		Schema: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"path": map[string]any{
					"type":        "string",
					"description": "Directory path to inspect. Defaults to current directory.",
				},
				"recursive": map[string]any{
					"type":        "boolean",
					"description": "Whether to recursively list nested files.",
				},
				"limit": map[string]any{
					"type":        "integer",
					"description": "Maximum number of entries to return. Defaults to 200.",
				},
			},
			"additionalProperties": false,
		},
		Handler: &ListFilesTool{},
	}
}

func (t *ListFilesTool) Handle(_ context.Context, args json.RawMessage) (string, error) {
	var payload listFilesArgs
	if len(args) > 0 {
		if err := json.Unmarshal(args, &payload); err != nil {
			return "", fmt.Errorf("invalid listfiles args: %w", err)
		}
	}

	root := strings.TrimSpace(payload.Path)
	if root == "" {
		root = "."
	}
	limit := payload.Limit
	if limit <= 0 {
		limit = 200
	}

	entries := []string{}
	if payload.Recursive {
		err := filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
			if err != nil {
				return err
			}
			entries = append(entries, path)
			if len(entries) >= limit {
				return fs.SkipAll
			}
			return nil
		})
		if err != nil {
			return "", err
		}
	} else {
		items, err := os.ReadDir(root)
		if err != nil {
			return "", err
		}
		for _, item := range items {
			name := item.Name()
			if item.IsDir() {
				name += "/"
			}
			entries = append(entries, filepath.Join(root, name))
			if len(entries) >= limit {
				break
			}
		}
	}

	sort.Strings(entries)
	return strings.Join(entries, "\n"), nil
}

type readFileArgs struct {
	Path string `json:"path"`
}

type ReadFileTool struct{}

func NewReadFileTool() Definition {
	return Definition{
		Name:        "readfile",
		Description: "Read a text file from the workspace.",
		Schema: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"path": map[string]any{
					"type":        "string",
					"description": "Relative or absolute file path.",
				},
			},
			"required":             []string{"path"},
			"additionalProperties": false,
		},
		Handler: &ReadFileTool{},
	}
}

func (t *ReadFileTool) Handle(_ context.Context, args json.RawMessage) (string, error) {
	var payload readFileArgs
	if err := json.Unmarshal(args, &payload); err != nil {
		return "", fmt.Errorf("invalid readfile args: %w", err)
	}

	data, err := os.ReadFile(strings.TrimSpace(payload.Path))
	if err != nil {
		return "", err
	}
	return string(data), nil
}

type searchTextArgs struct {
	Pattern string `json:"pattern"`
	Path    string `json:"path"`
	Limit   int    `json:"limit"`
}

type SearchTextTool struct{}

func NewSearchTextTool() Definition {
	return Definition{
		Name:        "searchtext",
		Description: "Search for plain text inside workspace files.",
		Schema: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"pattern": map[string]any{
					"type":        "string",
					"description": "Plain text pattern to search for.",
				},
				"path": map[string]any{
					"type":        "string",
					"description": "Root file or directory to search. Defaults to current directory.",
				},
				"limit": map[string]any{
					"type":        "integer",
					"description": "Maximum number of matches to return. Defaults to 50.",
				},
			},
			"required":             []string{"pattern"},
			"additionalProperties": false,
		},
		Handler: &SearchTextTool{},
	}
}

func (t *SearchTextTool) Handle(_ context.Context, args json.RawMessage) (string, error) {
	var payload searchTextArgs
	if err := json.Unmarshal(args, &payload); err != nil {
		return "", fmt.Errorf("invalid searchtext args: %w", err)
	}

	root := strings.TrimSpace(payload.Path)
	if root == "" {
		root = "."
	}
	limit := payload.Limit
	if limit <= 0 {
		limit = 50
	}

	pattern := payload.Pattern
	results := []string{}
	err := filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			return nil
		}

		data, err := os.ReadFile(path)
		if err != nil {
			return nil
		}
		lines := strings.Split(string(data), "\n")
		for idx, line := range lines {
			if strings.Contains(line, pattern) {
				results = append(results, path+":"+strconv.Itoa(idx+1)+": "+line)
				if len(results) >= limit {
					return fs.SkipAll
				}
			}
		}
		return nil
	})
	if err != nil {
		return "", err
	}

	if len(results) == 0 {
		return "no matches", nil
	}
	return strings.Join(results, "\n"), nil
}

type writeFileArgs struct {
	Path    string `json:"path"`
	Content string `json:"content"`
}

type WriteFileTool struct{}

func NewWriteFileTool() Definition {
	return Definition{
		Name:        "writefile",
		Description: "Write a text file to the workspace, replacing the current contents.",
		Schema: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"path": map[string]any{
					"type":        "string",
					"description": "Relative or absolute file path.",
				},
				"content": map[string]any{
					"type":        "string",
					"description": "Full file contents to write.",
				},
			},
			"required":             []string{"path", "content"},
			"additionalProperties": false,
		},
		Handler: &WriteFileTool{},
	}
}

func (t *WriteFileTool) Handle(_ context.Context, args json.RawMessage) (string, error) {
	var payload writeFileArgs
	if err := json.Unmarshal(args, &payload); err != nil {
		return "", fmt.Errorf("invalid writefile args: %w", err)
	}

	if err := os.WriteFile(strings.TrimSpace(payload.Path), []byte(payload.Content), 0o644); err != nil {
		return "", err
	}

	return fmt.Sprintf("wrote %d bytes to %s", len(payload.Content), payload.Path), nil
}
