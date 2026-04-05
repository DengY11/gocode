package agent

import (
	"context"

	"minicodex/internal/progress"
)

func appendTraceWithProgress(ctx context.Context, trace []string, stage, message string) []string {
	progress.Report(ctx, stage, message)
	return append(trace, message)
}
