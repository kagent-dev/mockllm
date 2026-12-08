package mockllm

import (
	"context"
	"time"
)

// Delay adds fixed latency to a mock's response so that tests of operation
// duration and time to first chunk see stable values.
type Delay struct {
	// FirstByteMS is how long the server waits before it writes anything,
	// headers included.
	FirstByteMS int `json:"first_byte_ms,omitempty"`
	// BetweenChunksMS is how long a stream waits between two events.
	BetweenChunksMS int `json:"between_chunks_ms,omitempty"`
}

func (d *Delay) firstByte() time.Duration {
	if d == nil {
		return 0
	}
	return time.Duration(d.FirstByteMS) * time.Millisecond
}

func (d *Delay) betweenChunks() time.Duration {
	if d == nil {
		return 0
	}
	return time.Duration(d.BetweenChunksMS) * time.Millisecond
}

// sleepContext waits for d and reports false if ctx ended first.
func sleepContext(ctx context.Context, d time.Duration) bool {
	if d <= 0 {
		return true
	}
	timer := time.NewTimer(d)
	defer timer.Stop()
	select {
	case <-timer.C:
		return true
	case <-ctx.Done():
		return false
	}
}
