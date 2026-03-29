package llm

import (
	"context"
	"math"
	"testing"
)

func TestMockProviderName(t *testing.T) {
	m := NewMockProvider()
	if m.Name() != "mock" {
		t.Errorf("expected 'mock', got %q", m.Name())
	}
}

func TestMockProviderSetResponse(t *testing.T) {
	m := NewMockProvider()
	m.SetResponse("hello", "world")

	resp, err := m.Generate(context.Background(), "say hello", "")
	if err != nil {
		t.Fatalf("generate: %v", err)
	}
	if resp != "world" {
		t.Errorf("expected 'world', got %q", resp)
	}
}

func TestMockProviderFallback(t *testing.T) {
	m := NewMockProvider()
	m.SetFallback("fallback response")

	resp, err := m.Generate(context.Background(), "anything", "")
	if err != nil {
		t.Fatalf("generate: %v", err)
	}
	if resp != "fallback response" {
		t.Errorf("expected fallback, got %q", resp)
	}
}

func TestMockProviderNoResponse(t *testing.T) {
	m := NewMockProvider()

	_, err := m.Generate(context.Background(), "anything", "")
	if err == nil {
		t.Error("expected error when no response configured")
	}
}

func TestMockProviderCalls(t *testing.T) {
	m := NewMockProvider()
	m.SetFallback("ok")

	m.Generate(context.Background(), "prompt1", "system1")
	m.Generate(context.Background(), "prompt2", "system2")

	calls := m.Calls()
	if len(calls) != 2 {
		t.Fatalf("expected 2 calls, got %d", len(calls))
	}
	if calls[0].Prompt != "prompt1" {
		t.Errorf("call 0 prompt: %q", calls[0].Prompt)
	}
	if calls[1].SystemPrompt != "system2" {
		t.Errorf("call 1 system: %q", calls[1].SystemPrompt)
	}
}

func TestMockProviderReset(t *testing.T) {
	m := NewMockProvider()
	m.SetFallback("ok")
	m.Generate(context.Background(), "test", "")
	m.Reset()

	if len(m.Calls()) != 0 {
		t.Error("calls should be empty after reset")
	}

	_, err := m.Generate(context.Background(), "test", "")
	if err == nil {
		t.Error("should error after reset with no responses")
	}
}

func TestMockProviderGenerateWithSchema(t *testing.T) {
	m := NewMockProvider()
	m.SetFallback("schema response")

	resp, err := m.GenerateWithSchema(context.Background(), "prompt", "system", `{"type":"object"}`)
	if err != nil {
		t.Fatalf("generate: %v", err)
	}
	if resp != "schema response" {
		t.Errorf("expected 'schema response', got %q", resp)
	}
}

func TestMockProviderSystemPromptMatch(t *testing.T) {
	m := NewMockProvider()
	m.SetResponse("extract", "extraction result")

	resp, err := m.Generate(context.Background(), "some text", "extract entities")
	if err != nil {
		t.Fatalf("generate: %v", err)
	}
	if resp != "extraction result" {
		t.Errorf("system prompt match failed: got %q", resp)
	}
}

func TestMockEmbedderName(t *testing.T) {
	e := NewMockEmbedder(64)
	if e.Dimensions() != 64 {
		t.Errorf("expected 64 dims, got %d", e.Dimensions())
	}
}

func TestMockEmbedderEmbed(t *testing.T) {
	e := NewMockEmbedder(32)
	ctx := context.Background()

	vec, err := e.Embed(ctx, "hello world")
	if err != nil {
		t.Fatalf("embed: %v", err)
	}
	if len(vec) != 32 {
		t.Errorf("expected 32-dim vector, got %d", len(vec))
	}

	// Verify normalized
	norm := 0.0
	for _, v := range vec {
		norm += v * v
	}
	if math.Abs(norm-1.0) > 0.01 {
		t.Errorf("vector should be normalized, norm=%f", norm)
	}
}

func TestMockEmbedderDeterministic(t *testing.T) {
	e := NewMockEmbedder(32)
	ctx := context.Background()

	vec1, _ := e.Embed(ctx, "hello world")
	vec2, _ := e.Embed(ctx, "hello world")

	for i := range vec1 {
		if vec1[i] != vec2[i] {
			t.Errorf("embeddings should be deterministic, differ at index %d", i)
			break
		}
	}
}

func TestMockEmbedderDifferentTexts(t *testing.T) {
	e := NewMockEmbedder(32)
	ctx := context.Background()

	vec1, _ := e.Embed(ctx, "hello world")
	vec2, _ := e.Embed(ctx, "completely different text")

	same := true
	for i := range vec1 {
		if math.Abs(vec1[i]-vec2[i]) > 0.001 {
			same = false
			break
		}
	}
	if same {
		t.Error("different texts should produce different embeddings")
	}
}

func TestMockEmbedderBatch(t *testing.T) {
	e := NewMockEmbedder(32)
	ctx := context.Background()

	texts := []string{"hello", "world", "test"}
	vecs, err := e.EmbedBatch(ctx, texts)
	if err != nil {
		t.Fatalf("embed batch: %v", err)
	}
	if len(vecs) != 3 {
		t.Errorf("expected 3 vectors, got %d", len(vecs))
	}
	for i, v := range vecs {
		if len(v) != 32 {
			t.Errorf("vector %d: expected 32 dims, got %d", i, len(v))
		}
	}
}

func TestMockEmbedderEmptyText(t *testing.T) {
	e := NewMockEmbedder(16)
	ctx := context.Background()

	vec, err := e.Embed(ctx, "")
	if err != nil {
		t.Fatalf("embed: %v", err)
	}
	if len(vec) != 16 {
		t.Errorf("expected 16 dims, got %d", len(vec))
	}
}

func TestMinFunction(t *testing.T) {
	tests := []struct {
		a, b, expected int
	}{
		{1, 2, 1},
		{5, 3, 3},
		{0, 0, 0},
	}

	for _, tt := range tests {
		got := min(tt.a, tt.b)
		if got != tt.expected {
			t.Errorf("min(%d, %d) = %d, want %d", tt.a, tt.b, got, tt.expected)
		}
	}
}
