package llm

import (
	"context"
	"fmt"
	"math"
	"strings"
	"sync"
)

// MockProvider is a deterministic LLM provider for testing.
type MockProvider struct {
	mu        sync.Mutex
	responses map[string]string
	calls     []MockCall
	fallback  string
}

// MockCall records a call to the mock provider.
type MockCall struct {
	Prompt       string
	SystemPrompt string
}

// NewMockProvider creates a mock LLM provider.
func NewMockProvider() *MockProvider {
	return &MockProvider{
		responses: make(map[string]string),
		fallback:  "",
	}
}

func (m *MockProvider) Name() string { return "mock" }

// SetResponse maps a prompt substring to a response.
func (m *MockProvider) SetResponse(promptContains, response string) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.responses[promptContains] = response
}

// SetFallback sets the default response when no match is found.
func (m *MockProvider) SetFallback(response string) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.fallback = response
}

// Calls returns all recorded calls.
func (m *MockProvider) Calls() []MockCall {
	m.mu.Lock()
	defer m.mu.Unlock()
	out := make([]MockCall, len(m.calls))
	copy(out, m.calls)
	return out
}

// Reset clears all responses and recorded calls.
func (m *MockProvider) Reset() {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.responses = make(map[string]string)
	m.calls = nil
	m.fallback = ""
}

func (m *MockProvider) Generate(ctx context.Context, prompt, systemPrompt string) (string, error) {
	m.mu.Lock()
	defer m.mu.Unlock()

	m.calls = append(m.calls, MockCall{Prompt: prompt, SystemPrompt: systemPrompt})

	combined := systemPrompt + " " + prompt
	for key, resp := range m.responses {
		if strings.Contains(combined, key) {
			return resp, nil
		}
	}
	if m.fallback != "" {
		return m.fallback, nil
	}
	return "", fmt.Errorf("mock: no response configured for prompt containing %q", prompt[:min(80, len(prompt))])
}

func (m *MockProvider) GenerateWithSchema(ctx context.Context, prompt, systemPrompt, schema string) (string, error) {
	return m.Generate(ctx, prompt, systemPrompt)
}

// MockEmbedder is a deterministic embedding provider for testing.
type MockEmbedder struct {
	dims int
}

// NewMockEmbedder creates a mock embedding provider.
func NewMockEmbedder(dims int) *MockEmbedder {
	return &MockEmbedder{dims: dims}
}

func (m *MockEmbedder) Dimensions() int { return m.dims }

func (m *MockEmbedder) Embed(_ context.Context, text string) ([]float64, error) {
	return m.deterministicVector(text), nil
}

func (m *MockEmbedder) EmbedBatch(_ context.Context, texts []string) ([][]float64, error) {
	result := make([][]float64, len(texts))
	for i, t := range texts {
		result[i] = m.deterministicVector(t)
	}
	return result, nil
}

// deterministicVector generates a deterministic embedding from text content.
// Uses character frequencies to create a stable, reproducible vector.
func (m *MockEmbedder) deterministicVector(text string) []float64 {
	vec := make([]float64, m.dims)
	if len(text) == 0 {
		return vec
	}

	lower := strings.ToLower(text)
	for i := 0; i < m.dims; i++ {
		sum := 0.0
		for j, ch := range lower {
			sum += float64(ch) * math.Sin(float64(i+1)*float64(j+1)*0.1)
		}
		vec[i] = math.Tanh(sum / float64(len(lower)))
	}

	// Normalize
	norm := 0.0
	for _, v := range vec {
		norm += v * v
	}
	norm = math.Sqrt(norm)
	if norm > 0 {
		for i := range vec {
			vec[i] /= norm
		}
	}
	return vec
}

func min(a, b int) int {
	if a < b {
		return a
	}
	return b
}
