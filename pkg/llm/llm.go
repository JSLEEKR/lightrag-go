// Package llm defines the LLM provider interface and implementations.
package llm

import "context"

// Provider is the interface for LLM text generation.
type Provider interface {
	// Generate sends a prompt to the LLM and returns the response.
	Generate(ctx context.Context, prompt string, systemPrompt string) (string, error)
	// GenerateWithSchema sends a prompt expecting structured output.
	GenerateWithSchema(ctx context.Context, prompt string, systemPrompt string, schema string) (string, error)
	// Name returns the provider name.
	Name() string
}

// EmbeddingProvider generates vector embeddings for text.
type EmbeddingProvider interface {
	// Embed returns the embedding vector for a single text.
	Embed(ctx context.Context, text string) ([]float64, error)
	// EmbedBatch returns embeddings for multiple texts (batch optimization).
	EmbedBatch(ctx context.Context, texts []string) ([][]float64, error)
	// Dimensions returns the embedding vector dimensionality.
	Dimensions() int
}

// Config holds LLM provider configuration.
type Config struct {
	Provider    string `json:"provider"`     // "openai" or "anthropic"
	APIKey      string `json:"api_key"`
	Model       string `json:"model"`
	EmbedModel  string `json:"embed_model"`
	MaxTokens   int    `json:"max_tokens"`
	Temperature float64 `json:"temperature"`
	BaseURL     string `json:"base_url,omitempty"`
}
