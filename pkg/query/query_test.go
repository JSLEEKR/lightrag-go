package query

import (
	"context"
	"testing"

	graphpkg "github.com/JSLEEKR/lightrag-go/pkg/graph"
	"github.com/JSLEEKR/lightrag-go/pkg/llm"
	"github.com/JSLEEKR/lightrag-go/pkg/types"
	"github.com/JSLEEKR/lightrag-go/pkg/vector"
)

func setupTestEngine() (*Engine, *llm.MockProvider) {
	g := graphpkg.New()
	embedder := llm.NewMockEmbedder(32)
	entityIdx := vector.New(embedder)
	relIdx := vector.New(embedder)
	mock := llm.NewMockProvider()

	ctx := context.Background()

	// Populate graph
	g.AddEntity(types.Entity{Name: "Go", Type: "TECHNOLOGY", Description: "A programming language"})
	g.AddEntity(types.Entity{Name: "Google", Type: "ORGANIZATION", Description: "A tech company"})
	g.AddEntity(types.Entity{Name: "Rob Pike", Type: "PERSON", Description: "Co-creator of Go"})
	g.AddRelation(types.Relation{Source: "Go", Target: "Google", Description: "Created by Google", Keywords: "created, developed", Weight: 0.9})
	g.AddRelation(types.Relation{Source: "Rob Pike", Target: "Go", Description: "Co-designed Go language", Keywords: "designed, created", Weight: 0.95})

	// Populate vector indices
	entityIdx.Upsert(ctx, "entity:go", "Go (TECHNOLOGY): A programming language", map[string]string{"type": "entity", "name": "Go", "etype": "TECHNOLOGY"})
	entityIdx.Upsert(ctx, "entity:google", "Google (ORGANIZATION): A tech company", map[string]string{"type": "entity", "name": "Google", "etype": "ORGANIZATION"})
	entityIdx.Upsert(ctx, "entity:rob pike", "Rob Pike (PERSON): Co-creator of Go", map[string]string{"type": "entity", "name": "Rob Pike", "etype": "PERSON"})

	relIdx.Upsert(ctx, "rel:go→google", "Go -> Google: Created by Google (keywords: created, developed)", map[string]string{"type": "relation", "source": "Go", "target": "Google"})
	relIdx.Upsert(ctx, "rel:rob pike→go", "Rob Pike -> Go: Co-designed Go language (keywords: designed, created)", map[string]string{"type": "relation", "source": "Rob Pike", "target": "Go"})

	cfg := DefaultConfig()
	engine := New(g, entityIdx, relIdx, mock, cfg)

	return engine, mock
}

func TestExtractKeywords(t *testing.T) {
	engine, mock := setupTestEngine()
	mock.SetFallback(`{"high_level_keywords": ["programming", "technology"], "low_level_keywords": ["Go", "Google"]}`)

	kw, err := engine.ExtractKeywords(context.Background(), "Who created Go?")
	if err != nil {
		t.Fatalf("extract keywords: %v", err)
	}

	if len(kw.HighLevel) != 2 {
		t.Errorf("expected 2 high-level keywords, got %d", len(kw.HighLevel))
	}
	if len(kw.LowLevel) != 2 {
		t.Errorf("expected 2 low-level keywords, got %d", len(kw.LowLevel))
	}
}

func TestExtractKeywordsFallback(t *testing.T) {
	engine, mock := setupTestEngine()
	mock.SetFallback("not valid json at all")

	kw, err := engine.ExtractKeywords(context.Background(), "Who created Go?")
	if err != nil {
		t.Fatalf("extract keywords: %v", err)
	}

	// Should fallback to query words
	if len(kw.LowLevel) == 0 {
		t.Error("fallback should produce keywords from query words")
	}
}

func TestQueryLocal(t *testing.T) {
	engine, mock := setupTestEngine()
	mock.SetFallback(`{"high_level_keywords": ["programming"], "low_level_keywords": ["Go"]}`)

	// Override for answer generation
	mock.SetResponse("Based on the following", "Go was created by Google.")

	result, err := engine.Query(context.Background(), "Who created Go?", types.QueryModeLocal)
	if err != nil {
		t.Fatalf("query: %v", err)
	}

	if result.Mode != types.QueryModeLocal {
		t.Errorf("mode: got %s", result.Mode)
	}
	if result.Answer == "" {
		t.Error("answer should not be empty")
	}
}

func TestQueryGlobal(t *testing.T) {
	engine, mock := setupTestEngine()
	mock.SetFallback(`{"high_level_keywords": ["technology", "creation"], "low_level_keywords": ["Go"]}`)
	mock.SetResponse("Based on the following", "Go is a technology created by Google.")

	result, err := engine.Query(context.Background(), "Tell me about Go technology", types.QueryModeGlobal)
	if err != nil {
		t.Fatalf("query: %v", err)
	}

	if result.Mode != types.QueryModeGlobal {
		t.Errorf("mode: got %s", result.Mode)
	}
}

func TestQueryHybrid(t *testing.T) {
	engine, mock := setupTestEngine()
	mock.SetFallback(`{"high_level_keywords": ["programming"], "low_level_keywords": ["Go"]}`)
	mock.SetResponse("Based on the following", "Go is a programming language by Google.")

	result, err := engine.Query(context.Background(), "What is Go?", types.QueryModeHybrid)
	if err != nil {
		t.Fatalf("query: %v", err)
	}

	if result.Mode != types.QueryModeHybrid {
		t.Errorf("mode: got %s", result.Mode)
	}
}

func TestQueryNaive(t *testing.T) {
	engine, mock := setupTestEngine()
	mock.SetFallback("Direct LLM answer about Go")

	result, err := engine.Query(context.Background(), "What is Go?", types.QueryModeNaive)
	if err != nil {
		t.Fatalf("query: %v", err)
	}

	if result.Mode != types.QueryModeNaive {
		t.Errorf("mode: got %s", result.Mode)
	}
	if result.Answer == "" {
		t.Error("naive answer should not be empty")
	}
}

func TestQueryInvalidMode(t *testing.T) {
	engine, _ := setupTestEngine()

	_, err := engine.Query(context.Background(), "test", QueryMode("invalid"))
	if err == nil {
		t.Error("expected error for invalid mode")
	}
}

func TestBuildContext(t *testing.T) {
	entities := []types.Entity{
		{Name: "Go", Type: "TECHNOLOGY", Description: "A language"},
		{Name: "Google", Type: "ORGANIZATION", Description: "A company"},
	}
	relations := []types.Relation{
		{Source: "Go", Target: "Google", Description: "Created by", Keywords: "created"},
	}

	ctx := buildContext(entities, relations, 1000)

	if ctx == "" {
		t.Error("context should not be empty")
	}
	if !contains(ctx, "Go") || !contains(ctx, "Google") {
		t.Error("context should contain entity names")
	}
	if !contains(ctx, "Created by") {
		t.Error("context should contain relation description")
	}
}

func TestBuildContextTokenBudget(t *testing.T) {
	// Create many entities
	var entities []types.Entity
	for i := 0; i < 100; i++ {
		entities = append(entities, types.Entity{
			Name:        "Entity with a very long name number something",
			Type:        "CONCEPT",
			Description: "A very long description that takes up many tokens in the context window",
		})
	}

	ctx := buildContext(entities, nil, 100) // Very small budget
	tokens := estimateTokens(ctx)

	// Should be truncated
	if tokens > 200 { // Allow some overhead
		t.Errorf("context should be within budget, got %d estimated tokens", tokens)
	}
}

func TestDeduplicateEntities(t *testing.T) {
	entities := []types.Entity{
		{Name: "Go"},
		{Name: "go"},
		{Name: "Python"},
	}

	deduped := deduplicateEntities(entities)
	if len(deduped) != 2 {
		t.Errorf("expected 2, got %d", len(deduped))
	}
}

func TestDeduplicateRelations(t *testing.T) {
	relations := []types.Relation{
		{Source: "A", Target: "B"},
		{Source: "a", Target: "b"},
		{Source: "C", Target: "D"},
	}

	deduped := deduplicateRelations(relations)
	if len(deduped) != 2 {
		t.Errorf("expected 2, got %d", len(deduped))
	}
}

func TestCleanJSON(t *testing.T) {
	tests := []struct {
		input, expected string
	}{
		{`{"key": "value"}`, `{"key": "value"}`},
		{"```json\n{\"key\": \"value\"}\n```", `{"key": "value"}`},
		{"```\n{\"key\": \"value\"}\n```", `{"key": "value"}`},
		{"  {\"key\": \"value\"}  ", `{"key": "value"}`},
	}

	for _, tt := range tests {
		got := cleanJSON(tt.input)
		if got != tt.expected {
			t.Errorf("cleanJSON(%q) = %q, want %q", tt.input, got, tt.expected)
		}
	}
}

func TestEstimateTokens(t *testing.T) {
	tests := []struct {
		text   string
		minExp int
	}{
		{"", 0},
		{"one", 1},
		{"one two three", 3},
	}

	for _, tt := range tests {
		got := estimateTokens(tt.text)
		if got < tt.minExp {
			t.Errorf("estimateTokens(%q) = %d, want >= %d", tt.text, got, tt.minExp)
		}
	}
}

func TestDefaultQueryConfig(t *testing.T) {
	cfg := DefaultConfig()
	if cfg.TopK != 10 {
		t.Errorf("TopK: %d", cfg.TopK)
	}
	if cfg.MaxNeighborHops != 1 {
		t.Errorf("MaxNeighborHops: %d", cfg.MaxNeighborHops)
	}
	if cfg.MaxTotalTokens != 8000 {
		t.Errorf("MaxTotalTokens: %d", cfg.MaxTotalTokens)
	}
}

// QueryMode type alias for test
type QueryMode = types.QueryMode

func contains(s, substr string) bool {
	return len(s) >= len(substr) && searchStr(s, substr)
}

func searchStr(s, substr string) bool {
	for i := 0; i <= len(s)-len(substr); i++ {
		if s[i:i+len(substr)] == substr {
			return true
		}
	}
	return false
}
