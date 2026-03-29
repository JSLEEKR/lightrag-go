package merge

import (
	"context"
	"testing"

	graphpkg "github.com/JSLEEKR/lightrag-go/pkg/graph"
	"github.com/JSLEEKR/lightrag-go/pkg/llm"
	"github.com/JSLEEKR/lightrag-go/pkg/types"
	"github.com/JSLEEKR/lightrag-go/pkg/vector"
)

func setupTestMerger() (*Merger, *graphpkg.Graph) {
	g := graphpkg.New()
	embedder := llm.NewMockEmbedder(32)
	entityIdx := vector.New(embedder)
	relIdx := vector.New(embedder)
	provider := llm.NewMockProvider()
	provider.SetFallback("merged description")

	cfg := DefaultConfig()
	m := New(g, entityIdx, relIdx, provider, cfg)
	return m, g
}

func TestMergeBasicEntities(t *testing.T) {
	m, g := setupTestMerger()
	ctx := context.Background()

	results := []*types.ExtractionResult{
		{
			Entities: []types.Entity{
				{Name: "Go", Type: "TECHNOLOGY", Description: "A language"},
				{Name: "Google", Type: "ORGANIZATION", Description: "A company"},
			},
			Relations: []types.Relation{
				{Source: "Go", Target: "Google", Description: "Created by", Keywords: "created", Weight: 0.9},
			},
		},
	}

	err := m.MergeResults(ctx, results)
	if err != nil {
		t.Fatalf("merge: %v", err)
	}

	if g.NodeCount() != 2 {
		t.Errorf("expected 2 nodes, got %d", g.NodeCount())
	}
	if g.EdgeCount() != 1 {
		t.Errorf("expected 1 edge, got %d", g.EdgeCount())
	}
}

func TestMergeMultipleResults(t *testing.T) {
	m, g := setupTestMerger()
	ctx := context.Background()

	results := []*types.ExtractionResult{
		{
			Entities: []types.Entity{
				{Name: "Go", Type: "TECHNOLOGY", Description: "A language"},
			},
		},
		{
			Entities: []types.Entity{
				{Name: "Go", Type: "TECHNOLOGY", Description: "Created by Google"},
				{Name: "Python", Type: "TECHNOLOGY", Description: "Another language"},
			},
		},
	}

	err := m.MergeResults(ctx, results)
	if err != nil {
		t.Fatalf("merge: %v", err)
	}

	// Go should be merged (2 entities with same name -> 1 node)
	if g.NodeCount() != 2 {
		t.Errorf("expected 2 nodes (Go merged), got %d", g.NodeCount())
	}
}

func TestMergeNilResults(t *testing.T) {
	m, _ := setupTestMerger()
	ctx := context.Background()

	results := []*types.ExtractionResult{nil, nil}
	err := m.MergeResults(ctx, results)
	if err != nil {
		t.Fatalf("merge nil results should not error: %v", err)
	}
}

func TestMergeEmptyResults(t *testing.T) {
	m, g := setupTestMerger()
	ctx := context.Background()

	err := m.MergeResults(ctx, nil)
	if err != nil {
		t.Fatalf("merge empty: %v", err)
	}

	if g.NodeCount() != 0 {
		t.Errorf("expected 0 nodes, got %d", g.NodeCount())
	}
}

func TestFuzzyEntityDedup(t *testing.T) {
	m, g := setupTestMerger()
	ctx := context.Background()

	results := []*types.ExtractionResult{
		{
			Entities: []types.Entity{
				{Name: "Golang", Type: "TECHNOLOGY", Description: "Go language"},
				{Name: "Golng", Type: "TECHNOLOGY", Description: "Typo for Go"},  // distance 1
			},
		},
	}

	err := m.MergeResults(ctx, results)
	if err != nil {
		t.Fatalf("merge: %v", err)
	}

	// "Golng" should fuzzy-match to "Golang" (distance 1, within default 2)
	if g.NodeCount() != 1 {
		t.Errorf("expected 1 node after fuzzy dedup, got %d", g.NodeCount())
	}
}

func TestResolveEntityName(t *testing.T) {
	m, g := setupTestMerger()

	g.AddEntity(types.Entity{Name: "Google", Type: "ORGANIZATION"})

	// Exact match
	resolved := m.resolveEntityName("Google")
	if resolved != "Google" {
		t.Errorf("exact match: got %q", resolved)
	}

	// Fuzzy match
	resolved = m.resolveEntityName("Googl")
	if resolved != "Google" {
		t.Errorf("fuzzy match: got %q, want 'Google'", resolved)
	}
}

func TestSummarizeDescription(t *testing.T) {
	m, _ := setupTestMerger()
	ctx := context.Background()

	// Single description
	result, err := m.SummarizeDescription(ctx, "Go", []string{"A language"})
	if err != nil {
		t.Fatalf("summarize: %v", err)
	}
	if result != "A language" {
		t.Errorf("single desc: got %q", result)
	}

	// Empty
	result, err = m.SummarizeDescription(ctx, "Go", nil)
	if err != nil {
		t.Fatalf("summarize: %v", err)
	}
	if result != "" {
		t.Errorf("empty desc: got %q", result)
	}

	// Multiple - triggers LLM
	result, err = m.SummarizeDescription(ctx, "Go", []string{"A language", "Created by Google"})
	if err != nil {
		t.Fatalf("summarize: %v", err)
	}
	if result == "" {
		t.Error("multiple desc should produce non-empty result")
	}
}

func TestMergeRelationsWithEntityResolution(t *testing.T) {
	m, g := setupTestMerger()
	ctx := context.Background()

	// First add an entity
	g.AddEntity(types.Entity{Name: "Google", Type: "ORGANIZATION"})

	results := []*types.ExtractionResult{
		{
			Entities: []types.Entity{
				{Name: "Go", Type: "TECHNOLOGY"},
			},
			Relations: []types.Relation{
				{Source: "Go", Target: "Googl", Description: "Created by", Keywords: "created", Weight: 0.9},
			},
		},
	}

	err := m.MergeResults(ctx, results)
	if err != nil {
		t.Fatalf("merge: %v", err)
	}

	// "Googl" should be resolved to "Google" via fuzzy match
	if g.EdgeCount() != 1 {
		t.Errorf("expected 1 edge, got %d", g.EdgeCount())
	}
}

func TestDefaultMergeConfig(t *testing.T) {
	cfg := DefaultConfig()
	if cfg.FuzzyMatchDistance != 2 {
		t.Errorf("default fuzzy distance: %d", cfg.FuzzyMatchDistance)
	}
	if cfg.MaxDescriptionLength != 500 {
		t.Errorf("default max desc length: %d", cfg.MaxDescriptionLength)
	}
}

func TestDeduplicateEntitiesExact(t *testing.T) {
	m, _ := setupTestMerger()

	entities := []types.Entity{
		{Name: "Go", Type: "TECHNOLOGY", Description: "First", SourceIDs: []string{"c1"}},
		{Name: "Go", Type: "TECHNOLOGY", Description: "Second", SourceIDs: []string{"c2"}},
		{Name: "Python", Type: "TECHNOLOGY", Description: "Third"},
	}

	deduped := m.deduplicateEntities(entities)
	if len(deduped) != 2 {
		t.Errorf("expected 2 deduplicated entities, got %d", len(deduped))
	}
}

func TestMergeStrings(t *testing.T) {
	result := mergeStrings([]string{"a", "b"}, []string{"b", "c"})
	if len(result) != 3 {
		t.Errorf("expected 3, got %d", len(result))
	}
}

func TestLevenshteinMerge(t *testing.T) {
	tests := []struct {
		a, b     string
		expected int
	}{
		{"abc", "abc", 0},
		{"abc", "ab", 1},
		{"", "", 0},
	}

	for _, tt := range tests {
		got := levenshtein(tt.a, tt.b)
		if got != tt.expected {
			t.Errorf("levenshtein(%q, %q) = %d, want %d", tt.a, tt.b, got, tt.expected)
		}
	}
}

func TestMergeSelfRelationFiltered(t *testing.T) {
	m, g := setupTestMerger()
	ctx := context.Background()

	results := []*types.ExtractionResult{
		{
			Relations: []types.Relation{
				{Source: "Go", Target: "Go", Description: "Self reference"},
			},
		},
	}

	err := m.MergeResults(ctx, results)
	if err != nil {
		t.Fatalf("merge: %v", err)
	}

	if g.EdgeCount() != 0 {
		t.Errorf("self-relations should be filtered, got %d edges", g.EdgeCount())
	}
}
