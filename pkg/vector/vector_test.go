package vector

import (
	"context"
	"math"
	"testing"

	"github.com/JSLEEKR/lightrag-go/pkg/llm"
	"github.com/JSLEEKR/lightrag-go/pkg/types"
)

func newTestIndex() *Index {
	embedder := llm.NewMockEmbedder(32)
	return New(embedder)
}

func TestNewIndex(t *testing.T) {
	idx := newTestIndex()
	if idx.Count() != 0 {
		t.Errorf("new index should be empty, got %d", idx.Count())
	}
}

func TestUpsert(t *testing.T) {
	idx := newTestIndex()
	ctx := context.Background()

	err := idx.Upsert(ctx, "e1", "Go programming language", nil)
	if err != nil {
		t.Fatalf("upsert: %v", err)
	}

	if idx.Count() != 1 {
		t.Errorf("expected 1 entry, got %d", idx.Count())
	}
}

func TestUpsertBatch(t *testing.T) {
	idx := newTestIndex()
	ctx := context.Background()

	ids := []string{"e1", "e2", "e3"}
	texts := []string{"Go language", "Python language", "Rust language"}
	metas := []map[string]string{
		{"type": "tech"},
		{"type": "tech"},
		{"type": "tech"},
	}

	err := idx.UpsertBatch(ctx, ids, texts, metas)
	if err != nil {
		t.Fatalf("upsert batch: %v", err)
	}

	if idx.Count() != 3 {
		t.Errorf("expected 3 entries, got %d", idx.Count())
	}
}

func TestUpsertOverwrite(t *testing.T) {
	idx := newTestIndex()
	ctx := context.Background()

	idx.Upsert(ctx, "e1", "original text", nil)
	idx.Upsert(ctx, "e1", "updated text", nil)

	if idx.Count() != 1 {
		t.Errorf("overwrite should keep count at 1, got %d", idx.Count())
	}

	entry, ok := idx.Get("e1")
	if !ok {
		t.Fatal("entry not found")
	}
	if entry.Text != "updated text" {
		t.Errorf("text not updated: %q", entry.Text)
	}
}

func TestSearch(t *testing.T) {
	idx := newTestIndex()
	ctx := context.Background()

	// Add entries with different content
	idx.Upsert(ctx, "go", "Go programming language", map[string]string{"type": "tech"})
	idx.Upsert(ctx, "py", "Python programming language", map[string]string{"type": "tech"})
	idx.Upsert(ctx, "cat", "A small furry animal pet", map[string]string{"type": "animal"})

	// Search for programming-related
	results, err := idx.Search(ctx, "programming language", 2)
	if err != nil {
		t.Fatalf("search: %v", err)
	}

	if len(results) != 2 {
		t.Errorf("expected 2 results, got %d", len(results))
	}

	// Results should have similarity scores
	for _, r := range results {
		if r.Similarity <= 0 {
			t.Errorf("similarity should be positive, got %f", r.Similarity)
		}
	}
}

func TestSearchByVector(t *testing.T) {
	idx := newTestIndex()
	ctx := context.Background()

	idx.Upsert(ctx, "e1", "Go language", nil)
	idx.Upsert(ctx, "e2", "Python language", nil)

	embedder := llm.NewMockEmbedder(32)
	queryVec, _ := embedder.Embed(ctx, "Go language")

	results := idx.SearchByVector(queryVec, 1)
	if len(results) != 1 {
		t.Fatalf("expected 1 result, got %d", len(results))
	}

	// Self-similarity should be very high
	if results[0].Similarity < 0.99 {
		t.Errorf("self-similarity should be ~1.0, got %f", results[0].Similarity)
	}
}

func TestSearchWithFilter(t *testing.T) {
	idx := newTestIndex()
	ctx := context.Background()

	idx.Upsert(ctx, "e1", "Go language", map[string]string{"type": "entity"})
	idx.Upsert(ctx, "e2", "Python language", map[string]string{"type": "entity"})
	idx.Upsert(ctx, "r1", "Go created by Google", map[string]string{"type": "relation"})

	results, err := idx.SearchWithFilter(ctx, "language", 5, "type", "entity")
	if err != nil {
		t.Fatalf("search with filter: %v", err)
	}

	for _, r := range results {
		if r.Entry.Metadata["type"] != "entity" {
			t.Errorf("filter not applied: got type %q", r.Entry.Metadata["type"])
		}
	}
}

func TestSearchByKeywords(t *testing.T) {
	idx := newTestIndex()
	ctx := context.Background()

	idx.Upsert(ctx, "e1", "Go is a programming language", nil)
	idx.Upsert(ctx, "e2", "Python is a programming language", nil)
	idx.Upsert(ctx, "e3", "A cat is a pet animal", nil)

	results := idx.SearchByKeywords([]string{"programming", "language"}, 5)

	if len(results) < 2 {
		t.Errorf("expected at least 2 keyword matches, got %d", len(results))
	}

	// Programming entries should have higher scores
	for _, r := range results {
		if r.Similarity <= 0 {
			t.Errorf("keyword score should be positive")
		}
	}
}

func TestSearchByKeywordsNoMatch(t *testing.T) {
	idx := newTestIndex()
	ctx := context.Background()

	idx.Upsert(ctx, "e1", "Hello world", nil)
	results := idx.SearchByKeywords([]string{"zebra", "unicorn"}, 5)
	if len(results) != 0 {
		t.Errorf("expected 0 results, got %d", len(results))
	}
}

func TestDelete(t *testing.T) {
	idx := newTestIndex()
	ctx := context.Background()

	idx.Upsert(ctx, "e1", "test", nil)
	if idx.Count() != 1 {
		t.Fatal("setup failed")
	}

	idx.Delete("e1")
	if idx.Count() != 0 {
		t.Errorf("expected 0 after delete, got %d", idx.Count())
	}
}

func TestDeleteNonexistent(t *testing.T) {
	idx := newTestIndex()
	idx.Delete("nonexistent") // Should not panic
}

func TestGet(t *testing.T) {
	idx := newTestIndex()
	ctx := context.Background()

	idx.Upsert(ctx, "e1", "test text", map[string]string{"k": "v"})

	entry, ok := idx.Get("e1")
	if !ok {
		t.Fatal("entry not found")
	}
	if entry.ID != "e1" || entry.Text != "test text" {
		t.Errorf("entry mismatch: %+v", entry)
	}
}

func TestGetNotFound(t *testing.T) {
	idx := newTestIndex()
	_, ok := idx.Get("nonexistent")
	if ok {
		t.Error("expected not found")
	}
}

func TestUpsertWithVector(t *testing.T) {
	idx := newTestIndex()

	entry := types.VectorEntry{
		ID:     "manual",
		Vector: []float64{0.1, 0.2, 0.3},
		Text:   "manual entry",
	}
	idx.UpsertWithVector(entry)

	if idx.Count() != 1 {
		t.Errorf("expected 1, got %d", idx.Count())
	}
}

func TestCosineSimilarity(t *testing.T) {
	tests := []struct {
		a, b     []float64
		expected float64
	}{
		{[]float64{1, 0}, []float64{1, 0}, 1.0},
		{[]float64{1, 0}, []float64{0, 1}, 0.0},
		{[]float64{1, 0}, []float64{-1, 0}, -1.0},
		{[]float64{}, []float64{}, 0.0},
		{[]float64{1, 2}, []float64{1}, 0.0}, // different lengths
	}

	for i, tt := range tests {
		got := cosineSimilarity(tt.a, tt.b)
		if math.Abs(got-tt.expected) > 0.001 {
			t.Errorf("test %d: cosineSimilarity = %f, want %f", i, got, tt.expected)
		}
	}
}

func TestCosineSimilarityZeroVector(t *testing.T) {
	got := cosineSimilarity([]float64{0, 0, 0}, []float64{1, 2, 3})
	if got != 0.0 {
		t.Errorf("zero vector similarity should be 0, got %f", got)
	}
}

func TestSearchTopK(t *testing.T) {
	idx := newTestIndex()
	ctx := context.Background()

	for i := 0; i < 20; i++ {
		idx.Upsert(ctx, "e"+string(rune('A'+i)), "text content "+string(rune('A'+i)), nil)
	}

	results, err := idx.Search(ctx, "text content A", 5)
	if err != nil {
		t.Fatalf("search: %v", err)
	}

	if len(results) != 5 {
		t.Errorf("expected 5 results with topK=5, got %d", len(results))
	}

	// Verify sorted by similarity (descending)
	for i := 1; i < len(results); i++ {
		if results[i].Similarity > results[i-1].Similarity {
			t.Errorf("results not sorted: %f > %f at index %d", results[i].Similarity, results[i-1].Similarity, i)
		}
	}
}

func TestSearchEmpty(t *testing.T) {
	idx := newTestIndex()
	ctx := context.Background()

	results, err := idx.Search(ctx, "query", 5)
	if err != nil {
		t.Fatalf("search: %v", err)
	}
	if len(results) != 0 {
		t.Errorf("expected 0 results from empty index, got %d", len(results))
	}
}

func TestUpsertBatchMismatch(t *testing.T) {
	idx := newTestIndex()
	ctx := context.Background()

	// Mismatched lengths should be handled gracefully
	err := idx.UpsertBatch(ctx, []string{"a", "b"}, []string{"text"}, nil)
	if err != nil {
		t.Errorf("mismatched batch should not error (just skip), got: %v", err)
	}
}
