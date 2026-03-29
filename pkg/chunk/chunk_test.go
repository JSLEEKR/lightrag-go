package chunk

import (
	"strings"
	"testing"

	"github.com/JSLEEKR/lightrag-go/pkg/types"
)

func TestChunkerBasic(t *testing.T) {
	cfg := Config{ChunkSize: 10, Overlap: 2, MinChunkSize: 3}
	c := New(cfg)

	// Create a document with 30 words
	words := make([]string, 30)
	for i := range words {
		words[i] = "word"
	}
	content := strings.Join(words, " ")

	doc := types.Document{ID: "doc1", Content: content}
	chunks := c.ChunkDocument(doc)

	if len(chunks) == 0 {
		t.Fatal("expected at least one chunk")
	}

	for i, ch := range chunks {
		if ch.DocumentID != "doc1" {
			t.Errorf("chunk %d: wrong document ID", i)
		}
		if ch.ID == "" {
			t.Errorf("chunk %d: empty ID", i)
		}
		if ch.Content == "" {
			t.Errorf("chunk %d: empty content", i)
		}
		if ch.Index != i {
			t.Errorf("chunk %d: wrong index %d", i, ch.Index)
		}
	}
}

func TestChunkerSingleChunk(t *testing.T) {
	cfg := Config{ChunkSize: 100, Overlap: 10, MinChunkSize: 1}
	c := New(cfg)

	doc := types.Document{ID: "doc1", Content: "Hello world this is a test"}
	chunks := c.ChunkDocument(doc)

	if len(chunks) != 1 {
		t.Fatalf("expected 1 chunk, got %d", len(chunks))
	}
	if chunks[0].Content != "Hello world this is a test" {
		t.Errorf("unexpected content: %q", chunks[0].Content)
	}
}

func TestChunkerEmptyDocument(t *testing.T) {
	cfg := DefaultConfig()
	c := New(cfg)

	doc := types.Document{ID: "doc1", Content: ""}
	chunks := c.ChunkDocument(doc)

	if len(chunks) != 0 {
		t.Errorf("expected 0 chunks for empty doc, got %d", len(chunks))
	}
}

func TestChunkerOverlap(t *testing.T) {
	cfg := Config{ChunkSize: 5, Overlap: 2, MinChunkSize: 2}
	c := New(cfg)

	doc := types.Document{ID: "doc1", Content: "a b c d e f g h i j"}
	chunks := c.ChunkDocument(doc)

	if len(chunks) < 2 {
		t.Fatalf("expected multiple chunks, got %d", len(chunks))
	}

	// With overlap=2, step=3, so chunks should overlap
	// Chunk 0: a b c d e
	// Chunk 1: d e f g h
	// etc.
	for _, ch := range chunks {
		words := strings.Fields(ch.Content)
		if len(words) > cfg.ChunkSize+1 { // allow slight variance from word boundary
			t.Errorf("chunk too large: %d words", len(words))
		}
	}
}

func TestChunkerUniqueIDs(t *testing.T) {
	cfg := Config{ChunkSize: 5, Overlap: 1, MinChunkSize: 2}
	c := New(cfg)

	doc := types.Document{ID: "doc1", Content: "one two three four five six seven eight nine ten eleven twelve"}
	chunks := c.ChunkDocument(doc)

	ids := make(map[string]bool)
	for _, ch := range chunks {
		if ids[ch.ID] {
			t.Errorf("duplicate chunk ID: %s", ch.ID)
		}
		ids[ch.ID] = true
	}
}

func TestChunkerMultipleDocuments(t *testing.T) {
	cfg := Config{ChunkSize: 5, Overlap: 1, MinChunkSize: 2}
	c := New(cfg)

	doc1 := types.Document{ID: "doc1", Content: "a b c d e f g h"}
	doc2 := types.Document{ID: "doc2", Content: "x y z w v u t s"}

	chunks1 := c.ChunkDocument(doc1)
	chunks2 := c.ChunkDocument(doc2)

	for _, ch := range chunks1 {
		if ch.DocumentID != "doc1" {
			t.Errorf("wrong doc ID for doc1 chunk")
		}
	}
	for _, ch := range chunks2 {
		if ch.DocumentID != "doc2" {
			t.Errorf("wrong doc ID for doc2 chunk")
		}
	}
}

func TestDefaultConfig(t *testing.T) {
	cfg := DefaultConfig()
	if cfg.ChunkSize != 1200 {
		t.Errorf("default chunk size: got %d, want 1200", cfg.ChunkSize)
	}
	if cfg.Overlap != 100 {
		t.Errorf("default overlap: got %d, want 100", cfg.Overlap)
	}
	if cfg.MinChunkSize != 50 {
		t.Errorf("default min chunk size: got %d, want 50", cfg.MinChunkSize)
	}
}

func TestChunkerInvalidConfig(t *testing.T) {
	// Negative chunk size should be corrected
	c := New(Config{ChunkSize: -1, Overlap: -1, MinChunkSize: -1})
	doc := types.Document{ID: "doc1", Content: "hello world test"}
	chunks := c.ChunkDocument(doc)
	if len(chunks) == 0 {
		t.Error("should still produce chunks with corrected config")
	}
}

func TestChunkerOverlapGreaterThanSize(t *testing.T) {
	// Overlap >= chunk size should be corrected
	c := New(Config{ChunkSize: 5, Overlap: 10, MinChunkSize: 1})
	doc := types.Document{ID: "doc1", Content: "a b c d e f g h i j"}
	chunks := c.ChunkDocument(doc)
	if len(chunks) == 0 {
		t.Error("should produce chunks even with overlap > size")
	}
}

func TestEstimateTokens(t *testing.T) {
	tests := []struct {
		text     string
		minTokens int
	}{
		{"", 0},
		{"hello", 1},
		{"hello world foo bar", 4},
	}

	for _, tt := range tests {
		tokens := EstimateTokens(tt.text)
		if tokens < tt.minTokens {
			t.Errorf("EstimateTokens(%q) = %d, want >= %d", tt.text, tokens, tt.minTokens)
		}
	}
}

func TestTokenize(t *testing.T) {
	tests := []struct {
		input    string
		expected int
	}{
		{"", 0},
		{"hello", 1},
		{"hello world", 2},
		{"  hello   world  ", 2},
		{"one\ttwo\nthree", 3},
	}

	for _, tt := range tests {
		tokens := tokenize(tt.input)
		if len(tokens) != tt.expected {
			t.Errorf("tokenize(%q) = %d tokens, want %d", tt.input, len(tokens), tt.expected)
		}
	}
}

func TestChunkerLargeDocument(t *testing.T) {
	cfg := Config{ChunkSize: 50, Overlap: 10, MinChunkSize: 10}
	c := New(cfg)

	// Create a 500-word document
	words := make([]string, 500)
	for i := range words {
		words[i] = "word"
	}
	content := strings.Join(words, " ")

	doc := types.Document{ID: "large", Content: content}
	chunks := c.ChunkDocument(doc)

	if len(chunks) < 5 {
		t.Errorf("expected many chunks for large doc, got %d", len(chunks))
	}

	// Verify no empty chunks
	for i, ch := range chunks {
		if ch.Content == "" {
			t.Errorf("chunk %d is empty", i)
		}
	}
}

func TestChunkerWhitespaceOnly(t *testing.T) {
	cfg := DefaultConfig()
	c := New(cfg)

	doc := types.Document{ID: "ws", Content: "   \t\n  \n  "}
	chunks := c.ChunkDocument(doc)

	if len(chunks) != 0 {
		t.Errorf("whitespace-only doc should produce 0 chunks, got %d", len(chunks))
	}
}
