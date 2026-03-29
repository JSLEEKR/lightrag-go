package core

import (
	"context"
	"os"
	"path/filepath"
	"testing"

	"github.com/JSLEEKR/lightrag-go/pkg/llm"
	"github.com/JSLEEKR/lightrag-go/pkg/types"
)

func setupTestEngine() (*Engine, *llm.MockProvider) {
	mock := llm.NewMockProvider()
	embedder := llm.NewMockEmbedder(32)

	// Set up mock responses for extraction
	mock.SetResponse("Extract all entities", `("entity"<|#|>Go<|#|>TECHNOLOGY<|#|>A programming language created by Google)
("entity"<|#|>Google<|#|>ORGANIZATION<|#|>A large technology company)
("relationship"<|#|>Go<|#|>Google<|#|>Go was created by Google<|#|>created, developed<|#|>0.9)
<|COMPLETE|>`)

	// Keyword extraction
	mock.SetResponse("Extract high-level", `{"high_level_keywords": ["programming", "technology"], "low_level_keywords": ["Go", "Google"]}`)

	// Answer generation
	mock.SetResponse("Based on the following", "Go is a programming language created by Google.")

	cfg := DefaultConfig()
	cfg.Extract.MaxContinuations = 0
	cfg.Extract.ValidateAgainstSource = false

	engine := New(mock, embedder, cfg)
	return engine, mock
}

func TestNewEngine(t *testing.T) {
	engine, _ := setupTestEngine()
	if engine == nil {
		t.Fatal("engine should not be nil")
	}

	stats := engine.Stats()
	if stats.NodeCount != 0 {
		t.Errorf("new engine should have 0 nodes")
	}
}

func TestInsert(t *testing.T) {
	engine, _ := setupTestEngine()
	ctx := context.Background()

	err := engine.Insert(ctx, "Go is a programming language created by Google. Google is a large technology company.", nil)
	if err != nil {
		t.Fatalf("insert: %v", err)
	}

	stats := engine.Stats()
	if stats.NodeCount == 0 {
		t.Error("should have entities after insert")
	}
	if stats.DocumentCount != 1 {
		t.Errorf("expected 1 document, got %d", stats.DocumentCount)
	}
}

func TestInsertMultipleDocuments(t *testing.T) {
	engine, _ := setupTestEngine()
	ctx := context.Background()

	engine.Insert(ctx, "Go is a language by Google.", nil)
	engine.Insert(ctx, "Python is a language by Guido.", nil)

	stats := engine.Stats()
	if stats.DocumentCount != 2 {
		t.Errorf("expected 2 documents, got %d", stats.DocumentCount)
	}
}

func TestInsertWithMetadata(t *testing.T) {
	engine, _ := setupTestEngine()
	ctx := context.Background()

	meta := map[string]string{"source": "test.txt", "author": "test"}
	err := engine.Insert(ctx, "Go is a programming language.", meta)
	if err != nil {
		t.Fatalf("insert: %v", err)
	}
}

func TestQuery(t *testing.T) {
	engine, _ := setupTestEngine()
	ctx := context.Background()

	engine.Insert(ctx, "Go is a programming language created by Google.", nil)

	result, err := engine.Query(ctx, "What is Go?", types.QueryModeLocal)
	if err != nil {
		t.Fatalf("query: %v", err)
	}

	if result == nil {
		t.Fatal("result should not be nil")
	}
	if result.Answer == "" {
		t.Error("answer should not be empty")
	}
	if result.Mode != types.QueryModeLocal {
		t.Errorf("mode: got %s", result.Mode)
	}
}

func TestQueryHybrid(t *testing.T) {
	engine, _ := setupTestEngine()
	ctx := context.Background()

	engine.Insert(ctx, "Go is a programming language created by Google.", nil)

	result, err := engine.Query(ctx, "Tell me about Go", types.QueryModeHybrid)
	if err != nil {
		t.Fatalf("query: %v", err)
	}

	if result.Mode != types.QueryModeHybrid {
		t.Errorf("mode: got %s", result.Mode)
	}
}

func TestSaveAndLoadGraph(t *testing.T) {
	engine, _ := setupTestEngine()
	ctx := context.Background()

	engine.Insert(ctx, "Go is a programming language created by Google.", nil)

	dir := t.TempDir()
	path := filepath.Join(dir, "graph.json")

	err := engine.SaveGraph(path)
	if err != nil {
		t.Fatalf("save: %v", err)
	}

	// Verify file exists
	if _, err := os.Stat(path); os.IsNotExist(err) {
		t.Fatal("graph file not created")
	}

	// Load into new engine
	engine2, _ := setupTestEngine()
	err = engine2.LoadGraph(path)
	if err != nil {
		t.Fatalf("load: %v", err)
	}

	stats := engine2.Stats()
	if stats.NodeCount == 0 {
		t.Error("loaded graph should have nodes")
	}
}

func TestExportGraph(t *testing.T) {
	engine, _ := setupTestEngine()
	ctx := context.Background()

	engine.Insert(ctx, "Go is a programming language created by Google.", nil)

	entities, relations := engine.ExportGraph()
	if len(entities) == 0 {
		t.Error("export should include entities")
	}
	if len(relations) == 0 {
		t.Error("export should include relations")
	}
}

func TestGraphAccess(t *testing.T) {
	engine, _ := setupTestEngine()

	if engine.Graph() == nil {
		t.Error("Graph() should not be nil")
	}
	if engine.EntityIndex() == nil {
		t.Error("EntityIndex() should not be nil")
	}
	if engine.RelationIndex() == nil {
		t.Error("RelationIndex() should not be nil")
	}
}

func TestDefaultEngineConfig(t *testing.T) {
	cfg := DefaultConfig()
	if cfg.Chunk.ChunkSize != 1200 {
		t.Errorf("chunk size: %d", cfg.Chunk.ChunkSize)
	}
	if cfg.Extract.Concurrency != 4 {
		t.Errorf("concurrency: %d", cfg.Extract.Concurrency)
	}
	if cfg.Query.TopK != 10 {
		t.Errorf("topK: %d", cfg.Query.TopK)
	}
}

func TestInsertChunks(t *testing.T) {
	engine, _ := setupTestEngine()
	ctx := context.Background()

	chunks := []types.Chunk{
		{ID: "c1", DocumentID: "d1", Content: "Go is a programming language"},
		{ID: "c2", DocumentID: "d1", Content: "Google created Go"},
	}

	err := engine.InsertChunks(ctx, chunks)
	if err != nil {
		t.Fatalf("insert chunks: %v", err)
	}

	stats := engine.Stats()
	if stats.ChunkCount != 2 {
		t.Errorf("expected 2 chunks, got %d", stats.ChunkCount)
	}
}

func TestStatsAfterInsert(t *testing.T) {
	engine, _ := setupTestEngine()
	ctx := context.Background()

	engine.Insert(ctx, "Go is a programming language created by Google.", nil)

	stats := engine.Stats()

	if stats.NodeCount == 0 {
		t.Error("should have nodes")
	}
	if stats.EdgeCount == 0 {
		t.Error("should have edges")
	}
	if stats.DocumentCount != 1 {
		t.Errorf("document count: %d", stats.DocumentCount)
	}
}

func TestLoadGraphNonexistent(t *testing.T) {
	engine, _ := setupTestEngine()
	err := engine.LoadGraph("/nonexistent/graph.json")
	if err == nil {
		t.Error("expected error for nonexistent file")
	}
}
