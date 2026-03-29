// Package core provides the LightRAG orchestrator that coordinates
// chunking, extraction, graph construction, and query pipelines.
package core

import (
	"context"
	"crypto/sha256"
	"fmt"

	"github.com/JSLEEKR/lightrag-go/pkg/chunk"
	"github.com/JSLEEKR/lightrag-go/pkg/extract"
	"github.com/JSLEEKR/lightrag-go/pkg/graph"
	"github.com/JSLEEKR/lightrag-go/pkg/llm"
	"github.com/JSLEEKR/lightrag-go/pkg/merge"
	"github.com/JSLEEKR/lightrag-go/pkg/query"
	"github.com/JSLEEKR/lightrag-go/pkg/types"
	"github.com/JSLEEKR/lightrag-go/pkg/vector"
)

// Config holds configuration for the LightRAG engine.
type Config struct {
	Chunk   chunk.Config
	Extract extract.Config
	Merge   merge.Config
	Query   query.Config
}

// DefaultConfig returns a default engine configuration.
func DefaultConfig() Config {
	return Config{
		Chunk:   chunk.DefaultConfig(),
		Extract: extract.DefaultConfig(),
		Merge:   merge.DefaultConfig(),
		Query:   query.DefaultConfig(),
	}
}

// Engine is the main LightRAG orchestrator.
type Engine struct {
	chunker     *chunk.Chunker
	extractor   *extract.Extractor
	merger      *merge.Merger
	queryEngine *query.Engine
	graph       *graph.Graph
	entityIndex *vector.Index
	relIndex    *vector.Index
	provider    llm.Provider
	embedder    llm.EmbeddingProvider
	config      Config
	documents   map[string]*types.Document
	chunks      map[string]*types.Chunk
}

// New creates a new LightRAG engine.
func New(provider llm.Provider, embedder llm.EmbeddingProvider, cfg Config) *Engine {
	g := graph.New()
	entityIdx := vector.New(embedder)
	relIdx := vector.New(embedder)

	return &Engine{
		chunker:     chunk.New(cfg.Chunk),
		extractor:   extract.New(provider, cfg.Extract),
		merger:      merge.New(g, entityIdx, relIdx, provider, cfg.Merge),
		queryEngine: query.New(g, entityIdx, relIdx, provider, cfg.Query),
		graph:       g,
		entityIndex: entityIdx,
		relIndex:    relIdx,
		provider:    provider,
		embedder:    embedder,
		config:      cfg,
		documents:   make(map[string]*types.Document),
		chunks:      make(map[string]*types.Chunk),
	}
}

// Insert indexes a document into the knowledge graph.
func (e *Engine) Insert(ctx context.Context, content string, metadata map[string]string) error {
	// Create document
	docID := fmt.Sprintf("%x", sha256.Sum256([]byte(content)))[:16]
	doc := types.Document{
		ID:       docID,
		Content:  content,
		Metadata: metadata,
	}
	e.documents[docID] = &doc

	// Chunk
	chunks := e.chunker.ChunkDocument(doc)
	for i := range chunks {
		e.chunks[chunks[i].ID] = &chunks[i]
	}

	// Extract entities and relations (parallel)
	results, err := e.extractor.ExtractFromChunks(ctx, chunks)
	if err != nil {
		return fmt.Errorf("extraction: %w", err)
	}

	// Merge into graph and vector indices
	if err := e.merger.MergeResults(ctx, results); err != nil {
		return fmt.Errorf("merge: %w", err)
	}

	return nil
}

// InsertChunks indexes pre-chunked content.
func (e *Engine) InsertChunks(ctx context.Context, chunks []types.Chunk) error {
	for i := range chunks {
		e.chunks[chunks[i].ID] = &chunks[i]
	}

	results, err := e.extractor.ExtractFromChunks(ctx, chunks)
	if err != nil {
		return fmt.Errorf("extraction: %w", err)
	}

	if err := e.merger.MergeResults(ctx, results); err != nil {
		return fmt.Errorf("merge: %w", err)
	}

	return nil
}

// Query performs a retrieval-augmented query.
func (e *Engine) Query(ctx context.Context, queryText string, mode types.QueryMode) (*types.QueryResult, error) {
	return e.queryEngine.Query(ctx, queryText, mode)
}

// Stats returns graph statistics.
func (e *Engine) Stats() types.GraphStats {
	stats := e.graph.Stats()
	stats.DocumentCount = len(e.documents)
	stats.ChunkCount = len(e.chunks)
	return stats
}

// Graph returns the underlying graph for direct access.
func (e *Engine) Graph() *graph.Graph {
	return e.graph
}

// EntityIndex returns the entity vector index.
func (e *Engine) EntityIndex() *vector.Index {
	return e.entityIndex
}

// RelationIndex returns the relation vector index.
func (e *Engine) RelationIndex() *vector.Index {
	return e.relIndex
}

// SaveGraph persists the knowledge graph to a file.
func (e *Engine) SaveGraph(path string) error {
	return e.graph.SaveToFile(path)
}

// LoadGraph loads a knowledge graph from a file.
func (e *Engine) LoadGraph(path string) error {
	g, err := graph.LoadFromFile(path)
	if err != nil {
		return err
	}
	// Re-wire the graph into all components
	entityIdx := vector.New(e.embedder)
	relIdx := vector.New(e.embedder)

	e.graph = g
	e.entityIndex = entityIdx
	e.relIndex = relIdx
	e.merger = merge.New(g, entityIdx, relIdx, e.provider, e.config.Merge)
	e.queryEngine = query.New(g, entityIdx, relIdx, e.provider, e.config.Query)

	// Re-index all entities and relations
	ctx := context.Background()
	entities := g.AllEntities()
	relations := g.AllRelations()

	results := []*types.ExtractionResult{{
		Entities:  entities,
		Relations: relations,
	}}
	return e.merger.MergeResults(ctx, results)
}

// ExportGraph returns all entities and relations as JSON-serializable data.
func (e *Engine) ExportGraph() ([]types.Entity, []types.Relation) {
	return e.graph.AllEntities(), e.graph.AllRelations()
}
