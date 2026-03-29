// Package vector implements in-memory vector storage with cosine similarity search.
package vector

import (
	"context"
	"math"
	"sort"
	"strings"
	"sync"

	"github.com/JSLEEKR/lightrag-go/pkg/llm"
	"github.com/JSLEEKR/lightrag-go/pkg/types"
)

// Index is an in-memory vector index with cosine similarity search.
type Index struct {
	mu       sync.RWMutex
	entries  map[string]*types.VectorEntry
	embedder llm.EmbeddingProvider
}

// SearchResult represents a vector search result with similarity score.
type SearchResult struct {
	Entry      types.VectorEntry
	Similarity float64
}

// New creates a new vector index.
func New(embedder llm.EmbeddingProvider) *Index {
	return &Index{
		entries:  make(map[string]*types.VectorEntry),
		embedder: embedder,
	}
}

// Upsert adds or updates a vector entry.
func (idx *Index) Upsert(ctx context.Context, id, text string, metadata map[string]string) error {
	vec, err := idx.embedder.Embed(ctx, text)
	if err != nil {
		return err
	}

	idx.mu.Lock()
	defer idx.mu.Unlock()
	idx.entries[id] = &types.VectorEntry{
		ID:       id,
		Vector:   vec,
		Text:     text,
		Metadata: metadata,
	}
	return nil
}

// UpsertBatch adds or updates multiple vector entries efficiently.
func (idx *Index) UpsertBatch(ctx context.Context, ids, texts []string, metadatas []map[string]string) error {
	if len(ids) != len(texts) {
		return nil
	}

	vecs, err := idx.embedder.EmbedBatch(ctx, texts)
	if err != nil {
		return err
	}

	idx.mu.Lock()
	defer idx.mu.Unlock()
	for i, id := range ids {
		var meta map[string]string
		if metadatas != nil && i < len(metadatas) {
			meta = metadatas[i]
		}
		idx.entries[id] = &types.VectorEntry{
			ID:       id,
			Vector:   vecs[i],
			Text:     texts[i],
			Metadata: meta,
		}
	}
	return nil
}

// UpsertWithVector adds a pre-computed vector entry.
func (idx *Index) UpsertWithVector(entry types.VectorEntry) {
	idx.mu.Lock()
	defer idx.mu.Unlock()
	idx.entries[entry.ID] = &entry
}

// Search finds the top-k most similar entries to the query text.
func (idx *Index) Search(ctx context.Context, queryText string, topK int) ([]SearchResult, error) {
	queryVec, err := idx.embedder.Embed(ctx, queryText)
	if err != nil {
		return nil, err
	}
	return idx.SearchByVector(queryVec, topK), nil
}

// SearchByVector finds the top-k most similar entries to a query vector.
func (idx *Index) SearchByVector(queryVec []float64, topK int) []SearchResult {
	idx.mu.RLock()
	defer idx.mu.RUnlock()

	var results []SearchResult
	for _, entry := range idx.entries {
		sim := cosineSimilarity(queryVec, entry.Vector)
		results = append(results, SearchResult{
			Entry:      *entry,
			Similarity: sim,
		})
	}

	sort.Slice(results, func(i, j int) bool {
		return results[i].Similarity > results[j].Similarity
	})

	if topK > 0 && topK < len(results) {
		results = results[:topK]
	}
	return results
}

// SearchWithFilter finds top-k results matching a metadata filter.
func (idx *Index) SearchWithFilter(ctx context.Context, queryText string, topK int, filterKey, filterValue string) ([]SearchResult, error) {
	queryVec, err := idx.embedder.Embed(ctx, queryText)
	if err != nil {
		return nil, err
	}

	idx.mu.RLock()
	defer idx.mu.RUnlock()

	var results []SearchResult
	for _, entry := range idx.entries {
		if entry.Metadata != nil && entry.Metadata[filterKey] == filterValue {
			sim := cosineSimilarity(queryVec, entry.Vector)
			results = append(results, SearchResult{
				Entry:      *entry,
				Similarity: sim,
			})
		}
	}

	sort.Slice(results, func(i, j int) bool {
		return results[i].Similarity > results[j].Similarity
	})

	if topK > 0 && topK < len(results) {
		results = results[:topK]
	}
	return results, nil
}

// Delete removes an entry by ID.
func (idx *Index) Delete(id string) {
	idx.mu.Lock()
	defer idx.mu.Unlock()
	delete(idx.entries, id)
}

// Count returns the number of entries in the index.
func (idx *Index) Count() int {
	idx.mu.RLock()
	defer idx.mu.RUnlock()
	return len(idx.entries)
}

// Get returns an entry by ID.
func (idx *Index) Get(id string) (*types.VectorEntry, bool) {
	idx.mu.RLock()
	defer idx.mu.RUnlock()
	e, ok := idx.entries[id]
	if !ok {
		return nil, false
	}
	copy := *e
	return &copy, true
}

// SearchByKeywords performs keyword-based search using text matching.
func (idx *Index) SearchByKeywords(keywords []string, topK int) []SearchResult {
	idx.mu.RLock()
	defer idx.mu.RUnlock()

	type scored struct {
		entry *types.VectorEntry
		score float64
	}
	var candidates []scored

	for _, entry := range idx.entries {
		textLower := strings.ToLower(entry.Text)
		score := 0.0
		for _, kw := range keywords {
			kwLower := strings.ToLower(kw)
			if strings.Contains(textLower, kwLower) {
				score += 1.0
			}
		}
		if score > 0 {
			candidates = append(candidates, scored{entry: entry, score: score / float64(len(keywords))})
		}
	}

	sort.Slice(candidates, func(i, j int) bool {
		return candidates[i].score > candidates[j].score
	})

	if topK > 0 && topK < len(candidates) {
		candidates = candidates[:topK]
	}

	results := make([]SearchResult, len(candidates))
	for i, c := range candidates {
		results[i] = SearchResult{Entry: *c.entry, Similarity: c.score}
	}
	return results
}

// cosineSimilarity computes cosine similarity between two vectors.
func cosineSimilarity(a, b []float64) float64 {
	if len(a) != len(b) || len(a) == 0 {
		return 0
	}

	var dot, normA, normB float64
	for i := range a {
		dot += a[i] * b[i]
		normA += a[i] * a[i]
		normB += b[i] * b[i]
	}

	denom := math.Sqrt(normA) * math.Sqrt(normB)
	if denom == 0 {
		return 0
	}
	return dot / denom
}
