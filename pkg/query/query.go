// Package query implements the dual-mode retrieval pipeline (local + global).
package query

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"

	"github.com/JSLEEKR/lightrag-go/pkg/graph"
	"github.com/JSLEEKR/lightrag-go/pkg/llm"
	"github.com/JSLEEKR/lightrag-go/pkg/prompt"
	"github.com/JSLEEKR/lightrag-go/pkg/types"
	"github.com/JSLEEKR/lightrag-go/pkg/vector"
)

// Config controls query pipeline behavior.
type Config struct {
	// TopK is the number of results to retrieve from each vector search.
	TopK int
	// MaxEntityTokens limits entity context size.
	MaxEntityTokens int
	// MaxRelationTokens limits relation context size.
	MaxRelationTokens int
	// MaxTotalTokens limits total context size.
	MaxTotalTokens int
	// MaxNeighborHops is the max graph traversal depth.
	MaxNeighborHops int
}

// DefaultConfig returns a default query configuration.
func DefaultConfig() Config {
	return Config{
		TopK:              10,
		MaxEntityTokens:   4000,
		MaxRelationTokens: 4000,
		MaxTotalTokens:    8000,
		MaxNeighborHops:   1,
	}
}

// Engine is the query pipeline for retrieval-augmented generation.
type Engine struct {
	graph       *graph.Graph
	entityIndex *vector.Index
	relIndex    *vector.Index
	provider    llm.Provider
	config      Config
}

// New creates a new query engine.
func New(g *graph.Graph, entityIdx, relIdx *vector.Index, provider llm.Provider, cfg Config) *Engine {
	return &Engine{
		graph:       g,
		entityIndex: entityIdx,
		relIndex:    relIdx,
		provider:    provider,
		config:      cfg,
	}
}

// Keywords holds extracted query keywords.
type Keywords struct {
	HighLevel []string `json:"high_level_keywords"`
	LowLevel  []string `json:"low_level_keywords"`
}

// Query processes a query and returns a result.
func (e *Engine) Query(ctx context.Context, query string, mode types.QueryMode) (*types.QueryResult, error) {
	switch mode {
	case types.QueryModeLocal:
		return e.queryLocal(ctx, query)
	case types.QueryModeGlobal:
		return e.queryGlobal(ctx, query)
	case types.QueryModeHybrid:
		return e.queryHybrid(ctx, query)
	case types.QueryModeNaive:
		return e.queryNaive(ctx, query)
	default:
		return nil, fmt.Errorf("unknown query mode: %s", mode)
	}
}

// ExtractKeywords extracts high-level and low-level keywords from a query.
func (e *Engine) ExtractKeywords(ctx context.Context, query string) (*Keywords, error) {
	userPrompt := fmt.Sprintf(prompt.KeywordExtractionUser, query)
	resp, err := e.provider.Generate(ctx, userPrompt, prompt.KeywordExtractionSystem)
	if err != nil {
		return nil, fmt.Errorf("keyword extraction: %w", err)
	}

	var kw Keywords
	resp = cleanJSON(resp)
	if err := json.Unmarshal([]byte(resp), &kw); err != nil {
		// Fallback: use the query words as low-level keywords
		words := strings.Fields(query)
		return &Keywords{
			HighLevel: words,
			LowLevel:  words,
		}, nil
	}
	return &kw, nil
}

// queryLocal implements local mode: entity vector search + 1-hop neighbors.
func (e *Engine) queryLocal(ctx context.Context, query string) (*types.QueryResult, error) {
	kw, err := e.ExtractKeywords(ctx, query)
	if err != nil {
		return nil, err
	}

	// Search entities using low-level keywords
	var matchedEntities []types.Entity
	var matchedRelations []types.Relation

	searchText := strings.Join(kw.LowLevel, " ")
	if searchText == "" {
		searchText = query
	}

	entityResults, err := e.entityIndex.Search(ctx, searchText, e.config.TopK)
	if err != nil {
		return nil, fmt.Errorf("entity search: %w", err)
	}

	for _, r := range entityResults {
		name := r.Entry.Metadata["name"]
		if entity, ok := e.graph.GetEntity(name); ok {
			matchedEntities = append(matchedEntities, *entity)
			// Get 1-hop neighbors
			neighbors := e.graph.GetNeighbors(name, e.config.MaxNeighborHops)
			matchedEntities = append(matchedEntities, neighbors...)
			// Get relations
			relations := e.graph.GetEntityRelations(name)
			matchedRelations = append(matchedRelations, relations...)
		}
	}

	// Deduplicate
	matchedEntities = deduplicateEntities(matchedEntities)
	matchedRelations = deduplicateRelations(matchedRelations)

	// Build context and generate answer
	contextStr := buildContext(matchedEntities, matchedRelations, e.config.MaxTotalTokens)
	answer, err := e.generateAnswer(ctx, query, contextStr)
	if err != nil {
		return nil, err
	}

	return &types.QueryResult{
		Answer:    answer,
		Entities:  matchedEntities,
		Relations: matchedRelations,
		Mode:      types.QueryModeLocal,
	}, nil
}

// queryGlobal implements global mode: relation keyword/vector search.
func (e *Engine) queryGlobal(ctx context.Context, query string) (*types.QueryResult, error) {
	kw, err := e.ExtractKeywords(ctx, query)
	if err != nil {
		return nil, err
	}

	// Search relations using high-level keywords
	var matchedEntities []types.Entity
	var matchedRelations []types.Relation

	searchText := strings.Join(kw.HighLevel, " ")
	if searchText == "" {
		searchText = query
	}

	relResults, err := e.relIndex.Search(ctx, searchText, e.config.TopK)
	if err != nil {
		return nil, fmt.Errorf("relation search: %w", err)
	}

	for _, r := range relResults {
		source := r.Entry.Metadata["source"]
		target := r.Entry.Metadata["target"]

		if rel, ok := e.graph.GetRelation(source, target); ok {
			matchedRelations = append(matchedRelations, *rel)
		}
		// Also get the entities involved
		if entity, ok := e.graph.GetEntity(source); ok {
			matchedEntities = append(matchedEntities, *entity)
		}
		if entity, ok := e.graph.GetEntity(target); ok {
			matchedEntities = append(matchedEntities, *entity)
		}
	}

	// Also do keyword-based search on relations
	if len(kw.HighLevel) > 0 {
		kwResults := e.relIndex.SearchByKeywords(kw.HighLevel, e.config.TopK)
		for _, r := range kwResults {
			source := r.Entry.Metadata["source"]
			target := r.Entry.Metadata["target"]
			if rel, ok := e.graph.GetRelation(source, target); ok {
				matchedRelations = append(matchedRelations, *rel)
			}
		}
	}

	matchedEntities = deduplicateEntities(matchedEntities)
	matchedRelations = deduplicateRelations(matchedRelations)

	contextStr := buildContext(matchedEntities, matchedRelations, e.config.MaxTotalTokens)
	answer, err := e.generateAnswer(ctx, query, contextStr)
	if err != nil {
		return nil, err
	}

	return &types.QueryResult{
		Answer:    answer,
		Entities:  matchedEntities,
		Relations: matchedRelations,
		Mode:      types.QueryModeGlobal,
	}, nil
}

// queryHybrid combines local and global retrieval.
func (e *Engine) queryHybrid(ctx context.Context, query string) (*types.QueryResult, error) {
	localResult, err := e.queryLocal(ctx, query)
	if err != nil {
		return nil, err
	}

	globalResult, err := e.queryGlobal(ctx, query)
	if err != nil {
		return nil, err
	}

	// Merge entities and relations from both
	allEntities := append(localResult.Entities, globalResult.Entities...)
	allRelations := append(localResult.Relations, globalResult.Relations...)

	allEntities = deduplicateEntities(allEntities)
	allRelations = deduplicateRelations(allRelations)

	contextStr := buildContext(allEntities, allRelations, e.config.MaxTotalTokens)
	answer, err := e.generateAnswer(ctx, query, contextStr)
	if err != nil {
		return nil, err
	}

	return &types.QueryResult{
		Answer:    answer,
		Entities:  allEntities,
		Relations: allRelations,
		Mode:      types.QueryModeHybrid,
	}, nil
}

// queryNaive implements naive mode: no graph, just direct LLM call.
func (e *Engine) queryNaive(ctx context.Context, query string) (*types.QueryResult, error) {
	answer, err := e.provider.Generate(ctx, query, "Answer the following question concisely and accurately.")
	if err != nil {
		return nil, err
	}
	return &types.QueryResult{
		Answer: answer,
		Mode:   types.QueryModeNaive,
	}, nil
}

// generateAnswer uses the LLM to generate an answer from context.
func (e *Engine) generateAnswer(ctx context.Context, query, contextStr string) (string, error) {
	userPrompt := fmt.Sprintf(prompt.AnswerGenerationUser, contextStr, query)
	return e.provider.Generate(ctx, userPrompt, prompt.AnswerGenerationSystem)
}

// buildContext constructs the context string from entities and relations within token budget.
func buildContext(entities []types.Entity, relations []types.Relation, maxTokens int) string {
	var sb strings.Builder

	sb.WriteString("=== Entities ===\n")
	tokenCount := 0
	for _, e := range entities {
		line := fmt.Sprintf("- %s (%s): %s\n", e.Name, e.Type, e.Description)
		lineTokens := estimateTokens(line)
		if tokenCount+lineTokens > maxTokens/2 {
			break
		}
		sb.WriteString(line)
		tokenCount += lineTokens
	}

	sb.WriteString("\n=== Relationships ===\n")
	for _, r := range relations {
		line := fmt.Sprintf("- %s -> %s: %s (keywords: %s)\n", r.Source, r.Target, r.Description, r.Keywords)
		lineTokens := estimateTokens(line)
		if tokenCount+lineTokens > maxTokens {
			break
		}
		sb.WriteString(line)
		tokenCount += lineTokens
	}

	return sb.String()
}

// estimateTokens gives a rough token count for a string.
func estimateTokens(s string) int {
	words := len(strings.Fields(s))
	return int(float64(words) * 1.3)
}

// cleanJSON strips markdown fences and whitespace from JSON output.
func cleanJSON(s string) string {
	s = strings.TrimSpace(s)
	s = strings.TrimPrefix(s, "```json")
	s = strings.TrimPrefix(s, "```")
	s = strings.TrimSuffix(s, "```")
	return strings.TrimSpace(s)
}

// deduplicateEntities removes duplicate entities by name.
func deduplicateEntities(entities []types.Entity) []types.Entity {
	seen := make(map[string]bool)
	var result []types.Entity
	for _, e := range entities {
		key := strings.ToLower(e.Name)
		if !seen[key] {
			seen[key] = true
			result = append(result, e)
		}
	}
	return result
}

// deduplicateRelations removes duplicate relations.
func deduplicateRelations(relations []types.Relation) []types.Relation {
	seen := make(map[string]bool)
	var result []types.Relation
	for _, r := range relations {
		key := strings.ToLower(r.Source) + "→" + strings.ToLower(r.Target)
		if !seen[key] {
			seen[key] = true
			result = append(result, r)
		}
	}
	return result
}
