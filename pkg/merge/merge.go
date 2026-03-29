// Package merge handles entity and relation merging with description
// consolidation via LLM summarization.
package merge

import (
	"context"
	"fmt"
	"strings"

	"github.com/JSLEEKR/lightrag-go/pkg/graph"
	"github.com/JSLEEKR/lightrag-go/pkg/llm"
	"github.com/JSLEEKR/lightrag-go/pkg/prompt"
	"github.com/JSLEEKR/lightrag-go/pkg/types"
	"github.com/JSLEEKR/lightrag-go/pkg/vector"
)

// Config controls merge behavior.
type Config struct {
	// FuzzyMatchDistance is the max Levenshtein distance for fuzzy entity matching.
	FuzzyMatchDistance int
	// MaxDescriptionLength triggers LLM summarization when exceeded.
	MaxDescriptionLength int
}

// DefaultConfig returns a default merge configuration.
func DefaultConfig() Config {
	return Config{
		FuzzyMatchDistance:   2,
		MaxDescriptionLength: 500,
	}
}

// Merger merges extraction results into the knowledge graph and vector index.
type Merger struct {
	graph       *graph.Graph
	entityIndex *vector.Index
	relIndex    *vector.Index
	provider    llm.Provider
	config      Config
}

// New creates a new Merger.
func New(g *graph.Graph, entityIdx, relIdx *vector.Index, provider llm.Provider, cfg Config) *Merger {
	return &Merger{
		graph:       g,
		entityIndex: entityIdx,
		relIndex:    relIdx,
		provider:    provider,
		config:      cfg,
	}
}

// MergeResults merges multiple extraction results into the graph and vector indices.
func (m *Merger) MergeResults(ctx context.Context, results []*types.ExtractionResult) error {
	// Collect all entities and relations
	var allEntities []types.Entity
	var allRelations []types.Relation

	for _, r := range results {
		if r == nil {
			continue
		}
		allEntities = append(allEntities, r.Entities...)
		allRelations = append(allRelations, r.Relations...)
	}

	// Merge entities with fuzzy matching
	mergedEntities := m.deduplicateEntities(allEntities)

	// Add entities to graph
	for _, e := range mergedEntities {
		m.graph.AddEntity(e)
	}

	// Add relations to graph
	for _, r := range allRelations {
		// Resolve fuzzy entity names in relations
		r.Source = m.resolveEntityName(r.Source)
		r.Target = m.resolveEntityName(r.Target)
		if r.Source != r.Target {
			m.graph.AddRelation(r)
		}
	}

	// Batch index entities into vector store
	if err := m.indexEntities(ctx, mergedEntities); err != nil {
		return fmt.Errorf("index entities: %w", err)
	}

	// Batch index relations into vector store
	if err := m.indexRelations(ctx, allRelations); err != nil {
		return fmt.Errorf("index relations: %w", err)
	}

	return nil
}

// deduplicateEntities merges entities with similar names.
func (m *Merger) deduplicateEntities(entities []types.Entity) []types.Entity {
	merged := make(map[string]*types.Entity)

	for _, e := range entities {
		key := strings.ToLower(e.Name)

		// Check for fuzzy matches
		matchedKey := key
		for existingKey := range merged {
			if levenshtein(key, existingKey) <= m.config.FuzzyMatchDistance {
				matchedKey = existingKey
				break
			}
		}

		if existing, ok := merged[matchedKey]; ok {
			// Merge into existing
			if e.Description != "" && !strings.Contains(existing.Description, e.Description) {
				existing.Description += " " + e.Description
			}
			existing.SourceIDs = mergeStrings(existing.SourceIDs, e.SourceIDs)
			if existing.Type == "" || existing.Type == "OTHER" {
				existing.Type = e.Type
			}
		} else {
			copy := e
			merged[matchedKey] = &copy
		}
	}

	result := make([]types.Entity, 0, len(merged))
	for _, e := range merged {
		result = append(result, *e)
	}
	return result
}

// resolveEntityName finds the canonical name for an entity using fuzzy matching.
func (m *Merger) resolveEntityName(name string) string {
	nameLower := strings.ToLower(name)

	// Exact match
	if _, ok := m.graph.GetEntity(name); ok {
		return name
	}

	// Fuzzy match
	matches := m.graph.FuzzyMatch(name, m.config.FuzzyMatchDistance)
	if len(matches) > 0 {
		// Return the closest match
		bestDist := m.config.FuzzyMatchDistance + 1
		bestName := name
		for _, match := range matches {
			d := levenshtein(nameLower, strings.ToLower(match.Name))
			if d < bestDist {
				bestDist = d
				bestName = match.Name
			}
		}
		return bestName
	}

	return name
}

// indexEntities batch-indexes entities into the vector store.
func (m *Merger) indexEntities(ctx context.Context, entities []types.Entity) error {
	if len(entities) == 0 || m.entityIndex == nil {
		return nil
	}

	ids := make([]string, len(entities))
	texts := make([]string, len(entities))
	metas := make([]map[string]string, len(entities))

	for i, e := range entities {
		ids[i] = "entity:" + strings.ToLower(e.Name)
		texts[i] = fmt.Sprintf("%s (%s): %s", e.Name, e.Type, e.Description)
		metas[i] = map[string]string{
			"type":   "entity",
			"name":   e.Name,
			"etype":  e.Type,
		}
	}

	return m.entityIndex.UpsertBatch(ctx, ids, texts, metas)
}

// indexRelations batch-indexes relations into the vector store.
func (m *Merger) indexRelations(ctx context.Context, relations []types.Relation) error {
	if len(relations) == 0 || m.relIndex == nil {
		return nil
	}

	ids := make([]string, len(relations))
	texts := make([]string, len(relations))
	metas := make([]map[string]string, len(relations))

	for i, r := range relations {
		ids[i] = fmt.Sprintf("rel:%s→%s", strings.ToLower(r.Source), strings.ToLower(r.Target))
		texts[i] = fmt.Sprintf("%s -> %s: %s (keywords: %s)", r.Source, r.Target, r.Description, r.Keywords)
		metas[i] = map[string]string{
			"type":   "relation",
			"source": r.Source,
			"target": r.Target,
		}
	}

	return m.relIndex.UpsertBatch(ctx, ids, texts, metas)
}

// SummarizeDescription uses the LLM to consolidate multiple description fragments.
func (m *Merger) SummarizeDescription(ctx context.Context, entityName string, descriptions []string) (string, error) {
	if len(descriptions) <= 1 {
		if len(descriptions) == 1 {
			return descriptions[0], nil
		}
		return "", nil
	}

	combined := strings.Join(descriptions, "\n- ")
	userPrompt := fmt.Sprintf(prompt.DescriptionMergeUser, entityName, "- "+combined)

	result, err := m.provider.Generate(ctx, userPrompt, prompt.DescriptionMergeSystem)
	if err != nil {
		// Fallback: just concatenate
		return strings.Join(descriptions, " "), nil
	}

	return strings.TrimSpace(result), nil
}

func mergeStrings(a, b []string) []string {
	seen := make(map[string]bool)
	for _, s := range a {
		seen[s] = true
	}
	result := make([]string, len(a))
	copy(result, a)
	for _, s := range b {
		if !seen[s] {
			result = append(result, s)
			seen[s] = true
		}
	}
	return result
}

func levenshtein(a, b string) int {
	if len(a) == 0 {
		return len(b)
	}
	if len(b) == 0 {
		return len(a)
	}
	matrix := make([][]int, len(a)+1)
	for i := range matrix {
		matrix[i] = make([]int, len(b)+1)
		matrix[i][0] = i
	}
	for j := 0; j <= len(b); j++ {
		matrix[0][j] = j
	}
	for i := 1; i <= len(a); i++ {
		for j := 1; j <= len(b); j++ {
			cost := 1
			if a[i-1] == b[j-1] {
				cost = 0
			}
			del := matrix[i-1][j] + 1
			ins := matrix[i][j-1] + 1
			sub := matrix[i-1][j-1] + cost
			m := del
			if ins < m {
				m = ins
			}
			if sub < m {
				m = sub
			}
			matrix[i][j] = m
		}
	}
	return matrix[len(a)][len(b)]
}
