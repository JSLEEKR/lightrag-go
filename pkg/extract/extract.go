// Package extract implements entity and relation extraction from text chunks
// using LLM-based extraction with structured output parsing.
package extract

import (
	"context"
	"fmt"
	"strconv"
	"strings"
	"sync"

	"github.com/JSLEEKR/lightrag-go/pkg/llm"
	"github.com/JSLEEKR/lightrag-go/pkg/prompt"
	"github.com/JSLEEKR/lightrag-go/pkg/types"
)

const (
	delimiter     = "<|#|>"
	completeToken = "<|COMPLETE|>"
)

// Config controls extraction behavior.
type Config struct {
	// MaxContinuations is how many times to ask the LLM for missed entities.
	MaxContinuations int
	// Concurrency is the max number of parallel extraction goroutines.
	Concurrency int
	// ValidateAgainstSource enables hallucination detection.
	ValidateAgainstSource bool
}

// DefaultConfig returns a default extraction configuration.
func DefaultConfig() Config {
	return Config{
		MaxContinuations:      1,
		Concurrency:           4,
		ValidateAgainstSource: true,
	}
}

// Extractor extracts entities and relations from text using an LLM.
type Extractor struct {
	provider llm.Provider
	config   Config
}

// New creates a new Extractor.
func New(provider llm.Provider, cfg Config) *Extractor {
	if cfg.Concurrency <= 0 {
		cfg.Concurrency = 4
	}
	return &Extractor{provider: provider, config: cfg}
}

// ExtractFromChunk extracts entities and relations from a single chunk.
func (e *Extractor) ExtractFromChunk(ctx context.Context, chunk types.Chunk) (*types.ExtractionResult, error) {
	userPrompt := fmt.Sprintf(prompt.EntityExtractionUser, chunk.Content)

	resp, err := e.provider.Generate(ctx, userPrompt, prompt.EntityExtractionSystem)
	if err != nil {
		return nil, fmt.Errorf("extraction LLM call: %w", err)
	}

	entities, relations := parseExtractionOutput(resp)

	// Continue extraction to catch missed entities
	for i := 0; i < e.config.MaxContinuations; i++ {
		contResp, err := e.provider.Generate(ctx, prompt.ContinueExtractionPrompt, prompt.EntityExtractionSystem)
		if err != nil {
			break
		}
		if strings.TrimSpace(contResp) == completeToken {
			break
		}
		moreEntities, moreRelations := parseExtractionOutput(contResp)
		entities = append(entities, moreEntities...)
		relations = append(relations, moreRelations...)
	}

	// Set source IDs
	for i := range entities {
		entities[i].SourceIDs = []string{chunk.ID}
	}
	for i := range relations {
		relations[i].SourceIDs = []string{chunk.ID}
	}

	// Hallucination detection: validate entity names appear in source text
	if e.config.ValidateAgainstSource {
		entities = validateEntities(entities, chunk.Content)
		relations = validateRelations(relations, entities)
	}

	return &types.ExtractionResult{
		Entities:  entities,
		Relations: relations,
		ChunkID:   chunk.ID,
	}, nil
}

// ExtractFromChunks processes multiple chunks in parallel.
func (e *Extractor) ExtractFromChunks(ctx context.Context, chunks []types.Chunk) ([]*types.ExtractionResult, error) {
	results := make([]*types.ExtractionResult, len(chunks))
	errs := make([]error, len(chunks))

	sem := make(chan struct{}, e.config.Concurrency)
	var wg sync.WaitGroup

	for i, chunk := range chunks {
		wg.Add(1)
		go func(idx int, c types.Chunk) {
			defer wg.Done()
			sem <- struct{}{}
			defer func() { <-sem }()

			result, err := e.ExtractFromChunk(ctx, c)
			results[idx] = result
			errs[idx] = err
		}(i, chunk)
	}

	wg.Wait()

	// Collect non-nil results, report first error
	var validResults []*types.ExtractionResult
	var firstErr error
	for i := range results {
		if errs[i] != nil && firstErr == nil {
			firstErr = errs[i]
		}
		if results[i] != nil {
			validResults = append(validResults, results[i])
		}
	}

	if len(validResults) == 0 && firstErr != nil {
		return nil, firstErr
	}

	return validResults, nil
}

// parseExtractionOutput parses the delimiter-based extraction format.
func parseExtractionOutput(output string) ([]types.Entity, []types.Relation) {
	var entities []types.Entity
	var relations []types.Relation

	lines := strings.Split(output, "\n")
	for _, line := range lines {
		line = strings.TrimSpace(line)
		if line == "" || line == completeToken {
			continue
		}

		// Remove surrounding quotes and parentheses in any order
		for {
			prev := line
			line = strings.TrimPrefix(line, "\"")
			line = strings.TrimSuffix(line, "\"")
			line = strings.TrimPrefix(line, "(")
			line = strings.TrimSuffix(line, ")")
			line = strings.TrimSpace(line)
			if line == prev {
				break
			}
		}

		parts := strings.Split(line, delimiter)
		if len(parts) < 2 {
			continue
		}

		recordType := strings.TrimSpace(strings.Trim(parts[0], "\""))

		switch strings.ToLower(recordType) {
		case "entity":
			if len(parts) >= 4 {
				entities = append(entities, types.Entity{
					Name:        normalizeEntityName(strings.TrimSpace(parts[1])),
					Type:        strings.TrimSpace(strings.ToUpper(parts[2])),
					Description: strings.TrimSpace(parts[3]),
				})
			}
		case "relationship":
			if len(parts) >= 6 {
				weight := 1.0
				if w, err := strconv.ParseFloat(strings.TrimSpace(parts[5]), 64); err == nil {
					weight = w
				}
				relations = append(relations, types.Relation{
					Source:      normalizeEntityName(strings.TrimSpace(parts[1])),
					Target:      normalizeEntityName(strings.TrimSpace(parts[2])),
					Description: strings.TrimSpace(parts[3]),
					Keywords:    strings.TrimSpace(parts[4]),
					Weight:      weight,
				})
			}
		}
	}

	return entities, relations
}

// normalizeEntityName normalizes entity names to title case for matching.
func normalizeEntityName(name string) string {
	name = strings.TrimSpace(name)
	if name == "" {
		return name
	}
	return strings.Title(strings.ToLower(name))
}

// validateEntities filters out entities whose names don't appear in source text.
// This is a basic hallucination detection mechanism.
func validateEntities(entities []types.Entity, sourceText string) []types.Entity {
	lower := strings.ToLower(sourceText)
	var valid []types.Entity
	for _, e := range entities {
		// Check if at least part of the entity name appears in source
		nameLower := strings.ToLower(e.Name)
		words := strings.Fields(nameLower)

		found := false
		// Full name match
		if strings.Contains(lower, nameLower) {
			found = true
		}
		// Partial match: at least one significant word (>2 chars) appears
		if !found {
			for _, w := range words {
				if len(w) > 2 && strings.Contains(lower, w) {
					found = true
					break
				}
			}
		}

		if found {
			valid = append(valid, e)
		}
	}
	return valid
}

// validateRelations filters out relations referencing non-existent entities.
func validateRelations(relations []types.Relation, validEntities []types.Entity) []types.Relation {
	entitySet := make(map[string]bool)
	for _, e := range validEntities {
		entitySet[strings.ToLower(e.Name)] = true
	}

	var valid []types.Relation
	for _, r := range relations {
		srcOK := entitySet[strings.ToLower(r.Source)]
		tgtOK := entitySet[strings.ToLower(r.Target)]
		if srcOK && tgtOK && r.Source != r.Target {
			valid = append(valid, r)
		}
	}
	return valid
}
