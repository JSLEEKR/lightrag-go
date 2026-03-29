package extract

import (
	"context"
	"testing"

	"github.com/JSLEEKR/lightrag-go/pkg/llm"
	"github.com/JSLEEKR/lightrag-go/pkg/types"
)

func setupMockExtractor() (*Extractor, *llm.MockProvider) {
	mock := llm.NewMockProvider()
	cfg := DefaultConfig()
	cfg.MaxContinuations = 0 // Disable continuation for predictable tests
	cfg.ValidateAgainstSource = false
	return New(mock, cfg), mock
}

func TestParseEntityOutput(t *testing.T) {
	output := `("entity"<|#|>Go Language<|#|>TECHNOLOGY<|#|>A programming language created by Google)
("entity"<|#|>Google<|#|>ORGANIZATION<|#|>A large technology company)
<|COMPLETE|>`

	entities, relations := parseExtractionOutput(output)

	if len(entities) != 2 {
		t.Fatalf("expected 2 entities, got %d", len(entities))
	}
	if len(relations) != 0 {
		t.Errorf("expected 0 relations, got %d", len(relations))
	}

	if entities[0].Name != "Go Language" {
		t.Errorf("entity 0 name: got %q", entities[0].Name)
	}
	if entities[0].Type != "TECHNOLOGY" {
		t.Errorf("entity 0 type: got %q", entities[0].Type)
	}
	if entities[1].Name != "Google" {
		t.Errorf("entity 1 name: got %q", entities[1].Name)
	}
}

func TestParseRelationOutput(t *testing.T) {
	output := `("relationship"<|#|>Go Language<|#|>Google<|#|>Go was created by Google<|#|>created, developed<|#|>0.9)
<|COMPLETE|>`

	entities, relations := parseExtractionOutput(output)

	if len(entities) != 0 {
		t.Errorf("expected 0 entities, got %d", len(entities))
	}
	if len(relations) != 1 {
		t.Fatalf("expected 1 relation, got %d", len(relations))
	}

	r := relations[0]
	if r.Source != "Go Language" {
		t.Errorf("source: got %q", r.Source)
	}
	if r.Target != "Google" {
		t.Errorf("target: got %q", r.Target)
	}
	if r.Weight != 0.9 {
		t.Errorf("weight: got %f", r.Weight)
	}
	if r.Keywords != "created, developed" {
		t.Errorf("keywords: got %q", r.Keywords)
	}
}

func TestParseMixedOutput(t *testing.T) {
	output := `("entity"<|#|>Python<|#|>TECHNOLOGY<|#|>A programming language)
("entity"<|#|>Guido Van Rossum<|#|>PERSON<|#|>Creator of Python)
("relationship"<|#|>Python<|#|>Guido Van Rossum<|#|>Created by<|#|>creator, author<|#|>0.95)
<|COMPLETE|>`

	entities, relations := parseExtractionOutput(output)

	if len(entities) != 2 {
		t.Errorf("expected 2 entities, got %d", len(entities))
	}
	if len(relations) != 1 {
		t.Errorf("expected 1 relation, got %d", len(relations))
	}
}

func TestParseEmptyOutput(t *testing.T) {
	entities, relations := parseExtractionOutput("")
	if len(entities) != 0 || len(relations) != 0 {
		t.Errorf("expected empty results for empty output")
	}
}

func TestParseOnlyComplete(t *testing.T) {
	entities, relations := parseExtractionOutput("<|COMPLETE|>")
	if len(entities) != 0 || len(relations) != 0 {
		t.Errorf("expected empty results for COMPLETE-only output")
	}
}

func TestParseMalformedOutput(t *testing.T) {
	output := `Some random text
not in the right format
("entity"<|#|>Valid Entity<|#|>CONCEPT<|#|>This is valid)
garbage line
<|COMPLETE|>`

	entities, relations := parseExtractionOutput(output)
	if len(entities) != 1 {
		t.Fatalf("expected 1 valid entity, got %d", len(entities))
	}
	if entities[0].Name != "Valid Entity" {
		t.Errorf("entity name: got %q", entities[0].Name)
	}
	if len(relations) != 0 {
		t.Errorf("expected 0 relations, got %d", len(relations))
	}
}

func TestParseInvalidWeight(t *testing.T) {
	output := `("relationship"<|#|>A<|#|>B<|#|>Desc<|#|>keys<|#|>not_a_number)
<|COMPLETE|>`

	_, relations := parseExtractionOutput(output)
	if len(relations) != 1 {
		t.Fatalf("expected 1 relation, got %d", len(relations))
	}
	if relations[0].Weight != 1.0 {
		t.Errorf("invalid weight should default to 1.0, got %f", relations[0].Weight)
	}
}

func TestNormalizeEntityName(t *testing.T) {
	tests := []struct {
		input    string
		expected string
	}{
		{"go language", "Go Language"},
		{"PYTHON", "Python"},
		{"  spaces  ", "Spaces"},
		{"", ""},
	}

	for _, tt := range tests {
		got := normalizeEntityName(tt.input)
		if got != tt.expected {
			t.Errorf("normalizeEntityName(%q) = %q, want %q", tt.input, got, tt.expected)
		}
	}
}

func TestValidateEntities(t *testing.T) {
	sourceText := "Go is a programming language created by Google. It was designed by Rob Pike."

	entities := []types.Entity{
		{Name: "Go", Type: "TECHNOLOGY"},
		{Name: "Google", Type: "ORGANIZATION"},
		{Name: "Rob Pike", Type: "PERSON"},
		{Name: "Noah Carter", Type: "PERSON"},        // Hallucinated
		{Name: "Tokyo Olympics", Type: "EVENT"},       // Hallucinated
	}

	valid := validateEntities(entities, sourceText)

	if len(valid) != 3 {
		t.Fatalf("expected 3 valid entities, got %d", len(valid))
	}

	names := map[string]bool{}
	for _, e := range valid {
		names[e.Name] = true
	}
	if !names["Go"] || !names["Google"] || !names["Rob Pike"] {
		t.Errorf("expected Go, Google, Rob Pike; got %v", names)
	}
	if names["Noah Carter"] || names["Tokyo Olympics"] {
		t.Errorf("hallucinated entities should be filtered")
	}
}

func TestValidateRelations(t *testing.T) {
	entities := []types.Entity{
		{Name: "Go"},
		{Name: "Google"},
	}

	relations := []types.Relation{
		{Source: "Go", Target: "Google", Description: "Created by"},
		{Source: "Go", Target: "Rust", Description: "Competes with"},  // Rust not in entities
		{Source: "Go", Target: "Go", Description: "Self reference"},   // Same source/target
	}

	valid := validateRelations(relations, entities)

	if len(valid) != 1 {
		t.Fatalf("expected 1 valid relation, got %d", len(valid))
	}
	if valid[0].Source != "Go" || valid[0].Target != "Google" {
		t.Errorf("wrong valid relation")
	}
}

func TestExtractFromChunk(t *testing.T) {
	ext, mock := setupMockExtractor()

	mock.SetFallback(`("entity"<|#|>Test Entity<|#|>CONCEPT<|#|>A test concept)
("entity"<|#|>Another Entity<|#|>TECHNOLOGY<|#|>A technology)
("relationship"<|#|>Test Entity<|#|>Another Entity<|#|>Related to<|#|>related<|#|>0.8)
<|COMPLETE|>`)

	chunk := types.Chunk{
		ID:      "chunk1",
		Content: "This is about test entity and another entity concept",
	}

	result, err := ext.ExtractFromChunk(context.Background(), chunk)
	if err != nil {
		t.Fatalf("extract: %v", err)
	}

	if result == nil {
		t.Fatal("result is nil")
	}
	if result.ChunkID != "chunk1" {
		t.Errorf("chunk ID: got %q", result.ChunkID)
	}
	if len(result.Entities) != 2 {
		t.Errorf("expected 2 entities, got %d", len(result.Entities))
	}
	if len(result.Relations) != 1 {
		t.Errorf("expected 1 relation, got %d", len(result.Relations))
	}

	// Check source IDs are set
	for _, e := range result.Entities {
		if len(e.SourceIDs) != 1 || e.SourceIDs[0] != "chunk1" {
			t.Errorf("entity source IDs not set correctly")
		}
	}
}

func TestExtractFromChunksParallel(t *testing.T) {
	ext, mock := setupMockExtractor()

	mock.SetFallback(`("entity"<|#|>Entity<|#|>CONCEPT<|#|>A concept)
<|COMPLETE|>`)

	chunks := make([]types.Chunk, 10)
	for i := range chunks {
		chunks[i] = types.Chunk{
			ID:      "chunk" + string(rune('0'+i)),
			Content: "Content about entity things",
		}
	}

	results, err := ext.ExtractFromChunks(context.Background(), chunks)
	if err != nil {
		t.Fatalf("extract: %v", err)
	}

	if len(results) != 10 {
		t.Errorf("expected 10 results, got %d", len(results))
	}
}

func TestExtractFromChunksEmpty(t *testing.T) {
	ext, _ := setupMockExtractor()

	results, err := ext.ExtractFromChunks(context.Background(), nil)
	if err != nil {
		t.Fatalf("extract: %v", err)
	}
	if len(results) != 0 {
		t.Errorf("expected 0 results, got %d", len(results))
	}
}

func TestDefaultExtractConfig(t *testing.T) {
	cfg := DefaultConfig()
	if cfg.Concurrency != 4 {
		t.Errorf("default concurrency: got %d, want 4", cfg.Concurrency)
	}
	if cfg.MaxContinuations != 1 {
		t.Errorf("default max continuations: got %d, want 1", cfg.MaxContinuations)
	}
	if !cfg.ValidateAgainstSource {
		t.Error("default ValidateAgainstSource should be true")
	}
}

func TestExtractWithValidation(t *testing.T) {
	mock := llm.NewMockProvider()
	cfg := DefaultConfig()
	cfg.MaxContinuations = 0
	cfg.ValidateAgainstSource = true
	ext := New(mock, cfg)

	mock.SetFallback(`("entity"<|#|>Go<|#|>TECHNOLOGY<|#|>A language)
("entity"<|#|>Tokyo Olympics<|#|>EVENT<|#|>Hallucinated)
<|COMPLETE|>`)

	chunk := types.Chunk{
		ID:      "chunk1",
		Content: "Go is a programming language by Google",
	}

	result, err := ext.ExtractFromChunk(context.Background(), chunk)
	if err != nil {
		t.Fatalf("extract: %v", err)
	}

	// "Tokyo Olympics" should be filtered out
	for _, e := range result.Entities {
		if e.Name == "Tokyo Olympics" {
			t.Error("hallucinated entity should be filtered")
		}
	}
}

func TestParseEntityWithQuotes(t *testing.T) {
	output := `"("entity"<|#|>Machine Learning<|#|>CONCEPT<|#|>A field of AI)"
<|COMPLETE|>`

	entities, _ := parseExtractionOutput(output)
	if len(entities) != 1 {
		t.Fatalf("expected 1 entity, got %d", len(entities))
	}
}

func TestParsePartialEntity(t *testing.T) {
	// Entity with fewer than 4 parts should be skipped
	output := `("entity"<|#|>Incomplete)
<|COMPLETE|>`

	entities, _ := parseExtractionOutput(output)
	if len(entities) != 0 {
		t.Errorf("expected 0 entities for incomplete format, got %d", len(entities))
	}
}

func TestParsePartialRelation(t *testing.T) {
	// Relation with fewer than 6 parts should be skipped
	output := `("relationship"<|#|>A<|#|>B<|#|>Desc)
<|COMPLETE|>`

	_, relations := parseExtractionOutput(output)
	if len(relations) != 0 {
		t.Errorf("expected 0 relations for incomplete format, got %d", len(relations))
	}
}
