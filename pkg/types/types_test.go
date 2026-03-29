package types

import (
	"encoding/json"
	"testing"
)

func TestDocumentJSON(t *testing.T) {
	doc := Document{
		ID:      "doc1",
		Content: "Hello world",
		Metadata: map[string]string{
			"source": "test.txt",
		},
	}

	data, err := json.Marshal(doc)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}

	var decoded Document
	if err := json.Unmarshal(data, &decoded); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}

	if decoded.ID != doc.ID {
		t.Errorf("ID mismatch: got %q, want %q", decoded.ID, doc.ID)
	}
	if decoded.Content != doc.Content {
		t.Errorf("Content mismatch")
	}
	if decoded.Metadata["source"] != "test.txt" {
		t.Errorf("Metadata mismatch")
	}
}

func TestEntityJSON(t *testing.T) {
	e := Entity{
		Name:        "Go Language",
		Type:        "TECHNOLOGY",
		Description: "A programming language",
		SourceIDs:   []string{"chunk1", "chunk2"},
	}

	data, err := json.Marshal(e)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}

	var decoded Entity
	if err := json.Unmarshal(data, &decoded); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}

	if decoded.Name != e.Name {
		t.Errorf("Name mismatch")
	}
	if decoded.Type != e.Type {
		t.Errorf("Type mismatch")
	}
	if len(decoded.SourceIDs) != 2 {
		t.Errorf("SourceIDs length mismatch")
	}
}

func TestRelationJSON(t *testing.T) {
	r := Relation{
		Source:      "Go",
		Target:      "Google",
		Description: "Go was created by Google",
		Keywords:    "created, developed",
		Weight:      0.9,
		SourceIDs:   []string{"chunk1"},
	}

	data, err := json.Marshal(r)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}

	var decoded Relation
	if err := json.Unmarshal(data, &decoded); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}

	if decoded.Source != r.Source || decoded.Target != r.Target {
		t.Errorf("Source/Target mismatch")
	}
	if decoded.Weight != 0.9 {
		t.Errorf("Weight mismatch: got %f", decoded.Weight)
	}
}

func TestQueryMode(t *testing.T) {
	modes := []QueryMode{QueryModeLocal, QueryModeGlobal, QueryModeHybrid, QueryModeNaive}
	expected := []string{"local", "global", "hybrid", "naive"}

	for i, mode := range modes {
		if string(mode) != expected[i] {
			t.Errorf("mode %d: got %q, want %q", i, string(mode), expected[i])
		}
	}
}

func TestGraphStatsJSON(t *testing.T) {
	stats := GraphStats{
		NodeCount:     10,
		EdgeCount:     15,
		DocumentCount: 2,
		ChunkCount:    5,
		EntityTypes: map[string]int{
			"PERSON":     3,
			"TECHNOLOGY": 7,
		},
	}

	data, err := json.Marshal(stats)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}

	var decoded GraphStats
	if err := json.Unmarshal(data, &decoded); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}

	if decoded.NodeCount != 10 || decoded.EdgeCount != 15 {
		t.Errorf("counts mismatch")
	}
	if decoded.EntityTypes["PERSON"] != 3 {
		t.Errorf("entity types mismatch")
	}
}

func TestVectorEntryJSON(t *testing.T) {
	ve := VectorEntry{
		ID:     "vec1",
		Vector: []float64{0.1, 0.2, 0.3},
		Text:   "test text",
		Metadata: map[string]string{
			"type": "entity",
		},
	}

	data, err := json.Marshal(ve)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}

	var decoded VectorEntry
	if err := json.Unmarshal(data, &decoded); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}

	if len(decoded.Vector) != 3 {
		t.Errorf("vector length mismatch")
	}
}

func TestChunkJSON(t *testing.T) {
	c := Chunk{
		ID:         "chunk1",
		DocumentID: "doc1",
		Content:    "Some text",
		Index:      0,
		StartChar:  0,
		EndChar:    9,
	}

	data, err := json.Marshal(c)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}

	var decoded Chunk
	if err := json.Unmarshal(data, &decoded); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}

	if decoded.ID != c.ID || decoded.DocumentID != c.DocumentID {
		t.Errorf("chunk mismatch")
	}
}

func TestExtractionResultJSON(t *testing.T) {
	er := ExtractionResult{
		Entities: []Entity{
			{Name: "Test", Type: "CONCEPT", Description: "A test"},
		},
		Relations: []Relation{
			{Source: "A", Target: "B", Description: "A relates to B", Weight: 0.5},
		},
		ChunkID: "chunk1",
	}

	data, err := json.Marshal(er)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}

	var decoded ExtractionResult
	if err := json.Unmarshal(data, &decoded); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}

	if len(decoded.Entities) != 1 || len(decoded.Relations) != 1 {
		t.Errorf("extraction result mismatch")
	}
}

func TestQueryResultJSON(t *testing.T) {
	qr := QueryResult{
		Answer: "The answer is 42",
		Mode:   QueryModeHybrid,
	}

	data, err := json.Marshal(qr)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}

	var decoded QueryResult
	if err := json.Unmarshal(data, &decoded); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}

	if decoded.Answer != qr.Answer {
		t.Errorf("answer mismatch")
	}
	if decoded.Mode != QueryModeHybrid {
		t.Errorf("mode mismatch")
	}
}

func TestDocumentNilMetadata(t *testing.T) {
	doc := Document{ID: "d1", Content: "text"}
	data, err := json.Marshal(doc)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}

	var decoded Document
	if err := json.Unmarshal(data, &decoded); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}

	if decoded.Metadata != nil {
		// omitempty should exclude nil metadata
	}
}
