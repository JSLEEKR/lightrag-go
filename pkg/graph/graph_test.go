package graph

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/JSLEEKR/lightrag-go/pkg/types"
)

func TestNewGraph(t *testing.T) {
	g := New()
	if g.NodeCount() != 0 {
		t.Errorf("new graph should have 0 nodes, got %d", g.NodeCount())
	}
	if g.EdgeCount() != 0 {
		t.Errorf("new graph should have 0 edges, got %d", g.EdgeCount())
	}
}

func TestAddEntity(t *testing.T) {
	g := New()
	g.AddEntity(types.Entity{Name: "Go", Type: "TECHNOLOGY", Description: "A language"})

	if g.NodeCount() != 1 {
		t.Errorf("expected 1 node, got %d", g.NodeCount())
	}

	e, ok := g.GetEntity("Go")
	if !ok {
		t.Fatal("entity not found")
	}
	if e.Name != "Go" || e.Type != "TECHNOLOGY" {
		t.Errorf("entity mismatch: %+v", e)
	}
}

func TestAddEntityCaseInsensitive(t *testing.T) {
	g := New()
	g.AddEntity(types.Entity{Name: "Go", Type: "TECHNOLOGY"})

	e, ok := g.GetEntity("go")
	if !ok {
		t.Fatal("case-insensitive lookup failed")
	}
	if e.Name != "Go" {
		t.Errorf("expected 'Go', got %q", e.Name)
	}
}

func TestMergeEntity(t *testing.T) {
	g := New()
	g.AddEntity(types.Entity{Name: "Go", Type: "TECHNOLOGY", Description: "A language", SourceIDs: []string{"c1"}})
	g.AddEntity(types.Entity{Name: "Go", Type: "TECHNOLOGY", Description: "Created by Google", SourceIDs: []string{"c2"}})

	if g.NodeCount() != 1 {
		t.Errorf("merged entity should result in 1 node, got %d", g.NodeCount())
	}

	e, _ := g.GetEntity("Go")
	if len(e.SourceIDs) != 2 {
		t.Errorf("expected 2 source IDs, got %d", len(e.SourceIDs))
	}
}

func TestAddRelation(t *testing.T) {
	g := New()
	g.AddRelation(types.Relation{Source: "Go", Target: "Google", Description: "Created by", Weight: 0.9})

	if g.EdgeCount() != 1 {
		t.Errorf("expected 1 edge, got %d", g.EdgeCount())
	}

	r, ok := g.GetRelation("Go", "Google")
	if !ok {
		t.Fatal("relation not found")
	}
	if r.Weight != 0.9 {
		t.Errorf("weight mismatch: %f", r.Weight)
	}
}

func TestMergeRelation(t *testing.T) {
	g := New()
	g.AddRelation(types.Relation{Source: "Go", Target: "Google", Description: "Created by", Weight: 0.5, SourceIDs: []string{"c1"}})
	g.AddRelation(types.Relation{Source: "Go", Target: "Google", Description: "Developed at", Weight: 0.9, SourceIDs: []string{"c2"}})

	if g.EdgeCount() != 1 {
		t.Errorf("merged relation should result in 1 edge, got %d", g.EdgeCount())
	}

	r, _ := g.GetRelation("Go", "Google")
	if r.Weight != 0.9 {
		t.Errorf("should keep higher weight: got %f", r.Weight)
	}
	if len(r.SourceIDs) != 2 {
		t.Errorf("expected 2 source IDs, got %d", len(r.SourceIDs))
	}
}

func TestGetNeighbors(t *testing.T) {
	g := New()
	g.AddEntity(types.Entity{Name: "A", Type: "CONCEPT"})
	g.AddEntity(types.Entity{Name: "B", Type: "CONCEPT"})
	g.AddEntity(types.Entity{Name: "C", Type: "CONCEPT"})
	g.AddEntity(types.Entity{Name: "D", Type: "CONCEPT"})

	g.AddRelation(types.Relation{Source: "A", Target: "B"})
	g.AddRelation(types.Relation{Source: "B", Target: "C"})
	g.AddRelation(types.Relation{Source: "C", Target: "D"})

	// 1-hop from A
	neighbors := g.GetNeighbors("A", 1)
	if len(neighbors) != 1 {
		t.Errorf("expected 1 neighbor at 1 hop, got %d", len(neighbors))
	}

	// 2-hop from A
	neighbors2 := g.GetNeighbors("A", 2)
	if len(neighbors2) != 2 {
		t.Errorf("expected 2 neighbors at 2 hops, got %d", len(neighbors2))
	}
}

func TestGetNeighborsBidirectional(t *testing.T) {
	g := New()
	g.AddEntity(types.Entity{Name: "Center"})
	g.AddEntity(types.Entity{Name: "Left"})
	g.AddEntity(types.Entity{Name: "Right"})

	g.AddRelation(types.Relation{Source: "Left", Target: "Center"})
	g.AddRelation(types.Relation{Source: "Center", Target: "Right"})

	neighbors := g.GetNeighbors("Center", 1)
	if len(neighbors) != 2 {
		t.Errorf("expected 2 neighbors (bidirectional), got %d", len(neighbors))
	}
}

func TestGetEntityRelations(t *testing.T) {
	g := New()
	g.AddRelation(types.Relation{Source: "A", Target: "B"})
	g.AddRelation(types.Relation{Source: "B", Target: "C"})
	g.AddRelation(types.Relation{Source: "D", Target: "A"})

	rels := g.GetEntityRelations("A")
	if len(rels) != 2 {
		t.Errorf("expected 2 relations involving A, got %d", len(rels))
	}
}

func TestAllEntities(t *testing.T) {
	g := New()
	g.AddEntity(types.Entity{Name: "A"})
	g.AddEntity(types.Entity{Name: "B"})
	g.AddEntity(types.Entity{Name: "C"})

	all := g.AllEntities()
	if len(all) != 3 {
		t.Errorf("expected 3 entities, got %d", len(all))
	}
}

func TestAllRelations(t *testing.T) {
	g := New()
	g.AddRelation(types.Relation{Source: "A", Target: "B"})
	g.AddRelation(types.Relation{Source: "B", Target: "C"})

	all := g.AllRelations()
	if len(all) != 2 {
		t.Errorf("expected 2 relations, got %d", len(all))
	}
}

func TestStats(t *testing.T) {
	g := New()
	g.AddEntity(types.Entity{Name: "A", Type: "PERSON", SourceIDs: []string{"c1"}})
	g.AddEntity(types.Entity{Name: "B", Type: "TECHNOLOGY", SourceIDs: []string{"c1", "c2"}})
	g.AddRelation(types.Relation{Source: "A", Target: "B", SourceIDs: []string{"c1"}})

	stats := g.Stats()
	if stats.NodeCount != 2 {
		t.Errorf("node count: %d", stats.NodeCount)
	}
	if stats.EdgeCount != 1 {
		t.Errorf("edge count: %d", stats.EdgeCount)
	}
	if stats.EntityTypes["PERSON"] != 1 {
		t.Errorf("PERSON count: %d", stats.EntityTypes["PERSON"])
	}
	if stats.EntityTypes["TECHNOLOGY"] != 1 {
		t.Errorf("TECHNOLOGY count: %d", stats.EntityTypes["TECHNOLOGY"])
	}
}

func TestFuzzyMatch(t *testing.T) {
	g := New()
	g.AddEntity(types.Entity{Name: "Google"})
	g.AddEntity(types.Entity{Name: "Golang"})
	g.AddEntity(types.Entity{Name: "Microsoft"})

	matches := g.FuzzyMatch("Googl", 1)
	if len(matches) != 1 {
		t.Errorf("expected 1 fuzzy match, got %d", len(matches))
	}

	matches2 := g.FuzzyMatch("Gogle", 2)
	if len(matches2) < 1 {
		t.Errorf("expected at least 1 match with distance 2")
	}
}

func TestFuzzyMatchNoMatch(t *testing.T) {
	g := New()
	g.AddEntity(types.Entity{Name: "Apple"})

	matches := g.FuzzyMatch("Zebra", 1)
	if len(matches) != 0 {
		t.Errorf("expected 0 matches, got %d", len(matches))
	}
}

func TestLevenshtein(t *testing.T) {
	tests := []struct {
		a, b     string
		expected int
	}{
		{"", "", 0},
		{"a", "", 1},
		{"", "b", 1},
		{"cat", "cat", 0},
		{"cat", "car", 1},
		{"kitten", "sitting", 3},
		{"google", "googl", 1},
	}

	for _, tt := range tests {
		got := levenshtein(tt.a, tt.b)
		if got != tt.expected {
			t.Errorf("levenshtein(%q, %q) = %d, want %d", tt.a, tt.b, got, tt.expected)
		}
	}
}

func TestSaveAndLoad(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "test_graph.json")

	g := New()
	g.AddEntity(types.Entity{Name: "Go", Type: "TECHNOLOGY", Description: "A language"})
	g.AddEntity(types.Entity{Name: "Google", Type: "ORGANIZATION", Description: "A company"})
	g.AddRelation(types.Relation{Source: "Go", Target: "Google", Description: "Created by", Weight: 0.9})

	if err := g.SaveToFile(path); err != nil {
		t.Fatalf("save: %v", err)
	}

	loaded, err := LoadFromFile(path)
	if err != nil {
		t.Fatalf("load: %v", err)
	}

	if loaded.NodeCount() != 2 {
		t.Errorf("loaded node count: %d", loaded.NodeCount())
	}
	if loaded.EdgeCount() != 1 {
		t.Errorf("loaded edge count: %d", loaded.EdgeCount())
	}

	e, ok := loaded.GetEntity("Go")
	if !ok {
		t.Fatal("Go entity not found after load")
	}
	if e.Description != "A language" {
		t.Errorf("description mismatch: %q", e.Description)
	}
}

func TestLoadNonexistentFile(t *testing.T) {
	_, err := LoadFromFile("/nonexistent/path/graph.json")
	if err == nil {
		t.Error("expected error for nonexistent file")
	}
}

func TestSaveToInvalidPath(t *testing.T) {
	g := New()
	err := g.SaveToFile("/nonexistent/dir/graph.json")
	if err == nil {
		t.Error("expected error for invalid path")
	}
}

func TestLoadInvalidJSON(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "invalid.json")
	os.WriteFile(path, []byte("not json"), 0644)

	_, err := LoadFromFile(path)
	if err == nil {
		t.Error("expected error for invalid JSON")
	}
}

func TestMergeDescriptions(t *testing.T) {
	tests := []struct {
		a, b, expected string
	}{
		{"", "new", "new"},
		{"existing", "", "existing"},
		{"desc", "desc", "desc"}, // duplicate
		{"first", "second", "first second"},
	}

	for _, tt := range tests {
		got := mergeDescriptions(tt.a, tt.b)
		if got != tt.expected {
			t.Errorf("mergeDescriptions(%q, %q) = %q, want %q", tt.a, tt.b, got, tt.expected)
		}
	}
}

func TestMergeStringSlices(t *testing.T) {
	a := []string{"a", "b"}
	b := []string{"b", "c"}
	result := mergeStringSlices(a, b)

	if len(result) != 3 {
		t.Errorf("expected 3, got %d: %v", len(result), result)
	}
}

func TestGetEntityNotFound(t *testing.T) {
	g := New()
	_, ok := g.GetEntity("nonexistent")
	if ok {
		t.Error("expected not found")
	}
}

func TestGetRelationNotFound(t *testing.T) {
	g := New()
	_, ok := g.GetRelation("A", "B")
	if ok {
		t.Error("expected not found")
	}
}

func TestEntityTypeMerge(t *testing.T) {
	g := New()
	g.AddEntity(types.Entity{Name: "X", Type: "OTHER"})
	g.AddEntity(types.Entity{Name: "X", Type: "PERSON"})

	e, _ := g.GetEntity("X")
	if e.Type != "PERSON" {
		t.Errorf("type should upgrade from OTHER to PERSON, got %q", e.Type)
	}
}

func TestRelationKeywordsMerge(t *testing.T) {
	g := New()
	g.AddRelation(types.Relation{Source: "A", Target: "B", Keywords: "created"})
	g.AddRelation(types.Relation{Source: "A", Target: "B", Keywords: "developed"})

	r, _ := g.GetRelation("A", "B")
	if r.Keywords != "created, developed" {
		t.Errorf("keywords: got %q", r.Keywords)
	}
}

func TestGetNeighborsNoEdges(t *testing.T) {
	g := New()
	g.AddEntity(types.Entity{Name: "Isolated"})

	neighbors := g.GetNeighbors("Isolated", 1)
	if len(neighbors) != 0 {
		t.Errorf("expected 0 neighbors for isolated node, got %d", len(neighbors))
	}
}
