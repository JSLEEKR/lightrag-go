// Package graph implements an in-memory knowledge graph with entity merging
// and fuzzy matching support.
package graph

import (
	"encoding/json"
	"fmt"
	"os"
	"strings"
	"sync"

	"github.com/JSLEEKR/lightrag-go/pkg/types"
)

// Graph is a thread-safe in-memory knowledge graph.
type Graph struct {
	mu    sync.RWMutex
	nodes map[string]*Node
	edges map[string]*Edge
}

// Node represents a knowledge graph entity node.
type Node struct {
	Entity types.Entity
}

// Edge represents a knowledge graph relation edge.
type Edge struct {
	Relation types.Relation
}

// edgeKey creates a unique key for an edge.
func edgeKey(source, target string) string {
	return strings.ToLower(source) + "→" + strings.ToLower(target)
}

// New creates a new empty graph.
func New() *Graph {
	return &Graph{
		nodes: make(map[string]*Node),
		edges: make(map[string]*Edge),
	}
}

// AddEntity adds or merges an entity into the graph.
func (g *Graph) AddEntity(entity types.Entity) {
	g.mu.Lock()
	defer g.mu.Unlock()

	key := strings.ToLower(entity.Name)

	if existing, ok := g.nodes[key]; ok {
		// Merge: combine descriptions and source IDs
		existing.Entity.Description = mergeDescriptions(existing.Entity.Description, entity.Description)
		existing.Entity.SourceIDs = mergeStringSlices(existing.Entity.SourceIDs, entity.SourceIDs)
		if existing.Entity.Type == "" || existing.Entity.Type == "OTHER" {
			existing.Entity.Type = entity.Type
		}
	} else {
		g.nodes[key] = &Node{Entity: entity}
	}
}

// AddRelation adds or merges a relation into the graph.
func (g *Graph) AddRelation(relation types.Relation) {
	g.mu.Lock()
	defer g.mu.Unlock()

	key := edgeKey(relation.Source, relation.Target)

	if existing, ok := g.edges[key]; ok {
		existing.Relation.Description = mergeDescriptions(existing.Relation.Description, relation.Description)
		existing.Relation.SourceIDs = mergeStringSlices(existing.Relation.SourceIDs, relation.SourceIDs)
		if relation.Weight > existing.Relation.Weight {
			existing.Relation.Weight = relation.Weight
		}
		if relation.Keywords != "" {
			if existing.Relation.Keywords != "" {
				existing.Relation.Keywords += ", " + relation.Keywords
			} else {
				existing.Relation.Keywords = relation.Keywords
			}
		}
	} else {
		g.edges[key] = &Edge{Relation: relation}
	}
}

// GetEntity returns an entity by name (case-insensitive).
func (g *Graph) GetEntity(name string) (*types.Entity, bool) {
	g.mu.RLock()
	defer g.mu.RUnlock()

	key := strings.ToLower(name)
	node, ok := g.nodes[key]
	if !ok {
		return nil, false
	}
	e := node.Entity
	return &e, true
}

// GetRelation returns a relation by source and target.
func (g *Graph) GetRelation(source, target string) (*types.Relation, bool) {
	g.mu.RLock()
	defer g.mu.RUnlock()

	key := edgeKey(source, target)
	edge, ok := g.edges[key]
	if !ok {
		return nil, false
	}
	r := edge.Relation
	return &r, true
}

// GetNeighbors returns 1-hop neighbor entities for a given entity.
func (g *Graph) GetNeighbors(name string, maxHops int) []types.Entity {
	g.mu.RLock()
	defer g.mu.RUnlock()

	if maxHops <= 0 {
		maxHops = 1
	}

	visited := make(map[string]bool)
	nameLower := strings.ToLower(name)
	visited[nameLower] = true

	current := []string{nameLower}
	var result []types.Entity

	for hop := 0; hop < maxHops; hop++ {
		var next []string
		for _, nodeKey := range current {
			for _, edge := range g.edges {
				srcLower := strings.ToLower(edge.Relation.Source)
				tgtLower := strings.ToLower(edge.Relation.Target)

				if srcLower == nodeKey && !visited[tgtLower] {
					visited[tgtLower] = true
					next = append(next, tgtLower)
					if n, ok := g.nodes[tgtLower]; ok {
						result = append(result, n.Entity)
					}
				}
				if tgtLower == nodeKey && !visited[srcLower] {
					visited[srcLower] = true
					next = append(next, srcLower)
					if n, ok := g.nodes[srcLower]; ok {
						result = append(result, n.Entity)
					}
				}
			}
		}
		current = next
	}

	return result
}

// GetEntityRelations returns all relations involving a given entity.
func (g *Graph) GetEntityRelations(name string) []types.Relation {
	g.mu.RLock()
	defer g.mu.RUnlock()

	nameLower := strings.ToLower(name)
	var result []types.Relation

	for _, edge := range g.edges {
		srcLower := strings.ToLower(edge.Relation.Source)
		tgtLower := strings.ToLower(edge.Relation.Target)
		if srcLower == nameLower || tgtLower == nameLower {
			result = append(result, edge.Relation)
		}
	}
	return result
}

// AllEntities returns all entities in the graph.
func (g *Graph) AllEntities() []types.Entity {
	g.mu.RLock()
	defer g.mu.RUnlock()

	result := make([]types.Entity, 0, len(g.nodes))
	for _, node := range g.nodes {
		result = append(result, node.Entity)
	}
	return result
}

// AllRelations returns all relations in the graph.
func (g *Graph) AllRelations() []types.Relation {
	g.mu.RLock()
	defer g.mu.RUnlock()

	result := make([]types.Relation, 0, len(g.edges))
	for _, edge := range g.edges {
		result = append(result, edge.Relation)
	}
	return result
}

// Stats returns graph statistics.
func (g *Graph) Stats() types.GraphStats {
	g.mu.RLock()
	defer g.mu.RUnlock()

	entityTypes := make(map[string]int)
	docIDs := make(map[string]bool)
	chunkIDs := make(map[string]bool)

	for _, node := range g.nodes {
		entityTypes[node.Entity.Type]++
		for _, sid := range node.Entity.SourceIDs {
			chunkIDs[sid] = true
		}
	}
	for _, edge := range g.edges {
		for _, sid := range edge.Relation.SourceIDs {
			chunkIDs[sid] = true
		}
	}

	return types.GraphStats{
		NodeCount:     len(g.nodes),
		EdgeCount:     len(g.edges),
		DocumentCount: len(docIDs),
		ChunkCount:    len(chunkIDs),
		EntityTypes:   entityTypes,
	}
}

// FuzzyMatch finds entities matching the given name using Levenshtein distance.
func (g *Graph) FuzzyMatch(name string, maxDistance int) []types.Entity {
	g.mu.RLock()
	defer g.mu.RUnlock()

	nameLower := strings.ToLower(name)
	var result []types.Entity

	for key, node := range g.nodes {
		if levenshtein(nameLower, key) <= maxDistance {
			result = append(result, node.Entity)
		}
	}
	return result
}

// NodeCount returns the number of nodes.
func (g *Graph) NodeCount() int {
	g.mu.RLock()
	defer g.mu.RUnlock()
	return len(g.nodes)
}

// EdgeCount returns the number of edges.
func (g *Graph) EdgeCount() int {
	g.mu.RLock()
	defer g.mu.RUnlock()
	return len(g.edges)
}

// SaveToFile persists the graph to a JSON file.
func (g *Graph) SaveToFile(path string) error {
	g.mu.RLock()
	defer g.mu.RUnlock()

	data := graphData{
		Entities:  make([]types.Entity, 0, len(g.nodes)),
		Relations: make([]types.Relation, 0, len(g.edges)),
	}
	for _, n := range g.nodes {
		data.Entities = append(data.Entities, n.Entity)
	}
	for _, e := range g.edges {
		data.Relations = append(data.Relations, e.Relation)
	}

	f, err := os.Create(path)
	if err != nil {
		return fmt.Errorf("create file: %w", err)
	}
	defer f.Close()

	enc := json.NewEncoder(f)
	enc.SetIndent("", "  ")
	return enc.Encode(data)
}

// LoadFromFile loads a graph from a JSON file.
func LoadFromFile(path string) (*Graph, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("open file: %w", err)
	}
	defer f.Close()

	var data graphData
	if err := json.NewDecoder(f).Decode(&data); err != nil {
		return nil, fmt.Errorf("decode: %w", err)
	}

	g := New()
	for _, e := range data.Entities {
		g.AddEntity(e)
	}
	for _, r := range data.Relations {
		g.AddRelation(r)
	}
	return g, nil
}

type graphData struct {
	Entities  []types.Entity   `json:"entities"`
	Relations []types.Relation `json:"relations"`
}

// mergeDescriptions merges two descriptions, avoiding duplicates.
func mergeDescriptions(existing, new string) string {
	if existing == "" {
		return new
	}
	if new == "" {
		return existing
	}
	if strings.Contains(existing, new) {
		return existing
	}
	return existing + " " + new
}

// mergeStringSlices merges two string slices with deduplication.
func mergeStringSlices(a, b []string) []string {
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

// levenshtein computes the Levenshtein edit distance between two strings.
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
			matrix[i][j] = minOf(
				matrix[i-1][j]+1,
				matrix[i][j-1]+1,
				matrix[i-1][j-1]+cost,
			)
		}
	}
	return matrix[len(a)][len(b)]
}

func minOf(a, b, c int) int {
	m := a
	if b < m {
		m = b
	}
	if c < m {
		m = c
	}
	return m
}
