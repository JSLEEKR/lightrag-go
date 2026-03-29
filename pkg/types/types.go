// Package types defines shared data structures for lightrag-go.
package types

// Document represents an ingested document.
type Document struct {
	ID       string            `json:"id"`
	Content  string            `json:"content"`
	Metadata map[string]string `json:"metadata,omitempty"`
}

// Chunk is a token-bounded segment of a document.
type Chunk struct {
	ID         string `json:"id"`
	DocumentID string `json:"document_id"`
	Content    string `json:"content"`
	Index      int    `json:"index"`
	StartChar  int    `json:"start_char"`
	EndChar    int    `json:"end_char"`
}

// Entity represents a knowledge graph node extracted from text.
type Entity struct {
	Name        string   `json:"name"`
	Type        string   `json:"type"`
	Description string   `json:"description"`
	SourceIDs   []string `json:"source_ids"`
}

// Relation represents a knowledge graph edge.
type Relation struct {
	Source      string   `json:"source"`
	Target      string   `json:"target"`
	Description string   `json:"description"`
	Keywords    string   `json:"keywords"`
	Weight      float64  `json:"weight"`
	SourceIDs   []string `json:"source_ids"`
}

// ExtractionResult holds entities and relations from one chunk.
type ExtractionResult struct {
	Entities  []Entity  `json:"entities"`
	Relations []Relation `json:"relations"`
	ChunkID   string     `json:"chunk_id"`
}

// QueryMode defines how retrieval is performed.
type QueryMode string

const (
	QueryModeLocal  QueryMode = "local"
	QueryModeGlobal QueryMode = "global"
	QueryModeHybrid QueryMode = "hybrid"
	QueryModeNaive  QueryMode = "naive"
)

// QueryResult holds the final answer and supporting context.
type QueryResult struct {
	Answer   string   `json:"answer"`
	Entities []Entity `json:"entities,omitempty"`
	Relations []Relation `json:"relations,omitempty"`
	Chunks   []Chunk  `json:"chunks,omitempty"`
	Mode     QueryMode `json:"mode"`
}

// VectorEntry stores an embedding with its associated ID and metadata.
type VectorEntry struct {
	ID        string    `json:"id"`
	Vector    []float64 `json:"vector"`
	Text      string    `json:"text"`
	Metadata  map[string]string `json:"metadata,omitempty"`
}

// GraphStats holds statistics about the knowledge graph.
type GraphStats struct {
	NodeCount     int `json:"node_count"`
	EdgeCount     int `json:"edge_count"`
	DocumentCount int `json:"document_count"`
	ChunkCount    int `json:"chunk_count"`
	EntityTypes   map[string]int `json:"entity_types"`
}
