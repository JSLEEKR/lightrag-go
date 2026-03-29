// Package chunk implements token-aware document chunking with overlap.
package chunk

import (
	"crypto/sha256"
	"fmt"
	"strings"
	"unicode"

	"github.com/JSLEEKR/lightrag-go/pkg/types"
)

// Config controls chunking behavior.
type Config struct {
	// ChunkSize is the target number of tokens per chunk.
	ChunkSize int
	// Overlap is the number of overlapping tokens between chunks.
	Overlap int
	// MinChunkSize is the minimum tokens for a valid chunk.
	MinChunkSize int
}

// DefaultConfig returns a default chunking configuration.
func DefaultConfig() Config {
	return Config{
		ChunkSize:    1200,
		Overlap:      100,
		MinChunkSize: 50,
	}
}

// Chunker splits documents into token-bounded chunks.
type Chunker struct {
	config Config
}

// New creates a new Chunker with the given configuration.
func New(cfg Config) *Chunker {
	if cfg.ChunkSize <= 0 {
		cfg.ChunkSize = 1200
	}
	if cfg.Overlap < 0 {
		cfg.Overlap = 0
	}
	if cfg.Overlap >= cfg.ChunkSize {
		cfg.Overlap = cfg.ChunkSize / 4
	}
	if cfg.MinChunkSize <= 0 {
		cfg.MinChunkSize = 50
	}
	return &Chunker{config: cfg}
}

// ChunkDocument splits a document into chunks.
func (c *Chunker) ChunkDocument(doc types.Document) []types.Chunk {
	words := tokenize(doc.Content)
	if len(words) == 0 {
		return nil
	}

	step := c.config.ChunkSize - c.config.Overlap
	if step <= 0 {
		step = 1
	}

	var chunks []types.Chunk
	idx := 0

	for start := 0; start < len(words); start += step {
		end := start + c.config.ChunkSize
		if end > len(words) {
			end = len(words)
		}

		segment := words[start:end]
		if len(segment) < c.config.MinChunkSize && idx > 0 {
			// Too small, merge with previous or skip
			break
		}

		content := strings.Join(segment, " ")
		startChar := charPosition(doc.Content, words, start)
		endChar := charPosition(doc.Content, words, end-1) + len(words[end-1])

		chunkID := fmt.Sprintf("%x", sha256.Sum256([]byte(fmt.Sprintf("%s:%d", doc.ID, idx))))[:16]

		chunks = append(chunks, types.Chunk{
			ID:         chunkID,
			DocumentID: doc.ID,
			Content:    content,
			Index:      idx,
			StartChar:  startChar,
			EndChar:    endChar,
		})
		idx++

		if end >= len(words) {
			break
		}
	}

	return chunks
}

// tokenize splits text into word-level tokens (approximation of BPE tokens).
func tokenize(text string) []string {
	var tokens []string
	var current strings.Builder

	for _, r := range text {
		if unicode.IsSpace(r) {
			if current.Len() > 0 {
				tokens = append(tokens, current.String())
				current.Reset()
			}
		} else {
			current.WriteRune(r)
		}
	}
	if current.Len() > 0 {
		tokens = append(tokens, current.String())
	}
	return tokens
}

// charPosition finds the character offset of a word in the original text.
func charPosition(text string, words []string, wordIdx int) int {
	if wordIdx >= len(words) {
		return len(text)
	}

	pos := 0
	wordCount := 0
	inWord := false

	for i, r := range text {
		if unicode.IsSpace(r) {
			if inWord {
				inWord = false
			}
		} else {
			if !inWord {
				if wordCount == wordIdx {
					return i
				}
				wordCount++
				inWord = true
			}
		}
		pos = i
	}
	_ = pos
	return len(text)
}

// EstimateTokens returns an approximate token count for text.
// Uses a simple word-count heuristic (roughly 1 word = 1.3 tokens).
func EstimateTokens(text string) int {
	words := len(tokenize(text))
	return int(float64(words) * 1.3)
}
