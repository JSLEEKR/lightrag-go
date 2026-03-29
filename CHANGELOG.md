# Changelog

All notable changes to this project will be documented in this file.

## [1.0.0] - 2026-03-29

### Added
- Document chunking with token-based splitting and configurable overlap
- LLM-based entity and relation extraction with structured output parsing
- In-memory knowledge graph with entity merging and fuzzy matching (Levenshtein distance)
- Vector index with cosine similarity search (in-memory, no external DB)
- Dual-mode retrieval: local (entity vector search + 1-hop neighbors) and global (relation keyword search)
- Hybrid and naive query modes
- Parallel extraction using goroutines with configurable concurrency
- Batch embedding for merge phase (fixes LightRAG's #1 performance issue)
- Hallucination detection: validates extracted entities against source text
- LLM provider interface with OpenAI and Anthropic implementations
- Mock LLM provider with deterministic embeddings for testing
- CLI commands: index, query, graph-stats, export
- Graph persistence (JSON serialization)
- 141 tests across all packages
