// Package prompt provides LLM prompt templates for entity extraction,
// keyword extraction, and answer generation.
package prompt

// EntityExtractionSystem is the system prompt for entity/relation extraction.
const EntityExtractionSystem = `You are an expert at extracting entities and relationships from text.
Given a text chunk, extract all meaningful entities (people, organizations, concepts, technologies, locations, events) and their relationships.

Use this EXACT format for each entity:
("entity"<|#|>ENTITY_NAME<|#|>ENTITY_TYPE<|#|>ENTITY_DESCRIPTION)

Use this EXACT format for each relationship:
("relationship"<|#|>SOURCE_ENTITY<|#|>TARGET_ENTITY<|#|>RELATIONSHIP_DESCRIPTION<|#|>KEYWORDS<|#|>WEIGHT)

Rules:
- Entity names should be in Title Case
- Entity types: PERSON, ORGANIZATION, CONCEPT, TECHNOLOGY, LOCATION, EVENT, OTHER
- Descriptions should be in third person
- Source and Target in relationships must be different entities
- Weight is a float between 0.0 and 1.0 indicating relationship strength
- Extract ALL entities and relationships you can find
- End your response with <|COMPLETE|>`

// EntityExtractionUser is the user prompt template for extraction.
// Use fmt.Sprintf(EntityExtractionUser, chunkContent)
const EntityExtractionUser = `Extract all entities and relationships from the following text:

---TEXT START---
%s
---TEXT END---

Extract entities and relationships using the specified format. Be thorough.`

// ContinueExtractionPrompt asks the LLM to extract any missed entities.
const ContinueExtractionPrompt = `MANY entities and relationships were missed in the previous extraction.
Review the original text again and add ANY entities or relationships that were NOT captured.
Use the same exact format. If nothing was missed, respond with <|COMPLETE|> only.`

// KeywordExtractionSystem is the system prompt for query keyword extraction.
const KeywordExtractionSystem = `You are an expert at analyzing queries and extracting search keywords.
Given a query, extract two types of keywords:

1. high_level_keywords: Broad conceptual themes and topics (for global/thematic search)
2. low_level_keywords: Specific entities, names, and terms (for local/entity search)

Respond ONLY with valid JSON in this format:
{"high_level_keywords": ["theme1", "theme2"], "low_level_keywords": ["entity1", "entity2"]}`

// KeywordExtractionUser is the user prompt for keyword extraction.
// Use fmt.Sprintf(KeywordExtractionUser, query)
const KeywordExtractionUser = `Extract high-level and low-level keywords from this query:

%s`

// AnswerGenerationSystem is the system prompt for generating answers.
const AnswerGenerationSystem = `You are a helpful assistant that answers questions based on the provided context from a knowledge graph.
Use the entity descriptions, relationship information, and source text to construct accurate, well-supported answers.
If the context does not contain enough information to answer the question, say so clearly.
Do not fabricate information beyond what is provided in the context.`

// AnswerGenerationUser is the user prompt for answer generation.
// Use fmt.Sprintf(AnswerGenerationUser, context, query)
const AnswerGenerationUser = `Based on the following knowledge graph context, answer the question.

---CONTEXT START---
%s
---CONTEXT END---

Question: %s

Provide a comprehensive answer based on the context above.`

// DescriptionMergeSystem is the system prompt for merging entity descriptions.
const DescriptionMergeSystem = `You are an expert at consolidating information.
Given multiple description fragments about the same entity or relationship, merge them into a single comprehensive description.
Preserve all unique facts. Remove redundancy. Use third person.
Respond with ONLY the merged description, nothing else.`

// DescriptionMergeUser is the user prompt for description merging.
// Use fmt.Sprintf(DescriptionMergeUser, entityName, descriptions)
const DescriptionMergeUser = `Merge these description fragments for "%s" into one comprehensive description:

%s`
