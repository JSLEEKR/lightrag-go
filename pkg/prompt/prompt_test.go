package prompt

import (
	"fmt"
	"strings"
	"testing"
)

func TestEntityExtractionSystemNotEmpty(t *testing.T) {
	if EntityExtractionSystem == "" {
		t.Error("EntityExtractionSystem should not be empty")
	}
	if !strings.Contains(EntityExtractionSystem, "<|#|>") {
		t.Error("should contain delimiter")
	}
	if !strings.Contains(EntityExtractionSystem, "<|COMPLETE|>") {
		t.Error("should contain completion token")
	}
}

func TestEntityExtractionUserFormat(t *testing.T) {
	result := fmt.Sprintf(EntityExtractionUser, "test content")
	if !strings.Contains(result, "test content") {
		t.Error("should contain the chunk content")
	}
}

func TestContinueExtractionPromptNotEmpty(t *testing.T) {
	if ContinueExtractionPrompt == "" {
		t.Error("ContinueExtractionPrompt should not be empty")
	}
}

func TestKeywordExtractionSystemNotEmpty(t *testing.T) {
	if KeywordExtractionSystem == "" {
		t.Error("KeywordExtractionSystem should not be empty")
	}
	if !strings.Contains(KeywordExtractionSystem, "high_level_keywords") {
		t.Error("should mention high_level_keywords")
	}
}

func TestKeywordExtractionUserFormat(t *testing.T) {
	result := fmt.Sprintf(KeywordExtractionUser, "Who created Go?")
	if !strings.Contains(result, "Who created Go?") {
		t.Error("should contain the query")
	}
}

func TestAnswerGenerationSystemNotEmpty(t *testing.T) {
	if AnswerGenerationSystem == "" {
		t.Error("AnswerGenerationSystem should not be empty")
	}
}

func TestAnswerGenerationUserFormat(t *testing.T) {
	result := fmt.Sprintf(AnswerGenerationUser, "context here", "question here")
	if !strings.Contains(result, "context here") || !strings.Contains(result, "question here") {
		t.Error("should contain both context and question")
	}
}

func TestDescriptionMergeSystemNotEmpty(t *testing.T) {
	if DescriptionMergeSystem == "" {
		t.Error("DescriptionMergeSystem should not be empty")
	}
}

func TestDescriptionMergeUserFormat(t *testing.T) {
	result := fmt.Sprintf(DescriptionMergeUser, "Go", "desc1\ndesc2")
	if !strings.Contains(result, "Go") || !strings.Contains(result, "desc1") {
		t.Error("should contain entity name and descriptions")
	}
}

func TestAllPromptsHaveContent(t *testing.T) {
	prompts := map[string]string{
		"EntityExtractionSystem":   EntityExtractionSystem,
		"EntityExtractionUser":     EntityExtractionUser,
		"ContinueExtractionPrompt": ContinueExtractionPrompt,
		"KeywordExtractionSystem":  KeywordExtractionSystem,
		"KeywordExtractionUser":    KeywordExtractionUser,
		"AnswerGenerationSystem":   AnswerGenerationSystem,
		"AnswerGenerationUser":     AnswerGenerationUser,
		"DescriptionMergeSystem":   DescriptionMergeSystem,
		"DescriptionMergeUser":     DescriptionMergeUser,
	}

	for name, p := range prompts {
		if strings.TrimSpace(p) == "" {
			t.Errorf("%s is empty", name)
		}
	}
}

func TestEntityExtractionSystemContainsEntityTypes(t *testing.T) {
	expectedTypes := []string{"PERSON", "ORGANIZATION", "CONCEPT", "TECHNOLOGY", "LOCATION"}
	for _, et := range expectedTypes {
		if !strings.Contains(EntityExtractionSystem, et) {
			t.Errorf("EntityExtractionSystem should mention type %q", et)
		}
	}
}
