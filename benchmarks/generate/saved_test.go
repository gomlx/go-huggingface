package main

import (
	"path/filepath"
	"strings"
	"testing"

	tapi "github.com/gomlx/go-huggingface/tokenizers/api"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// fakeTokenizer implements tokenizers.Tokenizer for unit-testing buildTeacherRef.
type fakeTokenizer struct {
	addSpecial bool
	bosID      int
	eosID      int
}

func newFakeTokenizer() *fakeTokenizer {
	return &fakeTokenizer{
		addSpecial: true,
		bosID:      1,
		eosID:      2,
	}
}

func (f *fakeTokenizer) Encode(text string) []int {
	var ids []int
	if f.addSpecial {
		ids = append(ids, f.bosID)
	}
	for _, word := range strings.Fields(text) {
		ids = append(ids, 100+len(word))
	}
	if f.addSpecial {
		ids = append(ids, f.eosID)
	}
	return ids
}

func (f *fakeTokenizer) EncodeWithAnnotations(text string) tapi.AnnotatedEncoding {
	return tapi.AnnotatedEncoding{IDs: f.Encode(text)}
}

func (f *fakeTokenizer) With(options tapi.EncodeOptions) error {
	f.addSpecial = options.AddSpecialTokens
	return nil
}

func (f *fakeTokenizer) Decode(ids []int) string { return "" }
func (f *fakeTokenizer) SpecialTokenID(tok tapi.SpecialToken) (int, error) {
	if tok == tapi.TokEndOfSentence {
		return f.eosID, nil
	}
	return 0, tapi.ErrNotImplemented
}
func (f *fakeTokenizer) Normalize(s string) string { return s }
func (f *fakeTokenizer) VocabSize() int            { return 1000 }
func (f *fakeTokenizer) Config() *tapi.Config      { return nil }

func TestSaveAndLoadBenchmarkRoundTrip(t *testing.T) {
	tmpDir := t.TempDir()
	outPath := filepath.Join(tmpDir, "nested", "qwen3.5-4b-Q4_K_M")

	in := &savedBenchmark{
		CreatedAt: "2026-12-03T08:00:00Z",
		Flags: savedFlags{
			Num:           2,
			Example:       1,
			Ollama:        "qwen3.5:4b",
			OllamaHost:    "http://localhost:11434",
			OllamaVersion: "0.40.2",
			PromptTokens:  1024,
			GenTokens:     512,
			DonateStore:   true,
		},
		Summary: &savedSummary{
			ExamplesCount: 2,
			WarmExamples:  1,
			Ollama: &savedOllamaSummary{
				PromptTokens:       100,
				GenTokens:          50,
				PrefillDurationSec: 0.05,
				PrefillTokPerSec:   2000,
				DecodeDurationSec:  0.2,
				DecodeTokPerSec:    250,
				WallDurationSec:    0.26,
			},
		},
		Examples: map[int]*savedExample{
			1: {
				Category: "closed_qa",
				Ollama: &savedOllamaRun{
					Text:               "Hello world.",
					DoneReason:         "stop",
					PromptTokens:       133,
					GenTokens:          89,
					PrefillDurationSec: 0.037,
					PrefillTokPerSec:   3594.59,
					DecodeDurationSec:  0.318,
					DecodeTokPerSec:    279.87,
					WallDurationSec:    0.36,
				},
			},
			2: {
				Category: "open_qa",
				Ollama: &savedOllamaRun{
					Text:               "Second answer.",
					RawResponse:        " Second answer.\n",
					DoneReason:         "stop",
					PromptTokens:       100,
					GenTokens:          50,
					PrefillDurationSec: 0.05,
					PrefillTokPerSec:   2000,
					DecodeDurationSec:  0.2,
					DecodeTokPerSec:    250,
					WallDurationSec:    0.26,
				},
			},
		},
	}

	require.NoError(t, saveBenchmark(outPath, in))
	got, err := loadBenchmark(outPath)
	require.NoError(t, err)
	assert.Equal(t, in, got)
}

func TestValidateTeacherForced(t *testing.T) {
	saved := &savedBenchmark{
		Flags: savedFlags{
			Num:          5,
			Example:      2,
			Ollama:       "qwen3.5:4b",
			PromptTokens: 1024,
			GenTokens:    512,
		},
		Examples: map[int]*savedExample{
			2: {Ollama: &savedOllamaRun{Text: "a"}},
			3: {Ollama: &savedOllamaRun{Text: "b"}},
			4: {Ollama: &savedOllamaRun{Text: "c"}},
			6: {Ollama: &savedOllamaRun{Text: "e"}}, // gap at #5
		},
	}

	t.Run("ExactMatchCovered", func(t *testing.T) {
		warns := validateTeacherForced(saved, "ref.json", datasetDolly, 1024, 512, 2, 3)
		assert.Empty(t, warns)
	})

	t.Run("DatasetMismatch", func(t *testing.T) {
		warns := validateTeacherForced(saved, "ref.json", datasetSWEBench, 1024, 512, 2, 3)
		require.Len(t, warns, 1)
		assert.Contains(t, warns[0], `-dataset="swebench"`)
		assert.Contains(t, warns[0], `-dataset="dolly"`)
	})

	t.Run("PromptAndGenMismatch", func(t *testing.T) {
		warns := validateTeacherForced(saved, "ref.json", datasetDolly, 512, 128, 2, 3)
		require.Len(t, warns, 2)
		assert.Contains(t, warns[0], "-prompt_tokens=512")
		assert.Contains(t, warns[0], "-prompt_tokens=1024")
		assert.Contains(t, warns[1], "-gen_tokens=128")
		assert.Contains(t, warns[1], "-gen_tokens=512")
	})

	t.Run("MissingExamplesAndGaps", func(t *testing.T) {
		warns := validateTeacherForced(saved, "ref.json", datasetDolly, 1024, 512, 1, 7)
		require.Len(t, warns, 1)
		assert.Contains(t, warns[0], "3/7 requested examples")
		assert.Contains(t, warns[0], "#1, #5, #7")
	})

	t.Run("UnboundedNum", func(t *testing.T) {
		warns := validateTeacherForced(saved, "ref.json", datasetDolly, 1024, 512, 1, 0)
		require.Len(t, warns, 1)
		assert.Contains(t, warns[0], "all remaining examples")
		assert.Contains(t, warns[0], "4 examples (#2..#6)")
	})
}

func TestBuildTeacherRef(t *testing.T) {
	tok := newFakeTokenizer()
	stopTokens := map[int]bool{2: true}

	t.Run("OllamaStopDisablesSpecialTokens", func(t *testing.T) {
		ex := &savedExample{
			Ollama: &savedOllamaRun{
				Text:        "one two",
				RawResponse: "one two three",
				DoneReason:  "stop",
			},
		}
		ref := buildTeacherRef(tok, stopTokens, ex, "", "Qwen/Qwen3.5-4B", 10)
		require.NotNil(t, ref)
		assert.Equal(t, "Ollama", ref.source)
		// Should use RawResponse and NOT add BOS/EOS (1, 2).
		assert.Equal(t, []int{103, 103, 105}, ref.tokenIDs)
		assert.True(t, ref.expectStop)
		// Tokenizer AddSpecialTokens should be restored to true.
		assert.True(t, tok.addSpecial)
	})

	t.Run("OllamaTruncatedAtMaxGenTokens", func(t *testing.T) {
		ex := &savedExample{
			Ollama: &savedOllamaRun{
				Text:       "one two three four",
				DoneReason: "stop",
			},
		}
		ref := buildTeacherRef(tok, stopTokens, ex, "", "Qwen/Qwen3.5-4B", 2)
		require.NotNil(t, ref)
		assert.Equal(t, []int{103, 103}, ref.tokenIDs)
		assert.False(t, ref.expectStop)
	})

	t.Run("OllamaLengthDoneReason", func(t *testing.T) {
		ex := &savedExample{
			Ollama: &savedOllamaRun{
				Text:       "one two",
				DoneReason: "length",
			},
		}
		ref := buildTeacherRef(tok, stopTokens, ex, "", "Qwen/Qwen3.5-4B", 10)
		require.NotNil(t, ref)
		assert.Equal(t, []int{103, 103}, ref.tokenIDs)
		assert.False(t, ref.expectStop)
	})

	t.Run("GoMLXSameModelReusesTokenIDs", func(t *testing.T) {
		ex := &savedExample{
			GoMLX: &savedGoMLXRun{
				Text:       "ignored",
				TokenIDs:   []int{42, 43, 2},
				DoneReason: "stop",
			},
		}
		ref := buildTeacherRef(tok, stopTokens, ex, "my/model", "my/model", 10)
		require.NotNil(t, ref)
		assert.Equal(t, "GoMLX", ref.source)
		assert.Equal(t, []int{42, 43}, ref.tokenIDs)
		assert.True(t, ref.expectStop)
	})

	t.Run("GoMLXDifferentModelReencodes", func(t *testing.T) {
		ex := &savedExample{
			GoMLX: &savedGoMLXRun{
				Text:       "hello world",
				TokenIDs:   []int{999, 998, 2},
				DoneReason: "stop",
			},
		}
		ref := buildTeacherRef(tok, stopTokens, ex, "other/model", "my/model", 10)
		require.NotNil(t, ref)
		assert.Equal(t, []int{105, 105}, ref.tokenIDs)
		assert.True(t, ref.expectStop)
	})

	t.Run("ORTSameModelReusesTokenIDs", func(t *testing.T) {
		ex := &savedExample{
			ORT: &savedORTRun{
				Text:       "ignored",
				TokenIDs:   []int{71, 72, 2},
				DoneReason: "stop",
			},
		}
		ref := buildTeacherRef(tok, stopTokens, ex, "KnightsAnalytics/qwen3-4B-int4", "KnightsAnalytics/qwen3-4B-int4", 10)
		require.NotNil(t, ref)
		assert.Equal(t, "ORT", ref.source)
		assert.Equal(t, []int{71, 72}, ref.tokenIDs)
		assert.True(t, ref.expectStop)
	})

	t.Run("NilOrEmptyExample", func(t *testing.T) {
		assert.Nil(t, buildTeacherRef(tok, stopTokens, nil, "", "my/model", 10))
		assert.Nil(t, buildTeacherRef(tok, stopTokens, &savedExample{}, "", "my/model", 10))
	})
}
