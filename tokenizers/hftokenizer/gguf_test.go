package hftokenizer

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/gomlx/go-huggingface/tokenizers/api"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestNewFromGGUF_Bert(t *testing.T) {
	params := GGUFTokenizerParams{
		Model: "bert",
		Tokens: []string{
			"[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]",
			"hello", "world", "embed", "##ding", "##s", ",", ".", "!",
		},
		TokenTypes: []int32{
			3, 3, 3, 3, 3,
			1, 1, 1, 1, 1, 1, 1, 1,
		},
		BosTokenID:     2,
		EosTokenID:     3,
		UnknownTokenID: 1,
		SepTokenID:     3,
		PadTokenID:     0,
		ClsTokenID:     2,
		MaskTokenID:    4,
	}

	tok, err := NewFromGGUF(nil, params)
	require.NoError(t, err)
	assert.Equal(t, 13, tok.VocabSize())

	ids := tok.Encode("Hello, embeddings!")
	// [CLS]=2, "hello"=5, ","=10, "embed"=7, "##ding"=8, "##s"=9, "!"=12, [SEP]=3
	assert.Equal(t, []int{2, 5, 10, 7, 8, 9, 12, 3}, ids)

	clsID, err := tok.SpecialTokenID(api.TokClassification)
	require.NoError(t, err)
	assert.Equal(t, 2, clsID)

	padID, err := tok.SpecialTokenID(api.TokPad)
	require.NoError(t, err)
	assert.Equal(t, 0, padID)

	unkID, err := tok.SpecialTokenID(api.TokUnknown)
	require.NoError(t, err)
	assert.Equal(t, 1, unkID)
}

func TestNewFromGGUF_BertPhantomSpace(t *testing.T) {
	// llama.cpp convert_hf_to_gguf.py exports BERT WordPiece vocabularies with "\u2581" on
	// word-initial normal tokens and omits "##" on continuation subwords.
	params := GGUFTokenizerParams{
		Model: "bert",
		Tokens: []string{
			"[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]",
			"\u2581what", "\u2581is", "\u2581embed", "ding", "s", "\u2581?",
		},
		TokenTypes: []int32{
			3, 2, 3, 3, 3,
			1, 1, 1, 1, 1, 1,
		},
		BosTokenID:     2,
		EosTokenID:     3,
		UnknownTokenID: 1,
		SepTokenID:     3,
		PadTokenID:     0,
		ClsTokenID:     2,
		MaskTokenID:    4,
	}

	tok, err := NewFromGGUF(nil, params)
	require.NoError(t, err)
	ids := tok.Encode("What is embeddings?")
	assert.Equal(t, []int{2, 5, 6, 7, 8, 9, 10, 3}, ids)
	assert.Equal(t, "what is embeddings ?", tok.Decode([]int{5, 6, 7, 8, 9, 10}))
}

func TestNewFromGGUF_MatchesMiniLMTokenizerJSON(t *testing.T) {
	home, err := os.UserHomeDir()
	if err != nil {
		t.Skip("no home dir")
	}
	matches, _ := filepath.Glob(filepath.Join(
		home,
		".cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots/*/tokenizer.json",
	))
	if len(matches) == 0 {
		t.Skip("cached sentence-transformers/all-MiniLM-L6-v2 tokenizer.json not present")
	}

	refTok, err := NewFromFile(nil, matches[0])
	require.NoError(t, err)

	// Reconstruct GGUF params from the reference vocabulary in ID order.
	vocab := refTok.GetVocab()
	tokens := make([]string, len(vocab))
	tokenTypes := make([]int32, len(vocab))
	for tokStr, id := range vocab {
		tokens[id] = tokStr
		tokenTypes[id] = 1
	}
	for _, specialID := range []int{0, 100, 101, 102, 103} {
		tokenTypes[specialID] = 3
	}

	ggufTok, err := NewFromGGUF(nil, GGUFTokenizerParams{
		Model:          "bert",
		Tokens:         tokens,
		TokenTypes:     tokenTypes,
		BosTokenID:     101,
		EosTokenID:     102,
		UnknownTokenID: 100,
		SepTokenID:     102,
		PadTokenID:     0,
		ClsTokenID:     101,
		MaskTokenID:    103,
	})
	require.NoError(t, err)
	assert.Equal(t, refTok.VocabSize(), ggufTok.VocabSize())

	sentences := []string{
		"That is a happy person",
		"Today is a sunny day!",
		" Café résumé — 2026 quantization (Q4_K_M & Q5_0) test.",
		"中文测试 mixed with English subwords: transformerization!",
	}
	for _, s := range sentences {
		assert.Equal(t, refTok.Encode(s), ggufTok.Encode(s), "mismatch on %q", s)
	}
}

func TestNewFromGGUF_Qwen35PreTokenizer(t *testing.T) {
	// Qwen3.5 / Qwen2 pre-tokenizers split digits individually (\p{N}) and isolate trailing whitespace.
	params := GGUFTokenizerParams{
		Model: "gpt2",
		Pre:   "qwen35",
		Tokens: []string{
			"0", "1", "2", "3", "9",
			"a", "b", "ab", "Ġ", "Ġa", "Ġab",
			"<|im_start|>", "<|im_end|>",
		},
		TokenTypes: []int32{
			1, 1, 1, 1, 1,
			1, 1, 1, 1, 1, 1,
			3, 3,
		},
		Merges: []string{
			"a b",
			"Ġ a",
			"Ġa b",
		},
		BosTokenID:     -1,
		EosTokenID:     12,
		UnknownTokenID: -1,
		SepTokenID:     -1,
		PadTokenID:     -1,
		ClsTokenID:     -1,
		MaskTokenID:    -1,
	}

	tok, err := NewFromGGUF(nil, params)
	require.NoError(t, err)

	// Digits must be tokenized individually ("123" -> "1", "2", "3"), and words merged (" ab" -> "Ġab").
	ids := tok.Encode("<|im_start|>ab 123<|im_end|>")
	assert.Equal(t, []int{11, 7, 8, 1, 2, 3, 12}, ids)
	assert.Equal(t, "<|im_start|>ab 123<|im_end|>", tok.Decode(ids))
}

func TestNewFromGGUF_Inkling2PreTokenizer(t *testing.T) {
	// Muse Glimmer (inkling2) groups digits in chunks of up to 3 (\p{N}{1,3}) and supports BOS insertion.
	addBos := true
	params := GGUFTokenizerParams{
		Model: "gpt2",
		Pre:   "inkling2",
		Tokens: []string{
			"1", "2", "3", "4", "12", "123",
			"a", "b", "ab", "Ġ", "Ġa", "Ġab",
			"<|begin_of_text|>", "<|eot|>",
		},
		TokenTypes: []int32{
			1, 1, 1, 1, 1, 1,
			1, 1, 1, 1, 1, 1,
			3, 3,
		},
		Merges: []string{
			"1 2",
			"12 3",
			"a b",
			"Ġ a",
			"Ġa b",
		},
		BosTokenID:     12,
		EosTokenID:     13,
		AddBosToken:    &addBos,
		UnknownTokenID: -1,
		SepTokenID:     -1,
		PadTokenID:     -1,
		ClsTokenID:     -1,
		MaskTokenID:    -1,
	}

	tok, err := NewFromGGUF(nil, params)
	require.NoError(t, err)

	// "1234" splits as "123" (5) + "4" (3); BOS (12) is prepended.
	ids := tok.Encode("ab 1234<|eot|>")
	assert.Equal(t, []int{12, 8, 9, 5, 3, 13}, ids)
}

func TestNewFromGGUF_PixtralPreTokenizer(t *testing.T) {
	// Dory2.0 (pixtral) splits digits individually (\p{N}) and separates leading punctuation/spaces.
	addBos := false
	params := GGUFTokenizerParams{
		Model: "gpt2",
		Pre:   "pixtral",
		Tokens: []string{
			"0", "1", "2", "3",
			"a", "b", "ab", "Ġ", "Ġa", "Ġab",
			"<|im_start|>", "<|im_end|>",
		},
		TokenTypes: []int32{
			1, 1, 1, 1,
			1, 1, 1, 1, 1, 1,
			3, 3,
		},
		Merges: []string{
			"a b",
			"Ġ a",
			"Ġa b",
		},
		BosTokenID:     -1,
		EosTokenID:     11,
		AddBosToken:    &addBos,
		UnknownTokenID: -1,
		SepTokenID:     -1,
		PadTokenID:     11,
		ClsTokenID:     -1,
		MaskTokenID:    -1,
	}

	tok, err := NewFromGGUF(nil, params)
	require.NoError(t, err)

	ids := tok.Encode("<|im_start|>ab 123<|im_end|>")
	assert.Equal(t, []int{10, 6, 7, 1, 2, 3, 11}, ids)
	assert.Equal(t, "<|im_start|>ab 123<|im_end|>", tok.Decode(ids))
}
