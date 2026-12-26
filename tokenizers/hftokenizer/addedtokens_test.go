package hftokenizer

import (
	"slices"
	"testing"

	"github.com/gomlx/go-huggingface/tokenizers/api"
)

// The expected ids and spans in these tests are those of HuggingFace tokenizers 0.22.1.

func TestAddedTokens_Flags(t *testing.T) {
	tok, err := NewFromContent(nil, []byte(`{
		"added_tokens": [
			{"id": 5, "content": "<mask>", "lstrip": true, "special": true},
			{"id": 6, "content": "<|user|>", "rstrip": true, "special": true},
			{"id": 7, "content": "ent", "single_word": true},
			{"id": 8, "content": "Paris", "normalized": true}
		],
		"normalizer": {"type": "Lowercase"},
		"pre_tokenizer": {"type": "Split", "pattern": {"String": " "}, "behavior": "Isolated", "invert": false},
		"model": {"type": "WordPiece", "unk_token": "[UNK]", "vocab": {"[UNK]": 0, "a": 1, "is": 2, "tent": 3, " ": 4}}
	}`))
	if err != nil {
		t.Fatal(err)
	}
	if err := tok.With(api.EncodeOptions{IncludeSpans: true}); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name, text string
		ids        []int
		spans      []api.TokenSpan
	}{
		{"lstrip", "a  <mask> is", []int{1, 5, 4, 2}, []api.TokenSpan{{Start: 0, End: 1}, {Start: 1, End: 9}, {Start: 9, End: 10}, {Start: 10, End: 12}}},
		{"rstrip", "<|user|> \n a", []int{6, 1}, []api.TokenSpan{{Start: 0, End: 11}, {Start: 11, End: 12}}},
		{"rstrip before lstrip", "<|user|>  <mask>", []int{6, 5}, []api.TokenSpan{{Start: 0, End: 10}, {Start: 10, End: 16}}},
		{"single_word", "tent ent a", []int{3, 4, 7, 4, 1}, []api.TokenSpan{{Start: 0, End: 4}, {Start: 4, End: 5}, {Start: 5, End: 8}, {Start: 8, End: 9}, {Start: 9, End: 10}}},
		{"single_word next to a symbol", "ent<mask>", []int{7, 5}, []api.TokenSpan{{Start: 0, End: 3}, {Start: 3, End: 9}}},
		{"normalized", "a PARIS is", []int{1, 4, 8, 4, 2}, []api.TokenSpan{{Start: 0, End: 1}, {Start: 1, End: 2}, {Start: 2, End: 7}, {Start: 7, End: 8}, {Start: 8, End: 10}}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got := tok.EncodeWithAnnotations(tc.text)
			if !slices.Equal(got.IDs, tc.ids) {
				t.Errorf("got ids %v, want %v", got.IDs, tc.ids)
			}
			if !slices.Equal(got.Spans, tc.spans) {
				t.Errorf("got spans %v, want %v", got.Spans, tc.spans)
			}
		})
	}
}

// TestAddedTokens_RobertaMask checks that there is no "Ġ" token before "<mask>", and that
// trim_offsets excludes the space that "<mask>" takes from its span.
func TestAddedTokens_RobertaMask(t *testing.T) {
	tok, err := NewFromContent(nil, []byte(`{
		"added_tokens": [{"id": 1, "content": "<mask>", "lstrip": true, "special": true}],
		"pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true},
		"post_processor": {"type": "RobertaProcessing", "sep": ["</s>", 6], "cls": ["<s>", 5], "trim_offsets": true, "add_prefix_space": false},
		"model": {"type": "WordPiece", "unk_token": "[UNK]", "vocab": {"[UNK]": 0, "a": 2, "Ġ": 3, "is": 4}}
	}`))
	if err != nil {
		t.Fatal(err)
	}
	if err := tok.With(api.EncodeOptions{IncludeSpans: true}); err != nil {
		t.Fatal(err)
	}
	got := tok.EncodeWithAnnotations("a <mask>is")
	if want := []int{2, 1, 4}; !slices.Equal(got.IDs, want) {
		t.Errorf("got ids %v, want %v", got.IDs, want)
	}
	if want := []api.TokenSpan{{Start: 0, End: 1}, {Start: 2, End: 8}, {Start: 8, End: 10}}; !slices.Equal(got.Spans, want) {
		t.Errorf("got spans %v, want %v", got.Spans, want)
	}
}

// TestAddedTokens_NoPostSplitBypass verifies that an added token rejected during added-token
// extraction (due to normalized: false or single_word: true) is not re-matched after
// normalization or pre-tokenization.
func TestAddedTokens_NoPostSplitBypass(t *testing.T) {
	t.Run("normalized false not matched after lowercasing", func(t *testing.T) {
		tok, err := NewFromContent(nil, []byte(`{
			"added_tokens": [{"id": 8, "content": "paris", "normalized": false}],
			"normalizer": {"type": "Lowercase"},
			"pre_tokenizer": {"type": "WhitespaceSplit"},
			"model": {"type": "WordPiece", "unk_token": "[UNK]", "vocab": {"[UNK]": 0, "p": 1, "##aris": 2}}
		}`))
		if err != nil {
			t.Fatal(err)
		}
		if got, want := tok.Encode("paris"), []int{8}; !slices.Equal(got, want) {
			t.Errorf("Encode(\"paris\") = %v, want %v", got, want)
		}
		if got, want := tok.Encode("PARIS"), []int{1, 2}; !slices.Equal(got, want) {
			t.Errorf("Encode(\"PARIS\") = %v, want %v", got, want)
		}
	})

	t.Run("single_word not matched after pre-tokenizer split", func(t *testing.T) {
		tok, err := NewFromContent(nil, []byte(`{
			"added_tokens": [{"id": 7, "content": "ent", "single_word": true}],
			"pre_tokenizer": {"type": "Digits", "individual_digits": false},
			"model": {"type": "WordPiece", "unk_token": "[UNK]", "vocab": {"[UNK]": 0, "1": 1, "e": 2, "##nt": 3}}
		}`))
		if err != nil {
			t.Fatal(err)
		}
		if got, want := tok.Encode("1ent"), []int{1, 2, 3}; !slices.Equal(got, want) {
			t.Errorf("Encode(\"1ent\") = %v, want %v", got, want)
		}
		if got, want := tok.Encode("ent"), []int{7}; !slices.Equal(got, want) {
			t.Errorf("Encode(\"ent\") = %v, want %v", got, want)
		}
	})
}

// TestAddedTokens_StripAccentsMultiByte verifies that multi-byte UTF-8 input with StripAccents
// and empty normalized added-token patterns do not panic and produce valid spans.
func TestAddedTokens_StripAccentsMultiByte(t *testing.T) {
	tok, err := NewFromContent(nil, []byte(`{
		"added_tokens": [{"id": 5, "content": "\u0301", "normalized": true}],
		"normalizer": {"type": "StripAccents"},
		"pre_tokenizer": {"type": "WhitespaceSplit"},
		"model": {"type": "WordPiece", "unk_token": "[UNK]", "vocab": {"[UNK]": 0, "λ": 1, "e": 2}}
	}`))
	if err != nil {
		t.Fatal(err)
	}
	if err := tok.With(api.EncodeOptions{IncludeSpans: true}); err != nil {
		t.Fatal(err)
	}
	got := tok.EncodeWithAnnotations("é λ")
	if want := []int{2, 1}; !slices.Equal(got.IDs, want) {
		t.Errorf("got ids %v, want %v", got.IDs, want)
	}
	if len(got.Spans) != 2 {
		t.Fatalf("got %d spans %v, want 2", len(got.Spans), got.Spans)
	}
}
