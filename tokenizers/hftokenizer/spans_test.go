package hftokenizer

import (
	"encoding/json"
	"fmt"
	"slices"
	"testing"

	"github.com/gomlx/go-huggingface/tokenizers/api"
)

// TestSpans_HuggingFaceParity compares spans of texts whose length in bytes changes in the normalizer.
// The expected spans are those of HuggingFace tokenizers 0.22.1, converted from characters to bytes.
func TestSpans_HuggingFaceParity(t *testing.T) {
	const (
		bertNormalizer   = `{"type": "BertNormalizer", "clean_text": true, "handle_chinese_chars": true, "lowercase": true}`
		albertNormalizer = `{"type": "Sequence", "normalizers": [{"type": "NFKD"}, {"type": "StripAccents"}, {"type": "Lowercase"}]}`
		spacesNormalizer = `{"type": "Replace", "pattern": {"Regex": " {2,}"}, "content": "_"}`
		bert             = `{"type": "BertPreTokenizer"}`
		whitespace       = `{"type": "WhitespaceSplit"}`
		isolateSpaces    = `{"type": "Split", "pattern": {"String": "_"}, "behavior": "Isolated", "invert": false}`
	)
	for _, tc := range []struct {
		name, normalizer, preTokenizer string
		vocab                          []string // Without "[UNK]", which has id 0.
		text                           string
		ids                            []int
		spans                          []api.TokenSpan
	}{
		{
			"BERT", bertNormalizer, bert, []string{"cafe", "in", "zu", "##rich", "’"},
			"Café in Zürich’", []int{1, 2, 3, 4, 5},
			[]api.TokenSpan{{Start: 0, End: 5}, {Start: 6, End: 8}, {Start: 9, End: 12}, {Start: 12, End: 16}, {Start: 16, End: 19}},
		},
		{
			"BERT/unknown", bertNormalizer, bert, []string{"東"},
			"東 É", []int{1, 0},
			[]api.TokenSpan{{Start: 0, End: 3}, {Start: 4, End: 6}},
		},
		{
			"ALBERT", albertNormalizer, whitespace, []string{"zurich", "cafe", "न"},
			"Zürich Café ना", []int{1, 2, 3},
			[]api.TokenSpan{{Start: 0, End: 7}, {Start: 8, End: 13}, {Start: 14, End: 17}},
		},
		{
			"NFC", `{"type": "NFC"}`, whitespace, []string{"zu", "é"},
			"e\u0301 zu", []int{2, 1},
			[]api.TokenSpan{{Start: 0, End: 1}, {Start: 4, End: 6}},
		},
		{
			"NFD", `{"type": "NFD"}`, whitespace, []string{"zu", "e\u0301"},
			"é zu", []int{2, 1},
			[]api.TokenSpan{{Start: 0, End: 2}, {Start: 3, End: 5}},
		},
		{
			"NFKC", `{"type": "NFKC"}`, whitespace, []string{"zu", "VIII", "fi"},
			"Ⅷ ﬁ zu", []int{2, 3, 1},
			[]api.TokenSpan{{Start: 0, End: 3}, {Start: 4, End: 7}, {Start: 8, End: 10}},
		},
		{
			"NFKD", `{"type": "NFKD"}`, whitespace, []string{"x", "e\u0301", "fi"},
			"ﬁ é x", []int{3, 2, 1},
			[]api.TokenSpan{{Start: 0, End: 3}, {Start: 4, End: 6}, {Start: 7, End: 8}},
		},
		{
			"Replace", spacesNormalizer, isolateSpaces, []string{"a", "b", "_"},
			"a   b", []int{1, 3, 2},
			[]api.TokenSpan{{Start: 0, End: 1}, {Start: 3, End: 4}, {Start: 4, End: 5}},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			vocab := map[string]int{"[UNK]": 0}
			for i, token := range tc.vocab {
				vocab[token] = i + 1
			}
			vocabJSON, err := json.Marshal(vocab)
			if err != nil {
				t.Fatal(err)
			}
			tok, err := NewFromContent(nil, fmt.Appendf(nil,
				`{"normalizer": %s, "pre_tokenizer": %s, "model": {"type": "WordPiece", "unk_token": "[UNK]", "vocab": %s}}`,
				tc.normalizer, tc.preTokenizer, vocabJSON))
			if err != nil {
				t.Fatal(err)
			}
			if err := tok.With(api.EncodeOptions{IncludeSpans: true}); err != nil {
				t.Fatal(err)
			}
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
