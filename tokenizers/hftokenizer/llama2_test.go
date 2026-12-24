package hftokenizer

import (
	"encoding/json"
	"fmt"
	"slices"
	"strings"
	"testing"

	"github.com/gomlx/go-huggingface/tokenizers/api"
)

// llama2TestTokenizer returns a small tokenizer with the structure of the tokenizer.json of Llama 2, TinyLlama or Phi-3:
// no pre-tokenizer, spaces replaced by "\u2581" in the normalizer, and unknown characters encoded as bytes.
func llama2TestTokenizer(t *testing.T, byteFallback, fuseUnk bool) *Tokenizer {
	t.Helper()
	vocab := []string{"<unk>", "<s>", "</s>"}
	for b := range 256 {
		vocab = append(vocab, fmt.Sprintf("<0x%02X>", b))
	}
	vocab = append(vocab, "▁", "d", "e", "f", "o", "(", ")", ":", "i", "n", "t",
		"▁d", "▁de", "▁def", "▁f", "oo", "▁foo", "in", "int", "▁▁", "▁▁▁")
	ids := make(map[string]int, len(vocab))
	for id, token := range vocab {
		ids[token] = id
	}
	vocabJSON, err := json.Marshal(ids)
	if err != nil {
		t.Fatal(err)
	}
	tok, err := NewFromContent(nil, fmt.Appendf(nil, `{
		"added_tokens": [
			{"id": 0, "content": "<unk>", "special": true},
			{"id": 2, "content": "</s>", "special": true}
		],
		"normalizer": {"type": "Sequence", "normalizers": [
			{"type": "Prepend", "prepend": "▁"},
			{"type": "Replace", "pattern": {"String": " "}, "content": "▁"}
		]},
		"pre_tokenizer": null,
		"decoder": {"type": "Sequence", "decoders": [
			{"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
			{"type": "ByteFallback"},
			{"type": "Fuse"},
			{"type": "Strip", "content": " ", "start": 1, "stop": 0}
		]},
		"model": {
			"type": "BPE", "unk_token": "<unk>", "fuse_unk": %t, "byte_fallback": %t, "vocab": %s,
			"merges": ["▁ ▁", "▁ d", "▁ f", "▁d e", "▁de f", "o o", "▁f oo", "i n", "in t", "▁▁ ▁"]
		}
	}`, fuseUnk, byteFallback, vocabJSON))
	if err != nil {
		t.Fatal(err)
	}
	return tok
}

// The ids and texts in these tests are those of HuggingFace tokenizers 0.22.1 for the same tokenizer.json.

func TestLlama2_EncodeDecode(t *testing.T) {
	tok := llama2TestTokenizer(t, true, true)
	for _, tc := range []struct {
		text, decoded string
		ids           []int
	}{
		{"def foo(int):\n    foo\t", "def foo(int):\n    foo\t", []int{272, 275, 264, 277, 265, 266, 13, 278, 278, 262, 274, 12}},
		{"é  def", "é  def", []int{259, 198, 172, 278, 260, 261, 262}},
		{"def</s>foo", "def</s> foo", []int{272, 2, 275}},
		{" def", " def", []int{278, 260, 261, 262}},
		{"", "", nil},
	} {
		ids := tok.Encode(tc.text)
		if !slices.Equal(ids, tc.ids) {
			t.Errorf("Encode(%q) = %v, want %v", tc.text, ids, tc.ids)
		}
		if decoded := tok.Decode(tc.ids); decoded != tc.decoded {
			t.Errorf("Decode(%v) = %q, want %q", tc.ids, decoded, tc.decoded)
		}
	}
}

func TestLlama2_Spans(t *testing.T) {
	tok := llama2TestTokenizer(t, true, true)
	if err := tok.With(api.EncodeOptions{IncludeSpans: true}); err != nil {
		t.Fatal(err)
	}
	got := tok.EncodeWithAnnotations("def foo(int):\n    foo\t").Spans
	want := []api.TokenSpan{
		{Start: 0, End: 3}, {Start: 3, End: 7}, {Start: 7, End: 8}, {Start: 8, End: 11}, {Start: 11, End: 12}, {Start: 12, End: 13},
		{Start: 13, End: 14}, {Start: 14, End: 16}, {Start: 16, End: 18}, {Start: 18, End: 19}, {Start: 19, End: 21}, {Start: 21, End: 22},
	}
	if !slices.Equal(got, want) {
		t.Errorf("got spans %v, want %v", got, want)
	}
}

func TestBPE_UnknownCharacters(t *testing.T) {
	const text = "déè foo é"
	for _, tc := range []struct {
		fuseUnk bool
		ids     []int
	}{
		{true, []int{270, 0, 275, 259, 0}},
		{false, []int{270, 0, 0, 275, 259, 0}},
	} {
		tok := llama2TestTokenizer(t, false, tc.fuseUnk)
		if ids := tok.Encode(text); !slices.Equal(ids, tc.ids) {
			t.Errorf("fuse_unk=%t: Encode(%q) = %v, want %v", tc.fuseUnk, text, ids, tc.ids)
		}
	}
}

func TestByteFallbackDecode(t *testing.T) {
	for _, tc := range []struct {
		tokens []string
		want   string
	}{
		{[]string{"a", "<0xC3>", "<0xA9>", "b"}, "aéb"},
		{[]string{"<0xC3>", "a", "<0xA9>"}, "\uFFFDa\uFFFD"},
		{[]string{"<0xE4>", "<0xBD>"}, "\uFFFD\uFFFD"},
		{[]string{"<0xZZ>"}, "<0xZZ>"},
	} {
		if got := strings.Join(byteFallbackDecode(tc.tokens), ""); got != tc.want {
			t.Errorf("byteFallbackDecode(%q) = %q, want %q", tc.tokens, got, tc.want)
		}
	}
}

func TestMetaspaceDecode_LeadingSpace(t *testing.T) {
	yes, no := true, false
	for _, tc := range []struct {
		decoder Decoder
		want    string
	}{
		{Decoder{}, "Hello world"},                     // The default is to prepend.
		{Decoder{AddPrefixSpace: &yes}, "Hello world"}, // T5
		{Decoder{AddPrefixSpace: &no}, " Hello world"},
		{Decoder{PrependScheme: "always"}, "Hello world"},
		{Decoder{PrependScheme: "first"}, "Hello world"},
		{Decoder{PrependScheme: "never"}, " Hello world"},
	} {
		if got := strings.Join(metaspaceDecodeTokens([]string{"▁Hello", "▁world"}, &tc.decoder), ""); got != tc.want {
			t.Errorf("prepend_scheme=%q: got %q, want %q", tc.decoder.PrependScheme, got, tc.want)
		}
	}
}
