package hftokenizer

import (
	"testing"

	"github.com/gomlx/go-huggingface/tokenizers/api"
)

func TestIsPunctuation(t *testing.T) {
	tests := []struct {
		r    rune
		want bool
	}{
		{'.', true},
		{',', true},
		{'!', true},
		{'?', true},
		{';', true},
		{':', true},
		{'"', true},
		{'\'', true},
		{'a', false},
		{'1', false},
		{' ', false},
	}

	for _, tt := range tests {
		t.Run(string(tt.r), func(t *testing.T) {
			got := isPunctuation(tt.r)
			if got != tt.want {
				t.Errorf("isPunctuation(%q) = %v, want %v", tt.r, got, tt.want)
			}
		})
	}
}

func TestSplitPreTokenizerEmptyRegexIsolatesCharacters(t *testing.T) {
	tok, err := NewFromContent(nil, []byte(`{
		"pre_tokenizer": {
			"type": "Split",
			"pattern": {"Regex": ""},
			"behavior": "Isolated"
		},
		"model": {"type": "WordPiece", "vocab": {}}
	}`))
	if err != nil {
		t.Fatalf("NewFromContent failed: %v", err)
	}

	input := "aé\nb"
	words := tok.preTokenizeWithSpans(input, []int{0, 1, 2, 3, 4})
	want := []wordWithOffset{
		{text: "a", start: 0, end: 1},
		{text: "é", start: 1, end: 3},
		{text: "\n", start: 3, end: 4},
		{text: "b", start: 4, end: 5},
	}
	if len(words) != len(want) {
		t.Fatalf("preTokenizeWithSpans() returned %d words, want %d: %+v", len(words), len(want), words)
	}
	for i := range want {
		if words[i].text != want[i].text || words[i].start != want[i].start || words[i].end != want[i].end {
			t.Errorf("preTokenizeWithSpans() word %d = %+v, want %+v", i, words[i], want[i])
		}
	}
}

func TestMetaspacePreTokenizeSpans(t *testing.T) {
	tests := []struct {
		text  string
		start int
		split bool
		want  []api.TokenSpan
	}{
		{"hello world", 0, true, []api.TokenSpan{{Start: 0, End: 5}, {Start: 5, End: 11}}},
		{"éé", 0, true, []api.TokenSpan{{Start: 0, End: 4}}},
		{"a  b", 0, true, []api.TokenSpan{{Start: 0, End: 1}, {Start: 1, End: 2}, {Start: 2, End: 4}}},
		{" x", 0, true, []api.TokenSpan{{Start: 0, End: 2}}},
		{"hello world", 0, false, []api.TokenSpan{{Start: 0, End: 11}}},
		{"hello", 5, true, []api.TokenSpan{{Start: 5, End: 10}}},
	}
	for _, tt := range tests {
		offsets := identityOffsets(len(tt.text))
		for i := range offsets {
			offsets[i] += tt.start
		}
		words := metaspacePreTokenizeWithOffsets(tt.text, offsets, true, "", "always", tt.split)
		if len(words) != len(tt.want) {
			t.Fatalf("%q: got %d words, want %d", tt.text, len(words), len(tt.want))
		}
		for i, w := range words {
			if len(w.offsets) != len(w.text) {
				t.Errorf("%q word %q: %d offsets for %d bytes", tt.text, w.text, len(w.offsets), len(w.text))
			}
			if got := w.spanForSubword(0, len(w.text)); got != tt.want[i] {
				t.Errorf("%q word %q: span %v, want %v", tt.text, w.text, got, tt.want[i])
			}
		}
	}
	w := metaspacePreTokenizeWithOffsets("hello world", identityOffsets(11), true, "", "always", true)[1]
	if got := w.spanForSubword(0, 3); got != (api.TokenSpan{Start: 5, End: 6}) {
		t.Errorf("subword ▁: span %v, want {5 6}", got)
	}
	if got := w.spanForSubword(3, len(w.text)); got != (api.TokenSpan{Start: 6, End: 11}) {
		t.Errorf("subword world: span %v, want {6 11}", got)
	}
}

func TestByteLevelPreTokenizeSpans(t *testing.T) {
	tests := []struct {
		name           string
		text           string
		start          int
		addPrefixSpace bool
		useRegex       bool
		want           []api.TokenSpan
	}{
		{
			name:     "sentence without prefix space",
			text:     "I has three cats",
			useRegex: true,
			want:     []api.TokenSpan{{Start: 0, End: 1}, {Start: 1, End: 5}, {Start: 5, End: 11}, {Start: 11, End: 16}},
		},
		{
			name:           "sentence with prefix space",
			text:           "I has three cats",
			addPrefixSpace: true,
			useRegex:       true,
			want:           []api.TokenSpan{{Start: 0, End: 1}, {Start: 1, End: 5}, {Start: 5, End: 11}, {Start: 11, End: 16}},
		},
		{
			name:     "multi-byte UTF-8",
			text:     "I café 日本",
			useRegex: true,
			want:     []api.TokenSpan{{Start: 0, End: 1}, {Start: 1, End: 7}, {Start: 7, End: 14}},
		},
		{
			name:     "multiple spaces",
			text:     "a  b",
			useRegex: true,
			want:     []api.TokenSpan{{Start: 0, End: 1}, {Start: 1, End: 2}, {Start: 2, End: 4}},
		},
		{
			name:           "segment starting after added token",
			text:           "hello world",
			start:          5,
			addPrefixSpace: true,
			useRegex:       true,
			want:           []api.TokenSpan{{Start: 5, End: 10}, {Start: 10, End: 16}},
		},
		{
			name:     "no split with spaces and newline",
			text:     " hi\ncafé",
			useRegex: false,
			want:     []api.TokenSpan{{Start: 0, End: 9}},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			useRegex := tt.useRegex
			tok := &Tokenizer{
				tokenizer: &TokenizerJSON{
					PreTokenizer: &PreTokenizer{
						Type:           "ByteLevel",
						AddPrefixSpace: tt.addPrefixSpace,
						UseRegex:       &useRegex,
					},
				},
			}
			offsets := identityOffsets(len(tt.text))
			for i := range offsets {
				offsets[i] += tt.start
			}
			words := tok.preTokenizeWithOffsets(tt.text, offsets)
			if len(words) != len(tt.want) {
				t.Fatalf("%q: got %d words, want %d: %+v", tt.text, len(words), len(tt.want), words)
			}
			for i, w := range words {
				if len(w.offsets) != len(w.text) {
					t.Errorf("%q word %q: len(offsets)=%d != len(text)=%d", tt.text, w.text, len(w.offsets), len(w.text))
				}
				if got := w.spanForSubword(0, len(w.text)); got != tt.want[i] {
					t.Errorf("%q word %q: span %v, want %v", tt.text, w.text, got, tt.want[i])
				}
			}
		})
	}

	// Subword spans inside a single ByteLevel word, including multi-byte UTF-8 characters.
	// " café" -> "ĠcafÃ©" (Ġ: 2B, c: 1B, a: 1B, f: 1B, Ã: 2B, ©: 2B; total 9 bytes).
	w := byteLevelPreTokenizeWithOffsets("I café", identityOffsets(len("I café")))[1]
	if got := w.spanForSubword(0, 2); got != (api.TokenSpan{Start: 1, End: 2}) {
		t.Errorf("subword Ġ: span %v, want {1 2}", got)
	}
	if got := w.spanForSubword(2, 5); got != (api.TokenSpan{Start: 2, End: 5}) {
		t.Errorf("subword caf: span %v, want {2 5}", got)
	}
	if got := w.spanForSubword(5, 7); got != (api.TokenSpan{Start: 5, End: 7}) {
		t.Errorf("subword Ã (first byte of é): span %v, want {5 7}", got)
	}
	if got := w.spanForSubword(7, 9); got != (api.TokenSpan{Start: 5, End: 7}) {
		t.Errorf("subword © (second byte of é): span %v, want {5 7}", got)
	}
	if got := w.spanForSubword(5, 9); got != (api.TokenSpan{Start: 5, End: 7}) {
		t.Errorf("subword Ã©: span %v, want {5 7}", got)
	}
}
