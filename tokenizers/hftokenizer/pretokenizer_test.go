package hftokenizer

import (
	"fmt"
	"strings"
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

// TestByteLevelUseRegex is a regression test for issue #94: with use_regex: true,
// ByteLevel splits on GPT-2 regex boundaries (e.g. letter-number) before BPE merges;
// with use_regex: false, it keeps the whole input as a single piece and permits the merge.
func TestByteLevelUseRegex(t *testing.T) {
	tests := []struct {
		name      string
		useRegex  bool
		wantIDs   []int
		wantSpans []api.TokenSpan
	}{
		{
			name:      "use_regex=true preserves letter-number boundary",
			useRegex:  true,
			wantIDs:   []int{0, 1},
			wantSpans: []api.TokenSpan{{Start: 0, End: 1}, {Start: 1, End: 2}},
		},
		{
			name:      "use_regex=false allows merge across boundary",
			useRegex:  false,
			wantIDs:   []int{2},
			wantSpans: []api.TokenSpan{{Start: 0, End: 2}},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cfg := []byte(fmt.Sprintf(`{
				"version": "1.0",
				"normalizer": null,
				"pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": %t},
				"model": {"type": "BPE", "unk_token": null, "vocab": {"a": 0, "1": 1, "a1": 2}, "merges": [["a", "1"]]}
			}`, tt.useRegex))
			tok, err := NewFromContent(nil, cfg)
			if err != nil {
				t.Fatalf("NewFromContent failed: %v", err)
			}
			if err := tok.With(api.EncodeOptions{IncludeSpans: true}); err != nil {
				t.Fatalf("With failed: %v", err)
			}
			got := tok.EncodeWithAnnotations("a1")
			if !intSliceEqual(got.IDs, tt.wantIDs) {
				t.Errorf("IDs = %v, want %v", got.IDs, tt.wantIDs)
			}
			if !spansEqual(got.Spans, tt.wantSpans) {
				t.Errorf("Spans = %v, want %v", got.Spans, tt.wantSpans)
			}
		})
	}
}

func TestByteLevelGPT2RegexParity(t *testing.T) {
	type piece struct {
		text  string
		start int
		end   int
	}
	// Reference outputs verified against HuggingFace tokenizers 0.22.2
	// ByteLevel(add_prefix_space=False, trim_offsets=True, use_regex=True).
	tests := []struct {
		input string
		want  []piece
	}{
		{"", nil},
		{"a1", []piece{{"a", 0, 1}, {"1", 1, 2}}},
		{"1a", []piece{{"1", 0, 1}, {"a", 1, 2}}},
		{"café123", []piece{{"cafÃ©", 0, 5}, {"123", 5, 8}}},
		{"Hello, world! Isn't it great?", []piece{
			{"Hello", 0, 5}, {",", 5, 6}, {"Ġworld", 6, 12}, {"!", 12, 13},
			{"ĠIsn", 13, 17}, {"'t", 17, 19}, {"Ġit", 19, 22}, {"Ġgreat", 22, 28}, {"?", 28, 29},
		}},
		{"I'm's't're've'll'd", []piece{
			{"I", 0, 1}, {"'m", 1, 3}, {"'s", 3, 5}, {"'t", 5, 7},
			{"'re", 7, 10}, {"'ve", 10, 13}, {"'ll", 13, 16}, {"'d", 16, 18},
		}},
		{"I'M'S", []piece{
			{"I", 0, 1}, {"'", 1, 2}, {"M", 2, 3}, {"'", 3, 4}, {"S", 4, 5},
		}},
		{"a 's", []piece{{"a", 0, 1}, {"Ġ'", 1, 3}, {"s", 3, 4}}},
		{"foo_bar-baz.qux", []piece{
			{"foo", 0, 3}, {"_", 3, 4}, {"bar", 4, 7}, {"-", 7, 8},
			{"baz", 8, 11}, {".", 11, 12}, {"qux", 12, 15},
		}},
		{"a  b", []piece{{"a", 0, 1}, {"Ġ", 1, 2}, {"Ġb", 2, 4}}},
		{"a   b", []piece{{"a", 0, 1}, {"ĠĠ", 1, 3}, {"Ġb", 3, 5}}},
		{"a   ", []piece{{"a", 0, 1}, {"ĠĠĠ", 1, 4}}},
		{"   ", []piece{{"ĠĠĠ", 0, 3}}},
		{" \na", []piece{{"Ġ", 0, 1}, {"Ċ", 1, 2}, {"a", 2, 3}}},
		{"\n a", []piece{{"Ċ", 0, 1}, {"Ġa", 1, 3}}},
		{" \n a", []piece{{"ĠĊ", 0, 2}, {"Ġa", 2, 4}}},
		{"a\r\nb", []piece{{"a", 0, 1}, {"č", 1, 2}, {"Ċ", 2, 3}, {"b", 3, 4}}},
		{"a\n\nb", []piece{{"a", 0, 1}, {"Ċ", 1, 2}, {"Ċ", 2, 3}, {"b", 3, 4}}},
		{"a\t b", []piece{{"a", 0, 1}, {"ĉ", 1, 2}, {"Ġb", 2, 4}}},
		{"a \tb", []piece{{"a", 0, 1}, {"Ġ", 1, 2}, {"ĉ", 2, 3}, {"b", 3, 4}}},
		{"a   \n", []piece{{"a", 0, 1}, {"ĠĠĠĊ", 1, 5}}},
		{"I café 日本語!", []piece{
			{"I", 0, 1}, {"ĠcafÃ©", 1, 7}, {"ĠæĹ¥æľ¬èªŀ", 7, 17}, {"!", 17, 18},
		}},
		// Unicode White_Space (\u00a0, \u0085, \u2028, \u3000, \x0b, \x0c) must match \s, not punctuation.
		{"a\u00a0!b", []piece{{"a", 0, 1}, {"Âł", 1, 3}, {"!", 3, 4}, {"b", 4, 5}}},
		{"a\u00a0\u00a0b", []piece{{"a", 0, 1}, {"Âł", 1, 3}, {"Âł", 3, 5}, {"b", 5, 6}}},
		{"a\u0085!b", []piece{{"a", 0, 1}, {"Âħ", 1, 3}, {"!", 3, 4}, {"b", 4, 5}}},
		{"a\u2028!b", []piece{{"a", 0, 1}, {"âĢ¨", 1, 4}, {"!", 4, 5}, {"b", 5, 6}}},
		{"a\u3000!b", []piece{{"a", 0, 1}, {"ãĢĢ", 1, 4}, {"!", 4, 5}, {"b", 5, 6}}},
		{"a\x0b!b", []piece{{"a", 0, 1}, {"ċ", 1, 2}, {"!", 2, 3}, {"b", 3, 4}}},
		{"a\x0c!b", []piece{{"a", 0, 1}, {"Č", 1, 2}, {"!", 2, 3}, {"b", 3, 4}}},
	}

	for _, tt := range tests {
		words := byteLevelPreTokenizeWithOffsets(tt.input, identityOffsets(len(tt.input)))
		if len(words) != len(tt.want) {
			t.Errorf("input %q: got %d words %+v, want %d %+v", tt.input, len(words), words, len(tt.want), tt.want)
			continue
		}
		for i, w := range words {
			want := tt.want[i]
			if len(w.offsets) != len(w.text) {
				t.Errorf("input %q word %d (%q): len(offsets)=%d != len(text)=%d", tt.input, i, w.text, len(w.offsets), len(w.text))
			}
			span := w.spanForSubword(0, len(w.text))
			if w.text != want.text || span.Start != want.start || span.End != want.end {
				t.Errorf("input %q word %d: got (%q, [%d,%d)), want (%q, [%d,%d))",
					tt.input, i, w.text, span.Start, span.End, want.text, want.start, want.end)
			}
		}
	}
}

func TestBertAndPunctuationPreTokenize_OffsetsAndUTF8(t *testing.T) {
	type piece struct {
		text  string
		start int
		end   int
	}

	t.Run("BertPreTokenizer", func(t *testing.T) {
		tests := []struct {
			name  string
			input string
			want  []piece
		}{
			{
				name:  "ascii and punctuation",
				input: "Hello, world!",
				want:  []piece{{"Hello", 0, 5}, {",", 5, 6}, {"world", 7, 12}, {"!", 12, 13}},
			},
			{
				name:  "accented latin and cjk",
				input: "café、日本語！",
				// "café" = 5 bytes [0,5), "、" = 3 bytes [5,8), "日本語" = 9 bytes [8,17), "！" = 3 bytes [17,20)
				want: []piece{
					{"café", 0, 5},
					{"、", 5, 8},
					{"日本語", 8, 17},
					{"！", 17, 20},
				},
			},
			{
				name:  "invalid utf8 stays in bounds",
				input: "a\xff,b",
				want:  []piece{{"a\xff", 0, 2}, {",", 2, 3}, {"b", 3, 4}},
			},
		}
		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				words := bertPreTokenizeWithOffsets(tt.input, identityOffsets(len(tt.input)))
				if len(words) != len(tt.want) {
					t.Fatalf("got %d words %+v, want %d %+v", len(words), words, len(tt.want), tt.want)
				}
				for i, w := range words {
					want := tt.want[i]
					if w.text != want.text || w.start != want.start || w.end != want.end {
						t.Errorf("word %d: got (%q, [%d,%d)), want (%q, [%d,%d))",
							i, w.text, w.start, w.end, want.text, want.start, want.end)
					}
					if tt.input[w.start:w.end] != w.text {
						t.Errorf("word %d: input[%d:%d]=%q != %q", i, w.start, w.end, tt.input[w.start:w.end], w.text)
					}
				}
			})
		}
	})

	t.Run("PunctuationPreTokenizer", func(t *testing.T) {
		tests := []struct {
			name  string
			input string
			want  []piece
		}{
			{
				name:  "accented and cjk with spaces preserved",
				input: "café world、日本語！",
				want: []piece{
					{"café world", 0, 11},
					{"、", 11, 14},
					{"日本語", 14, 23},
					{"！", 23, 26},
				},
			},
			{
				name:  "invalid utf8 stays in bounds",
				input: "a\xff,b",
				want:  []piece{{"a\xff", 0, 2}, {",", 2, 3}, {"b", 3, 4}},
			},
		}
		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				words := punctuationPreTokenizeWithOffsets(tt.input, identityOffsets(len(tt.input)))
				if len(words) != len(tt.want) {
					t.Fatalf("got %d words %+v, want %d %+v", len(words), words, len(tt.want), tt.want)
				}
				for i, w := range words {
					want := tt.want[i]
					if w.text != want.text || w.start != want.start || w.end != want.end {
						t.Errorf("word %d: got (%q, [%d,%d)), want (%q, [%d,%d))",
							i, w.text, w.start, w.end, want.text, want.start, want.end)
					}
				}
			})
		}
	})

	t.Run("LongInputLinearPerformance", func(t *testing.T) {
		// Regression test for issue #106: 40k chars previously took >1.5s due to O(N^2) len(string(runes[:i])).
		sentence := "The quick brown fox jumps over the lazy dog. "
		text := strings.Repeat(sentence, 40_000/len(sentence)+1)[:40_000]
		offsets := identityOffsets(len(text))

		bertWords := bertPreTokenizeWithOffsets(text, offsets)
		if len(bertWords) == 0 {
			t.Fatal("expected non-empty bert words")
		}
		punctWords := punctuationPreTokenizeWithOffsets(text, offsets)
		if len(punctWords) == 0 {
			t.Fatal("expected non-empty punctuation words")
		}
	})
}
