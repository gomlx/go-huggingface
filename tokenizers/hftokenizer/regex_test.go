package hftokenizer

import (
	"slices"
	"testing"
)

// The expected words are those of HuggingFace tokenizers 0.22.1.
func TestPreTokenizers_HuggingFaceParity(t *testing.T) {
	split := func(regex string) *PreTokenizer {
		return &PreTokenizer{Type: "Split", Pattern: &Pattern{Regex: regex}, Behavior: "Isolated"}
	}
	digits := &PreTokenizer{Type: "Digits", IndividualDigits: true}
	digitRuns := &PreTokenizer{Type: "Digits"}
	whitespace := &PreTokenizer{Type: "Whitespace"}
	qwen2 := split(`(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`)
	bloom := split(` ?[^(\s|[.,!?…。，、।۔،])]+`)

	for _, tc := range []struct {
		name         string
		preTokenizer *PreTokenizer
		text         string
		want         []string
	}{
		{"Digits", digits, "in 2024 ok", []string{"in ", "2", "0", "2", "4", " ok"}},
		{"Digits/other numerals", digits, "x½٣ ", []string{"x", "½", "٣", " "}},
		{"Digits/runs", digitRuns, "in 2024 ok", []string{"in ", "2024", " ok"}},
		{"Digits/runs of other numerals", digitRuns, "x½٣ ", []string{"x", "½٣", " "}},
		{"Whitespace", whitespace, "Hello, world!", []string{"Hello", ",", "world", "!"}},
		{"Whitespace/apostrophe", whitespace, "don't", []string{"don", "'", "t"}},
		{"Whitespace/Unicode spaces", whitespace, "a_b\u00a0c\u3000d", []string{"a_b", "c", "d"}},
		{"Whitespace/Unicode words", whitespace, "नमस्ते, ⓐb", []string{"नमस्ते", ",", "ⓐb"}},
		{"Whitespace/runs of symbols", whitespace, "--x ", []string{"--", "x"}},
		{"Qwen2/ideographic spaces", qwen2, "a \u3000\u3000b", []string{"a", " \u3000", "\u3000b"}},
		{"Qwen2/ideographic space and symbol", qwen2, "a\u3000<b", []string{"a", "\u3000", "<b"}},
		{"Qwen2/no-break space and newline", qwen2, "x \u00a0 \ny", []string{"x", " \u00a0 \n", "y"}},
		{"BLOOM", bloom, "foo  bar, baz.", []string{"foo", " ", " bar", ",", " baz", "."}},
		{"BLOOM/parentheses", bloom, "a (b)", []string{"a", " (", "b", ")"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var got []string
			for _, word := range (&Tokenizer{}).applyPreTokenizerWithOffsets(tc.text, identityOffsets(len(tc.text)), tc.preTokenizer) {
				got = append(got, word.text)
				if original := tc.text[word.start:word.end]; original != word.text {
					t.Errorf("word %q has the offsets of %q", word.text, original)
				}
			}
			if !slices.Equal(got, tc.want) {
				t.Errorf("got %q, want %q", got, tc.want)
			}
		})
	}
}

func TestReplaceNormalizer_UnicodeSpace(t *testing.T) {
	// Used by CLIP.
	n := &Normalizer{Type: "Replace", Pattern: &Pattern{Regex: `\s+`}, Content: " "}
	const text, want = "a \u00a0b\u3000c", "a b c"
	if got := applyNormalizer(text, n); got != want {
		t.Errorf("applyNormalizer = %q, want %q", got, want)
	}
	if got, _ := applyNormalizerWithOffsets(text, n); got != want {
		t.Errorf("applyNormalizerWithOffsets = %q, want %q", got, want)
	}
}

func TestTranslateHFRegex(t *testing.T) {
	for _, tc := range []struct{ pattern, want string }{
		{`\s\S\d\w`, `[` + unicodeSpace + `][^` + unicodeSpace + `][` + unicodeDigit + `][` + unicodeWord + `]`},
		{`[^\s\p{L}]`, `[^` + unicodeSpace + `\p{L}]`},
		{`[a[bc]d]e[f]`, `[abcd]e[f]`},
		{`[]\]a][^]a]`, `[]\]a][^]a]`},
		{`[[:alpha:]x]`, `[[:alpha:]x]`},
		{`\[a\]\\s`, `\[a\]\\s`},
		{`[^\S\n]`, `[^\S\n]`}, // Can't be expressed within a class.
	} {
		if got := translateHFRegex(tc.pattern); got != tc.want {
			t.Errorf("translateHFRegex(%q) = %q, want %q", tc.pattern, got, tc.want)
		}
	}
}
