package hftokenizer

import (
	"fmt"
	"slices"
	"strings"
	"testing"

	"github.com/gomlx/go-huggingface/tokenizers/api"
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
		{"Digits/empty", digits, "", nil},
		{"Digits/only digits", digits, "123", []string{"1", "2", "3"}},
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
				if len(word.offsets) != len(word.text) {
					t.Errorf("word %q: len(offsets)=%d != len(text)=%d", word.text, len(word.offsets), len(word.text))
				}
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

func TestDigitsSequenceWithByteLevel_PreservesSpacesAndSpans(t *testing.T) {
	// Matches the SmolLM2 / StarCoder2 / DeepSeek Coder Sequence(Digits, ByteLevel) pipeline.
	cfg := []byte(`{
		"version": "1.0",
		"normalizer": null,
		"pre_tokenizer": {
			"type": "Sequence",
			"pretokenizers": [
				{"type": "Digits", "individual_digits": true},
				{"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true}
			]
		},
		"decoder": {"type": "ByteLevel"},
		"model": {
			"type": "BPE",
			"vocab": {
				"H": 0, "e": 1, "l": 2, "o": 3, "w": 4, "r": 5, "d": 6,
				"!": 7, "Ġ": 8, "2": 9, "0": 10, "4": 11,
				"He": 12, "ll": 13, "Hell": 14, "Hello": 15,
				"Ġw": 16, "or": 17, "ld": 18, "Ġwor": 19, "Ġworld": 20
			},
			"merges": [
				"H e", "l l", "He ll", "Hell o",
				"Ġ w", "o r", "l d", "Ġw or", "Ġwor ld"
			]
		}
	}`)
	tok, err := NewFromContent(nil, cfg)
	if err != nil {
		t.Fatalf("NewFromContent failed: %v", err)
	}
	if err := tok.With(api.EncodeOptions{IncludeSpans: true}); err != nil {
		t.Fatalf("With failed: %v", err)
	}

	const input = "Hello world! 2024"
	got := tok.EncodeWithAnnotations(input)
	wantIDs := []int{15, 20, 7, 8, 9, 10, 9, 11}
	if !slices.Equal(got.IDs, wantIDs) {
		t.Fatalf("IDs = %v, want %v", got.IDs, wantIDs)
	}
	if decoded := tok.Decode(got.IDs); decoded != input {
		t.Errorf("Decode = %q, want %q", decoded, input)
	}
	wantSpans := []api.TokenSpan{
		{Start: 0, End: 5},
		{Start: 5, End: 11},
		{Start: 11, End: 12},
		{Start: 12, End: 13},
		{Start: 13, End: 14},
		{Start: 14, End: 15},
		{Start: 15, End: 16},
		{Start: 16, End: 17},
	}
	if !spansEqual(got.Spans, wantSpans) {
		t.Errorf("Spans = %v, want %v", got.Spans, wantSpans)
	}
}

func TestDigitsAndWhitespace_NonIdentityOffsets(t *testing.T) {
	// Replace "\u3000" (3 bytes) with " " (1 byte) so normOffsets != identityOffsets.
	norm := &Normalizer{Type: "Replace", Pattern: &Pattern{Regex: `\s+`}, Content: " "}
	const orig = "a\u300012,b"
	normText, normOffsets := applyNormalizerWithOffsets(orig, norm)
	if normText != "a 12,b" {
		t.Fatalf("normalized = %q, want %q", normText, "a 12,b")
	}

	// Digits should map "1" and "2" back to their original byte offsets after the 3-byte \u3000.
	digitsWords := digitsPreTokenizeWithOffsets(normText, normOffsets, true)
	wantDigits := []struct {
		text       string
		start, end int
	}{
		{"a ", 0, 2}, // "a" at 0, " " mapped to start of \u3000 (byte 1) -> [0, 2)
		{"1", 4, 5},
		{"2", 5, 6},
		{",b", 6, 8},
	}
	if len(digitsWords) != len(wantDigits) {
		t.Fatalf("digitsWords = %+v, want %d items", digitsWords, len(wantDigits))
	}
	for i, w := range digitsWords {
		if w.text != wantDigits[i].text || w.start != wantDigits[i].start || w.end != wantDigits[i].end {
			t.Errorf("digits[%d] = (%q, [%d,%d)), want (%q, [%d,%d))",
				i, w.text, w.start, w.end, wantDigits[i].text, wantDigits[i].start, wantDigits[i].end)
		}
		if len(w.offsets) != len(w.text) {
			t.Errorf("digits[%d] len(offsets)=%d != len(text)=%d", i, len(w.offsets), len(w.text))
		}
	}

	// Whitespace should split "12", ",", "b" with original byte offsets.
	wsWords := whitespacePreTokenizeWithOffsets(normText, normOffsets)
	wantWS := []struct {
		text       string
		start, end int
	}{
		{"a", 0, 1},
		{"12", 4, 6},
		{",", 6, 7},
		{"b", 7, 8},
	}
	if len(wsWords) != len(wantWS) {
		t.Fatalf("wsWords = %+v, want %d items", wsWords, len(wantWS))
	}
	for i, w := range wsWords {
		if w.text != wantWS[i].text || w.start != wantWS[i].start || w.end != wantWS[i].end {
			t.Errorf("ws[%d] = (%q, [%d,%d)), want (%q, [%d,%d))",
				i, w.text, w.start, w.end, wantWS[i].text, wantWS[i].start, wantWS[i].end)
		}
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

func TestReplaceDecoder_UnicodeSpace(t *testing.T) {
	cfg := []byte(`{
		"version": "1.0",
		"decoder": {
			"type": "Sequence",
			"decoders": [
				{"type": "Replace", "pattern": {"Regex": "\\s+"}, "content": " "}
			]
		},
		"model": {
			"type": "WordLevel",
			"vocab": {"a\u00a0b": 0, "\u3000c": 1}
		}
	}`)
	tok, err := NewFromContent(nil, cfg)
	if err != nil {
		t.Fatalf("NewFromContent failed: %v", err)
	}
	if got, want := tok.Decode([]int{0, 1}), "a b c"; got != want {
		t.Errorf("Decode = %q, want %q", got, want)
	}
}

func TestTranslateHFRegex(t *testing.T) {
	for _, tc := range []struct{ pattern, want string }{
		{`\s\S\d\w`, `[` + unicodeSpace + `][^` + unicodeSpace + `][` + unicodeDigit + `][` + unicodeWord + `]`},
		{`[^\s\p{L}]`, `[^` + unicodeSpace + `\p{L}]`},
		{`[a[bc]d]e[f]`, `[abcd]e[f]`},
		{`[]\]a][^]a]`, `[]\]a][^]a]`},
		{`[[:alpha:]x]`, `[[:alpha:]x]`},
		{`[[:^digit:]]`, `[[:^digit:]]`},
		{`[[:]`, `[[:]`},
		{`\[a\]\\s`, `\[a\]\\s`},
		{`[^\S\n]`, `[^\S\n]`}, // Can't be expressed within a class.
		{`[a[b-]c]`, `[ab\-c]`},
		{`[a[z-]a]`, `[az\-a]`},
		{`[a[-z]b]`, `[a\-zb]`},
		{`[a[-]b]`, `[a\-b]`},
		{`[a[]b]]`, `[a\]b]`},
		{`[a[]-]]`, `[a\]\-]`},
		{`[([{]`, `[([{]`}, // Unbalanced literal "[" inside class falls back to original pattern.
		{`\Q\s\E\s`, `\Q\s\E[` + unicodeSpace + `]`},
		{`\Q\s`, `\Q\s`},
	} {
		if got := translateHFRegex(tc.pattern); got != tc.want {
			t.Errorf("translateHFRegex(%q) = %q, want %q", tc.pattern, got, tc.want)
		}
	}

	// Verify flattened nested classes with literal "-" or "]" compile and preserve exact semantics.
	re, err := compileHFRegex(`[a[-z]b]`)
	if err != nil {
		t.Fatalf("compileHFRegex([a[-z]b]) failed: %v", err)
	}
	if re.MatchString("m") {
		t.Errorf("[a[-z]b] should not match 'm' (hyphen must stay literal, not range a-z)")
	}
	for _, s := range []string{"a", "-", "z", "b"} {
		if !re.MatchString(s) {
			t.Errorf("[a[-z]b] should match %q", s)
		}
	}

	if _, err := compileHFRegex(`[a[z-]a]`); err != nil {
		t.Errorf("compileHFRegex([a[z-]a]) failed: %v", err)
	}
	if re, err := compileHFRegex(`[a[]b]]`); err != nil || !re.MatchString("]") {
		t.Errorf("compileHFRegex([a[]b]]) = (%v, %v), want match on ']'", re, err)
	}
	if re, err := compileHFRegex(`[([{]`); err != nil || !re.MatchString("[") {
		t.Errorf("compileHFRegex([([{]) = (%v, %v), want match on '['", re, err)
	}
}

func TestCompileHFRegex_BoundedCache(t *testing.T) {
	for i := range maxCachedHFRegexes + 50 {
		if _, err := compileHFRegex(fmt.Sprintf(`token_%d_\s+`, i)); err != nil {
			t.Fatalf("compileHFRegex(%d) failed: %v", i, err)
		}
	}

	hfRegexCache.mu.RLock()
	size := len(hfRegexCache.entries)
	hfRegexCache.mu.RUnlock()
	if size > maxCachedHFRegexes {
		t.Errorf("hfRegexCache size = %d, want <= %d", size, maxCachedHFRegexes)
	}

	// Oversized patterns must compile without being pinned in the global cache.
	oversized := strings.Repeat("a", maxCachedHFRegexLen+1)
	if _, err := compileHFRegex(oversized); err != nil {
		t.Fatalf("compileHFRegex(oversized) failed: %v", err)
	}
	hfRegexCache.mu.RLock()
	_, cached := hfRegexCache.entries[oversized]
	hfRegexCache.mu.RUnlock()
	if cached {
		t.Errorf("oversized pattern should not be cached")
	}
}
