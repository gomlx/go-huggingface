package hftokenizer

import (
	"encoding/base64"
	"encoding/json"
	"fmt"
	"os"
	"slices"
	"testing"
)

// TestPrecompiled_HuggingFaceParity checks results from internal/py/precompiled_parity.py.
func TestPrecompiled_HuggingFaceParity(t *testing.T) {
	data, err := os.ReadFile("testdata/precompiled_parity.json")
	if err != nil {
		t.Fatal(err)
	}
	var parity struct {
		Charsmap []byte `json:"charsmap"`
		Cases    []struct {
			Text       string `json:"text"`
			Normalized string `json:"normalized"`
			Starts     []int  `json:"starts"` // Position in Text of each character of Normalized.
		} `json:"cases"`
	}
	if err := json.Unmarshal(data, &parity); err != nil {
		t.Fatal(err)
	}
	n := &Normalizer{Type: "Sequence", Normalizers: []Normalizer{{Type: "Precompiled", PrecompiledCharsmap: parity.Charsmap}}}
	if err := parsePrecompiledCharsmaps(n); err != nil {
		t.Fatal(err)
	}
	for _, c := range parity.Cases {
		if got := applyNormalizer(c.Text, n); got != c.Normalized {
			t.Errorf("applyNormalizer(%q) = %q, want %q", c.Text, got, c.Normalized)
		}
		got, offsets := applyNormalizerWithOffsets(c.Text, n)
		if got != c.Normalized {
			t.Errorf("applyNormalizerWithOffsets(%q) = %q, want %q", c.Text, got, c.Normalized)
			continue
		}
		if len(offsets) != len(got) {
			t.Errorf("%q: got %d offsets for %d bytes", c.Text, len(offsets), len(got))
			continue
		}
		var starts []int
		for i := range got {
			starts = append(starts, offsets[i])
		}
		if !slices.Equal(starts, c.Starts) {
			t.Errorf("%q: characters start at %v, want %v", c.Text, starts, c.Starts)
		}
	}
}

func TestPrecompiled_InvalidCharsmap(t *testing.T) {
	for name, charsmap := range map[string][]byte{
		"too short":              {1, 0},
		"empty trie":             {0, 0, 0, 0},
		"incomplete unit":        {3, 0, 0, 0, 1, 2, 3},
		"trie larger than data":  {8, 0, 0, 0, 1, 2, 3, 4},
		"size of trie overflows": {0xFC, 0xFF, 0xFF, 0xFF, 1, 2, 3, 4},
		"invalid UTF-8 repls":    {4, 0, 0, 0, 0, 0, 0, 0, 0xFF, 0},
	} {
		_, err := NewFromContent(nil, fmt.Appendf(nil, `{
			"normalizer": {"type": "Sequence", "normalizers": [{"type": "Precompiled", "precompiled_charsmap": %q}]},
			"model": {"type": "Unigram", "unk_id": 0, "vocab": [["<unk>", 0]]}
		}`, base64.StdEncoding.EncodeToString(charsmap)))
		if err == nil {
			t.Errorf("%s: expected an error", name)
		}
	}

	// Units that point outside of the trie or the replacements must not panic.
	for _, unit := range []uint32{0xFFFFFFFF, 0x7FFFFD00 | 'a', 1<<10 | 1<<8 | 'a'} {
		m := &precompiledCharsmap{trie: slices.Repeat([]uint32{unit}, 256)}
		m.lookup("aaaa")
	}

	// A malformed leaf pointing mid-rune inside UTF-8 replacements must not emit invalid UTF-8
	// or break the len(offsets) == len(normalized) invariant.
	trie := make([]uint32, 256)
	trie[0] = 1 << 10 // root offset = 1; 'a' lands at pos = 1^'a' = 96
	// Place leaf at index 2: offset = (1^'a')^2 = 98 so pos^offset = 2.
	trie[1^'a'] = ((1^'a')^2)<<10 | 1<<8 | 'a'
	trie[2] = 1<<31 | 1 // points to byte 1 (continuation byte 0xA9) of "é\x00"
	m := &precompiledCharsmap{trie: trie, replacements: []byte("é\x00")}
	if rep, ok := m.lookup("a"); ok {
		t.Errorf("lookup with mid-rune offset returned (%q, true), want false", rep)
	}
	// Sanity-check that leaf offset 0 in the same trie matches "é" cleanly.
	trie[2] = 1 << 31
	if rep, ok := m.lookup("a"); !ok || rep != "é" {
		t.Errorf("lookup with valid rune-start offset returned (%q, %t), want (\"é\", true)", rep, ok)
	}
}

func TestPrecompiled_MultiRuneContractionEndSpan(t *testing.T) {
	data, err := os.ReadFile("testdata/precompiled_parity.json")
	if err != nil {
		t.Fatal(err)
	}
	var parity struct {
		Charsmap []byte `json:"charsmap"`
	}
	if err := json.Unmarshal(data, &parity); err != nil {
		t.Fatal(err)
	}
	n := &Normalizer{Type: "Precompiled", PrecompiledCharsmap: parity.Charsmap}
	if err := parsePrecompiledCharsmaps(n); err != nil {
		t.Fatal(err)
	}
	// "e\u0301" (3 bytes: [3:6)) contracts to "é" (2 bytes: [3:5)).
	// The last byte of "é" must map to byte 5 (end-1) so a token covering "café"
	// spans the full original "cafe\u0301" ([0:6)) without dropping the combining mark.
	const text = "cafe\u0301 e"
	got, offsets := applyNormalizerWithOffsets(text, n)
	if got != "café e" {
		t.Fatalf("got %q, want %q", got, "café e")
	}
	wantOffsets := []int{0, 1, 2, 3, 5, 6, 7}
	if !slices.Equal(offsets, wantOffsets) {
		t.Errorf("offsets(%q) = %v, want %v", text, offsets, wantOffsets)
	}
}

func TestStripNormalizer(t *testing.T) {
	const text = " \u3000a b\n"
	for _, tc := range []struct {
		left, right bool
		want        string
		start       int
	}{
		{true, true, "a b", 4},
		{true, false, "a b\n", 4},
		{false, true, " \u3000a b", 0},
		{false, false, text, 0},
	} {
		n := &Normalizer{Type: "Strip", StripLeft: tc.left, StripRight: tc.right}
		got, offsets := applyNormalizerWithOffsets(text, n)
		if got != tc.want || applyNormalizer(text, n) != tc.want {
			t.Errorf("left=%t, right=%t: got %q, want %q", tc.left, tc.right, got, tc.want)
		}
		if len(offsets) != len(tc.want) {
			t.Errorf("left=%t, right=%t: got offsets %v, want %d of them", tc.left, tc.right, offsets, len(tc.want))
			continue
		}
		for i, off := range offsets {
			if off != tc.start+i {
				t.Errorf("left=%t, right=%t: offsets[%d] = %d, want %d", tc.left, tc.right, i, off, tc.start+i)
			}
		}
	}
	if got, offsets := applyNormalizerWithOffsets(" \n", &Normalizer{Type: "Strip", StripLeft: true, StripRight: true}); got != "" || len(offsets) != 0 {
		t.Errorf("got %q with offsets %v for blank text", got, offsets)
	}
}
