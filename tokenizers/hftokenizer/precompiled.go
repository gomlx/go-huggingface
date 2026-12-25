package hftokenizer

import (
	"bytes"
	"encoding/binary"
	"strings"
	"unicode/utf8"

	"github.com/pkg/errors"
	"github.com/rivo/uniseg"
)

// precompiledCharsmap holds the text normalization rules that SentencePiece compiles into its models
// (e.g. "nmt_nfkc" in T5, XLM-RoBERTa and CamemBERT). They map short strings to their replacements.
type precompiledCharsmap struct {
	trie         []uint32 // Darts-clone double array. Its values are positions in replacements.
	replacements []byte   // NUL-terminated strings.
}

// maxPrecompiledCluster is the size in bytes from which a grapheme cluster is only normalized character by character.
const maxPrecompiledCluster = 6

// parsePrecompiledCharsmaps parses the rules of all "Precompiled" normalizers in n.
func parsePrecompiledCharsmaps(n *Normalizer) error {
	if n == nil {
		return nil
	}
	if n.NormalizationType() == NormalizationPrecompiled && len(n.PrecompiledCharsmap) > 0 {
		var err error
		if n.precompiled, err = parsePrecompiledCharsmap(n.PrecompiledCharsmap); err != nil {
			return err
		}
	}
	if err := parsePrecompiledCharsmaps(n.Normalizer); err != nil {
		return err
	}
	for i := range n.Normalizers {
		if err := parsePrecompiledCharsmaps(&n.Normalizers[i]); err != nil {
			return err
		}
	}
	return nil
}

// parsePrecompiledCharsmap parses the size of the trie in bytes (little-endian uint32), the trie and the replacements.
func parsePrecompiledCharsmap(data []byte) (*precompiledCharsmap, error) {
	if len(data) < 4 {
		return nil, errors.Errorf("precompiled_charsmap has only %d bytes", len(data))
	}
	trieSize := uint64(binary.LittleEndian.Uint32(data))
	data = data[4:]
	if trieSize == 0 || trieSize%4 != 0 || trieSize > uint64(len(data)) {
		return nil, errors.Errorf("precompiled_charsmap has a trie of %d bytes, but %d bytes of data", trieSize, len(data))
	}
	replacements := data[trieSize:]
	if !utf8.Valid(replacements) {
		return nil, errors.New("precompiled_charsmap replacements are not valid UTF-8")
	}
	m := &precompiledCharsmap{trie: make([]uint32, trieSize/4), replacements: replacements}
	for i := range m.trie {
		m.trie[i] = binary.LittleEndian.Uint32(data[4*i:])
	}
	return m, nil
}

// lookup returns the replacement for the shortest prefix of s that has one. HuggingFace
// tokenizers replaces all of s with it, even if the prefix is shorter.
func (m *precompiledCharsmap) lookup(s string) (string, bool) {
	// See https://github.com/s-yata/darts-clone for the layout of a unit.
	offset := func(unit uint32) uint32 { return (unit >> 10) << ((unit & (1 << 9)) >> 6) }
	pos := offset(m.trie[0])
	for i := range len(s) {
		c := uint32(s[i])
		pos ^= c
		if c == 0 || uint64(pos) >= uint64(len(m.trie)) {
			return "", false
		}
		unit := m.trie[pos]
		if unit&(1<<31|0xFF) != c {
			return "", false
		}
		pos ^= offset(unit)
		if hasValue := unit>>8&1 == 1; !hasValue {
			continue
		}
		if uint64(pos) >= uint64(len(m.trie)) {
			return "", false
		}
		start := uint64(m.trie[pos] &^ (1 << 31))
		if start > uint64(len(m.replacements)) {
			return "", false
		}
		if start < uint64(len(m.replacements)) && !utf8.RuneStart(m.replacements[start]) {
			return "", false
		}
		replacement, _, _ := bytes.Cut(m.replacements[start:], []byte{0})
		return string(replacement), true
	}
	return "", false
}

// applyPrecompiledNormalizerWithOffsets replaces grapheme clusters, or else their characters, by the rules of n.
func applyPrecompiledNormalizerWithOffsets(text string, n *Normalizer) (string, []int) {
	if n.precompiled == nil {
		return text, identityOffsets(len(text))
	}
	var result strings.Builder
	result.Grow(len(text))
	offsets := make([]int, 0, len(text))

	// replace writes the replacement for text[start:end]. Its characters map one by one to the replaced ones, and
	// any further characters map to the last replaced one. For the last rune of replacement, trailing UTF-8 bytes
	// map to end-1 so token end spans cover the entire replaced cluster when a multi-rune cluster contracts to a
	// multi-byte rune (e.g. "e\u0301" -> "é").
	replace := func(replacement string, start, end int) {
		_, size := utf8.DecodeRuneInString(text[start:end])
		for i := 0; i < len(replacement); {
			_, rLen := utf8.DecodeRuneInString(replacement[i:])
			lastOrig := start + size - 1
			if i+rLen == len(replacement) {
				lastOrig = end - 1
			}
			offsets = append(offsets, start)
			for range rLen - 1 {
				offsets = append(offsets, lastOrig)
			}
			if start+size < end {
				start += size
				_, size = utf8.DecodeRuneInString(text[start:end])
			}
			i += rLen
		}
		result.WriteString(replacement)
	}

	state := -1
	for start := 0; start < len(text); {
		var cluster string
		cluster, _, _, state = uniseg.FirstGraphemeClusterInString(text[start:], state)
		end := start + len(cluster)
		checkedCluster := len(cluster) < maxPrecompiledCluster
		if checkedCluster {
			if replacement, ok := n.precompiled.lookup(cluster); ok {
				replace(replacement, start, end)
				start = end
				continue
			}
		}
		for start < end {
			_, size := utf8.DecodeRuneInString(text[start:end])
			if !(checkedCluster && size == len(cluster)) {
				if replacement, ok := n.precompiled.lookup(text[start : start+size]); ok {
					replace(replacement, start, start+size)
					start += size
					continue
				}
			}
			result.WriteString(text[start : start+size])
			for i := range size {
				offsets = append(offsets, start+i)
			}
			start += size
		}
	}
	return result.String(), offsets
}
