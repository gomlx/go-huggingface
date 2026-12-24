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
	m := &precompiledCharsmap{trie: make([]uint32, trieSize/4), replacements: data[trieSize:]}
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
	offsets := make([]int, 0, len(text))

	// replace writes the replacement for text[start:end]. Its characters map one by one to the replaced ones, and
	// any further characters map to the last replaced one.
	replace := func(replacement string, start, end int) {
		_, size := utf8.DecodeRuneInString(text[start:end])
		for _, r := range replacement {
			offsets = append(offsets, start)
			for range utf8.RuneLen(r) - 1 {
				offsets = append(offsets, start+size-1)
			}
			if start+size < end {
				start += size
				_, size = utf8.DecodeRuneInString(text[start:end])
			}
		}
		result.WriteString(replacement)
	}

	state := -1
	for start := 0; start < len(text); {
		var cluster string
		cluster, _, _, state = uniseg.FirstGraphemeClusterInString(text[start:], state)
		end := start + len(cluster)
		if len(cluster) < maxPrecompiledCluster {
			if replacement, ok := n.precompiled.lookup(cluster); ok {
				replace(replacement, start, end)
				start = end
				continue
			}
		}
		for start < end {
			_, size := utf8.DecodeRuneInString(text[start:end])
			if replacement, ok := n.precompiled.lookup(text[start : start+size]); ok {
				replace(replacement, start, start+size)
			} else {
				result.WriteString(text[start : start+size])
				for i := range size {
					offsets = append(offsets, start+i)
				}
			}
			start += size
		}
	}
	return result.String(), offsets
}
