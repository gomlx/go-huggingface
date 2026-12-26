package hftokenizer

import (
	"fmt"
	"unicode/utf8"

	"github.com/gomlx/go-huggingface/tokenizers/api"
)

// spanForSubword returns the original text span [origStart, origEnd] for a subword
// spanning bytes [startByte:endByte] within word.text.
func (word *wordWithOffset) spanForSubword(startByte, endByte int) api.TokenSpan {
	if len(word.offsets) == len(word.text) && endByte <= len(word.offsets) && startByte < endByte {
		origStart := word.offsets[startByte]
		origEnd := word.offsets[endByte-1] + 1
		return api.TokenSpan{Start: origStart, End: origEnd}
	}
	return api.TokenSpan{
		Start: word.start + startByte,
		End:   word.start + endByte,
	}
}

// tokenizeWordWithSpans tokenizes a single word and returns IDs with their offsets.
func (t *Tokenizer) tokenizeWordWithSpans(word wordWithOffset) ([]int, []api.TokenSpan) {
	// First check if word is an added token
	if id, ok := t.addedTokens[word.text]; ok {
		return []int{id}, []api.TokenSpan{{Start: word.start, End: word.end}}
	}

	switch t.tokenizer.Model.Type {
	case "WordPiece":
		return t.wordPieceTokenizeWithSpans(word)
	case "BPE":
		return t.bpeTokenizeWithSpans(word)
	case "Unigram":
		return t.unigramTokenizeWithSpans(word)
	case "WordLevel":
		if id, ok := t.tokenizer.Model.Vocab[word.text]; ok {
			return []int{id}, []api.TokenSpan{{Start: word.start, End: word.end}}
		}
		if t.unkID >= 0 {
			return []int{t.unkID}, []api.TokenSpan{{Start: word.start, End: word.end}}
		}
		return nil, nil
	default:
		// Fallback: try to find word in vocab
		if id, ok := t.tokenizer.Model.Vocab[word.text]; ok {
			return []int{id}, []api.TokenSpan{{Start: word.start, End: word.end}}
		}
		if t.unkID >= 0 {
			return []int{t.unkID}, []api.TokenSpan{{Start: word.start, End: word.end}}
		}
		return nil, nil
	}
}

// wordPieceTokenizeWithSpans implements WordPiece tokenization with offset tracking.
func (t *Tokenizer) wordPieceTokenizeWithSpans(word wordWithOffset) ([]int, []api.TokenSpan) {
	text := word.text
	if text == "" {
		return nil, nil
	}

	maxChars := t.tokenizer.Model.MaxInputCharsPerWord
	if maxChars == 0 {
		maxChars = 100
	}
	if len(text) > maxChars {
		if t.unkID >= 0 {
			return []int{t.unkID}, []api.TokenSpan{{Start: word.start, End: word.end}}
		}
		return nil, nil
	}

	prefix := t.tokenizer.Model.ContinuingSubwordPrefix
	if prefix == "" {
		prefix = "##"
	}

	var ids []int
	var offsets []api.TokenSpan
	// Record the starting byte offset of each rune in text, plus len(text) as a sentinel.
	runeOffsets := make([]int, 0, len(text)+1)
	for bytePos := range text {
		runeOffsets = append(runeOffsets, bytePos)
	}
	runeOffsets = append(runeOffsets, len(text))

	start := 0
	charLen := len(runeOffsets) - 1

	for start < charLen {
		end := charLen
		found := false

		for start < end {
			startByte := runeOffsets[start]
			endByte := runeOffsets[end]
			substr := text[startByte:endByte]
			if start > 0 {
				substr = prefix + substr
			}

			if id, ok := t.tokenizer.Model.Vocab[substr]; ok {
				ids = append(ids, id)
				offsets = append(offsets, word.spanForSubword(startByte, endByte))
				found = true
				break
			}
			end--
		}

		if !found {
			if t.unkID >= 0 {
				return []int{t.unkID}, []api.TokenSpan{{Start: word.start, End: word.end}}
			}
			return nil, nil
		}
		start = end
	}

	return ids, offsets
}

// bpeSymbol is a node of the doubly linked list of symbols that BPE merges.
type bpeSymbol struct {
	text               string
	startByte, endByte int   // Position within word.text.
	prev, next         int32 // Indices of the neighbors, or -1.
	ver                int32 // Incremented on each merge to invalidate stale heap entries.
	id                 int   // Token ID when fixed is true, or -1 if unknown with no unk token.
	dead               bool
	fixed              bool // True for unknown characters and byte-fallback tokens, which never merge.
}

// bpeMergeCandidate is a min-heap entry for O(N log N) BPE merging.
// Ties on rank break by left index ascending so merge order is identical to left-to-right scanning.
type bpeMergeCandidate struct {
	rank     int
	left     int32
	right    int32
	leftVer  int32
	rightVer int32
}

func bpeCandidateLess(a, b bpeMergeCandidate) bool {
	if a.rank != b.rank {
		return a.rank < b.rank
	}
	return a.left < b.left
}

func bpeHeapPush(h []bpeMergeCandidate, item bpeMergeCandidate) []bpeMergeCandidate {
	h = append(h, item)
	i := len(h) - 1
	for i > 0 {
		parent := (i - 1) >> 1
		if !bpeCandidateLess(h[i], h[parent]) {
			break
		}
		h[i], h[parent] = h[parent], h[i]
		i = parent
	}
	return h
}

func bpeHeapPop(h []bpeMergeCandidate) (bpeMergeCandidate, []bpeMergeCandidate) {
	top := h[0]
	last := len(h) - 1
	h[0] = h[last]
	h = h[:last]
	n := len(h)
	i := 0
	for {
		left := 2*i + 1
		if left >= n {
			break
		}
		smallest := left
		if right := left + 1; right < n && bpeCandidateLess(h[right], h[left]) {
			smallest = right
		}
		if !bpeCandidateLess(h[smallest], h[i]) {
			break
		}
		h[i], h[smallest] = h[smallest], h[i]
		i = smallest
	}
	return top, h
}

// bpeTokenizeWithSpans implements BPE tokenization with offset tracking.
func (t *Tokenizer) bpeTokenizeWithSpans(word wordWithOffset) ([]int, []api.TokenSpan) {
	text := word.text
	if text == "" {
		return nil, nil
	}

	symbols := t.bpeSymbols(text)
	n := len(symbols)
	if n == 0 {
		return nil, nil
	}

	// If word is a single symbol, return immediately when possible.
	if n == 1 {
		if symbols[0].fixed {
			if symbols[0].id >= 0 {
				return []int{symbols[0].id}, []api.TokenSpan{{Start: word.start, End: word.end}}
			}
			return nil, nil
		}
		if id, ok := t.tokenizer.Model.Vocab[symbols[0].text]; ok {
			return []int{id}, []api.TokenSpan{{Start: word.start, End: word.end}}
		}
	}

	hasEndSuffix := t.tokenizer.Model.EndOfWordSuffix != ""
	mergeText := func(u, v int32) string {
		if !hasEndSuffix || symbols[v].next != -1 {
			return text[symbols[u].startByte:symbols[v].endByte]
		}
		return symbols[u].text + symbols[v].text
	}

	if n <= 16 {
		// Small-word fast path: zero-allocation pair lookup with in-place slice compaction.
		for len(symbols) > 1 {
			bestRank := -1
			bestIdx := -1
			for i := 0; i < len(symbols)-1; i++ {
				if symbols[i].fixed || symbols[i+1].fixed {
					continue
				}
				if rank, ok := t.mergeRanks[bpePair{left: symbols[i].text, right: symbols[i+1].text}]; ok {
					if bestRank == -1 || rank < bestRank {
						bestRank = rank
						bestIdx = i
					}
				}
			}
			if bestIdx == -1 {
				break
			}
			var merged string
			if !hasEndSuffix || bestIdx+1 < len(symbols)-1 {
				merged = text[symbols[bestIdx].startByte:symbols[bestIdx+1].endByte]
			} else {
				merged = symbols[bestIdx].text + symbols[bestIdx+1].text
			}
			symbols[bestIdx].text = merged
			symbols[bestIdx].endByte = symbols[bestIdx+1].endByte
			copy(symbols[bestIdx+1:], symbols[bestIdx+2:])
			symbols = symbols[:len(symbols)-1]
		}
		ids := make([]int, 0, len(symbols))
		offsets := make([]api.TokenSpan, 0, len(symbols))
		for _, sym := range symbols {
			id := sym.id
			if !sym.fixed {
				var ok bool
				if id, ok = t.tokenizer.Model.Vocab[sym.text]; !ok {
					id = t.unkID
				}
			}
			if id < 0 {
				continue
			}
			ids = append(ids, id)
			offsets = append(offsets, word.spanForSubword(sym.startByte, sym.endByte))
		}
		return ids, offsets
	}

	// O(N log N) doubly-linked list + typed min-heap BPE merging (exact same merge order
	// as left-to-right scanning, zero string allocations for merged subwords).
	heapBuf := make([]bpeMergeCandidate, 0, n)
	for i := 0; i < n-1; i++ {
		if symbols[i].fixed || symbols[i+1].fixed {
			continue
		}
		if rank, ok := t.mergeRanks[bpePair{left: symbols[i].text, right: symbols[i+1].text}]; ok {
			heapBuf = bpeHeapPush(heapBuf, bpeMergeCandidate{
				rank:  rank,
				left:  int32(i),
				right: int32(i + 1),
			})
		}
	}

	for len(heapBuf) > 0 {
		var cand bpeMergeCandidate
		cand, heapBuf = bpeHeapPop(heapBuf)
		u, v := cand.left, cand.right
		if symbols[u].dead || symbols[v].dead ||
			symbols[u].next != v ||
			symbols[u].ver != cand.leftVer || symbols[v].ver != cand.rightVer {
			continue
		}

		// Merge v into u.
		symbols[u].text = mergeText(u, v)
		symbols[u].endByte = symbols[v].endByte
		symbols[u].ver++
		nxt := symbols[v].next
		symbols[u].next = nxt
		symbols[v].dead = true
		if nxt >= 0 {
			symbols[nxt].prev = u
		}

		// Enqueue newly formed neighbor pairs.
		if p := symbols[u].prev; p >= 0 && !symbols[p].fixed {
			if rank, ok := t.mergeRanks[bpePair{left: symbols[p].text, right: symbols[u].text}]; ok {
				heapBuf = bpeHeapPush(heapBuf, bpeMergeCandidate{
					rank:     rank,
					left:     p,
					right:    u,
					leftVer:  symbols[p].ver,
					rightVer: symbols[u].ver,
				})
			}
		}
		if nxt >= 0 && !symbols[nxt].fixed {
			if rank, ok := t.mergeRanks[bpePair{left: symbols[u].text, right: symbols[nxt].text}]; ok {
				heapBuf = bpeHeapPush(heapBuf, bpeMergeCandidate{
					rank:     rank,
					left:     u,
					right:    nxt,
					leftVer:  symbols[u].ver,
					rightVer: symbols[nxt].ver,
				})
			}
		}
	}

	// Walk surviving linked list from head (index 0 is always alive).
	ids := make([]int, 0, n/2+1)
	offsets := make([]api.TokenSpan, 0, n/2+1)
	for cur := int32(0); cur >= 0; cur = symbols[cur].next {
		sym := &symbols[cur]
		id := sym.id
		if !sym.fixed {
			var ok bool
			if id, ok = t.tokenizer.Model.Vocab[sym.text]; !ok {
				id = t.unkID
			}
		}
		if id < 0 {
			continue
		}
		ids = append(ids, id)
		offsets = append(offsets, word.spanForSubword(sym.startByte, sym.endByte))
	}

	return ids, offsets
}

// bpeSymbols splits text into the initial symbols for BPE: one per character. With byte_fallback, a character that
// isn't in the vocabulary becomes one "<0xXX>" token per byte. With fuse_unk, consecutive unknown characters are one symbol.
func (t *Tokenizer) bpeSymbols(text string) []bpeSymbol {
	model := &t.tokenizer.Model
	symbols := make([]bpeSymbol, 0, len(text))
	add := func(symText string, start, end, id int, fixed bool) {
		idx := int32(len(symbols))
		symbols = append(symbols, bpeSymbol{
			text: symText, startByte: start, endByte: end, prev: idx - 1, next: idx + 1, id: id, fixed: fixed,
		})
	}
	for start := 0; start < len(text); {
		_, size := utf8.DecodeRuneInString(text[start:])
		end := start + size
		char := text[start:end]
		if end == len(text) && model.EndOfWordSuffix != "" {
			char += model.EndOfWordSuffix
		}
		if _, ok := model.Vocab[char]; ok || (!model.ByteFallback && !model.FuseUnk) {
			add(char, start, end, -1, false)
		} else if t.hasByteFallback {
			var byteIDs [utf8.UTFMax]int
			allFound := true
			for i := range size {
				id := t.byteFallbackVocab[text[start+i]]
				if id < 0 {
					allFound = false
					break
				}
				byteIDs[i] = id
			}
			if allFound {
				for i := range size {
					add(char, start, end, byteIDs[i], true)
				}
			} else if last := len(symbols) - 1; model.FuseUnk && t.unkID >= 0 && last >= 0 && symbols[last].fixed && symbols[last].id == t.unkID {
				symbols[last].endByte = end
			} else {
				add(char, start, end, t.unkID, true)
			}
		} else if last := len(symbols) - 1; model.FuseUnk && t.unkID >= 0 && last >= 0 && symbols[last].fixed && symbols[last].id == t.unkID {
			symbols[last].endByte = end
		} else {
			add(char, start, end, t.unkID, true)
		}
		start = end
	}
	if len(symbols) > 0 {
		symbols[len(symbols)-1].next = -1
	}
	return symbols
}

// unigramTokenizeWithSpans picks the pieces with the highest total score (Viterbi), as HuggingFace's Unigram model does.
func (t *Tokenizer) unigramTokenizeWithSpans(word wordWithOffset) ([]int, []api.TokenSpan) {
	text, model := word.text, &t.tokenizer.Model
	if text == "" {
		return nil, nil
	}
	best := make([]float64, len(text)+1)
	from := make([]int, len(text)+1)
	pieceID := make([]int, len(text)+1)
	for i := range from {
		from[i] = -1
	}
	relax := func(start, end, id int, score float64) {
		if s := best[start] + score; from[end] < 0 || s > best[end] {
			best[end], from[end], pieceID[end] = s, start, id
		}
	}
	for start := 0; start < len(text); {
		_, charLen := utf8.DecodeRuneInString(text[start:])
		hasChar := false
		for end := start + charLen; end <= min(len(text), start+t.unigramMaxPiece); {
			if id, ok := model.Vocab[text[start:end]]; ok {
				score := -1.0 // Fewest pieces win when the model has no scores.
				if id >= 0 && id < len(model.Scores) {
					score = model.Scores[id]
				}
				relax(start, end, id, score)
				hasChar = hasChar || end == start+charLen
			}
			if end == len(text) {
				break
			}
			_, size := utf8.DecodeRuneInString(text[end:])
			end += size
		}
		if !hasChar {
			relax(start, start+charLen, -1, t.unigramUnkScore)
		}
		start += charLen
	}

	var ends []int
	// Trace the best path back from the end, fusing each run of consecutive unknown pieces into one span.
	for end := len(text); end > 0; end = from[end] {
		if pieceID[end] >= 0 || len(ends) == 0 || pieceID[ends[len(ends)-1]] >= 0 {
			ends = append(ends, end)
		}
	}
	var ids []int
	var offsets []api.TokenSpan
	for i := len(ends) - 1; i >= 0; i-- {
		start, end := 0, ends[i]
		if i+1 < len(ends) {
			start = ends[i+1]
		}
		span := word.spanForSubword(start, end)
		if id := pieceID[end]; id >= 0 {
			ids, offsets = append(ids, id), append(offsets, span)
			continue
		}
		var byteIDs []int
		for j := start; model.ByteFallback && j < end; j++ {
			if id, ok := model.Vocab[fmt.Sprintf("<0x%02X>", text[j])]; ok {
				byteIDs = append(byteIDs, id)
			}
		}
		if len(byteIDs) == end-start {
			for _, id := range byteIDs {
				ids, offsets = append(ids, id), append(offsets, span)
			}
		} else if t.unkID >= 0 {
			ids, offsets = append(ids, t.unkID), append(offsets, span)
		}
	}
	return ids, offsets
}
