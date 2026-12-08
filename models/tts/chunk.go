// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package tts

import (
	"strings"
	"unicode"
)

// TextChunk represents one utterance chunk (typically a sentence or clause) produced by
// splitting multi-sentence or multi-paragraph text.
type TextChunk struct {
	Text          string
	EndOfSentence bool
	EndOfPara     bool
}

const defaultMaxChunkChars = 280

var commonAbbrevs = map[string]bool{
	"mr.": true, "mrs.": true, "ms.": true, "dr.": true, "prof.": true,
	"sr.": true, "jr.": true, "st.": true, "vs.": true, "etc.": true,
	"e.g.": true, "i.e.": true, "fig.": true, "no.": true,
}

// SplitText splits multi-paragraph / multi-sentence text into natural speech chunks.
// Single short sentences are returned unchanged as a single TextChunk.
func SplitText(text string, maxChunkChars int) []TextChunk {
	if maxChunkChars <= 0 {
		maxChunkChars = defaultMaxChunkChars
	}
	text = strings.ReplaceAll(text, "\r\n", "\n")
	text = strings.TrimSpace(text)
	if text == "" {
		return nil
	}

	// Split into paragraphs separated by one or more blank lines.
	rawParas := splitParagraphs(text)
	var chunks []TextChunk
	for pIdx, para := range rawParas {
		isLastPara := pIdx == len(rawParas)-1
		sentences := splitSentences(para)
		for sIdx, sent := range sentences {
			isLastSent := sIdx == len(sentences)-1
			subChunks := splitLongSentence(sent, maxChunkChars)
			for cIdx, sub := range subChunks {
				isLastSub := cIdx == len(subChunks)-1
				chunks = append(chunks, TextChunk{
					Text:          sub,
					EndOfSentence: isLastSub && !(isLastPara && isLastSent),
					EndOfPara:     isLastSub && isLastSent && !isLastPara,
				})
			}
		}
	}
	return chunks
}

func splitParagraphs(text string) []string {
	lines := strings.Split(text, "\n")
	var paras []string
	var cur []string
	flush := func() {
		if len(cur) == 0 {
			return
		}
		joined := strings.Join(cur, " ")
		joined = strings.Join(strings.Fields(joined), " ")
		if joined != "" {
			paras = append(paras, joined)
		}
		cur = cur[:0]
	}
	for _, line := range lines {
		trimmed := strings.TrimSpace(line)
		if trimmed == "" {
			flush()
		} else {
			cur = append(cur, trimmed)
		}
	}
	flush()
	return paras
}

func splitSentences(para string) []string {
	runes := []rune(para)
	n := len(runes)
	var sentences []string
	start := 0

	for i := 0; i < n; i++ {
		r := runes[i]
		if r != '.' && r != '!' && r != '?' {
			continue
		}
		// Consume consecutive terminal punctuation (e.g., "...", "?!", "!?").
		end := i
		for end+1 < n && (runes[end+1] == '.' || runes[end+1] == '!' || runes[end+1] == '?') {
			end++
		}
		// Consume closing quotes/brackets immediately following punctuation.
		for end+1 < n && isClosingQuoteOrParen(runes[end+1]) {
			end++
		}

		// Must be followed by whitespace or end-of-string to be a sentence boundary.
		if end+1 < n && !unicode.IsSpace(runes[end+1]) {
			i = end
			continue
		}

		// Avoid splitting on common abbreviations like "Mr.", "Dr.", "e.g.".
		if r == '.' && end == i && isAbbreviation(runes[start:end+1]) {
			continue
		}

		seg := strings.TrimSpace(string(runes[start : end+1]))
		if seg != "" {
			sentences = append(sentences, seg)
		}
		start = end + 1
		for start < n && unicode.IsSpace(runes[start]) {
			start++
		}
		i = start - 1
	}

	if start < n {
		if rem := strings.TrimSpace(string(runes[start:])); rem != "" {
			sentences = append(sentences, rem)
		}
	}
	return sentences
}

func isClosingQuoteOrParen(r rune) bool {
	switch r {
	case '"', '\'', ')', ']', '”', '’', '»':
		return true
	default:
		return false
	}
}

func isAbbreviation(segment []rune) bool {
	// Extract the last whitespace-delimited token.
	s := strings.TrimSpace(string(segment))
	idx := strings.LastIndexFunc(s, unicode.IsSpace)
	lastWord := s
	if idx >= 0 {
		lastWord = s[idx+1:]
	}
	lastWord = strings.ToLower(strings.TrimLeft(lastWord, "\"'([“‘"))
	return commonAbbrevs[lastWord]
}

// splitLongSentence splits a single sentence exceeding maxChars at natural clause
// boundaries (semicolon, colon, em-dash, comma, or whitespace) so acoustic sequence lengths
// stay within VITS's sweet spot.
func splitLongSentence(sent string, maxChars int) []string {
	if len([]rune(sent)) <= maxChars {
		return []string{sent}
	}
	var out []string
	rem := sent
	for len([]rune(rem)) > maxChars {
		cut := findBestSplitPoint(rem, maxChars)
		if cut <= 0 || cut >= len(rem) {
			break
		}
		left := strings.TrimSpace(rem[:cut])
		right := strings.TrimSpace(rem[cut:])
		if left != "" {
			out = append(out, left)
		}
		rem = right
	}
	if rem != "" {
		out = append(out, rem)
	}
	return out
}

func findBestSplitPoint(s string, maxRunes int) int {
	// Convert maxRunes to byte offset.
	byteLimit := len(s)
	count := 0
	for idx := range s {
		if count == maxRunes {
			byteLimit = idx
			break
		}
		count++
	}
	window := s[:byteLimit]
	minByte := byteLimit / 3

	// Prefer clause delimiters in decreasing priority order.
	for _, sep := range []string{"; ", ": ", " — ", "—", " - ", ", "} {
		if idx := strings.LastIndex(window, sep); idx >= minByte {
			return idx + len(sep)
		}
	}
	// Fallback to last whitespace.
	if idx := strings.LastIndexFunc(window, unicode.IsSpace); idx >= minByte {
		return idx + 1
	}
	return byteLimit
}
