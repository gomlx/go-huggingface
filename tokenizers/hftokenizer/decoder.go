package hftokenizer

import (
	"github.com/pkg/errors"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"unicode/utf8"
)

func compileDecoderRegex(decoder *Decoder) error {

	if decoder == nil {
		return nil
	}

	if decoder.Pattern != nil {
		var re *regexp.Regexp
		var err error
		var pattern string
		if decoder.Pattern.Regex != "" {
			pattern = decoder.Pattern.Regex
			re, err = compileHFRegex(pattern)
		} else if decoder.Pattern.String != "" {
			pattern = regexp.QuoteMeta(decoder.Pattern.String)
			re, err = regexp.Compile(pattern)
		}
		if err != nil {
			return errors.Wrapf(err, "failed to compile regex %q: Go regex used here doesn't support PCRE lookahead/behind expressions, please open an issue to add support for this type of regex", pattern)
		}
		decoder.compiled = re
	}
	for _, childDecoder := range decoder.Decoders {
		err := compileDecoderRegex(childDecoder)
		if err != nil {
			return err
		}
	}
	return nil
}

// Decode converts a sequence of token IDs back to text.
func (t *Tokenizer) Decode(ids []int) string {
	var tokens []string
	for _, id := range ids {
		if token, ok := t.idToToken[id]; ok {
			tokens = append(tokens, token)
		}
	}

	// Apply decoder
	result := t.applyDecoder(tokens)
	return result
}

// applyDecoder applies the decoder to convert tokens back to text.
func (t *Tokenizer) applyDecoder(tokens []string) string {
	if t.tokenizer.Decoder == nil {
		return t.defaultDecode(tokens)
	}

	switch t.tokenizer.Decoder.Type {
	case "WordPiece":
		return t.wordPieceDecode(tokens)
	case "ByteLevel":
		return t.byteLevelDecode(tokens)
	case "Metaspace":
		return t.metaspaceDecode(tokens)
	case "BPEDecoder":
		return t.bpeDecode(tokens)
	case "Sequence":
		result := tokens
		for _, dec := range t.tokenizer.Decoder.Decoders {
			result = t.applyDecoderStep(result, dec)
		}
		return strings.Join(result, "")
	case "Replace", "Strip", "Fuse", "ByteFallback":
		return strings.Join(t.applyDecoderStep(tokens, t.tokenizer.Decoder), "")
	default:
		return t.defaultDecode(tokens)
	}
}

func (t *Tokenizer) applyDecoderStep(tokens []string, d *Decoder) []string {
	switch d.Type {
	case "Replace":
		if d.compiled == nil {
			return tokens
		}
		// Replace pattern in tokens
		var result []string
		for _, tok := range tokens {
			result = append(result, d.compiled.ReplaceAllString(tok, d.Content))
		}
		return result
	case "Strip":
		// Remove up to Start and Stop occurrences of Content from the ends of each token.
		var result []string
		for _, tok := range tokens {
			if d.Content != "" {
				for i := 0; i < d.Start && strings.HasPrefix(tok, d.Content); i++ {
					tok = tok[len(d.Content):]
				}
				for i := 0; i < d.Stop && strings.HasSuffix(tok, d.Content); i++ {
					tok = tok[:len(tok)-len(d.Content)]
				}
			}
			result = append(result, tok)
		}
		return result
	case "Fuse":
		// Join all tokens, so that the following decoders see a single one.
		return []string{strings.Join(tokens, "")}
	case "ByteFallback":
		return byteFallbackDecode(tokens)
	case "Metaspace":
		return metaspaceDecodeTokens(tokens, d)
	default:
		return tokens
	}
}

// byteFallbackDecode replaces each run of "<0xXX>" tokens with the text its bytes encode.
// If they aren't valid UTF-8, each byte becomes U+FFFD, as in HuggingFace tokenizers.
func byteFallbackDecode(tokens []string) []string {
	var result []string
	var pending []byte
	flush := func() {
		if len(pending) == 0 {
			return
		}
		if utf8.Valid(pending) {
			result = append(result, string(pending))
		} else {
			for range pending {
				result = append(result, "\uFFFD")
			}
		}
		pending = nil
	}
	for _, tok := range tokens {
		if len(tok) == 6 && strings.HasPrefix(tok, "<0x") && tok[5] == '>' {
			if b, err := strconv.ParseUint(tok[3:5], 16, 8); err == nil {
				pending = append(pending, byte(b))
				continue
			}
		}
		flush()
		result = append(result, tok)
	}
	flush()
	return result
}

// defaultDecode joins tokens with spaces, matching HuggingFace tokenizers'
// behavior when no decoder is configured ("decoder": null).
func (t *Tokenizer) defaultDecode(tokens []string) string {
	return strings.Join(tokens, " ")
}

func (t *Tokenizer) wordPieceDecode(tokens []string) string {
	prefix := t.tokenizer.Decoder.Prefix
	if prefix == "" {
		prefix = "##"
	}

	var result strings.Builder
	for i, token := range tokens {
		switch {
		case i == 0:
			result.WriteString(token)
		case strings.HasPrefix(token, prefix):
			result.WriteString(strings.TrimPrefix(token, prefix))
		default:
			result.WriteString(" ")
			result.WriteString(token)
		}
	}
	out := result.String()
	if t.tokenizer.Decoder.Cleanup != nil && *t.tokenizer.Decoder.Cleanup {
		out = cleanUpWordPieceSpaces(out)
	}
	return out
}

// cleanUpWordPieceSpaces mirrors HuggingFace tokenizers' Rust WordPiece decoder cleanup.
func cleanUpWordPieceSpaces(s string) string {
	s = strings.ReplaceAll(s, " .", ".")
	s = strings.ReplaceAll(s, " ?", "?")
	s = strings.ReplaceAll(s, " !", "!")
	s = strings.ReplaceAll(s, " ,", ",")
	s = strings.ReplaceAll(s, " n't", "n't")
	s = strings.ReplaceAll(s, " 'm", "'m")
	s = strings.ReplaceAll(s, " 's", "'s")
	s = strings.ReplaceAll(s, " 've", "'ve")
	s = strings.ReplaceAll(s, " 're", "'re")
	return s
}

func (t *Tokenizer) byteLevelDecode(tokens []string) string {
	// Join tokens and decode byte-level representation
	text := strings.Join(tokens, "")
	// The byte-level encoding uses special unicode characters
	// We need to map them back to bytes
	return byteLevelDecode(text)
}

func (t *Tokenizer) metaspaceDecode(tokens []string) string {
	return strings.Join(metaspaceDecodeTokens(tokens, t.tokenizer.Decoder), "")
}

// metaspaceDecodeTokens turns the replacement character ("\u2581" by default) back into spaces. In the first
// token it's removed instead, because the pre-tokenizer added it, unless the decoder says it never does.
func metaspaceDecodeTokens(tokens []string, d *Decoder) []string {
	replacement := d.Replacement
	if replacement == "" {
		replacement = "\u2581"
	}
	// Older files have add_prefix_space instead of prepend_scheme, whose default is "always".
	neverPrepends := d.PrependScheme == "never" || d.PrependScheme == "" && d.AddPrefixSpace != nil && !*d.AddPrefixSpace
	result := make([]string, len(tokens))
	for i, token := range tokens {
		if i == 0 && !neverPrepends {
			result[i] = strings.ReplaceAll(token, replacement, "")
		} else {
			result[i] = strings.ReplaceAll(token, replacement, " ")
		}
	}
	return result
}

func (t *Tokenizer) bpeDecode(tokens []string) string {
	suffix := t.tokenizer.Model.EndOfWordSuffix

	var result strings.Builder
	for i, token := range tokens {
		if suffix != "" && strings.HasSuffix(token, suffix) {
			result.WriteString(strings.TrimSuffix(token, suffix))
			if i < len(tokens)-1 {
				result.WriteString(" ")
			}
		} else {
			result.WriteString(token)
		}
	}
	return result.String()
}

func byteLevelDecode(text string) string {
	var result []byte
	for _, r := range text {
		if b, ok := unicodeToByte[r]; ok {
			result = append(result, b)
		} else {
			// Fallback for characters not in the mapping
			result = append(result, []byte(string(r))...)
		}
	}
	return string(result)
}

// GetTokenizerType returns the model type (WordPiece, BPE, Unigram, or WordLevel).
func (t *Tokenizer) GetTokenizerType() string {
	return t.tokenizer.Model.Type
}

// TokenToID converts a token string to its ID.
func (t *Tokenizer) TokenToID(token string) (int, bool) {
	if id, ok := t.addedTokens[token]; ok {
		return id, true
	}
	id, ok := t.tokenizer.Model.Vocab[token]
	return id, ok
}

// IDToToken converts a token ID to its string.
func (t *Tokenizer) IDToToken(id int) (string, bool) {
	token, ok := t.idToToken[id]
	return token, ok
}

// AddedTokensList returns the list of added tokens sorted by ID.
func (t *Tokenizer) AddedTokensList() []AddedToken {
	result := make([]AddedToken, len(t.tokenizer.AddedTokens))
	copy(result, t.tokenizer.AddedTokens)
	sort.Slice(result, func(i, j int) bool {
		return result[i].ID < result[j].ID
	})
	return result
}
