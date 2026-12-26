// Package hftokenizer implements a tokenizer for HuggingFace's tokenizer.json format.
// This format is used by the HuggingFace Tokenizers library (the "fast" tokenizers)
// and supports WordPiece (BERT), BPE (GPT-2, RoBERTa), and Unigram models.
//
// It is written in pure Go.
package hftokenizer

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"slices"
	"sort"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/gomlx/go-huggingface/hub"
	"github.com/gomlx/go-huggingface/tokenizers/api"
	"github.com/pkg/errors"
)

// UnmarshalJSON implements custom unmarshaling to handle both vocab and merges formats,
// and infers Model.Type when the "type" field is omitted (matching HuggingFace tokenizers'
// untagged Model deserialization for older tokenizer.json files such as bert-base-uncased,
// distilbert-base-uncased, and distilgpt2):
// Vocab formats:
//  1. Object format: {"token": id, ...} (WordPiece, BPE, WordLevel)
//  2. Array format: [["token", score], ...] (Unigram) - ID is the array index
//
// Merges formats:
//  1. Array of strings: ["token1 token2", ...] (standard BPE)
//  2. Array of arrays: [["token1", "token2"], ...] (some models like embeddinggemma)
func (m *Model) UnmarshalJSON(data []byte) error {
	// Use an alias to avoid infinite recursion
	type ModelAlias Model
	type ModelWithRawFields struct {
		ModelAlias
		Vocab                   json.RawMessage `json:"vocab"`
		Merges                  json.RawMessage `json:"merges"`
		UnkToken                *string         `json:"unk_token"`
		ContinuingSubwordPrefix *string         `json:"continuing_subword_prefix"`
		MaxInputCharsPerWord    *int            `json:"max_input_chars_per_word"`
	}

	var raw ModelWithRawFields
	if err := json.Unmarshal(data, &raw); err != nil {
		return err
	}

	// Copy all fields except Vocab and Merges
	*m = Model(raw.ModelAlias)
	if raw.UnkToken != nil {
		m.UnkToken = *raw.UnkToken
	}
	if raw.ContinuingSubwordPrefix != nil {
		m.ContinuingSubwordPrefix = *raw.ContinuingSubwordPrefix
	}
	if raw.MaxInputCharsPerWord != nil {
		m.MaxInputCharsPerWord = *raw.MaxInputCharsPerWord
	}
	m.Merges = nil // Clear since we'll handle it separately

	vocabIsMap := false
	vocabIsArray := false

	// Handle Vocab which can be either map or array
	if trimmedVocab := bytes.TrimSpace(raw.Vocab); len(trimmedVocab) > 0 && string(trimmedVocab) != "null" {
		// Try to unmarshal as map first (most common format)
		var vocabMap map[string]int
		if err := json.Unmarshal(trimmedVocab, &vocabMap); err == nil {
			m.Vocab = vocabMap
			vocabIsMap = true
		} else {
			// Try array format: [["token", score], ...] (Unigram models)
			// For Unigram, the second element is a score (log probability), not an ID.
			// The token's ID is its index/position in the array.
			var vocabArray [][]interface{}
			if err := json.Unmarshal(trimmedVocab, &vocabArray); err == nil {
				m.Vocab = make(map[string]int, len(vocabArray))
				m.Scores = make([]float64, len(vocabArray))
				for idx, pair := range vocabArray {
					if len(pair) >= 1 {
						token, ok := pair[0].(string)
						if ok {
							// Use array index as the token ID
							m.Vocab[token] = idx
						}
					}
					if len(pair) >= 2 {
						m.Scores[idx], _ = pair[1].(float64)
					}
				}
				vocabIsArray = true
			} else {
				m.Vocab = make(map[string]int)
			}
		}
	} else {
		m.Vocab = make(map[string]int)
	}

	hasMerges := false

	// Handle Merges which can be array of strings or array of arrays
	if trimmedMerges := bytes.TrimSpace(raw.Merges); len(trimmedMerges) > 0 && string(trimmedMerges) != "null" {
		// Try array of strings first (standard format): ["a b", "c d", ...]
		var mergesStrings []string
		if err := json.Unmarshal(trimmedMerges, &mergesStrings); err == nil {
			m.Merges = mergesStrings
			hasMerges = true
		} else {
			// Try array of arrays: [["a", "b"], ["c", "d"], ...]
			var mergesArrays [][]string
			if err := json.Unmarshal(trimmedMerges, &mergesArrays); err == nil {
				m.Merges = make([]string, len(mergesArrays))
				for i, pair := range mergesArrays {
					if len(pair) == 2 {
						// Join the pair with a space to match standard format
						m.Merges[i] = pair[0] + " " + pair[1]
					}
				}
				hasMerges = true
			}
		}
	}

	// Infer model type when "type" is omitted, mirroring HuggingFace tokenizers' ModelUntagged enum:
	//   - BPE:       map vocab + merges array (even if empty)
	//   - WordPiece: map vocab + unk_token + continuing_subword_prefix + max_input_chars_per_word
	//   - WordLevel: map vocab + unk_token
	//   - Unigram:   array vocab [["token", score], ...]
	if m.Type == "" {
		switch {
		case vocabIsMap && hasMerges:
			m.Type = "BPE"
		case vocabIsMap && raw.UnkToken != nil && raw.ContinuingSubwordPrefix != nil && raw.MaxInputCharsPerWord != nil:
			m.Type = "WordPiece"
		case vocabIsMap && raw.UnkToken != nil:
			m.Type = "WordLevel"
		case vocabIsArray:
			m.Type = "Unigram"
		}
	}

	return nil
}

// Compile time assert that Tokenizer implements api.Tokenizer interface.
var _ api.Tokenizer = &Tokenizer{}

// New creates a HuggingFace tokenizer from the tokenizer.json file.
// It implements a tokenizer.TokenizerConstructor function signature.
func New(config *api.Config, repo *hub.Repo) (api.Tokenizer, error) {
	if !repo.HasFile("tokenizer.json") {
		return nil, errors.Errorf("\"tokenizer.json\" file not found in repo")
	}
	content, err := repo.ReadFile("tokenizer.json")
	if err != nil {
		return nil, errors.Wrapf(err, "can't read tokenizer.json file")
	}
	return NewFromContent(config, content)
}

// NewFromFile creates a HuggingFace tokenizer from a local tokenizer.json file path.
func NewFromFile(config *api.Config, filePath string) (*Tokenizer, error) {
	content, err := os.ReadFile(filePath)
	if err != nil {
		return nil, errors.Wrapf(err, "failed to read tokenizer.json file %q", filePath)
	}
	return NewFromContent(config, content)
}

// NewFromContent creates a HuggingFace tokenizer from tokenizer.json content.
func NewFromContent(config *api.Config, content []byte) (*Tokenizer, error) {
	var tj TokenizerJSON
	if err := json.Unmarshal(content, &tj); err != nil {
		return nil, errors.Wrapf(err, "failed to parse tokenizer.json")
	}
	return NewFromStruct(config, &tj)
}

// NewFromStruct creates a HuggingFace tokenizer from an already populated TokenizerJSON structure.
func NewFromStruct(config *api.Config, tj *TokenizerJSON) (*Tokenizer, error) {
	if tj == nil {
		return nil, errors.New("hftokenizer: TokenizerJSON is nil")
	}
	switch tj.Model.Type {
	case "WordPiece", "BPE", "Unigram", "WordLevel":
	case "":
		return nil, errors.New("hftokenizer: missing model type (could not infer WordPiece, BPE, Unigram, or WordLevel from model fields)")
	default:
		return nil, errors.Errorf("hftokenizer: unsupported model type %q", tj.Model.Type)
	}
	if err := parsePrecompiledCharsmaps(tj.Normalizer); err != nil {
		return nil, err
	}
	err := compileDecoderRegex(tj.Decoder)
	if err != nil {
		return nil, errors.Wrapf(err, "failed to compile decoder regex")
	}

	t := &Tokenizer{
		config:      config,
		tokenizer:   tj,
		idToToken:   make(map[int]string),
		addedTokens: make(map[string]int),
		unkID:       -1,
		padID:       -1,
		bosID:       -1,
		eosID:       -1,
		clsID:       -1,
		sepID:       -1,
		maskID:      -1,
		options: api.EncodeOptions{
			AddSpecialTokens: true,
		},
	}

	// Build reverse vocab (id -> token)
	for token, id := range tj.Model.Vocab {
		t.idToToken[id] = token
	}

	// Build added tokens map and sorted lists for splitting
	for _, at := range tj.AddedTokens {
		t.addedTokens[at.Content] = at.ID
		t.idToToken[at.ID] = at.Content
		entry := addedTokenEntry{AddedToken: at, pattern: at.Content}
		if at.Normalized {
			entry.pattern = t.Normalize(at.Content)
			if entry.pattern != "" {
				t.normalizedAddedTokens = append(t.normalizedAddedTokens, entry)
			}
		} else if entry.pattern != "" {
			t.rawAddedTokens = append(t.rawAddedTokens, entry)
		}
	}
	// Sort longest-first for greedy matching
	for _, entries := range [][]addedTokenEntry{t.rawAddedTokens, t.normalizedAddedTokens} {
		sort.SliceStable(entries, func(i, j int) bool {
			return len(entries[i].pattern) > len(entries[j].pattern)
		})
	}

	// Build merge ranks and byte fallback table for BPE
	if tj.Model.Type == "BPE" {
		t.mergeRanks = make(map[bpePair]int, len(tj.Model.Merges))
		for i, merge := range tj.Model.Merges {
			if left, right, ok := strings.Cut(merge, " "); ok {
				t.mergeRanks[bpePair{left: left, right: right}] = i
			}
		}
		if tj.Model.ByteFallback {
			for b := range 256 {
				if id, ok := tj.Model.Vocab[fmt.Sprintf("<0x%02X>", b)]; ok {
					t.byteFallbackVocab[b] = id
					t.hasByteFallback = true
				} else {
					t.byteFallbackVocab[b] = -1
				}
			}
		}
	}

	if tj.Model.Type == "Unigram" {
		minScore := -1.0
		if len(tj.Model.Scores) > 0 {
			minScore = tj.Model.Scores[0]
		}
		for token := range tj.Model.Vocab {
			t.unigramMaxPiece = max(t.unigramMaxPiece, len(token))
		}
		for _, score := range tj.Model.Scores {
			if score < minScore {
				minScore = score
			}
		}
		t.unigramUnkScore = minScore - 10
	}

	// Resolve special token IDs
	t.resolveSpecialTokens()

	return t, nil
}

// lookupTokenID searches added tokens first, then the base model vocabulary.
func (t *Tokenizer) lookupTokenID(token string) (int, bool) {
	if token == "" {
		return 0, false
	}
	if id, ok := t.addedTokens[token]; ok {
		return id, true
	}
	if id, ok := t.tokenizer.Model.Vocab[token]; ok {
		return id, true
	}
	return 0, false
}

// resolveSpecialTokens maps special tokens from config and tokenizer.json to their IDs.
func (t *Tokenizer) resolveSpecialTokens() {
	// 1. Model's own unk_token / unk_id.
	if t.tokenizer.Model.UnkToken != "" {
		if id, ok := t.lookupTokenID(t.tokenizer.Model.UnkToken); ok {
			t.unkID = id
		}
	}
	if id := t.tokenizer.Model.UnkID; id != nil {
		t.unkID = *id
	}

	// 2. Explicit special tokens from tokenizer_config.json (checked in both added_tokens and model.vocab).
	if t.config != nil {
		configTokens := []struct {
			id    *int
			token api.TokensDecoder
		}{
			{&t.padID, t.config.PadToken},
			{&t.clsID, t.config.ClsToken},
			{&t.sepID, t.config.SepToken},
			{&t.maskID, t.config.MaskToken},
			{&t.bosID, t.config.BosToken},
			{&t.eosID, t.config.EosToken},
		}
		if t.tokenizer.Model.UnkID == nil {
			configTokens = append(configTokens, struct {
				id    *int
				token api.TokensDecoder
			}{&t.unkID, t.config.UnkToken})
		}
		for _, ct := range configTokens {
			if *ct.id == -1 && ct.token.String() != "" {
				if id, ok := t.lookupTokenID(ct.token.String()); ok {
					*ct.id = id
				}
			}
		}
	}

	// 3. Fall back to added_tokens marked special: true for standard token names.
	for _, at := range t.tokenizer.AddedTokens {
		if !at.Special {
			continue
		}
		content := at.Content
		switch {
		case (content == "[UNK]" || content == "<unk>") && t.unkID == -1 && t.tokenizer.Model.UnkID == nil:
			t.unkID = at.ID
		case (content == "[PAD]" || content == "<pad>") && t.padID == -1:
			t.padID = at.ID
		case (content == "[CLS]" || content == "<s>") && t.clsID == -1:
			t.clsID = at.ID
		case (content == "[SEP]" || content == "</s>") && t.sepID == -1:
			t.sepID = at.ID
		case (content == "[MASK]" || content == "<mask>") && t.maskID == -1:
			t.maskID = at.ID
		case content == "<bos>" && t.bosID == -1:
			t.bosID = at.ID
		case content == "<eos>" && t.eosID == -1:
			t.eosID = at.ID
		}
	}

	// 4. Some tokenizers (e.g., Gemma 3) define "<mask>" in added_tokens with special: false
	// while Python's AutoTokenizer/GemmaTokenizer still exposes mask_token="<mask>".
	if t.maskID == -1 {
		for _, at := range t.tokenizer.AddedTokens {
			if at.Content == "<mask>" || at.Content == "[MASK]" {
				t.maskID = at.ID
				break
			}
		}
	}
}

// Normalize the text using the tokenizer normalization rules (e.g.: BERT lower cases the string).
func (t *Tokenizer) Normalize(text string) string {
	if t.tokenizer.Normalizer == nil {
		return text
	}
	return t.applyNormalizer(text, t.tokenizer.Normalizer)
}

// With applies options to a tokenizer.
func (t *Tokenizer) With(options api.EncodeOptions) error {
	t.options = options
	return nil
}

func (t *Tokenizer) Encode(text string) []int {
	result := t.encodeCore(text)
	if t.options.AddSpecialTokens {
		result.IDs, result.Spans, _ = t.applyPostProcessor(result.IDs, result.Spans, true)
	}
	return result.IDs
}

// EncodeWithAnnotations returns the encoded text along with requested annotations.
func (t *Tokenizer) EncodeWithAnnotations(text string) api.AnnotatedEncoding {
	result := t.encodeCore(text)
	var specialTokensMask []int
	result.IDs, result.Spans, specialTokensMask = t.applyPostProcessor(result.IDs, result.Spans, t.options.AddSpecialTokens)
	if !t.options.IncludeSpans {
		result.Spans = nil
	}
	if t.options.IncludeSpecialTokensMask {
		result.SpecialTokensMask = specialTokensMask
	}
	return result
}

// wordWithOffset holds a word/token string along with its character offset in the original text.
type wordWithOffset struct {
	text    string
	start   int   // start position in original text (inclusive)
	end     int   // end position in original text (exclusive)
	offsets []int // byte mapping for each byte of text into original text (len == len(text))
}

// encodeCore runs the core tokenization pipeline (split added tokens → normalize → split
// normalized added tokens → pre-tokenize → tokenize) without post-processing.
func (t *Tokenizer) encodeCore(text string) api.AnnotatedEncoding {
	var ids []int
	var spans []api.TokenSpan
	trimsOffsets := t.tokenizer.PostProcessor.trimsOffsets()

	for _, seg := range splitOnAddedTokens(text, t.rawAddedTokens) {
		if seg.isAddedToken {
			if trimsOffsets {
				seg.start, seg.end = seg.trimmedStart, seg.trimmedEnd
			}
			ids = append(ids, seg.tokenID)
			spans = append(spans, api.TokenSpan{Start: seg.start, End: seg.end})
			continue
		}

		normalized, normOffsets := t.normalizeWithOffsets(text[seg.start:seg.end])
		for i := range normOffsets {
			normOffsets[i] += seg.start
		}

		for _, sub := range splitOnAddedTokens(normalized, t.normalizedAddedTokens) {
			if sub.isAddedToken && trimsOffsets {
				sub.start, sub.end = sub.trimmedStart, sub.trimmedEnd
			}
			subText := normalized[sub.start:sub.end]
			var subOffsets []int
			if sub.end <= len(normOffsets) {
				subOffsets = normOffsets[sub.start:sub.end]
			}
			if sub.isAddedToken {
				span := api.TokenSpan{Start: seg.start, End: seg.end}
				if len(subOffsets) > 0 {
					span = api.TokenSpan{Start: subOffsets[0], End: subOffsets[len(subOffsets)-1] + 1}
				}
				ids = append(ids, sub.tokenID)
				spans = append(spans, span)
				continue
			}
			for _, word := range t.preTokenizeWithOffsets(subText, subOffsets) {
				wordIDs, wordSpans := t.tokenizeWordWithSpans(word)
				ids = append(ids, wordIDs...)
				spans = append(spans, wordSpans...)
			}
		}
	}

	for i, span := range spans {
		spans[i] = expandToRunes(text, span)
	}
	return api.AnnotatedEncoding{
		IDs:   ids,
		Spans: spans,
	}
}

// expandToRunes extends span to include all bytes of the characters of text it covers only in part.
// This happens when a character is normalized to a shorter one ("é" to "e"), or when its bytes are split
// between two tokens.
func expandToRunes(text string, span api.TokenSpan) api.TokenSpan {
	for span.Start > 0 && span.Start < len(text) && !utf8.RuneStart(text[span.Start]) {
		span.Start--
	}
	for span.End > 0 && span.End < len(text) && !utf8.RuneStart(text[span.End]) {
		span.End++
	}
	return span
}

// parseTokenIDTuple parses a JSON [string, int] tuple (e.g., ["[CLS]", 101])
// used by BertProcessing and RobertaProcessing.
func parseTokenIDTuple(raw json.RawMessage) (int, bool) {
	if len(raw) == 0 {
		return 0, false
	}
	var tuple [2]json.RawMessage
	if err := json.Unmarshal(raw, &tuple); err != nil {
		return 0, false
	}
	var id int
	if err := json.Unmarshal(tuple[1], &id); err != nil {
		return 0, false
	}
	return id, true
}

// addedTokenEntry is an added token with the text to look for, which is normalized for AddedToken.Normalized.
type addedTokenEntry struct {
	AddedToken
	pattern string
}

// textSegment represents a piece of input text, either an added token or regular text.
type textSegment struct {
	start        int  // byte offset in the split text
	end          int  // byte offset in the split text
	isAddedToken bool // true if this segment matches an added token
	tokenID      int  // only valid if isAddedToken is true

	// Position of the added token without the whitespace it takes, for post-processors that trim offsets.
	trimmedStart, trimmedEnd int
}

// splitOnAddedTokens splits text into segments of added tokens and regular text.
// Added tokens are matched greedily, so entries must be sorted longest-first. A token takes the
// whitespace on its left (Lstrip) or right (Rstrip), and SingleWord tokens don't match inside words.
func splitOnAddedTokens(text string, entries []addedTokenEntry) []textSegment {
	if len(text) == 0 {
		return nil
	}
	if len(entries) == 0 {
		return []textSegment{{start: 0, end: len(text)}}
	}

	var segments []textSegment
	regularStart := 0 // start of current regular text run
	pos := 0

	for pos < len(text) {
		i := slices.IndexFunc(entries, func(entry addedTokenEntry) bool {
			return strings.HasPrefix(text[pos:], entry.pattern)
		})
		if i < 0 {
			_, size := utf8.DecodeRuneInString(text[pos:])
			pos += size
			continue
		}
		entry := &entries[i]
		matchStart, matchEnd := pos, pos+len(entry.pattern)
		start, end := matchStart, matchEnd
		pos = end
		if entry.SingleWord {
			before, _ := utf8.DecodeLastRuneInString(text[:start])
			after, _ := utf8.DecodeRuneInString(text[end:])
			if start > 0 && isWordChar(before) || end < len(text) && isWordChar(after) {
				continue
			}
		}
		if entry.Lstrip {
			// Whitespace that the previous added token took is not available anymore.
			start = max(regularStart, len(strings.TrimRightFunc(text[:start], unicode.IsSpace)))
		}
		if entry.Rstrip {
			end = len(text) - len(strings.TrimLeftFunc(text[end:], unicode.IsSpace))
			pos = end
		}
		if regularStart < start {
			segments = append(segments, textSegment{start: regularStart, end: start})
		}
		segments = append(segments, textSegment{
			start: start, end: end, isAddedToken: true, tokenID: entry.ID,
			trimmedStart: matchStart, trimmedEnd: matchEnd,
		})
		regularStart = end
	}

	// Flush any trailing regular text
	if regularStart < len(text) {
		segments = append(segments, textSegment{start: regularStart, end: len(text)})
	}

	return segments
}

// isWordChar reports whether r matches `\w` with Unicode support, unlike `\w` in Go's regexp package.
func isWordChar(r rune) bool {
	return unicode.In(r, unicode.L, unicode.M, unicode.Nd, unicode.Nl, unicode.Pc, unicode.Other_Alphabetic, unicode.Join_Control)
}

// SpecialTokenID returns the ID for a given special token.
func (t *Tokenizer) SpecialTokenID(token api.SpecialToken) (int, error) {
	switch token {
	case api.TokUnknown:
		if t.unkID >= 0 {
			return t.unkID, nil
		}
	case api.TokPad:
		if t.padID >= 0 {
			return t.padID, nil
		}
	case api.TokBeginningOfSentence:
		if t.bosID >= 0 {
			return t.bosID, nil
		}
		// Fall back to CLS for BERT-style models
		if t.clsID >= 0 {
			return t.clsID, nil
		}
	case api.TokEndOfSentence:
		if t.eosID >= 0 {
			return t.eosID, nil
		}
		// Fall back to SEP for BERT-style models
		if t.sepID >= 0 {
			return t.sepID, nil
		}
	case api.TokMask:
		if t.maskID >= 0 {
			return t.maskID, nil
		}
	case api.TokClassification:
		if t.clsID >= 0 {
			return t.clsID, nil
		}
	}
	return 0, errors.Errorf("special token %s not found", token)
}

// VocabSize returns the size of the vocabulary.
func (t *Tokenizer) VocabSize() int {
	return len(t.idToToken)
}

// GetVocab returns the full vocabulary mapping.
func (t *Tokenizer) GetVocab() map[string]int {
	vocab := make(map[string]int)
	for k, v := range t.tokenizer.Model.Vocab {
		vocab[k] = v
	}
	for _, at := range t.tokenizer.AddedTokens {
		vocab[at.Content] = at.ID
	}
	return vocab
}

// Config returns the HuggingFace tokenizer configuration.
func (t *Tokenizer) Config() *api.Config {
	return t.config
}

// Helper functions

func isPunctuation(r rune) bool {
	// ASCII punctuation
	if (r >= 33 && r <= 47) || (r >= 58 && r <= 64) ||
		(r >= 91 && r <= 96) || (r >= 123 && r <= 126) {
		return true
	}
	return unicode.IsPunct(r)
}

// Byte-level BPE encoding/decoding
// GPT-2 uses a specific byte-to-unicode mapping
var (
	byteToUnicode map[byte]rune
	unicodeToByte map[rune]byte
)

func init() {
	byteToUnicode = make(map[byte]rune)
	unicodeToByte = make(map[rune]byte)

	// Build the byte-to-unicode mapping used by GPT-2
	n := 0
	for b := 0; b < 256; b++ {
		if (b >= '!' && b <= '~') || (b >= '\xa1' && b <= '\xac') || (b >= '\xae' && b <= '\xff') {
			byteToUnicode[byte(b)] = rune(b)
			unicodeToByte[rune(b)] = byte(b)
		} else {
			byteToUnicode[byte(b)] = rune(256 + n)
			unicodeToByte[rune(256+n)] = byte(b)
			n++
		}
	}
}
