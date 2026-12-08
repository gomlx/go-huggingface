// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

// Package vits implements a pure-Go Hugging Face VitsTokenizer (used by Meta's MMS-TTS
// and other VITS text-to-speech checkpoints).
//
// It reads tokenizer_config.json and vocab.json directly from a *hub.Repo and has zero
// dependency on GoMLX or compute backends.
package vits

import (
	"encoding/json"
	"fmt"
	"sort"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/gomlx/go-huggingface/hub"
	"github.com/gomlx/go-huggingface/tokenizers/api"
	"github.com/pkg/errors"
)

// Romanizer converts non-Roman scripts into Romanized ASCII text (equivalent to uroman)
// for MMS-TTS languages with is_uroman=true (e.g., Korean, Chinese, Japanese).
type Romanizer interface {
	Romanize(text, language string) (string, error)
}

// Phonemizer converts text into phoneme sequences (equivalent to espeak-ng / phonemizer)
// for VITS models with phonemize=true (e.g., kakao-enterprise/vits-ljs).
type Phonemizer interface {
	Phonemize(text, language string) (string, error)
}

// VitsConfig holds the VITS-specific fields parsed from tokenizer_config.json.
type VitsConfig struct {
	Language  string `json:"language"`
	AddBlank  *bool  `json:"add_blank"`
	Normalize *bool  `json:"normalize"`
	Phonemize *bool  `json:"phonemize"`
	IsUroman  *bool  `json:"is_uroman"`
}

// Tokenizer implements api.Tokenizer for Hugging Face VitsTokenizer checkpoints.
type Tokenizer struct {
	apiConfig  *api.Config
	language   string
	addBlank   bool
	normalize  bool
	phonemize  bool
	isUroman   bool

	encoder        map[string]int
	decoder        map[int]string
	multiRuneKeys  []string // vocab keys with >1 rune, sorted longest-first
	padTokenID     int
	hasPadToken    bool
	unkTokenID     int
	hasUnkToken    bool

	options    api.EncodeOptions
	romanizer  Romanizer
	phonemizer Phonemizer
}

var _ api.Tokenizer = (*Tokenizer)(nil)

// New creates a VitsTokenizer from a Hugging Face *hub.Repo.
// It reads tokenizer_config.json (for VITS-specific flags) and vocab.json.
func New(config *api.Config, repo *hub.Repo) (api.Tokenizer, error) {
	vocabBytes, err := repo.ReadFile("vocab.json")
	if err != nil {
		return nil, errors.Wrap(err, "vits tokenizer: failed to read vocab.json")
	}
	var configBytes []byte
	if repo.HasFile("tokenizer_config.json") {
		configBytes, err = repo.ReadFile("tokenizer_config.json")
		if err != nil {
			return nil, errors.Wrap(err, "vits tokenizer: failed to read tokenizer_config.json")
		}
	}
	return NewFromContent(config, configBytes, vocabBytes)
}

// NewFromContent creates a VitsTokenizer directly from raw tokenizer_config.json and vocab.json bytes.
func NewFromContent(apiConfig *api.Config, tokenizerConfigJSON, vocabJSON []byte) (*Tokenizer, error) {
	var encoder map[string]int
	if err := json.Unmarshal(vocabJSON, &encoder); err != nil {
		return nil, errors.Wrap(err, "vits tokenizer: failed to parse vocab.json")
	}
	if len(encoder) == 0 {
		return nil, errors.New("vits tokenizer: vocab.json is empty")
	}

	// Defaults match Hugging Face VitsTokenizer.__init__.
	var vc VitsConfig
	if len(tokenizerConfigJSON) > 0 {
		if err := json.Unmarshal(tokenizerConfigJSON, &vc); err != nil {
			return nil, errors.Wrap(err, "vits tokenizer: failed to parse VITS fields from tokenizer_config.json")
		}
	}
	addBlank := true
	if vc.AddBlank != nil {
		addBlank = *vc.AddBlank
	}
	normalize := true
	if vc.Normalize != nil {
		normalize = *vc.Normalize
	}
	phonemize := true
	if vc.Phonemize != nil {
		phonemize = *vc.Phonemize
	}
	isUroman := false
	if vc.IsUroman != nil {
		isUroman = *vc.IsUroman
	}

	decoder := make(map[int]string, len(encoder))
	var multiRuneKeys []string
	for tok, id := range encoder {
		decoder[id] = tok
		if utf8.RuneCountInString(tok) > 1 {
			multiRuneKeys = append(multiRuneKeys, tok)
		}
	}
	sort.Slice(multiRuneKeys, func(i, j int) bool {
		ri, rj := utf8.RuneCountInString(multiRuneKeys[i]), utf8.RuneCountInString(multiRuneKeys[j])
		if ri != rj {
			return ri > rj
		}
		return multiRuneKeys[i] < multiRuneKeys[j]
	})

	t := &Tokenizer{
		apiConfig:     apiConfig,
		language:      vc.Language,
		addBlank:      addBlank,
		normalize:     normalize,
		phonemize:     phonemize,
		isUroman:      isUroman,
		encoder:       encoder,
		decoder:       decoder,
		multiRuneKeys: multiRuneKeys,
		options: api.EncodeOptions{
			AddSpecialTokens: true,
		},
	}

	// Resolve special tokens if present in vocab.
	if apiConfig != nil {
		if pad := apiConfig.PadToken.String(); pad != "" {
			if id, ok := encoder[pad]; ok {
				t.padTokenID = id
				t.hasPadToken = true
			}
		}
		if unk := apiConfig.UnkToken.String(); unk != "" {
			if id, ok := encoder[unk]; ok {
				t.unkTokenID = id
				t.hasUnkToken = true
			}
		}
	}
	if !t.hasPadToken {
		// In VITS/MMS-TTS, token ID 0 is the blank/pad token.
		if _, ok := decoder[0]; ok {
			t.padTokenID = 0
			t.hasPadToken = true
		}
	}

	return t, nil
}

// WithRomanizer attaches an optional Romanizer for languages with is_uroman=true.
func (t *Tokenizer) WithRomanizer(r Romanizer) *Tokenizer {
	t.romanizer = r
	return t
}

// WithPhonemizer attaches an optional Phonemizer for checkpoints with phonemize=true.
func (t *Tokenizer) WithPhonemizer(p Phonemizer) *Tokenizer {
	t.phonemizer = p
	return t
}

// Language returns the ISO language code from tokenizer_config.json (e.g., "eng").
func (t *Tokenizer) Language() string { return t.language }

// AddBlank reports whether blank token ID 0 is interspersed between adjacent tokens.
func (t *Tokenizer) AddBlank() bool { return t.addBlank }

// IsUroman reports whether non-Roman input text requires uroman romanization.
func (t *Tokenizer) IsUroman() bool { return t.isUroman }

// NeedsPhonemizer reports whether the checkpoint requires phonemization.
func (t *Tokenizer) NeedsPhonemizer() bool { return t.phonemize }

// Config returns the parsed Hugging Face tokenizer_config.json.
func (t *Tokenizer) Config() *api.Config { return t.apiConfig }

// VocabSize returns the number of entries in vocab.json.
func (t *Tokenizer) VocabSize() int { return len(t.encoder) }

// With configures encoding options.
func (t *Tokenizer) With(options api.EncodeOptions) error {
	t.options = options
	return nil
}

// SpecialTokenID returns the token ID for the requested special token.
func (t *Tokenizer) SpecialTokenID(token api.SpecialToken) (int, error) {
	switch token {
	case api.TokPad:
		if t.hasPadToken {
			return t.padTokenID, nil
		}
	case api.TokUnknown:
		if t.hasUnkToken {
			return t.unkTokenID, nil
		}
	}
	return 0, errors.Wrapf(api.ErrNotImplemented, "vits tokenizer: special token %s not present in vocabulary", token)
}

// Normalize applies VITS casing normalization, character preprocessing, and (when normalize=true
// and phonemize=false) filtering to characters present in the vocabulary.
func (t *Tokenizer) Normalize(text string) string {
	prepared, err := t.prepareText(text)
	if err != nil {
		return text
	}
	return prepared
}

// Encode converts text into token IDs (interspersing blank token 0 when add_blank=true).
func (t *Tokenizer) Encode(text string) []int {
	ids, _ := t.EncodeWithError(text)
	return ids
}

// EncodeWithError converts text into token IDs, returning an error if the checkpoint
// requires a Romanizer (is_uroman=true with non-ASCII input) or Phonemizer (phonemize=true)
// that has not been configured.
func (t *Tokenizer) EncodeWithError(text string) ([]int, error) {
	enc, err := t.encodeAnnotated(text, false, false)
	if err != nil {
		return nil, err
	}
	return enc.IDs, nil
}

// EncodeWithAnnotations returns token IDs along with requested byte spans and special token masks.
func (t *Tokenizer) EncodeWithAnnotations(text string) api.AnnotatedEncoding {
	enc, _ := t.encodeAnnotated(text, t.options.IncludeSpans, t.options.IncludeSpecialTokensMask)
	return enc
}

// Decode reconstructs a string from token IDs, stripping interspersed blank tokens when add_blank=true.
func (t *Tokenizer) Decode(ids []int) string {
	if len(ids) == 0 {
		return ""
	}
	step := 1
	start := 0
	if t.addBlank && len(ids) > 1 {
		start = 1
		step = 2
	}
	var b strings.Builder
	for i := start; i < len(ids); i += step {
		if tok, ok := t.decoder[ids[i]]; ok {
			b.WriteString(tok)
		}
	}
	return b.String()
}

func (t *Tokenizer) encodeAnnotated(text string, includeSpans, includeMask bool) (api.AnnotatedEncoding, error) {
	prepared, spans, err := t.prepareTextWithSpans(text, includeSpans)
	if err != nil {
		return api.AnnotatedEncoding{}, err
	}

	runes := []rune(prepared)
	rawIDs := make([]int, 0, len(runes))
	rawSpans := make([]api.TokenSpan, 0, len(runes))

	for i, r := range runes {
		tok := string(r)
		id, ok := t.encoder[tok]
		if !ok {
			if t.hasUnkToken {
				id = t.unkTokenID
			} else {
				continue
			}
		}
		rawIDs = append(rawIDs, id)
		if includeSpans && i < len(spans) {
			rawSpans = append(rawSpans, spans[i])
		}
	}

	var out api.AnnotatedEncoding
	if t.addBlank {
		total := len(rawIDs)*2 + 1
		out.IDs = make([]int, total)
		if includeSpans {
			out.Spans = make([]api.TokenSpan, total)
		}
		if includeMask {
			out.SpecialTokensMask = make([]int, total)
		}
		for i := range total {
			if i%2 == 0 {
				out.IDs[i] = 0
				if includeMask {
					out.SpecialTokensMask[i] = 1
				}
			} else {
				srcIdx := i / 2
				out.IDs[i] = rawIDs[srcIdx]
				if includeSpans && srcIdx < len(rawSpans) {
					out.Spans[i] = rawSpans[srcIdx]
				}
			}
		}
	} else {
		out.IDs = rawIDs
		if includeSpans {
			out.Spans = rawSpans
		}
		if includeMask {
			out.SpecialTokensMask = make([]int, len(rawIDs))
		}
	}

	if t.options.MaxLen > 0 && len(out.IDs) > t.options.MaxLen {
		out.IDs = out.IDs[:t.options.MaxLen]
		if includeSpans && len(out.Spans) > t.options.MaxLen {
			out.Spans = out.Spans[:t.options.MaxLen]
		}
		if includeMask && len(out.SpecialTokensMask) > t.options.MaxLen {
			out.SpecialTokensMask = out.SpecialTokensMask[:t.options.MaxLen]
		}
	}
	return out, nil
}

func (t *Tokenizer) prepareText(text string) (string, error) {
	s, _, err := t.prepareTextWithSpans(text, false)
	return s, err
}

func (t *Tokenizer) prepareTextWithSpans(text string, trackSpans bool) (string, []api.TokenSpan, error) {
	type charWithSpan struct {
		r    rune
		span api.TokenSpan
	}

	// Step 1: Casing normalization (preserve exact vocab matches verbatim, otherwise lowercase).
	var items []charWithSpan
	if t.normalize {
		items = make([]charWithSpan, 0, len(text))
		for pos := 0; pos < len(text); {
			matched := false
			for _, key := range t.multiRuneKeys {
				if strings.HasPrefix(text[pos:], key) {
					end := pos + len(key)
					for _, r := range key {
						items = append(items, charWithSpan{r: r, span: api.TokenSpan{Start: pos, End: end}})
					}
					pos = end
					matched = true
					break
				}
			}
			if matched {
				continue
			}
			r, size := utf8.DecodeRuneInString(text[pos:])
			if _, ok := t.encoder[text[pos:pos+size]]; !ok {
				r = unicode.ToLower(r)
			}
			items = append(items, charWithSpan{r: r, span: api.TokenSpan{Start: pos, End: pos + size}})
			pos += size
		}
	} else {
		items = make([]charWithSpan, 0, len(text))
		for pos := 0; pos < len(text); {
			r, size := utf8.DecodeRuneInString(text[pos:])
			items = append(items, charWithSpan{r: r, span: api.TokenSpan{Start: pos, End: pos + size}})
			pos += size
		}
	}

	// Step 2: Language-specific character preprocessing (mirrors VitsTokenizer._preprocess_char).
	if t.language == "ron" {
		for i := range items {
			if items[i].r == 'ț' {
				items[i].r = 'ţ'
			}
		}
	}

	buildString := func(cs []charWithSpan) string {
		var b strings.Builder
		b.Grow(len(cs))
		for _, c := range cs {
			b.WriteRune(c.r)
		}
		return b.String()
	}

	// Step 3: Optional uroman romanization when is_uroman=true and non-ASCII characters are present.
	if t.isUroman {
		s := buildString(items)
		if hasNonRomanCharacters(s) {
			if t.romanizer == nil {
				return "", nil, fmt.Errorf(
					"vits tokenizer (language=%q): input contains non-Roman characters and checkpoint requires uroman romanization; configure a Romanizer via WithRomanizer or pre-romanize the input text",
					t.language,
				)
			}
			romanized, err := t.romanizer.Romanize(s, t.language)
			if err != nil {
				return "", nil, errors.Wrapf(err, "vits tokenizer: romanization failed for language %q", t.language)
			}
			items = items[:0]
			for _, r := range romanized {
				items = append(items, charWithSpan{r: r})
			}
			trackSpans = false // spans no longer correspond 1-to-1 after external romanization
		}
	}

	// Step 4: Optional phonemization OR vocabulary character filtering + trim.
	if t.phonemize {
		if t.phonemizer == nil {
			return "", nil, fmt.Errorf(
				"vits tokenizer (language=%q): checkpoint requires phonemization (phonemize=true); configure a Phonemizer via WithPhonemizer",
				t.language,
			)
		}
		phonemized, err := t.phonemizer.Phonemize(buildString(items), t.language)
		if err != nil {
			return "", nil, errors.Wrapf(err, "vits tokenizer: phonemization failed for language %q", t.language)
		}
		phonemized = collapseSpaces(strings.TrimSpace(phonemized))
		return phonemized, nil, nil
	}

	if t.normalize {
		filtered := items[:0]
		for _, c := range items {
			if _, ok := t.encoder[string(c.r)]; ok {
				filtered = append(filtered, c)
			}
		}
		// Trim leading/trailing whitespace (mirrors Python .strip()).
		start := 0
		for start < len(filtered) && unicode.IsSpace(filtered[start].r) {
			start++
		}
		end := len(filtered)
		for end > start && unicode.IsSpace(filtered[end-1].r) {
			end--
		}
		items = filtered[start:end]
	}

	outStr := buildString(items)
	if !trackSpans {
		return outStr, nil, nil
	}
	spans := make([]api.TokenSpan, len(items))
	for i, c := range items {
		spans[i] = c.span
	}
	return outStr, spans, nil
}

func hasNonRomanCharacters(s string) bool {
	for _, r := range s {
		if r > 0x7F {
			return true
		}
	}
	return false
}

func collapseSpaces(s string) string {
	return strings.Join(strings.Fields(s), " ")
}
