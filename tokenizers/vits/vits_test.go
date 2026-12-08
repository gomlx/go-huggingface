// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package vits

import (
	"testing"

	"github.com/gomlx/go-huggingface/tokenizers/api"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

const mmsEngTokenizerConfig = `{
  "add_blank": true,
  "clean_up_tokenization_spaces": true,
  "is_uroman": false,
  "language": "eng",
  "normalize": true,
  "pad_token": "k",
  "phonemize": false,
  "tokenizer_class": "VitsTokenizer",
  "unk_token": "<unk>"
}`

const mmsEngVocab = `{
  " ": 19, "'": 1, "-": 14, "0": 23, "1": 15, "2": 28, "3": 11, "4": 27,
  "5": 35, "6": 36, "_": 30, "a": 26, "b": 24, "c": 12, "d": 5, "e": 7,
  "f": 20, "g": 37, "h": 6, "i": 18, "j": 16, "k": 0, "l": 21, "m": 17,
  "n": 29, "o": 22, "p": 13, "q": 34, "r": 25, "s": 8, "t": 33, "u": 4,
  "v": 32, "w": 9, "x": 31, "y": 3, "z": 2, "–": 10
}`

func TestVitsTokenizerMMSEng(t *testing.T) {
	apiCfg, err := api.ParseConfigContent([]byte(mmsEngTokenizerConfig))
	require.NoError(t, err)
	tok, err := NewFromContent(apiCfg, []byte(mmsEngTokenizerConfig), []byte(mmsEngVocab))
	require.NoError(t, err)

	assert.Equal(t, 38, tok.VocabSize())
	assert.Equal(t, "eng", tok.Language())
	assert.True(t, tok.AddBlank())
	assert.False(t, tok.IsUroman())
	assert.False(t, tok.NeedsPhonemizer())

	padID, err := tok.SpecialTokenID(api.TokPad)
	require.NoError(t, err)
	assert.Equal(t, 0, padID)

	// Punctuation (",", ".") stripped; uppercase lowercased; blank 0 interspersed.
	// "Hello, my dog is cute." -> "hello my dog is cute"
	assert.Equal(t, "hello my dog is cute", tok.Normalize("Hello, my dog is cute."))

	ids, err := tok.EncodeWithError("Hi!")
	require.NoError(t, err)
	// "h"=6, "i"=18 -> [0, 6, 0, 18, 0]
	assert.Equal(t, []int{0, 6, 0, 18, 0}, ids)
	assert.Equal(t, "hi", tok.Decode(ids))

	// Byte spans & special token masks
	require.NoError(t, tok.With(api.EncodeOptions{
		AddSpecialTokens:         true,
		IncludeSpans:             true,
		IncludeSpecialTokensMask: true,
	}))
	text := "Hi!"
	enc := tok.EncodeWithAnnotations(text)
	assert.Equal(t, []int{0, 6, 0, 18, 0}, enc.IDs)
	assert.Equal(t, []int{1, 0, 1, 0, 1}, enc.SpecialTokensMask)
	assert.Equal(t, "H", text[enc.Spans[1].Start:enc.Spans[1].End])
	assert.Equal(t, "i", text[enc.Spans[3].Start:enc.Spans[3].End])
}

type mockRomanizer struct{ out string }

func (m mockRomanizer) Romanize(text, lang string) (string, error) { return m.out, nil }

func TestVitsTokenizerUromanAndRomanian(t *testing.T) {
	// Romanian ț -> ţ preprocessing
	ronCfg := `{"add_blank": false, "is_uroman": false, "language": "ron", "normalize": true, "phonemize": false}`
	ronVocab := `{"ţ": 1, "a": 2}`
	tokRon, err := NewFromContent(nil, []byte(ronCfg), []byte(ronVocab))
	require.NoError(t, err)
	assert.Equal(t, []int{1, 2}, tokRon.Encode("ța"))

	// is_uroman=true returns an error on non-ASCII input unless a Romanizer is attached
	korCfg := `{"add_blank": true, "is_uroman": true, "language": "kor", "normalize": true, "phonemize": false}`
	korVocab := `{"u": 0, "a": 1, "n": 2}`
	tokKor, err := NewFromContent(nil, []byte(korCfg), []byte(korVocab))
	require.NoError(t, err)
	_, err = tokKor.EncodeWithError("안녕")
	assert.Error(t, err)

	// Works when Romanizer is configured
	tokKor.WithRomanizer(mockRomanizer{out: "an"})
	ids, err := tokKor.EncodeWithError("안녕")
	require.NoError(t, err)
	assert.Equal(t, []int{0, 1, 0, 2, 0}, ids)
}
