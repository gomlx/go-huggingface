package hftokenizer

import (
	"fmt"
	"testing"
	"unicode/utf8"

	"github.com/gomlx/go-huggingface/tokenizers/api"
)

// Test that TemplateProcessing post-processor adds [CLS] and [SEP] tokens.
func TestPostProcessor_TemplateProcessing(t *testing.T) {
	// WordPiece tokenizer with BERT-style TemplateProcessing post-processor
	bertTokenizerJSON := []byte(`{
		"version": "1.0",
		"added_tokens": [
			{"id": 0, "content": "[PAD]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
			{"id": 100, "content": "[UNK]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
			{"id": 101, "content": "[CLS]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
			{"id": 102, "content": "[SEP]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
		],
		"normalizer": {"type": "BertNormalizer", "lowercase": true},
		"pre_tokenizer": {"type": "BertPreTokenizer"},
		"post_processor": {
			"type": "TemplateProcessing",
			"single": [
				{"SpecialToken": {"id": "[CLS]", "type_id": 0}},
				{"Sequence": {"id": "A", "type_id": 0}},
				{"SpecialToken": {"id": "[SEP]", "type_id": 0}}
			],
			"pair": [
				{"SpecialToken": {"id": "[CLS]", "type_id": 0}},
				{"Sequence": {"id": "A", "type_id": 0}},
				{"SpecialToken": {"id": "[SEP]", "type_id": 0}},
				{"Sequence": {"id": "B", "type_id": 1}},
				{"SpecialToken": {"id": "[SEP]", "type_id": 1}}
			],
			"special_tokens": {
				"[CLS]": {"id": "[CLS]", "ids": [101], "tokens": ["[CLS]"]},
				"[SEP]": {"id": "[SEP]", "ids": [102], "tokens": ["[SEP]"]}
			}
		},
		"decoder": {"type": "WordPiece", "prefix": "##"},
		"model": {
			"type": "WordPiece",
			"unk_token": "[UNK]",
			"continuing_subword_prefix": "##",
			"max_input_chars_per_word": 100,
			"vocab": {
				"[PAD]": 0, "hello": 1, "world": 2, "test": 3,
				"[UNK]": 100, "[CLS]": 101, "[SEP]": 102
			}
		}
	}`)

	tok, err := NewFromContent(nil, bertTokenizerJSON)
	if err != nil {
		t.Fatalf("NewFromContent failed: %v", err)
	}

	tests := []struct {
		name    string
		input   string
		wantIDs []int
	}{
		{
			name:    "single word gets CLS and SEP",
			input:   "hello",
			wantIDs: []int{101, 1, 102}, // [CLS] hello [SEP]
		},
		{
			name:    "two words get CLS and SEP",
			input:   "hello world",
			wantIDs: []int{101, 1, 2, 102}, // [CLS] hello world [SEP]
		},
		{
			name:    "empty input gets only CLS and SEP",
			input:   "",
			wantIDs: []int{101, 102}, // [CLS] [SEP]
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := tok.Encode(tt.input)
			if !intSliceEqual(got, tt.wantIDs) {
				t.Errorf("Encode(%q) = %v, want %v", tt.input, got, tt.wantIDs)
			}
		})
	}
}

// Test that post-processor span tracking works correctly.
func TestPostProcessor_Spans(t *testing.T) {
	bertTokenizerJSON := []byte(`{
		"version": "1.0",
		"added_tokens": [
			{"id": 101, "content": "[CLS]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
			{"id": 102, "content": "[SEP]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
		],
		"normalizer": {"type": "BertNormalizer", "lowercase": true},
		"pre_tokenizer": {"type": "BertPreTokenizer"},
		"post_processor": {
			"type": "TemplateProcessing",
			"single": [
				{"SpecialToken": {"id": "[CLS]", "type_id": 0}},
				{"Sequence": {"id": "A", "type_id": 0}},
				{"SpecialToken": {"id": "[SEP]", "type_id": 0}}
			],
			"special_tokens": {
				"[CLS]": {"id": "[CLS]", "ids": [101], "tokens": ["[CLS]"]},
				"[SEP]": {"id": "[SEP]", "ids": [102], "tokens": ["[SEP]"]}
			}
		},
		"decoder": {"type": "WordPiece", "prefix": "##"},
		"model": {
			"type": "WordPiece",
			"unk_token": "",
			"continuing_subword_prefix": "##",
			"vocab": {"hello": 1, "world": 2, "[CLS]": 101, "[SEP]": 102}
		}
	}`)

	tok, err := NewFromContent(nil, bertTokenizerJSON)
	if err != nil {
		t.Fatalf("NewFromContent failed: %v", err)
	}
	tok.options.IncludeSpans = true

	result := tok.EncodeWithAnnotations("hello world")

	// Expect: [CLS] hello world [SEP]
	wantIDs := []int{101, 1, 2, 102}
	if !intSliceEqual(result.IDs, wantIDs) {
		t.Fatalf("IDs = %v, want %v", result.IDs, wantIDs)
	}

	// [CLS] and [SEP] spans should be {-1, -1} (synthetic tokens)
	if result.Spans[0].Start != -1 || result.Spans[0].End != -1 {
		t.Errorf("[CLS] span = %v, want {-1, -1}", result.Spans[0])
	}
	if result.Spans[3].Start != -1 || result.Spans[3].End != -1 {
		t.Errorf("[SEP] span = %v, want {-1, -1}", result.Spans[3])
	}

	// "hello" and "world" should have valid spans
	if result.Spans[1].Start != 0 || result.Spans[1].End != 5 {
		t.Errorf("hello span = %v, want {0, 5}", result.Spans[1])
	}
	if result.Spans[2].Start != 6 || result.Spans[2].End != 11 {
		t.Errorf("world span = %v, want {6, 11}", result.Spans[2])
	}
}

// Test that null post_processor doesn't add anything (existing behavior preserved).
func TestPostProcessor_Null(t *testing.T) {
	tok, err := NewFromContent(nil, testWordPieceTokenizerJSON)
	if err != nil {
		t.Fatalf("NewFromContent failed: %v", err)
	}

	// With null post_processor, no [CLS]/[SEP] should be added
	got := tok.Encode("hello world")
	want := []int{1, 2}
	if !intSliceEqual(got, want) {
		t.Errorf("Encode with null post_processor = %v, want %v", got, want)
	}
}

// Test BertProcessing post-processor (used by bert-base-uncased, etc.)
func TestPostProcessor_BertProcessing(t *testing.T) {
	bertTokenizerJSON := []byte(`{
		"version": "1.0",
		"added_tokens": [
			{"id": 101, "content": "[CLS]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
			{"id": 102, "content": "[SEP]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
		],
		"normalizer": {"type": "BertNormalizer", "lowercase": true},
		"pre_tokenizer": {"type": "BertPreTokenizer"},
		"post_processor": {
			"type": "BertProcessing",
			"sep": ["[SEP]", 102],
			"cls": ["[CLS]", 101]
		},
		"decoder": {"type": "WordPiece", "prefix": "##"},
		"model": {
			"type": "WordPiece",
			"unk_token": "",
			"continuing_subword_prefix": "##",
			"vocab": {"hello": 1, "world": 2, "[CLS]": 101, "[SEP]": 102}
		}
	}`)

	tok, err := NewFromContent(nil, bertTokenizerJSON)
	if err != nil {
		t.Fatalf("NewFromContent failed: %v", err)
	}

	got := tok.Encode("hello world")
	want := []int{101, 1, 2, 102} // [CLS] hello world [SEP]
	if !intSliceEqual(got, want) {
		t.Errorf("Encode = %v, want %v", got, want)
	}
}

// Test RobertaProcessing post-processor.
func TestPostProcessor_RobertaProcessing(t *testing.T) {
	robertaTokenizerJSON := []byte(`{
		"version": "1.0",
		"added_tokens": [
			{"id": 0, "content": "<s>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
			{"id": 2, "content": "</s>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
		],
		"normalizer": null,
		"pre_tokenizer": {"type": "Whitespace"},
		"post_processor": {
			"type": "RobertaProcessing",
			"sep": ["</s>", 2],
			"cls": ["<s>", 0]
		},
		"decoder": null,
		"model": {
			"type": "WordPiece",
			"unk_token": "",
			"continuing_subword_prefix": "##",
			"vocab": {"hello": 1, "world": 3, "<s>": 0, "</s>": 2}
		}
	}`)

	tok, err := NewFromContent(nil, robertaTokenizerJSON)
	if err != nil {
		t.Fatalf("NewFromContent failed: %v", err)
	}

	got := tok.Encode("hello world")
	want := []int{0, 1, 3, 2} // <s> hello world </s>
	if !intSliceEqual(got, want) {
		t.Errorf("Encode = %v, want %v", got, want)
	}
}

func TestPostProcessor_RobertaAndByteLevelSpans(t *testing.T) {
	// RoBERTa-style ByteLevel BPE vocabulary covering issue #91 ("I has three cats")
	// plus multi-byte UTF-8 ("café", "日"), multiple spaces, trailing spaces, and added tokens.
	buildJSON := func(ptAddPrefix, ptUseRegex bool, postProcessorJSON string) []byte {
		return []byte(fmt.Sprintf(`{
			"version": "1.0",
			"added_tokens": [
				{"id": 0, "content": "<s>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": true, "special": true},
				{"id": 2, "content": "</s>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": true, "special": true},
				{"id": 50264, "content": "<mask>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
			],
			"normalizer": null,
			"pre_tokenizer": {
				"type": "ByteLevel",
				"add_prefix_space": %t,
				"trim_offsets": true,
				"use_regex": %t
			},
			"post_processor": %s,
			"decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
			"model": {
				"type": "BPE",
				"vocab": {
					"<s>": 0, "</s>": 2, "<mask>": 50264,
					"I": 100, "Ġ": 1437, "ĠI": 38,
					"h": 10, "a": 11, "s": 12, "t": 13, "r": 14, "e": 15, "c": 16, "f": 17,
					"Ã": 18, "©": 19, "æ": 20, "Ĺ": 21, "¥": 22,
					"Ġh": 30, "Ġha": 31, "Ġhas": 34,
					"Ġt": 40, "Ġth": 41, "Ġthr": 42, "Ġthre": 43, "Ġthree": 130,
					"Ġc": 50, "Ġca": 51, "Ġcat": 52, "Ġcats": 10017,
					"Ã©": 60, "ca": 61, "caf": 62, "cafÃ©": 63,
					"Ġcaf": 64, "ĠcafÃ©": 65,
					"Ġæ": 70, "Ġa": 71, "aĠ": 72, "ĠaĠ": 73,
					"ĠĠ": 74, "ĠĠĠ": 75
				},
				"merges": [
					"Ġ I",
					"Ġ h", "Ġh a", "Ġha s",
					"Ġ t", "Ġt h", "Ġth r", "Ġthr e", "Ġthre e",
					"Ġ c", "Ġc a", "Ġca t", "Ġcat s",
					"Ã ©", "c a", "ca f", "caf Ã©",
					"Ġca f", "Ġcaf Ã©",
					"Ġ æ", "Ġ a", "a Ġ", "Ġa Ġ",
					"Ġ Ġ", "ĠĠ Ġ"
				]
			}
		}`, ptAddPrefix, ptUseRegex, postProcessorJSON))
	}

	robertaPP := func(trimOffsets, addPrefixSpace bool) string {
		return fmt.Sprintf(`{"type": "RobertaProcessing", "sep": ["</s>", 2], "cls": ["<s>", 0], "trim_offsets": %t, "add_prefix_space": %t}`, trimOffsets, addPrefixSpace)
	}
	byteLevelPP := func(trimOffsets, addPrefixSpace bool) string {
		return fmt.Sprintf(`{"type": "ByteLevel", "trim_offsets": %t, "add_prefix_space": %t, "use_regex": true}`, trimOffsets, addPrefixSpace)
	}
	templatePP := `{
		"type": "TemplateProcessing",
		"single": [
			{"SpecialToken": {"id": "<s>", "type_id": 0}},
			{"Sequence": {"id": "A", "type_id": 0}},
			{"SpecialToken": {"id": "</s>", "type_id": 0}}
		],
		"special_tokens": {
			"<s>": {"id": "<s>", "ids": [0], "tokens": ["<s>"]},
			"</s>": {"id": "</s>", "ids": [2], "tokens": ["</s>"]}
		}
	}`

	tests := []struct {
		name             string
		ptAddPrefix      bool
		ptUseRegex       bool
		ppJSON           string
		addSpecialTokens bool
		input            string
		wantIDs          []int
		wantSpans        []api.TokenSpan
		wantSpecialMask  []int
	}{
		{
			name:             "issue #91 RoBERTa add_prefix_space=false trim_offsets=true",
			ptAddPrefix:      false,
			ptUseRegex:       true,
			ppJSON:           robertaPP(true, false),
			addSpecialTokens: true,
			input:            "I has three cats",
			wantIDs:          []int{0, 100, 34, 130, 10017, 2},
			wantSpans:        []api.TokenSpan{{-1, -1}, {0, 1}, {2, 5}, {6, 11}, {12, 16}, {-1, -1}},
			wantSpecialMask:  []int{1, 0, 0, 0, 0, 1},
		},
		{
			name:             "issue #91 RoBERTa with AddSpecialTokens=false still trims offsets",
			ptAddPrefix:      false,
			ptUseRegex:       true,
			ppJSON:           robertaPP(true, false),
			addSpecialTokens: false,
			input:            "I has three cats",
			wantIDs:          []int{100, 34, 130, 10017},
			wantSpans:        []api.TokenSpan{{0, 1}, {2, 5}, {6, 11}, {12, 16}},
			wantSpecialMask:  []int{0, 0, 0, 0},
		},
		{
			name:             "RoBERTa trim_offsets=false keeps leading spaces without exceeding input length",
			ptAddPrefix:      false,
			ptUseRegex:       true,
			ppJSON:           robertaPP(false, false),
			addSpecialTokens: true,
			input:            "I has three cats",
			wantIDs:          []int{0, 100, 34, 130, 10017, 2},
			wantSpans:        []api.TokenSpan{{-1, -1}, {0, 1}, {1, 5}, {5, 11}, {11, 16}, {-1, -1}},
		},
		{
			name:             "No post_processor preserves raw byte spans even when pre_tokenizer has trim_offsets=true",
			ptAddPrefix:      false,
			ptUseRegex:       true,
			ppJSON:           `null`,
			addSpecialTokens: true,
			input:            "I has three cats",
			wantIDs:          []int{100, 34, 130, 10017},
			wantSpans:        []api.TokenSpan{{0, 1}, {1, 5}, {5, 11}, {11, 16}},
		},
		{
			name:             "RoBERTa leading spaces with add_prefix_space=false",
			ptAddPrefix:      false,
			ptUseRegex:       true,
			ppJSON:           robertaPP(true, false),
			addSpecialTokens: true,
			input:            "  I has",
			wantIDs:          []int{0, 1437, 38, 34, 2},
			wantSpans:        []api.TokenSpan{{-1, -1}, {1, 1}, {2, 3}, {4, 7}, {-1, -1}},
		},
		{
			name:             "RoBERTa add_prefix_space=true preserves first token span",
			ptAddPrefix:      true,
			ptUseRegex:       true,
			ppJSON:           robertaPP(true, true),
			addSpecialTokens: true,
			input:            "I has three cats",
			wantIDs:          []int{0, 38, 34, 130, 10017, 2},
			wantSpans:        []api.TokenSpan{{-1, -1}, {0, 1}, {2, 5}, {6, 11}, {12, 16}, {-1, -1}},
		},
		{
			name:             "RoBERTa add_prefix_space=true single space collapses to {0, 0}",
			ptAddPrefix:      true,
			ptUseRegex:       true,
			ppJSON:           robertaPP(true, true),
			addSpecialTokens: true,
			input:            " ",
			wantIDs:          []int{0, 1437, 2},
			wantSpans:        []api.TokenSpan{{-1, -1}, {0, 0}, {-1, -1}},
		},
		{
			name:             "RoBERTa multi-byte UTF-8 and split CJK rune",
			ptAddPrefix:      false,
			ptUseRegex:       true,
			ppJSON:           robertaPP(true, false),
			addSpecialTokens: true,
			input:            "I café 日",
			wantIDs:          []int{0, 100, 65, 70, 21, 22, 2},
			// "I"=[0,1), "café"=[2,7), "日"=[8,11) (all three split byte tokens map to the whole rune)
			wantSpans: []api.TokenSpan{{-1, -1}, {0, 1}, {2, 7}, {8, 11}, {8, 11}, {8, 11}, {-1, -1}},
		},
		{
			name:             "RoBERTa added token in middle of input",
			ptAddPrefix:      false,
			ptUseRegex:       true,
			ppJSON:           robertaPP(true, false),
			addSpecialTokens: true,
			input:            "I<mask> three cats",
			wantIDs:          []int{0, 100, 50264, 130, 10017, 2},
			wantSpans:        []api.TokenSpan{{-1, -1}, {0, 1}, {1, 7}, {8, 13}, {14, 18}, {-1, -1}},
		},
		{
			name:             "ByteLevel post_processor trims leading and trailing spaces",
			ptAddPrefix:      false,
			ptUseRegex:       false,
			ppJSON:           byteLevelPP(true, false),
			addSpecialTokens: true,
			input:            " a ",
			wantIDs:          []int{73}, // "ĠaĠ"
			wantSpans:        []api.TokenSpan{{1, 2}},
		},
		{
			name:             "ByteLevel post_processor all-spaces token collapses to end",
			ptAddPrefix:      false,
			ptUseRegex:       false,
			ppJSON:           byteLevelPP(true, true),
			addSpecialTokens: true,
			input:            "   ",
			wantIDs:          []int{75}, // "ĠĠĠ"
			wantSpans:        []api.TokenSpan{{3, 3}},
		},
		{
			name:             "Sequence(ByteLevel, TemplateProcessing) trims spans and adds special tokens",
			ptAddPrefix:      false,
			ptUseRegex:       true,
			ppJSON:           fmt.Sprintf(`{"type": "Sequence", "processors": [%s, %s]}`, byteLevelPP(true, false), templatePP),
			addSpecialTokens: true,
			input:            "I has three cats",
			wantIDs:          []int{0, 100, 34, 130, 10017, 2},
			wantSpans:        []api.TokenSpan{{-1, -1}, {0, 1}, {2, 5}, {6, 11}, {12, 16}, {-1, -1}},
			wantSpecialMask:  []int{1, 0, 0, 0, 0, 1},
		},
		{
			name:             "Sequence(TemplateProcessing, ByteLevel) preserves special token mask and trims spans",
			ptAddPrefix:      false,
			ptUseRegex:       true,
			ppJSON:           fmt.Sprintf(`{"type": "Sequence", "processors": [%s, %s]}`, templatePP, byteLevelPP(true, false)),
			addSpecialTokens: true,
			input:            "I has three cats",
			wantIDs:          []int{0, 100, 34, 130, 10017, 2},
			wantSpans:        []api.TokenSpan{{-1, -1}, {0, 1}, {2, 5}, {6, 11}, {12, 16}, {-1, -1}},
			wantSpecialMask:  []int{1, 0, 0, 0, 0, 1},
		},
		{
			name:             "Sequence(ByteLevel, TemplateProcessing) with AddSpecialTokens=false trims without adding specials",
			ptAddPrefix:      false,
			ptUseRegex:       true,
			ppJSON:           fmt.Sprintf(`{"type": "Sequence", "processors": [%s, %s]}`, byteLevelPP(true, false), templatePP),
			addSpecialTokens: false,
			input:            "I has three cats",
			wantIDs:          []int{100, 34, 130, 10017},
			wantSpans:        []api.TokenSpan{{0, 1}, {2, 5}, {6, 11}, {12, 16}},
			wantSpecialMask:  []int{0, 0, 0, 0},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			tok, err := NewFromContent(nil, buildJSON(tt.ptAddPrefix, tt.ptUseRegex, tt.ppJSON))
			if err != nil {
				t.Fatalf("NewFromContent failed: %v", err)
			}
			err = tok.With(api.EncodeOptions{
				AddSpecialTokens:         tt.addSpecialTokens,
				IncludeSpans:             true,
				IncludeSpecialTokensMask: tt.wantSpecialMask != nil,
			})
			if err != nil {
				t.Fatalf("With failed: %v", err)
			}

			got := tok.EncodeWithAnnotations(tt.input)
			if !intSliceEqual(got.IDs, tt.wantIDs) {
				t.Errorf("IDs = %v, want %v", got.IDs, tt.wantIDs)
			}
			if !spansEqual(got.Spans, tt.wantSpans) {
				t.Errorf("Spans = %v, want %v", got.Spans, tt.wantSpans)
			}
			if tt.wantSpecialMask != nil && !intSliceEqual(got.SpecialTokensMask, tt.wantSpecialMask) {
				t.Errorf("SpecialTokensMask = %v, want %v", got.SpecialTokensMask, tt.wantSpecialMask)
			}
			for i, s := range got.Spans {
				if s.Start == -1 && s.End == -1 {
					continue
				}
				if s.Start < 0 || s.End < s.Start || s.End > len(tt.input) {
					t.Errorf("span %d out of bounds: %v for input len %d", i, s, len(tt.input))
					continue
				}
				if !utf8.ValidString(tt.input[s.Start:s.End]) {
					t.Errorf("span %d %v slices invalid UTF-8: %q", i, s, tt.input[s.Start:s.End])
				}
			}
		})
	}
}
