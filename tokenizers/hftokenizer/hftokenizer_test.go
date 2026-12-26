package hftokenizer

import (
	"testing"

	"github.com/gomlx/go-huggingface/tokenizers/api"
)

// Test tokenizer.json content for a WordPiece model (BERT-style)
var testWordPieceTokenizerJSON = []byte(`{
  "version": "1.0",
  "truncation": null,
  "padding": null,
  "added_tokens": [
    {"id": 0, "content": "[PAD]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 100, "content": "[UNK]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 101, "content": "[CLS]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 102, "content": "[SEP]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 103, "content": "[MASK]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
  ],
  "normalizer": {
    "type": "BertNormalizer",
    "lowercase": true
  },
  "pre_tokenizer": {
    "type": "BertPreTokenizer"
  },
  "post_processor": null,
  "decoder": {
    "type": "WordPiece",
    "prefix": "##"
  },
  "model": {
    "type": "WordPiece",
    "unk_token": "[UNK]",
    "continuing_subword_prefix": "##",
    "max_input_chars_per_word": 100,
    "vocab": {
      "[PAD]": 0,
      "hello": 1,
      "world": 2,
      "test": 3,
      "##ing": 4,
      "##ed": 5,
      "[UNK]": 100,
      "[CLS]": 101,
      "[SEP]": 102,
      "[MASK]": 103,
      "the": 104,
      "a": 105,
      "is": 106,
      "this": 107
    }
  }
}`)

// Test tokenizer.json content for a BPE model (GPT-2-style)
var testBPETokenizerJSON = []byte(`{
  "version": "1.0",
  "truncation": null,
  "padding": null,
  "added_tokens": [
    {"id": 0, "content": "<|endoftext|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 1, "content": "<|padding|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
  ],
  "normalizer": null,
  "pre_tokenizer": {
    "type": "ByteLevel",
    "add_prefix_space": false
  },
  "post_processor": null,
  "decoder": {
    "type": "ByteLevel"
  },
  "model": {
    "type": "BPE",
    "unk_token": null,
    "vocab": {
      "hello": 2,
      "world": 3,
      "hel": 4,
      "lo": 5,
      "wor": 6,
      "ld": 7,
      "test": 8,
      " ": 9,
      "Ġhello": 10,
      "Ġworld": 11,
      "Ġtest": 12
    },
    "merges": [
      "h e",
      "l o",
      "w o",
      "r l",
      "he l",
      "hel lo",
      "wo r",
      "wor ld"
    ]
  }
}`)

func TestNewFromContent_WordPiece(t *testing.T) {
	tok, err := NewFromContent(nil, testWordPieceTokenizerJSON)
	if err != nil {
		t.Fatalf("NewFromContent failed: %v", err)
	}

	if tok.GetTokenizerType() != "WordPiece" {
		t.Errorf("expected type WordPiece, got %s", tok.GetTokenizerType())
	}
}

func TestNewFromContent_BPE(t *testing.T) {
	tok, err := NewFromContent(nil, testBPETokenizerJSON)
	if err != nil {
		t.Fatalf("NewFromContent failed: %v", err)
	}

	if tok.GetTokenizerType() != "BPE" {
		t.Errorf("expected type BPE, got %s", tok.GetTokenizerType())
	}
}

// Simple BPE tokenizer for testing merge logic (uses whitespace pre-tokenizer)
// Merges are applied in rank order (lower index = higher priority)
// "hello" merges: h+e->he, l+l->ll, he+ll->hell, hell+o->hello
// "world" merges: w+o->wo, r+l->rl, wo+rl->worl, worl+d->world
var testSimpleBPETokenizerJSON = []byte(`{
  "version": "1.0",
  "added_tokens": [
    {"id": 0, "content": "<unk>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
  ],
  "normalizer": null,
  "pre_tokenizer": {
    "type": "Whitespace"
  },
  "decoder": {
    "type": "BPEDecoder"
  },
  "model": {
    "type": "BPE",
    "unk_token": "<unk>",
    "vocab": {
      "<unk>": 0,
      "h": 1,
      "e": 2,
      "l": 3,
      "o": 4,
      "w": 5,
      "r": 6,
      "d": 7,
      "he": 8,
      "ll": 9,
      "rl": 10,
      "hell": 11,
      "hello": 12,
      "wo": 13,
      "worl": 14,
      "world": 15
    },
    "merges": [
      "h e",
      "l l",
      "r l",
      "he ll",
      "hell o",
      "w o",
      "wo rl",
      "worl d"
    ]
  }
}`)

// Test tokenizer.json content for a Unigram model (PEGASUS-style)
// Note: Unigram vocab is an array of [token, score] pairs where:
// - score is the log probability (float)
// - ID is the array index (not the score!)
var testUnigramTokenizerJSON = []byte(`{
  "version": "1.0",
  "truncation": null,
  "padding": null,
  "added_tokens": [
    {"id": 0, "content": "<pad>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 1, "content": "</s>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 2, "content": "<unk>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
  ],
  "normalizer": null,
  "pre_tokenizer": {
    "type": "Metaspace",
    "add_prefix_space": true
  },
  "post_processor": null,
  "decoder": {
    "type": "Metaspace"
  },
  "model": {
    "type": "Unigram",
    "unk_token": "<unk>",
    "vocab": [
      ["<pad>", 0.0],
      ["</s>", 0.0],
      ["<unk>", 0.0],
      ["▁hello", -5.5],
      ["▁world", -5.8],
      ["▁test", -6.2],
      ["▁", -2.1],
      ["hello", -7.5],
      ["world", -7.8],
      ["test", -8.2],
      ["ing", -4.5],
      ["▁the", -3.2]
    ]
  }
}`)

func TestNewFromContent_Unigram(t *testing.T) {
	tok, err := NewFromContent(nil, testUnigramTokenizerJSON)
	if err != nil {
		t.Fatalf("NewFromContent failed: %v", err)
	}

	if tok.GetTokenizerType() != "Unigram" {
		t.Errorf("expected type Unigram, got %s", tok.GetTokenizerType())
	}
}

// TestUnigram_VocabParsing verifies that Unigram vocab arrays are parsed correctly.
// The second element is a score (log probability), NOT the ID.
// The ID should be the array index.
func TestUnigram_VocabParsing(t *testing.T) {
	tok, err := NewFromContent(nil, testUnigramTokenizerJSON)
	if err != nil {
		t.Fatalf("NewFromContent failed: %v", err)
	}

	// Verify that tokens have the correct IDs (array index, not score)
	tests := []struct {
		token  string
		wantID int
	}{
		{"<pad>", 0},  // index 0, score 0.0
		{"</s>", 1},   // index 1, score 0.0
		{"<unk>", 2},  // index 2, score 0.0
		{"▁hello", 3}, // index 3, score -5.5
		{"▁world", 4}, // index 4, score -5.8
		{"▁test", 5},  // index 5, score -6.2
		{"▁", 6},      // index 6, score -2.1
		{"hello", 7},  // index 7, score -7.5
		{"world", 8},  // index 8, score -7.8
		{"test", 9},   // index 9, score -8.2
		{"ing", 10},   // index 10, score -4.5
		{"▁the", 11},  // index 11, score -3.2
	}

	for _, tt := range tests {
		t.Run(tt.token, func(t *testing.T) {
			gotID, ok := tok.TokenToID(tt.token)
			if !ok {
				t.Errorf("TokenToID(%q): token not found", tt.token)
				return
			}
			if gotID != tt.wantID {
				t.Errorf("TokenToID(%q) = %d, want %d", tt.token, gotID, tt.wantID)
			}
			// Also verify reverse lookup
			gotToken, ok := tok.IDToToken(tt.wantID)
			if !ok {
				t.Errorf("IDToToken(%d): ID not found", tt.wantID)
				return
			}
			if gotToken != tt.token {
				t.Errorf("IDToToken(%d) = %q, want %q", tt.wantID, gotToken, tt.token)
			}
		})
	}
}

func TestUnigram_Encode(t *testing.T) {
	tok, err := NewFromContent(nil, testUnigramTokenizerJSON)
	if err != nil {
		t.Fatalf("NewFromContent failed: %v", err)
	}

	tests := []struct {
		name  string
		input string
		want  []int
	}{
		{
			name:  "single word hello",
			input: "hello",
			want:  []int{3}, // "▁hello" (metaspace adds prefix)
		},
		{
			name:  "single word world",
			input: "world",
			want:  []int{4}, // "▁world"
		},
		{
			name:  "two words",
			input: "hello world",
			want:  []int{3, 4}, // "▁hello" + "▁world"
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := tok.Encode(tt.input)
			if !intSliceEqual(got, tt.want) {
				t.Errorf("Encode(%q) = %v, want %v", tt.input, got, tt.want)
			}
		})
	}
}

func TestUnigram_Decode(t *testing.T) {
	tok, err := NewFromContent(nil, testUnigramTokenizerJSON)
	if err != nil {
		t.Fatalf("NewFromContent failed: %v", err)
	}

	tests := []struct {
		name  string
		input []int
		want  string
	}{
		{
			name:  "single token hello",
			input: []int{3}, // "▁hello"
			want:  "hello",
		},
		{
			name:  "single token world",
			input: []int{4}, // "▁world"
			want:  "world",
		},
		{
			name:  "multiple tokens",
			input: []int{3, 4}, // "▁hello" + "▁world"
			want:  "hello world",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := tok.Decode(tt.input)
			if got != tt.want {
				t.Errorf("Decode(%v) = %q, want %q", tt.input, got, tt.want)
			}
		})
	}
}

func TestBPE_Encode(t *testing.T) {
	tok, err := NewFromContent(nil, testSimpleBPETokenizerJSON)
	if err != nil {
		t.Fatalf("NewFromContent failed: %v", err)
	}

	tests := []struct {
		name  string
		input string
		want  []int
	}{
		{
			name:  "single word hello",
			input: "hello",
			want:  []int{12}, // "hello" after merges: h+e->he, l+l->ll, he+ll->hell, hell+o->hello
		},
		{
			name:  "single word world",
			input: "world",
			want:  []int{15}, // "world" after merges: w+o->wo, r+l->rl, wo+rl->worl, worl+d->world
		},
		{
			name:  "two words",
			input: "hello world",
			want:  []int{12, 15}, // both words merge fully
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := tok.Encode(tt.input)
			if !intSliceEqual(got, tt.want) {
				t.Errorf("Encode(%q) = %v, want %v", tt.input, got, tt.want)
			}
		})
	}
}

func TestBPE_Decode(t *testing.T) {
	tok, err := NewFromContent(nil, testSimpleBPETokenizerJSON)
	if err != nil {
		t.Fatalf("NewFromContent failed: %v", err)
	}

	tests := []struct {
		name  string
		input []int
		want  string
	}{
		{
			name:  "single token hello",
			input: []int{12},
			want:  "hello",
		},
		{
			name:  "single token world",
			input: []int{15},
			want:  "world",
		},
		{
			name:  "multiple tokens",
			input: []int{12, 15},
			want:  "helloworld", // BPE decoder joins without spaces
		},
		{
			name:  "subword tokens",
			input: []int{8, 9, 4}, // "he" + "ll" + "o"
			want:  "hello",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := tok.Decode(tt.input)
			if got != tt.want {
				t.Errorf("Decode(%v) = %q, want %q", tt.input, got, tt.want)
			}
		})
	}
}

func TestBPE_PartialMerge(t *testing.T) {
	// Test that partial merges work correctly
	tok, err := NewFromContent(nil, testSimpleBPETokenizerJSON)
	if err != nil {
		t.Fatalf("NewFromContent failed: %v", err)
	}

	// "helloworld" without space - should be two separate words from pre-tokenizer
	// but as one word, BPE should handle it
	ids := tok.Encode("helloworld")
	decoded := tok.Decode(ids)

	// Encode then decode should give us back the original
	if decoded != "helloworld" {
		t.Errorf("round-trip failed: got %q, want %q", decoded, "helloworld")
	}
}

// Test tokenizer.json with BPE merges in array format (like embeddinggemma)
var testArrayMergesBPETokenizerJSON = []byte(`{
  "version": "1.0",
  "truncation": null,
  "padding": null,
  "added_tokens": [],
  "normalizer": null,
  "pre_tokenizer": {"type": "Whitespace"},
  "post_processor": null,
  "decoder": null,
  "model": {
    "type": "BPE",
    "vocab": {
      "h": 0, "e": 1, "l": 2, "o": 3, "w": 4, "r": 5, "d": 6,
      "he": 7, "ll": 8, "rl": 9, "hell": 10, "hello": 11,
      "wo": 12, "worl": 13, "world": 14
    },
    "merges": [
      ["h", "e"],
      ["l", "l"],
      ["r", "l"],
      ["he", "ll"],
      ["hell", "o"],
      ["w", "o"],
      ["wo", "rl"],
      ["worl", "d"]
    ]
  }
}`)

func TestBPE_ArrayFormatMerges(t *testing.T) {
	// Test that array-format merges (like embeddinggemma uses) are parsed correctly
	tok, err := NewFromContent(nil, testArrayMergesBPETokenizerJSON)
	if err != nil {
		t.Fatalf("NewFromContent failed: %v", err)
	}

	if tok.GetTokenizerType() != "BPE" {
		t.Errorf("expected type BPE, got %s", tok.GetTokenizerType())
	}

	// Test encoding works
	tests := []struct {
		name  string
		input string
		want  []int
	}{
		{
			name:  "hello",
			input: "hello",
			want:  []int{11}, // fully merged
		},
		{
			name:  "world",
			input: "world",
			want:  []int{14}, // fully merged
		},
		{
			name:  "hello world",
			input: "hello world",
			want:  []int{11, 14}, // two separate tokens
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := tok.Encode(tt.input)
			if len(got) != len(tt.want) {
				t.Errorf("Encode(%q) got %v, want %v", tt.input, got, tt.want)
				return
			}
			for i := range got {
				if got[i] != tt.want[i] {
					t.Errorf("Encode(%q) got %v, want %v", tt.input, got, tt.want)
					return
				}
			}
		})
	}

	// Test decode works
	decoded := tok.Decode([]int{11, 14})
	if decoded != "hello world" {
		t.Errorf("Decode([11, 14]) = %q, want %q", decoded, "hello world")
	}
}

func TestWordPiece_Encode(t *testing.T) {
	tok, err := NewFromContent(nil, testWordPieceTokenizerJSON)
	if err != nil {
		t.Fatalf("NewFromContent failed: %v", err)
	}

	tests := []struct {
		name  string
		input string
		want  []int
	}{
		{
			name:  "single word in vocab",
			input: "hello",
			want:  []int{1},
		},
		{
			name:  "multiple words",
			input: "hello world",
			want:  []int{1, 2},
		},
		{
			name:  "word with subword",
			input: "testing",
			want:  []int{3, 4}, // test + ##ing
		},
		{
			name:  "the",
			input: "the",
			want:  []int{104},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := tok.Encode(tt.input)
			if !intSliceEqual(got, tt.want) {
				t.Errorf("Encode(%q) = %v, want %v", tt.input, got, tt.want)
			}
		})
	}
}

func TestWordPiece_Decode(t *testing.T) {
	tok, err := NewFromContent(nil, testWordPieceTokenizerJSON)
	if err != nil {
		t.Fatalf("NewFromContent failed: %v", err)
	}

	tests := []struct {
		name  string
		input []int
		want  string
	}{
		{
			name:  "single word",
			input: []int{1},
			want:  "hello",
		},
		{
			name:  "multiple words",
			input: []int{1, 2},
			want:  "hello world",
		},
		{
			name:  "word with subword",
			input: []int{3, 4},
			want:  "testing",
		},
		{
			name:  "leading continuation subword keeps prefix",
			input: []int{4},
			want:  "##ing",
		},
		{
			name:  "consecutive continuation subwords keep first prefix only",
			input: []int{4, 5},
			want:  "##inged",
		},
		{
			name:  "leading continuation subword followed by regular word",
			input: []int{4, 1},
			want:  "##ing hello",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := tok.Decode(tt.input)
			if got != tt.want {
				t.Errorf("Decode(%v) = %q, want %q", tt.input, got, tt.want)
			}
		})
	}
}

func TestWordPiece_SpecialTokenID(t *testing.T) {
	tok, err := NewFromContent(nil, testWordPieceTokenizerJSON)
	if err != nil {
		t.Fatalf("NewFromContent failed: %v", err)
	}

	tests := []struct {
		name    string
		token   api.SpecialToken
		want    int
		wantErr bool
	}{
		{
			name:    "unknown token",
			token:   api.TokUnknown,
			want:    100,
			wantErr: false,
		},
		{
			name:    "pad token",
			token:   api.TokPad,
			want:    0,
			wantErr: false,
		},
		{
			name:    "mask token",
			token:   api.TokMask,
			want:    103,
			wantErr: false,
		},
		{
			name:    "cls/bos token",
			token:   api.TokBeginningOfSentence,
			want:    101, // Falls back to CLS
			wantErr: false,
		},
		{
			name:    "sep/eos token",
			token:   api.TokEndOfSentence,
			want:    102, // Falls back to SEP
			wantErr: false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := tok.SpecialTokenID(tt.token)
			if (err != nil) != tt.wantErr {
				t.Errorf("SpecialTokenID(%v) error = %v, wantErr %v", tt.token, err, tt.wantErr)
				return
			}
			if got != tt.want {
				t.Errorf("SpecialTokenID(%v) = %v, want %v", tt.token, got, tt.want)
			}
		})
	}
}

func TestWordPiece_VocabSize(t *testing.T) {
	tok, err := NewFromContent(nil, testWordPieceTokenizerJSON)
	if err != nil {
		t.Fatalf("NewFromContent failed: %v", err)
	}

	// Vocab has 13 entries, plus 5 added tokens
	// But some added tokens overlap with vocab, so we get unique count
	size := tok.VocabSize()
	if size < 13 {
		t.Errorf("VocabSize() = %d, want >= 13", size)
	}
}

func TestTokenToID_IDToToken(t *testing.T) {
	tok, err := NewFromContent(nil, testWordPieceTokenizerJSON)
	if err != nil {
		t.Fatalf("NewFromContent failed: %v", err)
	}

	// Test TokenToID
	id, ok := tok.TokenToID("hello")
	if !ok {
		t.Error("TokenToID(hello) not found")
	}
	if id != 1 {
		t.Errorf("TokenToID(hello) = %d, want 1", id)
	}

	// Test IDToToken
	token, ok := tok.IDToToken(1)
	if !ok {
		t.Error("IDToToken(1) not found")
	}
	if token != "hello" {
		t.Errorf("IDToToken(1) = %q, want hello", token)
	}

	// Test added token
	id, ok = tok.TokenToID("[CLS]")
	if !ok {
		t.Error("TokenToID([CLS]) not found")
	}
	if id != 101 {
		t.Errorf("TokenToID([CLS]) = %d, want 101", id)
	}
}

func TestGetVocab(t *testing.T) {
	tok, err := NewFromContent(nil, testWordPieceTokenizerJSON)
	if err != nil {
		t.Fatalf("NewFromContent failed: %v", err)
	}

	vocab := tok.GetVocab()

	// Check some expected entries
	if vocab["hello"] != 1 {
		t.Errorf("vocab[hello] = %d, want 1", vocab["hello"])
	}
	if vocab["[CLS]"] != 101 {
		t.Errorf("vocab[[CLS]] = %d, want 101", vocab["[CLS]"])
	}
}

func TestAddedTokensList(t *testing.T) {
	tok, err := NewFromContent(nil, testWordPieceTokenizerJSON)
	if err != nil {
		t.Fatalf("NewFromContent failed: %v", err)
	}

	added := tok.AddedTokensList()
	if len(added) != 5 {
		t.Errorf("AddedTokensList() length = %d, want 5", len(added))
	}

	// Should be sorted by ID
	for i := 1; i < len(added); i++ {
		if added[i-1].ID > added[i].ID {
			t.Error("AddedTokensList() not sorted by ID")
			break
		}
	}
}


func TestInvalidJSON(t *testing.T) {
	_, err := NewFromContent(nil, []byte("not valid json"))
	if err == nil {
		t.Error("expected error for invalid JSON")
	}
}

func TestEmptyVocab(t *testing.T) {
	emptyVocabJSON := []byte(`{
		"model": {
			"type": "WordPiece",
			"vocab": {},
			"unk_token": "[UNK]"
		}
	}`)

	tok, err := NewFromContent(nil, emptyVocabJSON)
	if err != nil {
		t.Fatalf("NewFromContent failed: %v", err)
	}

	// Encoding unknown text should return empty (no unk token defined)
	ids := tok.Encode("hello")
	if len(ids) != 0 {
		t.Errorf("Encode() with empty vocab = %v, want empty", ids)
	}
}


// Tests for EncodeWithAnnotations

func TestWordPiece_EncodeWithAnnotations(t *testing.T) {
	tok, err := NewFromContent(nil, testWordPieceTokenizerJSON)
	if err != nil {
		t.Fatalf("NewFromContent failed: %v", err)
	}
	tok.options.IncludeSpans = true

	tests := []struct {
		name      string
		input     string
		wantIDs   []int
		wantSpans []api.TokenSpan
	}{
		{
			name:      "single word",
			input:     "hello",
			wantIDs:   []int{1},
			wantSpans: []api.TokenSpan{{Start: 0, End: 5}},
		},
		{
			name:      "two words",
			input:     "hello world",
			wantIDs:   []int{1, 2},
			wantSpans: []api.TokenSpan{{Start: 0, End: 5}, {Start: 6, End: 11}},
		},
		{
			name:      "word with subword",
			input:     "testing",
			wantIDs:   []int{3, 4}, // test + ##ing
			wantSpans: []api.TokenSpan{{Start: 0, End: 4}, {Start: 4, End: 7}},
		},
		{
			name:      "sentence",
			input:     "this is a test",
			wantIDs:   []int{107, 106, 105, 3},
			wantSpans: []api.TokenSpan{{Start: 0, End: 4}, {Start: 5, End: 7}, {Start: 8, End: 9}, {Start: 10, End: 14}},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result := tok.EncodeWithAnnotations(tt.input)
			if !intSliceEqual(result.IDs, tt.wantIDs) {
				t.Errorf("EncodeWithSpans(%q).IDs = %v, want %v", tt.input, result.IDs, tt.wantIDs)
			}
			if !spansEqual(result.Spans, tt.wantSpans) {
				t.Errorf("EncodeWithSpans(%q).Spans = %v, want %v", tt.input, result.Spans, tt.wantSpans)
			}
			// Verify offsets point to correct text
			for i, off := range result.Spans {
				if off.Start >= 0 && off.End <= len(tt.input) {
					substr := tt.input[off.Start:off.End]
					t.Logf("Token %d: ID=%d, offset=[%d,%d], text=%q", i, result.IDs[i], off.Start, off.End, substr)
				}
			}
		})
	}
}

func TestBPE_EncodeWithAnnotations(t *testing.T) {
	tok, err := NewFromContent(nil, testSimpleBPETokenizerJSON)
	if err != nil {
		t.Fatalf("NewFromContent failed: %v", err)
	}
	tok.options.IncludeSpans = true

	tests := []struct {
		name      string
		input     string
		wantIDs   []int
		wantSpans []api.TokenSpan
	}{
		{
			name:      "single word hello",
			input:     "hello",
			wantIDs:   []int{12},
			wantSpans: []api.TokenSpan{{Start: 0, End: 5}},
		},
		{
			name:      "single word world",
			input:     "world",
			wantIDs:   []int{15},
			wantSpans: []api.TokenSpan{{Start: 0, End: 5}},
		},
		{
			name:      "two words",
			input:     "hello world",
			wantIDs:   []int{12, 15},
			wantSpans: []api.TokenSpan{{Start: 0, End: 5}, {Start: 6, End: 11}},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result := tok.EncodeWithAnnotations(tt.input)
			if !intSliceEqual(result.IDs, tt.wantIDs) {
				t.Errorf("EncodeWithSpans(%q).IDs = %v, want %v", tt.input, result.IDs, tt.wantIDs)
			}
			if !spansEqual(result.Spans, tt.wantSpans) {
				t.Errorf("EncodeWithSpans(%q).Spans = %v, want %v", tt.input, result.Spans, tt.wantSpans)
			}
			// Verify offsets point to correct text
			for i, off := range result.Spans {
				if off.Start >= 0 && off.End <= len(tt.input) {
					substr := tt.input[off.Start:off.End]
					t.Logf("Token %d: ID=%d, offset=[%d,%d], text=%q", i, result.IDs[i], off.Start, off.End, substr)
				}
			}
		})
	}
}

func TestEncodeWithAnnotations_Unicode(t *testing.T) {
	// Test with a simple tokenizer that handles unicode
	unicodeTokenizerJSON := []byte(`{
		"normalizer": null,
		"pre_tokenizer": {"type": "Whitespace"},
		"model": {
			"type": "WordPiece",
			"vocab": {
				"hello": 1,
				"世界": 2,
				"日本": 3,
				"café": 4,
				"test": 5
			},
			"unk_token": "",
			"continuing_subword_prefix": "##"
		}
	}`)

	tok, err := NewFromContent(nil, unicodeTokenizerJSON)
	if err != nil {
		t.Fatalf("NewFromContent failed: %v", err)
	}
	tok.options.IncludeSpans = true

	tests := []struct {
		name      string
		input     string
		wantIDs   []int
		checkSpan bool
	}{
		{
			name:      "mixed ascii and unicode",
			input:     "hello 世界",
			wantIDs:   []int{1, 2},
			checkSpan: true,
		},
		{
			name:      "unicode only",
			input:     "日本",
			wantIDs:   []int{3},
			checkSpan: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result := tok.EncodeWithAnnotations(tt.input)
			if !intSliceEqual(result.IDs, tt.wantIDs) {
				t.Errorf("EncodeWithSpans(%q).IDs = %v, want %v", tt.input, result.IDs, tt.wantIDs)
			}
			if tt.checkSpan {
				// Verify offsets are valid
				if len(result.Spans) != len(result.IDs) {
					t.Errorf("len(Spans)=%d != len(IDs)=%d", len(result.Spans), len(result.IDs))
				}
				for i, off := range result.Spans {
					if off.Start < 0 || off.End > len(tt.input) || off.Start > off.End {
						t.Errorf("Invalid offset at %d: [%d, %d] for input length %d", i, off.Start, off.End, len(tt.input))
					} else {
						substr := tt.input[off.Start:off.End]
						t.Logf("Token %d: ID=%d, offset=[%d,%d], text=%q", i, result.IDs[i], off.Start, off.End, substr)
					}
				}
			}
		})
	}
}

func TestEncodeWithAnnotations_Punctuation(t *testing.T) {
	tok, err := NewFromContent(nil, testWordPieceTokenizerJSON)
	if err != nil {
		t.Fatalf("NewFromContent failed: %v", err)
	}
	tok.options.IncludeSpans = true

	// Test that punctuation gets its own offset
	input := "hello, world!"
	result := tok.EncodeWithAnnotations(input)

	// Verify we get some offsets
	if len(result.Spans) == 0 {
		t.Fatal("Expected some offsets")
	}

	// Check that offsets are valid and non-overlapping
	for i, off := range result.Spans {
		if off.Start < 0 || off.End > len(input) {
			t.Errorf("Span %d out of bounds: [%d, %d]", i, off.Start, off.End)
		}
		if off.Start > off.End {
			t.Errorf("Invalid offset %d: start > end: [%d, %d]", i, off.Start, off.End)
		}
		// Log for debugging
		if off.Start < off.End {
			t.Logf("Token %d: ID=%d, offset=[%d,%d], text=%q", i, result.IDs[i], off.Start, off.End, input[off.Start:off.End])
		}
	}
}

func TestEncodeWithAnnotations_EmptyString(t *testing.T) {
	tok, err := NewFromContent(nil, testWordPieceTokenizerJSON)
	if err != nil {
		t.Fatalf("NewFromContent failed: %v", err)
	}
	tok.options.IncludeSpans = true

	result := tok.EncodeWithAnnotations("")
	if len(result.IDs) != 0 {
		t.Errorf("Expected empty IDs for empty input, got %v", result.IDs)
	}
	if len(result.Spans) != 0 {
		t.Errorf("Expected empty offsets for empty input, got %v", result.Spans)
	}
}

func TestEncodeWithAnnotations_MatchesEncode(t *testing.T) {
	tok, err := NewFromContent(nil, testWordPieceTokenizerJSON)
	if err != nil {
		t.Fatalf("NewFromContent failed: %v", err)
	}

	inputs := []string{
		"hello",
		"hello world",
		"testing",
		"this is a test",
		"hello, world!",
	}

	for _, input := range inputs {
		t.Run(input, func(t *testing.T) {
			ids := tok.Encode(input)
			result := tok.EncodeWithAnnotations(input)
			if !intSliceEqual(ids, result.IDs) {
				t.Errorf("Encode(%q) = %v, EncodeWithAnnotations(%q).IDs = %v", input, ids, input, result.IDs)
			}
		})
	}
}

func spansEqual(a, b []api.TokenSpan) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i].Start != b[i].Start || a[i].End != b[i].End {
			return false
		}
	}
	return true
}

// Helper functions

func intSliceEqual(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// Test that special/added tokens in the input are recognized as single tokens
// rather than being split by pre-tokenization (e.g., <bos> → "<", "bos", ">").
func TestEncodeSpecialTokens(t *testing.T) {
	// Tokenizer with special tokens similar to Gemma/LLaMA style
	specialTokenizerJSON := []byte(`{
		"version": "1.0",
		"added_tokens": [
			{"id": 0, "content": "<pad>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
			{"id": 1, "content": "<bos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
			{"id": 2, "content": "<eos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
			{"id": 3, "content": "<start_of_turn>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
			{"id": 4, "content": "<end_of_turn>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
		],
		"normalizer": null,
		"pre_tokenizer": {"type": "Whitespace"},
		"decoder": null,
		"model": {
			"type": "WordPiece",
			"unk_token": "",
			"continuing_subword_prefix": "##",
			"vocab": {
				"<pad>": 0,
				"<bos>": 1,
				"<eos>": 2,
				"<start_of_turn>": 3,
				"<end_of_turn>": 4,
				"hello": 10,
				"world": 11,
				"user": 12,
				"model": 13
			}
		}
	}`)

	tok, err := NewFromContent(nil, specialTokenizerJSON)
	if err != nil {
		t.Fatalf("NewFromContent failed: %v", err)
	}

	tests := []struct {
		name    string
		input   string
		wantIDs []int
	}{
		{
			name:    "bos token alone",
			input:   "<bos>",
			wantIDs: []int{1},
		},
		{
			name:    "bos then text",
			input:   "<bos>hello",
			wantIDs: []int{1, 10},
		},
		{
			name:    "chat template style",
			input:   "<bos><start_of_turn>user\nhello world<end_of_turn>\n<start_of_turn>model\n",
			wantIDs: []int{1, 3, 12, 10, 11, 4, 3, 13},
		},
		{
			name:    "multiple special tokens",
			input:   "<bos><eos>",
			wantIDs: []int{1, 2},
		},
		{
			name:    "special token with surrounding text",
			input:   "hello<eos>world",
			wantIDs: []int{10, 2, 11},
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

// Test that multi-byte Unicode characters adjacent to special tokens don't
// cause mid-rune matching issues.
func TestEncodeSpecialTokens_Unicode(t *testing.T) {
	specialTokenizerJSON := []byte(`{
		"version": "1.0",
		"added_tokens": [
			{"id": 1, "content": "<eos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
		],
		"normalizer": null,
		"pre_tokenizer": {"type": "Whitespace"},
		"decoder": null,
		"model": {
			"type": "WordPiece",
			"unk_token": "",
			"continuing_subword_prefix": "##",
			"vocab": {
				"<eos>": 1,
				"日本": 10,
				"世界": 11
			}
		}
	}`)

	tok, err := NewFromContent(nil, specialTokenizerJSON)
	if err != nil {
		t.Fatalf("NewFromContent failed: %v", err)
	}

	tests := []struct {
		name    string
		input   string
		wantIDs []int
	}{
		{
			name:    "unicode before special token",
			input:   "日本<eos>世界",
			wantIDs: []int{10, 1, 11},
		},
		{
			name:    "special token between unicode",
			input:   "世界<eos>日本",
			wantIDs: []int{11, 1, 10},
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


// Test EncodeWithOptions(text, false) skips post-processing.
func TestEncodeWithOptions(t *testing.T) {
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

	// Encode includes [CLS]/[SEP]
	full := tok.Encode("hello world")
	wantFull := []int{101, 1, 2, 102}
	if !intSliceEqual(full, wantFull) {
		t.Errorf("Encode = %v, want %v", full, wantFull)
	}

	// Encode AddSpecialTokens: false skips post-processing
	err = tok.With(api.EncodeOptions{AddSpecialTokens: false})
	if err != nil {
		t.Fatalf("With failed: %v", err)
	}

	raw := tok.Encode("hello world")
	wantRaw := []int{1, 2}
	if !intSliceEqual(raw, wantRaw) {
		t.Errorf("Encode = %v, want %v", raw, wantRaw)
	}
}

// Benchmarks for offset tracking overhead

func BenchmarkEncode(b *testing.B) {
	tok, err := NewFromContent(nil, testWordPieceTokenizerJSON)
	if err != nil {
		b.Fatalf("NewFromContent failed: %v", err)
	}

	inputs := []string{
		"hello world",
		"this is a test",
		"testing tokenization",
	}

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		for _, input := range inputs {
			_ = tok.Encode(input)
		}
	}
}

func BenchmarkEncodeWithAnnotations(b *testing.B) {
	tok, err := NewFromContent(nil, testWordPieceTokenizerJSON)
	if err != nil {
		b.Fatalf("NewFromContent failed: %v", err)
	}

	inputs := []string{
		"hello world",
		"this is a test",
		"testing tokenization",
	}

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		for _, input := range inputs {
			_ = tok.EncodeWithAnnotations(input)
		}
	}
}

func TestEncodeWithAnnotations_AllOutputs(t *testing.T) {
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
		"model": {
			"type": "WordPiece",
			"vocab": {"hello": 1, "world": 2, "[CLS]": 101, "[SEP]": 102}
		}
	}`)

	tok, err := NewFromContent(nil, bertTokenizerJSON)
	if err != nil {
		t.Fatalf("NewFromContent failed: %v", err)
	}

	options := api.EncodeOptions{
		AddSpecialTokens:         true,
		IncludeSpans:             true,
		IncludeSpecialTokensMask: true,
	}
	err = tok.With(options)
	if err != nil {
		t.Fatalf("With failed: %v", err)
	}

	result := tok.EncodeWithAnnotations("hello world")

	// IDs: [CLS] hello world [SEP]
	wantIDs := []int{101, 1, 2, 102}
	if !intSliceEqual(result.IDs, wantIDs) {
		t.Errorf("IDs = %v, want %v", result.IDs, wantIDs)
	}

	// SpecialTokensMask: 1 for [CLS] and [SEP], 0 for others
	wantSpecialMask := []int{1, 0, 0, 1}
	if len(result.SpecialTokensMask) != len(wantIDs) {
		t.Errorf("len(SpecialTokensMask) = %d, want %d", len(result.SpecialTokensMask), len(wantIDs))
	} else {
		for i, mask := range result.SpecialTokensMask {
			if mask != wantSpecialMask[i] {
				t.Errorf("SpecialTokensMask[%d] = %d, want %d", i, mask, wantSpecialMask[i])
			}
		}
	}
}


func stringSliceEqual(a, b []string) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func TestSplitPreTokenizer_WhitespaceLookaheadAndByteLevelNoRegex(t *testing.T) {
	// Qwen2 / Qwen3.5 / Tiktoken style Sequence: Split with `\s+(?!\S)` followed by ByteLevel(use_regex=false).
	useRegexFalse := false
	pt := &PreTokenizer{
		Type: "Sequence",
		PreTokenizers: []PreTokenizer{
			{
				Type: "Split",
				Pattern: &Pattern{
					Regex: `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`,
				},
				Behavior: "Isolated",
			},
			{
				Type:     "ByteLevel",
				UseRegex: &useRegexFalse,
			},
		},
	}

	tok := &Tokenizer{
		tokenizer: &TokenizerJSON{PreTokenizer: pt},
	}

	tests := []struct {
		name      string
		input     string
		wantWords []string
	}{
		{
			name:  "code indentation",
			input: "def f():\n    if x:\n        return x\n    return",
			wantWords: []string{
				"def", "Ġf", "():Ċ",
				"ĠĠĠ", "Ġif", "Ġx", ":Ċ",
				"ĠĠĠĠĠĠĠ", "Ġreturn", "Ġx", "Ċ",
				"ĠĠĠ", "Ġreturn",
			},
		},
		{
			name:  "leading middle and trailing multi-spaces with digits",
			input: "  Leading   and\tmultiple\nspaces  12  ",
			wantWords: []string{
				"Ġ", "ĠLeading", "ĠĠ", "Ġand", "ĉmultiple", "Ċ",
				"spaces", "Ġ", "Ġ", "1", "2", "ĠĠ",
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			normOffsets := make([]int, len(tc.input))
			for i := range normOffsets {
				normOffsets[i] = i
			}
			words := tok.preTokenizeWithOffsets(tc.input, normOffsets)
			got := make([]string, len(words))
			for i, w := range words {
				got[i] = w.text
				if len(w.offsets) != len(w.text) {
					t.Errorf("word %d (%q): len(offsets)=%d != len(text)=%d", i, w.text, len(w.offsets), len(w.text))
				}
				span := w.spanForSubword(0, len(w.text))
				if span.Start < 0 || span.End < span.Start || span.End > len(tc.input) {
					t.Errorf("word %d (%q): span %v out of bounds for input len %d", i, w.text, span, len(tc.input))
				}
			}
			if !stringSliceEqual(got, tc.wantWords) {
				t.Errorf("preTokenizeWithOffsets(%q)\n  got:  %q\n  want: %q", tc.input, got, tc.wantWords)
			}
		})
	}
}

func TestResolveSpecialTokens_ConfigInAddedTokensAndNonSpecialMask(t *testing.T) {
	// Qwen3.5-style: pad_token is defined in tokenizer_config.json and lives in added_tokens (not model.vocab).
	// Gemma3-style: <mask> lives in added_tokens with special: false and is not listed in tokenizer_config.json.
	tj := &TokenizerJSON{
		Model: Model{
			Type:  "BPE",
			Vocab: map[string]int{"a": 10},
		},
		AddedTokens: []AddedToken{
			{ID: 4, Content: "<mask>", Special: false},
			{ID: 248044, Content: "<|endoftext|>", Special: true},
			{ID: 248046, Content: "<|im_end|>", Special: true},
		},
	}
	cfg := &api.Config{
		PadToken: api.TokensDecoder{Content: "<|endoftext|>"},
		EosToken: api.TokensDecoder{Content: "<|im_end|>"},
	}

	tok, err := NewFromStruct(cfg, tj)
	if err != nil {
		t.Fatalf("NewFromStruct failed: %v", err)
	}

	padID, err := tok.SpecialTokenID(api.TokPad)
	if err != nil || padID != 248044 {
		t.Errorf("SpecialTokenID(TokPad) = (%d, %v), want (248044, nil)", padID, err)
	}
	eosID, err := tok.SpecialTokenID(api.TokEndOfSentence)
	if err != nil || eosID != 248046 {
		t.Errorf("SpecialTokenID(TokEndOfSentence) = (%d, %v), want (248046, nil)", eosID, err)
	}
	maskID, err := tok.SpecialTokenID(api.TokMask)
	if err != nil || maskID != 4 {
		t.Errorf("SpecialTokenID(TokMask) = (%d, %v), want (4, nil)", maskID, err)
	}
}

func TestDefaultDecode_NullDecoder(t *testing.T) {
	// Matches HuggingFace tokenizers: when "decoder" is null, tokens are joined
	// with spaces without stripping continuing_subword_prefix ("##").
	rawJSON := []byte(`{
		"version": "1.0",
		"decoder": null,
		"model": {
			"type": "WordPiece",
			"unk_token": "[UNK]",
			"continuing_subword_prefix": "##",
			"max_input_chars_per_word": 100,
			"vocab": {
				"[UNK]": 0,
				"hello": 1,
				"world": 2,
				"test": 3,
				"##ing": 4
			}
		}
	}`)
	tok, err := NewFromContent(nil, rawJSON)
	if err != nil {
		t.Fatalf("NewFromContent failed: %v", err)
	}
	tests := []struct {
		name  string
		input []int
		want  string
	}{
		{"regular words", []int{1, 2}, "hello world"},
		{"word plus subword keeps prefix and space", []int{3, 4}, "test ##ing"},
		{"leading subword keeps prefix", []int{4}, "##ing"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := tok.Decode(tt.input); got != tt.want {
				t.Errorf("Decode(%v) = %q, want %q", tt.input, got, tt.want)
			}
		})
	}
}

func TestModelTypeInferenceAndValidation(t *testing.T) {
	t.Run("WordPiece without type field", func(t *testing.T) {
		// Older tokenizer.json files (e.g., google-bert/bert-base-uncased,
		// distilbert/distilbert-base-uncased) omit model.type.
		rawJSON := []byte(`{
			"version": "1.0",
			"pre_tokenizer": {"type": "BertPreTokenizer"},
			"decoder": {"type": "WordPiece", "prefix": "##"},
			"model": {
				"unk_token": "[UNK]",
				"continuing_subword_prefix": "##",
				"max_input_chars_per_word": 100,
				"vocab": {
					"[UNK]": 100,
					"token": 19204,
					"##ization": 3989
				}
			}
		}`)
		tok, err := NewFromContent(nil, rawJSON)
		if err != nil {
			t.Fatalf("NewFromContent failed: %v", err)
		}
		if got := tok.GetTokenizerType(); got != "WordPiece" {
			t.Errorf("GetTokenizerType() = %q, want %q", got, "WordPiece")
		}
		if got := tok.Encode("tokenization"); !intSliceEqual(got, []int{19204, 3989}) {
			t.Errorf("Encode(\"tokenization\") = %v, want [19204 3989]", got)
		}
	})

	t.Run("BPE without type field", func(t *testing.T) {
		// Older GPT-2 / distilgpt2 tokenizer.json files omit model.type.
		rawJSON := []byte(`{
			"version": "1.0",
			"pre_tokenizer": {"type": "WhitespaceSplit"},
			"model": {
				"dropout": null,
				"unk_token": null,
				"continuing_subword_prefix": null,
				"end_of_word_suffix": null,
				"fuse_unk": false,
				"vocab": {"h": 0, "i": 1, "hi": 2},
				"merges": ["h i"]
			}
		}`)
		tok, err := NewFromContent(nil, rawJSON)
		if err != nil {
			t.Fatalf("NewFromContent failed: %v", err)
		}
		if got := tok.GetTokenizerType(); got != "BPE" {
			t.Errorf("GetTokenizerType() = %q, want %q", got, "BPE")
		}
		if got := tok.Encode("hi"); !intSliceEqual(got, []int{2}) {
			t.Errorf("Encode(\"hi\") = %v, want [2]", got)
		}
	})

	t.Run("BPE without type field and empty merges", func(t *testing.T) {
		rawJSON := []byte(`{
			"version": "1.0",
			"model": {
				"vocab": {"a": 0, "b": 1},
				"merges": []
			}
		}`)
		tok, err := NewFromContent(nil, rawJSON)
		if err != nil {
			t.Fatalf("NewFromContent failed: %v", err)
		}
		if got := tok.GetTokenizerType(); got != "BPE" {
			t.Errorf("GetTokenizerType() = %q, want %q", got, "BPE")
		}
	})

	t.Run("Unigram without type field", func(t *testing.T) {
		rawJSON := []byte(`{
			"version": "1.0",
			"model": {
				"unk_id": 0,
				"vocab": [["<unk>", 0.0], ["a", -1.0], ["b", -1.0], ["ab", -0.5]]
			}
		}`)
		tok, err := NewFromContent(nil, rawJSON)
		if err != nil {
			t.Fatalf("NewFromContent failed: %v", err)
		}
		if got := tok.GetTokenizerType(); got != "Unigram" {
			t.Errorf("GetTokenizerType() = %q, want %q", got, "Unigram")
		}
		if got := tok.Encode("ab"); !intSliceEqual(got, []int{3}) {
			t.Errorf("Encode(\"ab\") = %v, want [3]", got)
		}
	})

	t.Run("WordLevel without type field", func(t *testing.T) {
		rawJSON := []byte(`{
			"version": "1.0",
			"model": {
				"unk_token": "[UNK]",
				"vocab": {"[UNK]": 0, "hello": 1}
			}
		}`)
		tok, err := NewFromContent(nil, rawJSON)
		if err != nil {
			t.Fatalf("NewFromContent failed: %v", err)
		}
		if got := tok.GetTokenizerType(); got != "WordLevel" {
			t.Errorf("GetTokenizerType() = %q, want %q", got, "WordLevel")
		}
		if got := tok.Encode("hello unknown"); !intSliceEqual(got, []int{1, 0}) {
			t.Errorf("Encode(\"hello unknown\") = %v, want [1 0]", got)
		}
	})

	t.Run("Explicit WordLevel", func(t *testing.T) {
		rawJSON := []byte(`{
			"version": "1.0",
			"model": {
				"type": "WordLevel",
				"unk_token": "[UNK]",
				"vocab": {"[UNK]": 0, "hello": 1}
			}
		}`)
		tok, err := NewFromContent(nil, rawJSON)
		if err != nil {
			t.Fatalf("NewFromContent failed: %v", err)
		}
		if got := tok.Encode("hello world"); !intSliceEqual(got, []int{1, 0}) {
			t.Errorf("Encode(\"hello world\") = %v, want [1 0]", got)
		}
	})

	t.Run("Unknown explicit model type returns error", func(t *testing.T) {
		rawJSON := []byte(`{
			"version": "1.0",
			"model": {
				"type": "BogusModel",
				"vocab": {"a": 0}
			}
		}`)
		if _, err := NewFromContent(nil, rawJSON); err == nil {
			t.Fatal("expected error for unsupported model type, got nil")
		}
	})

	t.Run("Uninferrable missing model type returns error", func(t *testing.T) {
		// Neither merges nor unk_token nor array vocab (also verifies merges: null is not treated as BPE).
		rawJSON := []byte(`{
			"version": "1.0",
			"model": {
				"vocab": {"a": 0, "b": 1},
				"merges": null
			}
		}`)
		if _, err := NewFromContent(nil, rawJSON); err == nil {
			t.Fatal("expected error for uninferrable missing model type, got nil")
		}
	})
}

func TestBPEHeapMatchesBruteForceAndLongInput(t *testing.T) {
	// BPE tokenizer with no pretokenizer (mirrors Gemma 4 / SentencePiece BPE where the
	// entire input is merged as one word) and overlapping / tie-breaking merge ranks.
	rawJSON := []byte(`{
		"model": {
			"type": "BPE",
			"vocab": {
				"a": 0, "b": 1, "c": 2, "d": 3,
				"aa": 4, "ab": 5, "ba": 6, "cd": 7,
				"aab": 8, "aaaa": 9, "abcd": 10, "aabcd": 11
			},
			"merges": [
				"a a",
				"a b",
				"c d",
				"aa b",
				"aa aa",
				"ab cd",
				"aab cd",
				"b a"
			]
		}
	}`)
	tok, err := NewFromContent(nil, rawJSON)
	if err != nil {
		t.Fatalf("NewFromContent: %v", err)
	}

	// Brute-force reference matching original left-to-right scan semantics.
	bruteForce := func(text string) []int {
		syms := make([]string, len(text))
		for i := range text {
			syms[i] = text[i : i+1]
		}
		for len(syms) > 1 {
			bestRank, bestIdx := -1, -1
			for i := 0; i < len(syms)-1; i++ {
				if r, ok := tok.mergeRanks[bpePair{left: syms[i], right: syms[i+1]}]; ok {
					if bestRank == -1 || r < bestRank {
						bestRank, bestIdx = r, i
					}
				}
			}
			if bestIdx == -1 {
				break
			}
			syms[bestIdx] = syms[bestIdx] + syms[bestIdx+1]
			syms = append(syms[:bestIdx+1], syms[bestIdx+2:]...)
		}
		ids := make([]int, 0, len(syms))
		for _, s := range syms {
			ids = append(ids, tok.tokenizer.Model.Vocab[s])
		}
		return ids
	}

	cases := []string{
		"aaaaaaaaaaaaaaaaaaaaaaaaa",       // odd run of identical chars (>16, tests tie-breaking)
		"aabcdcbaaaababcdbaaaabcdcbaab",   // overlapping merges across >16 runes
		"abcdabcdabcdabcdabcdabcdabcd",    // repeated patterns
		"baaaaaaaaaaaaaaaaaaabcdcdaababa", // mixed left/right cascades
	}
	for _, tc := range cases {
		got := tok.Encode(tc)
		want := bruteForce(tc)
		if len(got) != len(want) {
			t.Fatalf("input %q: len(got)=%d want=%d\ngot=%v\nwant=%v", tc, len(got), len(want), got, want)
		}
		for i := range got {
			if got[i] != want[i] {
				t.Fatalf("input %q[%d]: got=%d want=%d\ngot=%v\nwant=%v", tc, i, got[i], want[i], got, want)
			}
		}
	}
}

func BenchmarkEncode_LongText(b *testing.B) {
	tok, err := NewFromContent(nil, testWordPieceTokenizerJSON)
	if err != nil {
		b.Fatalf("NewFromContent failed: %v", err)
	}

	// Generate a longer input
	input := "this is a test hello world testing "
	for len(input) < 1000 {
		input += input
	}

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_ = tok.Encode(input)
	}
}

func BenchmarkEncodeWithAnnotations_LongText(b *testing.B) {
	tok, err := NewFromContent(nil, testWordPieceTokenizerJSON)
	if err != nil {
		b.Fatalf("NewFromContent failed: %v", err)
	}

	// Generate a longer input
	input := "this is a test hello world testing "
	for len(input) < 1000 {
		input += input
	}

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_ = tok.EncodeWithAnnotations(input)
	}
}
