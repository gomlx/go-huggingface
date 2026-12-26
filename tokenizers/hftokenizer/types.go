package hftokenizer

import (
	"encoding/json"
	"github.com/gomlx/go-huggingface/tokenizers/api"
	"regexp"
)

// TokenizerJSON represents the structure of HuggingFace's tokenizer.json file.
type TokenizerJSON struct {
	Version       string          `json:"version"`
	Truncation    json.RawMessage `json:"truncation"`
	Padding       json.RawMessage `json:"padding"`
	AddedTokens   []AddedToken    `json:"added_tokens"`
	Normalizer    *Normalizer     `json:"normalizer"`
	PreTokenizer  *PreTokenizer   `json:"pre_tokenizer"`
	PostProcessor *PostProcessor  `json:"post_processor"`
	Decoder       *Decoder        `json:"decoder"`
	Model         Model           `json:"model"`
}

// AddedToken represents a special token added to the vocabulary.
type AddedToken struct {
	ID         int    `json:"id"`
	Content    string `json:"content"`
	SingleWord bool   `json:"single_word"`
	Lstrip     bool   `json:"lstrip"`
	Rstrip     bool   `json:"rstrip"`
	Normalized bool   `json:"normalized"`
	Special    bool   `json:"special"`
}

// Normalizer represents the normalizer configuration.
type Normalizer struct {
	// PrecompiledCharsmap holds the character replacement rules of the "Precompiled" normalizer.
	PrecompiledCharsmap []byte               `json:"precompiled_charsmap"`
	precompiled         *precompiledCharsmap // Parsed PrecompiledCharsmap.

	// StripLeft and StripRight select the ends that the "Strip" normalizer removes whitespace from.
	StripLeft  bool `json:"strip_left"`
	StripRight bool `json:"strip_right"`

	Type               string       `json:"type"`
	Lowercase          bool         `json:"lowercase"`
	CleanText          bool         `json:"clean_text"`
	HandleChineseChars bool         `json:"handle_chinese_chars"`
	StripAccents       *bool        `json:"strip_accents"`
	Normalizer         *Normalizer  `json:"normalizer"`
	Pattern            *Pattern     `json:"pattern"`
	Normalizers        []Normalizer `json:"normalizers"`
	Content            string       `json:"content"`
	Prepend            string       `json:"prepend"` // String added by the "Prepend" normalizer.
}

// Pattern for regex-based operations.
type Pattern struct {
	Regex  string `json:"Regex,omitempty"`
	String string `json:"String,omitempty"`
}

// PreTokenizer represents the pre-tokenizer configuration.
type PreTokenizer struct {
	Type           string         `json:"type"`
	AddPrefixSpace bool           `json:"add_prefix_space"`
	TrimOffsets    *bool          `json:"trim_offsets"` // Parsed for ByteLevel JSON parity; trimming is performed by the post-processor.
	UseRegex       *bool          `json:"use_regex"`
	PreTokenizers  []PreTokenizer `json:"pretokenizers"`
	Pattern        *Pattern       `json:"pattern"`
	Behavior       string         `json:"behavior"`
	Invert         bool           `json:"invert"`
	Replacement    string         `json:"replacement"`
	PrependScheme  string         `json:"prepend_scheme"`
	Split          *bool          `json:"split"`

	IndividualDigits bool `json:"individual_digits"` // For "Digits": split every digit instead of runs of digits.
}

// PostProcessor represents the post-processor configuration.
// Supports TemplateProcessing, BertProcessing, RobertaProcessing, ByteLevel, and Sequence types.
type PostProcessor struct {
	Type          string                          `json:"type"`
	Single        []PostProcItem                  `json:"single"`
	Pair          []PostProcItem                  `json:"pair"`
	SpecialTokens map[string]PostProcSpecialToken `json:"special_tokens"`
	// Sep and Cls are used by BertProcessing and RobertaProcessing.
	// Format in JSON: ["[SEP]", 102] — a [token_string, token_id] tuple.
	Sep json.RawMessage `json:"sep"`
	Cls json.RawMessage `json:"cls"`
	// TrimOffsets and AddPrefixSpace are used by RobertaProcessing and ByteLevel post-processors.
	// Both default to true when omitted, matching HuggingFace tokenizers.
	TrimOffsets    *bool `json:"trim_offsets"`
	AddPrefixSpace *bool `json:"add_prefix_space"`
	UseRegex       *bool `json:"use_regex"`
	// Processors is used by Sequence post-processors.
	Processors []PostProcessor `json:"processors"`
}

// PostProcItem is a tagged union item in TemplateProcessing templates.
// Exactly one of SpecialToken or Sequence is non-nil.
type PostProcItem struct {
	SpecialToken *struct {
		ID     string `json:"id"`
		TypeID int    `json:"type_id"`
	} `json:"SpecialToken,omitempty"`
	Sequence *struct {
		ID     string `json:"id"`
		TypeID int    `json:"type_id"`
	} `json:"Sequence,omitempty"`
}

// PostProcSpecialToken defines a special token for TemplateProcessing.
type PostProcSpecialToken struct {
	ID     string   `json:"id"`
	IDs    []int    `json:"ids"`
	Tokens []string `json:"tokens"`
}

// Decoder represents the decoder configuration.
type Decoder struct {
	Type          string         `json:"type"`
	Prefix        string         `json:"prefix"`
	Suffix        string         `json:"suffix"`
	Decoders      []*Decoder     `json:"decoders"`
	Pattern       *Pattern       `json:"pattern"`
	compiled      *regexp.Regexp // Cached compiled pattern, ignored by JSON
	Content       string         `json:"content"`
	Replacement   string         `json:"replacement"`
	PrependScheme string         `json:"prepend_scheme"`
	Split         bool           `json:"split"`
	Cleanup       *bool          `json:"cleanup"`
	Start         int            `json:"start"` // Maximum number of Content characters the "Strip" decoder removes on the left.
	Stop          int            `json:"stop"`  // Same as Start, on the right.

	AddPrefixSpace *bool `json:"add_prefix_space"` // Older form of PrependScheme.
}

// Model represents the tokenizer model (WordPiece, BPE, Unigram, or WordLevel).
type Model struct {
	Type                    string         `json:"type"`
	Vocab                   map[string]int `json:"-"` // Custom unmarshaling handles both map and array formats
	Merges                  []string       `json:"-"` // Custom unmarshaling handles both string and array formats
	Scores                  []float64      `json:"-"` // Unigram log probabilities, indexed by token ID.
	UnkToken                string         `json:"unk_token"`
	UnkID                   *int           `json:"unk_id"`
	ContinuingSubwordPrefix string         `json:"continuing_subword_prefix"`
	MaxInputCharsPerWord    int            `json:"max_input_chars_per_word"`
	FuseUnk                 bool           `json:"fuse_unk"`
	ByteFallback            bool           `json:"byte_fallback"`
	Dropout                 *float64       `json:"dropout"`
	EndOfWordSuffix         string         `json:"end_of_word_suffix"`
}

type bpePair struct {
	left  string
	right string
}

// Tokenizer implements the api.Tokenizer interface for HuggingFace tokenizer.json files.
type Tokenizer struct {
	config            *api.Config
	tokenizer         *TokenizerJSON
	idToToken         map[int]string
	mergeRanks        map[bpePair]int // For BPE: maps (token1, token2) to merge priority
	byteFallbackVocab [256]int        // For BPE byte_fallback: byte -> vocab ID, or -1 if absent.
	hasByteFallback   bool            // True if BPE byte_fallback is enabled and at least one <0xXX> token exists.

	unigramMaxPiece int     // Longest Unigram piece in bytes.
	unigramUnkScore float64 // Score of an unknown character: lowest piece score minus 10, as in HuggingFace.

	// Special token IDs
	unkID  int
	padID  int
	bosID  int
	eosID  int
	clsID  int
	sepID  int
	maskID int

	// Added tokens lookup (content -> id)
	addedTokens map[string]int

	options api.EncodeOptions

	// rawAddedTokens and normalizedAddedTokens list the added tokens to match in the original
	// and in the normalized text (AddedToken.Normalized), both sorted longest-first for greedy matching.
	rawAddedTokens, normalizedAddedTokens []addedTokenEntry
}
