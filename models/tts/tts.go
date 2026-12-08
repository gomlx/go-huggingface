// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package tts

import (
	"encoding/json"
	"fmt"
	"iter"
	"strings"
	"time"

	"github.com/gomlx/compute"
	"github.com/gomlx/go-huggingface/hub"
	"github.com/gomlx/go-huggingface/models/audio"
	"github.com/gomlx/go-huggingface/models/tts/vits"
	"github.com/gomlx/go-huggingface/tokenizers"
)

const (
	// RepoMMSEng is the Hugging Face repository ID for Meta's English MMS-TTS checkpoint.
	RepoMMSEng = vits.RepoMMSEng

	// DefaultSentencePause is the default silence inserted between sentences when sentence splitting is active.
	DefaultSentencePause = 150 * time.Millisecond

	// DefaultParagraphPause is the default silence inserted between paragraphs when sentence splitting is active.
	DefaultParagraphPause = 350 * time.Millisecond
)

// RepoMMS returns the Hugging Face repository ID for Meta's MMS-TTS checkpoint for the given
// ISO 639-3 language code (e.g., "eng", "spa", "fra", "deu", "por", "ara").
func RepoMMS(langISO639_3 string) string {
	return vits.RepoMMS(langISO639_3)
}

// Option configures synthesizer creation in NewSynthesizer.
type Option func(*synthOptions)

type synthOptions struct {
	useMMapSet       bool
	useMMap          bool
	dynamicShapesSet bool
	dynamicShapes    bool
	tokenizer        tokenizers.Tokenizer
}

// WithMMap configures whether to use memory-mapped file I/O when loading safetensors weights.
func WithMMap(useMMap bool) Option {
	return func(o *synthOptions) {
		o.useMMapSet = true
		o.useMMap = useMMap
	}
}

// WithDynamicShapes overrides whether dynamic-shape compilation is used (defaults to backend capability).
func WithDynamicShapes(enabled bool) Option {
	return func(o *synthOptions) {
		o.dynamicShapesSet = true
		o.dynamicShapes = enabled
	}
}

// WithTokenizer overrides the tokenizer loaded from the repository (for example, to supply a
// VitsTokenizer configured with a custom Romanizer or Phonemizer).
func WithTokenizer(tok tokenizers.Tokenizer) Option {
	return func(o *synthOptions) {
		o.tokenizer = tok
	}
}

// Synthesizer converts input text into speech audio waveforms.
type Synthesizer interface {
	// Synthesize starts a fluent synthesis call for the given text.
	Synthesize(text string) *SynthesizeCall

	// SamplingRate returns the audio sampling rate in Hz (e.g., 16000).
	SamplingRate() int

	// Close releases compiled executors and model weights held by the synthesizer.
	Close()
}

// ChunkAudio holds one synthesized utterance chunk and the recommended silence pause after it.
type ChunkAudio struct {
	Index        int
	Text         string
	Audio        *audio.Audio
	PauseAfter   time.Duration
}

// NewSynthesizer inspects config.json in repo, dispatches to the matching TTS architecture
// (currently "vits" / "VitsModel"), loads weights and tokenizer, and returns a ready-to-use Synthesizer.
func NewSynthesizer(backend compute.Backend, repo *hub.Repo, opts ...Option) (Synthesizer, error) {
	if repo == nil {
		return nil, fmt.Errorf("tts.NewSynthesizer: repo cannot be nil")
	}
	var cfg synthOptions
	for _, opt := range opts {
		if opt != nil {
			opt(&cfg)
		}
	}

	rawCfg, err := repo.ReadFile("config.json")
	if err != nil {
		return nil, fmt.Errorf("tts.NewSynthesizer: failed reading config.json: %w", err)
	}
	var probe struct {
		ModelType     string   `json:"model_type"`
		Architectures []string `json:"architectures"`
	}
	if err := json.Unmarshal(rawCfg, &probe); err != nil {
		return nil, fmt.Errorf("tts.NewSynthesizer: failed parsing config.json: %w", err)
	}

	modelType := strings.ToLower(probe.ModelType)
	if modelType == "" && len(probe.Architectures) > 0 {
		if strings.Contains(strings.ToLower(probe.Architectures[0]), "vits") {
			modelType = "vits"
		}
	}

	switch modelType {
	case "vits":
		m, err := vits.LoadModel(repo)
		if err != nil {
			return nil, err
		}
		if cfg.useMMapSet {
			m.WithMMap(cfg.useMMap)
		}
		if cfg.tokenizer != nil {
			m.WithTokenizer(cfg.tokenizer)
		}
		vs, err := vits.NewSynthesizer(backend, m)
		if err != nil {
			return nil, err
		}
		if cfg.dynamicShapesSet {
			vs.WithDynamicShapes(cfg.dynamicShapes)
		}
		return &vitsAdapter{inner: vs}, nil

	default:
		return nil, fmt.Errorf("tts.NewSynthesizer: unsupported model_type %q (architectures=%v)", probe.ModelType, probe.Architectures)
	}
}

type vitsAdapter struct {
	inner *vits.Synthesizer
}

func (a *vitsAdapter) SamplingRate() int { return a.inner.SamplingRate() }
func (a *vitsAdapter) Close()            { a.inner.Close() }

func (a *vitsAdapter) Synthesize(text string) *SynthesizeCall {
	cfg := a.inner.Model().Config
	return &SynthesizeCall{
		synth:              a,
		text:               text,
		speakingRate:       cfg.SpeakingRate,
		noiseScale:         cfg.NoiseScale,
		noiseScaleDuration: cfg.NoiseScaleDuration,
		splitSentences:     true,
		sentencePause:      DefaultSentencePause,
		paragraphPause:     DefaultParagraphPause,
		maxChunkChars:      defaultMaxChunkChars,
	}
}

// SynthesizeCall is a fluent builder for synthesizing text to speech.
type SynthesizeCall struct {
	synth              *vitsAdapter
	text               string
	speakingRate       float64
	noiseScale         float64
	noiseScaleDuration float64
	seedSet            bool
	seed               uint64
	speakerID          int
	splitSentences     bool
	sentencePause      time.Duration
	paragraphPause     time.Duration
	maxChunkChars      int
}

// WithSpeakingRate sets the speaking rate multiplier (> 1.0 faster, < 1.0 slower).
func (c *SynthesizeCall) WithSpeakingRate(rate float64) *SynthesizeCall {
	if rate > 0 {
		c.speakingRate = rate
	}
	return c
}

// WithNoiseScale sets the prior latent sampling scale (default 0.667 for MMS-TTS).
func (c *SynthesizeCall) WithNoiseScale(scale float64) *SynthesizeCall {
	c.noiseScale = scale
	return c
}

// WithNoiseScaleDuration sets the stochastic duration predictor noise scale (default 0.8 for MMS-TTS).
func (c *SynthesizeCall) WithNoiseScaleDuration(scale float64) *SynthesizeCall {
	c.noiseScaleDuration = scale
	return c
}

// WithSeed fixes the RNG seed for reproducible synthesis across runs and backends.
// When omitted, a random seed is used.
func (c *SynthesizeCall) WithSeed(seed uint64) *SynthesizeCall {
	c.seedSet = true
	c.seed = seed
	return c
}

// WithSpeakerID selects the speaker index for multi-speaker checkpoints.
func (c *SynthesizeCall) WithSpeakerID(id int) *SynthesizeCall {
	c.speakerID = id
	return c
}

// WithSentenceSplitting configures automatic splitting of multi-sentence / multi-paragraph text.
// Sentence splitting is enabled by default (with 150ms sentence pauses and 350ms paragraph pauses);
// pass enabled=false to synthesize the entire input as a single utterance.
func (c *SynthesizeCall) WithSentenceSplitting(enabled bool, sentencePause, paragraphPause time.Duration) *SynthesizeCall {
	c.splitSentences = enabled
	c.sentencePause = sentencePause
	c.paragraphPause = paragraphPause
	return c
}

// IterChunks yields each synthesized sentence/clause chunk in order as soon as it is generated.
// This allows callers (such as audio players) to stream or pipeline playback concurrently with synthesis.
func (c *SynthesizeCall) IterChunks() iter.Seq2[ChunkAudio, error] {
	return func(yield func(ChunkAudio, error) bool) {
		var chunks []TextChunk
		if c.splitSentences {
			chunks = SplitText(c.text, c.maxChunkChars)
		} else {
			trimmed := strings.TrimSpace(c.text)
			if trimmed != "" {
				chunks = []TextChunk{{Text: trimmed}}
			}
		}

		for i, ch := range chunks {
			call := c.synth.inner.Synthesize(ch.Text).
				WithSpeakingRate(c.speakingRate).
				WithNoiseScale(c.noiseScale).
				WithNoiseScaleDuration(c.noiseScaleDuration).
				WithSpeakerID(c.speakerID)
			if c.seedSet {
				// Derive deterministic per-chunk seed so every chunk is reproducible.
				call.WithSeed(c.seed + uint64(i)*0x9e3779b97f4a7c15)
			}
			clip, err := call.Done()
			if err != nil {
				yield(ChunkAudio{}, err)
				return
			}
			var pause time.Duration
			if ch.EndOfPara {
				pause = c.paragraphPause
			} else if ch.EndOfSentence {
				pause = c.sentencePause
			}
			if !yield(ChunkAudio{
				Index:      i,
				Text:       ch.Text,
				Audio:      clip,
				PauseAfter: pause,
			}, nil) {
				return
			}
		}
	}
}

// Done synthesizes all chunks and concatenates them (with configured inter-sentence / inter-paragraph
// pauses) into a single mono *audio.Audio clip.
func (c *SynthesizeCall) Done() (*audio.Audio, error) {
	sr := c.synth.SamplingRate()
	var parts []*audio.Audio
	for chunk, err := range c.IterChunks() {
		if err != nil {
			return nil, err
		}
		if chunk.Audio != nil && len(chunk.Audio.Samples) > 0 {
			parts = append(parts, chunk.Audio)
		}
		if chunk.PauseAfter > 0 {
			parts = append(parts, audio.Silence(chunk.PauseAfter, sr, 1))
		}
	}
	if len(parts) == 0 {
		return audio.New(nil, sr), nil
	}
	return audio.Concat(0, parts...)
}
