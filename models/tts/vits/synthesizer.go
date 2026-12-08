// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package vits

import (
	"fmt"
	"math"
	"math/rand/v2"
	"sync"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/go-huggingface/models/audio"
	"github.com/gomlx/go-huggingface/tokenizers"
	vitstok "github.com/gomlx/go-huggingface/tokenizers/vits"
	"github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/core/tensors"
	"github.com/gomlx/gomlx/ml/model"
)

// Synthesizer manages a loaded VITS Model, its GoMLX model.Store, tokenizer, and compiled
// Stage 1 (TextEncoder + DurationPredictor) and Stage 2 (Flow + HiFi-GAN) executors.
type Synthesizer struct {
	backend       compute.Backend
	model         *Model
	store         *model.Store
	tokenizer     tokenizers.Tokenizer
	dynamicShapes bool

	mu             sync.Mutex
	stage1Dynamic  *model.Exec
	stage2Dynamic  *model.Exec
	stage1Static   map[int]*model.Exec
	stage2Static   map[int]*model.Exec
	hasSpeakerExec bool
}

// NewSynthesizer loads weights from m.Repo into an internal GoMLX model.Store, loads the
// tokenizer, and returns a ready-to-use Synthesizer.
func NewSynthesizer(backend compute.Backend, m *Model) (*Synthesizer, error) {
	if m == nil {
		return nil, fmt.Errorf("vits.NewSynthesizer: model cannot be nil")
	}
	if backend == nil {
		var err error
		backend, err = compute.New()
		if err != nil {
			return nil, fmt.Errorf("vits.NewSynthesizer: failed creating default backend: %w", err)
		}
	}
	// Embed variables as graph constants only on backends that prefer constants for variables
	// or support cross-graph shared constants (matching gomlx/ml/model's DonateStore policy):
	// go, onnx (PreferConstantsForVariables) and cuda (SharedConstants) embed weights directly,
	// whereas XLA passes weights as device-buffer parameters so bucket compilations stay fast.
	caps := backend.Capabilities()
	store := model.NewStore().WithVariableAsConst(caps.PreferConstantsForVariables || caps.SharedConstants)
	if m.Repo != nil {
		if err := m.LoadStore(backend, store); err != nil {
			store.Finalize()
			return nil, err
		}
	}
	tok, err := m.GetTokenizer()
	if err != nil {
		store.Finalize()
		return nil, err
	}
	return NewSynthesizerWithStore(backend, m, store, tok), nil
}

// NewSynthesizerWithStore creates a Synthesizer backed by an already-populated store and tokenizer.
func NewSynthesizerWithStore(backend compute.Backend, m *Model, store *model.Store, tok tokenizers.Tokenizer) *Synthesizer {
	return &Synthesizer{
		backend:        backend,
		model:          m,
		store:          store,
		tokenizer:      tok,
		dynamicShapes:  backend.Capabilities().DynamicShapes == compute.DynamicShapesNative,
		stage1Static:   make(map[int]*model.Exec),
		stage2Static:   make(map[int]*model.Exec),
		hasSpeakerExec: m.Config.NumSpeakers > 1 && m.Config.SpeakerEmbeddingSize > 0,
	}
}

// WithDynamicShapes overrides whether dynamic-shape compilation is used (defaults to
// backend.Capabilities().DynamicShapes). When false, inputs are padded to two-bit buckets.
func (s *Synthesizer) WithDynamicShapes(enabled bool) *Synthesizer {
	s.dynamicShapes = enabled
	return s
}

// WithTokenizer overrides the tokenizer used for encoding text.
func (s *Synthesizer) WithTokenizer(tok tokenizers.Tokenizer) *Synthesizer {
	s.tokenizer = tok
	return s
}

// Model returns the underlying VITS Model.
func (s *Synthesizer) Model() *Model { return s.model }

// Store returns the underlying GoMLX model.Store.
func (s *Synthesizer) Store() *model.Store { return s.store }

// Tokenizer returns the active tokenizer.
func (s *Synthesizer) Tokenizer() tokenizers.Tokenizer { return s.tokenizer }

// SamplingRate returns the model's audio sampling rate in Hz (16000 for MMS-TTS).
func (s *Synthesizer) SamplingRate() int { return s.model.Config.SamplingRate }

// Close finalizes all compiled executors and the underlying model.Store.
func (s *Synthesizer) Close() {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.stage1Dynamic != nil {
		s.stage1Dynamic.Finalize()
		s.stage1Dynamic = nil
	}
	if s.stage2Dynamic != nil {
		s.stage2Dynamic.Finalize()
		s.stage2Dynamic = nil
	}
	for k, e := range s.stage1Static {
		e.Finalize()
		delete(s.stage1Static, k)
	}
	for k, e := range s.stage2Static {
		e.Finalize()
		delete(s.stage2Static, k)
	}
	if s.store != nil {
		s.store.Finalize()
		s.store = nil
	}
}

// SynthesizeResult holds the synthesized audio and optional diagnostic metadata (durations,
// token count, acoustic frame length).
type SynthesizeResult struct {
	Audio           *audio.Audio
	TokenIDs        []int
	Durations       []int32
	PredictedLength int
}

// SynthesizeCall is a fluent builder for a single VITS synthesis call.
type SynthesizeCall struct {
	synth              *Synthesizer
	text               string
	tokenIDs           []int
	speakingRate       float64
	noiseScale         float64
	noiseScaleDuration float64
	seedSet            bool
	seed               uint64
	speakerID          int
	customDurNoise     []float32 // unscaled [T_text, 2]
	customPriorNoise   []float32 // unscaled [T_mel, flowSize]
}

// Synthesize starts a fluent synthesis call for the given utterance text.
func (s *Synthesizer) Synthesize(text string) *SynthesizeCall {
	cfg := s.model.Config
	return &SynthesizeCall{
		synth:              s,
		text:               text,
		speakingRate:       cfg.SpeakingRate,
		noiseScale:         cfg.NoiseScale,
		noiseScaleDuration: cfg.NoiseScaleDuration,
	}
}

// SynthesizeTokens starts a fluent synthesis call directly from pre-tokenized input IDs.
func (s *Synthesizer) SynthesizeTokens(tokenIDs []int) *SynthesizeCall {
	cfg := s.model.Config
	return &SynthesizeCall{
		synth:              s,
		tokenIDs:           tokenIDs,
		speakingRate:       cfg.SpeakingRate,
		noiseScale:         cfg.NoiseScale,
		noiseScaleDuration: cfg.NoiseScaleDuration,
	}
}

// WithSpeakingRate sets the speaking rate multiplier (> 1.0 faster, < 1.0 slower).
func (c *SynthesizeCall) WithSpeakingRate(rate float64) *SynthesizeCall {
	if rate > 0 {
		c.speakingRate = rate
	}
	return c
}

// WithNoiseScale sets the prior latent sampling temperature (default 0.667).
func (c *SynthesizeCall) WithNoiseScale(scale float64) *SynthesizeCall {
	c.noiseScale = scale
	return c
}

// WithNoiseScaleDuration sets the stochastic duration predictor temperature (default 0.8).
func (c *SynthesizeCall) WithNoiseScaleDuration(scale float64) *SynthesizeCall {
	c.noiseScaleDuration = scale
	return c
}

// WithSeed fixes the RNG seed for reproducible prosody across backends.
// If not called, a random seed is used (matching PyTorch/Hugging Face default behavior).
func (c *SynthesizeCall) WithSeed(seed uint64) *SynthesizeCall {
	c.seedSet = true
	c.seed = seed
	return c
}

// WithSpeakerID selects the speaker index for multi-speaker VITS checkpoints (num_speakers > 1).
func (c *SynthesizeCall) WithSpeakerID(id int) *SynthesizeCall {
	c.speakerID = id
	return c
}

// WithNoiseTensors injects explicit unscaled standard-normal noise slices (ChannelsLast:
// durationNoise of length T_text*2, priorNoise of length T_mel*flowSize) for deterministic
// numerical parity tests against PyTorch.
func (c *SynthesizeCall) WithNoiseTensors(durationNoise, priorNoise []float32) *SynthesizeCall {
	c.customDurNoise = durationNoise
	c.customPriorNoise = priorNoise
	return c
}

// Done runs synthesis and returns the generated mono Audio clip.
func (c *SynthesizeCall) Done() (*audio.Audio, error) {
	res, err := c.DoneWithDetails()
	if err != nil {
		return nil, err
	}
	return res.Audio, nil
}

// DoneWithDetails runs synthesis and returns the Audio clip alongside token IDs and predicted durations.
func (c *SynthesizeCall) DoneWithDetails() (*SynthesizeResult, error) {
	s := c.synth
	cfg := s.model.Config

	// 1. Tokenize if needed.
	ids := c.tokenIDs
	if ids == nil {
		if s.tokenizer == nil {
			return nil, fmt.Errorf("vits: no tokenizer configured")
		}
		var err error
		if vt, ok := s.tokenizer.(*vitstok.Tokenizer); ok {
			ids, err = vt.EncodeWithError(c.text)
			if err != nil {
				return nil, err
			}
		} else {
			ids = s.tokenizer.Encode(c.text)
		}
	}
	if len(ids) == 0 {
		return &SynthesizeResult{
			Audio: audio.New(nil, cfg.SamplingRate),
		}, nil
	}

	// Validate speaker ID for multi-speaker checkpoints.
	if s.hasSpeakerExec && (c.speakerID < 0 || c.speakerID >= cfg.NumSpeakers) {
		return nil, fmt.Errorf("vits: speaker_id %d out of range [0, %d)", c.speakerID, cfg.NumSpeakers)
	}

	// Setup host RNG (seeded if requested, otherwise random).
	var rng *rand.Rand
	if c.seedSet {
		rng = rand.New(rand.NewPCG(c.seed, c.seed^0x9e3779b97f4a7c15))
	} else {
		rng = rand.New(rand.NewPCG(rand.Uint64(), rand.Uint64()))
	}

	rawTextLen := len(ids)
	textLen := rawTextLen
	if !s.dynamicShapes {
		textLen = twoBitBucket(rawTextLen, 32)
	}

	// Prepare Stage 1 inputs: inputIDs [1, textLen], attentionMask [1, textLen], durationNoise [1, textLen, 2].
	inputIDsFlat := make([]int32, textLen)
	maskFlat := make([]float32, textLen)
	for i, id := range ids {
		inputIDsFlat[i] = int32(id)
		maskFlat[i] = 1.0
	}

	durCh := cfg.DepthSeparableChannels
	durNoiseFlat := make([]float32, textLen*durCh)
	if len(c.customDurNoise) > 0 {
		if len(c.customDurNoise) != rawTextLen*durCh {
			return nil, fmt.Errorf("vits: custom durationNoise len %d != expected %d", len(c.customDurNoise), rawTextLen*durCh)
		}
		for i := range rawTextLen * durCh {
			durNoiseFlat[i] = c.customDurNoise[i] * float32(c.noiseScaleDuration)
		}
	} else if c.noiseScaleDuration != 0 {
		for i := range rawTextLen * durCh {
			durNoiseFlat[i] = float32(rng.NormFloat64() * c.noiseScaleDuration)
		}
	}

	inputIDsT := tensors.FromFlatDataAndDimensions(inputIDsFlat, 1, textLen)
	maskT := tensors.FromFlatDataAndDimensions(maskFlat, 1, textLen)
	durNoiseT := tensors.FromFlatDataAndDimensions(durNoiseFlat, 1, textLen, durCh)
	defer inputIDsT.FinalizeAll()
	defer maskT.FinalizeAll()
	defer durNoiseT.FinalizeAll()

	var speakerT *tensors.Tensor
	if s.hasSpeakerExec {
		speakerT = tensors.FromFlatDataAndDimensions([]int32{int32(c.speakerID)}, 1)
		defer speakerT.FinalizeAll()
	}

	// 2. Run Stage 1 (TextEncoder + DurationPredictor).
	exec1, err := s.getStage1Exec(textLen)
	if err != nil {
		return nil, fmt.Errorf("vits: failed compiling Stage 1 graph: %w", err)
	}
	var stage1Outs []*tensors.Tensor
	if s.hasSpeakerExec {
		stage1Outs, err = exec1.Call(inputIDsT, maskT, durNoiseT, speakerT)
	} else {
		stage1Outs, err = exec1.Call(inputIDsT, maskT, durNoiseT)
	}
	if err != nil {
		return nil, fmt.Errorf("vits: Stage 1 execution failed: %w", err)
	}
	priorMeansT := stage1Outs[0]
	priorLogVarsT := stage1Outs[1]
	logDurationT := stage1Outs[2]
	defer priorMeansT.FinalizeAll()
	defer priorLogVarsT.FinalizeAll()
	defer logDurationT.FinalizeAll()

	// 3. Host alignment bridge: compute per-token integer durations and frame-to-token Gather indices.
	var logDurFlat []float32
	logDurationT.ConstFlatData(func(flat any) {
		src := flat.([]float32)
		logDurFlat = make([]float32, len(src))
		copy(logDurFlat, src)
	})

	lengthScale := 1.0 / c.speakingRate
	durations := make([]int32, rawTextLen)
	totalFrames := 0
	for i := range rawTextLen {
		d := int32(math.Ceil(math.Exp(float64(logDurFlat[i])) * lengthScale))
		if d < 0 {
			d = 0
		}
		durations[i] = d
		totalFrames += int(d)
	}
	predictedLen := max(1, totalFrames)

	melLen := predictedLen
	if !s.dynamicShapes {
		melLen = twoBitBucket(predictedLen, 64)
	}

	// Host monotonic alignment expansion: expand priorMeans & priorLogVars from [1, textLen, flowCh]
	// to [1, melLen, flowCh] directly on host so Stage 2's shape depends ONLY on melLen (eliminating
	// textLen x melLen cross-product compilations on static-shape backends such as XLA).
	flowCh := cfg.FlowSize
	var priorMeansFlat, priorLogVarsFlat []float32
	priorMeansT.ConstFlatData(func(flat any) {
		src := flat.([]float32)
		priorMeansFlat = make([]float32, len(src))
		copy(priorMeansFlat, src)
	})
	priorLogVarsT.ConstFlatData(func(flat any) {
		src := flat.([]float32)
		priorLogVarsFlat = make([]float32, len(src))
		copy(priorLogVarsFlat, src)
	})

	expMeansFlat := make([]float32, melLen*flowCh)
	expLogVarsFlat := make([]float32, melLen*flowCh)
	outputMaskFlat := make([]float32, melLen)
	frame := 0
	for tokIdx, d := range durations {
		srcOff := tokIdx * flowCh
		for range int(d) {
			if frame >= predictedLen {
				break
			}
			dstOff := frame * flowCh
			copy(expMeansFlat[dstOff:dstOff+flowCh], priorMeansFlat[srcOff:srcOff+flowCh])
			copy(expLogVarsFlat[dstOff:dstOff+flowCh], priorLogVarsFlat[srcOff:srcOff+flowCh])
			outputMaskFlat[frame] = 1.0
			frame++
		}
	}
	// If all durations were 0 (predictedLen == 1), frame 0 stays valid with token 0 (matches PyTorch).
	if totalFrames == 0 {
		copy(expMeansFlat[:flowCh], priorMeansFlat[:flowCh])
		copy(expLogVarsFlat[:flowCh], priorLogVarsFlat[:flowCh])
		outputMaskFlat[0] = 1.0
	}

	priorNoiseFlat := make([]float32, melLen*flowCh)
	if len(c.customPriorNoise) > 0 {
		if len(c.customPriorNoise) != predictedLen*flowCh {
			return nil, fmt.Errorf("vits: custom priorNoise len %d != expected %d (T_mel=%d)",
				len(c.customPriorNoise), predictedLen*flowCh, predictedLen)
		}
		for i := range predictedLen * flowCh {
			priorNoiseFlat[i] = c.customPriorNoise[i] * float32(c.noiseScale)
		}
	} else if c.noiseScale != 0 {
		for i := range predictedLen * flowCh {
			priorNoiseFlat[i] = float32(rng.NormFloat64() * c.noiseScale)
		}
	}

	expMeansT := tensors.FromFlatDataAndDimensions(expMeansFlat, 1, melLen, flowCh)
	expLogVarsT := tensors.FromFlatDataAndDimensions(expLogVarsFlat, 1, melLen, flowCh)
	outputMaskT := tensors.FromFlatDataAndDimensions(outputMaskFlat, 1, melLen, 1)
	priorNoiseT := tensors.FromFlatDataAndDimensions(priorNoiseFlat, 1, melLen, flowCh)
	defer expMeansT.FinalizeAll()
	defer expLogVarsT.FinalizeAll()
	defer outputMaskT.FinalizeAll()
	defer priorNoiseT.FinalizeAll()

	// 4. Run Stage 2 (Prior Sampling + Inverse Flow + HiFi-GAN Decoder).
	exec2, err := s.getStage2Exec(melLen)
	if err != nil {
		return nil, fmt.Errorf("vits: failed compiling Stage 2 graph: %w", err)
	}
	var stage2Outs []*tensors.Tensor
	if s.hasSpeakerExec {
		stage2Outs, err = exec2.Call(expMeansT, expLogVarsT, outputMaskT, priorNoiseT, speakerT)
	} else {
		stage2Outs, err = exec2.Call(expMeansT, expLogVarsT, outputMaskT, priorNoiseT)
	}
	if err != nil {
		return nil, fmt.Errorf("vits: Stage 2 execution failed: %w", err)
	}
	waveformT := stage2Outs[0]
	defer waveformT.FinalizeAll()

	// Slice output waveform to exact valid sample length predictedLen * HopLength().
	validSamples := predictedLen * cfg.HopLength()
	var samples []float32
	waveformT.ConstFlatData(func(flat any) {
		src := flat.([]float32)
		n := min(validSamples, len(src))
		samples = make([]float32, n)
		copy(samples, src[:n])
	})

	return &SynthesizeResult{
		Audio:           audio.New(samples, cfg.SamplingRate),
		TokenIDs:        ids,
		Durations:       durations,
		PredictedLength: predictedLen,
	}, nil
}

func (s *Synthesizer) getStage1Exec(textLen int) (*model.Exec, error) {
	s.mu.Lock()
	defer s.mu.Unlock()

	if s.dynamicShapes {
		if s.stage1Dynamic != nil {
			return s.stage1Dynamic, nil
		}
		exec, err := s.newStage1Exec()
		if err != nil {
			return nil, err
		}
		cfg := s.model.Config
		dynAxes := [][]string{
			{"batch", "text_len"},
			{"batch", "text_len"},
			{"batch", "text_len", ""},
		}
		dynShapes := []shapes.Shape{
			shapes.MakeDynamic(dtypes.Int32, []int{shapes.DynamicDim, shapes.DynamicDim}, []string{"batch", "text_len"}),
			shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, shapes.DynamicDim}, []string{"batch", "text_len"}),
			shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, shapes.DynamicDim, cfg.DepthSeparableChannels}, []string{"batch", "text_len", ""}),
		}
		if s.hasSpeakerExec {
			dynAxes = append(dynAxes, []string{"batch"})
			dynShapes = append(dynShapes, shapes.MakeDynamic(dtypes.Int32, []int{shapes.DynamicDim}, []string{"batch"}))
		}
		exec.WithDynamicAxes(dynAxes...)
		if _, err := exec.Compile(dynShapes...); err != nil {
			exec.Finalize()
			return nil, err
		}
		s.stage1Dynamic = exec
		return exec, nil
	}

	if exec, ok := s.stage1Static[textLen]; ok {
		return exec, nil
	}
	exec, err := s.newStage1Exec()
	if err != nil {
		return nil, err
	}
	s.stage1Static[textLen] = exec
	return exec, nil
}

func (s *Synthesizer) newStage1Exec() (*model.Exec, error) {
	if s.hasSpeakerExec {
		return model.NewExec(s.backend, s.store, func(scope *model.Scope, inputIDs, mask, durNoise, speakerID *graph.Node) []*graph.Node {
			pm, plv, ld := s.model.BuildTextAndDurationGraph(scope, inputIDs, mask, durNoise, speakerID)
			return []*graph.Node{pm, plv, ld}
		})
	}
	return model.NewExec(s.backend, s.store, func(scope *model.Scope, inputIDs, mask, durNoise *graph.Node) []*graph.Node {
		pm, plv, ld := s.model.BuildTextAndDurationGraph(scope, inputIDs, mask, durNoise, nil)
		return []*graph.Node{pm, plv, ld}
	})
}

func (s *Synthesizer) getStage2Exec(melLen int) (*model.Exec, error) {
	s.mu.Lock()
	defer s.mu.Unlock()

	if s.dynamicShapes {
		if s.stage2Dynamic != nil {
			return s.stage2Dynamic, nil
		}
		exec, err := s.newStage2Exec()
		if err != nil {
			return nil, err
		}
		cfg := s.model.Config
		dynAxes := [][]string{
			{"batch", "mel_len", ""},
			{"batch", "mel_len", ""},
			{"batch", "mel_len", ""},
			{"batch", "mel_len", ""},
		}
		dynShapes := []shapes.Shape{
			shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, shapes.DynamicDim, cfg.FlowSize}, []string{"batch", "mel_len", ""}),
			shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, shapes.DynamicDim, cfg.FlowSize}, []string{"batch", "mel_len", ""}),
			shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, shapes.DynamicDim, 1}, []string{"batch", "mel_len", ""}),
			shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, shapes.DynamicDim, cfg.FlowSize}, []string{"batch", "mel_len", ""}),
		}
		if s.hasSpeakerExec {
			dynAxes = append(dynAxes, []string{"batch"})
			dynShapes = append(dynShapes, shapes.MakeDynamic(dtypes.Int32, []int{shapes.DynamicDim}, []string{"batch"}))
		}
		exec.WithDynamicAxes(dynAxes...)
		if _, err := exec.Compile(dynShapes...); err != nil {
			exec.Finalize()
			return nil, err
		}
		s.stage2Dynamic = exec
		return exec, nil
	}

	if exec, ok := s.stage2Static[melLen]; ok {
		return exec, nil
	}
	exec, err := s.newStage2Exec()
	if err != nil {
		return nil, err
	}
	s.stage2Static[melLen] = exec
	return exec, nil
}

func (s *Synthesizer) newStage2Exec() (*model.Exec, error) {
	if s.hasSpeakerExec {
		return model.NewExec(s.backend, s.store, func(scope *model.Scope, expMeans, expLogVars, outMask, priorNoise, speakerID *graph.Node) *graph.Node {
			return s.model.BuildFlowAndDecoderGraph(scope, expMeans, expLogVars, outMask, priorNoise, speakerID)
		})
	}
	return model.NewExec(s.backend, s.store, func(scope *model.Scope, expMeans, expLogVars, outMask, priorNoise *graph.Node) *graph.Node {
		return s.model.BuildFlowAndDecoderGraph(scope, expMeans, expLogVars, outMask, priorNoise, nil)
	})
}

// twoBitBucket rounds n up to the smallest integer >= max(n, minLen) representable with
// at most 2 leading set bits (e.g., 16, 24, 32, 48, 64, 96, 128, 192, 256, ...), capping
// padding overhead at <= 33% while keeping static-shape JIT caches compact.
func twoBitBucket(n, minLen int) int {
	if n <= minLen {
		return minLen
	}
	// Find highest power of 2 <= n-1.
	p := 1
	for p*2 < n {
		p *= 2
	}
	// Candidates are p + p/2 (1.5*p) or 2*p.
	mid := p + p/2
	if n <= mid {
		return mid
	}
	return 2 * p
}
