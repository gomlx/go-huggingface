// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

// Package vits implements Hugging Face VITS (Variational Inference with adversarial learning
// for end-to-end Text-to-Speech) models in GoMLX, including Meta's Massively Multilingual
// Speech (MMS-TTS) per-language checkpoints (facebook/mms-tts-<iso639-3>).
package vits

import (
	"encoding/json"
	"fmt"

	"github.com/gomlx/go-huggingface/hub"
)

const (
	// RepoMMSEng is the Hugging Face repository ID for Meta's English MMS-TTS checkpoint.
	RepoMMSEng = "facebook/mms-tts-eng"
)

// RepoMMS returns the Hugging Face repository ID for Meta's MMS-TTS checkpoint for the given
// ISO 639-3 language code (e.g., "eng", "spa", "fra", "deu", "por", "ara").
func RepoMMS(langISO639_3 string) string {
	return "facebook/mms-tts-" + langISO639_3
}

// Config mirrors Hugging Face's VitsConfig (config.json).
type Config struct {
	ModelType     string   `json:"model_type"`
	Architectures []string `json:"architectures"`

	VocabSize             int     `json:"vocab_size"`
	HiddenSize            int     `json:"hidden_size"`
	NumHiddenLayers       int     `json:"num_hidden_layers"`
	NumAttentionHeads     int     `json:"num_attention_heads"`
	WindowSize            int     `json:"window_size"`
	UseBias               *bool   `json:"use_bias"`
	FFNDim                int     `json:"ffn_dim"`
	FFNKernelSize         int     `json:"ffn_kernel_size"`
	HiddenAct             string  `json:"hidden_act"`
	LayerNormEps          float64 `json:"layer_norm_eps"`
	FlowSize              int     `json:"flow_size"`
	SpectrogramBins       int     `json:"spectrogram_bins"`
	SamplingRate          int     `json:"sampling_rate"`
	LeakyReluSlope        float64 `json:"leaky_relu_slope"`

	// Speaker conditioning (multi-speaker models)
	NumSpeakers          int `json:"num_speakers"`
	SpeakerEmbeddingSize int `json:"speaker_embedding_size"`

	// WaveNet / normalizing flow
	PriorEncoderNumFlows        int `json:"prior_encoder_num_flows"`
	PriorEncoderNumWaveNetLayer int `json:"prior_encoder_num_wavenet_layers"`
	WaveNetKernelSize           int `json:"wavenet_kernel_size"`
	WaveNetDilationRate         int `json:"wavenet_dilation_rate"`

	// Duration predictor
	UseStochasticDurationPrediction *bool   `json:"use_stochastic_duration_prediction"`
	DurationPredictorFilterChannels int     `json:"duration_predictor_filter_channels"`
	DurationPredictorKernelSize     int     `json:"duration_predictor_kernel_size"`
	DurationPredictorNumFlows       int     `json:"duration_predictor_num_flows"`
	DurationPredictorFlowBins       int     `json:"duration_predictor_flow_bins"`
	DurationPredictorTailBound      float64 `json:"duration_predictor_tail_bound"`
	DepthSeparableChannels          int     `json:"depth_separable_channels"`
	DepthSeparableNumLayers         int     `json:"depth_separable_num_layers"`

	// HiFi-GAN waveform decoder
	UpsampleInitialChannel int     `json:"upsample_initial_channel"`
	UpsampleRates          []int   `json:"upsample_rates"`
	UpsampleKernelSizes    []int   `json:"upsample_kernel_sizes"`
	ResBlockKernelSizes    []int   `json:"resblock_kernel_sizes"`
	ResBlockDilationSizes  [][]int `json:"resblock_dilation_sizes"`

	// Default synthesis hyperparameters
	SpeakingRate       float64 `json:"speaking_rate"`
	NoiseScale         float64 `json:"noise_scale"`
	NoiseScaleDuration float64 `json:"noise_scale_duration"`
}

// ParseConfig unmarshals config.json bytes into a Config and applies VitsConfig defaults.
func ParseConfig(data []byte) (*Config, error) {
	c := &Config{}
	if err := json.Unmarshal(data, c); err != nil {
		return nil, fmt.Errorf("vits: failed to parse config.json: %w", err)
	}
	c.applyDefaults()
	if err := c.validate(); err != nil {
		return nil, err
	}
	return c, nil
}

// LoadConfig reads and parses config.json from the given Hugging Face repository.
func LoadConfig(repo *hub.Repo) (*Config, error) {
	data, err := repo.ReadFile("config.json")
	if err != nil {
		return nil, fmt.Errorf("vits: failed to read config.json: %w", err)
	}
	return ParseConfig(data)
}

func boolPtr(v bool) *bool { return &v }

func (c *Config) applyDefaults() {
	if c.HiddenSize == 0 {
		c.HiddenSize = 192
	}
	if c.NumHiddenLayers == 0 {
		c.NumHiddenLayers = 6
	}
	if c.NumAttentionHeads == 0 {
		c.NumAttentionHeads = 2
	}
	if c.UseBias == nil {
		c.UseBias = boolPtr(true)
	}
	if c.FFNDim == 0 {
		c.FFNDim = 768
	}
	if c.FFNKernelSize == 0 {
		c.FFNKernelSize = 3
	}
	if c.HiddenAct == "" {
		c.HiddenAct = "relu"
	}
	if c.LayerNormEps == 0 {
		c.LayerNormEps = 1e-5
	}
	if c.FlowSize == 0 {
		c.FlowSize = 192
	}
	if c.SamplingRate == 0 {
		c.SamplingRate = 16000
	}
	if c.LeakyReluSlope == 0 {
		c.LeakyReluSlope = 0.1
	}
	if c.PriorEncoderNumFlows == 0 {
		c.PriorEncoderNumFlows = 4
	}
	if c.PriorEncoderNumWaveNetLayer == 0 {
		c.PriorEncoderNumWaveNetLayer = 4
	}
	if c.WaveNetKernelSize == 0 {
		c.WaveNetKernelSize = 5
	}
	if c.WaveNetDilationRate == 0 {
		c.WaveNetDilationRate = 1
	}
	if c.UseStochasticDurationPrediction == nil {
		c.UseStochasticDurationPrediction = boolPtr(true)
	}
	if c.DurationPredictorFilterChannels == 0 {
		c.DurationPredictorFilterChannels = 256
	}
	if c.DurationPredictorKernelSize == 0 {
		c.DurationPredictorKernelSize = 3
	}
	if c.DurationPredictorNumFlows == 0 {
		c.DurationPredictorNumFlows = 4
	}
	if c.DurationPredictorFlowBins == 0 {
		c.DurationPredictorFlowBins = 10
	}
	if c.DurationPredictorTailBound == 0 {
		c.DurationPredictorTailBound = 5.0
	}
	if c.DepthSeparableChannels == 0 {
		c.DepthSeparableChannels = 2
	}
	if c.DepthSeparableNumLayers == 0 {
		c.DepthSeparableNumLayers = 3
	}
	if c.UpsampleInitialChannel == 0 {
		c.UpsampleInitialChannel = 512
	}
	if len(c.UpsampleRates) == 0 {
		c.UpsampleRates = []int{8, 8, 2, 2}
	}
	if len(c.UpsampleKernelSizes) == 0 {
		c.UpsampleKernelSizes = []int{16, 16, 4, 4}
	}
	if len(c.ResBlockKernelSizes) == 0 {
		c.ResBlockKernelSizes = []int{3, 7, 11}
	}
	if len(c.ResBlockDilationSizes) == 0 {
		c.ResBlockDilationSizes = [][]int{{1, 3, 5}, {1, 3, 5}, {1, 3, 5}}
	}
	if c.SpeakingRate == 0 {
		c.SpeakingRate = 1.0
	}
	if c.NoiseScale == 0 {
		c.NoiseScale = 0.667
	}
	if c.NoiseScaleDuration == 0 {
		c.NoiseScaleDuration = 0.8
	}
}

func (c *Config) validate() error {
	if c.VocabSize <= 0 {
		return fmt.Errorf("vits: invalid vocab_size %d", c.VocabSize)
	}
	if c.HiddenSize%c.NumAttentionHeads != 0 {
		return fmt.Errorf("vits: hidden_size (%d) must be divisible by num_attention_heads (%d)",
			c.HiddenSize, c.NumAttentionHeads)
	}
	if len(c.UpsampleRates) != len(c.UpsampleKernelSizes) {
		return fmt.Errorf("vits: upsample_rates len (%d) != upsample_kernel_sizes len (%d)",
			len(c.UpsampleRates), len(c.UpsampleKernelSizes))
	}
	if len(c.ResBlockKernelSizes) != len(c.ResBlockDilationSizes) {
		return fmt.Errorf("vits: resblock_kernel_sizes len (%d) != resblock_dilation_sizes len (%d)",
			len(c.ResBlockKernelSizes), len(c.ResBlockDilationSizes))
	}
	if c.FlowSize%2 != 0 {
		return fmt.Errorf("vits: flow_size (%d) must be even", c.FlowSize)
	}
	if c.DepthSeparableChannels%2 != 0 {
		return fmt.Errorf("vits: depth_separable_channels (%d) must be even", c.DepthSeparableChannels)
	}
	return nil
}

// HopLength returns the total waveform upsampling factor (product of UpsampleRates),
// i.e. the number of output audio samples per acoustic frame (256 for MMS-TTS).
func (c *Config) HopLength() int {
	prod := 1
	for _, r := range c.UpsampleRates {
		prod *= r
	}
	return prod
}

// UseStochasticDuration reports whether stochastic duration prediction is enabled.
func (c *Config) UseStochasticDuration() bool {
	return c.UseStochasticDurationPrediction == nil || *c.UseStochasticDurationPrediction
}

// AttentionUseBias reports whether attention Q/K/V/O projections include biases.
func (c *Config) AttentionUseBias() bool {
	return c.UseBias == nil || *c.UseBias
}
