// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package classify

import (
	"encoding/json"
	"fmt"
	"strconv"
	"strings"

	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/go-huggingface/hub"
)

// Config holds the parsed HuggingFace config.json fields for supported image
// classification architectures (ViT / DeiT and ResNet).
type Config struct {
	ModelType     string            `json:"model_type"`
	Architectures []string          `json:"architectures,omitempty"`
	TorchDType    string            `json:"torch_dtype,omitempty"`
	NumChannels   int               `json:"num_channels,omitempty"`
	NumLabels     int               `json:"num_labels,omitempty"`
	ID2Label      map[string]string `json:"id2label,omitempty"`
	HiddenAct     string            `json:"hidden_act,omitempty"`

	// ViT / DeiT fields.
	ImageSize         int     `json:"image_size,omitempty"`
	PatchSize         int     `json:"patch_size,omitempty"`
	HiddenSize        int     `json:"hidden_size,omitempty"`
	IntermediateSize  int     `json:"intermediate_size,omitempty"`
	NumHiddenLayers   int     `json:"num_hidden_layers,omitempty"`
	NumAttentionHeads int     `json:"num_attention_heads,omitempty"`
	LayerNormEps      float64 `json:"layer_norm_eps,omitempty"`
	QKVBias           *bool   `json:"qkv_bias,omitempty"`

	// ResNet fields.
	EmbeddingSize          int    `json:"embedding_size,omitempty"`
	HiddenSizes            []int  `json:"hidden_sizes,omitempty"`
	Depths                 []int  `json:"depths,omitempty"`
	LayerType              string `json:"layer_type,omitempty"`
	DownsampleInFirstStage bool   `json:"downsample_in_first_stage,omitempty"`
}

// LoadConfig reads and validates config.json from repo.
func LoadConfig(repo *hub.Repo) (*Config, error) {
	if repo == nil {
		return nil, fmt.Errorf("classify.LoadConfig: repo cannot be nil")
	}
	data, err := repo.ReadFile("config.json")
	if err != nil {
		return nil, fmt.Errorf("classify.LoadConfig: failed reading config.json: %w", err)
	}
	cfg := &Config{}
	if err := json.Unmarshal(data, cfg); err != nil {
		return nil, fmt.Errorf("classify.LoadConfig: failed parsing config.json: %w", err)
	}
	cfg.applyDefaults()
	if err := cfg.validate(); err != nil {
		return nil, err
	}
	return cfg, nil
}

// LoadID2Label reads just the id2label map from a repository's config.json (if present).
// Useful for ONNX models that don't use a SafeTensors Config.
func LoadID2Label(repo *hub.Repo) map[int]string {
	if repo == nil {
		return nil
	}
	data, err := repo.ReadFile("config.json")
	if err != nil {
		return nil
	}
	var partial struct {
		ID2Label map[string]string `json:"id2label"`
	}
	if err := json.Unmarshal(data, &partial); err != nil || len(partial.ID2Label) == 0 {
		return nil
	}
	out := make(map[int]string, len(partial.ID2Label))
	for k, v := range partial.ID2Label {
		if id, err := strconv.Atoi(k); err == nil {
			out[id] = v
		}
	}
	return out
}

func (c *Config) applyDefaults() {
	if c.NumChannels <= 0 {
		c.NumChannels = 3
	}
	if c.NumLabels <= 0 && len(c.ID2Label) > 0 {
		c.NumLabels = len(c.ID2Label)
	}
	switch strings.ToLower(c.ModelType) {
	case "vit", "deit":
		if c.ImageSize <= 0 {
			c.ImageSize = 224
		}
		if c.PatchSize <= 0 {
			c.PatchSize = 16
		}
		if c.LayerNormEps <= 0 {
			c.LayerNormEps = 1e-12
		}
		if c.HiddenAct == "" {
			c.HiddenAct = "gelu"
		}
		if c.QKVBias == nil {
			t := true
			c.QKVBias = &t
		}
	case "resnet":
		if c.EmbeddingSize <= 0 {
			c.EmbeddingSize = 64
		}
		if c.HiddenAct == "" {
			c.HiddenAct = "relu"
		}
		if c.LayerType == "" {
			c.LayerType = "bottleneck"
		}
		if c.ImageSize <= 0 {
			c.ImageSize = 224
		}
	}
}

func (c *Config) validate() error {
	switch strings.ToLower(c.ModelType) {
	case "vit", "deit":
		if c.HiddenSize <= 0 || c.NumHiddenLayers <= 0 || c.NumAttentionHeads <= 0 {
			return fmt.Errorf("classify: invalid ViT config (hidden_size=%d, num_hidden_layers=%d, num_attention_heads=%d)",
				c.HiddenSize, c.NumHiddenLayers, c.NumAttentionHeads)
		}
		if c.HiddenSize%c.NumAttentionHeads != 0 {
			return fmt.Errorf("classify: ViT hidden_size (%d) not divisible by num_attention_heads (%d)",
				c.HiddenSize, c.NumAttentionHeads)
		}
		if c.ImageSize%c.PatchSize != 0 {
			return fmt.Errorf("classify: ViT image_size (%d) not divisible by patch_size (%d)",
				c.ImageSize, c.PatchSize)
		}
		if c.IntermediateSize <= 0 {
			c.IntermediateSize = 4 * c.HiddenSize
		}
	case "resnet":
		if len(c.Depths) == 0 || len(c.Depths) != len(c.HiddenSizes) {
			return fmt.Errorf("classify: invalid ResNet config (depths=%v, hidden_sizes=%v)", c.Depths, c.HiddenSizes)
		}
		if c.LayerType != "bottleneck" && c.LayerType != "basic" {
			return fmt.Errorf("classify: unsupported ResNet layer_type %q", c.LayerType)
		}
	default:
		return fmt.Errorf("classify: unsupported SafeTensors image classification model_type %q (architectures=%v)",
			c.ModelType, c.Architectures)
	}
	if c.NumLabels <= 0 {
		return fmt.Errorf("classify: num_labels must be > 0 (got %d)", c.NumLabels)
	}
	return nil
}

// PreferredDType returns the GoMLX dtype indicated by config.json's torch_dtype
// (defaulting to Float32).
func (c *Config) PreferredDType() dtypes.DType {
	switch strings.ToLower(c.TorchDType) {
	case "float16", "fp16":
		return dtypes.Float16
	case "bfloat16", "bf16":
		return dtypes.BFloat16
	default:
		return dtypes.Float32
	}
}

// Label returns the human-readable class label for classID, or "" if unknown.
func (c *Config) Label(classID int) string {
	if c == nil || len(c.ID2Label) == 0 {
		return ""
	}
	return c.ID2Label[strconv.Itoa(classID)]
}
