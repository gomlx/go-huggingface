package transformer

import (
	"encoding/json"
)

// Config represents standard HuggingFace config.json.
type Config struct {
	Architectures     []string `json:"architectures"`
	HiddenSize        int      `json:"hidden_size"`
	NumHiddenLayers   int      `json:"num_hidden_layers"`
	NumAttentionHeads int      `json:"num_attention_heads"`
	HeadDim           int      `json:"head_dim"`
	GlobalHeadDim     int      `json:"global_head_dim"`
	IntermediateSize  int      `json:"intermediate_size"`
	NumKeyValueHeads  int      `json:"num_key_value_heads"`
	NumKVSharedLayers int      `json:"num_kv_shared_layers"`
	UseDoubleWideMLP  bool     `json:"use_double_wide_mlp"`
	RMSNormEps            float64  `json:"rms_norm_eps"`
	PostNormEps           float64  `json:"post_norm_eps"`
	LayerNormEps          float64  `json:"layer_norm_eps"`
	AttentionLogitCap     float64  `json:"attention_logit_cap"`
	AttnLogitSoftcapping  float64  `json:"attn_logit_softcapping"`
	FinalLogitSoftcapping float64  `json:"final_logit_softcapping"`
	QueryPreAttnScalar    float64  `json:"query_pre_attn_scalar"`
	QKScaleFactor         float64  `json:"qk_scale_factor"`
	OutputMultiplier      float64  `json:"output_multiplier"`
	LayerRoPETheta        []float64 `json:"layer_rope_theta"`

	QuantizationConfig    *QuantizationConfig          `json:"quantization_config"`
	PerTensorQuantization *PerTensorQuantizationConfig `json:"per_tensor_quantization"`

	HiddenSizePerLayerInput int      `json:"hidden_size_per_layer_input"`
	VocabSizePerLayerInput  int      `json:"vocab_size_per_layer_input"`

	// RoPE Positional Embedder
	RoPETheta      float64               `json:"rope_theta"`
	RoPEScaling    RoPEScaling           `json:"rope_scaling"`
	RoPEParameters map[string]RoPEParams `json:"rope_parameters"`

	// RoPELocalBaseFreq is the Theta used by sliding attention layers (or so the AI says).
	RoPELocalBaseFreq float64 `json:"rope_local_base_freq"`

	HiddenActivation      string `json:"hidden_activation"`
	HiddenAct             string `json:"hidden_act"`
	MaxPositionEmbeddings int    `json:"max_position_embeddings"`
	ModelType             string `json:"model_type"`
	TorchDtype            string `json:"torch_dtype"`
	DType                 string `json:"dtype"`
	VocabSize             int    `json:"vocab_size"`
	PadTokenID            int    `json:"pad_token_id"`

	// SlidingWindow is the size of the sliding window for sliding attention layers.
	SlidingWindow int `json:"sliding_window"`

	// LayerTypes: known values are "full_attention", "sliding_attention", "linear_attention", "mlp"
	LayerTypes []string `json:"layer_types"`

	// Qwen3.5 / Hybrid Linear Attention (Gated DeltaNet / Gated Delta Product) configuration.
	AttnOutputGate        bool   `json:"attn_output_gate"`
	FullAttentionInterval int    `json:"full_attention_interval"`
	LinearConvKernelDim   int    `json:"linear_conv_kernel_dim"`
	LinearKeyHeadDim      int    `json:"linear_key_head_dim"`
	LinearValueHeadDim    int    `json:"linear_value_head_dim"`
	LinearNumKeyHeads     int    `json:"linear_num_key_heads"`
	LinearNumValueHeads   int    `json:"linear_num_value_heads"`
	LinearNumHouseholder  int    `json:"linear_num_householder"`
	MambaSSMDType         string `json:"mamba_ssm_dtype"`
	TieWordEmbeddings     *bool  `json:"tie_word_embeddings"`

	// Dory2.0 looped / latent-recurrent transformer configuration.
	NumInputLayers             int    `json:"n_input_layers"`
	NumRecurrentLayers         int    `json:"n_recurrent_layers"`
	NumOutputLayers            int    `json:"n_output_layers"`
	NumRecurrentLoops          int    `json:"n_recurrent_loops"`
	RecurrentKVCacheMode       string `json:"recurrent_kv_cache_mode"`
	LoopConditioningHiddenSize int    `json:"loop_conditioning_hidden_size"`
	LoopConditioningMaxLoops   int    `json:"loop_conditioning_max_loops"`
	LoopAdapterRank            int    `json:"loop_adapter_rank"`
	LoopInputMixing            *bool  `json:"loop_input_mixing"`

	Extra map[string]any `json:"-"`
}

type RoPEScaling struct {
	Factor float64 `json:"factor"`

	// Type: "linear"
	Type string `json:"rope_type"`
}

type RoPEParams struct {
	RopeTheta           float64 `json:"rope_theta"`
	RopeType            string  `json:"rope_type"`
	PartialRotaryFactor float64 `json:"partial_rotary_factor"`
}

// QuantizationConfig captures HuggingFace quantization_config metadata (e.g. NVIDIA ModelOpt NVFP4).
type QuantizationConfig struct {
	QuantMethod     string                        `json:"quant_method"`
	QuantAlgo       string                        `json:"quant_algo"`
	GroupSize       int                           `json:"group_size"`
	ExcludeModules  []string                      `json:"exclude_modules"`
	QuantizedLayers map[string]QuantizedLayerSpec `json:"quantized_layers"`
}

// QuantizedLayerSpec describes a per-layer quantization entry inside ModelOpt MIXED_PRECISION configs.
type QuantizedLayerSpec struct {
	QuantAlgo string `json:"quant_algo"`
	GroupSize int    `json:"group_size"`
}

// PerTensorQuantizationConfig captures per-matrix mixed-precision quantization metadata
// (e.g. NVIDIA Dory2.0 NVFP4 checkpoints combining NVFP4, MXFP8, and BF16 matrices).
type PerTensorQuantizationConfig struct {
	Version     int    `json:"version"`
	Recipe      string `json:"recipe"`
	Allocation  string `json:"allocation"`
	Activations string `json:"activations"`
	Execution   string `json:"execution"`
}

func (c *Config) unmarshalSection(data []byte) error {
	// Parse rope_parameters separately because HuggingFace configs use either:
	// - a per-layer-type map {"full_attention": {...}, "sliding_attention": {...}} (e.g. Gemma 4), or
	// - a flat object {"rope_theta": ..., "partial_rotary_factor": ..., "rope_type": ...} (e.g. Qwen3.5).
	type wrapper Config
	type rawConfig struct {
		*wrapper
		RawRoPEParameters json.RawMessage `json:"rope_parameters"`
	}
	rc := rawConfig{wrapper: (*wrapper)(c)}
	if err := json.Unmarshal(data, &rc); err != nil {
		return err
	}
	if len(rc.RawRoPEParameters) > 0 && string(rc.RawRoPEParameters) != "null" {
		var perLayer map[string]RoPEParams
		if err := json.Unmarshal(rc.RawRoPEParameters, &perLayer); err == nil && len(perLayer) > 0 {
			c.RoPEParameters = perLayer
		} else {
			var flat RoPEParams
			if err := json.Unmarshal(rc.RawRoPEParameters, &flat); err == nil {
				c.RoPEParameters = map[string]RoPEParams{"default": flat}
				if c.RoPETheta == 0 && flat.RopeTheta > 0 {
					c.RoPETheta = flat.RopeTheta
				}
			}
		}
	}
	return nil
}

func (c *Config) UnmarshalJSON(data []byte) error {
	if err := c.unmarshalSection(data); err != nil {
		return err
	}
	if err := json.Unmarshal(data, &c.Extra); err != nil {
		return err
	}
	if textConfigRaw, ok := c.Extra["text_config"]; ok {
		textConfigBytes, err := json.Marshal(textConfigRaw)
		if err == nil {
			_ = c.unmarshalSection(textConfigBytes)
		}
	}
	return nil
}

const DefaultQueryPrompt = "Instruct: Given a query, retrieve documents that answer the query \nQuery: "

// SentenceTransformerConfig represents config_sentence_transformers.json (optional)
type SentenceTransformerConfig struct {
	Extra             map[string]any    `json:"-"`
	Prompts           map[string]string `json:"prompts"`
	DefaultPromptName string            `json:"default_prompt_name"`
	SimilarityFnName  string            `json:"similarity_fn_name"`
}

func (c *SentenceTransformerConfig) UnmarshalJSON(data []byte) error {
	type wrapper SentenceTransformerConfig
	if err := json.Unmarshal(data, (*wrapper)(c)); err != nil {
		return err
	}
	return json.Unmarshal(data, &c.Extra)
}

// ModuleConfig represents an entry in modules.json
type ModuleConfig struct {
	Idx   int            `json:"idx"`
	Name  string         `json:"name"`
	Path  string         `json:"path"`
	Type  string         `json:"type"`
	Extra map[string]any `json:"-"`
}

func (m *ModuleConfig) UnmarshalJSON(data []byte) error {
	type wrapper ModuleConfig
	if err := json.Unmarshal(data, (*wrapper)(m)); err != nil {
		return err
	}
	return json.Unmarshal(data, &m.Extra)
}

// PoolingConfig represents 1_Pooling/config.json
type PoolingConfig struct {
	PoolingModeMeanTokens bool           `json:"pooling_mode_mean_tokens"`
	PoolingModeClsToken   bool           `json:"pooling_mode_cls_token"`
	PoolingModeMaxTokens  bool           `json:"pooling_mode_max_tokens"`
	PoolingModeLastToken  bool           `json:"pooling_mode_lasttoken"`
	Extra                 map[string]any `json:"-"`
}

func (c *PoolingConfig) UnmarshalJSON(data []byte) error {
	type wrapper PoolingConfig
	if err := json.Unmarshal(data, (*wrapper)(c)); err != nil {
		return err
	}
	return json.Unmarshal(data, &c.Extra)
}
