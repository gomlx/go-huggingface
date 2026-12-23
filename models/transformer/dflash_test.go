package transformer

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestMapGGUFDFlashTensorName(t *testing.T) {
	cases := []struct {
		ggufName  string
		wantScope []string
		wantVar   string
	}{
		{"fc.weight", []string{"fc", "dense"}, "weights"},
		{"enc.output_norm.weight", []string{"hidden_norm", "rms_norm"}, "scale"},
		{"output_norm.weight", []string{"final_norm", "rms_norm"}, "scale"},
		{"selector_hidden.weight", []string{"candidate_selector", "hidden_projection", "dense"}, "weights"},
		{"selector_predecessor.weight", []string{"candidate_selector"}, "predecessor_codebook"},
		{"selector_successor.weight", []string{"candidate_selector"}, "successor_codebook"},
		{"blk.0.attn_conv_base", []string{"layer_0", "attention_conv"}, "base_kernel"},
		{"blk.0.attn_conv_proj.weight", []string{"layer_0", "attention_conv", "kernel_projection", "dense"}, "weights"},
		{"blk.0.attn_norm.weight", []string{"layer_0", "input_norm", "rms_norm"}, "scale"},
		{"blk.2.attn_q.weight", []string{"layer_2", "self_attn", "MultiHeadAttention", "query", "dense"}, "weights"},
		{"blk.2.attn_k_norm.weight", []string{"layer_2", "self_attn", "MultiHeadAttention", "key", "rms_norm"}, "scale"},
		{"blk.4.ffn_norm.weight", []string{"layer_4", "post_attention_norm", "rms_norm"}, "scale"},
		{"blk.4.ffn_conv_base", []string{"layer_4", "mlp_conv"}, "base_kernel"},
		{"blk.4.ffn_conv_proj.weight", []string{"layer_4", "mlp_conv", "kernel_projection", "dense"}, "weights"},
		{"blk.4.ffn_gate.weight", []string{"layer_4", "mlp", "gate_proj", "dense"}, "weights"},
		{"blk.4.ffn_up.weight", []string{"layer_4", "mlp", "up_proj", "dense"}, "weights"},
		{"blk.4.ffn_down.weight", []string{"layer_4", "mlp", "down_proj", "dense"}, "weights"},
	}
	for _, tc := range cases {
		scope, varName, ok := mapGGUFDFlashTensorName(tc.ggufName)
		require.True(t, ok, "expected %q to map", tc.ggufName)
		assert.Equal(t, tc.wantScope, scope, tc.ggufName)
		assert.Equal(t, tc.wantVar, varName, tc.ggufName)
	}
}

func TestSelectDFlashGGUFFile(t *testing.T) {
	files := []string{
		"dflash-Muse-Glimmer-1.5-30B-INT4-Q8_0.gguf",
		"dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
	}
	got, err := SelectDFlashGGUFFile(files, "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf")
	require.NoError(t, err)
	assert.Equal(t, "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", got)

	_, err = SelectDFlashGGUFFile(nil, "any.gguf")
	assert.Error(t, err)
}
