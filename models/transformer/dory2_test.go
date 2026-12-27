package transformer

import (
	"math"
	"testing"

	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/go-huggingface/models/safetensors"
	"github.com/gomlx/gomlx/core/tensors"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestDecodeMXFP8Tensor(t *testing.T) {
	// 2 rows x 64 cols, block size 32 -> scale [2, 2].
	wRaw := make([]byte, 2*64)
	for i := range wRaw {
		wRaw[i] = 0x38 // 1.0 in FP8 E4M3FN
	}
	wRaw[1] = 0xBC // -1.5 in FP8 E4M3FN
	wRaw[32] = 0x40 // 2.0 in FP8 E4M3FN

	// E8M0 scales: 127 => 2^0=1.0, 128 => 2^1=2.0, 126 => 2^-1=0.5, 125 => 2^-2=0.25.
	scaleRaw := []byte{127, 128, 126, 125}

	wMeta := &safetensors.TensorMetadata{Name: "w", Dtype: "F8_E4M3", Shape: []int{2, 64}}
	sMeta := &safetensors.TensorMetadata{Name: "w_scale", Dtype: "U8", Shape: []int{2, 2}}

	// Float32 path
	f32T, err := decodeMXFP8Tensor(wMeta, wRaw, sMeta, scaleRaw, true)
	require.NoError(t, err)
	defer f32T.FinalizeAll()
	assert.Equal(t, dtypes.Float32, f32T.DType())
	assert.Equal(t, []int{2, 64}, f32T.Shape().Dimensions)
	f32Vals, err := tensors.CopyFlatData[float32](f32T)
	require.NoError(t, err)
	assert.Equal(t, float32(1.0), f32Vals[0])
	assert.Equal(t, float32(-1.5), f32Vals[1])
	assert.Equal(t, float32(4.0), f32Vals[32])  // 2.0 * 2^1
	assert.Equal(t, float32(0.5), f32Vals[64])  // 1.0 * 2^-1
	assert.Equal(t, float32(0.25), f32Vals[96]) // 1.0 * 2^-2

	// BFloat16 path
	bf16T, err := decodeMXFP8Tensor(wMeta, wRaw, sMeta, scaleRaw, false)
	require.NoError(t, err)
	defer bf16T.FinalizeAll()
	assert.Equal(t, dtypes.BFloat16, bf16T.DType())
	bf16Vals, err := tensors.CopyFlatData[bfloat16.BFloat16](bf16T)
	require.NoError(t, err)
	assert.InDelta(t, 1.0, bf16Vals[0].Float32(), 1e-3)
	assert.InDelta(t, -1.5, bf16Vals[1].Float32(), 1e-3)
	assert.InDelta(t, 4.0, bf16Vals[32].Float32(), 1e-3)
	assert.InDelta(t, 0.5, bf16Vals[64].Float32(), 1e-3)
	assert.InDelta(t, 0.25, bf16Vals[96].Float32(), 1e-3)
	assert.True(t, math.IsNaN(float64(e8m0Table[255])))
}

func TestDory2TensorNameMappingsParity(t *testing.T) {
	// Verify that SafeTensors and GGUF names for every Dory2.0 component map to the
	// EXACT same GoMLX scope path and variable name.
	layerTypes := []string{"linear_attention", "mlp", "full_attention"}

	type pair struct {
		stName       string
		ggufName     string
		isLinearAttn bool
	}
	pairs := []pair{
		{"model.embed_tokens.weight", "token_embd.weight", false},
		{"model.norm_f.weight", "output_norm.weight", false},
		{"lm_head.weight", "output.weight", false},
		{"model.loop_conditioner.mlp.0.weight", "loop_cond_up.weight", false},
		{"model.loop_conditioner.mlp.0.bias", "loop_cond_up.bias", false},
		{"model.loop_conditioner.mlp.2.weight", "loop_cond_down.weight", false},
		{"model.loop_conditioner.mlp.2.bias", "loop_cond_down.bias", false},
		{"model.loop_seam.entry_norm.weight", "loop_entry_norm.weight", false},
		{"model.loop_seam.entry_gamma.weight", "loop_entry_gamma.weight", false},
		{"model.loop_seam.entry_gamma.bias", "loop_entry_gamma.bias", false},
		{"model.loop_seam.entry_beta.weight", "loop_entry_beta.weight", false},
		{"model.loop_seam.entry_beta.bias", "loop_entry_beta.bias", false},
		{"model.loop_seam.exit_gate.weight", "loop_exit_gate.weight", false},
		{"model.loop_seam.exit_gate.bias", "loop_exit_gate.bias", false},
		{"model.loop_seam.input_mix.weight", "loop_input_mix.weight", false},
		{"model.loop_seam.input_mix.bias", "loop_input_mix.bias", false},
		{"model.state_update.proj.weight", "state_update.weight", false},
		{"model.state_update.proj.bias", "state_update.bias", false},
		{"model.state_update.base_alpha_raw", "state_alpha.weight", false},
		// Layer 0: linear_attention (GDP)
		{"model.layers.0.norm.weight", "blk.0.attn_norm.weight", true},
		{"model.layers.0.mixer.q_proj.weight", "blk.0.attn_q.weight", true},
		{"model.layers.0.mixer.k_proj.weight", "blk.0.attn_k.weight", true},
		{"model.layers.0.mixer.v_proj.weight", "blk.0.attn_v.weight", true},
		{"model.layers.0.mixer.z_proj.weight", "blk.0.attn_gate.weight", true},
		{"model.layers.0.mixer.a_proj.weight", "blk.0.ssm_alpha.weight", true},
		{"model.layers.0.mixer.b_proj.weight", "blk.0.ssm_beta.weight", true},
		{"model.layers.0.mixer.out_proj.weight", "blk.0.ssm_out.weight", true},
		{"model.layers.0.mixer.conv1d.weight", "blk.0.ssm_conv1d.weight", true},
		{"model.layers.0.mixer.A_log", "blk.0.ssm_a", true},
		{"model.layers.0.mixer.dt_bias", "blk.0.ssm_dt.bias", true},
		{"model.layers.0.mixer.norm.weight", "blk.0.ssm_norm.weight", true},
		// Layer 1: mlp
		{"model.layers.1.norm.weight", "blk.1.attn_norm.weight", false},
		{"model.layers.1.mixer.up_proj.weight", "blk.1.ffn_up.weight", false},
		{"model.layers.1.mixer.down_proj.weight", "blk.1.ffn_down.weight", false},
		// Layer 2: full_attention (NoPE GQA) + loop conditioning
		{"model.layers.2.norm.weight", "blk.2.attn_norm.weight", false},
		{"model.layers.2.mixer.q_proj.weight", "blk.2.attn_q.weight", false},
		{"model.layers.2.mixer.k_proj.weight", "blk.2.attn_k.weight", false},
		{"model.layers.2.mixer.v_proj.weight", "blk.2.attn_v.weight", false},
		{"model.layers.2.mixer.o_proj.weight", "blk.2.attn_output.weight", false},
		{"model.layers.2.loop_conditioning.gamma_head.weight", "blk.2.loop_gamma.weight", false},
		{"model.layers.2.loop_conditioning.gamma_head.bias", "blk.2.loop_gamma.bias", false},
		{"model.layers.2.loop_conditioning.beta_head.weight", "blk.2.loop_beta.weight", false},
		{"model.layers.2.loop_conditioning.beta_head.bias", "blk.2.loop_beta.bias", false},
		{"model.layers.2.loop_conditioning.gate_head.weight", "blk.2.loop_gate.weight", false},
		{"model.layers.2.loop_conditioning.gate_head.bias", "blk.2.loop_gate.bias", false},
		{"model.layers.2.loop_conditioning.adapter_gate.weight", "blk.2.loop_adapter_gate.weight", false},
		{"model.layers.2.loop_conditioning.adapter_gate.bias", "blk.2.loop_adapter_gate.bias", false},
		{"model.layers.2.loop_conditioning.up_proj.weight", "blk.2.loop_adapter_up.weight", false},
		{"model.layers.2.loop_conditioning.down_proj.weight", "blk.2.loop_adapter_down.weight", false},
	}

	for _, p := range pairs {
		stScope, stVar, stOK := mapTensorNameWithLayerTypes(p.stName, layerTypes)
		require.True(t, stOK, "SafeTensors name %q did not map", p.stName)

		ggScope, ggVar, ggOK := mapGGUFTensorNameForArch(p.ggufName, false, true, p.isLinearAttn)
		require.True(t, ggOK, "GGUF name %q did not map", p.ggufName)

		assert.Equal(t, stScope, ggScope, "scope mismatch between %q and %q", p.stName, p.ggufName)
		assert.Equal(t, stVar, ggVar, "var mismatch between %q and %q", p.stName, p.ggufName)
	}
}
