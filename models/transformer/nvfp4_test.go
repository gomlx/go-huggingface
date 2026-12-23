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

func TestFP8E4M3FNTable(t *testing.T) {
	// Zero: 0x00 = +0.0, 0x80 = -0.0
	assert.Equal(t, float32(0.0), fp8E4M3FNTable[0x00])
	assert.True(t, math.Signbit(float64(fp8E4M3FNTable[0x80])))

	// Smallest positive subnormal: 0x01 = 2^-9
	assert.InDelta(t, float32(1.0/512.0), fp8E4M3FNTable[0x01], 1e-9)

	// 1.0: exp=7 (0b0111), mant=0 -> 0x38
	assert.Equal(t, float32(1.0), fp8E4M3FNTable[0x38])
	// -1.5: sign=1, exp=7, mant=4 -> 0xBC
	assert.Equal(t, float32(-1.5), fp8E4M3FNTable[0xBC])
	// Max normal: exp=15, mant=6 -> 0x7E = 1.75 * 2^8 = 448.0
	assert.Equal(t, float32(448.0), fp8E4M3FNTable[0x7E])
	// NaN: 0x7F and 0xFF
	assert.True(t, math.IsNaN(float64(fp8E4M3FNTable[0x7F])))
	assert.True(t, math.IsNaN(float64(fp8E4M3FNTable[0xFF])))
}

func TestDecodeNVFP4ScaleTensor(t *testing.T) {
	meta := &safetensors.TensorMetadata{
		Name:  "test.weight_scale",
		Dtype: "F8_E4M3",
		Shape: []int{2, 2},
	}
	// [1.0, 2.0; 0.5, 448.0]
	raw := []byte{0x38, 0x40, 0x30, 0x7E}
	scale2 := float32(0.25)

	bf16T, err := decodeNVFP4ScaleTensor(meta, raw, scale2, false)
	require.NoError(t, err)
	defer bf16T.FinalizeAll()
	assert.Equal(t, dtypes.BFloat16, bf16T.DType())
	assert.Equal(t, []int{2, 2}, bf16T.Shape().Dimensions)
	bf16Vals, err := tensors.CopyFlatData[bfloat16.BFloat16](bf16T)
	require.NoError(t, err)
	assert.InDelta(t, 0.25, bf16Vals[0].Float32(), 1e-3)
	assert.InDelta(t, 0.50, bf16Vals[1].Float32(), 1e-3)
	assert.InDelta(t, 0.125, bf16Vals[2].Float32(), 1e-3)
	assert.InDelta(t, 112.0, bf16Vals[3].Float32(), 1e-2)

	f32T, err := decodeNVFP4ScaleTensor(meta, raw, scale2, true)
	require.NoError(t, err)
	defer f32T.FinalizeAll()
	assert.Equal(t, dtypes.Float32, f32T.DType())
	f32Vals, err := tensors.CopyFlatData[float32](f32T)
	require.NoError(t, err)
	assert.Equal(t, []float32{0.25, 0.5, 0.125, 112.0}, f32Vals)
}

func TestMuseGlimmerTensorMappings(t *testing.T) {
	scopePath, varName, ok := mapTensorName("model.language_model.layers.3.self_attn.gate_proj.weight")
	require.True(t, ok)
	assert.Equal(t, []string{"layer_3", "self_attn", "MultiHeadAttention", "gate", "dense"}, scopePath)
	assert.Equal(t, "weights", varName)

	// GGUF attn_gate.weight routes to self_attn gate when not a linear-attention layer,
	// and to linear_attn/in_proj_z when on a Gated DeltaNet layer.
	sp, vn, ok := mapGGUFTensorName("blk.2.attn_gate.weight", false, false)
	require.True(t, ok)
	assert.Equal(t, []string{"layer_2", "self_attn", "MultiHeadAttention", "gate", "dense"}, sp)
	assert.Equal(t, "weights", vn)

	sp, vn, ok = mapGGUFTensorName("blk.2.attn_gate.weight", false, true)
	require.True(t, ok)
	assert.Equal(t, []string{"layer_2", "linear_attn", "in_proj_z", "dense"}, sp)
	assert.Equal(t, "weights", vn)
}
