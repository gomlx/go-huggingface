package transformer_test

import (
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/dtypes/float16"
	"github.com/gomlx/go-huggingface/hub"
	"github.com/gomlx/go-huggingface/models/gguf"
	"github.com/gomlx/go-huggingface/models/transformer"
	_ "github.com/gomlx/gomlx/backends/default"
	"github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/core/tensors"
	"github.com/gomlx/gomlx/ml/layers"
	"github.com/gomlx/gomlx/ml/model"
	mltransformer "github.com/gomlx/gomlx/ml/zoo/transformer"
	"github.com/gomlx/gomlx/support/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

type syntheticGGUFWriter struct {
	buf []byte
}

func (w *syntheticGGUFWriter) u8(v uint8)     { w.buf = append(w.buf, v) }
func (w *syntheticGGUFWriter) u16(v uint16)   { w.buf = binary.LittleEndian.AppendUint16(w.buf, v) }
func (w *syntheticGGUFWriter) u32(v uint32)   { w.buf = binary.LittleEndian.AppendUint32(w.buf, v) }
func (w *syntheticGGUFWriter) u64(v uint64)   { w.buf = binary.LittleEndian.AppendUint64(w.buf, v) }
func (w *syntheticGGUFWriter) f32(v float32)  { w.u32(math.Float32bits(v)) }
func (w *syntheticGGUFWriter) str(s string)   { w.u64(uint64(len(s))); w.buf = append(w.buf, s...) }
func (w *syntheticGGUFWriter) kvStr(k, v string) {
	w.str(k)
	w.u32(8) // GGUF_TYPE_STRING
	w.str(v)
}
func (w *syntheticGGUFWriter) kvU32(k string, v uint32) {
	w.str(k)
	w.u32(4) // GGUF_TYPE_UINT32
	w.u32(v)
}
func (w *syntheticGGUFWriter) kvF32(k string, v float32) {
	w.str(k)
	w.u32(6) // GGUF_TYPE_FLOAT32
	w.f32(v)
}
func (w *syntheticGGUFWriter) kvBool(k string, v bool) {
	w.str(k)
	w.u32(7) // GGUF_TYPE_BOOL
	if v {
		w.u8(1)
	} else {
		w.u8(0)
	}
}
func (w *syntheticGGUFWriter) kvStrArr(k string, vals []string) {
	w.str(k)
	w.u32(9) // GGUF_TYPE_ARRAY
	w.u32(8) // GGUF_TYPE_STRING
	w.u64(uint64(len(vals)))
	for _, s := range vals {
		w.str(s)
	}
}

type syntheticTensorSpec struct {
	name  string
	shape []uint64 // GGUF innermost-first dimensions
	ttype gguf.TensorType
	data  []byte
}

func makeQ4_0Blocks(numBlocks int, scaleBits uint16) []byte {
	out := make([]byte, numBlocks*18)
	for b := range numBlocks {
		base := b * 18
		binary.LittleEndian.PutUint16(out[base:base+2], scaleBits)
		for j := range 16 {
			lo := uint8((b + j) % 16)
			hi := uint8((b + j + 5) % 16)
			out[base+2+j] = lo | (hi << 4)
		}
	}
	return out
}

func makeQ5_0Blocks(numBlocks int, scaleBits uint16) []byte {
	out := make([]byte, numBlocks*22)
	for b := range numBlocks {
		base := b * 22
		binary.LittleEndian.PutUint16(out[base:base+2], scaleBits)
		binary.LittleEndian.PutUint32(out[base+2:base+6], 0xA5A55A5A^uint32(b*17))
		for j := range 16 {
			lo := uint8((b*3 + j) % 16)
			hi := uint8((b*3 + j + 7) % 16)
			out[base+6+j] = lo | (hi << 4)
		}
	}
	return out
}

func makeF32Vec(n int, val float32) []byte {
	out := make([]byte, n*4)
	for i := range n {
		binary.LittleEndian.PutUint32(out[i*4:(i+1)*4], math.Float32bits(val+float32(i%5)*0.01))
	}
	return out
}

func makeF16Mat(n int, valBits uint16) []byte {
	out := make([]byte, n*2)
	for i := range n {
		binary.LittleEndian.PutUint16(out[i*2:(i+1)*2], valBits)
	}
	return out
}

// writeSyntheticBertGGUF writes a self-contained tiny BERT GGUF model (no config.json or tokenizer.json needed).
func writeSyntheticBertGGUF(t *testing.T, filePath string) {
	t.Helper()
	const (
		hidden       = 32
		intermediate = 64
		maxPos       = 16
		vocabSize    = 8
	)
	const scaleHalf = uint16(0x2E66) // ~0.1 in IEEE-754 float16

	specs := []syntheticTensorSpec{
		// Embeddings: Q5_0 token_embd, F16 position_embd, F32 token_types
		{name: "token_embd.weight", shape: []uint64{hidden, vocabSize}, ttype: gguf.TensorTypeQ5_0, data: makeQ5_0Blocks(vocabSize*(hidden/32), scaleHalf)},
		{name: "position_embd.weight", shape: []uint64{hidden, maxPos}, ttype: gguf.TensorTypeF16, data: makeF16Mat(maxPos*hidden, scaleHalf)},
		{name: "token_types.weight", shape: []uint64{hidden, 2}, ttype: gguf.TensorTypeF32, data: makeF32Vec(2*hidden, 0.02)},
		{name: "token_embd_norm.weight", shape: []uint64{hidden}, ttype: gguf.TensorTypeF32, data: makeF32Vec(hidden, 1.0)},
		{name: "token_embd_norm.bias", shape: []uint64{hidden}, ttype: gguf.TensorTypeF32, data: makeF32Vec(hidden, 0.0)},

		// Layer 0: fused QKV in Q4_0 + Q5_0/Q4_0 projections + F32 norms/biases
		{name: "blk.0.attn_qkv.weight", shape: []uint64{hidden, 3 * hidden}, ttype: gguf.TensorTypeQ4_0, data: makeQ4_0Blocks(3*hidden*(hidden/32), scaleHalf)},
		{name: "blk.0.attn_qkv.bias", shape: []uint64{3 * hidden}, ttype: gguf.TensorTypeF32, data: makeF32Vec(3*hidden, 0.01)},
		{name: "blk.0.attn_output.weight", shape: []uint64{hidden, hidden}, ttype: gguf.TensorTypeQ5_0, data: makeQ5_0Blocks(hidden*(hidden/32), scaleHalf)},
		{name: "blk.0.attn_output.bias", shape: []uint64{hidden}, ttype: gguf.TensorTypeF32, data: makeF32Vec(hidden, 0.0)},
		{name: "blk.0.attn_output_norm.weight", shape: []uint64{hidden}, ttype: gguf.TensorTypeF32, data: makeF32Vec(hidden, 1.0)},
		{name: "blk.0.attn_output_norm.bias", shape: []uint64{hidden}, ttype: gguf.TensorTypeF32, data: makeF32Vec(hidden, 0.0)},
		{name: "blk.0.ffn_up.weight", shape: []uint64{hidden, intermediate}, ttype: gguf.TensorTypeQ4_0, data: makeQ4_0Blocks(intermediate*(hidden/32), scaleHalf)},
		{name: "blk.0.ffn_up.bias", shape: []uint64{intermediate}, ttype: gguf.TensorTypeF32, data: makeF32Vec(intermediate, 0.05)},
		{name: "blk.0.ffn_down.weight", shape: []uint64{intermediate, hidden}, ttype: gguf.TensorTypeQ5_0, data: makeQ5_0Blocks(hidden*(intermediate/32), scaleHalf)},
		{name: "blk.0.ffn_down.bias", shape: []uint64{hidden}, ttype: gguf.TensorTypeF32, data: makeF32Vec(hidden, 0.0)},
		{name: "blk.0.layer_output_norm.weight", shape: []uint64{hidden}, ttype: gguf.TensorTypeF32, data: makeF32Vec(hidden, 1.0)},
		{name: "blk.0.layer_output_norm.bias", shape: []uint64{hidden}, ttype: gguf.TensorTypeF32, data: makeF32Vec(hidden, 0.0)},
	}

	w := &syntheticGGUFWriter{}
	w.buf = append(w.buf, "GGUF"...)
	w.u32(3) // version
	w.u64(uint64(len(specs)))
	w.u64(16) // KV count

	w.kvStr("general.architecture", "bert")
	w.kvU32("bert.context_length", maxPos)
	w.kvU32("bert.embedding_length", hidden)
	w.kvU32("bert.block_count", 1)
	w.kvU32("bert.feed_forward_length", intermediate)
	w.kvU32("bert.attention.head_count", 2)
	w.kvF32("bert.attention.layer_norm_epsilon", 1e-12)
	w.kvBool("bert.attention.causal", false)
	w.kvU32("bert.pooling_type", 1) // MEAN pooling

	w.kvStr("tokenizer.ggml.model", "bert")
	w.kvStrArr("tokenizer.ggml.tokens", []string{"[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "hello", "world", "##s"})
	w.kvU32("tokenizer.ggml.unknown_token_id", 1)
	w.kvU32("tokenizer.ggml.bos_token_id", 2)
	w.kvU32("tokenizer.ggml.seperator_token_id", 3)
	w.kvU32("tokenizer.ggml.padding_token_id", 0)
	w.kvU32("tokenizer.ggml.token_type_count", 2)

	var dataBlob []byte
	for _, s := range specs {
		for len(dataBlob)%32 != 0 {
			dataBlob = append(dataBlob, 0)
		}
		offset := uint64(len(dataBlob))
		dataBlob = append(dataBlob, s.data...)

		w.str(s.name)
		w.u32(uint32(len(s.shape)))
		for _, d := range s.shape {
			w.u64(d)
		}
		w.u32(uint32(s.ttype))
		w.u64(offset)
	}
	for len(w.buf)%32 != 0 {
		w.buf = append(w.buf, 0)
	}
	w.buf = append(w.buf, dataBlob...)
	require.NoError(t, os.WriteFile(filePath, w.buf, 0644))
}

func TestGGUFTransformerEndToEnd(t *testing.T) {
	repoDir := t.TempDir()
	// Include two .gguf files to verify Q4_K_M default selection and WithGGUFFile override.
	q4kmPath := filepath.Join(repoDir, "tiny-bert-Q4_K_M.gguf")
	f16Path := filepath.Join(repoDir, "tiny-bert-f16.gguf")
	writeSyntheticBertGGUF(t, q4kmPath)
	writeSyntheticBertGGUF(t, f16Path)

	repo := hub.NewLocal(repoDir)
	hfModel, err := transformer.LoadModel(repo)
	require.NoError(t, err)

	assert.True(t, hfModel.IsGGUF())
	assert.Equal(t, "tiny-bert-Q4_K_M.gguf", hfModel.GGUFFile())
	assert.False(t, hfModel.UseCausalMask())
	assert.Equal(t, "bert", hfModel.Config.ModelType)
	assert.Equal(t, 32, hfModel.Config.HiddenSize)
	assert.Equal(t, 1, hfModel.Config.NumHiddenLayers)
	require.NotNil(t, hfModel.PoolingConfig)
	assert.True(t, hfModel.PoolingConfig.PoolingModeMeanTokens)
	assert.Len(t, hfModel.Modules, 3)

	// Tokenizer loaded directly from embedded GGUF metadata:
	tok, err := hfModel.GetTokenizer()
	require.NoError(t, err)
	ids := tok.Encode("Hello worlds")
	assert.Equal(t, []int{2, 5, 6, 7, 3}, ids) // [CLS] hello world ##s [SEP]

	// Compare outputs across all official backends (xla:cpu decomposed vs go fused SIMD)
	// for both approximate and exact GELU.
	for _, approxGelu := range []bool{true, false} {
		var refOut [][]float32
		var refFloatOut [][]float32
		var refFloatIsCUDA bool
		testutil.TestOfficialBackends(t, func(t *testing.T, backend compute.Backend) {
			m, err := transformer.LoadModel(repo)
			require.NoError(t, err)
			m.WithApproximateGelu(approxGelu)

			store := model.NewStore()
			require.NoError(t, m.LoadStore(backend, store))

			// Verify quantized variables retain Quantization metadata and Uint8 storage,
			// while F16 position embeddings are converted to Float32.
			tokEmbed := store.GetVariable("/token_embed/embeddings")
			require.NotNil(t, tokEmbed)
			require.NotNil(t, tokEmbed.Quantization())
			assert.Equal(t, compute.GGMLQ5_0, tokEmbed.Quantization().GGMLType)
			assert.Equal(t, dtypes.Uint8, tokEmbed.Shape().DType)

			qWeights := store.GetVariable("/layer_0/attn/MultiHeadAttention/query/dense/weights")
			require.NotNil(t, qWeights)
			require.NotNil(t, qWeights.Quantization())
			assert.Equal(t, compute.GGMLQ4_0, qWeights.Quantization().GGMLType)

			posEmbed := store.GetVariable("/pos_embed/embeddings")
			require.NotNil(t, posEmbed)
			assert.Nil(t, posEmbed.Quantization())
			assert.Equal(t, dtypes.Float32, posEmbed.Shape().DType)

			exec := model.MustNewExec(backend, store, func(s *model.Scope, inputs []*graph.Node) *graph.Node {
				return m.SentenceEmbeddingGraph(s, inputs[0], inputs[1])
			})

			tokenIDs := tensors.FromValue([][]int32{{2, 5, 6, 7, 3, 0}, {2, 5, 3, 0, 0, 0}})
			seqLens := tensors.FromValue([]int32{5, 3})
			outs := exec.MustExec(tokenIDs, seqLens)
			got := outs[0].Value().([][]float32)
			require.Len(t, got, 2)
			require.Len(t, got[0], 32)

			// Embeddings must be L2-normalized.
			for rowIdx, row := range got {
				var normSq float64
				for _, v := range row {
					normSq += float64(v) * float64(v)
				}
				assert.InDeltaf(t, 1.0, math.Sqrt(normSq), 1e-4, "row %d L2 norm", rowIdx)
			}

			if refOut == nil {
				refOut = got
			} else {
				// Note: xla:cpu decomposes QuantizedDense to float32 activations, while go uses
				// GGML Q8_0 activation quantization (matching llama.cpp), yielding <1e-2 max delta
				// and >0.9995 cosine similarity.
				for r := range got {
					var dot float64
					for c := range got[r] {
						dot += float64(refOut[r][c]) * float64(got[r][c])
					}
					assert.Greaterf(t, dot, 0.9995, "approxGelu=%v row %d cosine similarity", approxGelu, r)
					assert.InDeltaSlicef(t, refOut[r], got[r], 1e-2, "approxGelu=%v row %d backend parity", approxGelu, r)
				}
			}

			// With ParamQuantizedMatmul=false (weight-only float32 matmuls), both backends match within 1e-4.
			store.SetParam(layers.ParamQuantizedMatmul, false)
			execFloat := model.MustNewExec(backend, store, func(s *model.Scope, inputs []*graph.Node) *graph.Node {
				return m.SentenceEmbeddingGraph(s, inputs[0], inputs[1])
			})
			outsFloat := execFloat.MustExec(tokenIDs, seqLens)
			gotFloat := outsFloat[0].Value().([][]float32)
			if refFloatOut == nil {
				refFloatOut = gotFloat
				refFloatIsCUDA = strings.Contains(strings.ToLower(t.Name()), "cuda")
			} else {
				tol := 1e-4
				if refFloatIsCUDA || strings.Contains(strings.ToLower(t.Name()), "cuda") {
					// cuBLAS TF32 default on Ampere+ introduces ~2e-4 variance vs IEEE Float32.
					tol = 1e-3
				}
				for r := range gotFloat {
					assert.InDeltaSlicef(t, refFloatOut[r], gotFloat[r], tol, "approxGelu=%v row %d float32 matmul parity", approxGelu, r)
				}
			}
		})
	}
}

func makeHalfRamp(n int, scale float32, ttype gguf.TensorType) []byte {
	out := make([]byte, n*2)
	for i := range n {
		// Deterministic small non-uniform pattern centered around zero.
		val := scale * float32((i%13)-6)
		var bits uint16
		switch ttype {
		case gguf.TensorTypeF16:
			bits = float16.FromFloat32(val).Bits()
		case gguf.TensorTypeBF16:
			bits = bfloat16.FromFloat32(val).Bits()
		default:
			panic("expected half tensor type")
		}
		binary.LittleEndian.PutUint16(out[i*2:(i+1)*2], bits)
	}
	return out
}

func writeSyntheticHalfBertGGUF(t *testing.T, filePath string, weightType, normType gguf.TensorType) {
	t.Helper()
	const (
		hidden       = 32
		intermediate = 64
		maxPos       = 16
		vocabSize    = 8
	)

	makeNorm := func(val float32) []byte {
		switch normType {
		case gguf.TensorTypeF32:
			return makeF32Vec(hidden, val)
		case gguf.TensorTypeF16, gguf.TensorTypeBF16:
			out := make([]byte, hidden*2)
			var bits uint16
			if normType == gguf.TensorTypeF16 {
				bits = float16.FromFloat32(val).Bits()
			} else {
				bits = bfloat16.FromFloat32(val).Bits()
			}
			for i := range hidden {
				binary.LittleEndian.PutUint16(out[i*2:(i+1)*2], bits)
			}
			return out
		default:
			t.Fatalf("unsupported normType %v", normType)
			return nil
		}
	}

	specs := []syntheticTensorSpec{
		{name: "token_embd.weight", shape: []uint64{hidden, vocabSize}, ttype: weightType, data: makeHalfRamp(vocabSize*hidden, 0.05, weightType)},
		{name: "position_embd.weight", shape: []uint64{hidden, maxPos}, ttype: weightType, data: makeHalfRamp(maxPos*hidden, 0.03, weightType)},
		{name: "token_types.weight", shape: []uint64{hidden, 2}, ttype: gguf.TensorTypeF32, data: makeF32Vec(2*hidden, 0.02)},
		{name: "token_embd_norm.weight", shape: []uint64{hidden}, ttype: normType, data: makeNorm(1.0)},
		{name: "token_embd_norm.bias", shape: []uint64{hidden}, ttype: normType, data: makeNorm(0.0)},

		{name: "blk.0.attn_qkv.weight", shape: []uint64{hidden, 3 * hidden}, ttype: weightType, data: makeHalfRamp(3*hidden*hidden, 0.04, weightType)},
		{name: "blk.0.attn_qkv.bias", shape: []uint64{3 * hidden}, ttype: gguf.TensorTypeF32, data: makeF32Vec(3*hidden, 0.01)},
		{name: "blk.0.attn_output.weight", shape: []uint64{hidden, hidden}, ttype: weightType, data: makeHalfRamp(hidden*hidden, 0.04, weightType)},
		{name: "blk.0.attn_output.bias", shape: []uint64{hidden}, ttype: gguf.TensorTypeF32, data: makeF32Vec(hidden, 0.0)},
		{name: "blk.0.attn_output_norm.weight", shape: []uint64{hidden}, ttype: normType, data: makeNorm(1.0)},
		{name: "blk.0.attn_output_norm.bias", shape: []uint64{hidden}, ttype: normType, data: makeNorm(0.0)},
		{name: "blk.0.ffn_up.weight", shape: []uint64{hidden, intermediate}, ttype: weightType, data: makeHalfRamp(intermediate*hidden, 0.03, weightType)},
		{name: "blk.0.ffn_up.bias", shape: []uint64{intermediate}, ttype: gguf.TensorTypeF32, data: makeF32Vec(intermediate, 0.05)},
		{name: "blk.0.ffn_down.weight", shape: []uint64{intermediate, hidden}, ttype: weightType, data: makeHalfRamp(hidden*intermediate, 0.03, weightType)},
		{name: "blk.0.ffn_down.bias", shape: []uint64{hidden}, ttype: gguf.TensorTypeF32, data: makeF32Vec(hidden, 0.0)},
		{name: "blk.0.layer_output_norm.weight", shape: []uint64{hidden}, ttype: normType, data: makeNorm(1.0)},
		{name: "blk.0.layer_output_norm.bias", shape: []uint64{hidden}, ttype: normType, data: makeNorm(0.0)},
	}

	w := &syntheticGGUFWriter{}
	w.buf = append(w.buf, "GGUF"...)
	w.u32(3)
	w.u64(uint64(len(specs)))
	w.u64(16)

	w.kvStr("general.architecture", "bert")
	w.kvU32("bert.context_length", maxPos)
	w.kvU32("bert.embedding_length", hidden)
	w.kvU32("bert.block_count", 1)
	w.kvU32("bert.feed_forward_length", intermediate)
	w.kvU32("bert.attention.head_count", 2)
	w.kvF32("bert.attention.layer_norm_epsilon", 1e-12)
	w.kvBool("bert.attention.causal", false)
	w.kvU32("bert.pooling_type", 1)

	w.kvStr("tokenizer.ggml.model", "bert")
	w.kvStrArr("tokenizer.ggml.tokens", []string{"[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "hello", "world", "##s"})
	w.kvU32("tokenizer.ggml.unknown_token_id", 1)
	w.kvU32("tokenizer.ggml.bos_token_id", 2)
	w.kvU32("tokenizer.ggml.seperator_token_id", 3)
	w.kvU32("tokenizer.ggml.padding_token_id", 0)
	w.kvU32("tokenizer.ggml.token_type_count", 2)

	var dataBlob []byte
	for _, s := range specs {
		for len(dataBlob)%32 != 0 {
			dataBlob = append(dataBlob, 0)
		}
		offset := uint64(len(dataBlob))
		dataBlob = append(dataBlob, s.data...)

		w.str(s.name)
		w.u32(uint32(len(s.shape)))
		for _, d := range s.shape {
			w.u64(d)
		}
		w.u32(uint32(s.ttype))
		w.u64(offset)
	}
	for len(w.buf)%32 != 0 {
		w.buf = append(w.buf, 0)
	}
	w.buf = append(w.buf, dataBlob...)
	require.NoError(t, os.WriteFile(filePath, w.buf, 0644))
}

func TestGGUFHalfPrecisionEndToEnd(t *testing.T) {
	testCases := []struct {
		name              string
		filename          string
		weightType        gguf.TensorType
		normType          gguf.TensorType
		expectedDType     dtypes.DType
		expectedNormDType dtypes.DType
	}{
		{
			name:              "f16_weights_f32_norms",
			filename:          "tiny-bert-fp16.gguf",
			weightType:        gguf.TensorTypeF16,
			normType:          gguf.TensorTypeF32,
			expectedDType:     dtypes.Float16,
			expectedNormDType: dtypes.Float32,
		},
		{
			name:              "bf16_weights_f32_norms",
			filename:          "tiny-bert-bf16.gguf",
			weightType:        gguf.TensorTypeBF16,
			normType:          gguf.TensorTypeF32,
			expectedDType:     dtypes.BFloat16,
			expectedNormDType: dtypes.Float32,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			repoDir := t.TempDir()
			writeSyntheticHalfBertGGUF(t, filepath.Join(repoDir, tc.filename), tc.weightType, tc.normType)
			repo := hub.NewLocal(repoDir)

			var refNative [][]float32
			testutil.TestOfficialBackends(t, func(t *testing.T, backend compute.Backend) {
				mNative, err := transformer.LoadModel(repo)
				require.NoError(t, err)

				storeNative := model.NewStore()
				gmNative := mNative.CreateGoMLXModel(storeNative.RootScope())
				assert.Equal(t, tc.expectedDType, gmNative.DType)
				assert.Equal(t, tc.expectedNormDType, gmNative.NormDType)

				require.NoError(t, mNative.LoadStore(backend, storeNative))

				// Verify half-precision weights & split QKV stay native, while Float32 norms stay Float32.
				for _, varPath := range []string{
					"/token_embed/embeddings",
					"/pos_embed/embeddings",
					"/layer_0/attn/MultiHeadAttention/query/dense/weights",
					"/layer_0/attn/MultiHeadAttention/key/dense/weights",
					"/layer_0/attn/MultiHeadAttention/value/dense/weights",
					"/layer_0/attn/MultiHeadAttention/output/dense/weights",
					"/layer_0/ff1/dense/weights",
					"/layer_0/ff2/dense/weights",
				} {
					v := storeNative.GetVariable(varPath)
					require.NotNilf(t, v, "expected variable %s", varPath)
					assert.Equalf(t, tc.expectedDType, v.Shape().DType, "variable %s dtype", varPath)
				}
				for _, normPath := range []string{
					"/embed_norm/layer_normalization/gain",
					"/embed_norm/layer_normalization/offset",
					"/layer_0/norm1/layer_normalization/gain",
					"/layer_0/norm2/layer_normalization/gain",
				} {
					v := storeNative.GetVariable(normPath)
					require.NotNilf(t, v, "expected norm variable %s", normPath)
					assert.Equalf(t, tc.expectedNormDType, v.Shape().DType, "norm variable %s dtype", normPath)
				}

				execNative := model.MustNewExec(backend, storeNative, func(s *model.Scope, inputs []*graph.Node) *graph.Node {
					emb := mNative.SentenceEmbeddingGraph(s, inputs[0], inputs[1])
					assert.Equal(t, tc.expectedDType, emb.DType())
					return graph.ConvertDType(emb, dtypes.Float32)
				})
				tokenIDs := tensors.FromValue([][]int32{{2, 5, 6, 7, 3, 0}, {2, 5, 3, 0, 0, 0}})
				seqLens := tensors.FromValue([]int32{5, 3})
				gotNative := execNative.MustExec(tokenIDs, seqLens)[0].Value().([][]float32)

				// Compare with WithForceFloat32(true).
				mF32, err := transformer.LoadModel(repo)
				require.NoError(t, err)
				mF32.WithForceFloat32(true)
				assert.True(t, mF32.ForceFloat32())
				storeF32 := model.NewStore()
				gmF32 := mF32.CreateGoMLXModel(storeF32.RootScope())
				assert.Equal(t, dtypes.Float32, gmF32.DType)

				require.NoError(t, mF32.LoadStore(backend, storeF32))
				assert.Equal(t, dtypes.Float32, storeF32.GetVariable("/token_embed/embeddings").Shape().DType)
				assert.Equal(t, dtypes.Float32, storeF32.GetVariable("/layer_0/attn/MultiHeadAttention/query/dense/weights").Shape().DType)

				execF32 := model.MustNewExec(backend, storeF32, func(s *model.Scope, inputs []*graph.Node) *graph.Node {
					emb := mF32.SentenceEmbeddingGraph(s, inputs[0], inputs[1])
					assert.Equal(t, dtypes.Float32, emb.DType())
					return emb
				})
				gotF32 := execF32.MustExec(tokenIDs, seqLens)[0].Value().([][]float32)

				for r := range gotNative {
					var normSq, dot float64
					for c := range gotNative[r] {
						normSq += float64(gotNative[r][c]) * float64(gotNative[r][c])
						dot += float64(gotNative[r][c]) * float64(gotF32[r][c])
					}
					assert.InDeltaf(t, 1.0, math.Sqrt(normSq), 2e-2, "row %d L2 norm", r)
					assert.Greaterf(t, dot, 0.995, "row %d native half vs ForceFloat32 cosine similarity", r)
					assert.InDeltaSlicef(t, gotF32[r], gotNative[r], 3e-2, "row %d native half vs ForceFloat32 parity", r)
				}

				if refNative == nil {
					refNative = gotNative
				} else {
					for r := range gotNative {
						assert.InDeltaSlicef(t, refNative[r], gotNative[r], 2e-2, "row %d backend parity", r)
					}
				}
			})
		})
	}
}

func TestGGUFTransformerRepoVariant(t *testing.T) {
	repoDir := t.TempDir()
	q4kmPath := filepath.Join(repoDir, "tiny-bert-Q4_K_M.gguf")
	f16Path := filepath.Join(repoDir, "tiny-bert-f16.gguf")
	writeSyntheticBertGGUF(t, q4kmPath)
	writeSyntheticBertGGUF(t, f16Path)

	// Selecting via hub.Repo.WithVariant picks the matching GGUF file instead of Q4_K_M default.
	repo := hub.NewLocal(repoDir).WithVariant("f16")
	hfModel, err := transformer.LoadModel(repo)
	require.NoError(t, err)
	assert.True(t, hfModel.IsGGUF())
	assert.Equal(t, "tiny-bert-f16.gguf", hfModel.GGUFFile())

	// Unknown variant fails with a helpful error listing available files.
	badRepo := hub.NewLocal(repoDir).WithVariant("Q8_0")
	_, err = transformer.LoadModel(badRepo)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "tiny-bert-Q4_K_M.gguf")
	assert.Contains(t, err.Error(), "tiny-bert-f16.gguf")
}

// writeSyntheticQwen35GGUF writes a minimal 2-layer Qwen3.5 GGUF (layer 0 = Gated DeltaNet
// linear attention, layer 1 = full gated GQA attention with partial RoPE) using llama.cpp's
// conventions: baked +1.0 RMSNorm weights, ssm_a = -exp(A_log), 2D ssm_conv1d [K, convDim],
// and tiled V-head order [repeat, numKHeads].
func writeSyntheticQwen35GGUF(t *testing.T, filePath string) {
	t.Helper()
	const (
		hidden       = 32
		intermediate = 64
		numHeads     = 2
		numKVHeads   = 1
		headDim      = 16
		ropeDims     = 4 // partial_rotary_factor = 0.25
		linNumKHeads = 2
		linNumVHeads = 4
		linKHeadDim  = 8
		linVHeadDim  = 8
		linConvK     = 4
		keyDim       = linNumKHeads * linKHeadDim // 16
		valueDim     = linNumVHeads * linVHeadDim // 32
		convDim      = 2*keyDim + valueDim        // 64
		vocabSize    = 8
		maxPos       = 32
	)

	makeF32Ramp := func(n int, scale, offset float32) []byte {
		out := make([]byte, n*4)
		for i := range n {
			v := offset + scale*float32(((i*7+3)%17)-8)/8.0
			binary.LittleEndian.PutUint32(out[i*4:(i+1)*4], math.Float32bits(v))
		}
		return out
	}
	makeNegExpALog := func(n int) []byte {
		out := make([]byte, n*4)
		for i := range n {
			aLog := -1.5 - 0.3*float32(i)
			ssmA := -float32(math.Exp(float64(aLog)))
			binary.LittleEndian.PutUint32(out[i*4:(i+1)*4], math.Float32bits(ssmA))
		}
		return out
	}

	scaleHalf := float16.FromFloat32(0.05).Bits()
	specs := []syntheticTensorSpec{
		{name: "token_embd.weight", shape: []uint64{hidden, vocabSize}, ttype: gguf.TensorTypeQ4_0, data: makeQ4_0Blocks(vocabSize*(hidden/32), scaleHalf)},
		{name: "output_norm.weight", shape: []uint64{hidden}, ttype: gguf.TensorTypeF32, data: makeF32Vec(hidden, 1.1)},

		// Layer 0: Gated DeltaNet linear attention (note attn_qkv.weight has 64 rows, NOT divisible by 3!).
		{name: "blk.0.attn_norm.weight", shape: []uint64{hidden}, ttype: gguf.TensorTypeF32, data: makeF32Vec(hidden, 1.05)},
		{name: "blk.0.post_attention_norm.weight", shape: []uint64{hidden}, ttype: gguf.TensorTypeF32, data: makeF32Vec(hidden, 0.95)},
		{name: "blk.0.attn_qkv.weight", shape: []uint64{hidden, convDim}, ttype: gguf.TensorTypeQ4_0, data: makeQ4_0Blocks(convDim*(hidden/32), scaleHalf)},
		{name: "blk.0.attn_gate.weight", shape: []uint64{hidden, valueDim}, ttype: gguf.TensorTypeQ4_0, data: makeQ4_0Blocks(valueDim*(hidden/32), scaleHalf)},
		{name: "blk.0.ssm_alpha.weight", shape: []uint64{hidden, linNumVHeads}, ttype: gguf.TensorTypeQ4_0, data: makeQ4_0Blocks(linNumVHeads*(hidden/32), scaleHalf)},
		{name: "blk.0.ssm_beta.weight", shape: []uint64{hidden, linNumVHeads}, ttype: gguf.TensorTypeQ4_0, data: makeQ4_0Blocks(linNumVHeads*(hidden/32), scaleHalf)},
		{name: "blk.0.ssm_out.weight", shape: []uint64{valueDim, hidden}, ttype: gguf.TensorTypeQ4_0, data: makeQ4_0Blocks(hidden*(valueDim/32), scaleHalf)},
		{name: "blk.0.ssm_conv1d.weight", shape: []uint64{linConvK, convDim}, ttype: gguf.TensorTypeF32, data: makeF32Ramp(linConvK*convDim, 0.1, 0.0)},
		{name: "blk.0.ssm_a", shape: []uint64{linNumVHeads}, ttype: gguf.TensorTypeF32, data: makeNegExpALog(linNumVHeads)},
		{name: "blk.0.ssm_dt.bias", shape: []uint64{linNumVHeads}, ttype: gguf.TensorTypeF32, data: makeF32Ramp(linNumVHeads, 0.5, 0.2)},
		{name: "blk.0.ssm_norm.weight", shape: []uint64{linVHeadDim}, ttype: gguf.TensorTypeF32, data: makeF32Vec(linVHeadDim, 0.9)},
		{name: "blk.0.ffn_gate.weight", shape: []uint64{hidden, intermediate}, ttype: gguf.TensorTypeQ4_0, data: makeQ4_0Blocks(intermediate*(hidden/32), scaleHalf)},
		{name: "blk.0.ffn_up.weight", shape: []uint64{hidden, intermediate}, ttype: gguf.TensorTypeQ4_0, data: makeQ4_0Blocks(intermediate*(hidden/32), scaleHalf)},
		{name: "blk.0.ffn_down.weight", shape: []uint64{intermediate, hidden}, ttype: gguf.TensorTypeQ4_0, data: makeQ4_0Blocks(hidden*(intermediate/32), scaleHalf)},

		// Layer 1: Full gated GQA attention with QK-RMSNorm and partial RoPE.
		{name: "blk.1.attn_norm.weight", shape: []uint64{hidden}, ttype: gguf.TensorTypeF32, data: makeF32Vec(hidden, 1.05)},
		{name: "blk.1.post_attention_norm.weight", shape: []uint64{hidden}, ttype: gguf.TensorTypeF32, data: makeF32Vec(hidden, 0.95)},
		{name: "blk.1.attn_q.weight", shape: []uint64{hidden, numHeads * headDim * 2}, ttype: gguf.TensorTypeQ4_0, data: makeQ4_0Blocks(numHeads*headDim*2*(hidden/32), scaleHalf)},
		{name: "blk.1.attn_k.weight", shape: []uint64{hidden, numKVHeads * headDim}, ttype: gguf.TensorTypeQ4_0, data: makeQ4_0Blocks(numKVHeads*headDim*(hidden/32), scaleHalf)},
		{name: "blk.1.attn_v.weight", shape: []uint64{hidden, numKVHeads * headDim}, ttype: gguf.TensorTypeQ4_0, data: makeQ4_0Blocks(numKVHeads*headDim*(hidden/32), scaleHalf)},
		{name: "blk.1.attn_output.weight", shape: []uint64{numHeads * headDim, hidden}, ttype: gguf.TensorTypeQ4_0, data: makeQ4_0Blocks(hidden*(numHeads*headDim/32), scaleHalf)},
		{name: "blk.1.attn_q_norm.weight", shape: []uint64{headDim}, ttype: gguf.TensorTypeF32, data: makeF32Vec(headDim, 1.2)},
		{name: "blk.1.attn_k_norm.weight", shape: []uint64{headDim}, ttype: gguf.TensorTypeF32, data: makeF32Vec(headDim, 1.15)},
		{name: "blk.1.ffn_gate.weight", shape: []uint64{hidden, intermediate}, ttype: gguf.TensorTypeQ4_0, data: makeQ4_0Blocks(intermediate*(hidden/32), scaleHalf)},
		{name: "blk.1.ffn_up.weight", shape: []uint64{hidden, intermediate}, ttype: gguf.TensorTypeQ4_0, data: makeQ4_0Blocks(intermediate*(hidden/32), scaleHalf)},
		{name: "blk.1.ffn_down.weight", shape: []uint64{intermediate, hidden}, ttype: gguf.TensorTypeQ4_0, data: makeQ4_0Blocks(hidden*(intermediate/32), scaleHalf)},
	}

	w := &syntheticGGUFWriter{}
	w.buf = append(w.buf, "GGUF"...)
	w.u32(3)
	w.u64(uint64(len(specs)))
	w.u64(21)

	w.kvStr("general.architecture", "qwen35")
	w.kvU32("qwen35.context_length", maxPos)
	w.kvU32("qwen35.embedding_length", hidden)
	w.kvU32("qwen35.block_count", 2)
	w.kvU32("qwen35.feed_forward_length", intermediate)
	w.kvU32("qwen35.attention.head_count", numHeads)
	w.kvU32("qwen35.attention.head_count_kv", numKVHeads)
	w.kvU32("qwen35.attention.key_length", headDim)
	w.kvF32("qwen35.attention.layer_norm_rms_epsilon", 1e-6)
	w.kvF32("qwen35.rope.freq_base", 10000000.0)
	w.kvU32("qwen35.rope.dimension_count", ropeDims)
	w.kvU32("qwen35.full_attention_interval", 2)
	w.kvU32("qwen35.ssm.conv_kernel", linConvK)
	w.kvU32("qwen35.ssm.state_size", linKHeadDim)
	w.kvU32("qwen35.ssm.group_count", linNumKHeads)
	w.kvU32("qwen35.ssm.time_step_rank", linNumVHeads)
	w.kvU32("qwen35.ssm.inner_size", valueDim)

	w.kvStr("tokenizer.ggml.model", "gpt2")
	w.kvStr("tokenizer.ggml.pre", "qwen35")
	w.kvStrArr("tokenizer.ggml.tokens", []string{"a", "b", "c", "1", "2", "Ġ", "<|im_start|>", "<|im_end|>"})
	w.kvU32("tokenizer.ggml.eos_token_id", 7)

	var dataBlob []byte
	for _, s := range specs {
		for len(dataBlob)%32 != 0 {
			dataBlob = append(dataBlob, 0)
		}
		offset := uint64(len(dataBlob))
		dataBlob = append(dataBlob, s.data...)

		w.str(s.name)
		w.u32(uint32(len(s.shape)))
		for _, d := range s.shape {
			w.u64(d)
		}
		w.u32(uint32(s.ttype))
		w.u64(offset)
	}
	for len(w.buf)%32 != 0 {
		w.buf = append(w.buf, 0)
	}
	w.buf = append(w.buf, dataBlob...)
	require.NoError(t, os.WriteFile(filePath, w.buf, 0644))
}

func TestGGUFQwen35EndToEnd(t *testing.T) {
	repoDir := t.TempDir()
	writeSyntheticQwen35GGUF(t, filepath.Join(repoDir, "tiny-qwen35-Q4_0.gguf"))

	repo := hub.NewLocal(repoDir)
	hfModel, err := transformer.LoadModel(repo)
	require.NoError(t, err)
	assert.True(t, hfModel.IsGGUF())
	assert.True(t, hfModel.UseCausalMask())
	assert.Equal(t, 32, hfModel.Config.HiddenSize)
	assert.Equal(t, 16, hfModel.Config.HeadDim)
	assert.Equal(t, 2, hfModel.Config.FullAttentionInterval)
	assert.Equal(t, 4, hfModel.Config.LinearConvKernelDim)
	assert.Equal(t, 8, hfModel.Config.LinearKeyHeadDim)
	assert.Equal(t, 8, hfModel.Config.LinearValueHeadDim)
	assert.Equal(t, 2, hfModel.Config.LinearNumKeyHeads)
	assert.Equal(t, 4, hfModel.Config.LinearNumValueHeads)
	require.Contains(t, hfModel.Config.RoPEParameters, "default")
	assert.InDelta(t, 0.25, hfModel.Config.RoPEParameters["default"].PartialRotaryFactor, 1e-6)

	var refLogits [][][]float32
	var refFloatLogits [][][]float32
	testutil.TestOfficialBackends(t, func(t *testing.T, backend compute.Backend) {
		store := model.NewStore()
		gm := hfModel.CreateGoMLXModel(store.RootScope())
		assert.Equal(t, 0.0, gm.RMSNormOffset, "GGUF Qwen3.5 bakes +1.0 into norm weights")
		assert.True(t, gm.LinearTiledKVHeads, "GGUF Qwen3.5 uses tiled V-head order")

		require.NoError(t, hfModel.LoadStore(backend, store))

		// Verify linear_attn variables loaded cleanly with expected shapes/quantization.
		qkvVar := store.GetVariable("/layer_0/linear_attn/in_proj_qkv/dense/weights")
		require.NotNil(t, qkvVar)
		require.NotNil(t, qkvVar.Quantization())
		assert.Equal(t, compute.GGMLQ4_0, qkvVar.Quantization().GGMLType)

		convVar := store.GetVariable("/layer_0/linear_attn/conv1d_weight")
		require.NotNil(t, convVar)
		assert.Equal(t, []int{64, 1, 4}, convVar.Shape().Dimensions)

		aLogVar := store.GetVariable("/layer_0/linear_attn/A_log")
		require.NotNil(t, aLogVar)
		aLogVal, err := aLogVar.Value()
		require.NoError(t, err)
		aLogVals := aLogVal.Value().([]float32)
		for i, v := range aLogVals {
			assert.InDeltaf(t, -1.5-0.3*float64(i), float64(v), 1e-5, "A_log[%d]", i)
		}

		// Run full forward pass (logits) and sentence embedding pass.
		exec := model.MustNewExec(backend, store, func(s *model.Scope, inputs []*graph.Node) *graph.Node {
			gm := hfModel.CreateGoMLXModel(s)
			return gm.Logits(inputs[0], mltransformer.CallOptions{SeqLen: inputs[1]})
		})
		tokenIDs := tensors.FromValue([][]int32{{0, 1, 2, 3}, {4, 5, 0, 0}})
		seqLens := tensors.FromValue([]int32{4, 2})
		got := exec.MustExec(tokenIDs, seqLens)[0].Value().([][][]float32)
		require.Len(t, got, 2)
		require.Len(t, got[0], 4)
		require.Len(t, got[0][0], 8)
		for b := range got {
			for s := range got[b] {
				for v := range got[b][s] {
					assert.False(t, math.IsNaN(float64(got[b][s][v])) || math.IsInf(float64(got[b][s][v]), 0))
				}
			}
		}

		if refLogits == nil {
			refLogits = got
		} else {
			// xla decomposes QuantizedDense to float32 activations while go uses Q8_0 activation
			// quantization (matching llama.cpp), yielding >0.995 cosine similarity on unnormalized logits.
			for b := range got {
				for s := range got[b] {
					assert.InDeltaSlicef(t, refLogits[b][s], got[b][s], 0.1, "backend parity b=%d s=%d", b, s)
				}
			}
		}

		// With ParamQuantizedMatmul=false (weight-only float32 matmuls), all backends agree tightly
		// (within TF32 rounding on CUDA).
		store.SetParam(layers.ParamQuantizedMatmul, false)
		execFloat := model.MustNewExec(backend, store, func(s *model.Scope, inputs []*graph.Node) *graph.Node {
			gm := hfModel.CreateGoMLXModel(s)
			return gm.Logits(inputs[0], mltransformer.CallOptions{SeqLen: inputs[1]})
		})
		gotFloat := execFloat.MustExec(tokenIDs, seqLens)[0].Value().([][][]float32)
		for b := range gotFloat {
			for s := range gotFloat[b] {
				assert.InDeltaSlicef(t, got[b][s], gotFloat[b][s], 0.1, "quant-vs-float parity b=%d s=%d", b, s)
			}
		}
		if refFloatLogits == nil {
			refFloatLogits = gotFloat
		} else {
			for b := range gotFloat {
				for s := range gotFloat[b] {
					assert.InDeltaSlicef(t, refFloatLogits[b][s], gotFloat[b][s], 5e-3, "float-matmul parity b=%d s=%d", b, s)
				}
			}
		}
	})
}

func TestGGUFQwen35RealParity(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping real Qwen3.5-4B GGUF parity test in -short mode")
	}
	home, err := os.UserHomeDir()
	if err != nil {
		t.Skip("no home dir")
	}
	stSnaps, _ := filepath.Glob(filepath.Join(home, ".cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots/*"))
	ggufSnaps, _ := filepath.Glob(filepath.Join(home, ".cache/huggingface/hub/models--unsloth--Qwen3.5-4B-GGUF/snapshots/*"))
	if len(stSnaps) == 0 || len(ggufSnaps) == 0 {
		t.Skip("cached Qwen/Qwen3.5-4B or unsloth/Qwen3.5-4B-GGUF not present")
	}

	stRepo := hub.NewLocal(stSnaps[0])
	ggufRepo := hub.NewLocal(ggufSnaps[0]).WithVariant("Q4_0")

	stModel, err := transformer.LoadModel(stRepo)
	require.NoError(t, err)
	ggufModel, err := transformer.LoadModel(ggufRepo)
	require.NoError(t, err)

	// 1. Verify GGUF tokenizer matches HuggingFace tokenizer.json identically.
	stTok, err := stModel.GetTokenizer()
	require.NoError(t, err)
	ggufTok, err := ggufModel.GetTokenizer()
	require.NoError(t, err)

	prompts := []string{
		"<|im_start|>user\nWhich Dutch artist painted \"Girl with a Pearl Earring\"?<|im_end|>\n<|im_start|>assistant\n",
		"def fibonacci(n):\n    if n <= 1:\n        return n\n    return",
		"Don't panic! Price: $19.99 (20% off) — see https://example.com/a_b?x=1.",
		"Café naïve résumé — Munich, Zürich, 東京, 京都.",
		"The capital of France is",
	}
	for _, p := range prompts {
		assert.Equal(t, stTok.Encode(p), ggufTok.Encode(p), "tokenizer mismatch for %q", p)
	}

	// 2. Verify forward-pass logits parity between Safetensors BF16 and GGUF Q4_0.
	backend := testutil.BuildTestBackend()

	runLastTokenLogits := func(m *transformer.Model, ids []int) []float32 {
		store := model.NewStore()
		require.NoError(t, m.LoadStore(backend, store))
		defer store.Finalize()

		exec := model.MustNewExec(backend, store, func(s *model.Scope, tokens *graph.Node) *graph.Node {
			gm := m.CreateGoMLXModel(s)
			logits := gm.Logits(tokens, mltransformer.CallOptions{})
			return graph.ConvertDType(graph.Slice(logits, graph.AxisRange(), graph.AxisElem(-1)), dtypes.Float32)
		})
		defer exec.Finalize()

		ids32 := make([]int32, len(ids))
		for i, id := range ids {
			ids32[i] = int32(id)
		}
		tokT := tensors.FromFlatDataAndDimensions(ids32, 1, len(ids32))
		defer tokT.FinalizeAll()
		outT := exec.MustExec(tokT)[0]
		defer outT.FinalizeAll()
		var out []float32
		outT.MustConstFlatData(func(flat any) {
			out = append([]float32(nil), flat.([]float32)...)
		})
		return out
	}

	prompt := "The capital of France is"
	ids := stTok.Encode(prompt)
	stLogits := runLastTokenLogits(stModel, ids)
	ggufLogits := runLastTokenLogits(ggufModel, ids)
	require.Equal(t, len(stLogits), len(ggufLogits))

	var dot, normA, normB float64
	bestST, bestGGUF := 0, 0
	for i := range stLogits {
		a, b := float64(stLogits[i]), float64(ggufLogits[i])
		dot += a * b
		normA += a * a
		normB += b * b
		if stLogits[i] > stLogits[bestST] {
			bestST = i
		}
		if ggufLogits[i] > ggufLogits[bestGGUF] {
			bestGGUF = i
		}
	}
	cosSim := dot / (math.Sqrt(normA) * math.Sqrt(normB))
	t.Logf("Prompt %q: cosine_sim=%.5f, top1_st=%d (%q), top1_gguf=%d (%q)",
		prompt, cosSim, bestST, stTok.Decode([]int{bestST}), bestGGUF, ggufTok.Decode([]int{bestGGUF}))
	assert.Greater(t, cosSim, 0.95, "expected high cosine similarity between Safetensors and GGUF Q4_0 logits")
	assert.Equal(t, bestST, bestGGUF, "expected matching top-1 next token")
}

func TestGGUFHalfPrecisionOverrides(t *testing.T) {
	repoDir := t.TempDir()
	writeSyntheticHalfBertGGUF(t, filepath.Join(repoDir, "tiny-bert-f16.gguf"), gguf.TensorTypeF16, gguf.TensorTypeF32)
	repo := hub.NewLocal(repoDir)

	backend := testutil.BuildTestBackend()

	// 1. WithDType(BFloat16) converts weights and norms to BFloat16 so fused RMSNorm/LayerNorm fires.
	mBF16, err := transformer.LoadModel(repo)
	require.NoError(t, err)
	mBF16.WithDType(dtypes.BFloat16).WithKVCacheDType(dtypes.Float16)
	assert.Equal(t, dtypes.BFloat16, mBF16.DTypeOverride())
	assert.Equal(t, dtypes.Float16, mBF16.KVCacheDType())
	assert.Equal(t, dtypes.Float16, mBF16.KVCacheConfig().EffectiveDType(dtypes.Float32))

	store := model.NewStore()
	defer store.Finalize()
	gm := mBF16.CreateGoMLXModel(store.RootScope())
	assert.Equal(t, dtypes.BFloat16, gm.DType)
	assert.Equal(t, dtypes.InvalidDType, gm.NormDType)
	assert.Equal(t, dtypes.Float16, gm.KVCache.EffectiveDType(gm.DType))

	require.NoError(t, mBF16.LoadStore(backend, store))
	assert.Equal(t, dtypes.BFloat16, store.GetVariable("/token_embed/embeddings").Shape().DType)
	assert.Equal(t, dtypes.BFloat16, store.GetVariable("/layer_0/attn/MultiHeadAttention/query/dense/weights").Shape().DType)
	assert.Equal(t, dtypes.BFloat16, store.GetVariable("/embed_norm/layer_normalization/gain").Shape().DType)

	// 2. WithForceFloat32(true) takes precedence over WithDType.
	mForce, err := transformer.LoadModel(repo)
	require.NoError(t, err)
	mForce.WithDType(dtypes.BFloat16).WithForceFloat32(true)
	storeForce := model.NewStore()
	defer storeForce.Finalize()
	gmForce := mForce.CreateGoMLXModel(storeForce.RootScope())
	assert.Equal(t, dtypes.Float32, gmForce.DType)
}
