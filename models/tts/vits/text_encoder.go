// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package vits

import (
	"math"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	. "github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/core/tensors/images"
	"github.com/gomlx/gomlx/ml/layers/activation"
	"github.com/gomlx/gomlx/ml/model"
	"github.com/gomlx/gomlx/ml/model/initializer"
	"github.com/gomlx/gomlx/ml/nn"
)

// vitsLinear applies a linear projection y = x @ W + b (x shape [..., inDim], W shape [inDim, outDim]).
func vitsLinear(scope *model.Scope, x *Node, outDim int, useBias bool) *Node {
	g := x.Graph()
	if g.AnnotationsEnabled() {
		defer scope.PushProfileScope(g)()
	}
	inDim := x.Shape().Dimensions[x.Rank()-1]
	dtype := x.DType()
	w := scope.VariableWithShape("weight", shapes.Make(dtype, inDim, outDim)).NodeValue(g)
	var b *Node
	if useBias {
		b = scope.WithInitializer(initializer.Zero).VariableWithShape("bias", shapes.Make(dtype, outDim)).NodeValue(g)
	}
	return nn.Dense(x, w, b, compute.DenseLayoutInputOutputs, activation.TypeNone)
}

// vitsLayerNorm applies LayerNormalization along the last axis matching PyTorch nn.LayerNorm.
func vitsLayerNorm(scope *model.Scope, x *Node, eps float64) *Node {
	g := x.Graph()
	if g.AnnotationsEnabled() {
		defer scope.PushProfileScope(g)()
	}
	dim := x.Shape().Dimensions[x.Rank()-1]
	dtype := x.DType()

	mean := ReduceAndKeep(x, ReduceMean, -1)
	centered := Sub(x, mean)
	variance := ReduceAndKeep(Square(centered), ReduceMean, -1)
	norm := Mul(centered, Rsqrt(AddScalar(variance, eps)))

	weight := scope.WithInitializer(initializer.One).VariableWithShape("weight", shapes.Make(dtype, dim)).NodeValue(g)
	bias := scope.WithInitializer(initializer.Zero).VariableWithShape("bias", shapes.Make(dtype, dim)).NodeValue(g)
	weight = ExpandLeftToRank(weight, x.Rank())
	bias = ExpandLeftToRank(bias, x.Rank())
	return Add(Mul(norm, weight), bias)
}

// vitsConv1d applies a 1D ChannelsLast convolution on x [B, T, C_in] with weight [K, C_in/groups, C_out].
func vitsConv1d(scope *model.Scope, x *Node, outChannels, kernelSize, padLeft, padRight, dilation, groups int, useBias bool) *Node {
	g := x.Graph()
	if g.AnnotationsEnabled() {
		defer scope.PushProfileScope(g)()
	}
	inChannels := x.Shape().Dimensions[2]
	dtype := x.DType()
	if groups <= 0 {
		groups = 1
	}
	if dilation <= 0 {
		dilation = 1
	}

	w := scope.VariableWithShape("weight", shapes.Make(dtype, kernelSize, inChannels/groups, outChannels)).NodeValue(g)
	conv := Convolve(x, w).ChannelsAxis(images.ChannelsLast)
	if padLeft > 0 || padRight > 0 {
		conv = conv.PaddingPerDim([][2]int{{padLeft, padRight}})
	}
	if dilation > 1 {
		conv = conv.Dilations(dilation)
	}
	if groups > 1 {
		conv = conv.ChannelGroupCount(groups)
	}
	out := conv.Done()
	if useBias {
		b := scope.WithInitializer(initializer.Zero).VariableWithShape("bias", shapes.Make(dtype, outChannels)).NodeValue(g)
		out = Add(out, ExpandLeftToRank(b, out.Rank()))
	}
	return out
}

// vitsConv1dPointwise is a 1x1 ChannelsLast convolution (equivalent to a dense projection on the last axis,
// loading the [1, C_in, C_out] safetensors Conv1d kernel directly).
func vitsConv1dPointwise(scope *model.Scope, x *Node, outChannels int, useBias bool) *Node {
	g := x.Graph()
	inChannels := x.Shape().Dimensions[2]
	dtype := x.DType()
	w3D := scope.VariableWithShape("weight", shapes.Make(dtype, 1, inChannels, outChannels)).NodeValue(g)
	w2D := Reshape(w3D, inChannels, outChannels)
	var b *Node
	if useBias {
		b = scope.WithInitializer(initializer.Zero).VariableWithShape("bias", shapes.Make(dtype, outChannels)).NodeValue(g)
	}
	return nn.Dense(x, w2D, b, compute.DenseLayoutInputOutputs, activation.TypeNone)
}

// vitsTextEncoder runs VitsTextEncoder:
//
//	inputIDs [B, T] (Int32), paddingMask [B, T, 1] (Float32)
//	-> lastHidden [B, T, hiddenSize], priorMeans [B, T, flowSize], priorLogVars [B, T, flowSize].
func (m *Model) vitsTextEncoder(scope *model.Scope, inputIDs, paddingMask *Node) (lastHidden, priorMeans, priorLogVars *Node) {
	cfg := m.Config
	g := inputIDs.Graph()
	dtype := paddingMask.DType()
	scope = scope.In("text_encoder")

	// Token embedding scaled by sqrt(hidden_size).
	embTable := scope.In("embed_tokens").VariableWithShape("weight", shapes.Make(dtype, cfg.VocabSize, cfg.HiddenSize)).NodeValue(g)
	hidden := Gather(embTable, InsertAxes(inputIDs, -1))
	hidden = MulScalar(hidden, math.Sqrt(float64(cfg.HiddenSize)))

	// Bidirectional additive attention mask: [B, 1, 1, T] with 0 for valid tokens and -1e9 for padded tokens.
	// paddingMask is [B, T, 1] with 1.0 for valid and 0.0 for padded.
	keyValid := Squeeze(paddingMask, 2)                                     // [B, T]
	attnMask := MulScalar(Sub(ScalarOne(g, dtype), keyValid), -1e9)         // [B, T]
	attnMask = InsertAxes(attnMask, 1, 1)                                   // [B, 1, 1, T]

	// Precompute dynamic-shape-safe relative position window indicator mask [T, T, 2W+1]
	// shared across all encoder layers.
	var relPosMask *Node
	if cfg.WindowSize > 0 {
		relPosMask = buildRelativePosMask(g, inputIDs, cfg.WindowSize, dtype)
	}

	// Encoder stack (Post-LN).
	hidden = Mul(hidden, paddingMask)
	encScope := scope.In("encoder").In("layers")
	for i := range cfg.NumHiddenLayers {
		hidden = m.vitsEncoderLayer(encScope.In("%d", i), hidden, paddingMask, attnMask, relPosMask)
	}
	hidden = Mul(hidden, paddingMask)

	// Project to prior_means and prior_log_variances: [B, T, 2*flowSize].
	stats := vitsConv1dPointwise(scope.In("project"), hidden, cfg.FlowSize*2, true)
	stats = Mul(stats, paddingMask)
	priorMeans = SliceAxis(stats, 2, AxisRange(0, cfg.FlowSize))
	priorLogVars = SliceAxis(stats, 2, AxisRange(cfg.FlowSize, 2*cfg.FlowSize))
	return hidden, priorMeans, priorLogVars
}

// buildRelativePosMask builds a [T, T, 2W+1] float indicator tensor where
// mask[i, j, r] = 1 iff j - i == r - W (and 0 otherwise, including when |j - i| > W).
// Works identically for both static and dynamic sequence lengths T.
func buildRelativePosMask(g *Graph, refBT *Node, windowSize int, dtype dtypes.DType) *Node {
	tSpec := DimensionSpecFor(refBT, 1)
	numRel := 2*windowSize + 1

	idxI := DynamicIota(g, dtypes.Int32, 0, tSpec, tSpec) // [T, T], values = i
	idxJ := DynamicIota(g, dtypes.Int32, 1, tSpec, tSpec) // [T, T], values = j
	diff := InsertAxes(Sub(idxJ, idxI), 2)                // [T, T, 1], values = j - i

	offsets := SubScalar(Iota(g, shapes.Make(dtypes.Int32, 1, 1, numRel), 2), windowSize) // [1, 1, 2W+1], -W..+W
	return ConvertDType(Equal(diff, offsets), dtype)                                       // [T, T, 2W+1]
}

func (m *Model) vitsEncoderLayer(scope *model.Scope, hidden, paddingMask, attnMask, relPosMask *Node) *Node {
	cfg := m.Config

	// Self-attention + residual + Post-LN.
	residual := hidden
	attnOut := m.vitsAttention(scope.In("attention"), hidden, attnMask, relPosMask)
	hidden = vitsLayerNorm(scope.In("layer_norm"), Add(residual, attnOut), cfg.LayerNormEps)

	// 1D Convolutional FFN + residual + Post-LN.
	residual = hidden
	ffnOut := m.vitsFeedForward(scope.In("feed_forward"), hidden, paddingMask)
	hidden = vitsLayerNorm(scope.In("final_layer_norm"), Add(residual, ffnOut), cfg.LayerNormEps)
	return hidden
}

// vitsAttention implements VitsAttention (multi-head self-attention with relative positional embeddings).
func (m *Model) vitsAttention(scope *model.Scope, hidden, attnMask, relPosMask *Node) *Node {
	cfg := m.Config
	g := hidden.Graph()
	dtype := hidden.DType()
	numHeads := cfg.NumAttentionHeads
	headDim := cfg.HiddenSize / numHeads
	scaling := 1.0 / math.Sqrt(float64(headDim))
	useBias := cfg.AttentionUseBias()

	bSpec := DimensionSpecFor(hidden, 0)
	tSpec := DimensionSpecFor(hidden, 1)

	// Q (scaled before both Q@K^T and Q@emb_rel_k^T), K, V projections: [B, T, D] -> [B, H, T, headDim].
	q := MulScalar(vitsLinear(scope.In("q_proj"), hidden, cfg.HiddenSize, useBias), scaling)
	k := vitsLinear(scope.In("k_proj"), hidden, cfg.HiddenSize, useBias)
	v := vitsLinear(scope.In("v_proj"), hidden, cfg.HiddenSize, useBias)

	q = Transpose(DynamicReshape(q, bSpec, tSpec, StaticDim(numHeads), StaticDim(headDim)), 1, 2) // [B, H, T, D]
	k = Transpose(DynamicReshape(k, bSpec, tSpec, StaticDim(numHeads), StaticDim(headDim)), 1, 2) // [B, H, T, D]
	v = Transpose(DynamicReshape(v, bSpec, tSpec, StaticDim(numHeads), StaticDim(headDim)), 1, 2) // [B, H, T, D]

	// Content attention logits: [B, H, T, T].
	attnWeights := DotGeneral(q, []int{3}, []int{0, 1}, k, []int{3}, []int{0, 1})

	// Relative key positional bias: qRel[b,h,i,r] = Q[b,h,i,:] . emb_rel_k[r,:],
	// then relPosBias[b,h,i,j] = sum_r qRel[b,h,i,r] * relPosMask[i,j,r].
	if cfg.WindowSize > 0 {
		numRel := 2*cfg.WindowSize + 1
		embRelK := scope.VariableWithShape("emb_rel_k", shapes.Make(dtype, numRel, headDim)).NodeValue(g)
		qRel := DotGeneral(q, []int{3}, nil, embRelK, []int{1}, nil) // [B, H, T, 2W+1]
		// Batch over T (axis 2 of qRel, axis 0 of relPosMask), contract over r (axis 3 of qRel, axis 2 of relPosMask):
		// DotGeneral output has shape [T, B, H, T] -> transpose (1, 2, 0, 3) -> [B, H, T, T].
		relBias := DotGeneral(qRel, []int{3}, []int{2}, relPosMask, []int{2}, []int{0})
		relBias = TransposeAllAxes(relBias, 1, 2, 0, 3)
		attnWeights = Add(attnWeights, relBias)
	}

	// Apply bidirectional padding mask and Softmax over keys (last axis).
	if attnMask != nil {
		attnWeights = Add(attnWeights, attnMask)
	}
	attnProbs := Softmax(attnWeights, -1)

	// Content attention output: [B, H, T, headDim].
	attnOut := DotGeneral(attnProbs, []int{3}, []int{0, 1}, v, []int{2}, []int{0, 1})

	// Relative value positional bias:
	// attnRel[b,h,i,r] = sum_j attnProbs[b,h,i,j] * relPosMask[i,j,r] -> [B, H, T, 2W+1],
	// then relVal[b,h,i,d] = sum_r attnRel[b,h,i,r] * emb_rel_v[r,d] -> [B, H, T, D].
	if cfg.WindowSize > 0 {
		numRel := 2*cfg.WindowSize + 1
		embRelV := scope.VariableWithShape("emb_rel_v", shapes.Make(dtype, numRel, headDim)).NodeValue(g)
		// Batch over i (axis 2 of attnProbs, axis 0 of relPosMask), contract over j (axis 3 of attnProbs, axis 1 of relPosMask):
		// output [T, B, H, 2W+1] -> transpose (1, 2, 0, 3) -> [B, H, T, 2W+1].
		attnRel := DotGeneral(attnProbs, []int{3}, []int{2}, relPosMask, []int{1}, []int{0})
		attnRel = TransposeAllAxes(attnRel, 1, 2, 0, 3)
		relVal := DotGeneral(attnRel, []int{3}, nil, embRelV, []int{0}, nil) // [B, H, T, D]
		attnOut = Add(attnOut, relVal)
	}

	// Merge heads [B, H, T, D] -> [B, T, H*D] and project output.
	attnOut = Transpose(attnOut, 1, 2)
	attnOut = DynamicReshape(attnOut, bSpec, tSpec, StaticDim(cfg.HiddenSize))
	return vitsLinear(scope.In("out_proj"), attnOut, cfg.HiddenSize, useBias)
}

// vitsFeedForward implements VitsFeedForward (two masked 1D convolutions with activation).
func (m *Model) vitsFeedForward(scope *model.Scope, hidden, paddingMask *Node) *Node {
	cfg := m.Config
	var padLeft, padRight int
	if cfg.FFNKernelSize > 1 {
		padLeft = (cfg.FFNKernelSize - 1) / 2
		padRight = cfg.FFNKernelSize / 2
	}

	h := Mul(hidden, paddingMask)
	h = vitsConv1d(scope.In("conv_1"), h, cfg.FFNDim, cfg.FFNKernelSize, padLeft, padRight, 1, 1, true)
	h = applyHiddenAct(h, cfg.HiddenAct)
	h = Mul(h, paddingMask)
	h = vitsConv1d(scope.In("conv_2"), h, cfg.HiddenSize, cfg.FFNKernelSize, padLeft, padRight, 1, 1, true)
	return Mul(h, paddingMask)
}

func applyHiddenAct(x *Node, actName string) *Node {
	switch actName {
	case "relu", "":
		return activation.Relu(x)
	case "gelu":
		return activation.Gelu(x)
	case "gelu_new", "gelu_fast", "gelu_pytorch_tanh":
		return activation.GeluApproximate(x)
	case "silu", "swish":
		return activation.Swish(x)
	case "tanh":
		return Tanh(x)
	default:
		return activation.Relu(x)
	}
}
