// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package classify

import (
	"fmt"
	"strings"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/go-huggingface/models/safetensors"
	. "github.com/gomlx/gomlx/core/graph"
	timages "github.com/gomlx/gomlx/core/tensors/images"
	"github.com/gomlx/gomlx/ml/layers/activation"
	"github.com/gomlx/gomlx/ml/model"
	"github.com/gomlx/gomlx/ml/nn"
)

func (m *Model) loadViTWeights(backend compute.Backend, store *model.Store) error {
	// Load on host first so we can transpose the 4D patch projection kernel (and optionally
	// cast to Float32) cleanly without holding duplicate device buffers.
	var detectedDType dtypes.DType
	for item, err := range safetensors.IterTensorsFromRepoWithMMap(nil, m.Repo, m.UseMMap()) {
		if err != nil {
			return fmt.Errorf("classify(vit): failed reading safetensors: %w", err)
		}
		name := normalizeViTName(item.Name)
		if strings.HasPrefix(name, "vit.pooler.") {
			item.Tensor.MustFinalizeAll()
			continue
		}
		t := item.Tensor
		if m.forceFloat32 && t.DType() != dtypes.Float32 {
			converted, err := convertTensorToFloat32(t)
			t.MustFinalizeAll()
			if err != nil {
				return fmt.Errorf("classify(vit): failed converting %s: %w", item.Name, err)
			}
			t = converted
		}
		if detectedDType == dtypes.InvalidDType && t.DType().IsFloat() {
			detectedDType = t.DType()
		}
		// Transpose patch embedding Conv2d kernel [outC, inC, kH, kW] -> [kH, kW, inC, outC].
		if name == "vit.embeddings.patch_embeddings.projection.weight" && t.Rank() == 4 {
			transposed, err := transposeConv2DWeightOIHWToHWIO(t)
			t.MustFinalizeAll()
			if err != nil {
				return fmt.Errorf("classify(vit): failed transposing %s: %w", item.Name, err)
			}
			t = transposed
		}
		if backend != nil {
			if err := t.MaterializeOnDevice(backend, false, 0); err != nil {
				t.MustFinalizeAll()
				return fmt.Errorf("classify(vit): failed moving %s to device: %w", item.Name, err)
			}
			t.FinalizeLocal()
		}
		if err := setStoreVariable(store, name, t); err != nil {
			t.MustFinalizeAll()
			return err
		}
	}
	if !m.forceFloat32 && detectedDType != dtypes.InvalidDType {
		m.weightDType = detectedDType
	}
	return nil
}

func normalizeViTName(name string) string {
	if strings.HasPrefix(name, "deit.") {
		return "vit." + strings.TrimPrefix(name, "deit.")
	}
	return name
}

func (m *Model) forwardViT(scope *model.Scope, images *Node) *Node {
	g := images.Graph()
	cfg := m.Config
	batchSize := images.Shape().Dimensions[0]
	hiddenSize := cfg.HiddenSize
	numHeads := cfg.NumAttentionHeads
	headDim := hiddenSize / numHeads
	act := m.resolveActivation(cfg.HiddenAct)

	vitScope := scope.In("vit")

	// 1. Patch embeddings + CLS token + positional embeddings.
	embScope := vitScope.In("embeddings")
	if g.AnnotationsEnabled() {
		defer embScope.PushProfileScope(g)()
	}
	projScope := embScope.In("patch_embeddings").In("projection")
	patchKernel := getVar(projScope, g, "weight")
	x := Convolve(images, patchKernel).
		ChannelsAxis(timages.ChannelsLast).
		Strides(cfg.PatchSize).
		NoPadding().
		Done()
	if patchBias := getOptionalVar(projScope, g, "bias"); patchBias != nil {
		x = Add(x, Reshape(patchBias, 1, 1, 1, hiddenSize))
	}
	// Flatten spatial patches: [B, gridH, gridW, D] -> [B, numPatches, D].
	// Use -1 for batch and explicit numPatches so this works with both static and dynamic batch sizes.
	gridH, gridW := x.Shape().Dimensions[1], x.Shape().Dimensions[2]
	numPatches := gridH * gridW
	x = Reshape(x, -1, numPatches, hiddenSize)

	// Prepend CLS token: [1, 1, D] -> [B, 1, D].
	clsToken := getVar(embScope, g, "cls_token")
	if batchSize > 0 {
		clsToken = BroadcastToDims(clsToken, batchSize, 1, hiddenSize)
	} else {
		// Dynamic batch size: broadcast clsToken against a [B, 1, D] zero tensor derived from x.
		firstPatch := Slice(x, AxisRange(), AxisRange(0, 1), AxisRange())
		clsToken = Add(ZerosLike(firstPatch), clsToken)
	}
	x = Concatenate([]*Node{clsToken, x}, 1)

	// Add learned positional embeddings: [1, 1+numPatches, D].
	posEmb := getVar(embScope, g, "position_embeddings")
	x = Add(x, posEmb)

	// 2. Transformer encoder layers (Pre-LN).
	encoderScope := vitScope.In("encoder").In("layer")
	for i := range cfg.NumHiddenLayers {
		x = m.forwardViTLayer(encoderScope.In("%d", i), x, numHeads, headDim, act)
	}

	// 3. Final LayerNorm on the CLS token only (equivalent to normalizing all tokens and slicing [:, 0, :]).
	clsOut := Slice(x, AxisRange(), AxisElem(0), AxisRange())
	clsOut = Squeeze(clsOut, 1) // [B, D]
	lnScope := vitScope.In("layernorm")
	clsOut = nn.LayerNorm(clsOut, []int{-1}, cfg.LayerNormEps,
		getVar(lnScope, g, "weight"), getVar(lnScope, g, "bias"), nil)

	// 4. Classification head.
	clsScope := scope.In("classifier")
	return nn.Dense(clsOut, getVar(clsScope, g, "weight"), getOptionalVar(clsScope, g, "bias"),
		compute.DenseLayoutOutputsInput)
}

func (m *Model) forwardViTLayer(scope *model.Scope, x *Node, numHeads, headDim int, act activation.Type) *Node {
	g := x.Graph()
	if g.AnnotationsEnabled() {
		defer scope.PushProfileScope(g)()
	}
	cfg := m.Config
	seqLen := x.Shape().Dimensions[1]
	hiddenSize := cfg.HiddenSize

	// Pre-LN self-attention.
	lnBefore := scope.In("layernorm_before")
	h := nn.LayerNorm(x, []int{-1}, cfg.LayerNormEps,
		getVar(lnBefore, g, "weight"), getVar(lnBefore, g, "bias"), nil)

	attnRoot := scope.In("attention")
	attnScope := attnRoot.In("attention")
	qScope := attnScope.In("query")
	kScope := attnScope.In("key")
	vScope := attnScope.In("value")

	q := nn.Dense(h, getVar(qScope, g, "weight"), getOptionalVar(qScope, g, "bias"), compute.DenseLayoutOutputsInput)
	k := nn.Dense(h, getVar(kScope, g, "weight"), getOptionalVar(kScope, g, "bias"), compute.DenseLayoutOutputsInput)
	v := nn.Dense(h, getVar(vScope, g, "weight"), getOptionalVar(vScope, g, "bias"), compute.DenseLayoutOutputsInput)

	q = Reshape(q, -1, seqLen, numHeads, headDim)
	k = Reshape(k, -1, seqLen, numHeads, headDim)
	v = Reshape(v, -1, seqLen, numHeads, headDim)

	attn := nn.FusedScaledDotProductAttention(q, k, v, compute.AttentionAxesLayoutBSHD)
	attn = Reshape(attn, -1, seqLen, hiddenSize)

	attnOutScope := attnRoot.In("output").In("dense")
	attn = nn.Dense(attn, getVar(attnOutScope, g, "weight"), getOptionalVar(attnOutScope, g, "bias"),
		compute.DenseLayoutOutputsInput)
	x = Add(x, attn)

	// Pre-LN MLP.
	lnAfter := scope.In("layernorm_after")
	h = nn.LayerNorm(x, []int{-1}, cfg.LayerNormEps,
		getVar(lnAfter, g, "weight"), getVar(lnAfter, g, "bias"), nil)

	interScope := scope.In("intermediate").In("dense")
	h = nn.Dense(h, getVar(interScope, g, "weight"), getOptionalVar(interScope, g, "bias"),
		compute.DenseLayoutOutputsInput, act)

	outScope := scope.In("output").In("dense")
	h = nn.Dense(h, getVar(outScope, g, "weight"), getOptionalVar(outScope, g, "bias"),
		compute.DenseLayoutOutputsInput)

	return Add(x, h)
}
