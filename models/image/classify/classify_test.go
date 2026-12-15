// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package classify

import (
	"encoding/json"
	"image"
	"image/color"
	"math"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	_ "github.com/gomlx/compute/gobackend"
	"github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/core/tensors"
	timages "github.com/gomlx/gomlx/core/tensors/images"
	"github.com/gomlx/gomlx/ml/model"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestPreprocessorConfigUnmarshal(t *testing.T) {
	t.Run("ViT scalar size", func(t *testing.T) {
		raw := `{"do_normalize": true, "do_resize": true, "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5], "size": 224}`
		var cfg PreprocessorConfig
		require.NoError(t, json.Unmarshal([]byte(raw), &cfg))
		cfg.applyDefaults()
		h, w := cfg.TargetSize(0, 0)
		assert.Equal(t, 224, h)
		assert.Equal(t, 224, w)
		assert.Equal(t, []float32{0.5, 0.5, 0.5}, cfg.ImageMean)
	})

	t.Run("Object shortest_edge and crop_size", func(t *testing.T) {
		raw := `{"do_resize": true, "do_center_crop": true, "size": {"shortest_edge": 256}, "crop_size": {"height": 224, "width": 224}}`
		var cfg PreprocessorConfig
		require.NoError(t, json.Unmarshal([]byte(raw), &cfg))
		cfg.applyDefaults()
		h, w := cfg.TargetSize(0, 0)
		assert.Equal(t, 224, h)
		assert.Equal(t, 224, w)
		assert.Equal(t, 256, cfg.Size.ShortestEdge)
	})
}

func TestPreprocessImage(t *testing.T) {
	// Solid color image: R=255, G=128, B=0 -> after /255 and (x - 0.5)/0.5 -> [1.0, ~0.0039, -1.0].
	img := image.NewRGBA(image.Rect(0, 0, 16, 12))
	c := color.RGBA{R: 255, G: 128, B: 0, A: 255}
	for y := range 12 {
		for x := range 16 {
			img.SetRGBA(x, y, c)
		}
	}

	preproc := DefaultPreprocessorConfig()
	preproc.ImageMean = []float32{0.5, 0.5, 0.5}
	preproc.ImageStd = []float32{0.5, 0.5, 0.5}

	for _, layout := range []timages.ChannelsAxisConfig{timages.ChannelsLast, timages.ChannelsFirst} {
		spec := InputSpec{
			Height:       8,
			Width:        6,
			Channels:     3,
			ChannelsAxis: layout,
			DType:        dtypes.Float32,
			Preprocessor: preproc,
		}
		tensor, err := PreprocessImage(img, spec)
		require.NoError(t, err)
		defer tensor.MustFinalizeAll()

		assert.Equal(t, spec.SingleImageShape(), tensor.Shape())
		vals := tensors.MustCopyFlatData[float32](tensor)
		expectedR := float32(1.0)
		expectedG := float32((128.0/255.0 - 0.5) / 0.5)
		expectedB := float32(-1.0)
		if layout == timages.ChannelsLast {
			assert.InDelta(t, expectedR, vals[0], 1e-4)
			assert.InDelta(t, expectedG, vals[1], 1e-4)
			assert.InDelta(t, expectedB, vals[2], 1e-4)
		} else {
			plane := 8 * 6
			assert.InDelta(t, expectedR, vals[0], 1e-4)
			assert.InDelta(t, expectedG, vals[plane], 1e-4)
			assert.InDelta(t, expectedB, vals[2*plane], 1e-4)
		}
	}
}

func makeConstTensor(dims []int, val float32) *tensors.Tensor {
	t := tensors.FromShape(shapes.Make(dtypes.Float32, dims...))
	tensors.MutableFlatData[float32](t, func(flat []float32) {
		for i := range flat {
			flat[i] = val
		}
	})
	return t
}

func TestSyntheticViTForward(t *testing.T) {
	backend, err := compute.NewWithConfig("go")
	require.NoError(t, err)
	defer backend.Finalize()

	cfg := &Config{
		ModelType:         "vit",
		ImageSize:         16,
		PatchSize:         4,
		NumChannels:       3,
		HiddenSize:        16,
		IntermediateSize:  32,
		NumHiddenLayers:   2,
		NumAttentionHeads: 2,
		NumLabels:         5,
		LayerNormEps:      1e-12,
		HiddenAct:         "gelu",
	}
	m, err := NewModelFromConfig(cfg, nil)
	require.NoError(t, err)

	store := model.NewStore()
	numPatches := (cfg.ImageSize / cfg.PatchSize) * (cfg.ImageSize / cfg.PatchSize)
	mustSet := func(name string, dims []int, val float32) {
		require.NoError(t, setStoreVariable(store, name, makeConstTensor(dims, val)))
	}

	mustSet("vit.embeddings.cls_token", []int{1, 1, cfg.HiddenSize}, 0.1)
	mustSet("vit.embeddings.position_embeddings", []int{1, 1 + numPatches, cfg.HiddenSize}, 0.01)
	mustSet("vit.embeddings.patch_embeddings.projection.weight", []int{cfg.PatchSize, cfg.PatchSize, cfg.NumChannels, cfg.HiddenSize}, 0.05)
	mustSet("vit.embeddings.patch_embeddings.projection.bias", []int{cfg.HiddenSize}, 0.0)
	for i := range cfg.NumHiddenLayers {
		p := "vit.encoder.layer." + string(rune('0'+i))
		mustSet(p+".layernorm_before.weight", []int{cfg.HiddenSize}, 1.0)
		mustSet(p+".layernorm_before.bias", []int{cfg.HiddenSize}, 0.0)
		for _, proj := range []string{"query", "key", "value"} {
			mustSet(p+".attention.attention."+proj+".weight", []int{cfg.HiddenSize, cfg.HiddenSize}, 0.02)
			mustSet(p+".attention.attention."+proj+".bias", []int{cfg.HiddenSize}, 0.0)
		}
		mustSet(p+".attention.output.dense.weight", []int{cfg.HiddenSize, cfg.HiddenSize}, 0.02)
		mustSet(p+".attention.output.dense.bias", []int{cfg.HiddenSize}, 0.0)
		mustSet(p+".layernorm_after.weight", []int{cfg.HiddenSize}, 1.0)
		mustSet(p+".layernorm_after.bias", []int{cfg.HiddenSize}, 0.0)
		mustSet(p+".intermediate.dense.weight", []int{cfg.IntermediateSize, cfg.HiddenSize}, 0.02)
		mustSet(p+".intermediate.dense.bias", []int{cfg.IntermediateSize}, 0.0)
		mustSet(p+".output.dense.weight", []int{cfg.HiddenSize, cfg.IntermediateSize}, 0.02)
		mustSet(p+".output.dense.bias", []int{cfg.HiddenSize}, 0.0)
	}
	mustSet("vit.layernorm.weight", []int{cfg.HiddenSize}, 1.0)
	mustSet("vit.layernorm.bias", []int{cfg.HiddenSize}, 0.0)
	mustSet("classifier.weight", []int{cfg.NumLabels, cfg.HiddenSize}, 0.1)
	mustSet("classifier.bias", []int{cfg.NumLabels}, 0.0)

	exec := model.MustNewExec(backend, store, func(scope *model.Scope, imgs *graph.Node) *graph.Node {
		return m.Forward(scope, imgs)
	})
	defer exec.Finalize()

	input := makeConstTensor([]int{2, 16, 16, 3}, 0.5)
	defer input.MustFinalizeAll()
	logits := exec.MustExec1(input)
	defer logits.MustFinalizeAll()

	assert.Equal(t, shapes.Make(dtypes.Float32, 2, 5), logits.Shape())
	for _, v := range tensors.MustCopyFlatData[float32](logits) {
		assert.False(t, math.IsNaN(float64(v)) || math.IsInf(float64(v), 0))
	}
}

func TestSyntheticResNetForwardAndBNFold(t *testing.T) {
	backend, err := compute.NewWithConfig("go")
	require.NoError(t, err)
	defer backend.Finalize()

	// Verify foldConv2DBatchNorm algebra:
	// convW = 2.0, gamma = 3.0, beta = 1.0, mean = 0.5, var = 4.0 - eps => scale = 3/2 = 1.5,
	// foldedW = 3.0, foldedB = 1.0 - 0.5*1.5 = 0.25.
	convW := makeConstTensor([]int{2, 1, 1, 1}, 2.0)
	bn := &resnetBNParams{
		weight:      makeConstTensor([]int{2}, 3.0),
		bias:        makeConstTensor([]int{2}, 1.0),
		runningMean: makeConstTensor([]int{2}, 0.5),
		runningVar:  makeConstTensor([]int{2}, float32(4.0-resnetBatchNormEps)),
	}
	foldedW, foldedB, err := foldConv2DBatchNorm(convW, bn, dtypes.Float32)
	require.NoError(t, err)
	assert.InDelta(t, 3.0, tensors.MustCopyFlatData[float32](foldedW)[0], 1e-5)
	assert.InDelta(t, 0.25, tensors.MustCopyFlatData[float32](foldedB)[0], 1e-5)
	convW.MustFinalizeAll()
	bn.finalizeAll()
	foldedW.MustFinalizeAll()
	foldedB.MustFinalizeAll()

	cfg := &Config{
		ModelType:     "resnet",
		ImageSize:     32,
		NumChannels:   3,
		EmbeddingSize: 8,
		HiddenSizes:   []int{16, 32},
		Depths:        []int{1, 1},
		LayerType:     "bottleneck",
		HiddenAct:     "relu",
		NumLabels:     7,
	}
	m, err := NewModelFromConfig(cfg, nil)
	require.NoError(t, err)

	store := model.NewStore()
	mustSetConv := func(prefix string, kH, kW, inC, outC int) {
		require.NoError(t, setStoreVariable(store, prefix+".convolution.weight", makeConstTensor([]int{kH, kW, inC, outC}, 0.05)))
		require.NoError(t, setStoreVariable(store, prefix+".convolution.bias", makeConstTensor([]int{outC}, 0.01)))
	}

	mustSetConv("resnet.embedder.embedder", 7, 7, 3, 8)
	// Stage 0: in=8, out=16, mid=4
	mustSetConv("resnet.encoder.stages.0.layers.0.shortcut", 1, 1, 8, 16)
	mustSetConv("resnet.encoder.stages.0.layers.0.layer.0", 1, 1, 8, 4)
	mustSetConv("resnet.encoder.stages.0.layers.0.layer.1", 3, 3, 4, 4)
	mustSetConv("resnet.encoder.stages.0.layers.0.layer.2", 1, 1, 4, 16)
	// Stage 1: in=16, out=32, mid=8
	mustSetConv("resnet.encoder.stages.1.layers.0.shortcut", 1, 1, 16, 32)
	mustSetConv("resnet.encoder.stages.1.layers.0.layer.0", 1, 1, 16, 8)
	mustSetConv("resnet.encoder.stages.1.layers.0.layer.1", 3, 3, 8, 8)
	mustSetConv("resnet.encoder.stages.1.layers.0.layer.2", 1, 1, 8, 32)
	// Classifier
	require.NoError(t, setStoreVariable(store, "classifier.1.weight", makeConstTensor([]int{7, 32}, 0.1)))
	require.NoError(t, setStoreVariable(store, "classifier.1.bias", makeConstTensor([]int{7}, 0.0)))

	exec := model.MustNewExec(backend, store, func(scope *model.Scope, imgs *graph.Node) *graph.Node {
		return m.Forward(scope, imgs)
	})
	defer exec.Finalize()

	input := makeConstTensor([]int{2, 32, 32, 3}, 0.5)
	defer input.MustFinalizeAll()
	logits := exec.MustExec1(input)
	defer logits.MustFinalizeAll()

	assert.Equal(t, shapes.Make(dtypes.Float32, 2, 7), logits.Shape())
	for _, v := range tensors.MustCopyFlatData[float32](logits) {
		assert.False(t, math.IsNaN(float64(v)) || math.IsInf(float64(v), 0))
	}
}
