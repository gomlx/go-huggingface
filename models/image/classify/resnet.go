// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package classify

import (
	"fmt"
	"math"
	"strings"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/dtypes/float16"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/go-huggingface/models/safetensors"
	. "github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/core/tensors"
	timages "github.com/gomlx/gomlx/core/tensors/images"
	"github.com/gomlx/gomlx/ml/layers/activation"
	"github.com/gomlx/gomlx/ml/model"
	"github.com/gomlx/gomlx/ml/nn"
)

const resnetBatchNormEps = 1e-5

type resnetBNParams struct {
	weight      *tensors.Tensor
	bias        *tensors.Tensor
	runningMean *tensors.Tensor
	runningVar  *tensors.Tensor
}

func (bn *resnetBNParams) finalizeAll() {
	if bn.weight != nil {
		bn.weight.MustFinalizeAll()
	}
	if bn.bias != nil {
		bn.bias.MustFinalizeAll()
	}
	if bn.runningMean != nil {
		bn.runningMean.MustFinalizeAll()
	}
	if bn.runningVar != nil {
		bn.runningVar.MustFinalizeAll()
	}
}

// loadResNetWeights reads SafeTensors weights for ResNetForImageClassification, folds every
// Conv2d+BatchNorm2d pair into a single Conv2d weight+bias in ChannelsLast [kH, kW, inC, outC]
// layout, and loads them into store.
func (m *Model) loadResNetWeights(backend compute.Backend, store *model.Store) error {
	convs := make(map[string]*tensors.Tensor)
	bns := make(map[string]*resnetBNParams)
	var detectedDType dtypes.DType

	defer func() {
		for _, t := range convs {
			t.MustFinalizeAll()
		}
		for _, bn := range bns {
			bn.finalizeAll()
		}
	}()

	for item, err := range safetensors.IterTensorsFromRepoWithMMap(nil, m.Repo, m.UseMMap()) {
		if err != nil {
			return fmt.Errorf("classify(resnet): failed reading safetensors: %w", err)
		}
		name := item.Name
		if strings.HasSuffix(name, ".num_batches_tracked") {
			item.Tensor.MustFinalizeAll()
			continue
		}
		t := item.Tensor
		if m.forceFloat32 && t.DType() != dtypes.Float32 && t.DType().IsFloat() {
			converted, err := convertTensorToFloat32(t)
			t.MustFinalizeAll()
			if err != nil {
				return fmt.Errorf("classify(resnet): failed converting %s: %w", name, err)
			}
			t = converted
		}
		if detectedDType == dtypes.InvalidDType && t.DType().IsFloat() {
			detectedDType = t.DType()
		}

		switch {
		case strings.HasSuffix(name, ".convolution.weight"):
			prefix := strings.TrimSuffix(name, ".convolution.weight")
			convs[prefix] = t
		case strings.Contains(name, ".normalization."):
			prefix, field, _ := strings.Cut(name, ".normalization.")
			bn := bns[prefix]
			if bn == nil {
				bn = &resnetBNParams{}
				bns[prefix] = bn
			}
			switch field {
			case "weight":
				bn.weight = t
			case "bias":
				bn.bias = t
			case "running_mean":
				bn.runningMean = t
			case "running_var":
				bn.runningVar = t
			default:
				t.MustFinalizeAll()
			}
		default:
			if backend != nil {
				if err := t.MaterializeOnDevice(backend, false, 0); err != nil {
					t.MustFinalizeAll()
					return fmt.Errorf("classify(resnet): failed moving %s to device: %w", name, err)
				}
				t.FinalizeLocal()
			}
			if err := setStoreVariable(store, name, t); err != nil {
				t.MustFinalizeAll()
				return err
			}
		}
	}

	if !m.forceFloat32 && detectedDType != dtypes.InvalidDType {
		m.weightDType = detectedDType
	}
	targetDType := m.DType()

	// Fold each Conv2d + BatchNorm2d pair and load into store.
	for prefix, convW := range convs {
		bn := bns[prefix]
		var foldedW, foldedB *tensors.Tensor
		var err error
		if bn != nil {
			foldedW, foldedB, err = foldConv2DBatchNorm(convW, bn, targetDType)
			if err != nil {
				return fmt.Errorf("classify(resnet): folding BN for %s: %w", prefix, err)
			}
		} else {
			foldedW, err = transposeConv2DWeightOIHWToHWIO(convW)
			if err != nil {
				return fmt.Errorf("classify(resnet): transposing %s: %w", prefix, err)
			}
		}

		if backend != nil {
			if err := foldedW.MaterializeOnDevice(backend, false, 0); err != nil {
				foldedW.MustFinalizeAll()
				if foldedB != nil {
					foldedB.MustFinalizeAll()
				}
				return fmt.Errorf("classify(resnet): moving %s.weight to device: %w", prefix, err)
			}
			foldedW.FinalizeLocal()
		}
		if err := setStoreVariable(store, prefix+".convolution.weight", foldedW); err != nil {
			foldedW.MustFinalizeAll()
			if foldedB != nil {
				foldedB.MustFinalizeAll()
			}
			return err
		}
		if foldedB != nil {
			if backend != nil {
				if err := foldedB.MaterializeOnDevice(backend, false, 0); err != nil {
					foldedB.MustFinalizeAll()
					return fmt.Errorf("classify(resnet): moving %s.bias to device: %w", prefix, err)
				}
				foldedB.FinalizeLocal()
			}
			if err := setStoreVariable(store, prefix+".convolution.bias", foldedB); err != nil {
				foldedB.MustFinalizeAll()
				return err
			}
		}
	}
	return nil
}

// foldConv2DBatchNorm folds BatchNorm2d into Conv2d weight [outC, inC, kH, kW] and produces
// a ChannelsLast kernel [kH, kW, inC, outC] plus bias [outC] of targetDType.
func foldConv2DBatchNorm(convW *tensors.Tensor, bn *resnetBNParams, targetDType dtypes.DType) (*tensors.Tensor, *tensors.Tensor, error) {
	dims := convW.Shape().Dimensions
	if len(dims) != 4 {
		return nil, nil, fmt.Errorf("expected 4D conv weight, got %s", convW.Shape())
	}
	outC, inC, kH, kW := dims[0], dims[1], dims[2], dims[3]

	toF32 := func(t *tensors.Tensor, fallback float64) []float64 {
		vals := make([]float64, outC)
		if t == nil {
			for i := range vals {
				vals[i] = fallback
			}
			return vals
		}
		switch t.DType() {
		case dtypes.Float32:
			tensors.ConstFlatData[float32](t, func(s []float32) {
				for i := range outC {
					vals[i] = float64(s[i])
				}
			})
		case dtypes.Float16:
			tensors.ConstFlatData[float16.Float16](t, func(s []float16.Float16) {
				for i := range outC {
					vals[i] = float64(s[i].Float32())
				}
			})
		case dtypes.BFloat16:
			tensors.ConstFlatData[bfloat16.BFloat16](t, func(s []bfloat16.BFloat16) {
				for i := range outC {
					vals[i] = float64(s[i].Float32())
				}
			})
		}
		return vals
	}

	gamma := toF32(bn.weight, 1.0)
	beta := toF32(bn.bias, 0.0)
	mean := toF32(bn.runningMean, 0.0)
	variance := toF32(bn.runningVar, 1.0)

	scale := make([]float64, outC)
	bias := make([]float64, outC)
	for oc := range outC {
		scale[oc] = gamma[oc] / math.Sqrt(variance[oc]+resnetBatchNormEps)
		bias[oc] = beta[oc] - mean[oc]*scale[oc]
	}

	// Read conv weights as float64 for accurate folding.
	convF64 := make([]float64, outC*inC*kH*kW)
	switch convW.DType() {
	case dtypes.Float32:
		tensors.ConstFlatData[float32](convW, func(s []float32) {
			for i, v := range s {
				convF64[i] = float64(v)
			}
		})
	case dtypes.Float16:
		tensors.ConstFlatData[float16.Float16](convW, func(s []float16.Float16) {
			for i, v := range s {
				convF64[i] = float64(v.Float32())
			}
		})
	case dtypes.BFloat16:
		tensors.ConstFlatData[bfloat16.BFloat16](convW, func(s []bfloat16.BFloat16) {
			for i, v := range s {
				convF64[i] = float64(v.Float32())
			}
		})
	default:
		return nil, nil, fmt.Errorf("unsupported conv weight dtype %s", convW.DType())
	}

	dstW := tensors.FromShape(shapes.Make(targetDType, kH, kW, inC, outC))
	dstB := tensors.FromShape(shapes.Make(targetDType, outC))

	fill := func(setW func(di int, val float32), setB func(oc int, val float32)) {
		for oc := range outC {
			sc := scale[oc]
			setB(oc, float32(bias[oc]))
			for ic := range inC {
				for h := range kH {
					for w := range kW {
						srcIdx := ((oc*inC+ic)*kH+h)*kW + w
						dstIdx := ((h*kW+w)*inC+ic)*outC + oc
						setW(dstIdx, float32(convF64[srcIdx]*sc))
					}
				}
			}
		}
	}

	switch targetDType {
	case dtypes.Float32:
		tensors.MutableFlatData[float32](dstW, func(dw []float32) {
			tensors.MutableFlatData[float32](dstB, func(db []float32) {
				fill(func(di int, v float32) { dw[di] = v }, func(oc int, v float32) { db[oc] = v })
			})
		})
	case dtypes.Float16:
		tensors.MutableFlatData[float16.Float16](dstW, func(dw []float16.Float16) {
			tensors.MutableFlatData[float16.Float16](dstB, func(db []float16.Float16) {
				fill(
					func(di int, v float32) { dw[di] = float16.FromFloat32(v) },
					func(oc int, v float32) { db[oc] = float16.FromFloat32(v) },
				)
			})
		})
	case dtypes.BFloat16:
		tensors.MutableFlatData[bfloat16.BFloat16](dstW, func(dw []bfloat16.BFloat16) {
			tensors.MutableFlatData[bfloat16.BFloat16](dstB, func(db []bfloat16.BFloat16) {
				fill(
					func(di int, v float32) { dw[di] = bfloat16.FromFloat32(v) },
					func(oc int, v float32) { db[oc] = bfloat16.FromFloat32(v) },
				)
			})
		})
	default:
		dstW.MustFinalizeAll()
		dstB.MustFinalizeAll()
		return nil, nil, fmt.Errorf("unsupported target dtype %s", targetDType)
	}
	return dstW, dstB, nil
}

func (m *Model) forwardResNet(scope *model.Scope, images *Node) *Node {
	g := images.Graph()
	cfg := m.Config
	act := m.resolveActivation(cfg.HiddenAct)
	resnetScope := scope.In("resnet")

	// 1. Stem embedder: 7x7 conv stride 2 pad 3 + act + 3x3 maxpool stride 2 pad 1.
	embScope := resnetScope.In("embedder").In("embedder")
	x := resnetConv2D(embScope, images, 2, 3, act)
	x = MaxPool(x).
		ChannelsAxis(timages.ChannelsLast).
		Window(3).
		Strides(2).
		PaddingPerDim([][2]int{{1, 1}, {1, 1}}).
		Done()

	// 2. Encoder stages.
	stagesScope := resnetScope.In("encoder").In("stages")
	inCh := cfg.EmbeddingSize
	for s, depth := range cfg.Depths {
		outCh := cfg.HiddenSizes[s]
		stageScope := stagesScope.In("%d", s)
		if g.AnnotationsEnabled() {
			pop := stageScope.PushProfileScope(g)
			x = m.forwardResNetStage(stageScope, x, inCh, outCh, depth, s, act)
			pop()
		} else {
			x = m.forwardResNetStage(stageScope, x, inCh, outCh, depth, s, act)
		}
		inCh = outCh
	}

	// 3. Global average pooling over spatial dims (H, W) -> [B, outCh].
	pooled := ReduceMean(x, 1, 2)

	// 4. Classifier head: classifier.1.{weight,bias}.
	clsScope := scope.In("classifier").In("1")
	return nn.Dense(pooled, getVar(clsScope, g, "weight"), getOptionalVar(clsScope, g, "bias"),
		compute.DenseLayoutOutputsInput)
}

func (m *Model) forwardResNetStage(stageScope *model.Scope, x *Node, inCh, outCh, depth, stageIdx int, act activation.Type) *Node {
	layersScope := stageScope.In("layers")
	for l := range depth {
		stride := 1
		layerInCh := outCh
		if l == 0 {
			layerInCh = inCh
			if stageIdx > 0 || m.Config.DownsampleInFirstStage {
				stride = 2
			}
		}
		x = m.forwardResNetBlock(layersScope.In("%d", l), x, layerInCh, outCh, stride, act)
	}
	return x
}

func (m *Model) forwardResNetBlock(blockScope *model.Scope, x *Node, inCh, outCh, stride int, act activation.Type) *Node {
	residual := x
	if inCh != outCh || stride != 1 {
		residual = resnetConv2D(blockScope.In("shortcut"), x, stride, 0, activation.TypeNone)
	}

	layersScope := blockScope.In("layer")
	var h *Node
	if m.Config.LayerType == "bottleneck" {
		h = resnetConv2D(layersScope.In("0"), x, 1, 0, act)
		h = resnetConv2D(layersScope.In("1"), h, stride, 1, act)
		h = resnetConv2D(layersScope.In("2"), h, 1, 0, activation.TypeNone)
	} else {
		h = resnetConv2D(layersScope.In("0"), x, stride, 1, act)
		h = resnetConv2D(layersScope.In("1"), h, 1, 1, activation.TypeNone)
	}
	return activation.Apply(act, Add(h, residual))
}

func resnetConv2D(scope *model.Scope, x *Node, stride, pad int, act activation.Type) *Node {
	g := x.Graph()
	convScope := scope.In("convolution")
	kernel := getVar(convScope, g, "weight")
	conv := Convolve(x, kernel).
		ChannelsAxis(timages.ChannelsLast).
		Strides(stride)
	if pad > 0 {
		conv = conv.PaddingPerDim([][2]int{{pad, pad}, {pad, pad}})
	} else {
		conv = conv.NoPadding()
	}
	y := conv.Done()
	if bias := getOptionalVar(convScope, g, "bias"); bias != nil {
		outCh := bias.Shape().Dimensions[0]
		y = Add(y, Reshape(bias, 1, 1, 1, outCh))
	}
	if act != activation.TypeNone {
		y = activation.Apply(act, y)
	}
	return y
}
