// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package vits

import (
	"math"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	. "github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/ml/layers/activation"
	"github.com/gomlx/gomlx/ml/model"
	"github.com/gomlx/gomlx/ml/model/initializer"
)

const (
	rqsMinBinWidth   = 1e-3
	rqsMinBinHeight  = 1e-3
	rqsMinDerivative = 1e-3
)

// vitsDurationPredictor dispatches to either VitsStochasticDurationPredictor or
// deterministic VitsDurationPredictor based on config.
//
// Inputs (ChannelsLast):
//   - hidden: [B, T, hiddenSize]
//   - paddingMask: [B, T, 1]
//   - durationNoise: [B, T, 2] (pre-scaled by noise_scale_duration; only used when stochastic)
//   - speakerCond: optional [B, 1, speakerEmbeddingSize] (nil for single-speaker models)
//
// Returns logDuration of shape [B, T, 1].
func (m *Model) vitsDurationPredictor(scope *model.Scope, hidden, paddingMask, durationNoise, speakerCond *Node) *Node {
	scope = scope.In("duration_predictor")
	if m.Config.UseStochasticDuration() {
		return m.vitsStochasticDurationPredictor(scope, hidden, paddingMask, durationNoise, speakerCond)
	}
	return m.vitsDeterministicDurationPredictor(scope, hidden, paddingMask, speakerCond)
}

func (m *Model) vitsDeterministicDurationPredictor(scope *model.Scope, hidden, paddingMask, speakerCond *Node) *Node {
	cfg := m.Config
	k := cfg.DurationPredictorKernelSize
	pad := k / 2
	fc := cfg.DurationPredictorFilterChannels

	x := hidden
	if speakerCond != nil {
		x = Add(x, vitsConv1dPointwise(scope.In("cond"), speakerCond, cfg.HiddenSize, true))
	}

	x = vitsConv1d(scope.In("conv_1"), Mul(x, paddingMask), fc, k, pad, pad, 1, 1, true)
	x = activation.Relu(x)
	x = vitsLayerNorm(scope.In("norm_1"), x, cfg.LayerNormEps)

	x = vitsConv1d(scope.In("conv_2"), Mul(x, paddingMask), fc, k, pad, pad, 1, 1, true)
	x = activation.Relu(x)
	x = vitsLayerNorm(scope.In("norm_2"), x, cfg.LayerNormEps)

	x = vitsConv1dPointwise(scope.In("proj"), Mul(x, paddingMask), 1, true)
	return Mul(x, paddingMask)
}

// vitsStochasticDurationPredictor implements VitsStochasticDurationPredictor.forward(..., reverse=True).
func (m *Model) vitsStochasticDurationPredictor(scope *model.Scope, hidden, paddingMask, durationNoise, speakerCond *Node) *Node {
	cfg := m.Config

	cond := vitsConv1dPointwise(scope.In("conv_pre"), hidden, cfg.HiddenSize, true)
	if speakerCond != nil {
		cond = Add(cond, vitsConv1dPointwise(scope.In("cond"), speakerCond, cfg.HiddenSize, true))
	}
	cond = m.vitsDilatedDepthSeparableConv(scope.In("conv_dds"), cond, paddingMask, nil)
	cond = Mul(vitsConv1dPointwise(scope.In("conv_proj"), cond, cfg.HiddenSize, true), paddingMask)

	// Match Hugging Face modeling_vits.py reverse flow order verbatim:
	//   self.flows = [ElementwiseAffine (0), ConvFlow_1 (1), ..., ConvFlow_N (N)]
	//   flows = list(reversed(self.flows))
	//   flows = flows[:-2] + [flows[-1]]  # evaluates N, N-1, ..., 2, then 0 (skips index 1)
	latents := durationNoise // [B, T, 2]
	flowsScope := scope.In("flows")
	for flowIdx := cfg.DurationPredictorNumFlows; flowIdx >= 2; flowIdx-- {
		latents = Reverse(latents, 2)
		latents = m.vitsConvFlowReverse(flowsScope.In("%d", flowIdx), latents, paddingMask, cond)
	}
	// Final flow: index 0 (VitsElementwiseAffine).
	latents = Reverse(latents, 2)
	latents = m.vitsElementwiseAffineReverse(flowsScope.In("0"), latents, paddingMask)

	// Split [B, T, 2] -> logDuration [B, T, 1].
	return SliceAxis(latents, 2, AxisRange(0, 1))
}

// vitsDilatedDepthSeparableConv implements VitsDilatedDepthSeparableConv in ChannelsLast [B, T, C].
func (m *Model) vitsDilatedDepthSeparableConv(scope *model.Scope, x, paddingMask, globalCond *Node) *Node {
	cfg := m.Config
	k := cfg.DurationPredictorKernelSize
	ch := cfg.HiddenSize

	if globalCond != nil {
		x = Add(x, globalCond)
	}

	dilatedScope := scope.In("convs_dilated")
	pointwiseScope := scope.In("convs_pointwise")
	norms1Scope := scope.In("norms_1")
	norms2Scope := scope.In("norms_2")

	dilation := 1
	for i := range cfg.DepthSeparableNumLayers {
		pad := (k*dilation - dilation) / 2

		h := vitsConv1d(dilatedScope.In("%d", i), Mul(x, paddingMask), ch, k, pad, pad, dilation, ch, true)
		h = vitsLayerNorm(norms1Scope.In("%d", i), h, cfg.LayerNormEps)
		h = activation.Gelu(h) // Exact erf GELU matching PyTorch F.gelu

		h = vitsConv1dPointwise(pointwiseScope.In("%d", i), h, ch, true)
		h = vitsLayerNorm(norms2Scope.In("%d", i), h, cfg.LayerNormEps)
		h = activation.Gelu(h)

		x = Add(x, h)
		dilation *= k
	}
	return Mul(x, paddingMask)
}

// vitsElementwiseAffineReverse implements VitsElementwiseAffine.forward(..., reverse=True).
func (m *Model) vitsElementwiseAffineReverse(scope *model.Scope, x, paddingMask *Node) *Node {
	g := x.Graph()
	dtype := x.DType()
	ch := m.Config.DepthSeparableChannels

	translate := scope.WithInitializer(initializer.Zero).VariableWithShape("translate", shapes.Make(dtype, ch)).NodeValue(g)
	logScale := scope.WithInitializer(initializer.Zero).VariableWithShape("log_scale", shapes.Make(dtype, ch)).NodeValue(g)

	translate = ExpandLeftToRank(translate, x.Rank())
	logScale = ExpandLeftToRank(logScale, x.Rank())

	out := Mul(Sub(x, translate), Exp(Neg(logScale)))
	return Mul(out, paddingMask)
}

// vitsConvFlowReverse implements VitsConvFlow.forward(..., reverse=True) using a branchless
// inverse rational quadratic spline.
func (m *Model) vitsConvFlowReverse(scope *model.Scope, x, paddingMask, globalCond *Node) *Node {
	cfg := m.Config
	halfCh := cfg.DepthSeparableChannels / 2
	numBins := cfg.DurationPredictorFlowBins
	tailBound := cfg.DurationPredictorTailBound
	filterCh := cfg.HiddenSize
	invSqrtFilter := 1.0 / math.Sqrt(float64(filterCh))

	firstHalf := SliceAxis(x, 2, AxisRange(0, halfCh))         // [B, T, halfCh]
	secondHalf := SliceAxis(x, 2, AxisRange(halfCh, 2*halfCh)) // [B, T, halfCh]

	h := vitsConv1dPointwise(scope.In("conv_pre"), firstHalf, filterCh, true)
	h = m.vitsDilatedDepthSeparableConv(scope.In("conv_dds"), h, paddingMask, globalCond)
	h = Mul(vitsConv1dPointwise(scope.In("conv_proj"), h, halfCh*(numBins*3-1), true), paddingMask)

	// Reshape [B, T, halfCh*(3*numBins-1)] -> [B, T, halfCh, 3*numBins-1].
	bSpec := DimensionSpecFor(x, 0)
	tSpec := DimensionSpecFor(x, 1)
	h = DynamicReshape(h, bSpec, tSpec, StaticDim(halfCh), StaticDim(numBins*3-1))

	unnormWidths := MulScalar(SliceAxis(h, -1, AxisRange(0, numBins)), invSqrtFilter)
	unnormHeights := MulScalar(SliceAxis(h, -1, AxisRange(numBins, 2*numBins)), invSqrtFilter)
	unnormDerivs := SliceAxis(h, -1, AxisRange(2*numBins, 3*numBins-1))

	secondHalf = unconstrainedRQSReverse(secondHalf, unnormWidths, unnormHeights, unnormDerivs, tailBound)
	return Mul(Concatenate([]*Node{firstHalf, secondHalf}, 2), paddingMask)
}

// unconstrainedRQSReverse evaluates the inverse piecewise rational quadratic spline
// branchlessly on all elements, returning identity outside [-tailBound, tailBound].
//
// Shapes:
//   - inputs: [B, T, C]
//   - unnormWidths, unnormHeights: [B, T, C, K]
//   - unnormDerivs: [B, T, C, K-1]
func unconstrainedRQSReverse(inputs, unnormWidths, unnormHeights, unnormDerivs *Node, tailBound float64) *Node {
	g := inputs.Graph()
	dtype := inputs.DType()
	numBins := unnormWidths.Shape().Dimensions[unnormWidths.Rank()-1]
	lower := -tailBound
	upper := tailBound
	span := upper - lower

	insideMask := LogicalAnd(
		GreaterOrEqual(inputs, Scalar(g, dtype, lower)),
		LessOrEqual(inputs, Scalar(g, dtype, upper)),
	)
	// Clamp out-of-range elements to 0 while computing the spline; Where restores identity at the end.
	safeIn := Where(insideMask, inputs, ScalarZero(g, dtype))

	// Pad boundary derivatives with constant = log(exp(1 - min_derivative) - 1).
	boundaryConst := math.Log(math.Exp(1.0-rqsMinDerivative) - 1.0)
	paddedDerivs := Pad(unnormDerivs, Scalar(g, dtype, boundaryConst),
		compute.PadAxis{}, compute.PadAxis{}, compute.PadAxis{}, compute.PadAxis{Start: 1, End: 1})
	derivatives := AddScalar(Softplus(paddedDerivs), rqsMinDerivative) // [B, T, C, K+1]

	// Compute normalized cumulative widths and heights in [lower, upper].
	cumWidths, widths := rqsCumulativeBins(unnormWidths, numBins, rqsMinBinWidth, lower, upper, span)
	cumHeights, heights := rqsCumulativeBins(unnormHeights, numBins, rqsMinBinHeight, lower, upper, span)

	// In reverse mode, locate which height bin contains safeIn.
	// Add 1e-6 to the upper endpoint (matching modeling_vits.py) so inputs == upper map to bin K-1.
	epsVec := make([]float32, numBins+1)
	epsVec[numBins] = 1e-6
	binLocs := Add(cumHeights, ConvertDType(ExpandLeftToRank(Const(g, epsVec), cumHeights.Rank()), dtype))

	// binIdx = clamp(sum(safeIn[..., None] >= binLocs, axis=-1) - 1, 0, numBins-1)
	ge := ConvertDType(GreaterOrEqual(InsertAxes(safeIn, -1), binLocs), dtypes.Int32)
	binIdx := SubScalar(ReduceSum(ge, -1), 1)
	binIdx = Clamp(ScalarZero(g, dtypes.Int32), binIdx, Scalar(g, dtypes.Int32, numBins-1))

	// Select per-element bin parameters via OneHot dot reduction over the K=10 bins.
	binMask := OneHot(binIdx, numBins, dtype) // [B, T, C, K]
	selectBin := func(vals *Node) *Node {
		return ReduceSum(Mul(vals, binMask), -1)
	}

	inputCumWidths := selectBin(SliceAxis(cumWidths, -1, AxisRange(0, numBins)))
	inputBinWidths := selectBin(widths)
	inputCumHeights := selectBin(SliceAxis(cumHeights, -1, AxisRange(0, numBins)))
	inputHeights := selectBin(heights)
	delta := Div(heights, widths)
	inputDelta := selectBin(delta)
	inputDeriv := selectBin(SliceAxis(derivatives, -1, AxisRange(0, numBins)))
	inputDerivNext := selectBin(SliceAxis(derivatives, -1, AxisRange(1, numBins+1)))

	// Solve the inverse rational quadratic equation:
	//   a * root^2 + b * root + c = 0
	//   root = 2c / (-b - sqrt(b^2 - 4ac))
	inter1 := Sub(Add(inputDeriv, inputDerivNext), MulScalar(inputDelta, 2.0))
	inter2 := Sub(safeIn, inputCumHeights)
	inter3 := Mul(inter2, inter1)

	a := Add(Mul(inputHeights, Sub(inputDelta, inputDeriv)), inter3)
	b := Sub(Mul(inputHeights, inputDeriv), inter3)
	c := Neg(Mul(inputDelta, inter2))

	discriminant := Sub(Square(b), MulScalar(Mul(a, c), 4.0))
	discriminant = Max(discriminant, ScalarZero(g, dtype))

	root := Div(MulScalar(c, 2.0), Sub(Neg(b), Sqrt(discriminant)))
	splineOut := Add(Mul(root, inputBinWidths), inputCumWidths)

	return Where(insideMask, splineOut, inputs)
}

func rqsCumulativeBins(unnorm *Node, numBins int, minBin, lower, upper, span float64) (cumBins, binSizes *Node) {
	g := unnorm.Graph()
	dtype := unnorm.DType()

	probs := Softmax(unnorm, -1)
	sizes := AddScalar(MulScalar(probs, 1.0-minBin*float64(numBins)), minBin)
	cum := CumSum(sizes, -1)                                        // [B, T, C, K]
	cum = AddScalar(MulScalar(cum, span), lower)                    // scale to [lower, upper]
	mid := SliceAxis(cum, -1, AxisRange(0, numBins-1))              // [B, T, C, K-1]

	// Force exact endpoints: cumBins[..., 0] = lower, cumBins[..., K] = upper.
	bSpec := DimensionSpecFor(unnorm, 0)
	tSpec := DimensionSpecFor(unnorm, 1)
	cSpec := DimensionSpecFor(unnorm, 2)
	lowerEnd := DynamicBroadcastToDims(Scalar(g, dtype, lower), bSpec, tSpec, cSpec, StaticDim(1))
	upperEnd := DynamicBroadcastToDims(Scalar(g, dtype, upper), bSpec, tSpec, cSpec, StaticDim(1))
	cumBins = Concatenate([]*Node{lowerEnd, mid, upperEnd}, -1) // [B, T, C, K+1]

	binSizes = Sub(
		SliceAxis(cumBins, -1, AxisRange(1, numBins+1)),
		SliceAxis(cumBins, -1, AxisRange(0, numBins)),
	)
	return cumBins, binSizes
}
