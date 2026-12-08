// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package vits

import (
	"math"
	"testing"

	"github.com/gomlx/compute"
	_ "github.com/gomlx/compute/gobackend"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/core/tensors"
	"github.com/gomlx/gomlx/ml/model"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func tinyConfig(stochastic bool) *Config {
	cfg := &Config{
		ModelType:                       "vits",
		VocabSize:                       12,
		HiddenSize:                      16,
		NumHiddenLayers:                 2,
		NumAttentionHeads:               2,
		WindowSize:                      2,
		FFNDim:                          32,
		FFNKernelSize:                   3,
		HiddenAct:                       "relu",
		LayerNormEps:                    1e-5,
		FlowSize:                        16,
		SamplingRate:                    16000,
		LeakyReluSlope:                  0.1,
		PriorEncoderNumFlows:            2,
		PriorEncoderNumWaveNetLayer:     2,
		WaveNetKernelSize:               3,
		WaveNetDilationRate:             1,
		UseStochasticDurationPrediction: boolPtr(stochastic),
		DurationPredictorFilterChannels: 16,
		DurationPredictorKernelSize:     3,
		DurationPredictorNumFlows:       2,
		DurationPredictorFlowBins:       4,
		DurationPredictorTailBound:      5.0,
		DepthSeparableChannels:          2,
		DepthSeparableNumLayers:         2,
		UpsampleInitialChannel:          16,
		UpsampleRates:                   []int{4, 2},
		UpsampleKernelSizes:             []int{8, 4},
		ResBlockKernelSizes:             []int{3, 5},
		ResBlockDilationSizes:           [][]int{{1, 3}, {1, 3}},
		SpeakingRate:                    1.0,
		NoiseScale:                      0.667,
		NoiseScaleDuration:              0.8,
	}
	cfg.applyDefaults()
	return cfg
}

func TestWeightNormAndKernelTransforms(t *testing.T) {
	// Weight norm: g = [2, 3], v = [[[3, 4]], [[0, 5]]] (shape [2, 1, 2])
	// norm(v[0]) = 5 -> w[0] = 2 * [3/5, 4/5] = [1.2, 1.6]
	// norm(v[1]) = 5 -> w[1] = 3 * [0, 1] = [0, 3]
	gT := tensors.FromFlatDataAndDimensions([]float32{2, 3}, 2, 1, 1)
	vT := tensors.FromFlatDataAndDimensions([]float32{3, 4, 0, 5}, 2, 1, 2)
	defer gT.FinalizeAll()
	defer vT.FinalizeAll()

	folded, err := foldWeightNorm(gT, vT)
	require.NoError(t, err)
	defer folded.FinalizeAll()

	got, err := tensorAsFloat32(folded)
	require.NoError(t, err)
	assert.InDeltaSlice(t, []float32{1.2, 1.6, 0.0, 3.0}, got, 1e-5)

	// ConvTranspose1d reversal + transpose: [C_in=1, C_out=1, K=3] = [10, 20, 30] -> [30, 20, 10]
	ct := tensors.FromFlatDataAndDimensions([]float32{10, 20, 30}, 1, 1, 3)
	defer ct.FinalizeAll()
	convT, err := convertConvTranspose1dWeight(ct)
	require.NoError(t, err)
	defer convT.FinalizeAll()
	gotCT, err := tensorAsFloat32(convT)
	require.NoError(t, err)
	assert.Equal(t, []float32{30, 20, 10}, gotCT)
	assert.Equal(t, []int{3, 1, 1}, convT.Shape().Dimensions)
}

func TestTinyVITSForwardDynamicAndStatic(t *testing.T) {
	backend, err := compute.NewWithConfig("go")
	require.NoError(t, err)
	defer backend.Finalize()

	for _, stochastic := range []bool{true, false} {
		name := "deterministic"
		if stochastic {
			name = "stochastic"
		}
		t.Run(name, func(t *testing.T) {
			cfg := tinyConfig(stochastic)
			m, err := NewModelFromConfig(cfg)
			require.NoError(t, err)

			for _, dynamic := range []bool{true, false} {
				store := model.NewStore()
				synth := NewSynthesizerWithStore(backend, m, store, nil).WithDynamicShapes(dynamic)
				defer synth.Close()

				res, err := synth.SynthesizeTokens([]int{0, 1, 0, 2, 0, 3, 0}).
					WithSeed(42).
					DoneWithDetails()
				require.NoError(t, err)
				require.NotNil(t, res.Audio)
				assert.Equal(t, cfg.SamplingRate, res.Audio.SampleRate)
				assert.Equal(t, res.PredictedLength*cfg.HopLength(), len(res.Audio.Samples))

				// All samples must be finite and within [-1, 1] (HiFi-GAN ends with Tanh).
				for i, v := range res.Audio.Samples {
					require.False(t, math.IsNaN(float64(v)) || math.IsInf(float64(v), 0), "non-finite sample at %d", i)
					require.GreaterOrEqual(t, v, float32(-1.0001))
					require.LessOrEqual(t, v, float32(1.0001))
				}

				// Run a second sentence of different length to verify dynamic reuse & static bucketing.
				res2, err := synth.SynthesizeTokens([]int{0, 4, 0, 5, 0}).
					WithSeed(42).
					DoneWithDetails()
				require.NoError(t, err)
				assert.Equal(t, res2.PredictedLength*cfg.HopLength(), len(res2.Audio.Samples))
			}
		})
	}
}

func TestRQSReverseIdentityOutsideTailAndZeroParams(t *testing.T) {
	backend, err := compute.NewWithConfig("go")
	require.NoError(t, err)
	defer backend.Finalize()

	// With zero widths/heights and constant boundary-matching derivatives, the spline is identity.
	exec, err := graph.NewExec(backend, func(x, w, h, d *graph.Node) *graph.Node {
		return unconstrainedRQSReverse(x, w, h, d, 5.0)
	})
	require.NoError(t, err)
	defer exec.Finalize()

	// Include points inside [-5, 5] and outside [-5, 5] (e.g., -7.5, +8.2).
	xVals := []float32{-7.5, -5.0, -2.3, 0.0, 1.7, 4.9, 8.2}
	T := len(xVals)
	const K = 4
	cVal := float32(math.Log(math.Exp(1.0-rqsMinDerivative) - 1.0))

	wVals := make([]float32, T*K)
	hVals := make([]float32, T*K)
	dVals := make([]float32, T*(K-1))
	for i := range dVals {
		dVals[i] = cVal
	}

	xT := tensors.FromFlatDataAndDimensions(xVals, 1, T, 1)
	wT := tensors.FromFlatDataAndDimensions(wVals, 1, T, 1, K)
	hT := tensors.FromFlatDataAndDimensions(hVals, 1, T, 1, K)
	dT := tensors.FromFlatDataAndDimensions(dVals, 1, T, 1, K-1)
	defer xT.FinalizeAll()
	defer wT.FinalizeAll()
	defer hT.FinalizeAll()
	defer dT.FinalizeAll()

	outT, err := exec.Call1(xT, wT, hT, dT)
	require.NoError(t, err)
	defer outT.FinalizeAll()

	var got []float32
	outT.ConstFlatData(func(flat any) {
		got = append([]float32(nil), flat.([]float32)...)
	})
	assert.Equal(t, shapes.Make(dtypes.Float32, 1, T, 1), outT.Shape())
	assert.InDeltaSlice(t, xVals, got, 1e-4)
}
