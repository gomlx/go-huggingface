// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package vits

import (
	"github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/ml/model"
)

// vitsWaveNet implements VitsWaveNet in ChannelsLast [B, T, C].
//
// Parameters:
//   - x: [B, T, hiddenSize]
//   - paddingMask: [B, T, 1]
//   - speakerCond: optional [B, 1, speakerEmbeddingSize] (nil for single-speaker models)
//   - numLayers: number of gated WaveNet residual layers
func (m *Model) vitsWaveNet(scope *model.Scope, x, paddingMask, speakerCond *graph.Node, numLayers int) *graph.Node {
	cfg := m.Config
	ch := cfg.HiddenSize
	k := cfg.WaveNetKernelSize
	dilRate := cfg.WaveNetDilationRate

	outputs := graph.ZerosLike(x)

	var condProj *graph.Node
	if speakerCond != nil && cfg.SpeakerEmbeddingSize > 0 {
		condProj = vitsConv1dPointwise(scope.In("cond_layer"), speakerCond, 2*ch*numLayers, true)
	}

	inScope := scope.In("in_layers")
	resSkipScope := scope.In("res_skip_layers")

	dilation := 1
	for i := range numLayers {
		pad := (k*dilation - dilation) / 2

		h := vitsConv1d(inScope.In("%d", i), x, 2*ch, k, pad, pad, dilation, 1, true)
		if condProj != nil {
			offset := i * 2 * ch
			condSlice := graph.SliceAxis(condProj, 2, graph.AxisRange(offset, offset+2*ch))
			h = graph.Add(h, condSlice)
		}

		// Gated activation: tanh(h[..., :C]) * sigmoid(h[..., C:])
		tAct := graph.Tanh(graph.SliceAxis(h, 2, graph.AxisRange(0, ch)))
		sAct := graph.Sigmoid(graph.SliceAxis(h, 2, graph.AxisRange(ch, 2*ch)))
		acts := graph.Mul(tAct, sAct)

		if i < numLayers-1 {
			resSkip := vitsConv1dPointwise(resSkipScope.In("%d", i), acts, 2*ch, true)
			resActs := graph.SliceAxis(resSkip, 2, graph.AxisRange(0, ch))
			skipActs := graph.SliceAxis(resSkip, 2, graph.AxisRange(ch, 2*ch))
			x = graph.Mul(graph.Add(x, resActs), paddingMask)
			outputs = graph.Add(outputs, skipActs)
		} else {
			resSkip := vitsConv1dPointwise(resSkipScope.In("%d", i), acts, ch, true)
			outputs = graph.Add(outputs, resSkip)
		}
		dilation *= dilRate
	}
	return graph.Mul(outputs, paddingMask)
}

// vitsFlowReverse implements VitsResidualCouplingBlock.forward(..., reverse=True)
// in ChannelsLast [B, T, flowSize].
func (m *Model) vitsFlowReverse(scope *model.Scope, x, paddingMask, speakerCond *graph.Node) *graph.Node {
	cfg := m.Config
	halfCh := cfg.FlowSize / 2
	flowsScope := scope.In("flow").In("flows")

	for i := cfg.PriorEncoderNumFlows - 1; i >= 0; i-- {
		// Reverse channel order before each inverse coupling layer.
		x = graph.Reverse(x, 2)

		layerScope := flowsScope.In("%d", i)
		firstHalf := graph.SliceAxis(x, 2, graph.AxisRange(0, halfCh))
		secondHalf := graph.SliceAxis(x, 2, graph.AxisRange(halfCh, 2*halfCh))

		h := graph.Mul(vitsConv1dPointwise(layerScope.In("conv_pre"), firstHalf, cfg.HiddenSize, true), paddingMask)
		h = m.vitsWaveNet(layerScope.In("wavenet"), h, paddingMask, speakerCond, cfg.PriorEncoderNumWaveNetLayer)
		mean := graph.Mul(vitsConv1dPointwise(layerScope.In("conv_post"), h, halfCh, true), paddingMask)

		// In modeling_vits.py, log_stddev is identically 0, so exp(-log_stddev) == 1.
		secondHalf = graph.Mul(graph.Sub(secondHalf, mean), paddingMask)
		x = graph.Concatenate([]*graph.Node{firstHalf, secondHalf}, 2)
	}
	return x
}
