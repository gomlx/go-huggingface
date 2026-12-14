// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package vits

import (
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	. "github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/core/tensors/images"
	"github.com/gomlx/gomlx/ml/layers/activation"
	"github.com/gomlx/gomlx/ml/model"
	"github.com/gomlx/gomlx/ml/model/initializer"
)

// vitsConvTranspose1d implements PyTorch nn.ConvTranspose1d(inCh, outCh, K, stride=S, padding=P)
// in ChannelsLast [B, T, C] using GoMLX ConvGeneral with InputDilations(S) and a pre-reversed
// kernel [K_rev, C_in, C_out].
func vitsConvTranspose1d(scope *model.Scope, x *Node, outChannels, kernelSize, stride, pad int) *Node {
	g := x.Graph()
	if g.AnnotationsEnabled() {
		defer scope.PushProfileScope(g)()
	}
	inChannels := x.Shape().Dimensions[2]
	dtype := x.DType()

	w := scope.VariableWithShape("weight", shapes.Make(dtype, kernelSize, inChannels, outChannels)).NodeValue(g)
	effPad := kernelSize - 1 - pad
	out := Convolve(x, w).
		ChannelsAxis(images.ChannelsLast).
		InputDilationPerAxis(stride).
		PaddingPerDim([][2]int{{effPad, effPad}}).
		Done()

	b := scope.WithInitializer(initializer.Zero).VariableWithShape("bias", shapes.Make(dtype, outChannels)).NodeValue(g)
	return Add(out, ExpandLeftToRank(b, out.Rank()))
}

// vitsHifiGanResidualBlock implements HifiGanResidualBlock in ChannelsLast [B, T, C].
func (m *Model) vitsHifiGanResidualBlock(scope *model.Scope, x *Node, channels, kernelSize int, dilations []int) *Node {
	slope := m.Config.LeakyReluSlope
	convs1Scope := scope.In("convs1")
	convs2Scope := scope.In("convs2")
	padNonDilated := (kernelSize - 1) / 2

	for i, dil := range dilations {
		residual := x
		padDil := (kernelSize*dil - dil) / 2

		h := activation.LeakyReluWith(x, slope)
		h = vitsConv1d(convs1Scope.In("%d", i), h, channels, kernelSize, padDil, padDil, dil, 1, true)
		h = activation.LeakyReluWith(h, slope)
		h = vitsConv1d(convs2Scope.In("%d", i), h, channels, kernelSize, padNonDilated, padNonDilated, 1, 1, true)
		x = Add(h, residual)
	}
	return x
}

// vitsHifiGan implements the HiFi-GAN waveform decoder in ChannelsLast [B, T_mel, flowSize] -> [B, T_audio].
func (m *Model) vitsHifiGan(scope *model.Scope, spectrogram, speakerCond *Node) *Node {
	cfg := m.Config
	scope = scope.In("decoder")
	if g := spectrogram.Graph(); g.AnnotationsEnabled() {
		defer scope.PushProfileScope(g)()
	}

	x := vitsConv1d(scope.In("conv_pre"), spectrogram, cfg.UpsampleInitialChannel, 7, 3, 3, 1, 1, true)
	if speakerCond != nil && cfg.SpeakerEmbeddingSize > 0 {
		x = Add(x, vitsConv1dPointwise(scope.In("cond"), speakerCond, cfg.UpsampleInitialChannel, true))
	}

	numKernels := len(cfg.ResBlockKernelSizes)
	upScope := scope.In("upsampler")
	resScope := scope.In("resblocks")

	channels := cfg.UpsampleInitialChannel
	for i, rate := range cfg.UpsampleRates {
		kSize := cfg.UpsampleKernelSizes[i]
		pad := (kSize - rate) / 2
		channels /= 2

		x = activation.LeakyReluWith(x, cfg.LeakyReluSlope)
		x = vitsConvTranspose1d(upScope.In("%d", i), x, channels, kSize, rate, pad)

		var resSum *Node
		for j := range numKernels {
			rbIdx := i*numKernels + j
			rbOut := m.vitsHifiGanResidualBlock(
				resScope.In("%d", rbIdx),
				x,
				channels,
				cfg.ResBlockKernelSizes[j],
				cfg.ResBlockDilationSizes[j],
			)
			if resSum == nil {
				resSum = rbOut
			} else {
				resSum = Add(resSum, rbOut)
			}
		}
		x = DivScalar(resSum, float64(numKernels))
	}

	// NOTE: modeling_vits.py calls nn.functional.leaky_relu(hidden_states) without specifying
	// negative_slope, which uses PyTorch's default slope of 0.01 (NOT config.leaky_relu_slope).
	x = activation.LeakyReluWith(x, 0.01)
	x = vitsConv1d(scope.In("conv_post"), x, 1, 7, 3, 3, 1, 1, false)
	x = Tanh(x)
	return Squeeze(x, 2) // [B, T_audio]
}

// speakerEmbedding looks up [B] speakerIDs -> [B, 1, speakerEmbeddingSize] for multi-speaker models.
func (m *Model) speakerEmbedding(scope *model.Scope, speakerID *Node, dtype dtypes.DType) *Node {
	cfg := m.Config
	if speakerID == nil || cfg.NumSpeakers <= 1 || cfg.SpeakerEmbeddingSize <= 0 {
		return nil
	}
	g := speakerID.Graph()
	table := scope.In("embed_speaker").VariableWithShape("weight", shapes.Make(dtype, cfg.NumSpeakers, cfg.SpeakerEmbeddingSize)).NodeValue(g)
	emb := Gather(table, InsertAxes(speakerID, -1)) // [B, speakerEmbeddingSize]
	return InsertAxes(emb, 1)                       // [B, 1, speakerEmbeddingSize]
}

// BuildTextAndDurationGraph builds Stage 1 of the VITS computation graph:
//
//	TextEncoder + DurationPredictor.
//
// Inputs:
//   - inputIDs: Int32[B, T_text]
//   - attentionMask: Float32[B, T_text] (1.0 for valid tokens, 0.0 for padding)
//   - durationNoise: Float32[B, T_text, 2] (pre-scaled by noise_scale_duration; ignored if deterministic)
//   - speakerID: optional Int32[B] (pass nil for single-speaker models)
//
// Returns:
//   - priorMeans: Float32[B, T_text, flowSize]
//   - priorLogVars: Float32[B, T_text, flowSize]
//   - logDuration: Float32[B, T_text, 1]
func (m *Model) BuildTextAndDurationGraph(
	scope *model.Scope,
	inputIDs, attentionMask, durationNoise, speakerID *Node,
) (priorMeans, priorLogVars, logDuration *Node) {
	paddingMask := InsertAxes(attentionMask, 2) // [B, T_text, 1]
	speakerCond := m.speakerEmbedding(scope, speakerID, attentionMask.DType())

	lastHidden, priorMeans, priorLogVars := m.vitsTextEncoder(scope, inputIDs, paddingMask)
	logDuration = m.vitsDurationPredictor(scope, lastHidden, paddingMask, durationNoise, speakerCond)
	return priorMeans, priorLogVars, logDuration
}

// BuildFlowAndDecoderGraph builds Stage 2 of the VITS computation graph:
//
//	Prior Sampling + Inverse Flow + HiFi-GAN Waveform Decoder.
//
// Inputs:
//   - expandedPriorMeans: Float32[B, T_mel, flowSize] (duration-expanded prior means, masked to 0 on padding)
//   - expandedPriorLogVars: Float32[B, T_mel, flowSize] (duration-expanded prior log variances, masked to 0 on padding)
//   - outputMask: Float32[B, T_mel, 1] (1.0 for valid frames, 0.0 for padded tail frames)
//   - priorNoise: Float32[B, T_mel, flowSize] (pre-scaled by noise_scale)
//   - speakerID: optional Int32[B] (pass nil for single-speaker models)
//
// Returns:
//   - waveform: Float32[B, T_mel * HopLength()]
func (m *Model) BuildFlowAndDecoderGraph(
	scope *model.Scope,
	expandedPriorMeans, expandedPriorLogVars, outputMask, priorNoise, speakerID *Node,
) *Node {
	speakerCond := m.speakerEmbedding(scope, speakerID, expandedPriorMeans.DType())

	priorLatents := Add(expandedPriorMeans, Mul(priorNoise, Exp(expandedPriorLogVars)))
	latents := m.vitsFlowReverse(scope, priorLatents, outputMask, speakerCond)
	spectrogram := Mul(latents, outputMask)
	return m.vitsHifiGan(scope, spectrogram, speakerCond)
}
