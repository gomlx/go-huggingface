package transformer

import (
	"math"

	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/ml/layers"
	"github.com/gomlx/gomlx/ml/layers/activation"
	"github.com/gomlx/gomlx/ml/layers/attention/pos"
	"github.com/gomlx/gomlx/ml/model"
	mltransformer "github.com/gomlx/gomlx/ml/zoo/transformer"
	"github.com/gomlx/gomlx/support/exceptions"
)

// WithCausalMask sets whether to use a causal mask in the attention layers.
//
// By default, [LoadModel] automatically detects whether to use a causal mask based on
// the model configuration: causal decoders (e.g. Gemma, LLaMA, GPT) default to true,
// while bidirectional encoders (e.g. BERT) default to false.
//
// WithCausalMask can be called after loading to override the automatically detected setting.
func (m *Model) WithCausalMask(useCausalMask bool) *Model {
	m.useCausalMask = useCausalMask
	return m
}

// ForwardGraph takes the input tokens and creates the GoMLX graph for the model.
// It returns the final sentence embeddings if appropriate, otherwise just final hidden states.
//
//   - tokens: shaped [batchSize, seqLen] with the tokens, including padding.
//   - mask: shaped [batchSize, seqLen] with the mask, where 1 means valid token and 0 means padding. It can be nil,
//     in which case no mask is used and it's assumed all elements of the sentence are used.
//
// If the model was trained as an embedding model (e.g. sentence-transformers), it will return the sentence embeddings,
// usually as [batchSize, embedSize].
// Otherwise, it will return the final hidden states of all layers, usually as [batchSize, seqLen, hiddenSize].
func (m *Model) ForwardGraph(scope *model.Scope, tokens, seqLen *graph.Node) *graph.Node {
	if len(m.Modules) > 0 || m.PoolingConfig != nil {
		return m.SentenceEmbeddingGraph(scope, tokens, seqLen)
	}

	// Default to just getting the final hidden state of all layers
	lastLayer, _ := m.AllLayers(scope, tokens, seqLen)
	return lastLayer
}

// CreateGoMLXModel initializes the base GoMLX ml_transformer.Model configuration using the loaded fields.
//
// Usually, you won't call this directly, instead you would use the Model.SentenceEmbedding or Model.AllLayers.
// But you can use it for something custom.
//
// It takes the context ctx with the loaded variables.
func (m *Model) CreateGoMLXModel(scope *model.Scope) *mltransformer.Model {
	if m.isGGUF && m.parsedGGUF == nil {
		_ = m.ensureGGUFHeader()
	}
	headDim := m.Config.HeadDim
	if headDim == 0 && m.Config.NumAttentionHeads > 0 {
		headDim = m.Config.HiddenSize / m.Config.NumAttentionHeads
	}
	ropeTheta := m.Config.RoPETheta
	if ropeTheta == 0 {
		ropeTheta = 10000.0
	}

		isBert := m.isBertModel()

	tm := mltransformer.New(scope).
		WithVocabSize(m.Config.VocabSize).
		WithEmbedDim(m.Config.HiddenSize).
		WithNumLayers(m.Config.NumHiddenLayers).
		WithNumHeads(m.Config.NumAttentionHeads).
		WithHeadDim(headDim).
		WithFFNDim(m.Config.IntermediateSize).
		WithMaxPosEmbed(m.Config.MaxPositionEmbeddings).
		WithTransposedWeights(true).
		WithTieWordEmbeddings(!isBert && m.isTieWordEmbeddings()).
		WithCausalMask(m.useCausalMask)

	if isBert {
		tm.WithArchitecture(mltransformer.ArchitectureStandard).
			WithNormalization(layers.NormalizationLayerNorm).
			WithBias(true)

		if m.Config.LayerNormEps > 0 {
			tm.WithNormEpsilon(m.Config.LayerNormEps)
		} else if m.Config.RMSNormEps > 0 {
			tm.WithNormEpsilon(m.Config.RMSNormEps)
		}

		activationName := m.Config.HiddenActivation
		if activationName == "" {
			activationName = m.Config.HiddenAct
		}
		tm.WithActivation(activation.FromName(activationName))

		tm.WithPositionalEncoder(pos.NewLearned(scope, m.Config.MaxPositionEmbeddings, m.Config.HiddenSize))
		tm.WithEmbedNormalization(layers.NormalizationLayerNorm)

		if typeVocabSize, ok := m.Config.Extra["type_vocab_size"].(float64); ok && typeVocabSize > 0 {
			tm.WithTokenTypeEmbedding(int(typeVocabSize))
		}

	} else {
		var arch mltransformer.Architecture
		switch m.Config.ModelType {
		case "gemma4", "gemma4_text":
			arch = mltransformer.ArchitectureGemma4
		case "gemma2", "gemma":
			arch = mltransformer.ArchitectureGemma
		case "qwen3_5", "qwen3_5_text", "qwen35":
			arch = mltransformer.ArchitectureQwen35
		case "muse_glimmer", "muse_glimmer_text", "muse-glimmer":
			arch = mltransformer.ArchitectureMuseGlimmer
		case "dory2":
			arch = mltransformer.ArchitectureDory2
		default:
			arch = mltransformer.ArchitectureGemma3
		}
		activationName := m.Config.HiddenActivation
		if activationName == "" {
			activationName = m.Config.HiddenAct
		}
		tm.WithArchitecture(arch).
			WithNormalization(layers.NormalizationRMSNorm).
			WithNormEpsilon(m.Config.RMSNormEps).
			WithActivation(activation.FromName(activationName)).
			WithNumKVHeads(m.Config.NumKeyValueHeads).
			WithBias(false).
			WithFinalNormalization(layers.NormalizationRMSNorm)

		attnLogitCap := m.Config.AttentionLogitCap
		if attnLogitCap == 0 {
			attnLogitCap = m.Config.AttnLogitSoftcapping
		}
		if m.Config.ModelType == "gemma4" || m.Config.ModelType == "gemma4_text" {
			tm.WithRMSNormOffset(0.0)
			tm.WithQueryKeyScale(1.0)
		}
		if arch == mltransformer.ArchitectureDory2 {
			// Dory2.0 full-attention layers use NoPE (no positional embeddings).
			tm.WithPositionalEncoder(nil)
		} else if arch == mltransformer.ArchitectureMuseGlimmer {
			// Muse Glimmer uses scaleless RMSNorm on token embeddings (no sqrt(hidden_size) scaling),
			// distinct post_norm_eps (default 1e-8) on post-attention/post-FFN sandwich norms,
			// final RMSNorm without +1 offset, and final logit scaling before tanh softcapping.
			postNormEps := m.Config.PostNormEps
			if postNormEps == 0 {
				postNormEps = 1e-8
			}
			tm.WithScalingOfTokenEmbeddings(false).
				WithEmbedNormalization(layers.NormalizationRMSNorm).
				WithEmbedNormScaleless(true).
				WithPostNormEpsilon(postNormEps).
				WithFinalNormOffset(0.0).
				WithFinalLogitScale(m.Config.OutputMultiplier)
			if m.isGGUF {
				// llama.cpp GGUF conversion bakes +1 into sandwich norm weights and synthesizes
				// attn_q_norm = qk_scale_factor (3.87) and attn_k_norm = 1.0.
				tm.WithRMSNormOffset(0.0).
					WithQKNormScaleless(false)
			} else {
				tm.WithRMSNormOffset(1.0).
					WithQKNormScaleless(true)
				if m.Config.QKScaleFactor > 0 && headDim > 0 {
					tm.WithQueryKeyScale(m.Config.QKScaleFactor / math.Sqrt(float64(headDim)))
				}
			}
		}
		if arch == mltransformer.ArchitectureQwen35 {
			if m.isGGUF {
				// llama.cpp GGUF conversion bakes the +1.0 zero-centered RMSNorm offset directly into
				// the norm weights and permutes Gated DeltaNet V-heads into tiled [repeat, numKHeads] order.
				tm.WithRMSNormOffset(0.0).
					WithLinearTiledKVHeads(true)
			} else {
				tm.WithRMSNormOffset(1.0)
			}
			// Qwen3_5Attention always fuses an output gate into q_proj.
			tm.WithAttnOutputGate(true)
			convKernelDim := m.Config.LinearConvKernelDim
			if convKernelDim == 0 {
				convKernelDim = 4
			}
			keyHeadDim := m.Config.LinearKeyHeadDim
			if keyHeadDim == 0 {
				keyHeadDim = 128
			}
			valueHeadDim := m.Config.LinearValueHeadDim
			if valueHeadDim == 0 {
				valueHeadDim = 128
			}
			numKeyHeads := m.Config.LinearNumKeyHeads
			if numKeyHeads == 0 {
				numKeyHeads = 16
			}
			numValueHeads := m.Config.LinearNumValueHeads
			if numValueHeads == 0 {
				numValueHeads = 32
			}
			stateDType := dtypes.Float32
			if m.Config.MambaSSMDType == "bfloat16" {
				stateDType = dtypes.BFloat16
			} else if m.Config.MambaSSMDType == "float16" {
				stateDType = dtypes.Float16
			}
			tm.WithLinearConvKernelDim(convKernelDim).
				WithLinearKeyHeadDim(keyHeadDim).
				WithLinearValueHeadDim(valueHeadDim).
				WithLinearNumKeyHeads(numKeyHeads).
				WithLinearNumValueHeads(numValueHeads).
				WithLinearStateDType(stateDType)
		}
		if arch == mltransformer.ArchitectureDory2 {
			// Dory2.0 uses standard one-centered RMSNorm (offset=0), NoPE attention,
			// Gated Delta Product (GDP) linear attention with interleaved Q/K head groups,
			// and elastic latent recurrence over its shared recurrent block.
			tm.WithRMSNormOffset(0.0).
				WithLinearTiledKVHeads(false)
			convKernelDim := m.Config.LinearConvKernelDim
			if convKernelDim == 0 {
				convKernelDim = 4
			}
			keyHeadDim := m.Config.LinearKeyHeadDim
			if keyHeadDim == 0 {
				keyHeadDim = 64
			}
			valueHeadDim := m.Config.LinearValueHeadDim
			if valueHeadDim == 0 {
				valueHeadDim = 32
			}
			numKeyHeads := m.Config.LinearNumKeyHeads
			if numKeyHeads == 0 {
				numKeyHeads = 8
			}
			numValueHeads := m.Config.LinearNumValueHeads
			if numValueHeads == 0 {
				numValueHeads = 96
			}
			numHouseholder := m.Config.LinearNumHouseholder
			if numHouseholder == 0 {
				numHouseholder = 3
			}
			stateDType := dtypes.Float32
			if m.Config.MambaSSMDType == "bfloat16" {
				stateDType = dtypes.BFloat16
			} else if m.Config.MambaSSMDType == "float16" {
				stateDType = dtypes.Float16
			}
			loopInputMixing := true
			if m.Config.LoopInputMixing != nil {
				loopInputMixing = *m.Config.LoopInputMixing
			}
			tm.WithLinearConvKernelDim(convKernelDim).
				WithLinearKeyHeadDim(keyHeadDim).
				WithLinearValueHeadDim(valueHeadDim).
				WithLinearNumKeyHeads(numKeyHeads).
				WithLinearNumValueHeads(numValueHeads).
				WithLinearNumHouseholder(numHouseholder).
				WithLinearStateDType(stateDType).
				WithNumInputLayers(m.Config.NumInputLayers).
				WithNumRecurrentLayers(m.Config.NumRecurrentLayers).
				WithNumOutputLayers(m.Config.NumOutputLayers).
				WithNumRecurrentLoops(m.NumRecurrentLoops()).
				WithRecurrentKVCacheMode(m.RecurrentKVCacheMode()).
				WithLoopConditioningHiddenSize(m.Config.LoopConditioningHiddenSize).
				WithLoopConditioningMaxLoops(m.Config.LoopConditioningMaxLoops).
				WithLoopAdapterRank(m.Config.LoopAdapterRank).
				WithLoopInputMixing(loopInputMixing)
		}
		if m.Config.QueryPreAttnScalar > 0 {
			tm.WithQueryKeyScale(1.0 / math.Sqrt(m.Config.QueryPreAttnScalar))
		}

		tm.WithSlidingWindow(m.Config.SlidingWindow).
			WithNumKVSharedLayers(m.Config.NumKVSharedLayers).
			WithUseDoubleWideMLP(m.Config.UseDoubleWideMLP).
			WithScoreSoftCap(attnLogitCap).
			WithFinalLogitSoftCap(m.Config.FinalLogitSoftcapping)
		if len(m.Config.LayerTypes) > 0 {
			layerTypes := make([]mltransformer.LayerType, m.Config.NumHiddenLayers)
			for i, lt := range m.Config.LayerTypes {
				switch lt {
				case "sliding_attention":
					layerTypes[i] = mltransformer.LocalLayer
				case "linear_attention":
					layerTypes[i] = mltransformer.LinearLayer
				case "mlp":
					layerTypes[i] = mltransformer.MLPLayer
				default:
					layerTypes[i] = mltransformer.GlobalLayer
				}
			}
			tm.WithLayerTypes(layerTypes)
		} else if arch == mltransformer.ArchitectureQwen35 && m.Config.NumHiddenLayers > 0 {
			interval := m.Config.FullAttentionInterval
			if interval <= 0 {
				interval = 4
			}
			layerTypes := make([]mltransformer.LayerType, m.Config.NumHiddenLayers)
			for i := range layerTypes {
				if (i+1)%interval == 0 {
					layerTypes[i] = mltransformer.GlobalLayer
				} else {
					layerTypes[i] = mltransformer.LinearLayer
				}
			}
			tm.WithLayerTypes(layerTypes)
		} else if m.Config.ModelType == "gemma2" && m.Config.SlidingWindow > 0 && m.Config.NumHiddenLayers > 0 {
			// Hugging Face Gemma2Config alternates sliding_attention (even layers) and full_attention (odd layers).
			layerTypes := make([]mltransformer.LayerType, m.Config.NumHiddenLayers)
			for i := range layerTypes {
				if i%2 == 0 {
					layerTypes[i] = mltransformer.LocalLayer
				} else {
					layerTypes[i] = mltransformer.GlobalLayer
				}
			}
			tm.WithLayerTypes(layerTypes)
		}

		if arch == mltransformer.ArchitectureDory2 {
			// Dory2.0 full-attention layers use NoPE (no positional embeddings).
			tm.WithPositionalEncoder(nil)
		} else if arch == mltransformer.ArchitectureMuseGlimmer {
			// Muse Glimmer uses iRoPE: sliding_attention layers apply RoPE (interleaved in GGUF,
			// NEOX split-half in HuggingFace safetensors), while full_attention layers use NoPE
			// (no positional encoding). Leave default posEncoder nil and assign per-layer RoPE
			// only to layers with non-zero theta.
			swaTheta := m.Config.RoPELocalBaseFreq
			if swaTheta == 0 {
				swaTheta = ropeTheta
			}
			ropeCache := make(map[float64]*pos.RoPE)
			getMuseRoPE := func(theta float64) *pos.RoPE {
				if r, ok := ropeCache[theta]; ok {
					return r
				}
				r := pos.NewRoPE(theta)
				if m.isGGUF {
					r.WithInterleaved(true)
				}
				ropeCache[theta] = r
				return r
			}
			tm.WithPositionalEncoder(nil)
			for i := range m.Config.NumHiddenLayers {
				var theta float64
				if i < len(m.Config.LayerRoPETheta) {
					theta = m.Config.LayerRoPETheta[i]
				} else if i < len(m.Config.LayerTypes) && m.Config.LayerTypes[i] == "sliding_attention" {
					theta = swaTheta
				}
				if theta > 0 {
					tm.WithLayerPositionalEncoder(i, getMuseRoPE(theta))
				}
			}
		} else if len(m.Config.RoPEParameters) > 0 {
			var fullRope, slidingRope *pos.RoPE
			if fp, ok := m.Config.RoPEParameters["full_attention"]; ok && fp.RopeTheta > 0 {
				fDim := m.Config.GlobalHeadDim
				if fDim == 0 {
					fDim = headDim
				}
				if fp.PartialRotaryFactor > 0 && fp.PartialRotaryFactor < 1.0 {
					if fp.RopeType == "proportional" {
						fullRope = pos.NewRoPE(fp.RopeTheta).WithPartialRotaryFactor(fp.PartialRotaryFactor)
					} else {
						rotatedDims := int(fp.PartialRotaryFactor * float64(fDim))
						fullRope = pos.NewRoPEWithDimRange(fp.RopeTheta, 0, rotatedDims).WithFrequencyDivisor(fDim)
					}
				} else {
					fullRope = pos.NewRoPE(fp.RopeTheta)
				}
			} else if dp, ok := m.Config.RoPEParameters["default"]; ok {
				theta := dp.RopeTheta
				if theta == 0 {
					theta = ropeTheta
				}
				partialFactor := dp.PartialRotaryFactor
				if partialFactor == 0 && arch == mltransformer.ArchitectureQwen35 {
					partialFactor = 0.25
				}
				if partialFactor > 0 && partialFactor < 1.0 {
					if dp.RopeType == "proportional" {
						fullRope = pos.NewRoPE(theta).WithPartialRotaryFactor(partialFactor)
					} else {
						rotatedDims := int(partialFactor * float64(headDim))
						// Standard partial RoPE (e.g. Qwen3.5) computes inv_freq over rotatedDims (FrequencyDivisor=0).
						fullRope = pos.NewRoPEWithDimRange(theta, 0, rotatedDims)
					}
				} else {
					fullRope = pos.NewRoPE(theta)
				}
			}
			if sp, ok := m.Config.RoPEParameters["sliding_attention"]; ok && sp.RopeTheta > 0 {
				if sp.PartialRotaryFactor > 0 && sp.PartialRotaryFactor < 1.0 {
					if sp.RopeType == "proportional" {
						slidingRope = pos.NewRoPE(sp.RopeTheta).WithPartialRotaryFactor(sp.PartialRotaryFactor)
					} else {
						rotatedDims := int(sp.PartialRotaryFactor * float64(headDim))
						slidingRope = pos.NewRoPEWithDimRange(sp.RopeTheta, 0, rotatedDims).WithFrequencyDivisor(headDim)
					}
				} else {
					slidingRope = pos.NewRoPE(sp.RopeTheta)
				}
			}

			if fullRope == nil {
				fullRope = pos.NewRoPE(ropeTheta)
			}
			tm.WithPositionalEncoder(fullRope)

			for i, lt := range m.Config.LayerTypes {
				if lt == "sliding_attention" && slidingRope != nil {
					tm.WithLayerPositionalEncoder(i, slidingRope)
				} else if lt == "full_attention" && fullRope != nil {
					tm.WithLayerPositionalEncoder(i, fullRope)
				}
			}
		} else {
			defaultRope := pos.NewRoPE(ropeTheta)
			if m.Config.RoPEScaling.Type == "linear" {
				defaultRope.WithLinearScaling(m.Config.RoPEScaling.Factor)
			}
			tm.WithPositionalEncoder(defaultRope)

			if m.Config.RoPELocalBaseFreq > 0 {
				slidingRope := pos.NewRoPE(m.Config.RoPELocalBaseFreq)
				for i, lt := range m.Config.LayerTypes {
					if lt == "sliding_attention" {
						tm.WithLayerPositionalEncoder(i, slidingRope)
					}
				}
			}
		}

		if m.Config.HiddenSizePerLayerInput > 0 {
			tm.WithVocabSizePerLayerInput(m.Config.VocabSizePerLayerInput).
				WithHiddenSizePerLayerInput(m.Config.HiddenSizePerLayerInput).
				WithPerLayerInputScale(1.0 / math.Sqrt(2.0)).
				WithPerLayerModelProjectionScale(1.0 / math.Sqrt(float64(m.Config.HiddenSize)))
		}
	}

	if m.approximateGelu != nil {
		tm.WithApproximateGelu(*m.approximateGelu)
	}

	if m.forceFloat32 {
		tm.WithDType(dtypes.Float32)
	} else if m.isGGUF {
		modelDType, normDType := m.ggufDTypes()
		tm.WithDType(modelDType)
		if normDType != dtypes.InvalidDType && normDType != modelDType {
			tm.WithNormDType(normDType)
		}
	} else if m.dtypeOverride != dtypes.InvalidDType && m.dtypeOverride.IsFloat() {
		tm.WithDType(m.dtypeOverride)
	} else {
		torchDtype := m.Config.TorchDtype
		if torchDtype == "" {
			torchDtype = m.Config.DType
		}
		switch torchDtype {
		case "bfloat16":
			tm.WithDType(dtypes.BFloat16)
		case "float16":
			tm.WithDType(dtypes.Float16)
		default:
			tm.WithDType(dtypes.Float32)
		}
	}

	if m.KVCache != nil {
		tm.KVCache = m.KVCache
	}
	if m.kvCacheDType != dtypes.InvalidDType {
		tm.WithKVCacheDType(m.kvCacheDType)
	}
	if m.Config.SlidingWindow > 0 && int(mltransformer.LocalLayer) < len(tm.KVCache.MaxSeqLenPerLayerType) {
		localCap := m.Config.SlidingWindow + m.draftBlockSize
		if tm.KVCache.MaxSeqLenPerLayerType[int(mltransformer.LocalLayer)] > localCap {
			tm.KVCache.MaxSeqLenPerLayerType[int(mltransformer.LocalLayer)] = localCap
		} else if m.draftBlockSize > 0 && tm.KVCache.MaxSeqLenPerLayerType[int(mltransformer.LocalLayer)] < localCap {
			tm.KVCache.MaxSeqLenPerLayerType[int(mltransformer.LocalLayer)] = localCap
		}
		if int(mltransformer.LocalLayer) < len(tm.KVCache.MinSeqLenPerLayerType) &&
			tm.KVCache.MinSeqLenPerLayerType[int(mltransformer.LocalLayer)] > localCap {
			tm.KVCache.MinSeqLenPerLayerType[int(mltransformer.LocalLayer)] = localCap
		}
	}

	if m.Config.GlobalHeadDim > 0 {
		tm.WithGlobalHeadDim(m.Config.GlobalHeadDim)
		tm.KVCache.WithGlobalHeadDim(m.Config.GlobalHeadDim)
	}

	return tm
}

// AllLayers takes the input tokens and creates the GoMLX forward graph for the transformer model,
// returning the last layer and all the intermediate layers.
//
// Inputs:
//
//   - tokens: shaped [batchSize, seqLen] with the tokens, including padding.
//   - seqLen: shaped [batchSize] or scalar, with the number of non-padding tokens. It can be nil.
//
// It returns:
//
//   - lastLayer: the final hidden state of the last layer, shaped [batchSize, seqLen,hiddenSize].
//   - allLayers: the input to the first layer and the output of each layer.
//     It follows the HuggingFace convention, where the allLayers[0] is the input to the first attention layer,
//     and the following nodes in allLayers are the outputs of all NumHiddenLayers attention layers.
func (m *Model) AllLayers(scope *model.Scope, tokens, seqLen *graph.Node) (lastLayer *graph.Node, allLayers []*graph.Node) {
	// Sanity checking.
	if tokens.Rank() == 1 {
		// Add batch dimension if not present.
		tokens = graph.ExpandAxes(tokens, 0)
	} else if tokens.Rank() != 2 {
		exceptions.Panicf("tokens must be shaped [batchSize, seqLen] or [seqLen], got %v", tokens.Shape())
	}
	if seqLen != nil {
		if seqLen.Rank() == 1 {
			// Okay, seqLen is shaped [batchSize] or [1] (or just 1D).
		} else if seqLen.Rank() == 0 {
			// Scalar is also fine, though typically it is [batchSize].
			seqLen = graph.ExpandAxes(seqLen, 0)
		} else {
			exceptions.Panicf("seqLen must be shaped [batchSize] or scalar, got %v", seqLen.Shape())
		}
	}

	// Create GoMLXModel and build the graph for all the layers.
	tm := m.CreateGoMLXModel(scope)
	lastLayer, allLayers, _ = tm.AllLayers(tokens, mltransformer.CallOptions{SeqLen: seqLen})
	return lastLayer, allLayers
}

// Forward performs the forward pass of the model.
// It returns the logits of the vocabulary projection (typically shaped [batchSize, seqLen, vocabSize])
// and the updated KV Cache.
func (m *Model) Forward(
	scope *model.Scope,
	tokenIds *graph.Node,
	positionIds *graph.Node,
	seqLen *graph.Node,
	attentionMask *graph.Node,
	cache mltransformer.KVCacheNodes,
) (logits *graph.Node, updatedCache mltransformer.KVCacheNodes) {
	tm := m.CreateGoMLXModel(scope)
	opts := mltransformer.CallOptions{
		PositionIds:         positionIds,
		Cache:               cache,
		SeqLen:              seqLen,
		AttentionMask:       attentionMask,
		OnlyLastTokenLogits: m.onlyLastTokenLogits,
	}
	logits, updatedCache = tm.Forward(tokenIds, opts)
	return logits, updatedCache
}

// ForwardWithHiddenStates performs the forward pass of the model while also capturing and
// concatenating the pre-FinalNormalization hidden states of the 0-based transformer layers
// listed in captureLayers (used by hidden-state-conditioned speculative drafters such as DFlash2).
//
// onlyLastTokenLogits overrides Model.OnlyLastTokenLogits for this call so prefill can project
// only the final token through lm_head while multi-token draft verification projects all block
// positions.
func (m *Model) ForwardWithHiddenStates(
	scope *model.Scope,
	tokenIds *graph.Node,
	positionIds *graph.Node,
	seqLen *graph.Node,
	attentionMask *graph.Node,
	cache mltransformer.KVCacheNodes,
	captureLayers []int,
	onlyLastTokenLogits bool,
) (logits *graph.Node, capturedHidden *graph.Node, updatedCache mltransformer.KVCacheNodes) {
	return m.ForwardSpeculative(scope, tokenIds, positionIds, seqLen, attentionMask, cache, nil, captureLayers, onlyLastTokenLogits)
}

// ForwardSpeculative performs a speculative decoding forward pass with optional linear-state
// rollback via commitIdx (scalar Int32 in [0, blockSize-1], selecting the active starting slot
// in history-buffered linear attention layers such as Dory2.0's Gated Delta Product) and optional
// intermediate hidden-state capture for DFlash / DFlash2 drafters.
func (m *Model) ForwardSpeculative(
	scope *model.Scope,
	tokenIds *graph.Node,
	positionIds *graph.Node,
	seqLen *graph.Node,
	attentionMask *graph.Node,
	cache mltransformer.KVCacheNodes,
	commitIdx *graph.Node,
	captureLayers []int,
	onlyLastTokenLogits bool,
) (logits *graph.Node, capturedHidden *graph.Node, updatedCache mltransformer.KVCacheNodes) {
	tm := m.CreateGoMLXModel(scope)
	opts := mltransformer.CallOptions{
		PositionIds:          positionIds,
		Cache:                cache,
		SeqLen:               seqLen,
		AttentionMask:        attentionMask,
		OnlyLastTokenLogits:  onlyLastTokenLogits,
		CaptureHiddenLayers:  captureLayers,
		LinearStateCommitIdx: commitIdx,
	}
	return tm.ForwardWithHiddenStates(tokenIds, opts)
}

// CanLoopDraft reports whether this model supports self-speculative loop drafting ("loop_draft"),
// which runs the same model weights at a smaller loop count on a separate lightweight cache set
// (e.g. NVIDIA Dory2.0 configured with NumRecurrentLoops() > 1).
func (m *Model) CanLoopDraft() bool {
	return m.Config.ModelType == "dory2" && m.NumRecurrentLoops() > 1
}

// NewLoopDrafter creates a self-speculative [mltransformer.LoopDrafter] sharing 100% of weights
// from store (zero weight duplication) and drafting at draftLoops (default 1) with blockSize
// (default 4, i.e., 1 anchor + 3 speculated tokens).
func (m *Model) NewLoopDrafter(store *model.Store, draftLoops, blockSize int) *mltransformer.LoopDrafter {
	tm := m.CreateGoMLXModel(store.RootScope())
	tm.PopulateKVCacheConfigs()
	return mltransformer.NewLoopDrafter(tm, draftLoops, blockSize)
}
