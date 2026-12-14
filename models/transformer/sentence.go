package transformer

import (
	"fmt"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/ml/model"
	"github.com/gomlx/gomlx/support/exceptions"
)

// SentenceEmbeddingGraph builds the equivalent of the sentence_transformers pipeline.
// It uses AllLayers for the base model, and then applies pooling and normalization
// layers sequentially according to the modules.json configuration.
//
//   - tokens: shaped [batchSize, seqLen] with the tokens, including padding.
//   - seqLen: shaped [batchSize] or scalar, with the number of non-padding tokens. It can be nil.
//
// It returns the final pooled embedding (usually [batchSize, embedSize]) for the sentence.
func (m *Model) SentenceEmbeddingGraph(scope *model.Scope, tokens, seqLen *graph.Node) *graph.Node {
	if m.isGGUF && m.parsedGGUF == nil {
		_ = m.ensureGGUFHeader()
	}
	var x *graph.Node
	// Add a batch axis if not present.
	if tokens.Rank() == 1 {
		tokens = graph.ExpandAxes(tokens, 0) // [seqLen] -> [1, seqLen]
		if seqLen != nil {
			seqLen = graph.ExpandAxes(seqLen, 0)
		}
	}
	if tokens.Rank() != 2 {
		exceptions.Panicf("tokens must be [batchSize, seqLen], got %v", tokens.Shape())
	}

	for _, mod := range m.Modules {
		switch mod.Type {
		case "sentence_transformers.models.Transformer":
			// The base transformer output is the list of layer outputs.
			// The last item is the final hidden state.
			lastLayer, _ := m.AllLayers(scope, tokens, seqLen)
			x = lastLayer

		case "sentence_transformers.models.Pooling":
			if x == nil {
				exceptions.Panicf("pooling module found before transformer module")
			}
			if g := x.Graph(); g.AnnotationsEnabled() {
				pop := g.PushAnnotationScope("sentence_transformer/pooling")
				x = m.ApplySentencePooling(x, seqLen)
				pop()
			} else {
				x = m.ApplySentencePooling(x, seqLen)
			}

		case "sentence_transformers.models.Normalize":
			if x == nil {
				exceptions.Panicf("normalize module found before transformer module")
			}
			if g := x.Graph(); g.AnnotationsEnabled() {
				pop := g.PushAnnotationScope("sentence_transformer/normalize")
				x = normalizeEmbeddings(x)
				pop()
			} else {
				x = normalizeEmbeddings(x)
			}

		default:
			fmt.Printf("Warning: unknown module type %q in sentence transformer pipeline. Ignoring.\n", mod.Type)
		}
	}

	if x == nil {
		// Fallback if modules.json is not present or didn't contain sentence_transformers layers:
		// match Python sentence-transformers default behavior (last-token pooling for causal
		// decoder models, mean pooling for bidirectional encoder models).
		lastLayer, _ := m.AllLayers(scope, tokens, seqLen)
		x = m.ApplySentencePooling(lastLayer, seqLen)
	}

	return x
}

// SentenceEmbeddingFromLastHiddenState applies the post-Transformer sentence_transformers
// pipeline modules (such as Pooling and Normalize) to the final hidden state [batchSize, seqLen, hiddenSize].
//
//   - lastHiddenState: shaped [batchSize, seqLen, hiddenSize].
//   - seqLen: shaped [batchSize] or scalar, with the number of non-padding tokens. It can be nil.
//
// It returns the final pooled embedding (usually [batchSize, embedSize]) for the sentence.
func (m *Model) SentenceEmbeddingFromLastHiddenState(lastHiddenState, seqLen *graph.Node) *graph.Node {
	x := lastHiddenState
	appliedModules := false
	for _, mod := range m.Modules {
		switch mod.Type {
		case "sentence_transformers.models.Transformer":
			appliedModules = true
		case "sentence_transformers.models.Pooling":
			x = m.ApplySentencePooling(x, seqLen)
			appliedModules = true
		case "sentence_transformers.models.Normalize":
			x = normalizeEmbeddings(x)
			appliedModules = true
		default:
			fmt.Printf("Warning: unknown module type %q in sentence transformer pipeline. Ignoring.\n", mod.Type)
		}
	}

	if !appliedModules {
		x = m.ApplySentencePooling(x, seqLen)
	}
	return x
}

func normalizeEmbeddings(x *graph.Node) *graph.Node {
	// Apply L2 normalization: x = x / max(norm(x), eps).
	// Promote half-precision inputs to Float32 so squaring/summing avoids Float16 overflow
	// and eps (1e-12) does not underflow to zero.
	origDType := x.DType()
	if origDType == dtypes.Float16 || origDType == dtypes.BFloat16 {
		x = graph.ConvertDType(x, dtypes.Float32)
	}
	// Compute norm along the final dimension (hidden_size)
	norm := graph.Sqrt(graph.ReduceSum(graph.Square(x), -1))
	eps := graph.Scalar(x.Graph(), norm.DType(), 1e-12)
	norm = graph.Max(norm, eps)

	// Expand norm back to [batch, 1] for broadcasting against [batch, hidden_size]
	norm = graph.ExpandAxes(norm, -1)
	res := graph.Div(x, norm)
	if res.DType() != origDType {
		res = graph.ConvertDType(res, origDType)
	}
	return res
}

// SingleSentenceEmbeddingExec returns a model.Exec that can be used to compute sentence embeddings.
// No padding, not bucketing, the exec takes as input a single sentence [seqLen] and returns the embedding [embedDim].
func (m *Model) SingleSentenceEmbeddingExec(backend compute.Backend, scope *model.Scope) (*model.Exec, error) {
	return model.NewExec(backend, scope.Store(), func(scope *model.Scope, tokens *graph.Node) *graph.Node {
		output := graph.ConvertDType(m.SentenceEmbeddingGraph(scope, tokens, nil), dtypes.Float32)
		if output.Rank() == 2 && output.Shape().Dimensions[0] == 1 {
			// Remove the batch dimension, since we are expecting a single sentence.
			return graph.Squeeze(output, 0)
		}
		return output
	})
}

// effectivePoolingConfig returns m.PoolingConfig if configured, or synthesizes a default
// PoolingConfig matching Python sentence-transformers (last-token pooling for causal models,
// mean pooling otherwise).
func (m *Model) effectivePoolingConfig() *PoolingConfig {
	if m.PoolingConfig != nil {
		return m.PoolingConfig
	}
	if m.UseCausalMask() {
		return &PoolingConfig{
			PoolingModeLastToken: true,
		}
	}
	return &PoolingConfig{
		PoolingModeMeanTokens: true,
	}
}

// ApplySentencePooling applies the configured pooling function to the hidden states.
// If no PoolingConfig was loaded on the model, it defaults to last-token pooling when
// m.UseCausalMask() is true, and mean-token pooling otherwise (matching Python sentence-transformers).
//
// - hiddenStates: [batchSize, seqLen, hiddenSize]
// - seqLen: nil or [batchSize] of type Int32.
//
// Returns [batchSize, hiddenSize]
func (m *Model) ApplySentencePooling(hiddenStates, seqLen *graph.Node) *graph.Node {
	cfg := m.effectivePoolingConfig()
	g := hiddenStates.Graph()

	switch {
	case cfg.PoolingModeLastToken:
		// In Hugging Face, sentence transformers typically use the "attention mask" (the 1D mask, here called simply
		// mask) to find the last valid token.

		var lastTokenIdx *graph.Node
		if seqLen == nil {
			// If no seqLen is provided, assume all tokens are valid and take the last one.
			maxSeqLenNode := graph.DimensionSize(hiddenStates, 1)
			lastTokenIdx = graph.Sub(maxSeqLenNode, graph.Scalar(g, maxSeqLenNode.DType(), 1))
			lastTokenIdx = graph.Max(lastTokenIdx, graph.ScalarZero(g, lastTokenIdx.DType()))
			lastTokenIdx = graph.ExpandAxes(lastTokenIdx, 0, 1) // [1, 1]
			lastTokenIdx = graph.DynamicBroadcastInDim(lastTokenIdx, []int{0, 1}, graph.DimensionSpecFor(hiddenStates, 0), graph.StaticDim(1))
		} else {
			// seqLen is [batchSize]. Last token index is max(seqLen - 1, 0) so batch-padded empty rows (seqLen == 0) stay in bounds.
			lastTokenIdx = graph.Sub(seqLen, graph.Scalar(g, seqLen.DType(), 1))
			lastTokenIdx = graph.Max(lastTokenIdx, graph.ScalarZero(g, lastTokenIdx.DType()))
			lastTokenIdx = graph.ExpandAxes(lastTokenIdx, 1) // [batchSize, 1]
		}
		// Gather the last token embeddings of each example.
		// Add the batch index to each lastTokenIdx:
		batchIndices := graph.DynamicIota(g, lastTokenIdx.DType(), 0, graph.DimensionSpecFor(lastTokenIdx, 0), graph.StaticDim(1))
		lastTokenIdx = graph.Concatenate([]*graph.Node{batchIndices, lastTokenIdx}, -1)                        // [batchSize, 2]
		lastTokenEmbeddings := graph.GatherSlices(hiddenStates, []int{0, 1}, lastTokenIdx, []int{1, 1}, false) // [batchSize, 1, 1, hiddenDim]
		lastTokenEmbeddings = graph.Squeeze(lastTokenEmbeddings, 1, 2)                                         // [batchSize, hiddenDim]
		return lastTokenEmbeddings

	case cfg.PoolingModeMeanTokens:
		// Promote half-precision hidden states to Float32 for accumulation accuracy and to
		// prevent Float16 sum overflow on longer sequences, then cast back to origDType.
		origDType := hiddenStates.DType()
		work := hiddenStates
		if origDType == dtypes.Float16 || origDType == dtypes.BFloat16 {
			work = graph.ConvertDType(work, dtypes.Float32)
		}
		var pooled *graph.Node
		if seqLen == nil {
			pooled = graph.ReduceMean(work, 1) // [batch, hidden]
		} else {
			// Create a boolean mask from seqLen.
			indices := graph.DynamicIota(g, seqLen.DType(), 1, graph.DimensionSpecFor(work, 0), graph.DimensionSpecFor(work, 1))
			mask := graph.LessThan(indices, graph.ExpandAxes(seqLen, 1))
			pooled = graph.MaskedReduceMean(work, mask, 1) // [batch, hidden]
		}
		if pooled.DType() != origDType {
			pooled = graph.ConvertDType(pooled, origDType)
		}
		return pooled

	case cfg.PoolingModeClsToken:
		// CLS token is typically the first token (index 0).
		// hiddenStates: [batchSize, seqLen, hiddenSize]
		// We take the slice [batchSize, 0, hiddenSize]
		clsTokenEmbeddings := graph.Slice(hiddenStates, graph.AxisRange(), graph.AxisElem(0)) // [batchSize, 1, hiddenSize]
		clsTokenEmbeddings = graph.Squeeze(clsTokenEmbeddings, 1)                             // [batchSize, hiddenDim]
		return clsTokenEmbeddings
	}

	exceptions.Panicf("unsupported pooling mode in PoolingConfig, please add an issue in github.com/gomlx/go-huggingface to add support for it: %+v", cfg)
	return nil
}
