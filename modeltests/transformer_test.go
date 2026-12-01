// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package modeltests

import (
	"fmt"
	"math"
	"path/filepath"
	"testing"
	"time"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/support/humanize"
	"github.com/gomlx/compute/support/xslices"
	"github.com/gomlx/go-huggingface/models/transformer"
	"github.com/gomlx/go-huggingface/tokenizers"
	"github.com/gomlx/go-huggingface/tokenizers/api"
	"github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/core/tensors"
	"github.com/gomlx/gomlx/ml/layers/attention/kvcache"
	"github.com/gomlx/gomlx/ml/model"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func runTransformerModel(
	t *testing.T,
	loaded loadedSpec,
	sharedSentences *SharedSentences,
	sharedPrompts *SharedPrompts,
	backendConfigs []string,
) {
	spec := loaded.Spec

	for _, variant := range spec.Variants {
		t.Run(variant.Name, func(t *testing.T) {
			repoID := spec.RepoID
			if variant.RepoID != "" {
				repoID = variant.RepoID
			}
			revision := spec.Revision
			if variant.Revision != "" {
				revision = variant.Revision
			}
			opts := mergeModelOptions(spec.ModelOptions, variant.ModelOptions)

			repo, ok := openRepoForSpec(t, repoID, revision, spec.Gated, variant.GGUFFile)
			if !ok {
				return
			}

			hfModel, err := transformer.LoadModel(repo)
			require.NoError(t, err, "transformer.LoadModel(%s)", repoID)
			if variant.GGUFFile != "" {
				hfModel.WithGGUFFile(variant.GGUFFile)
			}
			if opts.CausalMask != nil {
				hfModel.WithCausalMask(*opts.CausalMask)
			}
			if opts.ApproximateGelu != nil {
				hfModel.WithApproximateGelu(*opts.ApproximateGelu)
			}
			if opts.ForceFloat32 != nil {
				hfModel.WithForceFloat32(*opts.ForceFloat32)
			}
			if opts.UseMMap != nil {
				hfModel.WithMMap(*opts.UseMMap)
			}

			tokenizer, err := hfModel.GetTokenizer()
			require.NoError(t, err, "GetTokenizer()")

			// 1. Tokenizer parity (backend-independent, run once per variant).
			tokSpec := variant.Tokenizer
			if tokSpec == nil {
				tokSpec = spec.Tokenizer
			}
			if tokSpec != nil {
				t.Run("tokenize", func(t *testing.T) {
					checkTokenizerParity(t, tokenizer, tokSpec)
				})
			}

			// 2. Run model checks across each requested backend configuration.
			for _, bCfg := range backendConfigs {
				labelForName := bCfg
				if labelForName == "" {
					labelForName = "default"
				}
				t.Run(formatBackendSubtestName(bCfg, labelForName), func(t *testing.T) {
					if shouldSkipBackend(opts.SkipBackends, bCfg, labelForName) {
						t.Skipf("Backend %q listed in skip_backends", labelForName)
					}

					memTracker := startMemoryTracker()
					row := runReportRow{
						Model:   spec.Name,
						Variant: variant.Name,
						Backend: labelForName,
					}

					backend, resolvedLabel, err := createBackend(bCfg)
					if err != nil {
						memTracker.Stop()
						t.Fatalf("Failed to initialize backend %q: %v", bCfg, err)
					}
					row.Backend = resolvedLabel
					if shouldSkipBackend(opts.SkipBackends, bCfg, backend.Name()) {
						backend.Finalize()
						memTracker.Stop()
						t.Skipf("Backend %q (%s) listed in skip_backends", resolvedLabel, backend.Name())
					}

					store := createStoreWithSettings(t, opts)
					var totalWarmupTime time.Duration
					var totalInferTime time.Duration
					var notes string

					defer func() {
						store.Finalize()
						backend.Finalize()
						mem := memTracker.Stop()
						cleanupMemory()
						row.Mem = mem
						row.WarmupTime = totalWarmupTime
						row.InferTime = totalInferTime
						row.Notes = notes
						row.Status = testStatus(t)
						recordReport(row)
						if totalWarmupTime > 0 {
							t.Logf("[%s/%s/%s] load=%s warmup=%s infer=%s %s",
								spec.Name, variant.Name, resolvedLabel,
								humanize.Duration(row.LoadTime), humanize.Duration(totalWarmupTime), humanize.Duration(totalInferTime), mem)
						} else {
							t.Logf("[%s/%s/%s] load=%s infer=%s %s",
								spec.Name, variant.Name, resolvedLabel,
								humanize.Duration(row.LoadTime), humanize.Duration(totalInferTime), mem)
						}
					}()

					tLoad := time.Now()
					err = hfModel.LoadStore(backend, store)
					require.NoError(t, err, "LoadStore(%s)", resolvedLabel)
					row.LoadTime = time.Since(tLoad)
					t.Logf("Loaded weights for %s (%s) on %s in %s",
						repoID, variant.Name, backend.Description(), humanize.Duration(row.LoadTime))

					loadedPaths := snapshotVariablePaths(store)

					if variant.Embedding != nil {
						inferDur, warmupDur, embNotes := runTransformerEmbeddingChecks(
							t, backend, store, hfModel, tokenizer, loaded.Dir, variant.Embedding, sharedSentences, loadedPaths)
						totalInferTime += inferDur
						totalWarmupTime += warmupDur
						notes = embNotes
					}

					if variant.Generate != nil {
						inferDur, warmupDur, genNotes := runTransformerGenerateChecks(
							t, backend, store, hfModel, tokenizer, variant.Generate, sharedPrompts, loadedPaths)
						totalInferTime += inferDur
						totalWarmupTime += warmupDur
						if notes != "" && genNotes != "" {
							notes += "; " + genNotes
						} else if genNotes != "" {
							notes = genNotes
						}
					}

					if *flagDebugLayers {
						t.Run("debug_layers", func(t *testing.T) {
							t.Logf("-debug_layers enabled (looking in %s)", filepath.Join(loaded.Dir, "debug_layers"))
						})
					}
				})
			}
		})
	}
}

func checkTokenizerParity(t *testing.T, tok tokenizers.Tokenizer, spec *TokenizerSpec) {
	t.Helper()

	specialMap := map[string]api.SpecialToken{
		"bos":  api.TokBeginningOfSentence,
		"eos":  api.TokEndOfSentence,
		"unk":  api.TokUnknown,
		"pad":  api.TokPad,
		"mask": api.TokMask,
		"cls":  api.TokClassification,
	}
	for name, wantID := range spec.SpecialTokens {
		st, ok := specialMap[name]
		if !ok {
			continue
		}
		gotID, err := tok.SpecialTokenID(st)
		if assert.NoErrorf(t, err, "SpecialTokenID(%s)", name) {
			assert.Equalf(t, wantID, gotID, "SpecialTokenID(%s)", name)
		}
	}

	for i, tc := range spec.Cases {
		gotIDs := tok.Encode(tc.Text)
		assert.Equalf(t, tc.TokenIDs, gotIDs, "case %d Encode(%q)", i, tc.Text)

		if !tc.SkipDecodeCheck && tc.Decoded != "" {
			gotDecoded := tok.Decode(tc.TokenIDs)
			if gotDecoded != tc.Decoded && (tc.DecodedSkipSpecial == "" || gotDecoded != tc.DecodedSkipSpecial) {
				assert.Equalf(t, tc.Decoded, gotDecoded, "case %d Decode(%v)", i, tc.TokenIDs)
			}
		}
	}
}

func snapshotVariablePaths(store *model.Store) map[string]bool {
	paths := make(map[string]bool)
	for v := range store.IterVariables() {
		paths[v.Path()] = true
	}
	return paths
}

func assertNoUnloadedVariables(t *testing.T, store *model.Store, loadedPaths map[string]bool) {
	t.Helper()
	var missing []string
	for v := range store.IterVariables() {
		if !loadedPaths[v.Path()] {
			missing = append(missing, v.Path())
		}
	}
	assert.Empty(t, missing, "expected zero unloaded variables created during graph construction")
}

func runTransformerEmbeddingChecks(
	t *testing.T,
	backend compute.Backend,
	store *model.Store,
	hfModel *transformer.Model,
	tok tokenizers.Tokenizer,
	modelDir string,
	embSpec *EmbeddingSpec,
	sharedSentences *SharedSentences,
	loadedPaths map[string]bool,
) (time.Duration, time.Duration, string) {
	sentences := resolveSentences(embSpec, sharedSentences)
	require.NotEmpty(t, sentences, "embedding spec resolved to zero sentences")

	embPath := filepath.Join(modelDir, embSpec.EmbeddingsFile)
	expectedFlat, err := readF32File(embPath)
	require.NoError(t, err, "reading expected embeddings %q", embPath)

	dim := embSpec.EmbeddingDim
	if dim == 0 {
		dim = hfModel.Config.HiddenSize
	}
	require.Equal(t, len(sentences)*dim, len(expectedFlat),
		"expected %d floats (%d x %d) in %q, got %d",
		len(sentences)*dim, len(sentences), dim, embPath, len(expectedFlat))

	minCos := embSpec.Tolerances.MinCosineSim
	if minCos == 0 {
		minCos = 0.999
	}
	maxAbsTol := embSpec.Tolerances.MaxAbsDiff
	if maxAbsTol == 0 {
		maxAbsTol = 0.05
	}
	maxMeanTol := embSpec.Tolerances.MaxMeanAbsDiff
	if maxMeanTol == 0 {
		maxMeanTol = 0.01
	}

	padID := int32(0)
	if id, err := tok.SpecialTokenID(api.TokPad); err == nil {
		padID = int32(id)
	}

	var totalWarmup time.Duration
	var totalInfer time.Duration
	worstCos := 1.0
	worstMaxAbs := 0.0

	// 1. Single-sentence unpadded execution + variable hygiene check.
	singleExec, err := model.NewExec(backend, store, func(scope *model.Scope, tokens *graph.Node) *graph.Node {
		x := hfModel.SentenceEmbeddingGraph(scope, tokens, nil)
		return graph.ConvertDType(x, dtypes.Float32)
	})
	require.NoError(t, err)
	defer singleExec.Finalize()

	var singleGot [][]float32
	t.Run("embed_single", func(t *testing.T) {
		for i, sentence := range sentences {
			tokIDs := tok.Encode(sentence)
			tokens := make([]int32, len(tokIDs))
			for j, id := range tokIDs {
				tokens[j] = int32(id)
			}
			inTensor := tensors.FromValue([][]int32{tokens})
			for range int(flagWarmup) {
				tw := time.Now()
				wRes, wErr := singleExec.Exec(inTensor)
				totalWarmup += time.Since(tw)
				require.NoError(t, wErr, "warmup singleExec.Exec sentence %d", i)
				for _, wt := range wRes {
					wt.FinalizeAll()
				}
			}
			t0 := time.Now()
			results, err := singleExec.Exec(inTensor)
			totalInfer += time.Since(t0)
			inTensor.FinalizeAll()
			require.NoError(t, err, "singleExec.Exec sentence %d", i)

			outTensor := results[0]
			require.Equal(t, []int{1, dim}, outTensor.Shape().Dimensions)
			got := tensors.MustCopyFlatData[float32](outTensor)
			outTensor.FinalizeAll()

			want := expectedFlat[i*dim : (i+1)*dim]
			m := computeEmbeddingMetrics(got, want)
			t.Logf("sentence %d (%d toks): cos=%.7f max_abs=%.3e mean_abs=%.3e",
				i, len(tokens), m.CosineSim, m.MaxAbsDiff, m.MeanAbsDiff)
			if m.CosineSim < worstCos {
				worstCos = m.CosineSim
			}
			if m.MaxAbsDiff > worstMaxAbs {
				worstMaxAbs = m.MaxAbsDiff
			}
			assert.GreaterOrEqualf(t, m.CosineSim, minCos, "sentence %d cosine similarity", i)
			assert.LessOrEqualf(t, m.MaxAbsDiff, maxAbsTol, "sentence %d max abs diff", i)
			assert.LessOrEqualf(t, m.MeanAbsDiff, maxMeanTol, "sentence %d mean abs diff", i)
			singleGot = append(singleGot, got)
		}

		// Check optional similarity matrix.
		if len(embSpec.SimilarityMatrix) > 0 && len(singleGot) == len(embSpec.SimilarityMatrix) {
			simTol := embSpec.Tolerances.SimilarityMaxDelta
			if simTol == 0 {
				simTol = 1e-2
			}
			for i := range singleGot {
				for j := range embSpec.SimilarityMatrix[i] {
					gotSim := cosineSim(singleGot[i], singleGot[j])
					assert.InDeltaf(t, float64(embSpec.SimilarityMatrix[i][j]), gotSim, simTol,
						"similarity[%d][%d]", i, j)
				}
			}
		}
	})

	t.Run("variables", func(t *testing.T) {
		assertNoUnloadedVariables(t, store, loadedPaths)
	})

	// 2. Batched padded execution with seqLen mask.
	if !embSpec.SkipBatchTest && len(sentences) > 1 {
		t.Run("embed_batch", func(t *testing.T) {
			batchExec, err := model.NewExec(backend, store, func(scope *model.Scope, tokens *graph.Node) *graph.Node {
				constPad := graph.Scalar(tokens.Graph(), tokens.DType(), padID)
				seqLen := graph.ReduceSum(graph.ConvertDType(graph.NotEqual(tokens, constPad), dtypes.Int32), 1)
				x := hfModel.SentenceEmbeddingGraph(scope, tokens, seqLen)
				return graph.ConvertDType(x, dtypes.Float32)
			})
			require.NoError(t, err)
			defer batchExec.Finalize()

			var batchTokens [][]int32
			maxLen := 0
			for _, s := range sentences {
				ids := tok.Encode(s)
				row := xslices.Map(ids, func(v int) int32 { return int32(v) })
				batchTokens = append(batchTokens, row)
				if len(row) > maxLen {
					maxLen = len(row)
				}
			}
			// Add extra padding (+4) so even the longest sentence tests mask handling.
			paddedLen := maxLen + 4
			batchFlat := xslices.SliceWithValue(len(sentences)*paddedLen, padID)
			for i, row := range batchTokens {
				copy(batchFlat[i*paddedLen:i*paddedLen+len(row)], row)
			}
			batchTensor := tensors.FromFlatDataAndDimensions(batchFlat, len(sentences), paddedLen)
			for range int(flagWarmup) {
				tw := time.Now()
				wRes, wErr := batchExec.Exec(batchTensor)
				totalWarmup += time.Since(tw)
				require.NoError(t, wErr, "warmup batchExec.Exec")
				for _, wt := range wRes {
					wt.FinalizeAll()
				}
			}
			t0 := time.Now()
			results, err := batchExec.Exec(batchTensor)
			totalInfer += time.Since(t0)
			batchTensor.FinalizeAll()
			require.NoError(t, err)

			outTensor := results[0]
			require.Equal(t, []int{len(sentences), dim}, outTensor.Shape().Dimensions)
			flat := tensors.MustCopyFlatData[float32](outTensor)
			outTensor.FinalizeAll()

			for i := range sentences {
				got := flat[i*dim : (i+1)*dim]
				want := expectedFlat[i*dim : (i+1)*dim]
				m := computeEmbeddingMetrics(got, want)
				t.Logf("batch[%d] (len=%d/%d): cos=%.7f max_abs=%.3e mean_abs=%.3e",
					i, len(batchTokens[i]), paddedLen, m.CosineSim, m.MaxAbsDiff, m.MeanAbsDiff)
				assert.GreaterOrEqualf(t, m.CosineSim, minCos, "batch[%d] cosine similarity", i)
				assert.LessOrEqualf(t, m.MaxAbsDiff, maxAbsTol, "batch[%d] max abs diff", i)
				assert.LessOrEqualf(t, m.MeanAbsDiff, maxMeanTol, "batch[%d] mean abs diff", i)
			}
		})
	}

	return totalInfer, totalWarmup, fmt.Sprintf("min_cos=%.5f max_diff=%.2e", worstCos, worstMaxAbs)
}

func runTransformerGenerateChecks(
	t *testing.T,
	backend compute.Backend,
	store *model.Store,
	hfModel *transformer.Model,
	tok tokenizers.Tokenizer,
	genSpec *GenerateSpec,
	_ *SharedPrompts,
	loadedPaths map[string]bool,
) (time.Duration, time.Duration, string) {
	require.NotEmpty(t, genSpec.Cases, "generate spec has no test cases")

	var totalWarmup time.Duration
	var totalInfer time.Duration
	totalMatched := 0
	totalExpected := 0

	// 1. Prefill top-K logits check (fast, deterministic single forward pass).
	prefillExec, err := model.NewExec(backend, store, func(scope *model.Scope, tokens *graph.Node) *graph.Node {
		logits, _ := hfModel.Forward(scope, tokens, nil, nil, nil, nil)
		// Slice last sequence position: [1, seqLen, vocab] -> [vocab]
		seqLen := logits.Shape().Dimensions[1]
		lastLogits := graph.Slice(logits, graph.AxisElem(0), graph.AxisElem(seqLen-1), graph.AxisRange())
		return graph.ConvertDType(graph.Squeeze(lastLogits), dtypes.Float32)
	})
	require.NoError(t, err)
	defer prefillExec.Finalize()

	t.Run("prefill_logits", func(t *testing.T) {
		for _, gc := range genSpec.Cases {
			if len(gc.PrefillTopK) == 0 {
				continue
			}
			t.Run(gc.Name, func(t *testing.T) {
				promptIDs := gc.PromptTokenIDs
				if len(promptIDs) == 0 {
					text := gc.FormattedPrompt
					if text == "" {
						text = gc.Prompt
					}
					promptIDs = tok.Encode(text)
				}
				tokens := xslices.Map(promptIDs, func(v int) int32 { return int32(v) })
				inTensor := tensors.FromValue([][]int32{tokens})
				for range int(flagWarmup) {
					tw := time.Now()
					wRes, wErr := prefillExec.Exec(inTensor)
					totalWarmup += time.Since(tw)
					require.NoError(t, wErr, "warmup prefillExec.Exec %s", gc.Name)
					for _, wt := range wRes {
						wt.FinalizeAll()
					}
				}
				t0 := time.Now()
				results, err := prefillExec.Exec(inTensor)
				totalInfer += time.Since(t0)
				inTensor.FinalizeAll()
				require.NoError(t, err)

				gotLogits := tensors.MustCopyFlatData[float32](results[0])
				results[0].FinalizeAll()

				gotTopK := make([]float32, len(gc.PrefillTopK))
				wantTopK := make([]float32, len(gc.PrefillTopK))
				for i, entry := range gc.PrefillTopK {
					require.Less(t, entry.TokenID, len(gotLogits))
					gotTopK[i] = gotLogits[entry.TokenID]
					wantTopK[i] = entry.Logit
				}
				m := computeEmbeddingMetrics(gotTopK, wantTopK)

				// Find GoMLX argmax token ID.
				gotArgmax := 0
				for i := 1; i < len(gotLogits); i++ {
					if gotLogits[i] > gotLogits[gotArgmax] {
						gotArgmax = i
					}
				}
				wantTop1 := gc.PrefillTopK[0].TokenID
				margin := float64(math.Inf(1))
				if len(gc.PrefillTopK) >= 2 {
					margin = float64(gc.PrefillTopK[0].Logit - gc.PrefillTopK[1].Logit)
				}

				maxAbsTol := gc.Tolerances.LogitMaxAbsDiff
				if maxAbsTol == 0 {
					maxAbsTol = 0.5
				}
				minCos := gc.Tolerances.LogitMinCosineSim
				if minCos == 0 {
					minCos = 0.995
				}
				marginTol := gc.Tolerances.Top1MarginTolerance
				if marginTol == 0 {
					marginTol = 0.25
				}

				t.Logf("prefill %s: top1 got=%d (%.3f) want=%d (%.3f, margin=%.3f), top-%d cos=%.6f max_abs=%.4f",
					gc.Name, gotArgmax, gotLogits[gotArgmax], wantTop1, gc.PrefillTopK[0].Logit,
					margin, len(gc.PrefillTopK), m.CosineSim, m.MaxAbsDiff)

				assert.GreaterOrEqualf(t, m.CosineSim, minCos, "top-K logits cosine sim")
				assert.LessOrEqualf(t, m.MaxAbsDiff, maxAbsTol, "top-K logits max abs diff")
				if margin >= marginTol {
					assert.Equalf(t, wantTop1, gotArgmax, "top-1 argmax token mismatch (margin=%.3f >= %.3f)", margin, marginTol)
				}
			})
		}
	})

	t.Run("variables", func(t *testing.T) {
		assertNoUnloadedVariables(t, store, loadedPaths)
	})

	resolvePromptIDs := func(gc GenerateCase) []int {
		if len(gc.PromptTokenIDs) > 0 {
			return gc.PromptTokenIDs
		}
		text := gc.FormattedPrompt
		if text == "" {
			text = gc.Prompt
		}
		return tok.Encode(text)
	}

	// Build a shared teacher-forced KV-cache runner sized to fit the longest case so the
	// single-token decode executor compiles once across kvcache_parity and all teacher_forced_generate cases.
	var kvRunner *teacherForcedKVRunner
	if !genSpec.UseNaiveOnly {
		maxCacheLen := 0
		for _, gc := range genSpec.Cases {
			pLen := len(resolvePromptIDs(gc))
			nToks := len(gc.GreedyTokenIDs)
			if genSpec.MaxNewTokens > 0 && nToks > genSpec.MaxNewTokens {
				nToks = genSpec.MaxNewTokens
			}
			if p := gc.Tolerances.KVCacheParityTokens; p > nToks {
				nToks = p
			}
			if nToks == 0 {
				nToks = 8
			}
			if pLen+nToks > maxCacheLen {
				maxCacheLen = pLen + nToks
			}
		}
		kvRunner = newTeacherForcedKVRunner(t, backend, store, hfModel, maxCacheLen)
		defer kvRunner.Finalize()
	}

	// 2. Internal Teacher-Forced KV-Cache vs Naive logit parity check on first case.
	if !genSpec.SkipKVCacheParity && !genSpec.UseNaiveOnly && len(genSpec.Cases) > 0 {
		t.Run("kvcache_parity", func(t *testing.T) {
			gc := genSpec.Cases[0]
			parityNewToks := gc.Tolerances.KVCacheParityTokens
			if parityNewToks == 0 {
				parityNewToks = 8
			}
			promptIDs := resolvePromptIDs(gc)

			var forcedTokens []int
			if len(gc.GreedyTokenIDs) > 0 {
				n := min(parityNewToks, len(gc.GreedyTokenIDs))
				forcedTokens = gc.GreedyTokenIDs[:n]
			}
			kvLogits, usedTokens, _ := kvRunner.Run(t, promptIDs, forcedTokens, parityNewToks)
			naiveLogits := runTeacherForcedNaive(t, backend, store, hfModel, promptIDs, usedTokens)
			require.Equal(t, len(naiveLogits), len(kvLogits))

			maxAbsTol := gc.Tolerances.LogitMaxAbsDiff
			if maxAbsTol == 0 {
				maxAbsTol = 0.5
			}
			minCos := gc.Tolerances.LogitMinCosineSim
			if minCos == 0 {
				minCos = 0.995
			}
			marginTol := gc.Tolerances.Top1MarginTolerance
			if marginTol == 0 {
				marginTol = 0.25
			}

			// LogitMaxAbsDiff in spec.json is tuned for top-K prefill logits; over the full
			// vocabulary (e.g. 262k entries in BFloat16) allow 2*maxAbsTol for tail outliers,
			// paired with full-vocab cosine similarity and margin-guarded top-1 agreement.
			fullVocabMaxAbsTol := 2.0 * maxAbsTol

			worstCos := 1.0
			worstMaxAbs := 0.0
			exactTop1 := 0
			for step := range kvLogits {
				m := computeEmbeddingMetrics(kvLogits[step], naiveLogits[step])
				if m.CosineSim < worstCos {
					worstCos = m.CosineSim
				}
				if m.MaxAbsDiff > worstMaxAbs {
					worstMaxAbs = m.MaxAbsDiff
				}
				naiveTop1, naiveTop1Val, naiveTop2Val := top2Logits(naiveLogits[step])
				kvTop1, kvTop1Val, _ := top2Logits(kvLogits[step])
				margin := float64(naiveTop1Val - naiveTop2Val)
				if kvTop1 == naiveTop1 {
					exactTop1++
				}

				assert.GreaterOrEqualf(t, m.CosineSim, minCos,
					"step %d full-vocab cosine sim (naive vs kv)", step)
				assert.LessOrEqualf(t, m.MaxAbsDiff, fullVocabMaxAbsTol,
					"step %d full-vocab max abs diff (naive vs kv)", step)
				if margin >= marginTol {
					assert.Equalf(t, naiveTop1, kvTop1,
						"step %d top-1 mismatch (naive=%d/%.3f vs kv=%d/%.3f, margin=%.3f >= %.3f)",
						step, naiveTop1, naiveTop1Val, kvTop1, kvTop1Val, margin, marginTol)
				}
			}
			t.Logf("kvcache_parity (%s, %d steps): exact_top1=%d/%d worst_cos=%.6f worst_max_abs=%.4f",
				gc.Name, len(kvLogits), exactTop1, len(kvLogits), worstCos, worstMaxAbs)
		})
	}

	// 3. Teacher-forced generation against reference greedy token IDs.
	t.Run("teacher_forced_generate", func(t *testing.T) {
		for _, gc := range genSpec.Cases {
			if len(gc.GreedyTokenIDs) == 0 {
				continue
			}
			t.Run(gc.Name, func(t *testing.T) {
				promptIDs := resolvePromptIDs(gc)
				wantIDs := gc.GreedyTokenIDs
				if genSpec.MaxNewTokens > 0 && len(wantIDs) > genSpec.MaxNewTokens {
					wantIDs = wantIDs[:genSpec.MaxNewTokens]
				}

				var stepLogits [][]float32
				var dt time.Duration
				if genSpec.UseNaiveOnly {
					for range int(flagWarmup) {
						tw := time.Now()
						_ = runTeacherForcedNaive(t, backend, store, hfModel, promptIDs, wantIDs)
						totalWarmup += time.Since(tw)
					}
					t0 := time.Now()
					stepLogits = runTeacherForcedNaive(t, backend, store, hfModel, promptIDs, wantIDs)
					dt = time.Since(t0)
				} else {
					for range int(flagWarmup) {
						// Warm up both prefillExec (for len(promptIDs)) and stepExec (1 decode step).
						_, _, wdt := kvRunner.Run(t, promptIDs, wantIDs, min(2, len(wantIDs)))
						totalWarmup += wdt
					}
					stepLogits, _, dt = kvRunner.Run(t, promptIDs, wantIDs, len(wantIDs))
				}
				totalInfer += dt

				maxAbsTol := gc.Tolerances.LogitMaxAbsDiff
				if maxAbsTol == 0 {
					maxAbsTol = 0.5
				}
				// If GoMLX logits match the reference within eps = maxAbsTol, the reference greedy
				// token can trail GoMLX's top-1 logit by at most 2*eps when both shift in opposite directions.
				maxGapTol := 2.0 * maxAbsTol

				gotTop1IDs := make([]int, len(wantIDs))
				exactMatches := 0
				worstGap := 0.0
				var sumGap float64
				for step, wantID := range wantIDs {
					logits := stepLogits[step]
					require.Less(t, wantID, len(logits))
					gotTop1, gotMax, _ := top2Logits(logits)
					gotTop1IDs[step] = gotTop1
					wantVal := logits[wantID]
					gap := float64(gotMax - wantVal)
					sumGap += gap
					if gap > worstGap {
						worstGap = gap
					}
					if gotTop1 == wantID {
						exactMatches++
					}
					assert.LessOrEqualf(t, gap, maxGapTol,
						"step %d: expected token %d (%q, logit=%.3f) trailed top-1 %d (%q, logit=%.3f) by %.3f > %.3f",
						step, wantID, tok.Decode([]int{wantID}), wantVal,
						gotTop1, tok.Decode([]int{gotTop1}), gotMax, gap, maxGapTol)
				}

				minExact := gc.Tolerances.MinExactPrefixTokens
				if minExact == 0 {
					minExact = len(wantIDs)
				}
				if minExact > len(wantIDs) {
					minExact = len(wantIDs)
				}
				totalMatched += exactMatches
				totalExpected += len(wantIDs)

				gotText := tok.Decode(gotTop1IDs)
				tokSec := float64(len(wantIDs)) / max(dt.Seconds(), 1e-9)
				t.Logf("teacher_forced %s: exact_top1=%d/%d max_gap=%.4f mean_gap=%.4f (%.1f tok/s)\n  got:  %q\n  want: %q",
					gc.Name, exactMatches, len(wantIDs), worstGap, sumGap/float64(len(wantIDs)), tokSec, gotText, gc.GreedyText)

				assert.GreaterOrEqualf(t, exactMatches, minExact,
					"teacher-forced exact top-1 matches %d < required %d\n  got IDs:  %v\n  want IDs: %v\n  got text:  %q\n  want text: %q",
					exactMatches, minExact, gotTop1IDs, wantIDs, gotText, gc.GreedyText)
			})
		}
	})

	notes := ""
	if totalExpected > 0 {
		notes = fmt.Sprintf("tf=%d/%d toks", totalMatched, totalExpected)
	}
	return totalInfer, totalWarmup, notes
}

// teacherForcedKVRunner runs prefill + teacher-forced single-token KV-cache decode steps,
// reusing compiled prefill and step executors across test cases.
type teacherForcedKVRunner struct {
	backend     compute.Backend
	kvCfg       *kvcache.KVCache
	numKVHeads  int
	headDim     int
	dtype       dtypes.DType
	cacheSeqLen int
	prefillExec *model.Exec
	stepExec    *model.Exec
}

func newTeacherForcedKVRunner(
	t *testing.T,
	backend compute.Backend,
	store *model.Store,
	hfModel *transformer.Model,
	cacheSeqLen int,
) *teacherForcedKVRunner {
	t.Helper()
	tm := hfModel.CreateGoMLXModel(store.RootScope())
	tm.PopulateKVCacheConfigs()
	kvCfg := hfModel.KVCacheConfig()

	prefillExec, err := model.NewExec(backend, store, func(scope *model.Scope, inputs []*graph.Node) []*graph.Node {
		tokens := inputs[0]
		cache := kvCfg.DeserializeNodes(inputs[1:])
		logits, updated := hfModel.Forward(scope, tokens, nil, nil, nil, cache)
		seqLen := logits.Shape().Dimensions[1]
		last := graph.Slice(logits, graph.AxisElem(0), graph.AxisElem(seqLen-1), graph.AxisRange())
		lastF32 := graph.ConvertDType(graph.Squeeze(last), dtypes.Float32)
		ser, err := kvCfg.SerializeNodes(updated)
		if err != nil {
			panic(err)
		}
		return append([]*graph.Node{lastF32}, ser...)
	})
	require.NoError(t, err, "creating teacher-forced KV prefill exec")

	stepExec, err := model.NewExec(backend, store, func(scope *model.Scope, inputs []*graph.Node) []*graph.Node {
		tokNode := graph.ExpandDims(inputs[0], -1) // [1] -> [1, 1]
		posNode := inputs[1]
		cache := kvCfg.DeserializeNodes(inputs[2:])
		logits, updated := hfModel.Forward(scope, tokNode, posNode, nil, nil, cache)
		lastF32 := graph.ConvertDType(graph.Squeeze(logits), dtypes.Float32)
		ser, err := kvCfg.SerializeNodes(updated)
		if err != nil {
			panic(err)
		}
		return append([]*graph.Node{lastF32}, ser...)
	})
	require.NoError(t, err, "creating teacher-forced KV step exec")

	return &teacherForcedKVRunner{
		backend:     backend,
		kvCfg:       kvCfg,
		numKVHeads:  tm.NumKVHeads,
		headDim:     tm.HeadDim,
		dtype:       tm.DType,
		cacheSeqLen: cacheSeqLen,
		prefillExec: prefillExec,
		stepExec:    stepExec,
	}
}

func (r *teacherForcedKVRunner) Finalize() {
	if r.prefillExec != nil {
		r.prefillExec.Finalize()
	}
	if r.stepExec != nil {
		r.stepExec.Finalize()
	}
}

// Run executes prefill on promptIDs followed by numSteps-1 single-token decode steps.
// When forcedTokens is non-empty, forcedTokens[k-1] is fed into step k (teacher forcing);
// otherwise the model's own argmax from step k-1 is fed in.
// Returns per-step float32 logits [numSteps][vocab], the token sequence used for steps 0..numSteps-1,
// and total inference time.
func (r *teacherForcedKVRunner) Run(t *testing.T, promptIDs []int, forcedTokens []int, numSteps int) ([][]float32, []int, time.Duration) {
	t.Helper()
	if len(forcedTokens) > 0 && len(forcedTokens) < numSteps {
		numSteps = len(forcedTokens)
	}
	require.Greater(t, numSteps, 0)

	cacheTensors := r.kvCfg.InitializeTensors(1, r.numKVHeads, r.headDim, r.dtype, r.cacheSeqLen)
	defer func() {
		for _, ct := range cacheTensors {
			if ct != nil {
				ct.FinalizeAll()
			}
		}
	}()

	serialized, err := r.kvCfg.SerializeTensors(cacheTensors)
	require.NoError(t, err)
	promptInt32 := xslices.Map(promptIDs, func(v int) int32 { return int32(v) })
	promptTensor := tensors.FromValue([][]int32{promptInt32})
	pIn := make([]any, 1+len(serialized))
	pIn[0] = promptTensor
	for i, ct := range serialized {
		donated, err := graph.DonateTensorBuffer(ct, r.backend, 0)
		require.NoError(t, err)
		pIn[i+1] = donated
	}
	cacheTensors = nil // donated into prefillExec

	t0 := time.Now()
	pOut, err := r.prefillExec.Call(pIn...)
	inferDur := time.Since(t0)
	promptTensor.FinalizeAll()
	require.NoError(t, err, "teacher-forced KV prefill")

	stepLogits := make([][]float32, numSteps)
	stepLogits[0] = tensors.MustCopyFlatData[float32](pOut[0])
	pOut[0].FinalizeAll()
	cacheTensors = r.kvCfg.DeserializeTensors(pOut[1:])

	usedTokens := make([]int, numSteps)
	if len(forcedTokens) > 0 {
		copy(usedTokens, forcedTokens[:numSteps])
	} else {
		usedTokens[0], _, _ = top2Logits(stepLogits[0])
	}

	for step := 1; step < numSteps; step++ {
		serialized, err = r.kvCfg.SerializeTensors(cacheTensors)
		require.NoError(t, err)
		tokTensor := tensors.FromValue([]int32{int32(usedTokens[step-1])})
		posTensor := tensors.FromValue(int32(len(promptIDs) + step - 1))
		sIn := make([]any, 2+len(serialized))
		sIn[0] = tokTensor
		sIn[1] = posTensor
		for i, ct := range serialized {
			donated, err := graph.DonateTensorBuffer(ct, r.backend, 0)
			require.NoError(t, err)
			sIn[i+2] = donated
		}
		cacheTensors = nil // donated into stepExec

		tStep := time.Now()
		sOut, err := r.stepExec.Call(sIn...)
		inferDur += time.Since(tStep)
		tokTensor.FinalizeAll()
		posTensor.FinalizeAll()
		require.NoError(t, err, "teacher-forced KV step %d", step)

		stepLogits[step] = tensors.MustCopyFlatData[float32](sOut[0])
		sOut[0].FinalizeAll()
		cacheTensors = r.kvCfg.DeserializeTensors(sOut[1:])

		if len(forcedTokens) == 0 {
			usedTokens[step], _, _ = top2Logits(stepLogits[step])
		}
	}

	return stepLogits, usedTokens, inferDur
}

// runTeacherForcedNaive runs a single causal forward pass on [promptIDs, forcedTokens[:N-1]]
// and returns the float32 next-token logits at positions P-1 .. P+N-2.
func runTeacherForcedNaive(
	t *testing.T,
	backend compute.Backend,
	store *model.Store,
	hfModel *transformer.Model,
	promptIDs []int,
	forcedTokens []int,
) [][]float32 {
	t.Helper()
	numSteps := len(forcedTokens)
	require.Greater(t, numSteps, 0)
	promptLen := len(promptIDs)

	fullSeq := make([]int32, promptLen+numSteps-1)
	for i, id := range promptIDs {
		fullSeq[i] = int32(id)
	}
	for i := range numSteps - 1 {
		fullSeq[promptLen+i] = int32(forcedTokens[i])
	}

	naiveExec, err := model.NewExec(backend, store, func(scope *model.Scope, tokens *graph.Node) *graph.Node {
		logits, _ := hfModel.Forward(scope, tokens, nil, nil, nil, nil)
		sliced := graph.Slice(logits, graph.AxisElem(0), graph.AxisRange(promptLen-1, promptLen+numSteps-1), graph.AxisRange())
		return graph.ConvertDType(graph.Squeeze(sliced, 0), dtypes.Float32)
	})
	require.NoError(t, err, "creating teacher-forced naive exec")
	defer naiveExec.Finalize()

	inTensor := tensors.FromValue([][]int32{fullSeq})
	res, err := naiveExec.Call(inTensor)
	inTensor.FinalizeAll()
	require.NoError(t, err, "running teacher-forced naive forward")

	outTensor := res[0]
	require.Equal(t, 2, outTensor.Rank())
	require.Equal(t, numSteps, outTensor.Shape().Dimensions[0])
	vocab := outTensor.Shape().Dimensions[1]
	flat := tensors.MustCopyFlatData[float32](outTensor)
	outTensor.FinalizeAll()

	rows := make([][]float32, numSteps)
	for i := range numSteps {
		rows[i] = flat[i*vocab : (i+1)*vocab]
	}
	return rows
}

func top2Logits(logits []float32) (top1Idx int, top1Val, top2Val float32) {
	top1Val = float32(math.Inf(-1))
	top2Val = float32(math.Inf(-1))
	for i, v := range logits {
		if v > top1Val {
			top2Val = top1Val
			top1Val = v
			top1Idx = i
		} else if v > top2Val {
			top2Val = v
		}
	}
	return top1Idx, top1Val, top2Val
}

func cosineSim(a, b []float32) float64 {
	var dot, na, nb float64
	for i := range a {
		x, y := float64(a[i]), float64(b[i])
		dot += x * y
		na += x * x
		nb += y * y
	}
	if na == 0 || nb == 0 {
		return 0
	}
	return dot / (math.Sqrt(na) * math.Sqrt(nb))
}
