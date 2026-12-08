// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package modeltests

import (
	"fmt"
	"math"
	"path/filepath"
	"testing"
	"time"

	"github.com/gomlx/compute/support/humanize"
	"github.com/gomlx/go-huggingface/models/tts/vits"
	"github.com/gomlx/go-huggingface/tokenizers"
	mlmodel "github.com/gomlx/gomlx/ml/model"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func runTTSModel(t *testing.T, loaded loadedSpec, backendConfigs []string) {
	spec := loaded.Spec

	for _, variant := range spec.Variants {
		t.Run(variant.Name, func(t *testing.T) {
			require.NotNil(t, variant.TTS, "variant %q missing tts spec", variant.Name)
			ttsSpec := variant.TTS
			require.Equal(t, "vits", ttsSpec.Architecture, "unsupported TTS architecture %q", ttsSpec.Architecture)

			repoID := spec.RepoID
			if variant.RepoID != "" {
				repoID = variant.RepoID
			}
			revision := spec.Revision
			if variant.Revision != "" {
				revision = variant.Revision
			}
			opts := mergeModelOptions(spec.ModelOptions, variant.ModelOptions)

			repo, ok := openRepoForSpec(t, repoID, revision, spec.Gated, "model.safetensors")
			if !ok {
				return
			}
			if err := repo.FetchFiles("config.json", "model.safetensors", "tokenizer_config.json", "vocab.json"); err != nil {
				if !*flagStrict {
					t.Skipf("Skipping %s because files could not be fetched: %v", repoID, err)
				}
				t.Fatalf("Failed to fetch %s: %v", repoID, err)
			}

			// Verify tokenizer parity first (fast, backend-independent).
			tokSpec := spec.Tokenizer
			if variant.Tokenizer != nil {
				tokSpec = variant.Tokenizer
			}
			if tokSpec != nil {
				t.Run("tokenizer", func(t *testing.T) {
					tok, err := tokenizers.New(repo)
					require.NoError(t, err)
					if padID, ok := tokSpec.SpecialTokens["pad"]; ok {
						gotPad, err := tok.SpecialTokenID(tokenizers.TokPad)
						require.NoError(t, err)
						assert.Equal(t, padID, gotPad, "pad token ID mismatch")
					}
					for _, tc := range tokSpec.Cases {
						gotIDs := tok.Encode(tc.Text)
						assert.Equal(t, tc.TokenIDs, gotIDs, "token IDs mismatch for %q", tc.Text)
						if !tc.SkipDecodeCheck && tc.Decoded != "" {
							assert.Equal(t, tc.Decoded, tok.Decode(gotIDs), "decoded mismatch for %q", tc.Text)
						}
					}
				})
			}

			durNoises, err := readF32File(filepath.Join(loaded.Dir, ttsSpec.DurationNoiseFile))
			require.NoError(t, err)
			priorNoises, err := readF32File(filepath.Join(loaded.Dir, ttsSpec.PriorNoiseFile))
			require.NoError(t, err)
			waveforms, err := readF32File(filepath.Join(loaded.Dir, ttsSpec.WaveformFile))
			require.NoError(t, err)

			minCosine := ttsSpec.Tolerances.MinCosineSim
			if minCosine == 0 {
				minCosine = 0.9999
			}
			maxRMSE := ttsSpec.Tolerances.MaxRMSE
			if maxRMSE == 0 {
				maxRMSE = 0.002
			}
			maxAbsTol := ttsSpec.Tolerances.MaxAbsDiff
			if maxAbsTol == 0 {
				maxAbsTol = 0.02
			}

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

					vitsModel, err := vits.LoadModel(repo)
					require.NoError(t, err)
					if opts.UseMMap != nil {
						vitsModel.WithMMap(*opts.UseMMap)
					}

					caps := backend.Capabilities()
					store := createStoreWithSettings(t, opts).WithVariableAsConst(caps.PreferConstantsForVariables || caps.SharedConstants)
					var warmupTime time.Duration
					var inferTime time.Duration
					var totalAudioDur time.Duration
					var notes string

					defer func() {
						store.Finalize()
						backend.Finalize()
						mem := memTracker.Stop()
						cleanupMemory()
						row.Mem = mem
						row.WarmupTime = warmupTime
						row.InferTime = inferTime
						row.Notes = notes
						row.Status = testStatus(t)
						recordReport(row)
						rtf := 0.0
						if totalAudioDur > 0 {
							rtf = inferTime.Seconds() / totalAudioDur.Seconds()
						}
						if warmupTime > 0 {
							t.Logf("[%s/%s/%s] load=%s warmup=%s infer=%s audio=%s RTF=%.3f %s",
								spec.Name, variant.Name, resolvedLabel,
								humanize.Duration(row.LoadTime), humanize.Duration(warmupTime),
								humanize.Duration(inferTime), humanize.Duration(totalAudioDur), rtf, mem)
						} else {
							t.Logf("[%s/%s/%s] load=%s infer=%s audio=%s RTF=%.3f %s",
								spec.Name, variant.Name, resolvedLabel,
								humanize.Duration(row.LoadTime), humanize.Duration(inferTime),
								humanize.Duration(totalAudioDur), rtf, mem)
						}
					}()

					tLoad := time.Now()
					require.NoError(t, vitsModel.LoadStore(backend, store))
					row.LoadTime = time.Since(tLoad)

					tok, err := vitsModel.GetTokenizer()
					require.NoError(t, err)
					synth := vits.NewSynthesizerWithStore(backend, vitsModel, store, tok)
					defer synth.Close()

					// Optional warmup passes (using first case).
					if int(flagWarmup) > 0 && len(ttsSpec.Cases) > 0 {
						c0 := ttsSpec.Cases[0]
						dn0 := durNoises[c0.DurationNoiseOffset : c0.DurationNoiseOffset+c0.DurationNoiseCount]
						pn0 := priorNoises[c0.PriorNoiseOffset : c0.PriorNoiseOffset+c0.PriorNoiseCount]
						for range int(flagWarmup) {
							tw := time.Now()
							_, wErr := synth.Synthesize(c0.Text).
								WithSpeakingRate(c0.SpeakingRate).
								WithNoiseScale(c0.NoiseScale).
								WithNoiseScaleDuration(c0.NoiseScaleDuration).
								WithNoiseTensors(dn0, pn0).
								DoneWithDetails()
							warmupTime += time.Since(tw)
							require.NoError(t, wErr)
						}
					}

					var worstCosine = 1.0
					var worstRMSE = 0.0
					var worstMaxAbs = 0.0

					for _, tc := range ttsSpec.Cases {
						dn := durNoises[tc.DurationNoiseOffset : tc.DurationNoiseOffset+tc.DurationNoiseCount]
						pn := priorNoises[tc.PriorNoiseOffset : tc.PriorNoiseOffset+tc.PriorNoiseCount]
						wantWav := waveforms[tc.WaveformOffset : tc.WaveformOffset+tc.WaveformCount]

						t0 := time.Now()
						res, err := synth.Synthesize(tc.Text).
							WithSpeakingRate(tc.SpeakingRate).
							WithNoiseScale(tc.NoiseScale).
							WithNoiseScaleDuration(tc.NoiseScaleDuration).
							WithNoiseTensors(dn, pn).
							DoneWithDetails()
						inferTime += time.Since(t0)
						require.NoError(t, err, "case %q failed", tc.Name)

						assert.Equal(t, tc.TokenIDs, res.TokenIDs, "case %q token IDs mismatch", tc.Name)
						assert.Equal(t, tc.Durations, res.Durations, "case %q durations mismatch", tc.Name)
						assert.Equal(t, tc.PredictedLength, res.PredictedLength, "case %q predicted length mismatch", tc.Name)
						require.Equal(t, tc.SequenceLength, len(res.Audio.Samples), "case %q waveform length mismatch", tc.Name)
						assert.Equal(t, ttsSpec.SamplingRate, res.Audio.SampleRate)

						totalAudioDur += res.Audio.Duration()

						cos, rmse, maxAbs := waveformMetrics(res.Audio.Samples, wantWav)
						t.Logf("  case %q: samples=%d (%s) cosine=%.6f rmse=%.6f maxAbs=%.6f",
							tc.Name, len(res.Audio.Samples), humanize.Duration(res.Audio.Duration()), cos, rmse, maxAbs)

						if cos < worstCosine {
							worstCosine = cos
						}
						if rmse > worstRMSE {
							worstRMSE = rmse
						}
						if maxAbs > worstMaxAbs {
							worstMaxAbs = maxAbs
						}

						assert.GreaterOrEqual(t, cos, minCosine, "case %q cosine similarity %.6f < %.6f", tc.Name, cos, minCosine)
						assert.LessOrEqual(t, rmse, maxRMSE, "case %q RMSE %.6f > %.6f", tc.Name, rmse, maxRMSE)
						assert.LessOrEqual(t, maxAbs, maxAbsTol, "case %q max abs diff %.6f > %.6f", tc.Name, maxAbs, maxAbsTol)
					}

					rtf := 0.0
					if totalAudioDur > 0 {
						rtf = inferTime.Seconds() / totalAudioDur.Seconds()
					}
					notes = fmt.Sprintf("cos=%.6f rmse=%.5f maxAbs=%.5f RTF=%.3f", worstCosine, worstRMSE, worstMaxAbs, rtf)
				})
			}
		})
	}
}

func waveformMetrics(got, want []float32) (cosine, rmse, maxAbs float64) {
	var dot, normA, normB, sqErr float64
	for i := range got {
		a := float64(got[i])
		b := float64(want[i])
		dot += a * b
		normA += a * a
		normB += b * b
		d := math.Abs(a - b)
		if d > maxAbs {
			maxAbs = d
		}
		sqErr += d * d
	}
	if normA > 0 && normB > 0 {
		cosine = dot / (math.Sqrt(normA) * math.Sqrt(normB))
	}
	if len(got) > 0 {
		rmse = math.Sqrt(sqErr / float64(len(got)))
	}
	return cosine, rmse, maxAbs
}

var _ *mlmodel.Store
