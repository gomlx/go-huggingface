## v0.4.58 - 2026-12-31

## v0.4.57 - 2026-12-30

## v0.4.56 - 2026-12-29

## v0.4.55 - 2026-12-28

## v0.4.54 - 2026-12-26

## Unreleased

- 2026/12/28:
  - `benchmarks/generate`:
    - Added even bucketed speculative verify length (`verifyBlockBucket`: `2, 4, 6, ..., maxBlock`) in `draft.go` so dynamic-confidence `loop_draft` rounds avoid padding short blocks to `maxBlock` while maintaining stable CUDA Graph replay.
    - Wired shared unconditioned input-block draft prefill (`LoopDrafter.{InputCaptureLayer,CompilePrefillFromInputH,PrefillFromInputH}`) into `benchmarks/generate/draft.go`, skipping Dory2.0's 14 unconditioned input layers during `loop_draft` prefill (`-5%` to `-14%` TTFT with bit-exact parity).

- 2026/12/27:
  - `tokenizers/hftokenizer`:
    - Added `"pixtral"` GGUF BPE pre-tokenizer (`tokenizer.ggml.pre = "pixtral"`) matching Dory2.0's `tokenizer.json`, with unit test `TestNewFromGGUF_PixtralPreTokenizer` in `gguf_test.go`.
  - `models/transformer`, `benchmarks/generate`:
    - Added full support for NVIDIA Dory2.0 (`model_type: "dory2"`, `Dory2ForCausalLM`) across all three checkpoint formats: `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16` (BF16 SafeTensors), `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF` (BF16 GGUF), and `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4` (per-matrix mixed-precision NVFP4 + MXFP8 + BF16 SafeTensors).
    - Added `PerTensorQuantizationConfig` and Dory2.0 looped/GDP config fields (`n_input_layers`, `n_recurrent_layers`, `n_output_layers`, `n_recurrent_loops`, `recurrent_kv_cache_mode`, `loop_conditioning_hidden_size`, `loop_conditioning_max_loops`, `loop_adapter_rank`, `loop_input_mixing`, `linear_num_householder`) to `Config`, plus `Model.WithNumRecurrentLoops` and `Model.WithRecurrentKVCacheMode` overrides.
    - Extended `nvfp4.go` (`loadStoreNVFP4`, `decodeMXFP8Tensor`, `e8m0Table`) to load per-tensor mixed-precision checkpoints combining native `compute.QuantFP4` NVFP4 matrices, OCP MXFP8 matrices (`F8_E4M3` weights + `U8` E8M0 block-32 scales decoded to `BFloat16`/`Float32`), and `BFloat16` tensors.
    - Added Dory2.0 SafeTensors and GGUF metadata/tensor mappings (`dory2.*` keys, `layer_pattern` `M`/`*`/`-`, top-level loop conditioner/seam/state-update tensors, per-layer loop conditioning heads/adapters, and separate GDP/attention/MLP mixer projections) and `ArchitectureDory2` wiring in `CreateGoMLXModel`. Added unit tests in `dory2_test.go`.
    - Added `-loops`, `-recurrent_kv_cache_mode`, `-draft_loops`, and `-draft_confidence` flags to `benchmarks/generate` for looped transformer benchmarking and fixed or confidence-gated dynamic self-speculative `loop_draft` decoding.
    - Added self-speculative `loop_draft` decoding support for Dory2.0 (`Model.CanLoopDraft()`, `Model.NewLoopDrafter()`, `Model.ForwardSpeculative()` in `models/transformer/transformer.go`), auto-enabled under `-draft=#auto` (or explicitly via `-draft=loop_draft`) in `benchmarks/generate` with `-draft_loops=1`, default `-draft_block=4` (1 anchor + 3 draft tokens), history-buffered linear-state rollback, and shared donated weights (`Store.WithKeepUnusedOnDonate(true)`).

- 2026/12/25:
  - `modeltests`:
    - Relaxed parity tolerances for `timestral` (`max_abs_diff: 0.1`, ~0.4% relative on `[-26, 26]` outputs) and `facebook-mms-tts-eng` (`min_cosine_sim: 0.985`, `max_rmse: 0.02`, `max_abs_diff: 0.55`) and added optional `comment` fields to `TimeSeriesSpec` / `TTSTolerances` documenting that default TF32 Tensor Core rounding on CUDA/XLA causes harmless numeric drift (strict FP32 via `cuda:notf32` matches `go` and PyTorch CPU).
  - `models/transformer`:
    - Eliminated the CPU transpose and VRAM duplication of tied word embeddings in `LoadStoreFiltered` (`-768 MiB` VRAM and `-1.5 s` load time on Gemma 4 E2B) by configuring `tm.WithTieWordEmbeddings(...)` in `CreateGoMLXModel` so `LogitsFromEmbeddings` shares `/token_embed/embeddings` directly (`DenseLayoutOutputsInput`).
    - Skipped loading unused `layers.{N}.self_attn.{k_proj,v_proj,k_norm}` tensors for KV-shared layers (`N >= NumHiddenLayers - NumKVSharedLayers`, `-40 MiB` VRAM on Gemma 4 E2B).
  - `tokenizers/hftokenizer`:
    - Token spans always cover whole characters, and are exact for text changed by NFC, NFD, NFKC, NFKD, `StripAccents` and `Replace` normalizers.
    - `StripAccents` removes all combining marks (`Mn`, `Mc` and `Me`), like HuggingFace.
    - Added tokens honor `lstrip`, `rstrip`, `single_word` and `normalized` (e.g. no extra `Ġ` before `<mask>` in RoBERTa).
    - BPE tokenizers with `"pre_tokenizer": null` (Llama 2, TinyLlama, Phi-3, Yi) no longer split on whitespace, so newlines, tabs and runs of spaces are kept.
    - Added the `Prepend` normalizer, `byte_fallback` and `fuse_unk` for BPE, and the `Fuse` decoder; the `Strip` decoder honors `start` and `stop`, and `ByteFallback` replaces invalid UTF-8 like HuggingFace.
    - The `Metaspace` decoder drops the leading space by default, as `prepend_scheme` defaults to `always` (T5).
    - Added the `Precompiled` normalizer (SentencePiece `precompiled_charsmap`) used by XLM-RoBERTa, T5, ALBERT, CamemBERT, multilingual E5 and others, and the `Strip` normalizer used by DeBERTa-v3.
    - `internal/py/precompiled_parity.py` generates the parity cases for `Precompiled`; two cases were added to `unigram_parity.py`.
    - Added the `Digits` pre-tokenizer, which was ignored and made SmolLM2, StarCoder2 and DeepSeek Coder lose all spaces.
    - The `Whitespace` pre-tokenizer splits with `\w+|[^\w\s]+`, like HuggingFace; it was the same as `WhitespaceSplit`.
    - `\s`, `\d` and `\w` match Unicode characters in `Split` and `Replace` regexes, and nested character classes (BLOOM) are supported.
    - Replaced $O(N^2)$ string-concatenation BPE merging in `bpeTokenizeWithSpans` with `map[bpePair]int`, zero-allocation substring merges, a fast in-place path for short words (`<= 16` runes), and a versioned doubly-linked-list + typed binary min-heap ($O(N \log N)$ with exact left-to-right tie-breaking parity), accelerating full-prompt Gemma 4 BPE encoding **`221×`** (`259 ms → 1.17 ms` for 4,464 chars). Added `TestBPEHeapMatchesBruteForceAndLongInput`.

- 2026/12/23:
  - `models/transformer`, `benchmarks/generate`:
    - Added explicit compute-dtype and KV-cache-dtype overrides (`Model.WithDType`, `Model.WithKVCacheDType`, `DFlashModel.WithDType`, `DFlashModel.WithKVCacheDType`, inherited automatically by `Model.LoadDFlash`) enabling half-precision (`BFloat16`/`Float16`) activations and/or KV caches on quantized GGUF models (aligning normalization weight dtypes with explicit `WithDType` overrides so backend fused `FusedLayerNorm` / sandwich-norm kernels fire while retaining `Float32` internal RMS reduction), and wired `-dtype` and `-kv_dtype` flags into `benchmarks/generate`.
    - Added DFlash / DFlash2 block-diffusion speculative decoding draft model support (`models/transformer/dflash.go`): `DFlashConfig`, `DFlashModel`, `Model.DraftGGUFFiles()`, `SelectDFlashGGUFFile()`, `Model.LoadDFlash()`, `LoadDFlashModel()`, GGUF and SafeTensors weight loading (`DFlashModel.LoadStore`), GoMLX model construction (`DFlashModel.CreateGoMLXModel`) sharing target raw token embeddings and raw LM head (respecting draft-only `logit_scale`/`final_logit_softcapping`), `Model.WithDraftBlockSize()` (expanding local sliding-window KV headroom by `draftBlockSize`), and `Model.ForwardWithHiddenStates()`.
    - Added `-draft` flag (default `"#auto"`, auto-loading a companion `dflash*.gguf` when present; accepts `""`/`"none"`/`"off"` to disable, an explicit `.gguf` filename, or a separate HuggingFace repo ID) and `-draft_block` override to `benchmarks/generate` with DFlash2 speculative block drafting, shared donated-store pre-packed weights (`Store.WithKeepUnusedOnDonate(true)`), zero-copy on-device unsliced `[1, blockSize, D]` hidden-state pass-through into `dflash.Drafter` (eliminating host `sliceHiddenPrefix` D2H+H2D copies on verify steps), parallel target verification with GPU-side greedy `ArgMax` (`draft.VerifyGreedyPreds` / `draft.VerifyTeacherForcedPreds`, checking speculative proposals directly against teacher tokens under `-teacher_forced` while recording exact target parity), and per-position draft acceptance telemetry (`DraftSteps`, `DraftProposed`, `DraftAccepted`, tokens/step, `acc/pos`).
    - Added `Options.DraftNumPredict` and `ShowResponse.Modelfile`/`Parameters`/`Details.Runner`/`Tensors` (`verbose: true`) to `internal/ollamaclient`, `savedFlags.DraftBlock` (`draft_block`) and `savedFlags.OllamaRunner` (`ollama_runner`) to `benchmarks/generate` saved baselines, detecting Ollama draft models across both `llamacpp` (`DRAFT` Modelfile line, defaulting to `-draft_block=5` via `draft_num_predict=4`) and `mlx` (`draft.*` tensors, defaulting to `-draft_block=8`), overridable via `-draft_block=<N>` or disabled via `-draft_block=1` / `-draft=none`, backfilled `"draft_block": 5` on the saved Ollama Muse Glimmer DFlash2 baselines, and defaulted `-draft_block=0` for GoMLX `-model` runs to the `-teacher_forced` baseline's `draft_block` when present.
  - `benchmarks/generate`:
    - Fixed `-ollama_raw` BOS handling for MLX safetensors models (`muse-glimmer-1.5:30b-nvfp4-nodraft`) by setting `bosPrefix: "<|begin_of_text|>"` on Muse Glimmer templates (still automatically stripped for GGUF models where `tokenizer.ggml.add_bos_token` is `true`, so both GGUF and MLX produce identical token counts matching GoMLX).
    - Added 50-example 400 W Ollama MLX NVFP4 nodraft/raw baselines (`ollama-gpu-muse-glimmer-1.5-30b-nvfp4-dolly-raw-nodraft.json` and `ollama-gpu-muse-glimmer-1.5-30b-nvfp4-swebench-raw-nodraft.json`), 11-example CPU-only Q4_K nodraft/raw and DFlash-2 draft baselines (`ollama-cpu-muse-glimmer-1.5-30b-Q4_K-{dolly,swebench}-raw{-nodraft,}.json`), and 50-example 400 W Ollama GPU Q4_K with DFlash-2 draft baselines (`ollama-gpu-muse-glimmer-1.5-30b-Q4_K-dolly-raw.json` and `ollama-gpu-muse-glimmer-1.5-30b-Q4_K-swebench-raw.json`).

- 2026/12/22:
  - `benchmarks/generate`:
    - Added `-warmup` flag (default `1`) to configure how many initial examples are excluded from summary timing averages (replacing the hardcoded 1-example warmup), and recorded `warmup` in `-save` JSON flags.
  - `internal/ollamaclient`, `benchmarks/generate`:
    - Added `ollamaclient.Client.Show` (`/api/show`) and `-ollama_raw` flag to `benchmarks/generate` to send pre-formatted raw prompts (`"raw": true`) with chat-template auto-detection (respecting `tokenizer.ggml.add_bos_token` to avoid double BOS) and matching stop tokens, recording `"ollama_raw"` in `-save` JSON flags.
  - `datasets`, `benchmarks/generate`, `benchmarks/embed`, `benchmarks/image_classification`:
    - Added [`datasets/swebench`](../datasets/swebench) (`package swebench`) with generated Parquet schema (`gen_schema.go`) for `princeton-nlp/SWE-bench_Verified`.
    - Moved pre-generated example dataset schema packages from `examples/{msmarco,dolly,ImageNet21K}` to `datasets/{msmarco,dolly,imagenet21k}` and updated all internal imports and documentation.
    - Added `-dataset` flag (`"dolly"` or `"swebench"`, default `"dolly"`) to `benchmarks/generate`, recorded `dataset` in `-save` JSON flags (and backfilled `"dataset": "dolly"` on existing saved baselines), and validated dataset consistency in `-teacher_forced`.
  - `tokenizers`, `models/transformer`, `benchmarks/generate`:
    - Added best-effort default system prompt extraction from Jinja chat templates: `tokenizers.ReadChatTemplate`, `tokenizers.ExtractDefaultSystemPrompt`, `tokenizers.DefaultSystemPrompt` (with optional `DefaultSystemPromptOptions{Date}` for `strftime_now` date interpolation, `ErrNoChatTemplate`, and `ErrUnsupportedChatTemplate`), plus `transformer.Model.ChatTemplate()` and `transformer.Model.DefaultSystemPrompt()` (falling back to embedded GGUF `tokenizer.chat_template` metadata).
    - Added `-system_prompt` flag (default `"#auto"`, extracting the model's default system prompt when defined; supports `""` to disable or any custom string) to `benchmarks/generate`, recorded `system_prompt` in `-save` JSON flags alongside optional `created_at` (reusing the saved `created_at` date for `#auto` during `-teacher_forced` runs).
  - `models/gguf`, `models/safetensors`, `models/transformer`, `tokenizers/hftokenizer`, `benchmarks/generate`:
    - Added full support for `meta-models/Muse-Glimmer-1.5-30B-GGUF` (INT4 `Q4_K` GGUF) and `meta-models/Muse-Glimmer-1.5-30B-NVFP4` (NVIDIA ModelOpt NVFP4 safetensors):
      - `models/gguf`: excluded auxiliary speculative drafter files (`dflash*`) in `SelectGGUFFile` / `SelectGGUFFileForVariant` and added `"Q4_K"` to `DefaultGGUFQuantPreference`.
      - `tokenizers/hftokenizer`: added `inkling2` GGUF BPE pre-tokenizer (`tokenizer.ggml.pre = "inkling2"`).
      - `models/safetensors`: added `TensorReader.ReadTensorRawBytes` for host-side decoding of quantized scale dtypes such as `F8_E4M3`.
      - `models/transformer`: added ModelOpt NVFP4 loader (`nvfp4.go`) folding `F8_E4M3` block scales and per-tensor `weight_scale_2` into `BFloat16` (or `Float32` under `ForceFloat32`) scales attached as `compute.QuantFP4` (`BlockSize=16`, `PackedDType=Uint4`), plus `muse_glimmer` / `muse-glimmer` config, GGUF metadata (`sliding_window_pattern`, `logit_scale`, `final_logit_softcapping`, `attn_gate.weight` for self-attention, interleaved RoPE on sliding layers / NoPE on global layers), and `ArchitectureMuseGlimmer` wiring.
      - `benchmarks/generate`: added Muse Glimmer chat template (`<|start|>user<|message|>` / `<|eot|><|start|>assistant to=user<|message|>`) and prevented duplicate BOS token insertion when encoding prompt body/suffix segments.

- 2026/12/20:
  - `hub`, `internal/downloader`, `datasets`, `cmd/hubinfo`:
    - Added ModelScope Hub support (`www.modelscope.ai` and `www.modelscope.cn`) to `hub.Repo` via an internal `remoteProvider` abstraction (`hub/provider.go`, `hub/provider_hf.go`, `hub/provider_modelscope.go`), keeping `*hub.Repo` backwards-compatible.
    - Added URI provider prefixes in `hub.New(...)` and `hub.ParseRepoSpecWithProvider(...)`: `ms://` and `modelscope://` (ModelScope International, default `https://www.modelscope.ai`), `ms-cn://` and `modelscope-cn://` (ModelScope China, default `https://www.modelscope.cn`), and `hf://` / `huggingface://` (Hugging Face, default when omitted), plus convenience constructors `hub.NewModelScope`, `hub.NewModelScopeCN`, and `Repo.WithProvider` / `Repo.Provider` / `Repo.Endpoint`.
    - Isolated default cache directories per hub (`~/.cache/huggingface/hub`, `~/.cache/modelscope/hub` or `MODELSCOPE_CACHE`, `~/.cache/modelscope-cn/hub` or `MODELSCOPE_CN_CACHE`) and isolated default credentials (`MODELSCOPE_API_TOKEN` / `MODELSCOPE_SDK_TOKEN` vs `HF_TOKEN`) so international and China ModelScope registries never collide on cached revisions and HF tokens are never sent to ModelScope.
    - Implemented ModelScope `/api/v1/models/{id}` metadata, `/revisions` SHA resolution, `/repo/files` (filtering `"Type": "blob"`), paginated `/api/v1/datasets/{id}/repo/tree`, and SHA-256 metadata fast-path (skipping redundant `HEAD` requests when digests are already in `RepoInfo`).
    - Updated `internal/downloader` to strip `Authorization` headers on cross-host redirects (e.g. LFS CDN/OSS), parse ModelScope JSON error envelopes (`Message`), expose `FetchBytes`, and support provider-specific 401 hints; updated `datasets` to crawl `.parquet` files directly on non-HuggingFace providers and `cmd/hubinfo` to display the provider.
  - `models/transformer`:
    - Fixed order-dependent flake in `TestGGUFQwen35EndToEnd` where `ParamQuantizedMatmul=false` outputs were compared against `ParamQuantizedMatmul=true` `refLogits` instead of a separate `refFloatLogits` reference (failing whenever the `go` backend ran first).

- 2026/12/17:
  - `tokenizers/hftokenizer` (fixes #106):
    - Fixed O(N^2) encoding slowdown in `bertPreTokenizeWithOffsets` and `punctuationPreTokenizeWithOffsets` by ranging directly over string byte offsets instead of recomputing `len(string(runes[:i]))` per rune (also eliminated repeated `len(string(runes[:...]))` and `len(string(r))` allocations in `wordPieceTokenizeWithSpans`, `bpeTokenizeWithSpans`, and `normalizer.go`, and kept byte offsets strictly in bounds on invalid UTF-8).
    - Fixed `wordPieceDecode` to preserve the `"##"` continuing-subword prefix on the first token (`i == 0`), matching HuggingFace `tokenizers`' `WordPiece` decoder; updated `defaultDecode` (used when `"decoder": null`) to join tokens with spaces instead of stripping `"##"`.
    - Added untagged `Model.Type` inference during `Model.UnmarshalJSON` (matching HuggingFace `tokenizers`' `ModelUntagged` rules for `BPE`, `WordPiece`, `WordLevel`, and `Unigram`), fixing older `tokenizer.json` files without `"type"` such as `google-bert/bert-base-uncased`, `distilbert/distilbert-base-uncased`, and `distilgpt2`; added explicit `WordLevel` support and error validation in `NewFromStruct` for missing/unsupported model types.

## v0.4.53 - 2026-12-17

## Unreleased

- 2026/12/16:
  - `benchmarks/image_classification`:
    - Materialized `-preload` batches directly into shared host/device buffers via `Tensor.MaterializeOnDevice(backend, true, 0)` when `backend.HasSharedBuffers()` is true, eliminating one-time per-batch shared-buffer allocation/copy overhead during the first timed pass (and reducing peak RSS).
    - Changed `-warmup` from a boolean flag to an integer count defaulting to `5` (cycling across preloaded batches when `-preload` is set, reporting both total warmup time and the first/JIT batch time; `0` disables warmup).
    - Added `-dtype` flag (also supported via inline `-model=<repo>:<dtype>` syntax) to select a model's data type / quantization version (`f32`, `f16`, `bf16`, `fp8`, `q8`/`quantized`, `int8`, `uint8`, `q4f16`, `q4`, `int4`, `uint4`, `bnb4`, etc., case-insensitive with common aliases). Repositories with a single loadable version still auto-select, while repositories providing multiple versions now print all recognized versions (with format, file path, and size) and exit with an error if neither `-dtype` nor `-onnx_file` is given.
    - Added optional `-save_onnx=<path>` flag to export the compiled GoMLX classification graph as an `.onnx` model via `model/onnx.SaveToFile` (with a dynamic `batch` dimension when `-dynamic` is enabled and supported by the backend; requires `-tags=onnx` and `GOMLX_BACKEND=onnx`).
    - Called `DonateStore()` on `classifyExec` (after optional `-save_onnx` export) and on parity-check executors so backends with `PreferConstantsForVariables` (such as `"onnx"`, enabling ORT weight pre-packing, NCHWc transforms, and Conv/activation fusions) or `SharedConstants` (`"go"`) embed model weights directly as constants without extra copies.

## v0.4.52 - 2026-12-15

## Unreleased

- 2026/12/15:
  - `models/image/classify`:
    - Added HuggingFace SafeTensors image classification model support for **ViT / DeiT** (`ViTForImageClassification`, using `nn.Dense`, `nn.LayerNorm`, and `nn.FusedScaledDotProductAttention`) and **ResNet** (`ResNetForImageClassification`, with load-time Conv2d+BatchNorm2d folding), plus polymorphic `preprocessor_config.json` parsing and fast CPU RGB resizing/cropping/normalization (`PreprocessImage`).
  - `benchmarks/image_classification`:
    - Added ImageNet-21K image classification benchmark CLI supporting both SafeTensors (`models/image/classify`) and ONNX (`onnx-gomlx`) vision models, parallel GoMLX preprocessing (`dataset.ParallelMapOnHost` + host batching + `dataset.Buffer`), full in-memory preloading (`-preload` or `-buffer >= totalBatches` / `-buffer=-1`), streaming disk caching (`-cache_dir`) for large datasets, `ArgMax`-only device-to-host synchronization, optional `-show=N` predictions, optional `-test_backend` parity checks, and standard GoMLX profiling/settings flags.
    - Added automatic fallback from SafeTensors to `.onnx` when a repo contains an unsupported SafeTensors architecture alongside an ONNX export, and fixed batch counting and parity diffing for higher-rank (e.g. 4D segmentation/detection) outputs.
  - `examples/ImageNet21K`:
    - Added ImageNet-21K (`gmongaras/Imagenet21K`) Parquet dataset library/demo with generated `Record` schema (`gen_schema.go`), `Record.DecodeImage()` helper, streaming `TestBrowse` sample test (reads only the first shard lazily), and `README.md`.
  - `datasets`, `cmd/generate_dataset_structs`:
    - Updated Parquet struct codegen (`datasets/codegen.go`) to distinguish raw binary `ByteArray` columns (`[]byte`, e.g., embedded PNG/JPEG bytes) from UTF-8 string columns (`string`) via Parquet logical/converted types.
    - Added `Dataset.GenerateGoStructWithRoot` so `generate_dataset_structs -root-struct` is honored even when fetching directly via the datasets-server API without a pre-cached Parquet file.

## v0.4.51 - 2026-12-14

## Unreleased

- 2026/12/14:
  - `models/{transformer,sam2,timestral,tts/vits}`:
    - Added opt-in GoMLX profiling annotation scopes (`scope.PushProfileScope` / `g.PushAnnotationScope`) when `g.AnnotationsEnabled()` is true (zero overhead when disabled).
  - `benchmarks/{embed,generate,tts}`:
    - Wired standard GoMLX profiling CLI flags (`commandline.CreateProfileFlags()`: `-profile`, `-profile_output`, `-profile_format`, `-profile_view`, `-profile_warmup`, `-profile_steps`, `-profile_serve`) across all benchmarks (renamed legacy `:6060` HTTP pprof toggle in `benchmarks/embed` to `-pprof_http`).

## v0.4.50 - 2026-12-13

## Unreleased

- 2026/12/08:
  - `models/audio`, `tokenizers/vits`, `models/tts`, `models/tts/vits`:
    - Added pure-Go Text-to-Speech (TTS) support starting with the **VITS** (*Variational Inference with adversarial learning for end-to-end Text-to-Speech*) architecture and Meta AI's per-language **MMS-TTS** checkpoints (`facebook/mms-tts-eng` and `facebook/mms-tts-<iso639-3>`).
    - Added `models/audio` (zero GoMLX/CGo dependency) for float32 audio clips, 16-bit PCM / 32-bit IEEE float WAV encoding & decoding (`WriteWAV`, `SaveWAV`, `WriteWAVFloat32`, `ReadWAV`), and silence-padded concatenation (`Concat`).
    - Added pure-Go `tokenizers/vits` implementing Hugging Face `VitsTokenizer` (registered in `tokenizers.New` with `vocab.json` pre-fetching, casing normalization, character filtering, Romanian `ț→ţ`, `add_blank` token `0` interspersing, and pluggable `Romanizer` / `Phonemizer` interfaces).
    - Added `models/tts/vits` implementing a two-stage GoMLX `ChannelsLast` computation graph (Stage 1: relative-position Transformer `VitsTextEncoder` + stochastic/deterministic duration predictor with branchless inverse Rational Quadratic Spline; host alignment bridge with direct prior expansion so Stage 2 static TwoBits bucketing depends only on `melLen`; Stage 2: prior sampling + inverse WaveNet normalizing flow + HiFi-GAN decoder via `ConvGeneral` `InputDilationPerAxis`), with inference-only SafeTensors loading, load-time weight-norm folding, `WithDynamicAxes` dynamic-shape execution for native dynamic backends, and `PreferConstantsForVariables || SharedConstants` store configuration.
    - Added high-level `models/tts` facade (`NewSynthesizer`, `RepoMMSEng`, `RepoMMS`, automatic sentence/paragraph chunking with opt-out, streaming `IterChunks`, and `models/tts/README.md` with Go vs. Python `transformers` comparison).
  - `modeltests`:
    - Added `tts` family parity harness (`modeltests/tts_test.go`), Python reference generator (`modeltests/internal/generators/python/gen_tts.py`), and golden reference testdata for `facebook/mms-tts-eng` (`modeltests/testdata/facebook-mms-tts-eng/`), verified against PyTorch / Hugging Face `transformers` (`cosine = 1.000000` on `go` and `cuda:tf32=false`, `0.999999` on `xla:cpu`, `0.997+` on TF32 `cuda` and `xla:cuda`).
  - `benchmarks/tts`:
    - Added Text-to-Speech benchmark and CLI speech player (`benchmarks/tts`) defaulting to the opening three paragraphs of *Alice's Adventures in Wonderland*, reporting post-compilation wall time, audio duration, RTF / `× realtime`, and `MaxRSS`, with `-output=<file>` (including `-output=-` for stdout WAV streaming over SSH), `-audio` (zero-CGo cross-platform playback on Linux/macOS/Windows with parallelized synthesis & playback, `PULSE_SERVER`-aware `paplay` selection, and implicit `-quiet`), `-lang`, and `-seed=555`.
  - `docs/TextToSpeech.md`, `README.md`, `benchmarks/README.md`:
    - Added TTS architecture design & verification guide (with acronym glossary) and linked `models/tts/README.md` and `benchmarks/tts` from top-level documentation.

## v0.4.49 - 2026-12-08

## v0.4.48 - 2026-12-07

## Unreleased

- 2026/12/06:
  - `benchmarks/generate`:
    - Added ONNX GenAI model support (reading `genai_config.json` alongside standard HuggingFace `tokenizer.json` / `tokenizer_config.json`, downloading sibling `.onnx.data` external weights, and executing prefill + incremental KV-cached decode via `onnx-gomlx` in both `past_present_share_buffer` and growing KV-cache modes).
    - Added direct ONNX Runtime benchmarking flags (`-ort`, `-ort_ep=cuda|cpu`, `-ort_lib`) using an internal `dlopen`-based C API wrapper (`benchmarks/generate/internal/ort`) with GPU `IoBinding` and `past_present_share_buffer`, saving/loading ORT baselines in the same `savedBenchmark` JSON format as Ollama (`-save` / `-teacher_forced`), plus initial saved baseline `benchmarks/generate/saved/ort-gpu-qwen3-4b-int4.json`.
  - `benchmarks`:
    - Consolidated `examples/msmarco/benchmark_embed` and `examples/dolly/benchmark_generate` into a single `benchmarks/` Go sub-module (`benchmarks/embed` and `benchmarks/generate`) so both benchmarks can link `github.com/gomlx/onnx-gomlx` without pulling ONNX dependencies into the root `go-huggingface` module or dataset example packages (`examples/msmarco`, `examples/dolly`).
    - Updated CI (`.github/workflows/linux_amd64_tests.yaml`) and documentation (`README.md`, `benchmarks/README.md`, `examples/{msmarco,dolly}/README.md`, `.agents/AGENTS.md`).

## v0.4.47 - 2026-12-06

## v0.4.46 - 2026-12-05

## Unreleased

- 2026/12/04:
  - `examples/dolly/benchmark_generate`:
    - Added TwoBits prompt bucketing (`support.TwoBitBucketLen`, right-padded with `SeqLen` passed to `hfModel.Forward`) on backends without dynamic shape support (such as `xla:cuda`) to bound the number of compiled prefill graphs, and unified both free-running and `-teacher_forced` generation onto the same cached executor path.
    - Discounted JIT compilation time from `TTFT`, `decode`, `decodeCPUTime`, and `total` timings by explicitly compiling unseen input shapes via `Exec.Compile` outside timed regions (including any mid-decode KV cache growth), reporting total JIT compile duration and compiled graph count in per-example stats, summary output, and `-save` JSON.
    - Printed live in-place progress (`\r- Generating example %d/%d...`) in `-quiet` mode for both GoMLX and Ollama runs, clearing the line before printing the summary.

## v0.4.45 - 2026-12-04

## v0.4.44 - 2026-12-01

## Unreleased

- 2026/12/03:
  - `modeltests`, `docs/ModelTests.md`, `README.md`:
    - Extended `modeltests/internal/generators/yzma` with `-task=generate` (using `llama.Decode` + `llama.GetLogitsIth`, clearing SSM/KV memory between prompts, and filtering special tokens against GGUF header metadata) to generate golden reference specs for GGUF generative LLMs.
    - Added `qwen3.5-4b-gguf` (`unsloth/Qwen3.5-4B-GGUF`, `Q4_0` variant) to `modeltests/testdata/qwen3.5-4b-gguf/spec.json` and `docs/ModelTests.md`.
    - Updated `README.md` Overview section: replaced per-model example links with a **Models Known to Work** list and added a **How To Specify A Model** sub-section documenting `<owner>/<repo>[@<revision>][:<variant>]`.
  - `examples/dolly/benchmark_generate`:
    - Renamed `examples/dolly/browse` to `examples/dolly/benchmark_generate` and updated documentation references.
  - `examples/msmarco/benchmark_embed`:
    - Added `-mmap` flag (default `false`, matching `examples/dolly/benchmark_generate`) to toggle memory-mapped file I/O via `Model.WithMMap` when loading safetensors weights, avoiding inflating `MaxRSS` by default.
    - Disabled printing the metrics table for the warmup run (printing only duration and unique shape count instead), since warmup skips duplicate shapes and its counts/speeds are not comparable to the benchmark run.
  - `models/transformer`, `tokenizers/hftokenizer`:
    - Added full Qwen3.5 (`general.architecture = "qwen35"`) GGUF model support in `models/transformer`:
      - Extracted `attention.key_length` (`HeadDim`), `rope.dimension_count` (partial RoPE `PartialRotaryFactor`), `full_attention_interval`, and `ssm.*` (`conv_kernel`, `state_size`, `group_count`, `time_step_rank`, `inner_size`) metadata in `applyGGUFMetadata`, and recognized `"qwen35"` in `CreateGoMLXModel` and `detectCausalMask`.
      - Kept `blk.{N}.attn_qkv.{weight,bias}` fused as `linear_attn/in_proj_qkv` on Gated DeltaNet layers (instead of splitting 3-ways as BERT QKV), mapped `attn_gate`, `ssm_alpha`, `ssm_beta`, `ssm_out`, `ssm_conv1d`, `ssm_a`, `ssm_dt.bias`, and `ssm_norm`, reshaped 2D `ssm_conv1d.weight` (`[convDim, K]`) to `[convDim, 1, K]`, and converted llama.cpp's `ssm_a` (`-exp(A_log)`) back to `A_log` (`log(-ssm_a)`).
      - Configured `RMSNormOffset(0.0)` (since llama.cpp bakes the `+1.0` zero-centered RMSNorm offset into GGUF norm weights) and `WithLinearTiledKVHeads(true)` (matching llama.cpp's tiled V-head layout without dequantizing weights) for GGUF Qwen3.5 models.
    - Added `qwen35` and `qwen2` pre-tokenizer (`Split` + `ByteLevel(use_regex=false)` + `NFC` normalizer) handling in `hftokenizer.NewFromGGUF` for `tokenizer.ggml.pre`, matching HuggingFace `tokenizer.json` identically.
    - Added unit tests (`TestGGUFQwen35EndToEnd`, `TestGGUFQwen35RealParity`, `TestNewFromGGUF_Qwen35PreTokenizer`).
  - `hub`, `models/gguf`, `models/transformer`, `cmd/hubinfo`, `examples/msmarco/benchmark_embed`:
    - Added inline `<owner>/<repo>[@<revision>][:<variant>]` repository spec parsing via `hub.ParseRepoSpec` and `hub.New` (e.g., `unsloth/Qwen3.5-4B-GGUF:Q4_K_M` or `unsloth/Qwen3.5-4B-GGUF@main:UD-Q4_K_XL`), exposing `Repo.Revision()`, `Repo.Variant()`, and `Repo.WithVariant(...)` while keeping `Repo.ID` and cache layout unchanged.
    - Added `gguf.SelectGGUFFileForVariant` (matching exact path, basename, parent directory, or delimited quantization tag while excluding `mmproj*` unless explicitly requested, with actionable errors on missing/ambiguous matches) and wired `gguf.Model.Load` and `transformer.LoadModel` to honor `repo.Variant()`.
    - Updated `cmd/hubinfo` to display `Revision` (when non-`main`) and `Variant` (when set).
    - Removed `-gguf_file` from `examples/msmarco/benchmark_embed` in favor of passing `:<variant>` inline in `-model`.
  - `examples/dolly/browse`:
    - Added `-save=<file>` flag to save generated responses, per-example timings/speeds (indexed by 1-based example number), warm summary stats, and CLI flags to a JSON file.
    - Added `-teacher_forced=<saved_file>` flag to force GoMLX KV-cache generation to follow saved reference tokens for apples-to-apples performance benchmarking across backends while tracking exact sentence and token match counts, displaying saved baseline stats in the summary, and emitting warnings on `-prompt_tokens`/`-gen_tokens` mismatches or uncovered `-n`/`-ex` examples.

- 2026/12/01:
  - `modeltests`, `docs/ModelTests.md`:
    - Added optional `-warmup` / `-warmup=N` flag to run `N` untimed warmup passes (default `1` when `-warmup` is passed without a value) before each timed inference execution (embeddings, prefill logits, teacher-forced KV generation, and time-series) and display a `Warmup` column alongside warmed-up `Infer` timings in the summary table for fair cross-backend comparisons (e.g., `xla:cuda` vs. `cuda`).
  - `examples/dolly/browse`:
    - Added `-quiet` flag to suppress per-example output and print only the final summary averages.

## v0.4.43 - 2026-11-30

- 2026/11/30:
  - `tokenizers/hftokenizer` (#94):
    - Updated `ByteLevel` pre-tokenization with `use_regex: true` (`byteLevelPreTokenizeWithOffsets`) to split input using HuggingFace's GPT-2 regex (`'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`, with Unicode `White_Space` and `\s+(?!\S)` lookahead emulation) before byte remapping, preventing BPE merges across letter/number/punctuation/contraction boundaries while preserving no-split behavior when `use_regex: false`.
  - `modeltests`, `docs/ModelTests.md`:
    - Switched `kvcache_parity` to teacher-forced multi-step logit parity (single-pass causal naive forward vs. KV-cache prefill + forced single-token decode steps), asserting full-vocabulary cosine similarity, max abs diff, and top-1 agreement whenever logit margin exceeds `top1_margin_tolerance`.
    - Replaced free-running `greedy_generate` with `teacher_forced_generate`, feeding each golden `greedy_token_ids[k-1]` into step `k` and asserting both per-step logit gap (`max(logits) - logits[wantID] <= 2 * logit_max_abs_diff`) and minimum exact top-1 match count, preventing 1-ULP BFloat16 near-ties from cascading across subsequent tokens.
    - Documented teacher-forced verification methodology in `docs/ModelTests.md`.
  - `tokenizers/hftokenizer` (#91):
    - Fixed `ByteLevel` pre-tokenizer offset tracking (`byteLevelPreTokenizeWithOffsets` and `byteLevelEncodeNoSplit`) so every UTF-8 byte of GPT-2 mapped characters (such as 2-byte `Ġ`, `Ċ`, and multi-byte UTF-8 characters) maps back to the original byte span instead of falling back to remapped byte lengths that shifted spans and exceeded input bounds. Also preserved the segment's starting offset when `add_prefix_space` prepends a space after an added token.
    - Implemented `trim_offsets` and `add_prefix_space` support in `RobertaProcessing`, `ByteLevel`, and `Sequence` post-processors (matching HuggingFace `tokenizers`' `byte_level::process_offsets`), and applied post-processor offset trimming in `EncodeWithAnnotations` even when `AddSpecialTokens` is `false`.
  - `tokenizers/hftokenizer` (#90):
    - Fixed `BertNormalizer` `clean_text` character filtering to drop Unicode General Category Other (`Cc`, `Cf`, `Co`) except `\t`/`\n`/`\r` via `isUnicodeOther` / `isBertControl`, matching Hugging Face `tokenizers` (`unicode_categories::is_other`) so format characters such as soft hyphen (`U+00AD`), zero-width space (`U+200B`), and left-to-right mark (`U+200E`) are stripped instead of producing `[UNK]`.
    - Fixed `BertNormalizer` parity bugs: respected `n.CleanText` in `applyBertNormalizerWithOffsets`, removed unconditional/duplicate CJK space padding from `cleanText`, and expanded `isWhitespace` from `unicode.Zs` to `unicode.Z` so `U+2028` (`Zl`) and `U+2029` (`Zp`) normalize to `' '`.

## v0.4.42 - 2026-11-29

- 2026/11/28:
  - `models/gguf` (GHSA-v8r9-hqm6-68cf):
    - Hardened GGUF parsing and tensor reading against attacker-controlled dimensions, counts, lengths, offsets, and alignments so invalid files fail eagerly with an error instead of panicking (`makeslice: len out of range` / `shapes.Make`) or triggering unbounded allocations:
      - Checked `kvCount`, `tensorCount`, string lengths, and numeric/bool/string array counts against remaining file bytes before allocating in `gguf.Open`, capped eager slice preallocation, and validated `general.alignment` against negative/oversized values and `int64` overflow.
      - Added overflow-checked element and byte-size validation (`checkedNumElements`, `checkedNumBytes`, `validateTensorShapeAndLimits`, `validateTensorInFile`) rejecting zero/excessive ranks, dimensions exceeding `math.MaxInt`, element-count or byte-size overflow, quantized innermost dimensions not divisible by `BlockSize`, raw/dequantized sizes exceeding platform allocation limits (`64 GiB` / `math.MaxInt`), and tensor spans exceeding the file's data section both eagerly in `gguf.Open` and defensively before any allocation in `Reader.ReadTensor`, `Reader.ReadTensorRaw`, `Reader.ReadTensorBytes`, and `readQuantizedTensor`.
      - Updated `TensorInfo.NumElements` and `TensorInfo.NumBytes` to check for `uint64`/`int64` multiplication overflow using `math/bits.Mul64`.
      - Added regression tests in `models/gguf/limits_test.go`.
  - `models/safetensors`:
    - Applied equivalent eager and defense-in-depth limit checks to safetensors header parsing and tensor reading:
      - Validated file size (`>= 8` bytes) and `headerSize` (`> 0`, `<= 100 MiB`, and `<= fileSize - 8`) before allocating the JSON header buffer in `parseHeaderFromReaderWithSize`, and capped sharded index file reads in `Model.LoadShardedModel`.
      - Rejected `"INVALID"` / `"InvalidDType"` in `dtypeToGoMLX` (preventing panics in `DType.GoType()`), and added rank (`<= 64`), non-negative dimension, element-count/byte-size overflow, and allocation-limit (`64 GiB` / `math.MaxInt`) checks in `TensorMetadata.GoMLXShape()` and eagerly during header parsing in `validateTensorMetadata`.
      - Fixed `resolveTensorRange` (used by `TensorReader.ReadTensor`, `TensorReader.IterTensors`, and `IterTensorsFromRepoWithMMap`) to validate relative `data_offsets` against `[0, dataSize - dataOffset]` without `int64` overflow (preventing negative relative offsets from reading header bytes), and opened the file once in `Model.NewTensorReader`.
      - Added regression tests in `models/safetensors/limits_test.go`.

- 2026/11/26:
  - `modeltests`, `docs/ModelTests.md`:
    - Added unified, opt-in end-to-end model parity test suite under `modeltests/` (disabled by default; enable via `-modeltests` or `GOMLX_MODELTESTS=1`), supporting multi-backend matrix testing (`-backends="go:ops_sequential;xla:cpu;..."`), size tier filtering (`-max_tier`), cache-only runs (`-cached_only`), tag filtering (`-tag`), GoMLX store settings (`-set`), and per-model peak memory reporting (Linux `/proc/self/clear_refs` `VmHWM` reset + portable RSS sampler + summary table).
    - Added harnesses for Transformer models (`transformer_test.go`: tokenizer `Encode`/`Decode` + special token parity, unloaded-variable hygiene, single + padded-batch sentence embeddings, prefill top-K logits, KV-cache vs naive rollout parity, and `temperature=0` greedy generation) and Time-Series models (`timeseries_test.go`).
    - Added shared reference corpora (`modeltests/testdata/reference_sentences.json` and `reference_prompts.json`) and reference golden generators under `modeltests/internal/generators/`: Python/PyTorch (`gen_embeddings.py`, `gen_generate.py` with PEP 723 metadata) and Go/`yzma` (`llama.cpp`, isolated in its own `go.mod` with `-all_quants` and authentic `llama.Tokenize`/`llama.Detokenize`).
    - Populated golden test specs & `.f32` reference data for `BAAI/bge-small-en-v1.5`, `sentence-transformers/all-MiniLM-L6-v2`, `ChristianAzinn/bge-base-en-v1.5-gguf` (`Q4_0`), `second-state/All-MiniLM-L6-v2-Embedding-GGUF` (all 13 quantizations), `tencent/KaLM-Embedding-Gemma3-12B-2511`, `Qwen/Qwen3.5-4B`, `google/gemma-4-E4B-it`, and `mistralai/Timestral-{28M,123M}`.
    - Documented the architecture, flags, and TDD new-model workflow in `docs/ModelTests.md`.
  - `tokenizers/hftokenizer`:
    - Added `Decoder.Cleanup` (`"cleanup": true` in `tokenizer.json`) support to `wordPieceDecode` matching HuggingFace `tokenizers`' WordPiece punctuation/contraction cleanup.
    - Added `PreTokenizer.UseRegex` (`use_regex: false` in `ByteLevel` pre-tokenizers) and `\s+(?!\S)` negative-lookahead emulation in `Split` pre-tokenizers (`findSplitMatches` / `byteLevelEncodeNoSplit`), fixing GPT-2/Qwen/Llama-3 multi-space indentation tokenization (e.g., `Qwen/Qwen3.5-4B`).
    - Fixed `resolveSpecialTokens` to check both `added_tokens` and `model.vocab` for special tokens configured in `tokenizer_config.json` (fixing `SpecialTokenID(TokPad)` on Qwen3.5) and to fall back to `<mask>`/`[MASK]` entries in `added_tokens` even when marked `special: false` (matching Python `AutoTokenizer` on Gemma 3).
  - `examples`, `internal`:
    - Removed redundant parity tests and legacy golden `.txt` files from `examples/{BAAI-bge-small-en-v1.5,minilm-l6-v2-gguf,kalmgemma3,timestral}` (preserving helper packages and runnable demos), removed superseded `internal/testing/` and `internal/py/{embed_sentence,tokenize_bge}.py`, and updated example READMEs to reference `modeltests/`.

- 2026/11/25:
  - `models/transformer`:
    - Added Qwen3.5 (`model_type: "qwen3_5"` / `"qwen3_5_text"`) model support for both sentence embedding and autoregressive text generation:
      - Extended `Config` with Qwen3.5 hybrid Gated DeltaNet parameters (`attn_output_gate`, `full_attention_interval`, `linear_conv_kernel_dim`, `linear_key_head_dim`, `linear_value_head_dim`, `linear_num_key_heads`, `linear_num_value_heads`, `mamba_ssm_dtype`, `tie_word_embeddings`) and updated `Config.UnmarshalJSON` to parse both flat `rope_parameters` objects (Qwen3.5) and per-layer-type `rope_parameters` maps (Gemma 4).
      - Mapped `layers.{N}.linear_attn.*` safetensors weights (`in_proj_qkv`, `in_proj_z`, `in_proj_b`, `in_proj_a`, `out_proj`, `conv1d.weight`, `A_log`, `dt_bias`, `norm.weight`) and untied `lm_head.weight`, while cleanly skipping `model.visual.*` and `mtp.*` tensors.
      - Configured `mltransformer.ArchitectureQwen35`, `mltransformer.LinearLayer` layer types, zero-centered RMSNorm (`RMSNormOffset = 1.0`), gated attention output, and standard partial RoPE (`partial_rotary_factor`) in `CreateGoMLXModel`, and added `qwen3_5` / `qwen3_5_text` to `detectCausalMask`.
      - Added unit tests (`TestQwen35ConfigAndTensorMapping`) verifying Qwen3.5 config/tensor mapping and Gemma 4 nested `rope_parameters` backwards compatibility.

## v0.4.41 - 2026/11/24

- 2026/11/24:
  - `tokenizers/hftokenizer`:
    - Unigram tokenization picks the best-scoring split with Viterbi over the vocab scores, matching HuggingFace `tokenizers` (e.g. `Munich` → `▁`+`Munich` with deberta-v3 / GLiNER, previously greedy `▁Munic`+`h`).
    - Unknown characters score `min_score - 10`, consecutive unknowns fuse into one token, and `byte_fallback` emits `<0xXX>` tokens.
    - `Model` gains `Scores` and `UnkID`; GGUF Unigram tokenizers pass `tokenizer.ggml.scores` through.
    - `model.unk_id` takes precedence over an `[UNK]`/`<unk>` added token; Viterbi steps over rune boundaries only.
    - Metaspace pre-tokenization maps every byte of `▁` to the space it replaces, so token spans match HuggingFace offsets (`hello world` → `{0 5}`, `{5 11}`).
    - A prepended Metaspace `▁` takes the offset of the first character, so segments after an added token keep their start offset.
    - Added `unigram_test.go` with ids generated by `internal/py/unigram_parity.py`, `NewFromGGUF` Unigram and `unk_id` tests, plus a network parity test skipped under `-short`.

## v0.4.40 - 2026/11/21

## v0.4.39 - 2026/11/19

## v0.4.38 - 2026/11/17

## v0.4.37 - 2026/11/16

- 2026/11/16:
  - `models/gguf`:
    - Stored `TensorInfo` and `KeyValue` by value in `File.tensorByName` (`map[string]TensorInfo`) and `File.kvByKey` (`map[string]KeyValue`) instead of pointers into `File.TensorInfos` / `File.KeyValues`, fixing `GetTensorInfo` returning mismatched entries after `slices.SortFunc(file.TensorInfos, ...)` reordered the slice (GHSA-372p-cjj6-v33v).
    - Added `TestTensorInfoLookupWithUnsortedOffsets` regression test in `models/gguf/gguf_test.go`.

## v0.4.36, v0.4.35 - 2026/11/15

- 2026/11/15:
  - `models/transformer`:
    - Added native half-precision (`Float16` / `BFloat16`) support for unquantized half-precision GGUF models in `ggufDTypes()`, `loadStoreGGUF`, `loadSplitGGUFQKV`, and `CreateGoMLXModel`: preserves half-precision weights and split QKV tensors natively while configuring `tm.WithNormDType(normDType)` when GGUF normalization parameters are `Float32` (as in llama.cpp `F16`/`BF16` exports); quantized GGUFs continue to use `Float32` with `QuantGGML` weights.
    - Added `Model.WithForceFloat32(force bool) *Model` and `Model.ForceFloat32() bool` to force `Float32` weights and execution (converting `Float16`/`BFloat16` tensors on load) for both GGUF and Safetensors models on backends without half-precision support.
    - Promoted `Float16`/`BFloat16` hidden states and embeddings to `Float32` inside `normalizeEmbeddings` and `ApplySentencePooling` (`PoolingModeMeanTokens`) before squaring/reducing/`1e-12` epsilon clamping, casting back to the input dtype.
  - `examples/msmarco/benchmark_embed`, `examples/timestral`:
    - Added `-force_f32` flag to `examples/msmarco/benchmark_embed` to force `Float32` weights and execution via `Model.WithForceFloat32`.
    - Renamed `examples/timestral`'s `-force_float32` flag to `-force_f32` for consistency across examples.

## v0.4.34, v0.4.33 - 2026/11/14

- 2026/11/13:
  - `tokenizers/bucket`, `examples/msmarco/benchmark_embed`:
    - Added `Bucketizer.Unpadded()` (and a direct zero-copy fast path in `Bucketizer.Run` when `BatchSize == 1 && SentenceLength == len(ids)`) to stream individual unpadded sentences with parallel tokenization.
    - Updated `examples/msmarco/benchmark_embed` so that when `-bucket <= 0` and `-dynamic=true` (on backends supporting dynamic shapes), sentences are embedded without any padding (`bkt.Unpadded()`, `seqLen == nil`, and `WithDynamicAxes([]string{"", "seq_len"})` keeping `batchSize=1` static and `seq_len` dynamic).
  - `examples/msmarco/benchmark_embed`, `examples/minilm-l6-v2-gguf`:
    - Added `Max RSS Mem` row (`syscall.Getrusage`) to the benchmark speed summary table (`ReportSpeed`).
    - Added `-set` hyperparameter flag (`commandline.CreateSettingsFlag`, pre-populated with `layers.ParamQuantizedMatmul: true`) to both `benchmark_embed` and `minilm-l6-v2-gguf` tests.

- 2026/11/12:
  - `models/transformer`, `models/gguf`, `tokenizers/hftokenizer` (documented in `docs/GGUF-models.md`):
    - Added end-to-end GGUF Transformer model support in `models/transformer`: auto-detects `.gguf` repositories (with or without `config.json` / `tokenizer.json` / `modules.json`), maps GGUF metadata (`general.architecture`, `<arch>.*`, `<arch>.pooling_type`, `<arch>.attention.causal`) and tensor names (`token_embd`, `position_embd`, `token_types`, `blk.{N}.*`, including split and fused `attn_qkv`) to GoMLX scopes, keeps 2D GGML quantized weights (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `IQ4_NL`, `Q2_K`–`Q6_K`, `Q8_K`) in native compressed `Uint8` block layout with `model.Quantization` metadata for `nn.QuantizedDense` / `nn.QuantizedGather`, and exposes `IsGGUF()`, `GGUFFile()`, `GGUFFiles()`, `WithGGUFFile()`, and `WithApproximateGelu()`.
    - Added pure-Go embedded GGUF tokenizer builder `hftokenizer.NewFromGGUF` (`GGUFTokenizerParams`, `gguf.File.TokenizerParams`, `gguf.File.LoadTokenizer`) supporting BERT WordPiece (including `llama.cpp`'s PhantomSpace `\u2581` token convention), GPT-2 ByteLevel BPE, and LLaMA/SentencePiece Unigram vocabularies without external dependencies.
    - Mapped `TensorTypeQ4_1`, `TensorTypeQ5_0`, `TensorTypeQ5_1`, and `TensorTypeQ8_K` in `gguf.TensorType.ToGGMLQuantType()`, and added `gguf.SelectGGUFFile` (defaulting to `Q4_K_M`-first community preference order) and `gguf.Model.WithFile()`.
  - `examples/minilm-l6-v2-gguf`, `examples/msmarco/benchmark_embed`:
    - Added `examples/minilm-l6-v2-gguf` testing `second-state/All-MiniLM-L6-v2-Embedding-GGUF` (`all-MiniLM-L6-v2-Q4_K_M.gguf`) against materialized `llama.cpp` reference embeddings (`cosine_similarity > 0.9997`).
    - Added GGUF model support, `-gguf_file`, and `-approx_gelu` flags to `examples/msmarco/benchmark_embed`.

## v0.4.32, v0.4.31 - 2026/11/11

- 2026/11/11:
  - `hub`, `datasets`:
    - Improved download progress output in `Repo.DownloadFilesCtx` and `Dataset.DownloadCtx` to display repository context (`Hugging Face repo "<id>":` / `Hugging Face dataset "<id>":`), active file index (`- Downloading file 1/3 ... (<downloaded> / <total>)`), and completion summary (`- Downloaded 3/3 files (<total>)`), printing nothing when all files are already cached.
    - Resolved file headers upfront in `Repo.DownloadFilesCtx` before starting transfers so total file counts and total byte sizes are known immediately, fixed unsynchronized progress counter updates, avoided creating empty snapshot subdirectories on failed/404 requests, used `int64` for `fileMetadata.Size`, and honored `Repo.WithProgressBar` (defaulting to `true`, plus added `Repo.ProgressBar()` and `Dataset.WithProgressBar()`).
  - `models/safetensors`, `models/gguf`, `models/transformer`, `tokenizers`:
    - Batched multi-file downloads (`Repo.DownloadFiles` / `Repo.FetchFiles`) in `safetensors.IterTensorsFromRepoWithMMap`, `safetensors.Model.LoadSingleFileModel`, `safetensors.Model.IterSafetensors`, `safetensors.Model.IterTensors`, `gguf.Model.loadFiles`, `transformer.LoadModel`, `transformer.Model.SaveConfigs`, and `tokenizers.New`, and checked `Repo.HasFile` before reading optional configuration/index files so multi-shard models download in parallel with a single unified progress counter instead of repeated `0/1` messages.
  - `models/transformer`:
    - Added Gemma 2 (`model_type: "gemma2"`) configuration support in `Config` and `Model.CreateGoMLXModel`: mapped `gemma2` (and `gemma`) to `ArchitectureGemma` (without Q/K RMSNorm), parsed `attn_logit_softcapping` and `query_pre_attn_scalar`, fell back to `hidden_act` when `hidden_activation` is unset, and populated alternating `sliding_attention` / `full_attention` `LayerTypes` when `sliding_window > 0` and `layer_types` is omitted.
    - Matched Python `sentence-transformers` default pooling when `PoolingConfig` / `modules.json` is absent (`SentenceEmbeddingGraph`, `SentenceEmbeddingFromLastHiddenState`, and `ApplySentencePooling`): default to last-token pooling when `Model.UseCausalMask()` is true, and mean pooling otherwise; also clamped `lastTokenIdx` to `>= 0` so batch-padded empty rows (`seqLen == 0`) stay in bounds.
  - `models/safetensors`:
    - Fixed `iterFromRepoDownload` to read the safetensors header directly from the opened local file (`parseHeaderFromReader`) instead of passing an absolute OS cache path to `Model.parseHeader`, avoiding a spurious `Repo.Open` 404 request on remote repositories.

## v0.4.30, v0.4.29, v0.4.28 - 2026/11/10

## v0.4.27 - 2026/11/08

- 2026/11/08:
  - `models/timestral`, `examples/timestral`:
    - Added `Model.WithForceFloat32(forceFloat32 bool) *Model` and `Model.ForceFloat32() bool` to use `dtypes.Float32` instead of `dtypes.Float64` for internal Welford running statistics (`ComputeCausalStatistics` and `AdvancingBlockFrames`).
    - Automatically detect backends that do not support `dtypes.Float64` (such as Apple Metal / `mps`), force `Float32` statistics, and log a `klog.Warningf` suggesting `WithForceFloat32(true)`.
    - Added `-force_float32` flag to `./examples/timestral`.
  - `internal/downloader`:
    - Added an explanatory hint on HTTP 401 (`StatusUnauthorized`) responses ("Hugging Face API suggests either an invalid username/password or a non-existent/private repository -- check that the model name is correct, or HF_TOKEN").
  - `hub`:
    - Default `Repo.authToken` in `hub.New` to the `HF_TOKEN` environment variable when set (can still be overridden or cleared via `Repo.WithAuth`).
  - `examples/msmarco/benchmark_embed`:
    - Added `-test_backend` flag to compare embeddings between the default backend (`GOMLX_BACKEND`) and a secondary backend under test.
    - Refactored reporting into `SpeedStats` / `ReportSpeed` and `DiffStats` / `ReportDifferences`, displaying a `Metric | Mean | Max` comparison table covering element-wise absolute difference (MAE), element-wise root mean square error (RMSE), passage Euclidean distance ($L_2$), passage relative $L_2$, and passage cosine distance ($1 - \cos(u, v)$) across non-padded sentences.
    - Increased `model.Exec` compilation cache limit to 64 (`SetMaxCache(64)`).

## v0.4.26 - 2026/11/06

- 2026/11/06:
  - `internal/downloader`:
    - Validated downloaded byte count against `resp.ContentLength`. When `downloadedBytes != contentLength` or upon `io.ErrUnexpectedEOF`, `Manager.Download` now aborts with a descriptive error including both the downloaded byte count and expected `Content-Length`, ensuring incomplete `.part` files are removed rather than promoted to final files.

## v0.4.25 - 2026/11/05

- 2026/11/05:
  - `models/gguf` (#18):
    - Added `TensorType.ToGGMLQuantType()` to map GGUF quantization formats (`Q4_0`, `Q8_0`, `IQ4_NL`, `Q2_K`–`Q6_K`) to `compute.GGMLQuantType`.
    - Added `TensorInfo.GoMLXRawShape()`, `Reader.ReadTensorRaw(backend, name)`, and `Model.ReadTensorRaw(backend, name)` to load un-dequantized tensors as `dtypes.Uint8` GoMLX tensors in native GGML block layout (`[..., bytesPerRow]`), plus `Reader.ReadTensorBytes(name)` and `Model.ReadTensorBytes(name)` to read raw `[]byte` slices.
    - Renamed `Model.GetTensor` to `Model.ReadTensor` (keeping `GetTensor` as a deprecated alias).
    - Added multi-file GGUF support (`Model.LoadAll()`, `Model.LoadFiles()`, `Model.ListGGUFFiles()`, `Model.ExtraFiles()`, `Model.GetTensorInfo()`) for multimodal repositories (such as LLaVA) that split weights across multiple `.gguf` files.
  - `tokenizers/api`, `tokenizers/hftokenizer` (#18):
    - Updated `api.TokensDecoder` (with `.String() string` and custom `UnmarshalJSON`) to unmarshal special token fields in `tokenizer_config.json` that may be either plain strings or `AddedToken` JSON objects (`{"content": "...", "lstrip": ..., ...}`), preserving the extra token attributes. **Note (minor API change)**: `Config.ClsToken`, `UnkToken`, `SepToken`, `MaskToken`, `BosToken`, `EosToken`, and `PadToken` are now `api.TokensDecoder` instead of `string` (use `.String()` or `.Content` to get the token string).

## v0.4.24 - 2026/11/04

## v0.4.23, v0.4.22 - 2026/11/02

- 2026/11/02:
  - `examples/msmarco/benchmark_embed`:
    - Added support for ONNX models via `github.com/gomlx/onnx-gomlx` when `.safetensors` files are not available in the model repository (e.g. `KnightsAnalytics/all-MiniLM-L6-v2`).
    - Added `CPU Time` and `~Cores` rows to the benchmark report table showing total CPU time (user + system), CPU time per passage (`cpu_time / passages`), and average core utilization (`cpu_time / wall_time`).
  - `models/transformer`:
    - Added `Model.SentenceEmbeddingFromLastHiddenState(lastHiddenState, seqLen)` to apply post-Transformer sentence embedding modules (pooling and L2 normalization) to an existing hidden-state tensor.
    - Default `PoolingConfig` to mean pooling when `sentence_transformers.models.Pooling` is declared in `modules.json` without a `1_Pooling/config.json` file.
  - `models/timestral`:
    - Fused attention `_gate` projection (`Dense` + `Sigmoid`) into a single `nn.Dense(..., activation.TypeSigmoid)` (`FusedDense` with `ActivationSigmoid`).
    - Swapped `w12` `[gate; up]` halves to `[up; gate]` at weight-load time and replaced manual `Slice` + `Silu` + `Mul` in `FusedSwiGLU` with `activation.SwiGLU(w12)`.
  - `examples/timestral`: Format elapsed durations using `humanize.Duration()`.

## v0.4.21 - 2026/11/01

- 2026/11/01:
  - `models/safetensors`, `models/timestral`, `models/transformer`, `models/sam2`: Added `Model.WithMMap(useMMap bool) *Model`, `Model.UseMMap() bool`, `safetensors.DefaultUseMMap()`, and `safetensors.IterTensorsFromRepoWithMMap(...)` to optionally read tensors via standard file I/O (`os.File.ReadAt`) instead of `mmap`. When `useMMap` is `false`, tensor bytes are read directly from the OS page cache into the destination tensor buffer (for host and shared-buffer backends), avoiding mapping weight files into the process's virtual address space and inflating Resident Set Size (RSS). Also fixed a missing `reader.Close()` in `safetensors.Model.GetTensorFromFile`.
  - `examples/timestral`: Added `-mmap` boolean flag to toggle `mmap` vs. standard file I/O when loading safetensors weights.

## v0.4.20, v0.4.19 - 2026/10/31

- 2026/10/31:
  - `models/timestral`: Added native GoMLX support for Mistral AI's Timestral time-series foundation models (`mistralai/Timestral-5M`, `mistralai/Timestral-28M`, `mistralai/Timestral-123M`, `mistralai/Timestral-209M`, and any compatible `*hub.Repo`), including causal Welford per-patch scaling with `asinh`, Decoupled Horizon Forecasting (DHF) two-stream time/variate attention masks, partial Sin/Cos RoPE, monotone softplus quantile heads, advancing block frame refinement, block-autoregressive decoding, `clampsym` symmetric averaging, and numerical/categorical covariates (`TargetEncode`).
  - `examples/timestral`: Added CLI tool and PyTorch reference accuracy test for native GoMLX Timestral forecasting.

## v0.4.18 - 2026/10/30

- 2026/10/30:
  - `hub`: Resolve symlinks via `filepath.EvalSymlinks` in `Repo.Save` / `Repo.SaveCtx` when `linkOnly=true` so hard links point to the underlying blob files rather than copying relative snapshot symlinks.

## v0.4.17 - 2026/10/29

## v0.4.16 - 2026/10/25

- 2026/10/12:
  - `models/transformer`: Support saving and reloading fine-tuned models with GoMLX checkpoints and embedded filesystems.
    - Added `Model.SaveConfigs(dir)` and `Model.SaveToCheckpoint(checkpointDir)` to export model and tokenizer configurations into a standalone directory or into the `hf/` sub-directory of a GoMLX checkpoint.
    - Added `LoadModelFromCheckpoint(checkpointDir)` to reload model configurations directly from a checkpoint directory without needing to re-download base weights.
    - Added `LoadModelFromFS(fsys, subDir)` to load model configurations directly from in-memory and embedded filesystems (`embed.FS`, `*zip.Reader`, etc.).
    - Updated `LoadStoreFiltered` to check if a variable is already loaded in `model.Store` (e.g. from a checkpoint), preventing fine-tuned weights from being overwritten by base model safetensors and finalizing unused tensors to avoid memory leaks.

## v0.4.15, v0.4.14 - 2026/10/10

- 2026/10/10:
  - `tokenizers/hftokenizer`: Fix token byte spans drifting when using Replace normalizer (fixes #67).
    - Modularized normalization logic into `normalizer.go` and renamed `WithSpan` to `WithOffsets` to clarify the normalized-to-original byte mapping.
    - Added `NormalizationType` enum with string conversion functions.
    - Added `applyReplaceNormalizerWithOffsets` to accurately track byte offsets during string/regex replacement.
    - Propagated byte offsets into `wordWithOffset` and updated subword tokenizers (`BPE`, `WordPiece`, `Unigram`) to compute token spans via `spanForSubword`.
    - Split test suite: moved normalization tests to `normalizer_test.go`, pre-tokenization tests to `pretokenizer_test.go`, and post-processing tests to `postprocessor_test.go`.
  - `models/transformer`: Fix `LoadModel` leaving causal mask off by default (fixes #65). `LoadModel` now automatically detects whether to use a causal mask based on the model configuration (true for decoders like Gemma, LLaMA, or KaLM; false for bidirectional encoders like BERT, falling back to true if unknown). Added `Model.UseCausalMask()`, package-level documentation, and updated/harmonized documentation and comments across the codebase.

## v0.4.13 - 2026/10/02

## v0.4.12 - 2026/09/15

- 2026/09/15:
  - Cache and offline reliability improvements in `hub`:
    - Avoid re-downloading model revision info when it is already cached by default. Documented update polling via `DownloadInfo(true)`.
    - Short-circuit revision lookup when `revision` is already a 40-character commit hash.
    - Removed unused `revisionHashRefreshed` field.
    - Fixed `LockedDownload` to preserve existing cached files until a forced re-download successfully completes and atomically replaces them, avoiding cache deletion on network failure (fixes #59).
  - Replaced `Semaphore` with `FIFOSemaphore` in `internal/downloader`: added support for `context.Context` cancellation during semaphore acquisition and ensured strict FIFO ordering (fixes #60).
  - Fixed error reporting in `internal/downloader`: correctly wrap `readErr` instead of nil when an error occurs while reading the response body (fixes #61).

## v0.4.11, v0.4.10 - 2026/09/13

## v0.4.9 - 2026/09/12

## v0.4.8, v0.4.7 - 2026/09/10

## v0.4.6 - 2026/09/08

## v0.4.5 - 2026/09/06

## v0.4.4 - 2026/09/03

## v0.4.3 - 2026/09/01

## v0.4.2 - 2026/08/29

- 2026/08/28:
  - Unified sentence pooling in `models/transformer/sentence.go` to use `DimensionSpecFor`, `DimensionSize`, `DynamicBroadcastInDim`, and `DynamicIota` without conditional shape branching.

- 2026/07/30: 
  - Added local-directory mode to `hub`: `hub.NewLocal(dir)` / `Repo.WithLocalDir(dir)` let a `*hub.Repo` read
    files straight from a plain local directory (e.g. a `git clone` or `huggingface-cli download --local-dir`
    output) instead of downloading from HuggingFace Hub. No network access is made in this mode; every consumer
    of `*hub.Repo` (`models/transformer`, `models/safetensors`, `models/gguf`, `models/sam2`, `tokenizers/*`)
    works unchanged.
  - Added embedded-filesystem mode to `hub`: `hub.NewEmbed(fsys, subDir)` / `Repo.WithEmbedFS(fsys, subDir)` let a `*hub.Repo`
    read files directly from a Go `fs.FS` (e.g. `//go:embed` binaries) without requiring network access.
  - Added `Repo.IsEmbed()` and `Repo.IsLocal()` helper methods.
  - Added `Repo.Open(name)` and `Repo.ReadFile(name)` stream reading methods that work across all repository modes
    (remote, local, and embedded) without requiring disk file extraction in embedded mode.
  - Added `Repo.FetchFiles()` and `Repo.FetchFile()` methods to pre-download and cache repository files upfront without returning OS disk paths.
  - Added `Repo.Save(dirPath, linkOnly)` and `Repo.SaveCtx(ctx, dirPath, linkOnly)` methods to save/copy/hard-link
    the files of a repository to a local directory.
  - Added `Repo.DeleteCache()`.
  - Added flags `-local`, `-save`, `-link_only` and `-delete_cache` to CLI tool `cmd/hubinfo`.

## v0.4.1 - 2026/07/28

## v0.4.0: Updated to GoMLX v0.28.0, added SAM2 and Gemma4; add CLI tool `cmd/hubinfo`.

- #46, #47: Expanded the HuggingFace repository metadata retrieval to support detailed file/LFS size information and adds a new command-line tool `cmd/hubinfo` to display this metadata in the terminal.
  - Added `hub.Repo.IterFileInfos()` to iterate over files with complete `FileInfo` records without triggering file downloads.
  - **New CLI Tool (`cmd/hubinfo`):**
- Improve support for large datasets, on-demand downloads, and CLI styling`
- Refreshed README.md, with fixes and updates to new features. Including fixing of the accompanying `go-huggingface.ipynb` notebook.
- Added SAM2 and Gemma4 models support.

## v0.3.5 Added `datasets`, `tokenizers/bucket`, significant improvements on `transformer` and `safetensors`.

- Added `.github` with continuous integration (CI) workflow: only for Linux/amd64 because it should work the
  same on other platforms.
- Package `tokenizers`: **API change!**
  - Updated `api.Tokenizer` interface: added `EncodeWithAnnotations`, `VocabSize()`, `Normalize()` and `Config` methods,
    and cleaned up the API.
- Package `tokenizers/hftokenizer`:
  - Added support to `AddBosToken` and `AddEosToken`.
- Package `tokenizers/sentencepiece`:
  - Added post-processing.
  - Spans only generated for `EncodeWithAnnotations`.
  - Added support to `AddBosToken` and `AddEosToken`.
- Package `tokenizers/bucket`
  - Added `bucket` package for streaming tokenization of sentences into buckets (or batches) of discrete sizes, 
    to minimize padding.
  - Added "Two-Bits Bucketing" strategy.
- Package `datasets`:
  - Added `datasets` package for downloading and iterating over parquet files of datasets from the HuggingFace Hub.
  - Added `cmd/generate_dataset_structs` for generating Go structs for dataset records.
  - Added `ParquetFixListSchema` for fixing list schema parsed from Go struct (a bug? in parquet-go where it hard-codes
    the group/element node names in lists).
  - Added `CreateParquetReader` for creating a parquet reader for the given dataset, config and split.
    Less convenient than an iterator, but allows for random access.
- Package `transformer`
  - Renamed main method to `AllLayers`: it returns both the final hidden state and all layer outputs; 
    it added RoPE positional embeddings support; added support for scaling factor.
  - Updates to modified GoMLX transformer API.
  - Added support for configured task prompts (via `task_prompts.json`):
    - `QueryPrompt` builds the full query prompt, based on a task code.
    - `RegisteredPromptTasks` returns a list of all task codes for which prompts are registered.
    - `GetTaskPrompt` returns the prompt string for the given task code.
  - `LoadContext` now accepts an optional (nil-lable) backend and loads the variables directly into the backend.
  - Fixed mask support for batches with padding.
- Package `safetensors`:
  - `IterTensors` and `IterTensorsFromRepo` now take an optional (nil-lable) backend for reading tensors directly into
    a backend.
  - `IterTensors` and `IterTensorsFromRepo` implemented with `github.com/edsrzf/mmap-go` (to avoid one kernel buffer copy to normal memory).
  - `IterTensorsFromRepo` uses now a parallelized
    pipeline (including parallelizing transfers to the GPU, to ensure XLA will optimize them in a queue) for loading model throughput.
  - Loading of KaLM-Gemma3 12B model (with 22 GB of weights) now takes ~1.5s where previously it took ~8.5s (and slightly faster than in Python using ~1.7s).
- Examples (`/examples/...`):
  - Added [Tecent's KaLM-Gemma3 12B model](https://huggingface.co/tencent/KaLM-Embedding-Gemma3-12B-2511) sentence embedder example.
  - Added [MSMARCO Dataset](https://huggingface.co/datasets/microsoft/ms_marco) example.
  - Added [BAAI (Beijing Academy of Artificial Intelligence) BGE Small Sentence Embedder (English) v1.5](https://github.com/gomlx/go-huggingface/tree/main/examples/BAAI-bge-small-en-v1.5): a small and very performatic sentence embedder (BERT based).
  - Added [MSMARCO `benchmark_embed`](https://github.com/gomlx/go-huggingface/tree/main/examples/msmarco/benchmark_embed/) 
    command-line benchmark of sentence embeddings, that also serves as an example of how to use the library.

## v0.3.4

- Added `models/transformer` package for loading HuggingFace transformer models (Experimental).
  (Tested with tencent/KaLM-Embedding-Gemma3-12B-2511)

## v0.3.3

- Added `PostProcessor` support and `EncodeWithOptions` to the tokenizer API.
- Split on added tokens before pre-tokenization in `hftokenizer`.

## v0.3.2

- Added `safetensors` support.
- Added support for GGUF file format.
- Tokenizer API improvements.

## v0.3.1

- Fixed go.mod/go.sum.

## v0.3.0

- Bumped the version of GoMLX in tests and documentation.
- Bumped version of dependencies: including github.com/daulet/tokenizers, which requires a fresh download of the 
  corresponding c++ library libtokenizers.a.

## v0.2.2

* Fixed file truncation issues during download.

## v0.2.1

* Forcefully refresh (download) the revision's hash at least once before using.

## v0.2.0

* Add Windows support by moving to the cross-platform flock: see PR #6, thanks to @mrmichaeladavis

## v0.1.2

* If verbosity is 0, it won't print progress.
* Added support for custom end-points. Default being "https://huggingface.co" or the environment variable
  `$HF_ENDPOINT` if defined.

## v0.1.1

* Fixed URL resolution of non-model repos.
* Fixed sentencepiece Tokenizer and tokenizer API string methods (using `enumer`).
* Added dataset example. 
* Added usage with Rust tokenizer.
* Improved README.md
* Added SentencePiece proto support – to be used in future conversion of SentencePiece models.
* Improved documentation.

## v0.1.0

* package `hub`: inspect and download files from arbitrary repos. Very functional.
* package `tokenizers`:
	* Interfaces, types and constants.
	* Gemma tokenizer implementation.
	* Not any other tokenizer implemented yet.
* Examples in `README.md`.
