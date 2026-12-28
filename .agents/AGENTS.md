# Developer Summary for AI Agents (`go-huggingface`)

Welcome to the `go-huggingface` codebase. This document is a comprehensive guide for AI developer agents modifying, extending, or debugging this repository.

---

## 1. Project Overview & Architectural Philosophy

[`go-huggingface`](file:///home/janpf/Projects/gomlx/go-huggingface) provides Go-native tools to interact with [HuggingFace](https://huggingface.co) (and [ModelScope](https://www.modelscope.ai)):
- **Hub Client (`hub`)**: Download and cache model, dataset, or generic repository files from HuggingFace or ModelScope, inspect repo metadata, or work with local and embedded files.
- **Tokenizers (`tokenizers`)**: Pure-Go implementations of HuggingFace tokenizers (WordPiece, BPE, Unigram) reading `tokenizer.json` or embedded GGUF metadata, SentencePiece wrapper, pure-Go `VitsTokenizer` for TTS, and Jinja chat-template default system prompt extraction.
- **Streaming Bucketing (`tokenizers/bucket`)**: Grouping sentences by length into discrete buckets (Power-of-2, Two-Bits, or Unpadded) with padding minimization and latency limits.
- **Model Formats & Execution (`models/`)**:
  - Safetensors parsing and memory-mapped loading into GoMLX backends (`models/safetensors`).
  - GGUF binary format parsing, k-quant dequantization, and raw quantized block loading (`models/gguf`).
  - Transformer models (SafeTensors, GGUF, ModelOpt NVFP4, native FP16/BF16, and DFlash/DFlash2 speculative draft decoding) translated to GoMLX computation graphs (`models/transformer`).
  - Image preprocessing and SafeTensors image classification (`models/image`, `models/image/classify` for ViT/DeiT and ResNet).
  - Time-series foundation model forecasting (`models/timestral` for Mistral Timestral).
  - Text-to-Speech synthesis (`models/tts`, `models/tts/vits` for VITS / MMS-TTS) and pure-Go WAV audio I/O (`models/audio`).
  - Segment Anything 2 (SAM2) image backbone and mask decoder (`models/sam2`).
- **Parquet Datasets (`datasets`)**: On-demand downloading, schema inspection, stream-reading, and Go struct codegen for Parquet-backed HuggingFace datasets, plus pre-generated dataset schemas (`dolly`, `imagenet21k`, `msmarco`, `swebench`).
- **Full-Model Parity Tests (`modeltests/`)**: Unified opt-in (`-modeltests`) end-to-end parity suite validating tokenization, embeddings, logits, generations, time-series forecasts, and TTS waveforms against Python / `llama.cpp` golden references across GoMLX backends.
- **End-to-End Benchmarks (`benchmarks/`)**: Standalone Go sub-module (`benchmarks/go.mod`) containing CLI benchmarks for sentence embeddings, LLM text generation (with DFlash2 speculative decoding, Ollama, and ONNX Runtime), image classification, and TTS.

### Modularity & Dependency Decoupling
The packages are strictly decoupled:
- `hub` has **no** dependency on GoMLX or Parquet.
- `tokenizers` (including `tokenizers/hftokenizer` and `tokenizers/vits`) and `models/audio` have **no** dependency on GoMLX, Parquet, or external CGo/Python libraries (unless using optional third-party wrappers like `daulet/tokenizers`).
- GoMLX (`github.com/gomlx/gomlx` and `github.com/gomlx/compute`) is only imported by `models/*` (except `models/audio`), `modeltests`, `examples/*`, and `benchmarks/*`.
- `benchmarks/` lives in its own `go.mod` sub-module so it can depend on `github.com/gomlx/onnx-gomlx` without pulling `onnx-gomlx` into the root `go-huggingface` module. Similarly, `modeltests/internal/generators/yzma` has its own `go.mod` to isolate CGo/FFI `llama.cpp` bindings.

---

## 2. Package Directory Map

```
go-huggingface/
├── benchmarks/                  # Standalone Go sub-module (links onnx-gomlx without polluting root go.mod)
│   ├── go.mod                   # Separate module github.com/gomlx/go-huggingface/benchmarks
│   ├── embed/                   # MS MARCO sentence embedding benchmark CLI (SafeTensors, GGUF, ONNX)
│   ├── generate/                # Dolly 15k & SWE-bench LLM generation benchmark (GoMLX+DFlash2, Ollama, ORT, teacher-forced)
│   │   └── saved/               # Committed JSON reference baselines (Ollama GPU/CPU, ORT GPU/CPU, raw/nodraft/draft)
│   ├── image_classification/    # ImageNet-21K image classification benchmark CLI (SafeTensors ViT/ResNet, ONNX, RAM/disk cache)
│   └── tts/                     # Text-to-Speech benchmark & CLI audio player (Alice in Wonderland, -audio, -output)
├── cmd/
│   ├── dataset_download/        # CLI tool to inspect, download, list, and delete dataset files
│   ├── generate_dataset_structs/ # CLI tool to generate Go structs from Parquet dataset schemas
│   └── hubinfo/                 # CLI tool to inspect metadata, save local copies, and manage cache
├── datasets/                    # HuggingFace datasets client, Parquet scanning & pre-generated dataset schemas
│   ├── dolly/                   # Databricks Dolly 15k Parquet dataset schema (`dolly.Record`)
│   ├── imagenet21k/             # ImageNet-21K Parquet image dataset schema (`imagenet21k.Record`) & streaming test
│   ├── msmarco/                 # MS MARCO Parquet dataset reader & schema
│   └── swebench/                # SWE-bench Verified coding issue dataset schema (`swebench.Record`)
├── docs/
│   ├── CHANGELOG.md             # Project change log (MANDATORY UPDATE ON EVERY FIX)
│   ├── GGUF-models.md           # Design & architecture guide for GGUF transformer models
│   ├── HalfPrecision-Transformer.md # Design notes for native FP16/BF16 transformer weight & graph support
│   ├── ModelTests.md            # Architecture & developer guide for full model tests (modeltests/)
│   └── TextToSpeech.md          # Design & architecture guide for TTS models (VITS / MMS-TTS)
├── examples/                    # Minimal runnable model demos (datasets moved to ./datasets/)
│   ├── BAAI-bge-small-en-v1.5/  # BGE Small repo constants & README
│   ├── gemma4-e4bit/            # Gemma 4 E4B interactive generation demo
│   ├── kalmgemma3/              # KaLM-Gemma3 12B repo helpers & task prompts
│   ├── minilm-l6-v2-gguf/       # GGUF MiniLM repo constants
│   └── timestral/               # Timestral time-series forecasting CLI demo
├── hub/                         # Core HuggingFace & ModelScope Hub client (remote, local, and embed modes)
├── internal/
│   ├── downloader/              # Parallel download manager with FIFOSemaphore & atomic file locking
│   ├── files/                   # File utilities (tilde expansion, flock-based file locking)
│   ├── ollamaclient/            # Lightweight HTTP client for local Ollama server (used by benchmarks/generate)
│   └── py/                      # Python parity scripts (e.g., unigram_parity.py)
├── models/
│   ├── audio/                   # Pure-Go audio clip & WAV PCM16/Float32 I/O (zero GoMLX dependency)
│   ├── gguf/                    # GGUF parser, metadata extraction, k-quant dequantization & raw block loading
│   ├── image/                   # Image preprocessing graph ops & SafeTensors classification (`image/classify`: ViT/DeiT, ResNet)
│   ├── safetensors/             # Safetensors reader, mmap integration, raw byte reads & tensor iterators
│   ├── sam2/                    # Segment Anything 2 (SAM2) model architecture & Segmenter API
│   ├── timestral/               # Mistral Timestral probabilistic time-series foundation model & Forecaster API
│   ├── transformer/             # Transformer graph builder (SafeTensors, GGUF, NVFP4, DFlash/DFlash2 speculative decoding)
│   └── tts/                     # Text-to-Speech umbrella facade, text chunking & VITS/MMS-TTS (`tts/vits`)
├── modeltests/                  # Unified opt-in (-modeltests) full-model parity test suite
│   ├── runner.go                # Shared ModelSpec/VariantSpec schema, metrics & binary .f32 I/O
│   ├── memory.go                # Per-test peak RSS tracking (Linux VmHWM reset + portable sampler)
│   ├── transformer_test.go      # Parity harness for SafeTensors & GGUF embedders and generative LLMs
│   ├── timeseries_test.go       # Parity harness for time-series models (Timestral)
│   ├── tts_test.go              # Parity harness for TTS models (MMS-TTS / VITS)
│   ├── testdata/                # Golden specs (.json) and reference tensors (.f32) per tested model
│   └── internal/generators/     # External reference generators: python/ (PyTorch/HF) and yzma/ (separate go.mod)
└── tokenizers/
    ├── chat_template.go         # ReadChatTemplate & best-effort ExtractDefaultSystemPrompt from Jinja chat templates
    ├── api/                     # Tokenizer interface, TokenSpan, AnnotatedEncoding, EncodeOptions
    ├── bucket/                  # Sentence length bucketing (TwoBitBucket, ByPower, ByPowerBudget, Unpadded)
    ├── hftokenizer/             # Native Go tokenizer engine parsing tokenizer.json & GGUF metadata (BPE/WordPiece/Unigram)
    ├── sentencepiece/           # SentencePiece processor wrapper (via eliben/go-sentencepiece)
    └── vits/                    # Pure-Go VitsTokenizer reading tokenizer_config.json + vocab.json
```

---

## 3. Public Packages & Sub-Modules Deep-Dive

### 3.1. `hub`
Manages downloading and access to HuggingFace and ModelScope repositories.
- **Three Repository Modes**:
  1. **Remote (`hub.New(id)`, `hub.NewModelScope(id)`, `hub.NewModelScopeCN(id)`)**: Downloads from a remote hub into provider-isolated local caches (`~/.cache/huggingface/hub/`, `~/.cache/modelscope/hub/` / `$MODELSCOPE_CACHE`, or `~/.cache/modelscope-cn/hub/` / `$MODELSCOPE_CN_CACHE`). `id` supports the inline `[<provider>://]<owner>/<repo>[@<revision>][:<variant>]` syntax (parsed by `hub.ParseRepoSpecWithProvider` / `hub.ParseRepoSpec`), where `<provider>://` can be `hf://` / `huggingface://` (default, branch `main`, token `HF_TOKEN`), `ms://` / `modelscope://` (`https://www.modelscope.ai`, branch `master`, token `MODELSCOPE_API_TOKEN`), or `ms-cn://` / `modelscope-cn://` (`https://www.modelscope.cn`, branch `master`, token `MODELSCOPE_API_TOKEN`). Hub-specific API calls are encapsulated behind an internal `remoteProvider` interface (`provider_hf.go`, `provider_modelscope.go`).
  2. **Local (`hub.NewLocal(dir)`)**: Reads directly from a local folder on disk without any network requests. Useful for offline environments, `git clone` checkouts, or Docker images.
  3. **Embedded (`hub.NewEmbed(fsys, subDir)`)**: Reads directly from an `fs.FS` (e.g., `//go:embed`). Operates fully in-memory.
- **Preferred File Access APIs**:
  - Use `repo.Open(fileName)` (returns `fs.File`) or `repo.ReadFile(fileName)` (returns `[]byte`). These stream data directly from memory for embedded repositories without disk writes.
  - Avoid `repo.DownloadFile(s)` unless an OS disk path string is strictly necessary: for embedded repos, `DownloadFile` forces temporary extraction into `os.TempDir()`.
  - Use `repo.FetchFiles(...)` to pre-download/cache files without requesting their disk paths.
- **Local Copying & Cache Management**:
  - `repo.Save(dirPath, linkOnly)`: Exports a remote repo to a local directory (supporting hard links via `linkOnly` on the same filesystem).
  - `repo.DeleteCache()`: Deletes downloaded cache for a remote repo.

### 3.2. `tokenizers`
- Implements the [`api.Tokenizer`](file:///home/janpf/Projects/gomlx/go-huggingface/tokenizers/api/api.go) interface:
  - `Encode(text) []int`: Encodes text to token IDs.
  - `EncodeWithAnnotations(text) AnnotatedEncoding`: Returns token IDs along with byte spans (`TokenSpan`) and special token masks.
  - `Decode([]int) string`: Reconstructs text from token IDs.
  - `SpecialTokenID(SpecialToken) (int, error)`: Standardized lookup for `[BOS]`, `[EOS]`, `[PAD]`, `[UNK]`, `[MASK]`, `[CLS]`.
- **`chat_template.go`**:
  - `ReadChatTemplate(repo)` reads `chat_template.jinja` (falling back to `tokenizer_config.json`'s `chat_template` field).
  - `ExtractDefaultSystemPrompt(tmpl, opts)` / `DefaultSystemPrompt(repo, opts)` perform best-effort static extraction of a model's default system prompt (supporting optional `Date` interpolation for `strftime_now` or deterministic omission when zero), returning `ErrNoChatTemplate` or `ErrUnsupportedChatTemplate` when not extractable.
- **`hftokenizer`**:
  - Pure Go implementation that unmarshals `tokenizer.json`, or builds directly from embedded GGUF `tokenizer.ggml.*` metadata via `NewFromGGUF(config, GGUFTokenizerParams)` (supporting BERT WordPiece with `llama.cpp` `\u2581` PhantomSpace normalization, ByteLevel BPE including `inkling2` and other `llama.cpp` pre-tokenizer regexes, and SentencePiece Unigram).
  - Handles normalizers (BERT normalizer, lowercase, strip accents, replace), pre-tokenizers (whitespace, ByteLevel, Metaspace, BertPreTokenizer), models (BPE with byte fallback, WordPiece with `##` prefix, Unigram with Viterbi search), and post-processors (TemplateProcessing, BertProcessing, RobertaProcessing, ByteLevel, Sequence, including `trim_offsets`).
- **`tokenizers/vits`**:
  - Pure-Go `VitsTokenizer` reading `tokenizer_config.json` and `vocab.json` (character normalization, filtering, `add_blank` interleaving, optional romanizer/phonemizer hooks) for MMS-TTS / VITS models with zero GoMLX dependency.
- **`tokenizers/bucket`**:
  - Asynchronously batches streamed sentences into discrete length buckets to minimize zero-padding overhead in neural network inputs.
  - Strategies:
    - `ByTwoBitBucket(batchSize, minSentenceLength)` / `ByTwoBitBucketBudget(tokensBudget, minSentenceLength)`: Buckets using values representable by 2 bits (e.g., 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64...). Restricts padding overhead to ~20% while providing binary/hardware-friendly shapes.
    - `ByPower(batchSize, minSentenceLength, base)` / `ByPowerBudget(tokenBudget, minSentenceLength, base)`.
    - `Unpadded()`: Emits each sentence individually without padding (`BatchSize = 1`, `SentenceLength = max(sentenceLength, 1)`), with a fast zero-copy pass-through path in `Run` for dynamic-shape backends.
  - Supports `WithMaxDelay(...)` to flush partial batches after a latency threshold in real-time streaming services.

### 3.3. `models/safetensors`
- Reads Safetensors files (single file or sharded models via `model.safetensors.index.json`).
- Uses `edsrzf/mmap-go` for optional memory-mapping (`DefaultUseMMap`, `WithMMap`).
- `IterTensorsFromRepo(repo)` streams tensors across shards with parallelized transfers directly into a `compute.Backend` device without redundant user-space copies.
- `TensorReader.ReadTensorRawBytes` exposes raw serialized tensor bytes (used for formats not natively represented as standard float dtypes, such as `F8_E4M3` ModelOpt NVFP4 block scales).

### 3.4. `models/gguf`
- Parses GGUF v2/v3 files (magic `GGUF`, metadata key-values, tensor info headers).
- Features pure-Go dequantizers and raw `Uint8` GGML block loaders (`ReadTensorRaw`, `ToGGMLQuantType`) for standard and k-quant block formats:
  - `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `IQ4_NL`
  - `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`
- Provides multi-file `.gguf` quantization selection (`SelectGGUFFile`, preferring `Q4_K_M` / `Q4_K` first, `SelectGGUFFileForVariant` reading `hub.Repo.Variant()` such as `:Q4_K_M` or `:UD-Q4_K_XL`, overridable via `Model.WithFile`), while automatically skipping auxiliary `dflash*` speculative draft GGUF files so the target model is selected by default.
- Provides embedded tokenizer extraction (`File.TokenizerParams`, `File.LoadTokenizer`) and reads half-precision FP16 scales using `compute/dtypes/float16`.

### 3.5. `models/transformer`
- Maps HuggingFace SafeTensors, GGUF, and ModelOpt NVFP4 model architectures to GoMLX computation graphs (`github.com/gomlx/gomlx/ml/zoo/transformer`).
- Parses HuggingFace config stack (or synthesizes configuration, pooling, L2 normalization, and embedded tokenizers directly from `.gguf` metadata when JSON sidecars are omitted):
  - `config.json` (base config; optional for `.gguf` repositories)
  - `config_sentence_transformers.json` (sentence transformer pipeline settings)
  - `modules.json` (execution pipeline: Transformer -> Pooling -> Normalize)
  - `1_Pooling/config.json` (pooling strategy: mean, CLS, last-token; defaults to last-token for causal decoders and mean for bidirectional encoders when absent)
- **Supported Architectures & Features**:
  - Bidirectional encoders (BERT, RoBERTa, BGE, MiniLM) and autoregressive decoders (LLaMA, Mistral, Qwen3, Qwen3.5 hybrid Gated DeltaNet linear attention, Gemma 3, Gemma 4 with PLE / KV sharing / proportional RoPE, Muse Glimmer 1.5 with `muse_glimmer` iRoPE, gated attention, and mixed sliding-window / global attention, and NVIDIA Dory2.0 looped hybrid Gated Delta Product + NoPE attention + squared-ReLU MLP models across BF16, GGUF, and per-matrix NVFP4+MXFP8+BF16 checkpoints).
  - Native quantized GGUF execution (`LoadStore` attaches `model.Quantization` metadata so GoMLX dispatches `nn.QuantizedDense` and `nn.QuantizedGather`), `WithGGUFFile(filename)`, `WithApproximateGelu(approx)`, native FP16/BF16 weight preservation (`docs/HalfPrecision-Transformer.md`), and explicit `WithDType` / `WithKVCacheDType` overrides (for half-precision activations and/or KV caches on quantized GGUF models, inherited by `LoadDFlash`).
  - **ModelOpt NVFP4 & Per-Matrix Mixed Quantization (`nvfp4.go`)**: Loads NVIDIA ModelOpt FP4 SafeTensors checkpoints (e.g., `meta-models/Muse-Glimmer-1.5-30B-NVFP4`) and per-tensor mixed-precision checkpoints (`per_tensor_quantization`, e.g., `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4`), pairing packed E2M1 weights with `F8_E4M3` block scales folded by per-tensor `weight_scale_2` into `compute.QuantFP4` quantized weights and decoding OCP MXFP8 (`F8_E4M3` + `U8` E8M0 block-32 scale) matrices into `BFloat16`/`Float32`.
  - **DFlash / DFlash2 & Self-Speculative `loop_draft` Decoding (`dflash.go`, `transformer.go`)**: Loads companion `dflash*.gguf` (or standalone HF) draft models via `LoadDFlash` / `FindDFlashGGUFFile`, extracts target hidden states (`ForwardWithHiddenStates`), shares raw target embeddings and LM-head weights into `dflash.Model` (`gomlx/ml/zoo/transformer/dflash`), and supports `WithDraftBlockSize`. For looped models such as Dory2.0, `CanLoopDraft()`, `NewLoopDrafter()`, and `ForwardSpeculative()` enable zero-extra-weight self-speculative drafting (`mltransformer.LoopDrafter`) with lossless linear-state rollback, bucketed dynamic-confidence verify lengths, and shared unconditioned input-block prefill (`PrefillFromInputH`).
  - **Chat Template & Task Prompts**: `Model.ChatTemplate()`, `Model.DefaultSystemPrompt(opts)`, and `task_prompts.json` support.

### 3.6. `models/image` & `models/image/classify`
- `models/image`: Graph-level image preprocessing helpers for vision models.
- `models/image/classify`: Native SafeTensors image classification models in GoMLX supporting **ViT / DeiT** (`vit.go`) and **ResNet** (`resnet.go`).
  - `LoadModel(repo)` parses `config.json` and `preprocessor_config.json` (`PreprocessorConfig` for resize/crop/rescale/mean/std normalization and `id2label` mapping).
  - Supports `LoadStore(backend, store)`, `BuildGraph`, and native half-precision or `Float32` execution.

### 3.7. `models/timestral`
- Implements Mistral AI's **Timestral** family of probabilistic time-series foundation models (`RepoTimestral5M`, `RepoTimestral28M`, `RepoTimestral123M`, `RepoTimestral209M`) using Decoupled Horizon Forecasting (DHF) and monotone quantile heads.
- High-level `Forecaster` API (`NewForecaster(backend, model)`) with fluent `Forecast(context, horizon).WithPastCovariates(...).WithKnownCovariates(...).Done()`, supporting univariate/multivariate inputs, missing values (`NaN` or explicit masks), numerical and categorical covariates, and quantile extraction (`res.Median()`, `res.Quantile(q)`).
- Low-level `Model.LoadStore` + `Model.BuildGraph` / `Model.NewBlockBuilder` for custom GoMLX pipelines.

### 3.8. `models/tts` & `models/audio`
- **`models/audio`**: Pure-Go `Audio{Samples []float32, SampleRate int}` value type and WAV PCM16 / Float32 read/write utilities (`WriteWAV`, `SaveWAV`, `WriteWAVFloat32`, `ReadWAV`) with zero GoMLX dependency.
- **`models/tts`**: User-facing Text-to-Speech facade (`tts.NewSynthesizer(backend, repo)`, `tts.RepoMMSEng`, `tts.RepoMMS(lang)`) with automatic `model_type` dispatch and sentence-boundary chunking (`chunk.go`).
- **`models/tts/vits`**: VITS / Meta AI MMS-TTS (`facebook/mms-tts-<lang>`) inference engine in GoMLX (text encoder, stochastic/deterministic duration predictor, WaveNet normalizing flow, HiFi-GAN decoder). Skips train-only posterior encoder/flow tensors (~22% memory saved) and folds weight normalization at load time. See [`docs/TextToSpeech.md`](file:///home/janpf/Projects/gomlx/go-huggingface/docs/TextToSpeech.md).

### 3.9. `models/sam2`
- Implements Facebook's Segment Anything 2 (SAM2) image architecture in GoMLX:
  - Hiera vision backbone with multi-scale feature pyramids.
  - Two-way attention mask decoder and prompt encoder (points and bounding boxes).
  - High-level [`Segmenter`](file:///home/janpf/Projects/gomlx/go-huggingface/models/sam2/segmenter.go) struct for interactive image segmentation with point and box prompts.

### 3.10. `datasets`
- Connects to HuggingFace datasets server (`datasets-server.huggingface.co`) or raw repository files.
- Inspects splits, configs, and column features.
- Iterates over remote Parquet datasets on-demand (`IterParquetFromDataset[T]`), downloading files one by one to avoid exhausting disk space.
- Codegen: [`GenerateGoStructFromParquet`](file:///home/janpf/Projects/gomlx/go-huggingface/datasets/codegen.go) automatically generates Go struct definitions with `json` and `parquet` struct tags matching a Parquet schema.
- **Pre-generated Dataset Packages** (moved from `examples/` under `datasets/`):
  - `datasets/dolly`: Databricks Dolly 15k instruction-following dataset (`dolly.Record`).
  - `datasets/imagenet21k`: ImageNet-21K Parquet image dataset (`imagenet21k.Record`).
  - `datasets/msmarco`: Microsoft MS MARCO passage retrieval dataset.
  - `datasets/swebench`: `princeton-nlp/SWE-bench_Verified` coding issue dataset (`swebench.Record`).

### 3.11. `modeltests`
- Unified end-to-end parity test suite living in the root module (no extra root dependencies), **skipped by default** unless `-modeltests` (or `GOMLX_MODELTESTS=1`) is passed.
- Covers SafeTensors & GGUF embedders (`baai-bge-small-en-v1.5`, `sentence-transformers-all-minilm-l6-v2`, `bge-base-en-v1.5-gguf`, `minilm-l6-v2-gguf`, `kalm-gemma3-12b`), generative LLMs (`qwen3.5-4b`, `qwen3.5-4b-gguf`, `gemma4-e4b`), time-series (`timestral`), and TTS (`facebook-mms-tts-eng`).
- Supports multi-backend comparison (`-backends="go;cuda;xla:cpu"`), resource tier filtering (`-max_tier=small|medium|large`), `-cached_only`, `-tag`, `-warmup`, `-strict`, `-set` hyperparameter overrides, and per-test peak RSS measurement (`memory.go`).
- Reference generators live under `modeltests/internal/generators/{python,yzma}` so Python and CGo `llama.cpp` dependencies never enter the root module. See [`docs/ModelTests.md`](file:///home/janpf/Projects/gomlx/go-huggingface/docs/ModelTests.md).

### 3.12. `benchmarks` (Standalone Sub-Module)
- Separate Go module (`benchmarks/go.mod`) so benchmarks can import `github.com/gomlx/onnx-gomlx` alongside native SafeTensors, GGUF, and NVFP4 models without creating circular/transitive dependencies in the root module.
- **Four CLI Benchmarks** (see [`benchmarks/README.md`](file:///home/janpf/Projects/gomlx/go-huggingface/benchmarks/README.md)):
  - `benchmarks/embed`: MS MARCO sentence embedding throughput & `MaxRSS` (SafeTensors, GGUF, ONNX). Legacy `:6060` HTTP pprof toggle is `-pprof_http`.
  - `benchmarks/generate`: LLM generation benchmark (TTFT, prefill/decode tok/s, JIT compile time, `MaxRSS`) over `-dataset=dolly` or `-dataset=swebench`. Supports GoMLX SafeTensors/GGUF/NVFP4/ONNX GenAI models, optional `-dtype` / `-kv_dtype` overrides (`f32`/`f16`/`bf16`), `-loops` / `-recurrent_kv_cache_mode` for looped models, DFlash/DFlash2 and self-speculative `loop_draft` decoding (`-draft=#auto` auto-loads companion `dflash*.gguf` or enables `loop_draft` on looped models, `-draft_loops`, `-draft_block`, `-draft_confidence` for optional cumulative confidence-gated dynamic draft length, per-position acceptance telemetry), `-system_prompt=#auto`, `-warmup`, direct Ollama comparison (`-ollama`, `-ollama_raw`), direct ONNX Runtime (`-ort`, `-ort_ep`), `-save` JSON baselines (committed under `benchmarks/generate/saved/`), and `-teacher_forced` evaluation.
  - `benchmarks/image_classification`: ImageNet-21K classification benchmark for SafeTensors (`models/image/classify`) and ONNX vision models with parallel host preprocessing, optional RAM `-preload`, and `-cache_dir` disk caching.
  - `benchmarks/tts`: TTS benchmark (Alice in Wonderland, RTF / `× realtime`, `MaxRSS`) and interactive CLI speech synthesizer (`-text`/stdin, `-output` WAV, `-audio` live playback on Linux/macOS/Windows).
- **Standard CLI Profiling Flags**: All benchmarks expose GoMLX's `commandline.CreateProfileFlags()` (`-profile`, `-profile_output`, `-profile_format`, `-profile_view`, `-profile_warmup`, `-profile_steps`, `-profile_serve`).

---

## 4. Internal Packages Scan

- **`internal/downloader`**:
  - [`FIFOSemaphore`](file:///home/janpf/Projects/gomlx/go-huggingface/internal/downloader/semaphore.go): Concurrency limiter with strict FIFO queuing to prevent starvation during massive parallel downloads. Supports context cancellation while queued and dynamic capacity resizing.
  - [`LockedDownload`](file:///home/janpf/Projects/gomlx/go-huggingface/internal/downloader/locked.go): Downloads into temporary `.part` files and atomically renames them to destination. Coordinates parallel processes using `.lock` files. Preserves existing cache on download failure. Strips `Authorization` on cross-host redirects.
- **`internal/files`**:
  - `ExecOnFileLock`: Inter-process file locking using `github.com/gofrs/flock` with jittered polling.
  - `ReplaceTildeInDir`: Expands `~` and `~user` paths into system home directories.
- **`internal/ollamaclient`**:
  - Lightweight, zero-dependency HTTP client for the Ollama REST API (`/api/generate`, `/api/chat`, `/api/show`), supporting `raw: true` pre-formatted prompt mode and exposing both server-side nanosecond prefill/decode timings and client-side TTFT. Used by `benchmarks/generate`.
- **`internal/py`**:
  - Python parity scripts (e.g., `unigram_parity.py`). Full-model reference generators live in `modeltests/internal/generators/`.

---

## 5. Non-Obvious Observations & Technical Subtleties

When modifying or extending this repo, keep these specific architectural nuances in mind:

1. **Python Cache Compatibility**:
   - The remote cache directory uses the exact same directory layout and naming conventions as Python's `huggingface_hub` (`~/.cache/huggingface/hub/models--<owner>--<repo>`).
   - Files are stored as content-addressed blobs under `blobs/<etag>` and symlinked relatively into `snapshots/<commitHash>/<path>`.
   - Relative symlinks are required so that caches can be copied or relocated without breaking symlink destinations.

2. **Commit Hash Short-Circuiting**:
   - If `repo.WithRevision(...)` is provided with a 40-character git hex commit hash, `hub.Repo` skips downloading `_info_.json` during revision resolution and immediately uses the given commit hash.

3. **Local Directory Mode Skips Tooling Directories**:
   - In `hub.NewLocal(dir)`, file scanning automatically ignores `.git`, `.cache`, `.huggingface`, `.modelscope`, `.msc`, `.mv`, and `.ipynb_checkpoints` directories at any depth. Its synthetic commit hash is set to `"local"`.

4. **ModelScope Provider Subtleties (`hub/provider_modelscope.go`)**:
   - `ms://` (`www.modelscope.ai`) and `ms-cn://` (`www.modelscope.cn`) default to branch `"master"` (unlike HF's `"main"`), use separate cache directories (`~/.cache/modelscope/hub` vs `~/.cache/modelscope-cn/hub`) because `.ai` and `.cn` can hold different commit SHAs for the same repo ID, and never inherit `HF_TOKEN`.
   - ModelScope `/repo/files` (models) and paginated `/repo/tree` (datasets) return both `"Type": "tree"` directories and `"Type": "blob"` files, and already include per-file `Sha256` + `Size` so Phase 1 skips `HEAD` when `RepoInfo` is loaded. `internal/downloader` strips `Authorization` on cross-host LFS CDN redirects.

5. **Embedded Repositories and Disk Extractions**:
   - `hub.NewEmbed` reads in-memory without disk overhead when using `Open`, `ReadFile`, or `FetchFiles`.
   - However, calling `DownloadFile` or `DownloadFiles` on an embedded repo forces file extraction into `os.TempDir()/go-huggingface-embed/<id>/` because the caller explicitly requested filesystem paths.

6. **TokenSpan Offsets Are Byte Positions**:
   - In `api.TokenSpan`, `Start` and `End` are **byte offsets** (not UTF-8 rune offsets). This enables fast zero-allocation slicing of Go strings: `originalText[span.Start:span.End]`. Any normalizer that changes string lengths must carefully map intermediate spans back to original byte positions.

7. **Tokenizer JSON Format Polymorphism**:
   - `tokenizer.json` files have polymorphic representations across HuggingFace models:
     - Vocab can be an object `{"token": id}` (WordPiece, BPE) OR a 2D array `[["token", score], ...]` (Unigram, where the integer token ID is the array index and the float is log probability).
     - Merges can be a string list `["token1 token2", ...]` OR a nested array `[["token1", "token2"], ...]`.
   - `hftokenizer.Model.UnmarshalJSON` explicitly handles both formats.

8. **Transformer Causal Mask Defaults**:
   - `transformer.LoadModel` automatically detects whether to use a causal mask based on the loaded model configuration (`true` for autoregressive decoders like Gemma, LLaMA, KaLM, Qwen, or Muse Glimmer; `false` for bidirectional encoders like BERT).
   - If unknown, it defaults to **true** (the standard for modern LLMs and the GoMLX default).
   - Callers can inspect the setting via `hfModel.UseCausalMask()` and explicitly override it via `hfModel.WithCausalMask(bool)`.

9. **DFlash2 Speculative Decoding & Shared Donated Stores**:
   - DFlash2 draft models share the target model's raw token embeddings and raw LM-head weights (without applying the target model's `FinalLogitScale` or `FinalLogitSoftCap` unless explicitly set in draft metadata).
   - When both target and draft executors share a single donated `model.Store`, enable `store.WithKeepUnusedOnDonate(true)` (on the GoMLX `model.Store`) so neither executor discards the other's weights during donation.
   - `gguf.SelectGGUFFile` / `SelectGGUFFileForVariant` automatically skip auxiliary `dflash*` files when selecting the target `.gguf` file.
   - Under `-teacher_forced` in `benchmarks/generate`, speculative blocks are verified directly against teacher tokens via `draft.VerifyTeacherForcedPreds` (keeping KV cache and target-parity telemetry exact without truncating matched draft tokens on target floating-point tie-breaks), and `-draft_block=0` automatically defaults to the teacher baseline's recorded `draft_block` (for `-ollama` runs, `/api/show` with `verbose=true` inspects `details.runner` + `DRAFT` / `draft.*` tensors and defaults to `5` on `llamacpp` via `options.draft_num_predict=4` or `8` on `mlx`, saving `draft_block` and `ollama_runner` with `-save`).
   - Verify hidden states (`[1, blockSize, D]`) are passed unsliced on-device directly to `dflash.Drafter` (which reserves extra KV cache slots for in-place tail `DynamicUpdateSlice` and masks out uncommitted slots `>= anchorPos`, avoiding both host D2H+H2D slicing and per-step Draft KV `Concatenate` copies).

10. **ModelOpt NVFP4 Scale Folding (`models/transformer/nvfp4.go`)**:
    - ModelOpt NVFP4 checkpoints store 2-nibble packed E2M1 weights alongside `F8_E4M3` per-16-element `weight_scale` tensors and scalar `weight_scale_2` tensors. `nvfp4.go` reads `F8_E4M3` bytes via `ReadTensorRawBytes`, decodes and multiplies them by `weight_scale_2`, and stores `BFloat16`/`Float32` scales with `compute.QuantFP4` metadata.

11. **Parquet 3-Level List Schema Compatibility (`ParquetFixListSchema`)**:
    - The Go `parquet-go` package expects repeated lists to follow a rigid standard schema with node names `"list"` and `"element"`.
    - Many HuggingFace parquet files use custom group/element node names for list fields.
    - `datasets.ParquetFixListSchema[T]` inspects the actual Parquet file schema and dynamically rewrites the Go struct's schema tree to match the file's naming conventions, preventing unmarshaling errors.

12. **Dynamic XLA Pooling in Sentence Transformers**:
    - Sentence pooling in `models/transformer/sentence.go` utilizes dynamic XLA operations (`DynamicBroadcastInDim`, `DynamicIota`, etc.) to support variable sequence lengths and padded batches without triggering recompilation or conditional graph branching.

13. **Model Profiling Instrumentation (`models/{transformer,sam2,timestral,tts/vits}`)**:
    - When GoMLX profiling annotations are enabled (`g.AnnotationsEnabled()`), model graph builders automatically push layer/block scopes (`scope.PushProfileScope(g)` / `g.PushAnnotationScope(...)`) with zero overhead when disabled.

14. **Standalone `benchmarks/` Sub-Module**:
    - Running `go test ./...` at the repo root does **not** compile or test `./benchmarks/...` because `benchmarks/` has its own `go.mod`. Always test `benchmarks/` separately (`cd benchmarks && go test ./...`) when touching APIs used by benchmarks.

15. **Tools Configured in `go.mod`**:
    - The repository declares development tools via `tool` directives in `go.mod` (Go 1.24+ standard):
      ```go
      tool github.com/gomlx/go-huggingface/cmd/generate_dataset_structs
      tool github.com/gomlx/go-huggingface/cmd/dataset_download
      ```

---

## 6. Testing & Tooling Guidelines

- **Running Unit Tests**:
  - Fast/offline unit tests (same as CI):
    ```bash
    go test -short ./...
    ```
  - Benchmarks sub-module unit tests:
    ```bash
    (cd benchmarks && go test ./...)
    ```
  - Full unit tests (requires cached models/datasets or active network connection):
    ```bash
    go test ./...
    ```
- **Running Full-Model Parity Tests (`modeltests/`)**:
  - Run a single model or variant on the default backend (`GOMLX_BACKEND`):
    ```bash
    go test -v -p=1 ./modeltests -modeltests -run TestModels/baai-bge-small-en-v1.5
    ```
  - Compare multiple backend configs or filter by tier/cache:
    ```bash
    go test -v -p=1 ./modeltests -modeltests -max_tier=small -cached_only -backends="go;cuda"
    ```
- **Using CLI Tools**:
  - Inspect model info:
    ```bash
    go run ./cmd/hubinfo Qwen/Qwen3-0.6B
    ```
  - Generate dataset struct:
    ```bash
    go run ./cmd/generate_dataset_structs -dataset HuggingFaceFW/fineweb
    ```
  - Download dataset partitions:
    ```bash
    go run ./cmd/dataset_download -config default -split train microsoft/ms_marco
    ```

---

## 7. Changelog Documentation (`docs/CHANGELOG.md`)
- Add an entry at the top of `docs/CHANGELOG.md` in each affected repository (e.g. `./compute`, `./gomlx`, `./go-huggingface`) documenting the corresponding change, organized per date of the change (`YYYY-MM-DD`).
- Specify the affected package(s) and concisely summarize the change, rationale, and any issue/PR reference if applicable.

---

## 8. Updated Agent Information (`.agents/AGENTS.md`)

- Each repository contains its own `.agents/AGENTS.md` file (symlinked from `GEMINI.md`), with a brief description of how the repo works, directories, conventions, and nuanced (non-obvious) concepts that one needs to be aware of for development and usage.
- Read these for each repository changed.
- Keep these updated whenever the code changes or new concepts/functionality are added.

---

## 9. Git Workflow Rules

- **Never `git commit` or `git push` changes before the user has reviewed them and explicitly asked to commit.** Always leave modified and new files uncommitted in the working tree for user review, except when explicitly asked to commit/push (for example, to review on a PR).

--

## 10. PR reviewing

- When doing a PR review, also check that the PR:
  - Adhere to conventions (per AGENTS.md)
  - Secure: it doesn't open any new opportunities for exploitation by bad actors.
  - It does what it intends.
  - It doesn't break other things ?
