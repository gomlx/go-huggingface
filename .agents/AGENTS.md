# Developer Summary for AI Agents (`go-huggingface`)

Welcome to the `go-huggingface` codebase. This document is a comprehensive guide for AI developer agents modifying, extending, or debugging this repository.

---

## 1. Project Overview & Architectural Philosophy

[`go-huggingface`](file:///home/janpf/Projects/gomlx/go-huggingface) provides Go-native tools to interact with [HuggingFace](https://huggingface.co):
- **Hub Client (`hub`)**: Download and cache model, dataset, or generic repository files, inspect repo metadata, or work with local and embedded files.
- **Tokenizers (`tokenizers`)**: Pure Go implementations of HuggingFace tokenizers (WordPiece, BPE, Unigram) reading directly from `tokenizer.json`, plus SentencePiece model support.
- **Streaming Bucketing (`tokenizers/bucket`)**: Grouping sentences by length into discrete buckets (Power-of-2, Two-Bits) with padding minimization and latency limits.
- **Model Formats & Execution (`models/`)**: 
  - Safetensors parsing and zero-copy memory-mapped loading into GoMLX backends (`models/safetensors`).
  - GGUF binary format parsing and pure-Go dequantization (`models/gguf`).
  - HuggingFace transformer config translation to GoMLX computation graphs (`models/transformer`).
  - Text-to-Speech synthesis (`models/tts`, `models/tts/vits`) and pure-Go WAV audio I/O (`models/audio`).
  - Segment Anything 2 (SAM2) image backbone and mask decoder (`models/sam2`).
- **Parquet Datasets (`datasets`)**: On-demand downloading, schema inspection, and stream-reading of Parquet-backed HuggingFace datasets with automatic Go struct generation.

### Modularity & Dependency Decoupling
The packages are strictly decoupled:
- `hub` has **no** dependency on GoMLX or Parquet.
- `tokenizers` has **no** dependency on GoMLX, Parquet, or external CGo/Python libraries (unless using optional third-party wrappers like `daulet/tokenizers`).
- GoMLX (`github.com/gomlx/gomlx` and `github.com/gomlx/compute`) is only imported by `models/*` and example packages.

---

## 2. Package Directory Map

```
go-huggingface/
├── benchmarks/                  # Standalone Go sub-module (links onnx-gomlx without polluting root go.mod)
│   ├── embed/                   # MS MARCO sentence embedding benchmark CLI (SafeTensors, GGUF, ONNX)
│   ├── generate/                # Dolly 15k LLM text generation benchmark CLI (GoMLX, Ollama, teacher-forced)
│   ├── image_classification/    # ImageNet-21K image classification benchmark CLI (SafeTensors ViT/ResNet, ONNX, RAM/disk cache)
│   └── tts/                     # Text-to-Speech benchmark & CLI audio player (Alice in Wonderland, -audio, -output)
├── cmd/
│   ├── dataset_download/        # CLI tool to inspect, download, list, and delete dataset files
│   ├── generate_dataset_structs/ # CLI tool to generate Go structs from Parquet dataset schemas
│   └── hubinfo/                 # CLI tool to inspect metadata, save local copies, and manage cache
├── datasets/                    # HuggingFace datasets client, Parquet scanning & pre-generated dataset schemas
│   ├── dolly/                   # Dolly 15k Parquet dataset schema (`dolly.Record`)
│   ├── imagenet21k/             # ImageNet-21K Parquet image dataset schema (`imagenet21k.Record`) & streaming test
│   ├── msmarco/                 # MS MARCO Parquet dataset reader & schema
│   └── swebench/                # SWE-bench Verified coding issue dataset schema (`swebench.Record`)
├── docs/
│   ├── CHANGELOG.md             # Project change log (MANDATORY UPDATE ON EVERY FIX)
│   ├── GGUF-models.md           # Design & architecture guide for GGUF transformer models
│   ├── ModelTests.md            # Architecture & developer guide for full model tests (modeltests/)
│   └── TextToSpeech.md          # Design & architecture guide for TTS models (VITS / MMS-TTS)
├── examples/
│   ├── BAAI-bge-small-en-v1.5/  # BGE Small repo constants & README
│   ├── gemma4-e4bit/            # Gemma 4 E4B interactive generation demo
│   ├── kalmgemma3/              # KaLM-Gemma3 12B repo helpers & task prompts
│   ├── minilm-l6-v2-gguf/       # GGUF MiniLM repo constants
│   └── timestral/               # Timestral time-series forecasting CLI demo
├── hub/                         # Core HuggingFace Hub client (remote, local, and embed modes)
├── internal/
│   ├── downloader/              # Parallel download manager with FIFOSemaphore & atomic file locking
│   ├── files/                   # File utilities (tilde expansion, flock-based file locking)
│   ├── ollamaclient/            # Lightweight HTTP client for local Ollama server (used by benchmarks/generate)
│   └── py/                      # Python parity scripts (e.g., unigram_parity.py)
├── modeltests/                  # Unified opt-in (-modeltests) full-model parity test suite & generators
├── models/
│   ├── audio/                   # Pure-Go audio clip & WAV PCM16/Float32 I/O (zero GoMLX dependency)
│   ├── gguf/                    # GGUF parser, metadata extraction & k-quant dequantization
│   ├── image/                   # Image preprocessing graph operations & SafeTensors image classification (`image/classify`: ViT/DeiT, ResNet)
│   ├── safetensors/             # Safetensors reader, mmap integration & tensor iterators
│   ├── sam2/                    # Segment Anything 2 (SAM2) model architecture & Segmenter API
│   ├── timestral/               # Mistral Timestral time-series foundation model
│   ├── transformer/             # Transformer graph builder for GoMLX
│   └── tts/                     # Text-to-Speech umbrella facade & VITS/MMS-TTS implementation (`tts/vits`)
└── tokenizers/
    ├── api/                     # Tokenizer interface, TokenSpan, AnnotatedEncoding, EncodeOptions
    ├── bucket/                  # Sentence length bucketing (TwoBitBucket, ByPower, ByPowerBudget)
    ├── hftokenizer/             # Native Go tokenizer engine parsing tokenizer.json (BPE/WordPiece/Unigram)
    ├── sentencepiece/           # SentencePiece processor wrapper (via eliben/go-sentencepiece)
    └── vits/                    # Pure-Go VitsTokenizer reading tokenizer_config.json + vocab.json
```

---

## 3. Public Packages Deep-Dive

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
- **`hftokenizer`**:
  - Pure Go implementation that unmarshals `tokenizer.json`, or builds directly from embedded GGUF `tokenizer.ggml.*` metadata via `NewFromGGUF(config, GGUFTokenizerParams)` (supporting BERT WordPiece with `llama.cpp` `\u2581` PhantomSpace normalization, ByteLevel BPE, and SentencePiece Unigram).
  - Handles normalizers (BERT normalizer, lowercase, strip accents, replace), pre-tokenizers (whitespace, ByteLevel, Metaspace, BertPreTokenizer), models (BPE with byte fallback, WordPiece with `##` prefix, Unigram with Viterbi search), and post-processors (TemplateProcessing, BertProcessing, RobertaProcessing, ByteLevel, Sequence, including `trim_offsets`).
- **`tokenizers/bucket`**:
  - Asynchronously batches streamed sentences into discrete length buckets to minimize zero-padding overhead in neural network inputs.
  - Strategies:
    - `ByTwoBitBucket(batchSize, minSentenceLength)` / `ByTwoBitBucketBudget(tokensBudget, minSentenceLength)`: Buckets using values representable by 2 bits (e.g., 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64...). Restricts padding overhead to ~20% while providing binary/hardware-friendly shapes.
    - `ByPower(batchSize, minSentenceLength, base)` / `ByPowerBudget(tokenBudget, minSentenceLength, base)`.
    - `Unpadded()`: Emits each sentence individually without padding (`BatchSize = 1`, `SentenceLength = max(sentenceLength, 1)`), with a fast zero-copy pass-through path in `Run` for dynamic-shape backends.
  - Supports `WithMaxDelay(...)` to flush partial batches after a latency threshold in real-time streaming services.

### 3.3. `models/safetensors`
- Reads Safetensors files (single file or sharded models via `model.safetensors.index.json`).
- Uses `edsrzf/mmap-go` for direct memory-mapping.
- `IterTensorsFromRepo(repo)` streams tensors across shards with parallelized transfers directly into a `compute.Backend` device without redundant user-space copies.

### 3.4. `models/gguf`
- Parses GGUF v2/v3 files (magic `GGUF`, metadata key-values, tensor info headers).
- Features pure-Go dequantizers and raw `Uint8` GGML block loaders (`ReadTensorRaw`, `ToGGMLQuantType`) for standard and k-quant block formats:
  - `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `IQ4_NL`
  - `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`
- Provides multi-file `.gguf` quantization selection (`SelectGGUFFile`, preferring `Q4_K_M` first, `SelectGGUFFileForVariant` reading `hub.Repo.Variant()` such as `:Q4_K_M` or `:UD-Q4_K_XL`, overridable via `Model.WithFile`) and embedded tokenizer extraction (`File.TokenizerParams`, `File.LoadTokenizer`).
- Reads half-precision FP16 scales using `compute/dtypes/float16`.

### 3.5. `models/transformer`
- Maps HuggingFace SafeTensors and GGUF model architectures to GoMLX computation graphs (`github.com/gomlx/gomlx/ml/zoo/transformer`).
- Parses HuggingFace config stack (or synthesizes configuration, pooling, L2 normalization, and embedded tokenizers directly from `.gguf` metadata when JSON sidecars are omitted):
  - `config.json` (base config; optional for `.gguf` repositories)
  - `config_sentence_transformers.json` (sentence transformer pipeline settings)
  - `modules.json` (execution pipeline: Transformer -> Pooling -> Normalize)
  - `1_Pooling/config.json` (pooling strategy: mean, CLS, last-token; defaults to last-token for causal decoders and mean for bidirectional encoders when absent)
- Supports native quantized GGUF execution (`LoadStore` attaches `model.Quantization` metadata so GoMLX dispatches `nn.QuantizedDense` and `nn.QuantizedGather`), `WithGGUFFile(filename)`, `WithApproximateGelu(approx)`, RoPE positional embeddings (including partial RoPE and flat or per-layer-type `rope_parameters`), layer normalization, RMSNorm (including zero-centered `1 + weight`), multi-head/grouped-query attention (including gated attention outputs), hybrid Gated DeltaNet linear attention layers (e.g., Qwen3.5), and task prompts (`task_prompts.json`).

### 3.6. `models/sam2`
- Implements Facebook's Segment Anything 2 (SAM2) image architecture in GoMLX:
  - Hiera vision backbone with multi-scale feature pyramids.
  - Two-way attention mask decoder and prompt encoder (points and bounding boxes).
  - High-level [`Segmenter`](file:///home/janpf/Projects/gomlx/go-huggingface/models/sam2/segmenter.go) struct for interactive image segmentation with point and box prompts.

### 3.7. `datasets`
- Connects to HuggingFace datasets server (`datasets-server.huggingface.co`) or raw repository files.
- Inspects splits, configs, and column features.
- Iterates over remote Parquet datasets on-demand (`IterParquetFromDataset[T]`), downloading files one by one to avoid exhausting disk space.
- Codegen: [`GenerateGoStructFromParquet`](file:///home/janpf/Projects/gomlx/go-huggingface/datasets/codegen.go) automatically generates Go struct definitions with `json` and `parquet` struct tags matching a Parquet schema.

---

## 4. Internal Packages Scan

- **`internal/downloader`**:
  - [`FIFOSemaphore`](file:///home/janpf/Projects/gomlx/go-huggingface/internal/downloader/semaphore.go): Concurrency limiter with strict FIFO queuing to prevent starvation during massive parallel downloads. Supports context cancellation while queued and dynamic capacity resizing.
  - [`LockedDownload`](file:///home/janpf/Projects/gomlx/go-huggingface/internal/downloader/locked.go): Downloads into temporary `.part` files and atomically renames them to destination. Coordinates parallel processes using `.lock` files. Preserves existing cache on download failure.
- **`internal/files`**:
  - `ExecOnFileLock`: Inter-process file locking using `github.com/gofrs/flock` with jittered polling.
  - `ReplaceTildeInDir`: Expands `~` and `~user` paths into system home directories.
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
   - `transformer.LoadModel` automatically detects whether to use a causal mask based on the loaded model configuration (`true` for autoregressive decoders like Gemma, LLaMA, or KaLM; `false` for bidirectional encoders like BERT).
   - If unknown, it defaults to **true** (the standard for modern LLMs and the GoMLX default).
   - Callers can inspect the setting via `hfModel.UseCausalMask()` and explicitly override it via `hfModel.WithCausalMask(bool)`.

9. **Parquet 3-Level List Schema Compatibility (`ParquetFixListSchema`)**:
   - The Go `parquet-go` package expects repeated lists to follow a rigid standard schema with node names `"list"` and `"element"`.
   - Many HuggingFace parquet files use custom group/element node names for list fields.
   - `datasets.ParquetFixListSchema[T]` inspects the actual Parquet file schema and dynamically rewrites the Go struct's schema tree to match the file's naming conventions, preventing unmarshaling errors.

10. **Dynamic XLA Pooling in Sentence Transformers**:
    - Sentence pooling in `models/transformer/sentence.go` utilizes dynamic XLA operations (`DynamicBroadcastInDim`, `DynamicIota`, etc.) to support variable sequence lengths and padded batches without triggering recompilation or conditional graph branching.

11. **Tools Configured in `go.mod`**:
    - The repository declares development tools via `tool` directives in `go.mod` (Go 1.24+ standard):
      ```go
      tool github.com/gomlx/go-huggingface/cmd/generate_dataset_structs
      tool github.com/gomlx/go-huggingface/cmd/dataset_download
      ```

---

## 6. Testing & Tooling Guidelines

- **Running Tests**:
  - Run fast/offline unit tests (same as CI):
    ```bash
    go test -short ./...
    ```
  - Running full tests (requires cached models/datasets or active network connection):
    ```bash
    go test ./...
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
- Add an entry at the top of `docs/CHANGELOG.md` in each affected repository (e.g. `./compute`, `./gomlx`) documenting the corresponding change, organized per date of the change (`YYYY-MM-DD`).
- Specify the affected package(s) and concisely summarize the change, rationale, and any issue/PR reference if applicable.

--

## 8. Updated agent information (`.agents/AGENTS.md`)

- Each repository contains its own `.agents/AGENTS.md` file, with brief description on how the repo works, directories, conventions, nuanced (non-obvious) concepts that one needs to be aware for development and usage. 
- Read these for each repository changed.
- Keep these updated, if the code changes, or new concepts or functionality is added. 

--

## 9. Git Workflow Rules

- **Never `git commit` or `git push` changes before the user has reviewed them and explicitly asked to commit.** Always leave modified and new files uncommitted in the working tree for user review. Except if asked to do that -- sometimes one may want to review on the PR.

- **Model Instrumentation (`models/{transformer,sam2,timestral,tts/vits}`)**: When GoMLX profiling annotations are enabled (`g.AnnotationsEnabled()`), model graph builders automatically push layer/block scopes (`scope.PushProfileScope(g)` / `g.PushAnnotationScope(...)`) with zero overhead when disabled.
- **Standard CLI Profiling Flags (`benchmarks/{embed,generate,tts}`)**: All benchmarks expose GoMLX's standard `commandline.CreateProfileFlags()` (`-profile`, `-profile_output`, `-profile_format`, `-profile_view`, `-profile_warmup`, `-profile_steps`, `-profile_serve`). Note that `benchmarks/embed` moved the legacy `:6060` HTTP pprof toggle to `-pprof_http`.
