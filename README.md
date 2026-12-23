# **go-huggingface**, download, tokenize and convert models from Hugging Face (or ModelScope). 

[![GoDev](https://img.shields.io/badge/go.dev-reference-007d9c?logo=go&logoColor=white)](https://pkg.go.dev/github.com/gomlx/go-huggingface?tab=doc)
[![Tests](https://github.com/gomlx/go-huggingface/actions/workflows/linux_amd64_tests.yaml/badge.svg)](https://github.com/gomlx/go-huggingface/actions/workflows/linux_amd64_tests.yaml)
[![Slack](https://img.shields.io/badge/Slack-GoMLX-purple.svg?logo=slack)](https://app.slack.com/client/T029RQSE6/C08TX33BX6U)
[![Documentation](https://img.shields.io/badge/docs-gomlx.github.io-blue.svg)](https://gomlx.github.io/)
[![Sponsor GoMLX](https://img.shields.io/badge/Sponsor-%E2%9D%A4-ea4aaa?logo=github)](https://github.com/sponsors/gomlx)

## 📖 Overview

Simple APIs for **downloading** (`hub`), **tokenizing** (`tokenizers`), (**experimental**) **model conversion** (`models/transformer`) of 
[Hugging Face🤗](https://huggingface.co) transformer models using [GoMLX](https://github.com/gomlx/gomlx), and last but not least, **datasets (parquet-based) downloading and scanning**.

Each component is independent, and only depends on what it needs -- `hub` has no dependency on `GoMLX`, `tokenizers` has no dependency on `parquet-go` (to parse datasets), etc.

It also provides a `bucket` library to bucketize sentences to be tokenized into buckets of increasing sizes (e.g.: powers-of-2, two-bits, etc.) with automatic padding, and
maximum delay configuration (for online systems).

See examples and benchmarks:

* [Benchmarks (`benchmarks/`)](https://github.com/gomlx/go-huggingface/tree/main/benchmarks):
  a dedicated Go sub-module (so benchmarks can also link [`onnx-gomlx`](https://github.com/gomlx/onnx-gomlx) without adding transitive dependencies to `go-huggingface`) containing:
  * [`benchmarks/embed`](https://github.com/gomlx/go-huggingface/tree/main/benchmarks/embed): a command-line benchmark and example for sentence embeddings over the MS MARCO dataset (supporting SafeTensors, GGUF, and ONNX models).
  * [`benchmarks/generate`](https://github.com/gomlx/go-huggingface/tree/main/benchmarks/generate): a command-line benchmark and example for autoregressive LLM text generation over Databricks Dolly 15k (`-dataset=dolly`) or SWE-bench Verified (`-dataset=swebench`) (supporting GoMLX models, Ollama, ONNX Runtime, and teacher-forced comparisons).
  * [`benchmarks/tts`](https://github.com/gomlx/go-huggingface/tree/main/benchmarks/tts): a Text-to-Speech (TTS) speed benchmark (defaulting to the opening 3 paragraphs of *Alice's Adventures in Wonderland*) and interactive CLI speech synthesizer (`-output` WAV export and `-audio` direct speaker playback).
* Pre-generated dataset schema packages under [`datasets/`](https://github.com/gomlx/go-huggingface/tree/main/datasets) *(note: example datasets previously under `examples/` have been moved under `/datasets/`; update imports from `github.com/gomlx/go-huggingface/examples/<name>` to `github.com/gomlx/go-huggingface/datasets/<name>`)*:
  * [`datasets/msmarco`](https://github.com/gomlx/go-huggingface/tree/main/datasets/msmarco): MS MARCO ranking and retrieval dataset (`microsoft/ms_marco`).
  * [`datasets/dolly`](https://github.com/gomlx/go-huggingface/tree/main/datasets/dolly): Databricks Dolly 15k instruction-following dataset (`databricks/databricks-dolly-15k`).
  * [`datasets/imagenet21k`](https://github.com/gomlx/go-huggingface/tree/main/datasets/imagenet21k): ImageNet-21K image classification dataset (`gmongaras/Imagenet21K`).
  * [`datasets/swebench`](https://github.com/gomlx/go-huggingface/tree/main/datasets/swebench): SWE-bench Verified software engineering issue dataset (`princeton-nlp/SWE-bench_Verified`).

### Models Known to Work

The models below are verified end-to-end against independent reference runtimes (PyTorch/HuggingFace and `llama.cpp`) in [`modeltests/`](https://github.com/gomlx/go-huggingface/tree/main/modeltests) (see [`docs/ModelTests.md`](https://github.com/gomlx/go-huggingface/blob/main/docs/ModelTests.md)).

Many other variants, or similar models also work, but we don't keep track of them.

Also, it's generally very easy to add support to new models (at least if they fit in my memory/GPU), just create an issue for models you would like to see supported. 

* **Generative LLMs**:
  * `Qwen/Qwen3.5-4B` (SafeTensors, BF16 — hybrid Gated DeltaNet + gated GQA)
  * `unsloth/Qwen3.5-4B-GGUF` (GGUF — e.g., `:Q4_0`, `:Q4_K_M`, etc.)
  * `google/gemma-4-E2B-it` and `google/gemma-4-E4B-it` (SafeTensors, BF16 — gated repos)
* **Sentence Embedders**:
  * `BAAI/bge-small-en-v1.5` (SafeTensors, FP32)
  * `sentence-transformers/all-MiniLM-L6-v2` (SafeTensors, FP32)
  * `ChristianAzinn/bge-base-en-v1.5-gguf` (GGUF, e.g., `:Q4_0`)
  * `second-state/All-MiniLM-L6-v2-Embedding-GGUF` (GGUF — all 13 quantizations: `Q2_K` through `Q8_0` and `F16`)
  * `tencent/KaLM-Embedding-Gemma3-12B-2511` (SafeTensors, BF16)
* **Text-to-Speech (TTS)**:
  * `facebook/mms-tts-eng` (and other `is_uroman: false` per-language `facebook/mms-tts-<iso639-3>` VITS checkpoints, SafeTensors, FP32 — see [`models/tts/README.md`](https://github.com/gomlx/go-huggingface/blob/main/models/tts/README.md))
* **Time-Series & Vision**:
  * `mistralai/Timestral-28M` and `mistralai/Timestral-123M` (time-series forecasting, `models/timestral`)
  * Segment Anything 2 (`models/sam2`)

### How To Specify A Model

`hub.New(spec)` (and CLI tools such as `hubinfo`, `benchmarks/embed`, and `benchmarks/generate`) accepts a repository specifier of the form:

```text
[<provider>://]<owner>/<repo>[@<revision>][:<variant>]
```

* **`<provider>://`** *(optional)*: Selects the remote hub provider:
  * `hf://` or `huggingface://` *(default when omitted)* — [Hugging Face Hub](https://huggingface.co) (default revision `main`, cache `~/.cache/huggingface/hub`).
  * `ms://` or `modelscope://` — [ModelScope International](https://www.modelscope.ai) (default revision `master`, cache `~/.cache/modelscope/hub`).
  * `ms-cn://` or `modelscope-cn://` — [ModelScope China](https://www.modelscope.cn) (default revision `master`, cache `~/.cache/modelscope-cn/hub`).
* **`<owner>/<repo>`**: Repository ID (e.g., `Qwen/Qwen3.5-4B`, `BAAI/bge-small-en-v1.5`, `unsloth/Qwen3.5-4B-GGUF`).
* **`@<revision>`** *(optional)*: Git branch, tag, or 40-character commit SHA to pin (defaults to `main` on Hugging Face or `master` on ModelScope). Programmatic equivalent: `repo.WithRevision(rev)`.
* **`:<variant>`** *(optional)*: Sub-variant selector, most commonly used to pick a specific GGUF quantization in multi-file `.gguf` repositories (e.g., `:Q4_K_M`, `:Q4_0`, `:UD-Q4_K_XL`, `:BF16`, or an exact `.gguf` filename). When omitted for a multi-file GGUF repository, `go-huggingface` automatically picks a default quantization (preferring `Q4_K_M`) while ignoring vision-projector `mmproj*` files unless explicitly requested. Programmatic equivalent: `repo.WithVariant(variant)`.

Examples:

* `Qwen/Qwen3.5-4B` — Hugging Face, default `main` revision, SafeTensors weights.
* `unsloth/Qwen3.5-4B-GGUF:Q4_0` — `Q4_0` quantization from the GGUF repo (`Qwen3.5-4B-Q4_0.gguf`).
* `unsloth/Qwen3.5-4B-GGUF@main:UD-Q4_K_XL` — explicit `main` revision and `UD-Q4_K_XL` quantization.
* `google/gemma-4-E4B-it@<commit-sha>` — pinned to an exact commit hash (skips the Hub revision-info lookup when cached).
* `ms://Qwen/Qwen3-0.6B` — ModelScope International (`www.modelscope.ai`), default `master` revision.
* `ms-cn://unsloth/Qwen3.5-4B-GGUF:Q4_K_M` — ModelScope China (`www.modelscope.cn`), `Q4_K_M` GGUF variant.


---

## Info/Download from HuggingFace Hub

**Package**: `github.com/gomlx/go-huggingface/hub`

It provides information from any repo in the Hub (models, datasets, etc.), and provides a very simple
API to download files, sharing the cache format with the original HuggingFace library (so both share the same cache).

### Preamble: Imports And Variables

```go
import (
    "fmt"
    "os"

    "github.com/gomlx/compute/support/humanize"
    "github.com/gomlx/go-huggingface/hub"
    "github.com/gomlx/go-huggingface/tokenizers"
)

var (
	// HuggingFace authentication token read from environment.
	// It can be created in https://huggingface.co
	// Some files may require it for downloading.
	hfAuthToken = os.Getenv("HF_TOKEN")

	// Model IDs we use for testing.
	hfModelIDs = []string{
		"google/gemma-2-2b-it",
		"sentence-transformers/all-MiniLM-L6-v2",
		"protectai/deberta-v3-base-zeroshot-v1-onnx",
		"KnightsAnalytics/distilbert-base-uncased-finetuned-sst-2-english",
		"KnightsAnalytics/distilbert-NER",
		"SamLowe/roberta-base-go_emotions-onnx",
	}
)
```

### List files for each model

```go
for _, modelID := range hfModelIDs {
	fmt.Printf("\n%s:\n", modelID)
	repo := hub.New(modelID).WithAuth(hfAuthToken)
	for fileInfo, err := range repo.IterFileInfos() {
		if err != nil { panic(err) }
		fmt.Printf("\t%s - %s\n", fileInfo.Name, humanize.Bytes(fileInfo.Size))
	}
}
```

The result looks like this:

```
google/gemma-2-2b-it:
	.gitattributes - 1.5 KiB
	README.md - 28.4 KiB
	config.json - 838 B
	generation_config.json - 187 B
	model-00001-of-00002.safetensors - 4.6 GiB
	model-00002-of-00002.safetensors - 229.5 MiB
	model.safetensors.index.json - 23.7 KiB
	special_tokens_map.json - 636 B
	tokenizer.json - 16.7 MiB
	tokenizer.model - 4.0 MiB
	tokenizer_config.json - 45.9 KiB
…
```

### ModelScope Support (International & China)

`hub.Repo` also supports [ModelScope](https://www.modelscope.ai) (`www.modelscope.ai`) and ModelScope China (`www.modelscope.cn`), so any model loader, tokenizer, or CLI tool that accepts a `*hub.Repo` works with ModelScope repositories seamlessly:

* **Spec prefixes in `hub.New(...)`**:
  * `ms://` or `modelscope://` → ModelScope International (`https://www.modelscope.ai`), cached under `~/.cache/modelscope/hub` (or `$MODELSCOPE_CACHE`).
  * `ms-cn://` or `modelscope-cn://` → ModelScope China (`https://www.modelscope.cn`), cached under `~/.cache/modelscope-cn/hub` (or `$MODELSCOPE_CN_CACHE`).
* **Isolated caches & credentials**: International (`.ai`) and China (`.cn`) registries use separate cache directories so differing commit histories for the same model ID never collide. Authentication reads `MODELSCOPE_API_TOKEN` (fallback `MODELSCOPE_SDK_TOKEN`), and `HF_TOKEN` is never sent to ModelScope. Endpoints can be overridden via `MODELSCOPE_ENDPOINT` / `MODELSCOPE_CN_ENDPOINT` or `Repo.WithEndpoint(...)`.

```go
// Using URI prefixes with hub.New (works anywhere a repo spec is accepted):
repo := hub.New("ms://Qwen/Qwen3-0.6B")       // International (www.modelscope.ai)
repoCN := hub.New("ms-cn://Qwen/Qwen3-0.6B")  // China (www.modelscope.cn)

// Or using convenience constructors (equivalent to the above):
repo = hub.NewModelScope("Qwen/Qwen3-0.6B")
repoCN = hub.NewModelScopeCN("Qwen/Qwen3-0.6B")

// Use the repo identically to a Hugging Face repo:
tok, err := tokenizers.New(repo)
configBytes, err := repo.ReadFile("config.json")
```

With the `hubinfo` CLI tool (or any benchmark CLI):

```bash
# Inspect a model on ModelScope International:
go run ./cmd/hubinfo ms://Qwen/Qwen3-0.6B

# Inspect a model on ModelScope China:
go run ./cmd/hubinfo ms-cn://Qwen/Qwen3-0.6B
```

### Local Copies and Saving Repositories

You can save a complete local copy of a repository to a target directory, making it independent of the HuggingFace cache directory. This is useful when bundling models in version control, Docker containers, or offline distributions.

#### Using `hubinfo` CLI tool

You can use the `hubinfo` command-line tool (`./cmd/hubinfo`) to inspect, save, and manage local repositories:

```bash
# Save a repository to a local directory:
go run ./cmd/hubinfo -save=/path/to/local/model Qwen/Qwen3-0.6B

# Save using hard links (to save disk space on the same filesystem):
go run ./cmd/hubinfo -save=/path/to/local/model -link_only Qwen/Qwen3-0.6B

# Save and delete the downloaded cache afterwards:
go run ./cmd/hubinfo -save=/path/to/local/model -delete_cache Qwen/Qwen3-0.6B

# Inspect a local directory repository:
go run ./cmd/hubinfo -local /path/to/local/model
```

#### Programmatically saving and loading local repositories

```go
// 1. Download and save the repository locally:
repo := hub.New("Qwen/Qwen3-0.6B")
if err := repo.Save("/path/to/local/model", false); err != nil {
    log.Fatalf("Failed to save repo: %v", err)
}

// Optionally delete the downloaded cache if you no longer need it:
if err := repo.DeleteCache(); err != nil {
    log.Printf("Failed to delete cache: %v", err)
}

// 2. Load the repository directly from the saved local directory:
localRepo := hub.NewLocal("/path/to/local/model")

// Use localRepo just like a normal Repo (no network requests are ever made):
tokenizer, err := tokenizers.New(localRepo)
```

### Embedded Models (`//go:embed`)

You can also embed an entire model repository directly into your compiled Go binary using Go's standard `embed` package and `hub.NewEmbed()`:

```go
import (
    "embed"
    "github.com/gomlx/go-huggingface/hub"
    "github.com/gomlx/go-huggingface/tokenizers"
)

// Embed the model files into the binary (e.g. tokenizer.json, config.json, model.safetensors):
//go:embed my_model/*
var embeddedModelFS embed.FS

func main() {
    // Create a Repo directly from the embedded filesystem:
    embedRepo := hub.NewEmbed(embeddedModelFS, "my_model")

    // Use embedRepo with any tokenizer or model parser without network requests or disk extraction:
    tokenizer, err := tokenizers.New(embedRepo)
    if err != nil {
        log.Fatalf("Failed to load embedded tokenizer: %v", err)
    }

    // Read files directly from memory:
    configBytes, err := embedRepo.ReadFile("config.json")
}
```


---

## HuggingFace Tokenizers

**Package**: `github.com/gomlx/go-huggingface/tokenizers`

The `tokenizers` package provides a generic `Tokenizer` API and a set of tokenizer implementations.

### Tokenize using the Go-only "SentencePiece" tokenizer (for all Gemma models)

* The output "Downloaded" message happens only when the tokenizer file is not yet cached, so only the first time:

```go
repo := hub.New("google/gemma-2-2b-it").WithAuth(hfAuthToken)
tokenizer, err := tokenizers.New(repo)
if err != nil { panic(err) }

sentence := "The book is on the table."
tokens := tokenizer.Encode(sentence)
fmt.Printf("Sentence:\t%s\n", sentence)
fmt.Printf("Tokens:  \t%v\n", tokens)
```

```
Downloaded 1/1 files, 4.2 MB downloaded         
Sentence:	The book is on the table.
Tokens:  	[651 2870 603 611 573 3037 235265]
```

### List tokenizer classes for each model

```go
for _, modelID := range hfModelIDs {
	fmt.Printf("\n%s:\n", modelID)
	repo := hub.New(modelID).WithAuth(hfAuthToken)
	config, err := tokenizers.GetConfig(repo)
	if err != nil { panic(err) }
	fmt.Printf("\ttokenizer_class=%s\n", config.TokenizerClass)
}
```

Results:

```
google/gemma-2-2b-it:
	tokenizer_class=GemmaTokenizer

sentence-transformers/all-MiniLM-L6-v2:
	tokenizer_class=BertTokenizer

protectai/deberta-v3-base-zeroshot-v1-onnx:
	tokenizer_class=DebertaV2Tokenizer
…
```


### Tokenize and "Bucketize" sentences (using "two-bits" bucketing strategy)

The library also provides the `github.com/gomlx/go-huggingface/tokenizers/bucket` package to
bucket sentences in similar length ones, which can then be used to create batches of tokens
with minimal padding.

It provides different bucketing strategies (e.g.: Power-of-2, Power-of-X, Two-Bits, etc.), 
and maximum latency waiting for buckets (for online usage), parallelization of tokenization,
and is very simple to use:

Example:
* Write individual sentences to `bucketsInputChan`.
* Read "batched" buckets from `bucketsOutputChan`.
* Close `bucketsInputChan` when done, it will automatically close
  `bucketsOutputChan` once all the buffers are drained.
* Wait for `wg` to finish.

```go
tokenizer := ... // see previous example

// Start bucket runner in a separate goroutine.
var wg sync.WaitGroup
bucketsInputChan := make(chan bucket.SentenceRef)
bucketsOutputChan := make(chan bucket.Bucket, 10)
bkt := bucket.New(tokenizer).
	ByTwoBitBucketBudget(8*1024, 16).  // ~8K total tokens per bucket, ~20% padding overhead
	WithMaxParallelization(-1)
wg.Go(func() {
	bkt.Run(bucketsInputChan, bucketsOutputChan)
})
...
```

### Tokenize for a [Sentence Transformer](https://www.sbert.net/) derived model, using the Rust-based [github.com/daulet/tokenizers](https://github.com/daulet/tokenizers) package

If you don't find a Go tokenizer, or if you need the most performant tokenizer (usually tokenization is not a bottleneck), you can also use the 
[github.com/daulet/tokenizers](https://github.com/daulet/tokenizers) package, which is based on a fast tokenizer written in Rust.

It requires installation of the built Rust library though, 
see [github.com/daulet/tokenizers](https://github.com/daulet/tokenizers) on how to install it, 
they provide prebuilt binaries.

> **Note**: `daulet/tokenizers` also provides a simple downloader, so `go-huggingface` is not strictly necessary -- 
> if you don't want the extra dependency and only need the tokenizer, you don't need to use it. `go-huggingface` 
> helps by also allowing the download of other files (models, datasets), and sharing the cache across different projects 
> with `huggingface-hub` (the Python downloader library).

```go
import dtok "github.com/daulet/tokenizers"

%%
modelID := "KnightsAnalytics/all-MiniLM-L6-v2"
repo := hub.New(modelID).WithAuth(hfAuthToken)
tokenizerBytes := must.M1(repo.ReadFile("tokenizer.json"))
tokenizer := must.M1(dtok.FromBytes(tokenizerBytes))
defer tokenizer.Close()
tokens, _ := tokenizer.Encode(sentence, true)

fmt.Printf("Sentence:\t%s\n", sentence)
fmt.Printf("Tokens:  \t%v\n", tokens)
```

```
Sentence:	The book is on the table.
Tokens:  	[101 1996 2338 2003 2006 1996 2795 1012 102 0 0 0…]
```



---

## Importing HuggingFace Transformer Models in GoMLX

**Package**: `github.com/gomlx/go-huggingface/models/transformer`

The `models/transformer` package allows downloading and inspecting HuggingFace transformer models, reading their configurations and weights, and building a `GoMLX` computation graph dynamically based on the model architectures (such as `sentence_transformers` pipelines).

> [!Tip]
> * There are other types of models supported under [go-huggingface/models/...](https://github.com/gomlx/go-huggingface/tree/main/models). E.g.: Sentence embedding, Timestral (foundational time-series model), etc.
> * With [`go-huggingface/.agents/AGENTS.md`](https://github.com/gomlx/go-huggingface/blob/main/.agents/AGENTS.md) as a context, along with [GoMLX Skills](https://github.com/gomlx/gomlx/tree/main/.agents/skills/golang-gomlx), any model not yet supported is usually just some 30 minutes away for your AI to implement. If you need some help or optimization, just reach out.


### Example with `tencent/KaLM-Embedding-Gemma3-12B-2511`

See full example in [`./examples/kalmgemma3/kalmgemma3_test.go`](https://github.com/gomlx/go-huggingface/blob/main/examples/kalmgemma3/kalmgemma3_test.go)

```go
import (
	"github.com/gomlx/go-huggingface/hub"
	"github.com/gomlx/go-huggingface/models/transformer"
	"github.com/gomlx/gomlx/ml/model"
)

// 1. Download configuration and weights from HuggingFace
repo := hub.New("tencent/KaLM-Embedding-Gemma3-12B-2511").WithAuth(hfAuthToken)
hfModel, err := transformer.LoadModel(repo)
if err != nil { panic(err) }
hfModel.WithCausalMask(true)
tokenizer := must1(hfModel.GetTokenizer())
padID, err := tokenizer.SpecialTokenID(api.TokPad)

// Print a summary of the model features and sizes:
fmt.Println(hfModel.Description())

// 2. Load the loaded weights to a GoMLX context
backend := compute.MustNew()
store := model.NewStore()
err := hfModel.LoadStore(backend, store)  // Load model weights into the store.

// 3. Build a GoMLX graph and executor for the model.
kalmExec, err := model.NewExec1(testBackend, testStore, func(scope *model.Scope, tokens *graph.Node) *graph.Node {
	x := hfModel.SentenceEmbeddingGraph(scope, tokens, nil)
	return graph.ConvertDType(x, dtypes.Float32)
})

// 4. Embed sentences ...
tokens := tokenzier.Encode(prompt)
embeddings := kalmExec.MustCall(tokens)

//...
```

### Fine-Tuning, Checkpoints, and Offline Model Distribution

When fine-tuning a transformer model with GoMLX, model variables are saved by GoMLX's checkpointing system ([`checkpoint.Handler`](https://pkg.go.dev/github.com/gomlx/gomlx/ml/model/checkpoint)). To make checkpoints fully self-contained and reloadable without re-downloading original base weights from HuggingFace Hub, `models/transformer` can export the model configuration and tokenizer files directly into the checkpoint directory.

#### Saving Configurations to a Checkpoint Directory

During training or setup, call `SaveToCheckpoint` to export all configuration files (`config.json`, `generation_config.json`, `modules.json`, etc.) and tokenizer files (`tokenizer.json`, `tokenizer_config.json`, `vocab.txt`, `*.model`) into a dedicated `hf/` sub-directory within the checkpoint directory:

```go
// Export configuration and tokenizer files into checkpointDir/hf:
err := hfModel.SaveToCheckpoint(checkpointDir)
if err != nil { panic(err) }
```

> **Alternative**: Use `hfModel.SaveConfigs(customDir)` to export configurations to an arbitrary directory if you are not using a standard GoMLX checkpoint directory.

#### Loading a Model from a Checkpoint

When reloading a saved model (for resumed training, evaluation, or inference), reload the architecture directly from the checkpoint directory. You **do not** need to re-download the base model or call `LoadStore`, as the fine-tuned weights are restored directly by GoMLX's checkpoint handler:

```go
import (
	"github.com/gomlx/go-huggingface/models/transformer"
	"github.com/gomlx/gomlx/ml/model"
	"github.com/gomlx/gomlx/ml/model/checkpoint"
)

// 1. Rebuild the model architecture from the checkpoint's hf/ directory (no network access required):
hfModel, err := transformer.LoadModelFromCheckpoint(checkpointDir)
if err != nil { panic(err) }

// 2. Load the fine-tuned weights from the GoMLX checkpoint into the store:
store := model.NewStore()
_, err = checkpoint.Build(store).Dir(checkpointDir).Done()
if err != nil { panic(err) }

// 3. The tokenizer is also immediately available from the checkpoint:
tokenizer, err := hfModel.GetTokenizer()
```

If your training script calls `hfModel.LoadStore(backend, store)` unconditionally, `LoadStore` automatically checks whether variables already exist in `store` (e.g., from a restored checkpoint). Existing checkpoint weights are preserved, and unneeded base weights are released immediately without leaking memory.

#### Packaging and Loading from In-Memory / Embedded Filesystems (`fs.FS`)

You can package your checkpoint and its `hf/` directory into a `.zip` archive or embed them into your binary with Go's `//go:embed`, and load the model directly with `LoadModelFromFS`:

```go
import (
	"archive/zip"
	"bytes"
	_ "embed"
	"io/fs"

	"github.com/gomlx/go-huggingface/models/transformer"
	"github.com/gomlx/gomlx/ml/model"
	"github.com/gomlx/gomlx/ml/model/checkpoint"
)

//go:embed model_checkpoint.zip
var zipBytes []byte

func LoadModel() (*transformer.Model, *model.Store, error) {
	// In Go 1.16+, *zip.Reader implements io/fs.FS:
	zipReader, err := zip.NewReader(bytes.NewReader(zipBytes), int64(len(zipBytes)))
	if err != nil { return nil, nil, err }

	// Load model architecture directly from the zip filesystem:
	hfModel, err := transformer.LoadModelFromFS(zipReader, "")
	if err != nil { return nil, nil, err }

	// Restore checkpoint weights from the embedded archive:
	store := model.NewStore()
	chkJSON, _ := fs.ReadFile(zipReader, "checkpoint.json")
	chkBin, _ := fs.ReadFile(zipReader, "checkpoint.bin")
	err = checkpoint.Build(store).FromEmbed(string(chkJSON), chkBin).Done()
	if err != nil { return nil, nil, err }

	return hfModel, store, nil
}
```



---

## HuggingFace Datasets

**Package**: `github.com/gomlx/go-huggingface/datasets`

The `datasets` package provides functionality to retrieve dataset information, download files and iterate over
individual records in a performant way.

We are going to use [HuggingFaceFW/fineweb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) as an example,
exploring its structure and downloading one of its sample files (~2.0 GiB of data) to parse the `.parquet` file.

First, you can use the `datasets` package to understand the dataset structure:

```go
import "github.com/gomlx/go-huggingface/datasets"

// Print dataset info: configurations, splits, sizes and features.
ds := datasets.New("HuggingFaceFW/fineweb").WithAuth(hfAuthToken)
fmt.Println(ds.String())
```

Outputs:

```
Dataset ID: HuggingFaceFW/fineweb
... (a large list of historical versions) ...
Config: default
  Features: date, dump, file_path, id, language, language_score, text, token_count, url
  Splits: train (25.9G records, 85.7 TiB, 675 files)

Config: sample-100BT
  Features: date, dump, file_path, id, language, language_score, text, token_count, url
  Splits: train (147.6M records, 438.4 GiB)

Config: sample-10BT
  Features: date, dump, file_path, id, language, language_score, text, token_count, url
  Splits: train (14.9M records, 46.7 GiB)

Config: sample-350BT
  Features: date, dump, file_path, id, language, language_score, text, token_count, url
  Splits: train (518.5M records, 1.4 TiB)
```

### Dataset Downloading Tool

The `./cmd/dataset_download` tool can be used to manage dataset downloads: it downloads, lists (`-list`) and deletes
(`-delete`) downloaded files.

```
$ go run ./cmd/dataset_download microsoft/ms_marco
Retrieving information for dataset "microsoft/ms_marco"...

Available configurations/splits for "microsoft/ms_marco":
  -config v1.1                      -split test            (1 files, total size: 19.5 MiB)
  -config v1.1                      -split train           (1 files, total size: 167.3 MiB)
  -config v1.1                      -split validation      (1 files, total size: 20.4 MiB)
  -config v2.1                      -split test            (1 files, total size: 194.9 MiB)
  -config v2.1                      -split train           (7 files, total size: 1.6 GiB)
  -config v2.1                      -split validation      (1 files, total size: 199.9 MiB)
```

### Parquet Structure 

The `./cmd/generate_dataset_structs` tool generates Go `struct`s to read the Parquet files for a dataset:

```bash
go run ./cmd/generate_dataset_structs -dataset HuggingFaceFW/fineweb
```

Outputs:

```go
//... (some info messages)...
type FinewebRecord struct {
	Text string `json:"text" parquet:"text"`
	ID string `json:"id" parquet:"id"`
	Dump string `json:"dump" parquet:"dump"`
	URL string `json:"url" parquet:"url"`
	Date string `json:"date" parquet:"date"`
	FilePath string `json:"file_path" parquet:"file_path"`
	Language string `json:"language" parquet:"language"`
	LanguageScore float64 `json:"language_score" parquet:"language_score"`
	TokenCount int64 `json:"token_count" parquet:"token_count"`
}
```

### Iterating (Reading) Over Parquet Files

With the `struct FinewebRecord` created, we can now iterate over the parquet files. The `IterParquetFromDataset` will 
iterate over all parquet records if allowed, but it will only download one file at a time, so since we only list 10 
rows, it will only download the first file (about 2.2Gb).

```go
var (
    FineWebID = "HuggingFaceFW/fineweb"
    FineWebConfig = "sample-10BT"
    FineWebSplit = "train"
)

// FinewwebRecord generated with github.com/gomlx/go-huggingface/cmd/generate_dataset_structs
type FinewebRecord struct {
	Text string `json:"text" parquet:"text"`
	ID string `json:"id" parquet:"id"`
	Dump string `json:"dump" parquet:"dump"`
	URL string `json:"url" parquet:"url"`
	Date string `json:"date" parquet:"date"`
	FilePath string `json:"file_path" parquet:"file_path"`
	Language string `json:"language" parquet:"language"`
	LanguageScore float64 `json:"language_score" parquet:"language_score"`
	TokenCount int64 `json:"token_count" parquet:"token_count"`
}

// TrimString returns s trimmed to at most maxLength runes. If trimmed it appends "…" at the end.
func TrimString(s string, maxLength int) string {
    if utf8.RuneCountInString(s) <= maxLength {
        return s
    }
    runes := []rune(s)
    return string(runes[:maxLength-1]) + "…"
}

%%
ds := datasets.New(FineWebID)
ds.Verbosity = 2
count := 0
const limit = 10
for row, err := range datasets.IterParquetFromDataset[FinewebRecord](ds, FineWebConfig, FineWebSplit) {
    if err != nil { panic(err) }
	fmt.Printf("Record #%02d:\tScore=%.3f Text=%q, URL=[%s]\n", count+1, row.LanguageScore, TrimString(row.Text, 50), TrimString(row.URL, 40))
    count++
    if count >= limit { break }
}
fmt.Printf("%d records read!", count)
```

Outputs:

```
Record #01:	Score=0.823 Text="|Viewing Single Post From: Spoilers for the Week …", URL=[http://daytimeroyaltyonline.com/single/…]
Record #02:	Score=0.974 Text="*sigh* Fundamentalist community, let me pass on s…", URL=[http://endogenousretrovirus.blogspot.co…]
Record #03:	Score=0.873 Text="A novel two-step immunotherapy approach has shown…", URL=[http://news.cancerconnect.com/]
Record #04:	Score=0.932 Text="Free the Cans! Working Together to Reduce Waste\nI…", URL=[http://sharingsolution.com/2009/05/23/f…]
Record #05:	Score=0.955 Text="ORLANDO, Fla. — While the Rapid Recall Exchange, …", URL=[http://supermarketnews.com/food-safety/…]
Record #06:	Score=0.954 Text="September 28, 2010\n2010 Season - Bowman pulls dow…", URL=[http://www.augustana.edu/x22236.xml]
Record #07:	Score=0.967 Text="Kraft Foods has taken the Cadbury chocolate brand…", URL=[http://www.fdin.org.uk/2012/01/kraft-la…]
Record #08:	Score=0.874 Text="You must be a registered member to view this page…", URL=[http://www.golivewire.com/forums/profil…]
Record #09:	Score=0.912 Text="|Facility Type:||Full Service Restaurant|\n|Inspec…", URL=[http://www.healthspace.com/Clients/VDH/…]
Record #10:	Score=0.925 Text="News of the Week\nBarrie Spring Studio Tour\nApril …", URL=[http://www.jillpricestudios.ca/artist/w…]
10 records read!
…
```



---

## HuggingFace ONNX models

**Package**: `github.com/gomlx/onnx-gomlx/onnx/`

The [ONNX-GoMLX project](https://github.com/gomlx/onnx-gomlx) can convert ONNX models to GoMLX.
It can be used for simple inference, fine-tuning, combining models, etc.
It can even export updated-weights back to the ONNX model.

The example below reads the `.onnx` model using a repo created with the package `hub`, creates a `tokenizer`,
uses the `bucket` to package a list of sentences into a padded batch, converts the model to a GoMLX model
and then executes it on the batch.


**Model**:  ONNX model for [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)

Only the first 3 lines are actually demoing `go-huggingface`.
The remainder lines uses [`github.com/gomlx/onnx-gomlx`](https://github.com/gomlx/onnx-gomlx)
to parse and convert the ONNX model to GoMLX, and then
[`github.com/gomlx/gomlx`](github.com/gomlx/gomlx) to execute the converted model
for a couple of sentences.

```go
import (
    "github.com/gomlx/compute"
    "github.com/gomlx/go-huggingface/tokenizers/bucket"
    onnxparser "github.com/gomlx/onnx-gomlx/onnx/parser"
    "github.com/gomlx/gomlx/core/graph"
    "github.com/gomlx/gomlx/ml/model"

    // Default backends.
    _ "github.com/gomlx/gomlx/backends/default"
)

%%
// Get ONNX model.
repo := hub.New("sentence-transformers/all-MiniLM-L6-v2").WithAuth(hfAuthToken)
onnxFile, err := repo.Open("onnx/model.onnx")
if err != nil { panic(err) }
defer onnxFile.Close()
onnxModel, err := onnxparser.FromReadSeeker(onnxFile)
if err != nil { panic(err) }

// Convert ONNX variables to a GoMLX store:
store := model.NewStore()
err = onnxModel.VariablesToScope(store.RootScope())
if err != nil { panic(err) }

// Tokenize sentences.
tokenizer := must.M1(tokenizers.New(repo))
sentences := []string{
    "This is an example sentence", 
    "Each sentence is converted"}
batchSize := len(sentences)
sentencesChan := make(chan bucket.SentenceRef, batchSize)
bucketChan := make(chan bucket.Bucket, 1)
bucketizer := bucket.New(tokenizer).ByTwoBitBucket(batchSize, 8)
var wg sync.WaitGroup
wg.Go(func() { bucketizer.Run(sentencesChan, bucketChan) })
wg.Go(func() { 
    for i, s := range sentences { sentencesChan <- bucket.SentenceRef{s, i} }
    close(sentencesChan)
})

// Create GoMLX model, and its executor:
miniLMExec := model.MustNewExec1(
    compute.MustNew(), store, 
    func (scope *model.Scope, tokenIDs *graph.Node) *graph.Node {
        tokenIDs = graph.Reshape(tokenIDs, batchSize, -1)
        mask := graph.LogicalNot(graph.IsZero(tokenIDs))
        return onnxModel.CallGraph(scope, tokenIDs.Graph(), map[string]*graph.Node{
            "input_ids": tokenIDs,
            "attention_mask": graph.ConvertDType(mask, dtypes.Int64),
            "token_type_ids": graph.ZerosLike(tokenIDs)})[0]
    })

// Loop over batches:
for bucket := range bucketChan {
    tokenIDs := bucket.Batch
    embeddings := miniLMExec.MustCall(tokenIDs)
    fmt.Printf("Tokens: \t%v\n", tokenIDs)
    fmt.Printf("Embeddings:\t%s\n", embeddings)
}
```

Output:

```
Tokens: 	[101 2023 2003 2019 2742 6251 102 0 101 2169 6251 2003 4991 102 0 0]
Embeddings:	[2][8][384]float32{
 {{0.03652, -0.01617, 0.1683, ..., 0.05541, -0.1644, -0.2968},
  {0.7242, 0.6394, 0.189, ..., 0.5943, 0.6209, 0.4898},
  {0.006568, 0.02115, 0.04448, ..., 0.3471, 1.318, -0.1673},
  ...,
  {0.5212, 0.6566, 0.561, ..., -0.03989, 0.04128, -1.404},
  {1.083, 0.714, 0.3987, ..., -0.2289, 0.3248, -1.031},
  {-0.1745, 0.1791, 0.5735, ..., 0.1578, 0.002306, -0.4539}},
 {{0.2801, 0.1163, -0.04202, ..., 0.271, -0.1684, -0.2962},
  {0.8735, 0.4541, -0.1089, ..., 0.1362, 0.4584, -0.2045},
  {0.475, 0.5726, 0.6299, ..., 0.6521, 0.5611, -1.327},
  ...,
  {0.4114, 1.094, 0.2384, ..., 0.8982, 0.3684, -0.7336},
  {0.1354, 0.5587, 0.2699, ..., 0.5424, 0.47, -0.5306},
  {0.2323, 0.2985, 0.1732, ..., 0.4245, 0.07187, -0.3455}}}
  ```

## 💖 Support the Project

If you find this project helpful, please consider [supporting our work through GitHub Sponsors](https://github.com/sponsors/gomlx).

Your contribution helps us (currently mostly [me](https://github.com/janpfeifer)) dedicate more time to maintenance
and add new features for the entire GoMLX ecosystem.

It also helps us acquire access (buying or cloud) to hardware for more portability: e.g.: ROCm, Apple Metal (GPU), 
Multi-GPU/TPU, NVidia DGX Spark, Tenstorrent, etc.

And we are happy to prioritize features for donations.
