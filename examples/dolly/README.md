# [Databricks Dolly 15k Dataset](https://huggingface.co/datasets/databricks/databricks-dolly-15k)

An open-source (CC-BY-SA-3.0) dataset of ~15,000 human-generated instruction-following records across diverse categories
(brainstorming, classification, closed QA, generation, information extraction, open QA, and summarization).

This package contains a pre-generated Go struct schema (`gen_schema.go`, generated via `//go:generate`) for reading the
Parquet dataset using `github.com/gomlx/go-huggingface/datasets`.

For more information see:

* https://pkg.go.dev/github.com/gomlx/go-huggingface/datasets : The `datasets` package documentation.
* https://huggingface.co/datasets/databricks/databricks-dolly-15k : The dataset page on HuggingFace Hub.

## Generation Benchmark ([`benchmarks/generate`](../../benchmarks/generate))

The Dolly 15k generation benchmark CLI lives in the [`benchmarks/`](../../benchmarks/) sub-module at [`benchmarks/generate`](../../benchmarks/generate) (so it can also link `onnx-gomlx` without pulling ONNX dependencies into this dataset package). It downloads (and caches) the dataset, prints sample records, and optionally generates and benchmarks responses with a HuggingFace model using GoMLX and/or a local Ollama server:

```bash
cd benchmarks

# Browse example #3 (default -n=1):
go run ./generate -ex=3

# Generate responses for 3 examples using a GoMLX model:
go run ./generate -n=3 -model=google/gemma-4-E2B-it -prompt_tokens=1024 -gen_tokens=128

# Generate responses using a local Ollama server:
go run ./generate -n=3 -ollama=gemma4:e2b-it-bf16

# Run both and compare generated outputs side-by-side:
go run ./generate -n=3 -model=google/gemma-4-E2B-it -ollama=gemma4:e2b-it-bf16

# Run Ollama once and save outputs, timings, speeds, and flags to a JSON file:
go run ./generate -n=50 -prompt_tokens=1024 -gen_tokens=512 -ollama=qwen3.5:4b --quiet -save=qwen3.5-4b-Q4_K_M

# Benchmark a GoMLX backend with teacher forcing against the saved reference (exact same sequence length, tracking exact matches):
GOMLX_BACKEND=cuda go run ./generate -n=50 -prompt_tokens=1024 -gen_tokens=512 -model=Qwen/Qwen3.5-4B -teacher_forced=qwen3.5-4b-Q4_K_M --quiet
```
