# `go-huggingface` Benchmarks

This directory is a standalone Go sub-module (`github.com/gomlx/go-huggingface/benchmarks`) containing end-to-end benchmark CLIs for `go-huggingface` models across GoMLX backends.

It lives in its own `go.mod` so the benchmarks can depend on [`github.com/gomlx/onnx-gomlx`](https://github.com/gomlx/onnx-gomlx) (for benchmarking ONNX models alongside native SafeTensors and GGUF models) without introducing a circular or transitive dependency on `onnx-gomlx` in the root `github.com/gomlx/go-huggingface` module (including dataset packages like `examples/msmarco` and `examples/dolly`).

Run commands from the `benchmarks/` directory (or from a workspace whose `go.work` includes `./benchmarks`):

## [`embed/`](./embed) — Sentence Embedding Benchmark (MS MARCO)

Embeds passages from the [MS MARCO](https://huggingface.co/datasets/microsoft/ms_marco) dataset and reports throughput (passages/s and tokens/s) and peak memory (`MaxRSS`). Supports SafeTensors, GGUF, and ONNX models across any GoMLX backend.

```bash
cd benchmarks

# Benchmark a SafeTensors embedding model:
go run ./embed -model=BAAI/bge-small-en-v1.5 -limit=1000 -warmup

# Benchmark a GGUF quantized embedding model:
go run ./embed -model=second-state/All-MiniLM-L6-v2-Embedding-GGUF:Q4_K_M -limit=1000 -warmup

# Benchmark an ONNX embedding model (via onnx-gomlx):
go run ./embed -model=KnightsAnalytics/all-MiniLM-L6-v2 -limit=1000 -warmup
```

## [`generate/`](./generate) — LLM Text Generation Benchmark (Databricks Dolly 15k)

Downloads (and caches) the [Databricks Dolly 15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) instruction-following dataset, prints sample records, and benchmarks autoregressive text generation (TTFT, prefill/decode tok/s, JIT compile time, `MaxRSS`) with GoMLX models (SafeTensors, GGUF, or ONNX GenAI models with `genai_config.json`) and/or a local Ollama server, including saved reference baselines (`generate/saved/`) and `-teacher_forced` evaluation.

```bash
cd benchmarks

# Browse example #3 (default -n=1):
go run ./generate -ex=3

# Generate responses for 3 examples using a GoMLX model:
go run ./generate -n=3 -model=google/gemma-4-E2B-it -prompt_tokens=1024 -gen_tokens=128

# Benchmark an ONNX GenAI model (reads genai_config.json + tokenizer.json, runs via onnx-gomlx):
GOMLX_BACKEND=cuda go run ./generate -n=11 -model=KnightsAnalytics/qwen3-4B-int4 -prompt_tokens=1024 -gen_tokens=512 --quiet -teacher_forced=generate/saved/ort-gpu-qwen3-4b-int4.json

# Run ONNX Runtime (ORT) directly on CUDA and save outputs/timings as a reference baseline:
go run ./generate -n=11 -ort=KnightsAnalytics/qwen3-4B-int4 -ort_ep=cuda -prompt_tokens=1024 -gen_tokens=512 --quiet -save=generate/saved/ort-gpu-qwen3-4b-int4.json

# Compare GoMLX and ORT side-by-side:
GOMLX_BACKEND=cuda go run ./generate -n=3 -model=KnightsAnalytics/qwen3-4B-int4 -ort=KnightsAnalytics/qwen3-4B-int4 -ort_ep=cuda

# Generate responses using a local Ollama server:
go run ./generate -n=3 -ollama=gemma4:e2b-it-bf16

# Run both and compare generated outputs side-by-side:
go run ./generate -n=3 -model=google/gemma-4-E2B-it -ollama=gemma4:e2b-it-bf16

# Run Ollama once and save outputs, timings, speeds, and flags to a JSON file:
go run ./generate -n=50 -prompt_tokens=1024 -gen_tokens=512 -ollama=qwen3.5:4b --quiet -save=qwen3.5-4b-Q4_K_M

# Benchmark a GoMLX backend with teacher forcing against a saved reference:
GOMLX_BACKEND=cuda go run ./generate -n=50 -prompt_tokens=1024 -gen_tokens=512 -model=Qwen/Qwen3.5-4B -teacher_forced=generate/saved/ollama-gpu-qwen3.5-4b-Q4_K_M.json --quiet
```
