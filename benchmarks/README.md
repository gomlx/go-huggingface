# `go-huggingface` Benchmarks

This directory is a standalone Go sub-module (`github.com/gomlx/go-huggingface/benchmarks`) containing end-to-end benchmark CLIs for `go-huggingface` models across GoMLX backends.

It lives in its own `go.mod` so the benchmarks can depend on [`github.com/gomlx/onnx-gomlx`](https://github.com/gomlx/onnx-gomlx) (for benchmarking ONNX models alongside native SafeTensors and GGUF models) without introducing a circular or transitive dependency on `onnx-gomlx` in the root `github.com/gomlx/go-huggingface` module (including dataset packages like `datasets/msmarco`, `datasets/dolly`, `datasets/imagenet21k`, and `datasets/swebench`).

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

## [`generate/`](./generate) — LLM Text Generation Benchmark (Databricks Dolly 15k / SWE-bench Verified)

Downloads (and caches) either the [Databricks Dolly 15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) (`-dataset=dolly`, default) or [SWE-bench Verified](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified) (`-dataset=swebench`) dataset, prints sample records, and benchmarks autoregressive text generation (TTFT, prefill/decode tok/s, JIT compile time, `MaxRSS`) with GoMLX models (SafeTensors, GGUF, or ONNX GenAI models with `genai_config.json`) and/or a local Ollama server, including saved reference baselines (`generate/saved/`) and `-teacher_forced` evaluation.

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

## [`tts/`](./tts) — Text-to-Speech (TTS) Benchmark & Audio Player

Synthesizes speech using Hugging Face Text-to-Speech models (defaulting to `facebook/mms-tts-eng`, Meta AI's English MMS-TTS VITS checkpoint) and reports post-compilation wall time, audio duration, Real-Time Factor (`RTF` / `× realtime`), and `MaxRSS`. By default it synthesizes the opening three paragraphs of *Alice's Adventures in Wonderland* and discards the audio; it also supports writing WAV files (`-output`) and playing speech directly to the computer's speakers (`-audio`, with parallelized synthesis & playback on Linux, macOS, and Windows).

```bash
cd benchmarks

# Default benchmark (Alice in Wonderland, Ch. 1 ¶1-3; discards audio, prints wall time & MaxRSS):
GOEXPERIMENT=simd GOMLX_BACKEND=go go run ./tts
GOMLX_BACKEND=cuda go run ./tts

# Write synthesized speech to a WAV file:
go run ./tts -text="Hello world! How are you doing today?" -output=hello.wav

# Speak piped text directly through the computer's audio output (implicitly sets -quiet):
echo "Hello world! How are you doing today ?" | go run ./tts -audio

# Speak in another MMS-TTS language (e.g., Spanish, French, Portuguese):
echo "Hola mundo, ¿cómo estás hoy?" | go run ./tts -lang=spa -audio

# Stream WAV over SSH to a local player (Linux pw-play shown; use -output=-):
ssh galactica 'cd ~/Projects/gomlx/go-huggingface/benchmarks && echo "Hello over SSH!" | GOEXPERIMENT=simd GOMLX_BACKEND=go go run ./tts -output=-' | pw-play -
```

## [`image_classification/`](./image_classification) — Image Classification Benchmark (ImageNet-21K)

Streams images from [ImageNet-21K](https://huggingface.co/datasets/gmongaras/Imagenet21K) (`datasets/imagenet21k`), automatically decodes/interpolates/normalizes them in parallel via GoMLX datasets (`dataset.ParallelMapOnHost` + `dataset.Buffer`, with optional full RAM `-preload` and `-cache_dir` disk caching), runs SafeTensors (`models/image/classify`: ViT/DeiT, ResNet) or ONNX vision models, transfers `ArgMax` class IDs to host, and reports throughput (`img/s`, `ms/batch`, `ms/img`), JIT compile time, preload time, and `MaxRSS`.

```bash
cd benchmarks

# SafeTensors ViT-Base with full RAM preload (zero preprocessing overhead):
go run ./image_classification -model=google/vit-base-patch16-224 -limit=256 -batch=16 -preload

# SafeTensors ResNet-50 on the pure-Go CUDA backend:
GOMLX_BACKEND=cuda go run ./image_classification -model=microsoft/resnet-50 -limit=256 -batch=32 -preload

# Disk-cached preprocessed tensors (bounded RAM for large benchmarks):
go run ./image_classification -model=google/vit-base-patch16-224 -limit=1024 -batch=32 -cache_dir=/tmp/imagenet21k_cache
```
