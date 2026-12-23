# [SWE-bench Verified Dataset](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified)

A human-validated subset of 500 real-world GitHub software engineering issues and reference patches from popular Python repositories, curated by Princeton NLP and OpenAI.

This package contains a pre-generated Go struct schema (`gen_schema.go`, generated via `//go:generate`) for reading the
Parquet dataset using `github.com/gomlx/go-huggingface/datasets`.

For more information see:

* https://pkg.go.dev/github.com/gomlx/go-huggingface/datasets : The `datasets` package documentation.
* https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified : The dataset page on HuggingFace Hub.

## Generation Benchmark ([`benchmarks/generate`](../../benchmarks/generate))

You can browse or benchmark LLM generation on SWE-bench Verified using `-dataset=swebench`:

```bash
cd benchmarks

# Browse example #1 (default -n=1):
go run ./generate -dataset=swebench -ex=1

# Benchmark generation with a GoMLX model:
GOMLX_BACKEND=cuda go run ./generate -dataset=swebench -n=10 -model=meta-models/Muse-Glimmer-1.5-30B-GGUF -prompt_tokens=4096 -gen_tokens=256
```
