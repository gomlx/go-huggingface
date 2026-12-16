# Image Classification Benchmark (`benchmarks/image_classification`)

Benchmarks HuggingFace image classification models on [ImageNet-21K](https://huggingface.co/datasets/gmongaras/Imagenet21K) (`examples/ImageNet21K`) across GoMLX backends (`xla:cuda`, `cuda`, `xla:cpu`, `go`, `mps`, `mlx`).

## Supported Models

- **SafeTensors** (via `models/image/classify`):
  - **ViT / DeiT** (`ViTForImageClassification`), e.g. `google/vit-base-patch16-224` (default), `google/vit-large-patch16-224`, `google/vit-base-patch16-384`, `facebook/deit-base-patch16-224`.
  - **ResNet** (`ResNetForImageClassification`, with load-time BatchNorm folding), e.g. `microsoft/resnet-50`, `microsoft/resnet-18`, `microsoft/resnet-101`.
- **ONNX** (via `onnx-gomlx`): auto-detected when a repository provides `.onnx` files (or explicitly selected with `-dtype` / `-model=<repo>:<dtype>` / `-onnx_file`), inspecting `onnxModel.Inputs()` and `preprocessor_config.json` to match the model's exact layout (`NCHW` / `NHWC`), resolution, dtype, and normalization.
- **Data type / quantization selection (`-dtype`)**: when a repository provides multiple data type versions (e.g. `f32`, `f16`, `bf16`, `q8`/`quantized`, `int8`, `uint8`, `q4`, `q4f16`, `bnb4`) and neither `-dtype`, `-model=<repo>:<dtype>`, nor `-onnx_file` is specified, the CLI prints all recognized versions with their file paths and sizes and exits with an error so you explicitly pick one. Single-version repositories (e.g. `google/vit-base-patch16-224`, `microsoft/resnet-50`, `PaddlePaddle/PP-OCRv6_small_det_onnx`) are selected automatically.

## Dataset Pipeline & Buffering Modes

Images are decoded and automatically interpolated/cropped/normalized to the selected model's exact `InputSpec` using a parallel GoMLX dataset (`dataset.ParallelMapOnHost` + host batching + `dataset.Buffer`):

1. **Streaming buffered** (`-buffer=N`, default `4` batches): overlaps parallel CPU image decoding/resizing with accelerator inference.
2. **Full RAM preload** (`-preload`, or `-buffer=-1`, or `-buffer >= totalBatches`): materializes all preprocessed batches in host RAM *before* starting the benchmark timer so image decoding/resizing has zero impact on inference measurements (and supports `-repeat=K` to reuse the preloaded batches across multiple passes).
3. **Disk cache** (`-cache_dir=<dir>`): streams preprocessed, scaled, reshaped, and normalized image tensors to a compact binary cache file on disk (bounded RAM for datasets too large to hold in memory), then reads sequential batches from disk via a buffered GoMLX dataset on this and subsequent runs.

Only the `ArgMax` class IDs (`[batch] int32`) are transferred back to host to synchronize full computation, and then discarded (unless `-show=N` is set).

> [!NOTE]
> The full ImageNet-21K dataset is ~3.88 TB across 7,760 Parquet shards (~730 MB for shard `0000.parquet`, ~1,700 images per shard). `datasets.IterParquetFromDataset` downloads shards lazily one at a time, so keeping `-limit` modest (e.g. `256`–`1024`) only ever downloads the first shard.

## Examples

Run from the `benchmarks/` directory:

```bash
cd benchmarks

# Default SafeTensors ViT-Base with full RAM preload (zero preprocessing overhead):
go run ./image_classification -model=google/vit-base-patch16-224 -limit=256 -batch=16 -preload

# ResNet-50 on the pure-Go CUDA backend, repeating preloaded batches 4x:
GOMLX_BACKEND=cuda go run ./image_classification -model=microsoft/resnet-50 -limit=256 -batch=32 -preload -repeat=4

# Streaming mode with parallel CPU workers and prefetch buffer:
go run ./image_classification -model=google/vit-base-patch16-224 -limit=512 -batch=16 -workers=16 -buffer=4

# Disk-cached preprocessed images (for large benchmarks that don't fit in RAM):
go run ./image_classification -model=google/vit-base-patch16-224 -limit=1024 -batch=32 -cache_dir=/tmp/imagenet21k_cache

# Optional sanity check: print first 5 predictions and verify parity against the "go" backend:
go run ./image_classification -model=google/vit-base-patch16-224 -limit=64 -batch=16 -preload -show=5 -test_backend=go

# Multi-quantization ONNX repo (selecting FP16 via -dtype or inline :variant):
go run ./image_classification -model=Xenova/convnext-tiny-224 -dtype=f16 -limit=64 -batch=16 -preload
go run ./image_classification -model=bwbrook/tasmania-mewc-hgnetv2-b4:f16 -limit=64 -batch=16 -preload
```
