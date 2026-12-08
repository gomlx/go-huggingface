# Text-to-Speech (TTS) in Go with GoMLX (`models/tts`)

Package `github.com/gomlx/go-huggingface/models/tts` provides end-to-end **Text-to-Speech (TTS)** synthesis in pure Go using [GoMLX](https://github.com/gomlx/gomlx) and Hugging Face checkpoints, with zero Python, CGo (C bindings for Go), or external audio-library dependencies.

It currently supports the **VITS** (*Variational Inference with adversarial learning for end-to-end Text-to-Speech*) architecture—starting with Meta AI's **MMS** (*Massively Multilingual Speech*) per-language checkpoints (`facebook/mms-tts-eng` and hundreds of other `facebook/mms-tts-<iso639-3>` languages).

---

## Supported Checkpoints

| Model / Family | Format | Sample Rate | Inference Params | Notes |
| :--- | :--- | ---: | ---: | :--- |
| **`facebook/mms-tts-eng`** | SafeTensors (32-bit Floating Point, FP32) | 16 kHz | 28.4M (113.6 MB) | Verified end-to-end in [`modeltests/`](../../modeltests/) against PyTorch / Hugging Face `transformers` (`cosine = 1.000000` on FP32 CPU & CUDA). |
| **`facebook/mms-tts-<iso639-3>`** (`is_uroman: false` languages, e.g., `spa`, `fra`, `deu`, `por`, `ita`, `ara`, `rus`, `hin`, `vie`, …) | SafeTensors (FP32) | 16 kHz | ~28.4M | Works out of the box via `tts.RepoMMS("spa")`, etc. |
| **`facebook/mms-tts-<iso639-3>`** (`is_uroman: true` languages, e.g., `kor`, `cmn`, `jpn`) | SafeTensors (FP32) | 16 kHz | ~28.4M | Requires romanization before tokenization; attach a `vits.Romanizer` via `tts.WithTokenizer(...)` or pre-romanize the input text. |

> **Note on `facebook/mms-tts` vs. `facebook/mms-tts-<lang>`:**
> The monolithic `facebook/mms-tts` repository only distributes legacy Fairseq PyTorch `.pth` pickle checkpoints. `go-huggingface` targets the official per-language Hugging Face `transformers` SafeTensors repositories (`facebook/mms-tts-<iso639-3>`), downloading only the single language you need (~145 MB on disk; 113.6 MB loaded into memory after skipping training-only posterior layers).

---

## Quick Start: Go vs. Python (`transformers`)

### Python (Original Hugging Face `transformers` API)

```python
import torch
import scipy.io.wavfile
from transformers import VitsModel, AutoTokenizer

model_id = "facebook/mms-tts-eng"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = VitsModel.from_pretrained(model_id)

text = "Hello, welcome to GoMLX text to speech."
inputs = tokenizer(text, return_tensors="pt")

torch.manual_seed(555)
with torch.no_grad():
    waveform = model(**inputs).waveform

scipy.io.wavfile.write(
    "hello.wav",
    rate=model.config.sampling_rate,
    data=waveform.squeeze().cpu().numpy(),
)
```

### Go (`go-huggingface/models/tts`)

```go
package main

import (
	"log"

	"github.com/gomlx/compute"
	_ "github.com/gomlx/gomlx/backends/default"
	"github.com/gomlx/go-huggingface/hub"
	"github.com/gomlx/go-huggingface/models/tts"
)

func main() {
	backend := compute.MustNew()
	defer backend.Finalize()

	// Load English MMS-TTS (or tts.RepoMMS("spa"), hub.NewLocal(...), hub.NewEmbed(...)).
	repo := hub.New(tts.RepoMMSEng)
	synth, err := tts.NewSynthesizer(backend, repo)
	if err != nil {
		log.Fatal(err)
	}
	defer synth.Close()

	// Synthesize speech (random seed by default; pass WithSeed for reproducibility).
	clip, err := synth.Synthesize("Hello, welcome to GoMLX text to speech.").
		WithSeed(555).
		Done()
	if err != nil {
		log.Fatal(err)
	}

	// Write a standard 16-bit Pulse-Code Modulation (PCM) Waveform Audio File Format (WAV) file.
	if err := clip.SaveWAV("hello.wav"); err != nil {
		log.Fatal(err)
	}
}
```

### Key API Differences & Conveniences

| Feature | Python (`transformers`) | Go (`models/tts`) |
| :--- | :--- | :--- |
| **Model + tokenizer loading** | Separate `AutoTokenizer.from_pretrained` + `VitsModel.from_pretrained` | Single `tts.NewSynthesizer(backend, repo)` (auto-dispatches by `config.json` `model_type`) |
| **Multi-paragraph text** | Single utterance tensor only (manual splitting required) | Automatic sentence & paragraph splitting enabled by default (with 150 ms / 350 ms pauses); opt out via `.WithSentenceSplitting(false, 0, 0)` |
| **Deterministic vs. random prosody** | Random by default; `torch.manual_seed(555)` for reproducibility | Random by default; `.WithSeed(555)` for cross-backend reproducibility |
| **Speaking speed & expressiveness** | `model.speaking_rate`, `model.noise_scale`, `model.noise_scale_duration` | `.WithSpeakingRate(1.0)`, `.WithNoiseScale(0.667)`, `.WithNoiseScaleDuration(0.8)` |
| **Streaming chunk iteration** | Manual loop | `for chunk, err := range synth.Synthesize(text).IterChunks()` (enables overlapping synthesis and playback) |
| **WAV export** | Requires `scipy` / `soundfile` | Built-in pure-Go [`models/audio`](../audio/): `clip.SaveWAV(...)`, `clip.WriteWAV(w)`, `clip.SaveWAVFloat32(...)` |
| **Training-only weights** | Loaded into memory (`posterior_encoder`, `duration_predictor.post_*`) | Automatically skipped at load time (-21.7% memory) |

---

## Streaming Chunk Synthesis & Other Languages

```go
// Synthesize Spanish text chunk-by-chunk (e.g., to pipeline playback or streaming responses):
repo := hub.New(tts.RepoMMS("spa"))
synth, err := tts.NewSynthesizer(backend, repo)
if err != nil {
	log.Fatal(err)
}
defer synth.Close()

for chunk, err := range synth.Synthesize("Hola mundo. ¿Cómo estás hoy?").WithSpeakingRate(1.05).IterChunks() {
	if err != nil {
		log.Fatal(err)
	}
	// chunk.Audio is a mono *audio.Audio at 16000 Hz; chunk.PauseAfter is the suggested trailing pause.
	fmt.Printf("Chunk %d: %q -> %s\n", chunk.Index, chunk.Text, chunk.Audio.Duration())
}
```

For custom GoMLX computation graphs (direct access to Stage 1 `BuildTextAndDurationGraph` and Stage 2 `BuildFlowAndDecoderGraph`), import [`github.com/gomlx/go-huggingface/models/tts/vits`](./vits).

---

## Command-Line Tool & Benchmarks (`benchmarks/tts`)

The [`benchmarks/tts`](../../benchmarks/tts) command-line interface (CLI) benchmarks synthesis speed (on the opening three paragraphs of *Alice's Adventures in Wonderland* by default) and can also save WAV files or speak directly through your computer's audio device (Linux, macOS, Windows):

```bash
cd benchmarks

# Benchmark on pure-Go SIMD CPU (discards audio, prints post-compile wall time & MaxRSS):
GOEXPERIMENT=simd GOMLX_BACKEND=go go run ./tts

# Benchmark on pure-Go CUDA GPU:
GOMLX_BACKEND=cuda go run ./tts

# Save speech to a WAV file:
go run ./tts -text="Hello world! How are you doing today?" -output=hello.wav

# Speak directly through the computer's speakers (implicitly sets -quiet=true, pipelines synthesis & playback):
echo "Hello world! How are you doing today ?" | go run ./tts -audio

# Speak in French:
echo "Bonjour le monde ! Comment allez-vous aujourd'hui ?" | go run ./tts -lang=fra -audio
```

### Measured Performance (`facebook/mms-tts-eng`, ~1m18s of 16 kHz speech — Alice in Wonderland, Ch. 1, ¶1–3)

| Runtime / Backend | Load | Warmup / Compile | Synthesis Wall Time | Speed | Real-Time Factor (RTF) | MaxRSS |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **PyTorch CPU** (`transformers 5.13.1`, FP32) | — | ~300 ms | 3.00 s | 25.6× realtime | `0.0391` | 1.6 GiB |
| **GoMLX `xla:cpu`** (TwoBits bucketed, FP32) | 231 ms | 5.5 s | **2.4 s** | **32.1× realtime** | `0.0311` | 1.7 GiB |
| **GoMLX `go`** (`GOEXPERIMENT=simd`, AVX-512, dynamic, FP32) | 249 ms | **211 ms** | **2.4 s** | **33.3× realtime** | `0.0301` | 1.8 GiB |
| **PyTorch CUDA** (cuDNN FP32, NVIDIA RTX 5090) | — | ~1.0 s | 954 ms | 80.5× realtime | `0.0124` | 2.3 GiB |
| **PyTorch CUDA** (cuDNN TF32, NVIDIA RTX 5090) | — | ~300 ms | 282 ms | 272.5× realtime | `0.0037` | 2.4 GiB |
| **GoMLX `cuda:notf32`** (pure-Go CUDA, dynamic, strict FP32, RTX 5090) | 227 ms | **133 ms** | **171.9 ms** | **455.8× realtime** | `0.0022` | **849 MiB** |
| **GoMLX `cuda`** (pure-Go CUDA, dynamic, TF32, RTX 5090) | 229 ms | **136 ms** | **110.3 ms** *(92.7 ms steady-state)* | **710.4×** *(845.1×)* realtime | `0.0014` *(`0.0012`)* | **852 MiB** |
| **GoMLX `xla:cuda`** (TwoBits bucketed, TF32, RTX 5090) | 227 ms | 37.5 s | **107.4 ms** | **729.1× realtime** | `0.0014` | 3.4 GiB |

---

## Glossary

| Term / Acronym | Full Name & Meaning |
| :--- | :--- |
| **TTS** | **Text-to-Speech** — synthesizing spoken audio waveforms from written text. |
| **VITS** | **Variational Inference with adversarial learning for end-to-end Text-to-Speech** — an end-to-end neural speech synthesis architecture introduced by Jaehyeon Kim, Jungil Kong, and Juhee Son at ICML 2021 (*"Conditional Variational Autoencoder with Adversarial Learning for End-to-End Text-to-Speech"*, [arXiv:2106.06103](https://arxiv.org/abs/2106.06103)). VITS combines a Conditional Variational Autoencoder (CVAE), normalizing flows, a stochastic duration predictor, and a HiFi-GAN waveform decoder into a single model. |
| **MMS** | **Massively Multilingual Speech** — Meta AI's 2023 speech project (*"Scaling Speech Technology to 1,000+ Languages"*, Pratap et al., [arXiv:2305.13516](https://arxiv.org/abs/2305.13516)) providing VITS-based TTS checkpoints for over 1,100 languages. |
| **HiFi-GAN** | **High-Fidelity Generative Adversarial Network** — the neural vocoder architecture used as VITS's waveform decoder, upsampling acoustic features via transposed 1D convolutions and Multi-Receptive Field Fusion (MRF) residual blocks. |
| **MRF** | **Multi-Receptive Field Fusion** — parallel residual convolution blocks with different kernel sizes (3, 7, 11) and dilations (1, 3, 5) averaged inside HiFi-GAN to capture multi-scale acoustic patterns. |
| **RQS** | **Rational Quadratic Spline** — an invertible piecewise monotonic function used inside VITS's stochastic duration predictor normalizing flows (`VitsConvFlow`). |
| **DDS** | **Dilated Depthwise-Separable** (convolution) — lightweight dilated depthwise + pointwise 1D convolution blocks used in VITS's duration predictor. |
| **RTF** | **Real-Time Factor** — $\text{wall time} / \text{audio duration}$. Values $< 1.0$ mean synthesis is faster than real time (e.g., $\text{RTF} = 0.030$ is $33\times$ faster than real time). |
| **PCM / WAV** | **Pulse-Code Modulation** / **Waveform Audio File Format** — uncompressed linear digital audio encoding (`PCM16` = 16-bit signed integers) wrapped in the standard RIFF/WAVE container (`.wav`). |
| **ISO 639-3** | Three-letter international language codes used to identify MMS-TTS repositories (e.g., `eng`, `spa`, `fra`, `deu`, `por`, `ara`). |
| **uroman** | Universal Romanizer (ISI/NLP) — converts non-Latin scripts into Romanized ASCII characters for MMS-TTS languages trained with `is_uroman: true`. |
| **FP32 / TF32** | **32-bit Floating Point** (IEEE 754) / **TensorFloat-32** (NVIDIA GPU matrix/convolution format using 10-bit mantissa with FP32 dynamic range). |
| **SIMD / JIT / RSS** | **Single Instruction, Multiple Data** (CPU vector instructions like AVX-512/NEON) / **Just-In-Time** (graph compilation) / **Resident Set Size** (physical RAM footprint; `MaxRSS` is peak RSS). |

For full architectural details, graph design, and backend parity notes, see [`docs/TextToSpeech.md`](../../docs/TextToSpeech.md).
