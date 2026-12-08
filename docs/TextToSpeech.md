# Text-to-Speech (TTS) Support Design (`go-huggingface`)

> **Status:** Implemented & Verified (2026-12-08)
>
> This document defines the architecture, public application programming interface (API), tokenization pipeline, GoMLX computation graph design, `modeltests` parity suite, `./benchmarks/tts` tool, and documentation for Text-to-Speech (TTS) model support in `go-huggingface`, starting with Meta AI's **MMS-TTS** (*Massively Multilingual Speech — Text-to-Speech*, `facebook/mms-tts-eng`) built on the **VITS** (*Variational Inference with adversarial learning for end-to-end Text-to-Speech*, Kim et al., ICML 2021) architecture.

---

## 1. Goals & Confirmed Milestones

1. **First-class TTS inference in pure Go + GoMLX**: Synthesize natural speech waveforms from text using Hugging Face TTS checkpoints across all GoMLX compute backends (`go`, XLA — Accelerated Linear Algebra — `xla`, NVIDIA CUDA `cuda`, Open Neural Network Exchange Runtime `onnx`, and Apple `mps`/`mlx`), with zero CGo (C bindings for Go), Python, or external audio-library dependencies.
2. **Confirmed Scope & Milestones**:
   - **Milestone 1 — Core VITS & `facebook/mms-tts-eng`**:
     - Support **per-language Hugging Face repositories only** (`facebook/mms-tts-<iso639-3>`, starting with `facebook/mms-tts-eng`). Do **not** support the monolithic Fairseq `.pth` `facebook/mms-tts` repo.
     - Pure-Go `VitsTokenizer` (supporting `facebook/mms-tts-eng` and all `is_uroman: false` MMS-TTS languages out of the box) and pure-Go WAV encoding/decoding (`models/audio/`).
     - Complete VITS inference model in GoMLX under `models/tts/` (`models/tts/vits/`).
   - **Milestone 2 — `modeltests` Golden Parity Suite**:
     - Add `facebook/mms-tts-eng` to [`./modeltests`](../modeltests/) with golden reference values generated and committed via Python using **`${HOME}/.venv/jax/bin/python`** (verified: `torch 2.13.0`, `transformers 5.13.1`, `safetensors 0.8.0`).
     - Validate token IDs, predicted durations, and waveform parity across GoMLX backends.
   - **Milestone 3 — `./benchmarks/tts` CLI & Audio Playback Tool**:
     - Add [`./benchmarks/tts`](../benchmarks/) inside the `benchmarks/` sub-module.
     - Default benchmark mode: warms up (Just-In-Time, JIT compile), synthesizes the first 3 paragraphs of *Alice's Adventures in Wonderland* (Project Gutenberg, public domain), discards the audio, and reports post-compilation wall time, audio duration, speed (`× realtime` / Real-Time Factor, RTF), and peak Resident Set Size (`MaxRSS`).
     - Supports piped `stdin` / `-text`, `-output=<file>` (WAV export), `-audio` (direct speaker playback on Linux, macOS, and Windows), and `-quiet` (automatically enabled by `-audio`) so interactive usage like `echo "Hello world! How are you doing today ?" | tts -audio` works cleanly.
   - **Milestone 4 — Documentation**:
     - Add [`models/tts/README.md`](../models/tts/README.md) with runnable Go examples and a side-by-side comparison against the original Python Hugging Face `transformers` API.
     - Link `models/tts/README.md` and `benchmarks/tts` from the root [`README.md`](../README.md) (and `benchmarks/README.md`), and add `facebook/mms-tts-eng` under *Models Known to Work*.
   - **Future Follow-ups (Post-V1)**:
     - Pluggable romanization (`is_uroman: true` MMS languages such as `kor`, `cmn`, `jpn`) and phonemization (`phonemize: true` VITS models such as `kakao-enterprise/vits-ljs` / Piper).
     - Additional TTS architectures under `models/tts/` (e.g., Kokoro, SpeechT5, Parler-TTS, Qwen3-TTS).
3. **Preserve strict package boundaries**:
   - `tokenizers/*` and `models/audio/` **never** import `gomlx` or `compute`.
   - Zero new external dependencies added to root `go.mod` or `benchmarks/go.mod`.

---

## 2. Repository Analysis: Per-Language `facebook/mms-tts-<lang>` Checkpoints

As confirmed, we exclusively target the official per-language Hugging Face `transformers` repositories (`facebook/mms-tts-<iso639-3>`, over 1,100 languages), ignoring the legacy Fairseq `.pth` repository (`facebook/mms-tts`):

- **Files per repo**: `config.json`, `model.safetensors`, `vocab.json`, `tokenizer_config.json`, `special_tokens_map.json`.
- **Convenience helpers**: `tts.RepoMMSEng = "facebook/mms-tts-eng"` and `tts.RepoMMS(lang string) string` → `"facebook/mms-tts-" + lang`.

### 2.1 Anatomy of `facebook/mms-tts-eng`

From inspecting `facebook/mms-tts-eng/config.json`, `tokenizer_config.json`, `vocab.json`, and `model.safetensors`:

- **Architecture**: `VitsModel` (Variational Inference with adversarial learning for end-to-end Text-to-Speech) — end-to-end text-to-waveform without a separate vocoder.
- **Audio output**: Mono `float32` waveform in `[-1, 1]` at **`sampling_rate = 16000` Hz** (upsampling product `8 × 8 × 2 × 2 = 256` samples per acoustic frame = 16 ms/frame).
- **Vocabulary**: 38 single-character entries (`a-z`, `0-6`, `'`, `-`, `_`, `–`, space). Notice `"k": 0` in `vocab.json` and `"pad_token": "k"` in `tokenizer_config.json` (an MMS-TTS export artifact where token ID `0` is overloaded as the VITS blank token).
- **Tensor & Parameter Breakdown** (`model.safetensors`, 762 tensors, 36.28M params, 145.1 MB FP32):

| Component | Tensors | Parameters | FP32 Size | Used at Inference? |
| :--- | ---: | ---: | ---: | :---: |
| `text_encoder` (6-layer relative-pos Transformer + 1D conv FFN) | 111 | 6,299,904 | 25.2 MB | **Yes** |
| `duration_predictor` (forward DDS conv + 4 RQS flows + affine) | 142 | 676,920 | 2.7 MB | **Yes** |
| `flow` (4 WaveNet residual coupling layers, weight-normed) | 112 | 7,102,080 | 28.4 MB | **Yes** |
| `decoder` (HiFi-GAN: 4 `ConvTranspose1d` + 12 MRF ResBlocks) | 155 | 14,327,424 | 57.3 MB | **Yes** |
| `posterior_encoder` (16-layer WaveNet) | 100 | 7,238,016 | 29.0 MB | **No (train-only)** |
| `duration_predictor.post_*` (posterior duration flows) | 142 | 640,248 | 2.6 MB | **No (train-only)** |
| **Total in checkpoint** | **762** | **36,284,592** | **145.1 MB** | |
| **Loaded for inference** | **520** | **28,406,328** | **113.6 MB** | **78.3% of file** |

Skipping `posterior_encoder.*` and `duration_predictor.post_*` during `LoadStore` immediately saves **31.6 MB (21.7%)** of device memory and 242 weight tensors with zero impact on inference.

---

## 3. Package Layout

Using **`models/tts/`** as the user-facing TTS entry point (with `models/tts/README.md`) and isolating architecture-specific internals cleanly (e.g., `models/tts/vits/`):

```text
go-huggingface/
├── tokenizers/
│   ├── tokenizers.go             # Pre-fetch vocab.json; register "VitsTokenizer"
│   └── vits/                     # Pure-Go VitsTokenizer (NO gomlx/compute dependency)
│       ├── vits.go               # Normalize, char filter, add_blank, Romanizer/Phonemizer hooks
│       └── vits_test.go
├── models/
│   ├── audio/                    # Pure-Go audio value & WAV I/O (NO gomlx/compute dependency)
│   │   ├── audio.go              # Audio{Samples []float32, SampleRate int}, Duration, PCM16, Concat
│   │   ├── wav.go                # WriteWAV / SaveWAV (16-bit PCM) & WriteWAVFloat32 / ReadWAV
│   │   └── wav_test.go
│   └── tts/                      # High-level TTS umbrella package & auto-dispatch by model_type
│       ├── README.md             # Usage guide & Go vs. Python transformers API comparison
│       ├── doc.go                # Package docs
│       ├── tts.go                # Synthesizer interface, Load/NewSynthesizer auto-dispatch, RepoMMS helpers
│       ├── chunk.go              # Sentence splitting & chunk concatenation helper
│       └── vits/                 # VITS / MMS-TTS implementation in GoMLX
│           ├── config.go         # VitsConfig (config.json)
│           ├── model.go          # LoadModel, LoadStore (weight-norm folding & ChannelsLast transpose)
│           ├── text_encoder.go   # VitsTextEncoder, VitsAttention (relative pos), VitsFeedForward
│           ├── duration.go       # VitsStochasticDurationPredictor, VitsDurationPredictor, branchless RQS
│           ├── flow.go           # VitsResidualCouplingBlock, VitsWaveNet
│           ├── decoder.go        # VitsHifiGan, HifiGanResidualBlock, ConvTranspose1d helper
│           ├── synthesizer.go    # VITS Synthesizer + fluent SynthesizeCall + dynamic/bucketed execution
│           └── vits_test.go      # Offline synthetic unit tests (-short safe)
├── benchmarks/
│   ├── README.md                 # Add benchmarks/tts section
│   └── tts/                      # TTS speed benchmark & interactive CLI audio player
│       ├── main.go               # Flags (-model, -lang, -text, -output, -audio, -quiet, -warmup, -seed, ...)
│       ├── alice.go              # Embedded first 3 paragraphs of Alice's Adventures in Wonderland
│       ├── play_linux.go         # Pipe WAV to pw-play / paplay / aplay / ffplay (zero CGo)
│       ├── play_darwin.go        # afplay (built into macOS)
│       └── play_windows.go       # PowerShell Media.SoundPlayer
└── modeltests/
    ├── tts_test.go               # Unified -modeltests harness for TTS models
    ├── testdata/
    │   └── facebook-mms-tts-eng/ # spec.json + reference token IDs, noises, & waveform.f32
    └── internal/generators/python/
        └── gen_tts.py            # PyTorch/HF reference generator (run with ~/.venv/jax/bin/python)
```

> **Why `models/tts/` + `models/tts/vits/`?**
> - End-users only need to import `github.com/gomlx/go-huggingface/models/tts` for common TTS tasks (`tts.NewSynthesizer(backend, repo)` auto-detects `"model_type": "vits"` from `config.json`), matching the ergonomic `models/tts/README.md` entry point.
> - Power users who want low-level GoMLX graph builders (`BuildTextAndDurationGraph`, `BuildFlowAndDecoderGraph`) or VITS-specific config can import `models/tts/vits` directly.
> - Future TTS models (Kokoro, SpeechT5, Parler-TTS, Qwen3-TTS) plug in cleanly as sibling sub-packages (`models/tts/kokoro`, etc.) behind the same `models/tts` facade.

---

## 4. Tokenizer Design (`tokenizers/vits`)

`facebook/mms-tts-*` repositories do **not** ship a `tokenizer.json`; they ship `tokenizer_config.json` (`"tokenizer_class": "VitsTokenizer"`) and `vocab.json`.

### 4.1 Integration with `tokenizers`
- Update [`tokenizers.New(repo)`](../tokenizers/tokenizers.go) to pre-fetch `vocab.json` when present (alongside `tokenizer_config.json`).
- Register `"VitsTokenizer"` via `tokenizers.RegisterTokenizerClass("VitsTokenizer", vits.New)` (blank-imported in `tokenizers/tokenizers.go`, just like `sentencepiece`).
- Keep `tokenizers/vits` 100% pure Go with **zero GoMLX/compute dependency**.

### 4.2 Exact Algorithm (Parity with `transformers`'s `VitsTokenizer`)

Given `tokenizer_config.json` (`add_blank`, `normalize`, `phonemize`, `is_uroman`, `language`, `pad_token`, `unk_token`) and `vocab.json` (`map[string]int`):

1. **Normalize casing (`normalize == true`)**:
   - Walk the input string; if a substring matches a vocab entry or added token verbatim (preserving any uppercase/multi-char tokens), keep it as-is; otherwise lowercase the rune.
2. **Language-specific character preprocessing**:
   - Mirror `_preprocess_char`: e.g., for `language == "ron"` (Romanian), replace `ț` (U+021B) with `ţ` (U+0163).
3. **Optional Romanization (`is_uroman == true`)**:
   - If the text contains any non-ASCII character (`> 0x7F`):
     - If a `Romanizer` hook is configured on the tokenizer, call `romanizer.Romanize(text, lang)`.
     - Otherwise, return an informative error explaining that the language requires `uroman` romanization before tokenization (matching `transformers`).
4. **Filter / Phonemize**:
   - If `phonemize == true`: invoke an optional `Phonemizer` hook (or return an error if none is attached).
   - Else if `normalize == true`: drop all runes not in `vocab.json` (which removes punctuation such as `,`, `.`, `!`, `?` for MMS-TTS) and `strings.TrimSpace`.
5. **Character split + blank interspersing (`add_blank == true`)**:
   - Convert remaining runes to token IDs using `vocab.json` (falling back to `unk_token` ID when `normalize == false`).
   - When `add_blank == true`, intersperse token ID `0` before, between, and after every token:

$$
[t_0, t_1, \dots, t_{n-1}] \;\longmapsto\; [0, t_0, 0, t_1, 0, \dots, 0, t_{n-1}, 0]
$$

   producing length $2n + 1$.
6. **Decoding & Annotations**:
   - `Decode(ids)`: if `add_blank && len(ids) > 1`, take odd indices `ids[1::2]` and concatenate their vocab strings.
   - `EncodeWithAnnotations(text)`: record exact UTF-8 byte spans in the original text for each character token, and zero-width spans for inserted blank tokens.
   - `SpecialTokenID(TokPad)` returns `0`.

### 4.3 Multilingual Coverage of MMS-TTS

| Language Category | Examples | `is_uroman` | Works in Milestone 1 (Pure Go)? |
| :--- | :--- | :---: | :---: |
| Latin, Cyrillic, Arabic, Devanagari, Vietnamese, etc. | `eng`, `spa`, `fra`, `deu`, `por`, `ita`, `nld`, `pol`, `rus`, `ara`, `hin`, `tur`, `vie` | `false` | **Yes — 100% out of the box** |
| Languages trained on Romanized text | `kor`, `jpn`, `cmn`, `tha`, `mya`, etc. | `true` | Requires `uroman` pre-processing (pluggable `Romanizer` interface; pure-Go port or external adapter in a later phase) |

---

## 5. VITS Architecture & GoMLX Computation Graph Design

### 5.1 Two-Stage Graph Architecture (Handling Data-Dependent Output Length)

A defining feature of VITS is that the acoustic sequence length $T_{\text{mel}}$ (and thus the final waveform length $T_{\text{audio}} = T_{\text{mel}} \cdot \prod \text{upsample\_rates} = 256 \cdot T_{\text{mel}}$) is **data-dependent** — it is computed from the runtime sum of predicted token durations:

$$
d_{b,i} = \left\lceil \exp(\log d_{b,i}) \cdot \text{mask}_{b,i} \cdot \frac{1}{\text{speaking\_rate}} \right\rceil, \qquad L_b = \max\!\left(1, \sum_{i=0}^{T_{\text{text}}-1} d_{b,i}\right)
$$

Static-shape JIT backends (XLA, ONNX, MPS) — and even dynamic-shape backends whose output dimensions are symbolic functions of input *shapes*, not input *values* — cannot dynamically allocate a tensor of length $T_{\text{mel}} = \max_b L_b$ inside the same compiled graph that computes $d_{b,i}$.

We therefore split inference cleanly into **two compiled GoMLX graphs** connected by a trivial (< 50 µs) host-side alignment bridge:

```mermaid
flowchart LR
    Text["Input Text"] --> Tok["VitsTokenizer (Go)<br/>input_ids [B, T_text]"]
    Tok --> S1["Stage 1 Graph (GoMLX)<br/>TextEncoder + DurationPredictor"]
    DurNoise["duration_noise [B, T_text, 2]"] --> S1
    S1 -->|"prior_means, prior_log_vars,<br/>log_duration"| Bridge["Host Alignment Bridge (Go)<br/>Compute L_b, T_mel (or bucket),<br/>alignIdx [B, T_mel], outputMask"]
    Bridge -->|"alignIdx, outputMask"| S2["Stage 2 Graph (GoMLX)<br/>Gather Prior + Sample + Flow^-1 + HiFi-GAN"]
    S1 -->|"prior_means, prior_log_vars"| S2
    PriorNoise["prior_noise [B, T_mel, 192]"] --> S2
    S2 -->|"waveform [B, T_mel * 256]"| Post["Slice to L_b * 256 (Go)<br/>audio.Audio (16 kHz)"]
```

**Key benefits of the two-stage split**:
1. **Universal backend compatibility**: Works identically on `go`, `xla`, `cuda`, `onnx`, and `mps`/`mlx` with **zero new backend ops required in `compute`**.
2. **Efficient monotonic alignment (`Gather` instead of `MatMul`)**: In `modeling_vits.py`, expanding `prior_means [B, T_text, 192]` to `[B, T_mel, 192]` allocates a dense `[B, T_mel, T_text]` one-hot matrix `attn` and multiplies `attn @ prior_means` ($O(B \cdot T_{\text{mel}} \cdot T_{\text{text}} \cdot C)$). Since every output frame $t < L_b$ attends to **exactly one** input token index `alignIdx[b, t]`, `Gather(prior_means, alignIdx)` multiplied by `outputMask` is mathematically identical and reduces work to $O(B \cdot T_{\text{mel}} \cdot C)$.
3. **Independent shape management**:
   - On **dynamic-shape backends** (`go`, `cuda`): compile Stage 1 **once** for `[DynamicDim, DynamicDim]` and Stage 2 **once** for `[DynamicDim, DynamicDim, 192]` — zero recompilation for any text or audio length!
   - On **static-shape backends** (`xla`, `onnx`, `mps`/`mlx`): bucket `T_text` (Stage 1) and `T_mel` (Stage 2) independently using two-bit bucketing (`tokenizers/bucket`: `16, 24, 32, 48, 64, 96, 128, 192, 256, ...`) with explicit padding masks, and trim the output waveform to exact `L_b * 256` samples.
4. **Clean testing & debugging**: Stage 1 and Stage 2 can be validated independently against PyTorch golden outputs (`prior_means`, `durations`, `spectrogram`, `waveform`).

---

### 5.2 Tensor Layout: `ChannelsLast [B, T, C]` Everywhere

PyTorch's `modeling_vits.py` alternates between `ChannelsLast` (`[B, T, C]`) for Attention/LayerNorm and `ChannelsFirst` (`[B, C, T]`) for `Conv1d`/WaveNet/HiFi-GAN.

In GoMLX, **keeping `ChannelsLast [B, T, C]` consistently across both Stage 1 and Stage 2** is a major architectural and performance win:
- **`compute/gobackend` SIMD fast paths**: `compute/internal/gobackend/ops/convgeneral_simd.go` accelerates 1D convolutions (normalized to `H=1`) across **AVX-512, AVX2, NEON, and SME** *exclusively* for `ChannelsLast` (`[B, T, C_in]`, kernel `[K, C_in, C_out]`), including dilations and `1x1` unit convolutions!
- **`compute-cuda` direct 1D kernels**: `compute-cuda`'s vectorized `conv1d_depthwise_vec4_f32` kernel also operates on rank-3 `ChannelsLast` tensors (`[B, T, C]`, kernel `[K, 1, C]`).
- **Zero layout transposes inside the graph**: Eliminates every `.transpose(1, -1)` around `LayerNorm` (in `VitsDilatedDepthSeparableConv`, `VitsDurationPredictor`, `VitsEncoderLayer`, `VitsFeedForward`, and `VitsTextEncoder`).
- **One-time load-time kernel conversion**: Inside `LoadStore`, PyTorch `Conv1d` weights `[C_out, C_in, K]` are transposed once to `[K, C_in, C_out]` (and depthwise `[C, 1, K]` → `[K, 1, C]`), and `ConvTranspose1d` weights `[C_in, C_out, K]` are spatially reversed and transposed once to `[K_rev, C_in, C_out]`.

---

### 5.3 Detailed Component Mapping & GoMLX Subtleties

#### A. Weight Normalization Folding (at Load Time)
In `facebook/mms-tts-eng/model.safetensors`, all `VitsWaveNet` layers (`flow.flows.*.wavenet.{in_layers,res_skip_layers}.*`, and `cond_layer` in multi-speaker models) store PyTorch weight-normalized parameters as `weight_g [C_out, 1, 1]` and `weight_v [C_out, C_in, K]` (while newer PyTorch versions may export `parametrizations.weight.original0` / `original1`).

During `LoadStore`, we fold them once into standard convolution kernels:

$$
W_{o, i, k} = g_o \cdot \frac{V_{o, i, k}}{\sqrt{\sum_{i', k'} V_{o, i', k'}^2}}
$$

(computed in `float64` per output channel $o$ before casting to target dtype and transposing to `[K, C_in, C_out]`). This handles both legacy (`weight_g`/`weight_v`) and modern (`parametrizations.weight.original0`/`original1`) checkpoints, saves memory, and eliminates per-inference norm computation.

#### B. Text Encoder (`VitsTextEncoder`)
- **Embedding**: `layers.Embedding` (`[vocab_size, hidden_size]`), multiplied by $\sqrt{\text{hidden\_size}}$ (`sqrt(192)`), then masked by `paddingMask`.
- **Relative Positional Self-Attention (`VitsAttention`, `window_size = 4`, `num_heads = 2`, `head_dim = 96`)**:
  - **Scaling subtlety**: `query_states` is scaled by $\text{head\_dim}^{-1/2}$ *before* both $Q K^\top$ and $Q E_{\text{rel},k}^\top$.
  - **Dynamic-shape-safe relative bias**: PyTorch's `_get_relative_embeddings` / `_relative_position_to_absolute_position` uses runtime-dependent `Pad` and `Reshape` skewing tricks that break when `T_text` is `shapes.DynamicDim`. Instead, we use an exact, dynamic-shape-safe formulation:
    1. Compute `qRel = MatMul(Q, emb_rel_k^T)` of shape `[B, H, T, 2W+1]` (only `2*4+1 = 9` entries!).
    2. Append a zero column along the last axis → `[B, H, T, 2W+2]`.
    3. For indices $i, j \in [0, T)$, compute `offset = j - i + W`; map out-of-window positions (`|j - i| > W`) to the zero column `2W+1`, and gather along the last axis to produce `relPosBias [B, H, T, T]`!
    4. Similarly for `emb_rel_v`: for each query position $i$ and relative offset $d \in [-W, +W]$, gather `attnProbs[i, i+d]` (0 when $i+d \notin [0, T)$) into `[B, H, T, 2W+1]` and multiply by `emb_rel_v [2W+1, D]`!
    - This is mathematically bit-for-bit identical to PyTorch's skewing for **every** sequence length $T \ge 1$ (including $T \le W$), works seamlessly with dynamic `T`, and avoids materializing a `[T, T, D]` tensor.
- **Post-LN & 1D Conv FFN (`VitsFeedForward`)**:
  - Post-LayerNorm (`LayerNorm(residual + attn)` and `LayerNorm(residual + ffn)`).
  - FFN uses `Conv1d(192 -> 768, k=3)` → `ReLU` (or `config.hidden_act`) → `Conv1d(768 -> 192, k=3)` with asymmetric-safe padding `pad_left = (k-1)/2, pad_right = k/2` and explicit `* paddingMask` before `conv_1`, before `conv_2`, and after `conv_2`.
- **Prior Projection**: `Conv1d(192 -> 384, k=1)` * `paddingMask`, split into `prior_means` and `prior_log_variances` (`[B, T_text, 192]`).

#### C. Duration Predictor (`VitsStochasticDurationPredictor` & `VitsDurationPredictor`)
- **Dilated Depthwise-Separable Convolutions (`VitsDilatedDepthSeparableConv`)**:
  - 3 layers with `groups = 192` (`ChannelGroupCount(192)`), `k = 3`, dilations `3^i = 1, 3, 9`, padding `(k * d - d) / 2 = 1, 3, 9`, pointwise `1x1` conv, `LayerNorm` (`eps = 1e-5`), and **exact `erf` GELU** (`activation.Gelu`, matching PyTorch's `F.gelu`).
- **Branchless Inverse Rational Quadratic Spline (`VitsConvFlow`, `num_bins = 10`, `tail_bound = 5.0`)**:
  - PyTorch's `_unconstrained_rational_quadratic_spline` uses boolean compaction (`inputs[inside_interval_mask]`), which produces a dynamic 1D tensor unsupported in compiled graphs.
  - Because `VitsConvFlow` operates on `[B, T_text, 1]` (tiny — typically 50–200 floats!), we implement the **exact inverse RQS branchlessly** across all elements:
    1. `insideMask = (x >= -B) & (x <= B)`; `safeX = Where(insideMask, x, 0)`.
    2. Compute normalized `widths`, `cumwidths`, `heights`, `cumheights`, and `derivatives` (`min_derivative + Softplus(unnormalized_derivatives)` with boundary constant $\ln(\exp(1 - 10^{-3}) - 1)$ padded at both ends).
    3. Find bin index `binIdx = Clamp(ReduceSum(safeX[..., None] >= binLocations, axis=-1) - 1, 0, numBins-1)` (with `binLocations[..., -1] += 1e-6`), and select bin parameters via `OneHot(binIdx, numBins)` + `ReduceSum` (pure elementwise/reduction over 10 bins with trivial dynamic-shape support).
    4. Solve the quadratic equation:

$$
a = h(\delta - d_k) + (x - y_k)(d_k + d_{k+1} - 2\delta), \qquad b = h d_k - (x - y_k)(d_k + d_{k+1} - 2\delta), \qquad c = -\delta(x - y_k)
$$

$$
\text{root} = \frac{2c}{-b - \sqrt{\max(b^2 - 4ac, 0)}}, \qquad y = \text{root} \cdot w + x_k
$$

    5. Return `Where(insideMask, y, x)` (skipping `log_abs_det`, which is unused at inference).
- **Hugging Face Reverse-Flow Parity Quirk**:
  - In Hugging Face's `modeling_vits.py` (`VitsStochasticDurationPredictor.forward`, `reverse=True`):
    ```python
    flows = list(reversed(self.flows))
    flows = flows[:-2] + [flows[-1]]  # remove a useless vflow
    ```
    Because `self.flows` is `[ElementwiseAffine, ConvFlow_1, ConvFlow_2, ConvFlow_3, ConvFlow_4]`, `flows[:-2] + [flows[-1]]` evaluates `[ConvFlow_4, ConvFlow_3, ConvFlow_2, ElementwiseAffine]` (skipping `ConvFlow_1`). We will verify this directly against `${HOME}/.venv/jax/bin/python` (`transformers 5.13.1`) during golden-reference generation and match Hugging Face verbatim.
- **Deterministic Duration Predictor**: Also implemented (`conv_1 -> ReLU -> LayerNorm -> conv_2 -> ReLU -> LayerNorm -> proj`) for VITS models with `use_stochastic_duration_prediction: false`.

#### D. Inverse Normalizing Flow (`VitsResidualCouplingBlock` + `VitsWaveNet`)
- 4 coupling layers run in reverse (`3, 2, 1, 0`):
  - Channel flip (`Reverse(z, channelAxis)`).
  - Split along channel axis into `firstHalf`, `secondHalf` (96 channels each).
  - `conv_pre (96 -> 192, k=1)` → 4-layer `VitsWaveNet` (`in_layers` `k=5`, `dilation = wavenet_dilation_rate^i`, gated `tanh(h[:C]) * sigmoid(h[C:])`, `res_skip_layers` `k=1` accumulating residual + skip outputs) → `conv_post (192 -> 96, k=1)` → `mean`.
  - Update `secondHalf = (secondHalf - mean) * outputMask` (note: `log_stddev` is zero in `VitsResidualCouplingLayer`).

#### E. HiFi-GAN Waveform Decoder (`VitsHifiGan`)
- `conv_pre`: `Conv1d(192 -> 512, k=7, pad=3)`.
- 4 upsampling stages (`upsample_rates = [8, 8, 2, 2]`, `upsample_kernel_sizes = [16, 16, 4, 4]`, channels `512 -> 256 -> 128 -> 64 -> 32`):
  1. `activation.LeakyReluWith(x, config.LeakyReluSlope)` (`0.1`).
  2. **`ConvTranspose1d` lowered via GoMLX `ConvGeneral`**:
     - Given PyTorch `ConvTranspose1d(C_in, C_out, K, stride=S, padding=P)`:
     - Input dilation: `InputDilations(S)`.
     - Spatial padding: `PadAxes(compute.PadAxis{Start: K - 1 - P, End: K - 1 - P})` (for MMS-TTS: `[11, 11, 2, 2]`).
     - Stride: `1`.
     - Kernel: `Reverse(w, spatialAxis)` (pre-reversed and transposed to `[K, C_in, C_out]` once in `LoadStore`).
     - Output length: $((T - 1)S + 1 + 2(K - 1 - P)) - K + 1 = (T - 1)S - 2P + K = T \cdot S$.
     - *Verified*: All 5 GoMLX backends (`go`, `xla`, `cuda`, `onnx`, `mps`/`mlx`) already support `ConvGeneral` with `inputDilations`.
  3. **MRF (`HifiGanResidualBlock`)**: 3 parallel residual blocks (`k = 3, 7, 11`), each applying 3 residual pairs of `LeakyReluWith(0.1) -> Conv1d(d ∈ {1, 3, 5}) -> LeakyReluWith(0.1) -> Conv1d(d = 1) + residual`, averaged (`sum / 3`).
- **Final activation parity trap**:
  - Right before `conv_post`, `modeling_vits.py` calls `nn.functional.leaky_relu(hidden_states)` **without** passing `self.config.leaky_relu_slope`, so PyTorch uses its default slope **`0.01`** (NOT `0.1`). We must use `activation.LeakyReluWith(x, 0.01)` here!
- `conv_post`: `Conv1d(32 -> 1, k=7, pad=3, no bias)` → `Tanh` → squeeze channel axis → `waveform [B, T_mel * 256]`.

---

## 6. RNG, Determinism & Noise Injection

VITS requires two Gaussian noise tensors per utterance:
1. `duration_noise` of shape `[B, T_text, 2]` scaled by `noise_scale_duration` (default `0.8`).
2. `prior_noise` of shape `[B, T_mel, 192]` scaled by `noise_scale` (default `0.667`).

**Design (Host-side seeded RNG + explicit noise inputs)**:
- Generate `duration_noise` and `prior_noise` on the Go host using `math/rand/v2` (`rand.New(rand.NewPCG(seed, ...)).NormFloat64()`) and pass them as graph inputs to Stage 1 and Stage 2.
- **Benefits**:
  1. **Cross-backend determinism**: Same `WithSeed(seed)` produces identical speech on `go`, `xla`, `cuda`, `onnx`, and `mps`/`mlx`.
  2. **Zero overhead**: Both noise tensors are tiny (< 200 KB for a 5-second utterance, generated in < 0.2 ms).
  3. **Bit-accurate parity testing**: A testing option `WithNoiseTensors(durNoise, priorNoise)` lets `modeltests` inject the exact PyTorch `torch.randn` tensors exported by `gen_tts.py` and verify tight `float32` numerical parity (`maxAbsDiff` / RMSE / cosine similarity / SNR).
  4. **Deterministic zero-noise mode**: `WithNoiseScale(0).WithNoiseScaleDuration(0)` (or `WithDeterministic()`) removes randomness entirely.

---

## 7. Proposed Public API (`models/tts`, `models/tts/vits`, `audio`)

### 7.1 High-Level `models/tts` API (with Python Comparison)

**Python (`transformers`):**
```python
from transformers import VitsModel, AutoTokenizer
import torch, scipy.io.wavfile

tokenizer = AutoTokenizer.from_pretrained("facebook/mms-tts-eng")
model = VitsModel.from_pretrained("facebook/mms-tts-eng")

inputs = tokenizer("Hello, welcome to Hugging Face text to speech.", return_tensors="pt")
torch.manual_seed(555)
with torch.no_grad():
    waveform = model(**inputs).waveform

scipy.io.wavfile.write("hello.wav", model.config.sampling_rate, waveform.squeeze().numpy())
```

**Go (`go-huggingface/models/tts`):**
```go
package main

import (
	"log"

	"github.com/gomlx/compute"
	_ "github.com/gomlx/compute/gobackend"
	"github.com/gomlx/go-huggingface/hub"
	"github.com/gomlx/go-huggingface/models/tts"
)

func main() {
	backend := compute.MustNew()

	// Load any supported TTS repo (auto-detects "vits" from config.json).
	// Also supports tts.RepoMMS("spa"), hub.NewLocal(...), hub.NewEmbed(...).
	repo := hub.New(tts.RepoMMSEng)
	synth, err := tts.NewSynthesizer(backend, repo)
	if err != nil {
		log.Fatal(err)
	}
	defer synth.Close()

	clip, err := synth.Synthesize("Hello, welcome to GoMLX text to speech.").
		WithSpeakingRate(1.0).
		WithSeed(555).
		Done()
	if err != nil {
		log.Fatal(err)
	}

	// Pure-Go WAV export (16-bit PCM default, or SaveWAVFloat32).
	if err := clip.SaveWAV("hello.wav"); err != nil {
		log.Fatal(err)
	}
}
```

### 7.2 API Surface Summary

- **`models/tts`**:
  - `RepoMMSEng = "facebook/mms-tts-eng"`, `RepoMMS(lang string) string`
  - `NewSynthesizer(backend compute.Backend, repo *hub.Repo, opts ...Option) (Synthesizer, error)`: reads `config.json`, dispatches by `model_type` (initially `"vits"`), loads weights & tokenizer.
  - `Synthesizer` interface:
    - `Synthesize(text string) *SynthesizeCall`
    - `SamplingRate() int`
    - `Close()`
  - `SynthesizeCall` fluent builder:
    - `WithSpeakingRate(rate float64)` (defaults to `config.SpeakingRate`, `1.0`)
    - `WithNoiseScale(scale float64)` (defaults to `config.NoiseScale`, `0.667`)
    - `WithNoiseScaleDuration(scale float64)` (defaults to `config.NoiseScaleDuration`, `0.8`)
    - `WithSeed(seed uint64)`
    - `WithSpeakerID(id int)` (for multi-speaker VITS models)
    - `WithSentenceSplitting(enabled bool, silenceBetweenSentences time.Duration)` (splits multi-sentence / multi-paragraph text — essential for benchmarks like 3 paragraphs of *Alice in Wonderland*! — into sentence chunks with clean pauses between sentences)
    - `Done() (*audio.Audio, error)`
- **`models/tts/vits`** (low-level & VITS-specific access):
  - `LoadModel(repo *hub.Repo) (*Model, error)`
  - `Model.LoadStore(backend compute.Backend, store *model.Store) error` (optional `WithMMap(bool)` matching `benchmarks/embed` & `benchmarks/generate`)
  - `Model.BuildTextAndDurationGraph(...)`, `Model.BuildFlowAndDecoderGraph(...)`
  - `NewSynthesizer(backend, m)`, `NewSynthesizerWithStore(backend, m, store)`
  - `WithDynamicShapes(bool)` (auto-detected from `backend.Capabilities().DynamicShapes`)
  - `WithTokenizer(tok tokenizers.Tokenizer)` (for custom `Romanizer` / `Phonemizer`)
  - `WithNoiseTensors(durNoise, priorNoise)` (for deterministic golden parity tests)
- **`audio`** (pure Go, zero external deps):
  - `Audio{Samples []float32, SampleRate int, Channels int}`
  - `Duration() time.Duration`, `PCM16() []int16`
  - `WriteWAV(w io.Writer) error`, `SaveWAV(path string) error` (RIFF/WAVE 16-bit PCM)
  - `WriteWAVFloat32(w io.Writer) error`, `SaveWAVFloat32(path string) error` (IEEE float32 WAV)
  - `ReadWAV(r io.Reader) (*Audio, error)`
  - `Concat(silence time.Duration, clips ...*Audio) (*Audio, error)`

---

## 8. `./benchmarks/tts` Tool Design

Lives inside the standalone `benchmarks/` sub-module (`github.com/gomlx/go-huggingface/benchmarks/tts`), following the exact patterns of [`benchmarks/embed`](../benchmarks/embed) and [`benchmarks/generate`](../benchmarks/generate).

### 8.1 Usage Examples

```bash
cd benchmarks

# 1. Default benchmark: warm up + synthesize first 3 paragraphs of Alice in Wonderland,
#    discard audio, print wall time, audio duration, RTF / speedup, and MaxRSS:
go run ./tts

# 2. Benchmark on a specific backend (e.g., Go SIMD, CUDA, XLA):
GOEXPERIMENT=simd GOMLX_BACKEND=go go run ./tts
GOMLX_BACKEND=cuda go run ./tts

# 3. Synthesize to a WAV file:
go run ./tts -text="Hello world! How are you doing today?" -output=hello.wav

# 4. Speak directly through the computer's audio output (implicitly sets -quiet=true):
echo "Hello world! How are you doing today ?" | go run ./tts -audio

# 5. Speak in another MMS-TTS language (e.g., Spanish, French, Portuguese):
echo "Hola mundo, ¿cómo estás hoy?" | go run ./tts -lang=spa -audio

# 6. Speak AND still see timing/MaxRSS stats:
echo "Hello world!" | go run ./tts -audio -quiet=false
```

### 8.2 Flags & Behavior

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-model` | `facebook/mms-tts-eng` | Hugging Face model spec (`<owner>/<repo>[@<rev>][:<variant>]`). |
| `-lang` | `""` | Shorthand ISO 639-3 language code (e.g., `eng`, `spa`, `fra`, `por`); if set and `-model` was not explicitly overridden, selects `facebook/mms-tts-<lang>`. |
| `-text` | `""` | Input text to synthesize. If omitted and `stdin` is piped (not a TTY), reads all text from `stdin`. If neither `-text` nor piped `stdin` is provided, uses the built-in default benchmark text (first 3 paragraphs of *Alice's Adventures in Wonderland*, Project Gutenberg). |
| `-output` | `""` | Optional output `.wav` file path. If empty and `-audio` is false, generated audio is discarded (benchmark mode). |
| `-audio` | `false` | Play generated speech through the computer's audio output. **Implicitly sets `-quiet=true`** unless `-quiet` is explicitly specified on the command line (checked via `flag.Visit`). Also skips the untimed warmup pass by default when `-warmup` is not explicitly set, for fast interactive latency! |
| `-quiet` | `false` (or `true` when `-audio` is set) | Suppress backend info, model loading logs, and benchmark summary output. |
| `-warmup` | `true` (or `false` when `-audio` is set) | Run an untimed warmup synthesis pass before timing so JIT compilation is excluded from the reported wall time. |
| `-runs` | `1` | Number of timed runs (reports average/min/max when `> 1`). |
| `-rate` | `1.0` | Speaking rate multiplier (`> 1.0` faster, `< 1.0` slower). |
| `-seed` | `555` | RNG seed for reproducible prosody (`0` for random seed). |
| `-noise` | `0.667` | Prior latent `noise_scale`. |
| `-noise_duration` | `0.8` | Duration predictor `noise_scale_duration`. |
| `-mmap` | `false` | Use memory-mapped file I/O when loading safetensors weights (matching `benchmarks/embed` & `benchmarks/generate`). |
| `-set` | `""` | GoMLX store hyperparameter overrides. |

### 8.3 Default Benchmark Text (*Alice's Adventures in Wonderland*)

Embed the public-domain opening 3 paragraphs of Chapter I ("Down the Rabbit-Hole") from Project Gutenberg (`https://www.gutenberg.org/cache/epub/11/pg11-images.html#chap01`) in `benchmarks/tts/alice.go` (~1,650 characters, ~15 sentences, ~90–100 seconds of synthesized speech — an ideal realistic multi-paragraph benchmark that exercises sentence splitting, variable lengths, and steady-state decoder throughput!).

### 8.4 Benchmark Output Metrics

When not `-quiet`, print concise summary metrics matching `benchmarks/embed` and `benchmarks/generate`:
- Backend name/description (`backend.Name()`, `backend.Description()`) & model ID
- Load time + warmup/compile time
- Synthesized text stats (characters, chunks/sentences, tokens)
- **Wall time** (post-compilation), **Audio duration**, **Real-Time Factor** (`RTF = wall / audio`) & **Speed** (`audio / wall`, e.g., `12.4× realtime`)
- **MaxRSS** (via `support.MaxRSS()` formatted with `humanize.Bytes`)

### 8.5 Cross-Platform Audio Playback (`-audio`, Zero CGo / Zero External Deps)

Implement clean OS-specific playback in `benchmarks/tts/play_{linux,darwin,windows}.go` without adding CGo or external libraries:
- **Linux (`play_linux.go`)**: Encode WAV to an in-memory buffer / pipe and stream to stdin of the first available system player:
  1. `pw-play -` (PipeWire — modern Linux default, verified installed)
  2. `paplay -` (PulseAudio)
  3. `aplay -q -` (ALSA — verified installed)
  4. `ffplay -nodisp -autoexit -loglevel quiet -` (FFmpeg fallback)
- **macOS (`play_darwin.go`)**: Write WAV to a temporary file (`os.CreateTemp("", "gomlx-tts-*.wav")`), run `afplay <tmpfile>` (built into every macOS), and remove the temp file on completion.
- **Windows (`play_windows.go`)**: Write WAV to a temporary file and invoke `powershell -NoProfile -NonInteractive -Command "(New-Object Media.SoundPlayer '<path>').PlaySync()"` (or `winmm.dll`'s `PlaySoundW` via `syscall.NewLazyDLL` for zero subprocess overhead), cleaning up the temp file afterward.
- *Bonus*: When synthesizing multi-sentence text with `-audio`, we can even synthesize & play chunk-by-chunk (pipelining synthesis of sentence $k+1$ while sentence $k$ plays!) for near-instant time-to-first-audio!

---

## 9. `modeltests` Parity Verification & Implementation Plan

### 9.1 Golden Reference Generation (`${HOME}/.venv/jax/bin/python`)

Add `modeltests/internal/generators/python/gen_tts.py` (invoked with `${HOME}/.venv/jax/bin/python`, no `uv` download needed since `${HOME}/.venv/jax` already has `torch 2.13.0`, `transformers 5.13.1`, and `safetensors 0.8.0`):
- Runs `facebook/mms-tts-eng` on 3 canonical English test sentences:
  1. `"Hello, my dog is cute."` (short, standard HF README example)
  2. `"The quick brown fox jumps over the lazy dog in 2026!"` (digits + uppercase + punctuation stripping)
  3. `"GoMLX brings fast machine learning and text-to-speech synthesis directly to Go."` (longer multi-clause sentence with hyphen)
- Hooks `torch.randn` (or uses fixed `torch.manual_seed(555)` and records the exact `duration_noise` and `prior_noise` tensors generated inside `VitsModel.forward`) and writes into `modeltests/testdata/facebook-mms-tts-eng/`:
  - `spec.json` (model ID, type `"tts"`, architecture `"vits"`, tags `["tts", "vits", "safetensors"]`, tier `"small"`, expected token IDs, expected integer durations, sampling rate `16000`, tolerance thresholds)
  - `duration_noise.f32`, `prior_noise.f32` (exact injected noises per sentence)
  - `waveform.f32` (concatenated golden waveforms with per-sentence sample offsets in `spec.json`)
  - Optional `-debug_layers` tensors (`prior_means.f32`, `prior_log_vars.f32`, `spectrogram.f32`) for diagnosing any numerical discrepancy stage-by-stage.

### 9.2 `modeltests/tts_test.go`

Integrates seamlessly with existing `-modeltests`, `-backends`, `-max_tier`, `-cached_only`, `-tag=tts`, `-warmup`, and `-debug_layers` flags:
1. Verifies **exact token ID match** between `tokenizers/vits` and Python `VitsTokenizer`.
2. Injects golden `duration_noise` and `prior_noise` and verifies:
   - **Exact integer duration match** (and exact output sample length `L * 256`).
   - **Waveform parity**: cosine similarity (`>= 0.9999`), RMSE / SNR, and max abs diff across `go`, `xla:cpu`, `cuda`, `onnx:cpu` (and `mps`/`mlx` on Apple Silicon).
3. Records wall latency, RTF, and peak RSS in the unified `modeltests` summary table.

### 9.3 Phased Implementation Plan

1. **Phase 1 — Pure-Go Foundations (`audio/` & `tokenizers/vits/`)**:
   - Implement `audio/` (`Audio`, `PCM16`, `WriteWAV`/`SaveWAV`, `WriteWAVFloat32`, `ReadWAV`, `Concat`) + unit tests.
   - Implement `tokenizers/vits/` + registration & `vocab.json` pre-fetching in `tokenizers/tokenizers.go` + unit tests.
2. **Phase 2 — Golden Reference Generation (`modeltests/`)**:
   - Write `modeltests/internal/generators/python/gen_tts.py` and run it with `${HOME}/.venv/jax/bin/python` to generate and save `modeltests/testdata/facebook-mms-tts-eng/`.
   - Empirically confirm `VitsStochasticDurationPredictor`'s reverse-flow behavior and final `LeakyReLU(0.01)` slope on `transformers 5.13.1`.
3. **Phase 3 — VITS GoMLX Implementation (`models/tts/vits/` & `models/tts/`)**:
   - `config.go`, `model.go` (inference-only loading, weight-norm folding, `ChannelsLast` kernel transposition & `ConvTranspose1d` reversal).
   - Stage 1 (`text_encoder.go`, `duration.go`) and Stage 2 (`flow.go`, `decoder.go`).
   - High-level `Synthesizer`, `models/tts` facade, sentence chunking, and offline synthetic unit tests (`-short`-safe).
4. **Phase 4 — `modeltests/tts_test.go`, `./benchmarks/tts`, & Documentation**:
   - Wire `modeltests/tts_test.go` and verify passing parity across available backends (`go`, `xla`, `cuda`, `onnx`, etc.).
   - Implement `./benchmarks/tts` (with Alice in Wonderland default text, `-output`, `-audio`, `-quiet`, `-warmup`, `MaxRSS`, cross-platform playback).
   - Write `models/tts/README.md` (with Go vs. Python `transformers` side-by-side comparison) and link from root `README.md` and `benchmarks/README.md`.
   - Update `docs/CHANGELOG.md` and `.agents/AGENTS.md` (leaving working tree uncommitted for review).

---

## 10. Finalized Design Decisions

All open questions have been resolved:

1. **Audio package path**: **`models/audio`** (parallel to `models/image`, pure Go with zero GoMLX/compute dependency).
2. **Long-text sentence splitting**: **Enabled by default** in `Synthesizer.Synthesize` for multi-sentence / multi-paragraph inputs (single sentences pass through untouched; callers can opt out via `.WithSentenceSplitting(false, 0)`).
3. **Default RNG seed**: **Random seed by default** in the library API when `.WithSeed(...)` is omitted (matching PyTorch/Hugging Face `VitsModel`), while `./benchmarks/tts` defaults to `-seed=555` for reproducible benchmarks (`-seed=0` selects a random seed).
4. **Pipelined playback in `./benchmarks/tts -audio`**: **Parallelize synthesis and playback by default** using a producer/consumer goroutine pipeline so sentence $N+1$ is synthesized while sentence $N$ is playing.

---

## 11. Verification Results & Glossary

### 11.1 `modeltests` Parity Results (`facebook/mms-tts-eng`)

Verified against PyTorch `2.13.0` / Hugging Face `transformers 5.13.1` (`${HOME}/.venv/jax/bin/python`) with exact token ID and exact per-token integer duration matches on all test cases:

| Backend | Load | Warmup | Infer (5.9s audio) | RTF | Cosine Sim | RMSE | Max Abs Diff |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`go` (`GOEXPERIMENT=simd`, CPU FP32)** | 244 ms | 97 ms | 197 ms | `0.033` (30×) | `1.000000` | `0.000015` | `0.000421` |
| **`xla:cpu` (CPU FP32, TwoBits)** | 223 ms | 483 ms | 586 ms | `0.099` (10×) | `0.999999` | `0.000161` | `0.004368` |
| **`xla:cuda` (RTX 5090, TF32, TwoBits)** | 222 ms | 5.0 s | 5.0 s | `0.846` | `0.997849` | `0.006829` | `0.178045` |
| **`cuda` (RTX 5090, TF32)** | 227 ms | 437 ms | 43 ms | `0.007` (137×) | `0.997017` | `0.008039` | `0.290443` |
| **`cuda:tf32=false` (RTX 5090, FP32)** | 238 ms | 170 ms | 54 ms | `0.009` (109×) | `1.000000` | `0.000019` | `0.000616` |

### 11.2 `./benchmarks/tts` Results (*Alice's Adventures in Wonderland*, Ch. 1 ¶1–3, ~1m18s audio)

| Runtime / Backend | Load | Warmup | Synthesis Wall Time | Speed | RTF | MaxRSS |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **PyTorch CPU** (eager FP32) | — | ~300 ms | 3.00 s | 25.60× realtime | `0.0391` | 1.6 GiB |
| **GoMLX `xla:cpu`** (TwoBits, FP32) | 231 ms | 5.5 s | **2.4 s** | **32.13× realtime** | `0.0311` | 1.7 GiB |
| **GoMLX `go`** (`GOEXPERIMENT=simd`, AVX-512, dynamic, FP32) | 249 ms | **211 ms** | **2.4 s** | **33.25× realtime** | `0.0301` | 1.8 GiB |
| **PyTorch CUDA** (cuDNN FP32, RTX 5090) | — | ~1.0 s | 954 ms | 80.54× realtime | `0.0124` | 2.3 GiB |
| **GoMLX `cuda`** (pure-Go CUDA, dynamic, TF32, RTX 5090) | 229 ms | **191 ms** | **364 ms** | **215.26× realtime** | `0.0046` | **1.0 GiB** |
| **PyTorch CUDA** (cuDNN TF32, RTX 5090) | — | ~300 ms | 282 ms | 272.46× realtime | `0.0037` | 2.4 GiB |
| **GoMLX `xla:cuda`** (TwoBits, TF32, RTX 5090) | 227 ms | 37.5 s | **107.4 ms** | **729.14× realtime** | `0.0014` | 3.4 GiB |

### 11.3 Glossary

| Acronym / Term | Full Name & Origin |
| :--- | :--- |
| **TTS** | **Text-to-Speech** — converting written text into spoken audio waveforms. |
| **VITS** | **Variational Inference with adversarial learning for end-to-end Text-to-Speech** — introduced by Jaehyeon Kim, Jungil Kong, and Juhee Son (ICML 2021, [arXiv:2106.06103](https://arxiv.org/abs/2106.06103)). Combines a Conditional Variational Autoencoder (CVAE), normalizing flows, a stochastic duration predictor, and a HiFi-GAN waveform decoder end-to-end. |
| **MMS** | **Massively Multilingual Speech** — Meta AI (2023, Pratap et al., [arXiv:2305.13516](https://arxiv.org/abs/2305.13516)), providing VITS TTS checkpoints for 1,100+ languages. |
| **HiFi-GAN** | **High-Fidelity Generative Adversarial Network** — neural vocoder using transposed 1D convolutions and Multi-Receptive Field Fusion (MRF) residual blocks. |
| **MRF** | **Multi-Receptive Field Fusion** — parallel residual convolution blocks with kernels (3, 7, 11) and dilations (1, 3, 5) averaged in HiFi-GAN. |
| **RQS** | **Rational Quadratic Spline** — monotonic piecewise rational quadratic transformation used in `VitsConvFlow`. |
| **DDS** | **Dilated Depthwise-Separable** (convolution) — depthwise dilated + pointwise 1D conv stack in the duration predictor. |
| **FFN / LN** | **Feed-Forward Network** / **Layer Normalization**. |
| **PCM / WAV** | **Pulse-Code Modulation** / **Waveform Audio File Format** (RIFF/WAVE container). |
| **RTF** | **Real-Time Factor** ($\text{synthesis wall time} / \text{audio duration}$; lower is faster, $< 1.0$ is faster than real time). |
| **FP32 / TF32** | **32-bit IEEE Floating Point** / **TensorFloat-32** (10-bit mantissa GPU tensor-core math format). |
| **SIMD / JIT / RSS** | **Single Instruction, Multiple Data** / **Just-In-Time** compilation / **Resident Set Size** (`MaxRSS` = peak physical RAM). |
| **RNG** | **Random Number Generator**. |
| **ISO 639-3** | Three-letter international language codes used in `facebook/mms-tts-<lang>` repository names (`eng`, `spa`, `fra`, …). |
| **uroman** | Universal Romanizer (ISI/NLP) required for `is_uroman: true` languages (e.g., `kor`, `cmn`, `jpn`). |
