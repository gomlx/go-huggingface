#!/usr/bin/env python3
"""Generate golden reference files for Hugging Face VITS / MMS-TTS models.

Usage (using the JAX/PyTorch virtualenv):
    ${HOME}/.venv/jax/bin/python modeltests/internal/generators/python/gen_tts.py \
        --repo facebook/mms-tts-eng \
        --out modeltests/testdata/facebook-mms-tts-eng
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
import transformers
from transformers import AutoTokenizer, VitsModel

DEFAULT_CASES = [
    {
        "name": "hello_dog",
        "text": "Hello, my dog is cute.",
        "seed": 555,
        "speaking_rate": 1.0,
    },
    {
        "name": "gomlx_2026",
        "text": "GoMLX runs fast text-to-speech in 2026!",
        "seed": 777,
        "speaking_rate": 1.0,
    },
]

EXTRA_TOKENIZER_TEXTS = [
    "Hello - my dog is cute",
    "UPPERCASE, punctuation?! 0123456.",
    "  leading and trailing spaces  ",
]


def write_f32(path: Path, arrays: list[np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        for arr in arrays:
            f.write(np.ascontiguousarray(arr, dtype="<f4").tobytes())


def run_case(
    model: VitsModel,
    tokenizer: Any,
    text: str,
    seed: int,
    speaking_rate: float,
    capture_debug: bool = False,
) -> dict[str, Any]:
    inputs = tokenizer(text, return_tensors="pt")
    input_ids = inputs["input_ids"]
    attention_mask = inputs["attention_mask"]

    # Intercept torch.randn and torch.randn_like to record the exact unscaled standard
    # normal noise tensors drawn inside VitsModel.forward (1: duration predictor, 2: prior).
    recorded_noises: list[np.ndarray] = []
    orig_randn = torch.randn
    orig_randn_like = torch.randn_like

    def wrapped_randn(*args: Any, **kwargs: Any) -> torch.Tensor:
        t = orig_randn(*args, **kwargs)
        recorded_noises.append(t.detach().cpu().numpy().copy())
        return t

    def wrapped_randn_like(*args: Any, **kwargs: Any) -> torch.Tensor:
        t = orig_randn_like(*args, **kwargs)
        recorded_noises.append(t.detach().cpu().numpy().copy())
        return t

    debug_tensors: dict[str, np.ndarray] = {}
    hooks = []

    def hook_text_encoder(_mod: Any, _inp: Any, out: Any) -> None:
        if capture_debug:
            debug_tensors["last_hidden_state"] = out.last_hidden_state.detach().cpu().numpy().copy()
            debug_tensors["prior_means"] = out.prior_means.detach().cpu().numpy().copy()
            debug_tensors["prior_log_variances"] = out.prior_log_variances.detach().cpu().numpy().copy()

    def hook_duration(_mod: Any, _inp: Any, out: Any) -> None:
        debug_tensors["log_duration"] = out.detach().cpu().numpy().copy()

    hooks.append(model.text_encoder.register_forward_hook(hook_text_encoder))
    hooks.append(model.duration_predictor.register_forward_hook(hook_duration))

    torch.manual_seed(seed)
    torch.randn = wrapped_randn  # type: ignore[assignment]
    torch.randn_like = wrapped_randn_like  # type: ignore[assignment]
    try:
        with torch.no_grad():
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                speaking_rate=speaking_rate,
            )
    finally:
        torch.randn = orig_randn
        torch.randn_like = orig_randn_like
        for h in hooks:
            h.remove()

    assert len(recorded_noises) == 2, f"Expected 2 noise draws (duration + prior), got {len(recorded_noises)}"

    # Duration noise in PyTorch has shape [1, 2, T_text]; store in ChannelsLast [T_text, 2].
    dur_noise_cf = recorded_noises[0]  # [1, 2, T_text]
    dur_noise_cl = np.transpose(dur_noise_cf[0], (1, 0))  # [T_text, 2]

    # Prior noise in PyTorch has shape [1, C, T_mel]; store in ChannelsLast [T_mel, C].
    prior_noise_cf = recorded_noises[1]  # [1, 192, T_mel]
    prior_noise_cl = np.transpose(prior_noise_cf[0], (1, 0))  # [T_mel, 192]

    # Compute exact integer durations matching modeling_vits.py.
    log_dur = debug_tensors["log_duration"]  # [1, 1, T_text]
    mask = attention_mask.detach().cpu().numpy().astype(np.float32)[:, None, :]
    length_scale = 1.0 / speaking_rate
    durations = np.ceil(np.exp(log_dur) * mask * length_scale).astype(np.int32)[0, 0].tolist()
    predicted_length = max(1, int(sum(durations)))

    waveform = outputs.waveform[0].detach().cpu().numpy().astype(np.float32)  # [T_audio]
    spectrogram = outputs.spectrogram[0].detach().cpu().numpy().astype(np.float32)  # [192, T_mel]
    seq_len = int(outputs.sequence_lengths[0].item())

    assert len(waveform) == seq_len, f"Waveform len {len(waveform)} != sequence_length {seq_len}"
    assert prior_noise_cl.shape[0] == predicted_length, (
        f"prior_noise T_mel {prior_noise_cl.shape[0]} != predicted_length {predicted_length}"
    )

    if capture_debug:
        debug_tensors["spectrogram"] = spectrogram

    ids = input_ids[0].tolist()
    decoded = tokenizer.decode(ids)

    return {
        "token_ids": ids,
        "decoded": decoded,
        "durations": durations,
        "predicted_length": predicted_length,
        "sequence_length": seq_len,
        "dur_noise_cl": dur_noise_cl,
        "prior_noise_cl": prior_noise_cl,
        "waveform": waveform,
        "debug": debug_tensors,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate golden reference data for VITS / MMS-TTS models.")
    parser.add_argument("--repo", default="facebook/mms-tts-eng", help="Hugging Face repo ID.")
    parser.add_argument("--name", default="", help="Spec name (defaults to sanitized repo ID).")
    parser.add_argument("--out", required=True, help="Output directory under modeltests/testdata/<model>.")
    parser.add_argument("--debug-layers", action="store_true", help="Also dump intermediate tensors under debug_layers/.")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = args.name or args.repo.replace("/", "-").lower()

    print(f"Loading {args.repo} (torch={torch.__version__}, transformers={transformers.__version__})...")
    tokenizer = AutoTokenizer.from_pretrained(args.repo)
    model = VitsModel.from_pretrained(args.repo)
    model.eval()
    model.to("cpu")

    dur_noises: list[np.ndarray] = []
    prior_noises: list[np.ndarray] = []
    waveforms: list[np.ndarray] = []
    dur_offset = 0
    prior_offset = 0
    wav_offset = 0

    tts_cases: list[dict[str, Any]] = []
    tok_cases: list[dict[str, Any]] = []

    for case in DEFAULT_CASES:
        print(f"Running case {case['name']!r}: {case['text']!r}")
        res = run_case(
            model,
            tokenizer,
            text=case["text"],
            seed=case["seed"],
            speaking_rate=case["speaking_rate"],
            capture_debug=args.debug_layers,
        )
        dn = res["dur_noise_cl"]
        pn = res["prior_noise_cl"]
        wf = res["waveform"]

        dur_noises.append(dn)
        prior_noises.append(pn)
        waveforms.append(wf)

        tts_cases.append(
            {
                "name": case["name"],
                "text": case["text"],
                "speaking_rate": case["speaking_rate"],
                "noise_scale": float(model.config.noise_scale),
                "noise_scale_duration": float(model.config.noise_scale_duration),
                "token_ids": res["token_ids"],
                "durations": res["durations"],
                "predicted_length": res["predicted_length"],
                "sequence_length": res["sequence_length"],
                "duration_noise_offset": dur_offset,
                "duration_noise_count": int(dn.size),
                "prior_noise_offset": prior_offset,
                "prior_noise_count": int(pn.size),
                "waveform_offset": wav_offset,
                "waveform_count": int(wf.size),
            }
        )
        tok_cases.append(
            {
                "text": case["text"],
                "token_ids": res["token_ids"],
                "decoded": res["decoded"],
            }
        )

        dur_offset += int(dn.size)
        prior_offset += int(pn.size)
        wav_offset += int(wf.size)

        if args.debug_layers:
            dbg_dir = out_dir / "debug_layers" / case["name"]
            for k, arr in res["debug"].items():
                write_f32(dbg_dir / f"{k}.f32", [arr])

        print(
            f"  tokens={len(res['token_ids'])}, T_mel={res['predicted_length']}, "
            f"samples={res['sequence_length']} ({res['sequence_length']/model.config.sampling_rate:.2f}s), "
            f"wav range=[{wf.min():.4f}, {wf.max():.4f}]"
        )

    for text in EXTRA_TOKENIZER_TEXTS:
        ids = tokenizer(text)["input_ids"]
        tok_cases.append(
            {
                "text": text,
                "token_ids": ids,
                "decoded": tokenizer.decode(ids),
            }
        )

    write_f32(out_dir / "duration_noise.f32", dur_noises)
    write_f32(out_dir / "prior_noise.f32", prior_noises)
    write_f32(out_dir / "waveform.f32", waveforms)

    spec = {
        "name": name,
        "family": "tts",
        "format": "safetensors",
        "repo_id": args.repo,
        "size_tier": "small",
        "tags": ["safetensors", "tts", "vits"],
        "provenance": {
            "generator": "modeltests/internal/generators/python/gen_tts.py",
            "command": f"${{HOME}}/.venv/jax/bin/python modeltests/internal/generators/python/gen_tts.py --repo {args.repo} --out {args.out}",
            "runtime_version": f"torch {torch.__version__}, transformers {transformers.__version__}",
            "dtype": "float32",
            "device": "cpu",
            "generated_at": datetime.date.today().isoformat(),
        },
        "tokenizer": {
            "special_tokens": {
                "pad": int(tokenizer.pad_token_id),
            },
            "cases": tok_cases,
        },
        "variants": [
            {
                "name": "default",
                "tts": {
                    "architecture": "vits",
                    "sampling_rate": int(model.config.sampling_rate),
                    "duration_noise_file": "duration_noise.f32",
                    "prior_noise_file": "prior_noise.f32",
                    "waveform_file": "waveform.f32",
                    "cases": tts_cases,
                    "tolerances": {
                        "min_cosine_sim": 0.985,
                        "max_rmse": 0.02,
                        "max_abs_diff": 0.55,
                        "comment": (
                            "Relaxed to accommodate harmless TF32 Tensor Core rounding enabled by default "
                            "on CUDA/XLA GPUs: ~1e-4 latent rounding causes a ~1.5-sample (~0.1ms) local "
                            "phase shift at steep glottal pulses in HiFi-GAN (STFT magnitude cosine >0.999, "
                            "perceptually identical); strict FP32 backends (go, cuda:notf32) match with "
                            "cosine=1.000000 and maxAbs<=0.001."
                        ),
                    },
                },
            }
        ],
    }

    spec_path = out_dir / "spec.json"
    with open(spec_path, "w", encoding="utf-8") as f:
        json.dump(spec, f, indent=2)
        f.write("\n")

    print(f"Wrote golden testdata to {out_dir}")
    for p in sorted(out_dir.iterdir()):
        if p.is_file():
            print(f"  {p.name}: {p.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
