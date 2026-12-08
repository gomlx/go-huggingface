// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

// Package tts provides high-level Text-to-Speech (TTS) synthesis in GoMLX using
// Hugging Face checkpoints (starting with Meta's MMS-TTS VITS checkpoints such as
// facebook/mms-tts-eng and all per-language facebook/mms-tts-<iso639-3> models).
//
// # Quick Start
//
//	backend := compute.MustNew()
//	repo := hub.New(tts.RepoMMSEng)
//	synth, err := tts.NewSynthesizer(backend, repo)
//	if err != nil {
//		log.Fatal(err)
//	}
//	defer synth.Close()
//
//	clip, err := synth.Synthesize("Hello, welcome to GoMLX text to speech.").
//		WithSeed(555).
//		Done()
//	if err != nil {
//		log.Fatal(err)
//	}
//	if err := clip.SaveWAV("hello.wav"); err != nil {
//		log.Fatal(err)
//	}
//
// For low-level GoMLX computation graph builders (Stage 1 TextEncoder + DurationPredictor,
// Stage 2 Flow + HiFi-GAN Decoder), see [github.com/gomlx/go-huggingface/models/tts/vits].
package tts
