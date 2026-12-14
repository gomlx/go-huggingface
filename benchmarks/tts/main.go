// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

// Command tts benchmarks Text-to-Speech (TTS) synthesis with GoMLX and optionally saves
// a WAV file (-output) or plays synthesized speech directly to the system audio output (-audio).
//
// Examples:
//
//	# Benchmark on the default 3-paragraph Alice in Wonderland text (discard audio, print wall time & MaxRSS):
//	go run ./tts
//
//	# Save speech to a WAV file:
//	go run ./tts -text="Hello world! How are you doing today?" -output=hello.wav
//
//	# Speak directly to the computer's audio output (implicitly sets -quiet):
//	echo "Hello world! How are you doing today ?" | go run ./tts -audio
package main

import (
	"flag"
	"fmt"
	"io"
	"os"
	"strings"
	"time"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/support"
	"github.com/gomlx/compute/support/humanize"
	"github.com/gomlx/go-huggingface/hub"
	"github.com/gomlx/go-huggingface/models/audio"
	"github.com/gomlx/go-huggingface/models/tts"
	"github.com/gomlx/gomlx/ui/commandline"
	"k8s.io/klog/v2"

	_ "github.com/gomlx/gomlx/backends/default"
)

var (
	flagModel        = flag.String("model", tts.RepoMMSEng, "Hugging Face TTS repository spec (e.g. facebook/mms-tts-eng).")
	flagLang         = flag.String("lang", "", "Optional ISO 639-3 MMS-TTS language shorthand (e.g. eng, spa, fra, por); sets model to facebook/mms-tts-<lang> when -model is not explicitly passed.")
	flagText         = flag.String("text", "", "Input text to synthesize. If omitted and stdin is piped, reads from stdin; otherwise uses the opening 3 paragraphs of Alice's Adventures in Wonderland.")
	flagOutput       = flag.String("output", "", `Optional output WAV file path (use "-" to write WAV bytes to stdout, which implicitly sets -quiet=true). If empty and -audio is false, generated audio is discarded.`)
	flagAudio        = flag.Bool("audio", false, "Play synthesized speech through the computer's audio output (implicitly enables -quiet unless -quiet=false is passed).")
	flagQuiet        = flag.Bool("quiet", false, "Suppress backend information and benchmark summary output.")
	flagWarmup       = flag.Bool("warmup", true, "Run an untimed warmup pass before measuring wall time (automatically disabled in -audio mode unless explicitly set).")
	flagRuns         = flag.Int("runs", 1, "Number of timed synthesis runs.")
	flagSeed         = flag.Uint64("seed", 555, "RNG seed for reproducible prosody (0 selects a random seed).")
	flagRate         = flag.Float64("rate", 1.0, "Speaking rate multiplier (> 1.0 faster, < 1.0 slower).")
	flagNoise        = flag.Float64("noise", -1, "Override prior latent noise_scale (negative uses model config default).")
	flagNoiseDur     = flag.Float64("noise_duration", -1, "Override duration predictor noise_scale_duration (negative uses model config default).")
	flagMMap         = flag.Bool("mmap", false, "Use memory-mapped file I/O (mmap) when loading safetensors weights. Disabling mmap avoids counting the file size toward MaxRSS.")
	flagSplit        = flag.Bool("split", true, "Automatically split multi-sentence / multi-paragraph input into natural chunks.")
	flagParallelPlay = flag.Bool("parallel_play", true, "In -audio mode, synthesize the next sentence in parallel while the current sentence is playing.")
)

func main() {
	profFlags := commandline.CreateProfileFlags()
	klog.InitFlags(nil)
	flag.Parse()
	if err := profFlags.Setup(); err != nil {
		fmt.Fprintf(os.Stderr, "tts: invalid profiling flags: %v\n", err)
		os.Exit(1)
	}

	explicit := make(map[string]bool)
	flag.Visit(func(f *flag.Flag) {
		explicit[f.Name] = true
	})

	stdoutWAV := *flagOutput == "-"
	quiet := *flagQuiet
	if (*flagAudio || stdoutWAV) && !explicit["quiet"] {
		quiet = true
	}
	warmup := *flagWarmup
	if (*flagAudio || stdoutWAV) && !explicit["warmup"] {
		warmup = false
	}

	modelID := *flagModel
	if *flagLang != "" && !explicit["model"] {
		modelID = tts.RepoMMS(*flagLang)
	}

	text, textSource, err := resolveInputText(*flagText)
	if err != nil {
		fmt.Fprintf(os.Stderr, "tts: %v\n", err)
		os.Exit(1)
	}
	if strings.TrimSpace(text) == "" {
		fmt.Fprintf(os.Stderr, "tts: input text is empty\n")
		os.Exit(1)
	}

	backend, err := compute.New()
	if err != nil {
		fmt.Fprintf(os.Stderr, "tts: failed creating GoMLX backend: %v\n", err)
		os.Exit(1)
	}
	defer backend.Finalize()

	if !quiet {
		fmt.Printf("Backend: %s (%s)\n", backend.Name(), backend.Description())
		fmt.Printf("Model:   %s\n", modelID)
		fmt.Printf("Input:   %s (%d chars)\n", textSource, len([]rune(text)))
	}

	repo := hub.New(modelID)
	if tok := os.Getenv("HF_TOKEN"); tok != "" {
		repo = repo.WithAuth(tok)
	}

	tLoad := time.Now()
	synth, err := tts.NewSynthesizer(backend, repo, tts.WithMMap(*flagMMap))
	if err != nil {
		fmt.Fprintf(os.Stderr, "tts: failed loading model %q: %v\n", modelID, err)
		os.Exit(1)
	}
	defer synth.Close()
	loadDur := time.Since(tLoad)
	if !quiet {
		fmt.Printf("Loaded model in %s (sampling_rate=%d Hz, MaxRSS=%s)\n",
			humanize.Duration(loadDur), synth.SamplingRate(), humanize.Bytes(support.MaxRSS()))
	}

	buildCall := func(input string) *tts.SynthesizeCall {
		call := synth.Synthesize(input).
			WithSpeakingRate(*flagRate)
		if *flagSeed != 0 {
			call.WithSeed(*flagSeed)
		}
		if *flagNoise >= 0 {
			call.WithNoiseScale(*flagNoise)
		}
		if *flagNoiseDur >= 0 {
			call.WithNoiseScaleDuration(*flagNoiseDur)
		}
		if !*flagSplit {
			call.WithSentenceSplitting(false, 0, 0)
		}
		return call
	}

	profSession, err := profFlags.Start(backend)
	if err != nil {
		fmt.Fprintf(os.Stderr, "tts: failed starting profiler: %v\n", err)
		os.Exit(1)
	}
	defer func() {
		if err := profSession.Finish(); err != nil {
			fmt.Fprintf(os.Stderr, "tts: failed finishing profiler: %v\n", err)
		}
	}()

	// Untimed warmup pass to trigger JIT graph compilation before benchmarking.
	var warmupDur time.Duration
	if warmup {
		tw := time.Now()
		warmText := text
		if chunks := tts.SplitText(text, 0); len(chunks) > 0 && backend.Capabilities().DynamicShapes == compute.DynamicShapesNative {
			// Dynamic-shape backends compile once regardless of length, so warming up on a single chunk is fast.
			warmText = chunks[0].Text
		}
		if _, err := buildCall(warmText).Done(); err != nil {
			fmt.Fprintf(os.Stderr, "tts: warmup failed: %v\n", err)
			os.Exit(1)
		}
		warmupDur = time.Since(tw)
		if !quiet {
			fmt.Printf("Warmup/compile finished in %s (MaxRSS=%s)\n",
				humanize.Duration(warmupDur), humanize.Bytes(support.MaxRSS()))
		}
	}

	runs := max(*flagRuns, 1)
	var totalSynthWall time.Duration
	var lastAudio *audio.Audio
	var lastAudioDur time.Duration
	var numChunks int

	for r := range runs {
		isLast := r == runs-1
		wantPlay := *flagAudio && isLast
		wantSave := *flagOutput != "" && isLast

		if wantPlay && *flagParallelPlay {
			// Parallelized synthesize + play pipeline: synthesize chunk k+1 while chunk k plays.
			clip, synthWall, audioDur, chunks, err := runPipelinedAudio(buildCall(text), synth.SamplingRate(), wantSave)
			if err != nil {
				fmt.Fprintf(os.Stderr, "tts: %v\n", err)
				os.Exit(1)
			}
			totalSynthWall += synthWall
			numChunks = chunks
			lastAudioDur = audioDur
			if wantSave {
				lastAudio = clip
			}
		} else {
			t0 := time.Now()
			var parts []*audio.Audio
			var chunks int
			for ch, err := range buildCall(text).IterChunks() {
				if err != nil {
					fmt.Fprintf(os.Stderr, "tts: synthesis failed: %v\n", err)
					os.Exit(1)
				}
				chunks++
				if ch.Audio != nil && len(ch.Audio.Samples) > 0 {
					parts = append(parts, ch.Audio)
				}
				if ch.PauseAfter > 0 {
					parts = append(parts, audio.Silence(ch.PauseAfter, synth.SamplingRate(), 1))
				}
			}
			clip, err := audio.Concat(0, parts...)
			if err != nil {
				fmt.Fprintf(os.Stderr, "tts: audio concat failed: %v\n", err)
				os.Exit(1)
			}
			totalSynthWall += time.Since(t0)
			numChunks = chunks
			lastAudioDur = clip.Duration()
			if wantSave {
				lastAudio = clip
			}
			if wantPlay {
				if err := playAudio(clip); err != nil {
					fmt.Fprintf(os.Stderr, "tts: %v\n", err)
					os.Exit(1)
				}
			}
		}
	}

	if *flagOutput != "" && lastAudio != nil {
		if stdoutWAV {
			if err := lastAudio.WriteWAV(os.Stdout); err != nil {
				fmt.Fprintf(os.Stderr, "tts: failed writing WAV to stdout: %v\n", err)
				os.Exit(1)
			}
		} else {
			if err := lastAudio.SaveWAV(*flagOutput); err != nil {
				fmt.Fprintf(os.Stderr, "tts: failed saving WAV to %q: %v\n", *flagOutput, err)
				os.Exit(1)
			}
			if !quiet {
				fmt.Printf("Saved WAV to %s (%s)\n", *flagOutput, humanize.Duration(lastAudio.Duration()))
			}
		}
	}

	if !quiet && !stdoutWAV {
		avgWall := totalSynthWall / time.Duration(runs)
		rtf := 0.0
		speed := 0.0
		if lastAudioDur > 0 && avgWall > 0 {
			rtf = avgWall.Seconds() / lastAudioDur.Seconds()
			speed = lastAudioDur.Seconds() / avgWall.Seconds()
		}
		fmt.Printf("\nBenchmark Summary (runs=%d, chunks=%d):\n", runs, numChunks)
		fmt.Printf("  Wall time (synthesis): %s\n", humanize.Duration(avgWall))
		fmt.Printf("  Audio duration:        %s\n", humanize.Duration(lastAudioDur))
		fmt.Printf("  Speed:                 %.2fx realtime (RTF=%.4f)\n", speed, rtf)
		fmt.Printf("  MaxRSS:                %s\n", humanize.Bytes(support.MaxRSS()))
	}
}

func resolveInputText(flagVal string) (text, source string, err error) {
	if flagVal != "" {
		return flagVal, "-text flag", nil
	}
	// Check if stdin is piped (not an interactive terminal).
	if info, statErr := os.Stdin.Stat(); statErr == nil && (info.Mode()&os.ModeCharDevice) == 0 {
		raw, readErr := io.ReadAll(os.Stdin)
		if readErr != nil {
			return "", "", fmt.Errorf("failed reading stdin: %w", readErr)
		}
		s := strings.TrimSpace(string(raw))
		if s != "" {
			return s, "stdin", nil
		}
	}
	return aliceInWonderlandText, "Alice's Adventures in Wonderland (Ch. 1, paragraphs 1-3)", nil
}

// runPipelinedAudio synthesizes chunks in one goroutine while playing them sequentially
// in another goroutine so time-to-first-audio is minimal and synthesis overlaps playback.
func runPipelinedAudio(call *tts.SynthesizeCall, sampleRate int, keepFullAudio bool) (*audio.Audio, time.Duration, time.Duration, int, error) {
	type queuedChunk struct {
		clip *audio.Audio
	}
	ch := make(chan queuedChunk, 4)
	playErrCh := make(chan error, 1)

	go func() {
		var firstErr error
		for item := range ch {
			if firstErr != nil {
				continue
			}
			if err := playAudio(item.clip); err != nil {
				firstErr = err
			}
		}
		playErrCh <- firstErr
	}()

	tStart := time.Now()
	var synthErr error
	var savedParts []*audio.Audio
	var totalSamples int
	var numChunks int

	for chunk, err := range call.IterChunks() {
		if err != nil {
			synthErr = err
			break
		}
		numChunks++
		// Append inter-sentence/paragraph silence directly onto the chunk clip for natural playback cadence.
		part := chunk.Audio
		if chunk.PauseAfter > 0 && part != nil && len(part.Samples) > 0 {
			joined, cErr := audio.Concat(0, part, audio.Silence(chunk.PauseAfter, sampleRate, 1))
			if cErr != nil {
				synthErr = cErr
				break
			}
			part = joined
		}
		if part != nil && len(part.Samples) > 0 {
			totalSamples += len(part.Samples)
			if keepFullAudio {
				savedParts = append(savedParts, part)
			}
			ch <- queuedChunk{clip: part}
		}
	}
	synthWall := time.Since(tStart)
	close(ch)
	playErr := <-playErrCh

	audioDur := time.Duration(float64(totalSamples) / float64(sampleRate) * float64(time.Second))
	if synthErr != nil {
		return nil, synthWall, audioDur, numChunks, fmt.Errorf("synthesis failed: %w", synthErr)
	}
	if playErr != nil {
		return nil, synthWall, audioDur, numChunks, playErr
	}
	if keepFullAudio {
		full, err := audio.Concat(0, savedParts...)
		if err != nil {
			return nil, synthWall, audioDur, numChunks, err
		}
		return full, synthWall, audioDur, numChunks, nil
	}
	return nil, synthWall, audioDur, numChunks, nil
}
