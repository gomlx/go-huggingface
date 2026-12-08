// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build darwin

package main

import (
	"bytes"
	"fmt"
	"os"
	"os/exec"

	"github.com/gomlx/go-huggingface/models/audio"
)

func playAudio(clip *audio.Audio) error {
	if clip == nil || len(clip.Samples) == 0 {
		return nil
	}
	tmp, err := os.CreateTemp("", "gomlx-tts-*.wav")
	if err != nil {
		return fmt.Errorf("failed creating temp WAV file for playback: %w", err)
	}
	tmpPath := tmp.Name()
	defer os.Remove(tmpPath)

	if err := clip.WriteWAV(tmp); err != nil {
		_ = tmp.Close()
		return fmt.Errorf("failed writing temp WAV file: %w", err)
	}
	if err := tmp.Close(); err != nil {
		return err
	}

	cmd := exec.Command("afplay", tmpPath)
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		return fmt.Errorf("audio playback via afplay failed: %w (%s)", err, stderr.String())
	}
	return nil
}
