// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build linux

package main

import (
	"bytes"
	"fmt"
	"os"
	"os/exec"

	"github.com/gomlx/go-huggingface/models/audio"
)

type linuxPlayer struct {
	bin  string
	args []string
}

var linuxPlayers = []linuxPlayer{
	{bin: "pw-play", args: []string{"-"}},
	{bin: "paplay", args: []string{"-"}},
	{bin: "aplay", args: []string{"-q", "-"}},
	{bin: "ffplay", args: []string{"-nodisp", "-autoexit", "-loglevel", "quiet", "-"}},
}

func playAudio(clip *audio.Audio) error {
	if clip == nil || len(clip.Samples) == 0 {
		return nil
	}
	var wavBuf bytes.Buffer
	if err := clip.WriteWAV(&wavBuf); err != nil {
		return fmt.Errorf("failed encoding WAV for playback: %w", err)
	}

	players := linuxPlayers
	if os.Getenv("PULSE_SERVER") != "" {
		// When PULSE_SERVER is set (e.g., PulseAudio forwarded over SSH), prefer paplay over pw-play.
		players = []linuxPlayer{
			{bin: "paplay", args: []string{"-"}},
			{bin: "pw-play", args: []string{"-"}},
			{bin: "aplay", args: []string{"-q", "-"}},
			{bin: "ffplay", args: []string{"-nodisp", "-autoexit", "-loglevel", "quiet", "-"}},
		}
	}

	var chosen *linuxPlayer
	for i := range players {
		if _, err := exec.LookPath(players[i].bin); err == nil {
			chosen = &players[i]
			break
		}
	}
	if chosen == nil {
		return fmt.Errorf("no Linux audio player found in PATH (tried pw-play, paplay, aplay, ffplay)")
	}

	cmd := exec.Command(chosen.bin, chosen.args...)
	cmd.Stdin = &wavBuf
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		return fmt.Errorf("audio playback via %s failed: %w (%s)", chosen.bin, err, stderr.String())
	}
	return nil
}
