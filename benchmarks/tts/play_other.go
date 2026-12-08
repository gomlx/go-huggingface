// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build !linux && !darwin && !windows

package main

import (
	"fmt"
	"runtime"

	"github.com/gomlx/go-huggingface/models/audio"
)

func playAudio(_ *audio.Audio) error {
	return fmt.Errorf("direct audio playback (-audio) is not supported on %s", runtime.GOOS)
}
