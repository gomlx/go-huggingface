// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

// Package audio provides pure-Go audio waveform representation and WAV I/O utilities
// with zero external dependencies (no GoMLX or CGo required).
package audio

import (
	"fmt"
	"math"
	"time"
)

// Audio holds interleaved float32 PCM samples (nominally in [-1, 1]) along with
// sampling rate and channel count metadata.
type Audio struct {
	// Samples holds interleaved float32 audio samples, nominally in [-1.0, 1.0].
	// For mono audio (Channels == 1), len(Samples) equals the number of frames.
	Samples []float32

	// SampleRate is the sampling frequency in Hz (e.g., 16000 for MMS-TTS).
	SampleRate int

	// Channels is the number of audio channels (1 = mono, 2 = stereo).
	// If <= 0, methods treat it as 1 (mono).
	Channels int
}

// New constructs a mono Audio clip from float32 samples and a sample rate in Hz.
func New(samples []float32, sampleRate int) *Audio {
	return &Audio{
		Samples:    samples,
		SampleRate: sampleRate,
		Channels:   1,
	}
}

// NumChannels returns the effective channel count (defaulting to 1 if unset).
func (a *Audio) NumChannels() int {
	if a == nil || a.Channels <= 0 {
		return 1
	}
	return a.Channels
}

// NumFrames returns the number of time frames (len(Samples) / Channels).
func (a *Audio) NumFrames() int {
	if a == nil || len(a.Samples) == 0 {
		return 0
	}
	return len(a.Samples) / a.NumChannels()
}

// Duration returns the playback duration of the audio clip.
func (a *Audio) Duration() time.Duration {
	if a == nil || a.SampleRate <= 0 {
		return 0
	}
	frames := a.NumFrames()
	if frames == 0 {
		return 0
	}
	// Avoid int64 overflow for long audio clips by using float64 nanoseconds.
	return time.Duration(float64(frames) / float64(a.SampleRate) * float64(time.Second))
}

// PCM16 converts the float32 samples in [-1, 1] to 16-bit signed linear PCM.
// Values outside [-1, 1] are clamped.
func (a *Audio) PCM16() []int16 {
	if a == nil || len(a.Samples) == 0 {
		return nil
	}
	out := make([]int16, len(a.Samples))
	for i, s := range a.Samples {
		if math.IsNaN(float64(s)) {
			out[i] = 0
			continue
		}
		if s >= 1.0 {
			out[i] = math.MaxInt16
		} else if s <= -1.0 {
			out[i] = -math.MaxInt16
		} else {
			out[i] = int16(math.Round(float64(s) * math.MaxInt16))
		}
	}
	return out
}

// Silence returns an Audio clip of zeros with the given duration, sample rate, and channel count.
func Silence(d time.Duration, sampleRate, channels int) *Audio {
	if channels <= 0 {
		channels = 1
	}
	frames := int(math.Round(d.Seconds() * float64(sampleRate)))
	if frames < 0 {
		frames = 0
	}
	return &Audio{
		Samples:    make([]float32, frames*channels),
		SampleRate: sampleRate,
		Channels:   channels,
	}
}

// Concat concatenates multiple audio clips into a single clip, inserting silence
// of duration silenceBetween between consecutive non-empty clips.
// All non-nil clips must share the same SampleRate and Channels.
func Concat(silenceBetween time.Duration, clips ...*Audio) (*Audio, error) {
	var valid []*Audio
	var sampleRate, channels int
	for _, c := range clips {
		if c == nil || len(c.Samples) == 0 {
			continue
		}
		ch := c.NumChannels()
		if sampleRate == 0 {
			sampleRate = c.SampleRate
			channels = ch
		} else if c.SampleRate != sampleRate || ch != channels {
			return nil, fmt.Errorf("audio.Concat: mismatched format (got %d Hz / %d ch, want %d Hz / %d ch)",
				c.SampleRate, ch, sampleRate, channels)
		}
		valid = append(valid, c)
	}
	if len(valid) == 0 {
		return &Audio{SampleRate: sampleRate, Channels: max(channels, 1)}, nil
	}
	if len(valid) == 1 {
		out := make([]float32, len(valid[0].Samples))
		copy(out, valid[0].Samples)
		return &Audio{Samples: out, SampleRate: sampleRate, Channels: channels}, nil
	}

	silenceSamples := 0
	if silenceBetween > 0 && sampleRate > 0 {
		silenceFrames := int(math.Round(silenceBetween.Seconds() * float64(sampleRate)))
		if silenceFrames > 0 {
			silenceSamples = silenceFrames * channels
		}
	}

	totalSamples := (len(valid) - 1) * silenceSamples
	for _, c := range valid {
		totalSamples += len(c.Samples)
	}
	out := make([]float32, totalSamples)
	pos := 0
	for i, c := range valid {
		copy(out[pos:], c.Samples)
		pos += len(c.Samples)
		if i < len(valid)-1 {
			pos += silenceSamples // already zero-initialized
		}
	}
	return &Audio{
		Samples:    out,
		SampleRate: sampleRate,
		Channels:   channels,
	}, nil
}
