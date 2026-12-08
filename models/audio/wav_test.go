// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package audio

import (
	"bytes"
	"math"
	"path/filepath"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestWAVRoundTripPCM16AndFloat32(t *testing.T) {
	const sr = 16000
	samples := make([]float32, sr/10) // 100ms
	for i := range samples {
		samples[i] = float32(0.8 * math.Sin(2*math.Pi*440*float64(i)/sr))
	}
	clip := New(samples, sr)
	assert.Equal(t, 100*time.Millisecond, clip.Duration())
	assert.Equal(t, len(samples), clip.NumFrames())

	// 16-bit PCM round-trip
	var buf bytes.Buffer
	require.NoError(t, clip.WriteWAV(&buf))
	decoded, err := ReadWAV(&buf)
	require.NoError(t, err)
	assert.Equal(t, sr, decoded.SampleRate)
	assert.Equal(t, 1, decoded.Channels)
	require.Len(t, decoded.Samples, len(samples))
	for i := range samples {
		assert.InDelta(t, samples[i], decoded.Samples[i], 1.0/32767.0+1e-6)
	}

	// 32-bit IEEE float round-trip (exact)
	buf.Reset()
	require.NoError(t, clip.WriteWAVFloat32(&buf))
	decodedF32, err := ReadWAV(&buf)
	require.NoError(t, err)
	assert.Equal(t, sr, decodedF32.SampleRate)
	assert.Equal(t, samples, decodedF32.Samples)

	// SaveWAV to temp file
	tmpFile := filepath.Join(t.TempDir(), "test.wav")
	require.NoError(t, clip.SaveWAV(tmpFile))
}

func TestPCM16Clamping(t *testing.T) {
	clip := New([]float32{-1.5, -1.0, 0.0, 1.0, 2.5, float32(math.NaN())}, 16000)
	pcm := clip.PCM16()
	assert.Equal(t, []int16{-32767, -32767, 0, 32767, 32767, 0}, pcm)
}

func TestConcat(t *testing.T) {
	a := New([]float32{0.1, 0.2}, 16000)
	b := New([]float32{0.3, 0.4, 0.5}, 16000)
	// 10ms at 16kHz = 160 silence samples
	joined, err := Concat(10*time.Millisecond, a, nil, b)
	require.NoError(t, err)
	assert.Equal(t, 16000, joined.SampleRate)
	assert.Equal(t, 2+160+3, len(joined.Samples))
	assert.Equal(t, float32(0.1), joined.Samples[0])
	assert.Equal(t, float32(0.2), joined.Samples[1])
	assert.Equal(t, float32(0.0), joined.Samples[2])
	assert.Equal(t, float32(0.0), joined.Samples[161])
	assert.Equal(t, float32(0.3), joined.Samples[162])
	assert.Equal(t, float32(0.5), joined.Samples[164])

	// Mismatched sample rate fails
	c := New([]float32{0.1}, 22050)
	_, err = Concat(0, a, c)
	assert.Error(t, err)
}
