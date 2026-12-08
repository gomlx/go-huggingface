// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package audio

import (
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"os"
)

const (
	wavFormatPCM        uint16 = 1
	wavFormatIEEEFloat  uint16 = 3
	wavHeaderBytesPCM   uint32 = 36
)

// WriteWAV encodes the Audio as a standard RIFF/WAVE 16-bit signed linear PCM stream.
func (a *Audio) WriteWAV(w io.Writer) error {
	if a == nil {
		return fmt.Errorf("audio.WriteWAV: nil audio")
	}
	if a.SampleRate <= 0 {
		return fmt.Errorf("audio.WriteWAV: invalid sample rate %d", a.SampleRate)
	}
	channels := a.NumChannels()
	pcm := a.PCM16()
	dataSize := uint64(len(pcm)) * 2
	if dataSize > math.MaxUint32-uint64(wavHeaderBytesPCM) {
		return fmt.Errorf("audio.WriteWAV: audio data too large for WAV format (%d bytes)", dataSize)
	}

	if err := writeWAVHeader(w, wavFormatPCM, uint16(channels), uint32(a.SampleRate), 16, uint32(dataSize)); err != nil {
		return err
	}
	if len(pcm) == 0 {
		return nil
	}
	// Serialize int16 samples in little-endian into a buffered byte slice for fast writes.
	const chunkSamples = 16384
	buf := make([]byte, min(len(pcm), chunkSamples)*2)
	for off := 0; off < len(pcm); off += chunkSamples {
		end := min(off+chunkSamples, len(pcm))
		n := end - off
		b := buf[:n*2]
		for i, s := range pcm[off:end] {
			binary.LittleEndian.PutUint16(b[2*i:], uint16(s))
		}
		if _, err := w.Write(b); err != nil {
			return err
		}
	}
	return nil
}

// SaveWAV writes the Audio as a 16-bit PCM WAV file at path.
func (a *Audio) SaveWAV(path string) error {
	f, err := os.Create(path)
	if err != nil {
		return fmt.Errorf("audio.SaveWAV: %w", err)
	}
	if err := a.WriteWAV(f); err != nil {
		_ = f.Close()
		return err
	}
	return f.Close()
}

// WriteWAVFloat32 encodes the Audio as a 32-bit IEEE float RIFF/WAVE stream (lossless float32).
func (a *Audio) WriteWAVFloat32(w io.Writer) error {
	if a == nil {
		return fmt.Errorf("audio.WriteWAVFloat32: nil audio")
	}
	if a.SampleRate <= 0 {
		return fmt.Errorf("audio.WriteWAVFloat32: invalid sample rate %d", a.SampleRate)
	}
	channels := a.NumChannels()
	dataSize := uint64(len(a.Samples)) * 4
	if dataSize > math.MaxUint32-uint64(wavHeaderBytesPCM) {
		return fmt.Errorf("audio.WriteWAVFloat32: audio data too large for WAV format (%d bytes)", dataSize)
	}

	if err := writeWAVHeader(w, wavFormatIEEEFloat, uint16(channels), uint32(a.SampleRate), 32, uint32(dataSize)); err != nil {
		return err
	}
	if len(a.Samples) == 0 {
		return nil
	}
	const chunkSamples = 8192
	buf := make([]byte, min(len(a.Samples), chunkSamples)*4)
	for off := 0; off < len(a.Samples); off += chunkSamples {
		end := min(off+chunkSamples, len(a.Samples))
		n := end - off
		b := buf[:n*4]
		for i, s := range a.Samples[off:end] {
			binary.LittleEndian.PutUint32(b[4*i:], math.Float32bits(s))
		}
		if _, err := w.Write(b); err != nil {
			return err
		}
	}
	return nil
}

// SaveWAVFloat32 writes the Audio as a 32-bit IEEE float WAV file at path.
func (a *Audio) SaveWAVFloat32(path string) error {
	f, err := os.Create(path)
	if err != nil {
		return fmt.Errorf("audio.SaveWAVFloat32: %w", err)
	}
	if err := a.WriteWAVFloat32(f); err != nil {
		_ = f.Close()
		return err
	}
	return f.Close()
}

func writeWAVHeader(w io.Writer, audioFormat, numChannels uint16, sampleRate uint32, bitsPerSample uint16, dataSize uint32) error {
	var hdr [44]byte
	blockAlign := numChannels * (bitsPerSample / 8)
	byteRate := sampleRate * uint32(blockAlign)

	copy(hdr[0:4], "RIFF")
	binary.LittleEndian.PutUint32(hdr[4:8], wavHeaderBytesPCM+dataSize)
	copy(hdr[8:12], "WAVE")

	copy(hdr[12:16], "fmt ")
	binary.LittleEndian.PutUint32(hdr[16:20], 16) // PCM/IEEE-float fmt chunk size
	binary.LittleEndian.PutUint16(hdr[20:22], audioFormat)
	binary.LittleEndian.PutUint16(hdr[22:24], numChannels)
	binary.LittleEndian.PutUint32(hdr[24:28], sampleRate)
	binary.LittleEndian.PutUint32(hdr[28:32], byteRate)
	binary.LittleEndian.PutUint16(hdr[32:34], blockAlign)
	binary.LittleEndian.PutUint16(hdr[34:36], bitsPerSample)

	copy(hdr[36:40], "data")
	binary.LittleEndian.PutUint32(hdr[40:44], dataSize)

	_, err := w.Write(hdr[:])
	return err
}

// ReadWAV decodes a RIFF/WAVE stream (16-bit PCM or 32-bit IEEE float) into an Audio struct.
func ReadWAV(r io.Reader) (*Audio, error) {
	var riff [12]byte
	if _, err := io.ReadFull(r, riff[:]); err != nil {
		return nil, fmt.Errorf("audio.ReadWAV: failed reading RIFF header: %w", err)
	}
	if string(riff[0:4]) != "RIFF" || string(riff[8:12]) != "WAVE" {
		return nil, fmt.Errorf("audio.ReadWAV: not a RIFF/WAVE stream")
	}

	var (
		hasFmt        bool
		audioFormat   uint16
		numChannels   uint16
		sampleRate    uint32
		bitsPerSample uint16
	)

	var chunkHdr [8]byte
	for {
		if _, err := io.ReadFull(r, chunkHdr[:]); err != nil {
			if err == io.EOF {
				return nil, fmt.Errorf("audio.ReadWAV: missing data chunk")
			}
			return nil, fmt.Errorf("audio.ReadWAV: failed reading chunk header: %w", err)
		}
		chunkID := string(chunkHdr[0:4])
		chunkSize := binary.LittleEndian.Uint32(chunkHdr[4:8])

		switch chunkID {
		case "fmt ":
			if chunkSize < 16 {
				return nil, fmt.Errorf("audio.ReadWAV: fmt chunk too small (%d bytes)", chunkSize)
			}
			buf := make([]byte, chunkSize)
			if _, err := io.ReadFull(r, buf); err != nil {
				return nil, fmt.Errorf("audio.ReadWAV: failed reading fmt chunk: %w", err)
			}
			audioFormat = binary.LittleEndian.Uint16(buf[0:2])
			numChannels = binary.LittleEndian.Uint16(buf[2:4])
			sampleRate = binary.LittleEndian.Uint32(buf[4:8])
			bitsPerSample = binary.LittleEndian.Uint16(buf[14:16])
			hasFmt = true

		case "data":
			if !hasFmt {
				return nil, fmt.Errorf("audio.ReadWAV: data chunk encountered before fmt chunk")
			}
			raw := make([]byte, chunkSize)
			if _, err := io.ReadFull(r, raw); err != nil {
				return nil, fmt.Errorf("audio.ReadWAV: failed reading data chunk: %w", err)
			}
			switch {
			case audioFormat == wavFormatPCM && bitsPerSample == 16:
				n := len(raw) / 2
				samples := make([]float32, n)
				for i := range n {
					s := int16(binary.LittleEndian.Uint16(raw[2*i:]))
					samples[i] = float32(s) / float32(math.MaxInt16)
				}
				return &Audio{
					Samples:    samples,
					SampleRate: int(sampleRate),
					Channels:   int(numChannels),
				}, nil
			case audioFormat == wavFormatIEEEFloat && bitsPerSample == 32:
				n := len(raw) / 4
				samples := make([]float32, n)
				for i := range n {
					samples[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[4*i:]))
				}
				return &Audio{
					Samples:    samples,
					SampleRate: int(sampleRate),
					Channels:   int(numChannels),
				}, nil
			default:
				return nil, fmt.Errorf("audio.ReadWAV: unsupported WAV format=%d bits=%d (supported: PCM 16-bit and IEEE float 32-bit)", audioFormat, bitsPerSample)
			}

		default:
			// Skip unknown chunk (RIFF chunks are padded to even byte boundaries).
			skip := int64(chunkSize)
			if chunkSize%2 == 1 {
				skip++
			}
			if _, err := io.CopyN(io.Discard, r, skip); err != nil {
				return nil, fmt.Errorf("audio.ReadWAV: failed skipping chunk %q: %w", chunkID, err)
			}
		}
	}
}
