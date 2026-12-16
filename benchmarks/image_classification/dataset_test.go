// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package main

import (
	"bytes"
	"image"
	"image/color"
	"image/png"
	"iter"
	"path/filepath"
	"testing"

	"github.com/gomlx/compute/dtypes"
	imagenet21k "github.com/gomlx/go-huggingface/examples/ImageNet21K"
	"github.com/gomlx/go-huggingface/models/image/classify"
	"github.com/gomlx/gomlx/core/tensors"
	timages "github.com/gomlx/gomlx/core/tensors/images"
	"github.com/gomlx/gomlx/ml/dataset"
	"github.com/gomlx/gomlx/ml/train"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

type syntheticRawDataset struct {
	records []imagenet21k.Record
}

func (d *syntheticRawDataset) Name() string { return "SyntheticRaw" }
func (d *syntheticRawDataset) Iter() iter.Seq2[train.Batch, error] {
	return func(yield func(train.Batch, error) bool) {
		for _, rec := range d.records {
			if !yield(train.Batch{Spec: rec}, nil) {
				return
			}
		}
	}
}

func makeSyntheticPNG(t *testing.T, w, h int, c color.RGBA) []byte {
	t.Helper()
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := range h {
		for x := range w {
			img.SetRGBA(x, y, c)
		}
	}
	var buf bytes.Buffer
	require.NoError(t, png.Encode(&buf, img))
	return buf.Bytes()
}

func TestParallelPreprocessBatchAndDiskCache(t *testing.T) {
	records := []imagenet21k.Record{
		{ID: "img0", Class: "red", Image: makeSyntheticPNG(t, 12, 10, color.RGBA{R: 255, G: 0, B: 0, A: 255})},
		{ID: "img1", Class: "green", Image: makeSyntheticPNG(t, 14, 8, color.RGBA{R: 0, G: 255, B: 0, A: 255})},
		{ID: "img2", Class: "blue", Image: makeSyntheticPNG(t, 9, 11, color.RGBA{R: 0, G: 0, B: 255, A: 255})},
		{ID: "img3", Class: "white", Image: makeSyntheticPNG(t, 16, 16, color.RGBA{R: 255, G: 255, B: 255, A: 255})},
		{ID: "img4", Class: "black", Image: makeSyntheticPNG(t, 10, 10, color.RGBA{R: 0, G: 0, B: 0, A: 255})},
	}

	preproc := classify.DefaultPreprocessorConfig()
	preproc.ImageMean = []float32{0.5, 0.5, 0.5}
	preproc.ImageStd = []float32{0.5, 0.5, 0.5}
	spec := classify.InputSpec{
		Height:       8,
		Width:        8,
		Channels:     3,
		ChannelsAxis: timages.ChannelsLast,
		DType:        dtypes.Float32,
		Preprocessor: preproc,
	}

	// 1. Test parallel preprocessing + host batching + preload (dropIncomplete=true => 2 batches of 2).
	rawDS := &syntheticRawDataset{records: records}
	preprocDS := newParallelPreprocessedDataset(rawDS, spec, 2)
	batchedDS := newHostBatchDataset(preprocDS, spec, 2, true)
	preloaded, nImgs, nBytes, err := preloadBatches(batchedDS, nil)
	require.NoError(t, err)
	defer preloaded.FinalizeAll()

	assert.Equal(t, 4, nImgs)
	assert.Equal(t, int64(4*8*8*3*4), nBytes)
	require.Len(t, preloaded.batches, 2)
	assert.Equal(t, []SampleMeta{{ID: "img0", Class: "red"}, {ID: "img1", Class: "green"}}, preloaded.batches[0].metas)
	assert.Equal(t, []SampleMeta{{ID: "img2", Class: "blue"}, {ID: "img3", Class: "white"}}, preloaded.batches[1].metas)

	// 2. Test disk cache round-trip + dataset.Buffer streaming.
	cachePath := filepath.Join(t.TempDir(), "test_cache.bin")
	created, numCached, err := ensureDiskCache(cachePath, newParallelPreprocessedDataset(rawDS, spec, 2), spec, false)
	require.NoError(t, err)
	assert.True(t, created)
	assert.Equal(t, 5, numCached)

	// Second call should reuse the existing cache file.
	created2, numCached2, err := ensureDiskCache(cachePath, newParallelPreprocessedDataset(rawDS, spec, 2), spec, false)
	require.NoError(t, err)
	assert.False(t, created2)
	assert.Equal(t, 5, numCached2)

	diskDS := dataset.Buffer(newDiskBatchDataset(cachePath, spec, 2, true), 2)
	var diskBatches [][]float32
	var diskMetas [][]SampleMeta
	for b, iterErr := range diskDS.Iter() {
		require.NoError(t, iterErr)
		diskBatches = append(diskBatches, tensors.MustCopyFlatData[float32](b.Inputs[0]))
		diskMetas = append(diskMetas, b.Spec.([]SampleMeta))
		b.Inputs[0].MustFinalizeAll()
	}

	require.Len(t, diskBatches, 2)
	assert.Equal(t, preloaded.batches[0].metas, diskMetas[0])
	assert.Equal(t, preloaded.batches[1].metas, diskMetas[1])
	assert.Equal(t, tensors.MustCopyFlatData[float32](preloaded.batches[0].tensor), diskBatches[0])
	assert.Equal(t, tensors.MustCopyFlatData[float32](preloaded.batches[1].tensor), diskBatches[1])
}
