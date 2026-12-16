// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package main

import (
	"bufio"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"iter"
	"os"
	"path/filepath"
	"time"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/dtypes/float16"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/compute/support/humanize"
	hfdatasets "github.com/gomlx/go-huggingface/datasets"
	imagenet21k "github.com/gomlx/go-huggingface/examples/ImageNet21K"
	"github.com/gomlx/go-huggingface/models/image/classify"
	"github.com/gomlx/gomlx/core/tensors"
	timages "github.com/gomlx/gomlx/core/tensors/images"
	"github.com/gomlx/gomlx/ml/dataset"
	"github.com/gomlx/gomlx/ml/train"
)

// SampleMeta carries optional ground-truth metadata alongside each preprocessed image.
type SampleMeta struct {
	ID    string `json:"id"`
	Class string `json:"class"`
}

// imageNet21KRawDataset implements train.Dataset yielding raw imagenet21k.Record values
// in train.Batch.Spec (avoiding copying compressed PNG bytes into tensors prior to decoding).
type imageNet21KRawDataset struct {
	ds    *hfdatasets.Dataset
	limit int
}

var _ train.Dataset = (*imageNet21KRawDataset)(nil)

func newImageNet21KRawDataset(limit int) *imageNet21KRawDataset {
	return &imageNet21KRawDataset{
		ds:    hfdatasets.New(imagenet21k.ID),
		limit: limit,
	}
}

func (d *imageNet21KRawDataset) Name() string {
	return "ImageNet21K"
}

func (d *imageNet21KRawDataset) Iter() iter.Seq2[train.Batch, error] {
	return func(yield func(train.Batch, error) bool) {
		count := 0
		// IterParquetFromDataset downloads shards lazily one at a time.
		// Breaking after d.limit ensures we never download the full 3.88 TB dataset.
		for rec, err := range hfdatasets.IterParquetFromDataset[imagenet21k.Record](d.ds, imagenet21k.Config, imagenet21k.TrainSplit) {
			if err != nil {
				yield(train.Batch{}, err)
				return
			}
			if !yield(train.Batch{Spec: rec}, nil) {
				return
			}
			count++
			if d.limit > 0 && count >= d.limit {
				return
			}
		}
	}
}

// newParallelPreprocessedDataset wraps rawDS in GoMLX's dataset.ParallelMapOnHost so PNG
// decoding, resizing/cropping, normalization, and layout/dtype conversion execute in parallel
// across CPU workers directly into the model's expected InputSpec.
func newParallelPreprocessedDataset(rawDS train.Dataset, spec classify.InputSpec, workers int) train.Dataset {
	return dataset.ParallelMapOnHost(rawDS, func(batch train.Batch) train.Batch {
		rec, ok := batch.Spec.(imagenet21k.Record)
		if !ok {
			return train.Batch{Spec: fmt.Errorf("unexpected raw batch spec type %T", batch.Spec)}
		}
		img, _, err := rec.DecodeImage()
		if err != nil {
			return train.Batch{Spec: fmt.Errorf("failed decoding image %s: %w", rec.ID, err)}
		}
		t, err := classify.PreprocessImage(img, spec)
		if err != nil {
			return train.Batch{Spec: fmt.Errorf("failed preprocessing image %s: %w", rec.ID, err)}
		}
		return train.Batch{
			Inputs: []*tensors.Tensor{t},
			Spec:   SampleMeta{ID: rec.ID, Class: rec.Class},
		}
	}).WithParallelism(workers).WithPreserveOrder(true)
}

// hostBatchDataset implements train.Dataset and packs single-image host tensors into
// contiguous [B, ...] host tensors without touching accelerator VRAM.
type hostBatchDataset struct {
	source         train.Dataset
	spec           classify.InputSpec
	batchSize      int
	dropIncomplete bool
}

var _ train.Dataset = (*hostBatchDataset)(nil)

func newHostBatchDataset(source train.Dataset, spec classify.InputSpec, batchSize int, dropIncomplete bool) *hostBatchDataset {
	return &hostBatchDataset{
		source:         source,
		spec:           spec,
		batchSize:      batchSize,
		dropIncomplete: dropIncomplete,
	}
}

func (d *hostBatchDataset) Name() string {
	return fmt.Sprintf("%s [HostBatch=%d]", d.source.Name(), d.batchSize)
}

func (d *hostBatchDataset) Iter() iter.Seq2[train.Batch, error] {
	return func(yield func(train.Batch, error) bool) {
		pending := make([]*tensors.Tensor, 0, d.batchSize)
		metas := make([]SampleMeta, 0, d.batchSize)

		finalizePending := func() {
			for _, t := range pending {
				t.MustFinalizeAll()
			}
			pending = pending[:0]
			metas = metas[:0]
		}
		defer finalizePending()

		emit := func() bool {
			if len(pending) == 0 {
				return true
			}
			batched, err := stackHostTensors(pending, d.spec)
			batchMetas := make([]SampleMeta, len(metas))
			copy(batchMetas, metas)
			finalizePending()
			if err != nil {
				yield(train.Batch{}, err)
				return false
			}
			return yield(train.Batch{
				Inputs: []*tensors.Tensor{batched},
				Spec:   batchMetas,
			}, nil)
		}

		for item, err := range d.source.Iter() {
			if err != nil {
				yield(train.Batch{}, err)
				return
			}
			if len(item.Inputs) != 1 {
				yield(train.Batch{}, fmt.Errorf("hostBatchDataset: expected 1 input tensor, got %d", len(item.Inputs)))
				return
			}
			pending = append(pending, item.Inputs[0])
			if meta, ok := item.Spec.(SampleMeta); ok {
				metas = append(metas, meta)
			} else {
				metas = append(metas, SampleMeta{})
			}
			if len(pending) == d.batchSize {
				if !emit() {
					return
				}
			}
		}

		if len(pending) > 0 && !d.dropIncomplete {
			emit()
		}
	}
}

// stackHostTensors copies len(parts) single-image host tensors into one contiguous [B, ...] host tensor.
func stackHostTensors(parts []*tensors.Tensor, spec classify.InputSpec) (*tensors.Tensor, error) {
	b := len(parts)
	out := tensors.FromShape(spec.BatchShape(b))
	singleElems := spec.SingleImageShape().Size()

	switch spec.DType {
	case dtypes.Float32:
		tensors.MutableFlatData[float32](out, func(dst []float32) {
			for i, p := range parts {
				tensors.ConstFlatData[float32](p, func(src []float32) {
					copy(dst[i*singleElems:(i+1)*singleElems], src)
				})
			}
		})
	case dtypes.Float16:
		tensors.MutableFlatData[float16.Float16](out, func(dst []float16.Float16) {
			for i, p := range parts {
				tensors.ConstFlatData[float16.Float16](p, func(src []float16.Float16) {
					copy(dst[i*singleElems:(i+1)*singleElems], src)
				})
			}
		})
	case dtypes.BFloat16:
		tensors.MutableFlatData[bfloat16.BFloat16](out, func(dst []bfloat16.BFloat16) {
			for i, p := range parts {
				tensors.ConstFlatData[bfloat16.BFloat16](p, func(src []bfloat16.BFloat16) {
					copy(dst[i*singleElems:(i+1)*singleElems], src)
				})
			}
		})
	default:
		out.MustFinalizeAll()
		return nil, fmt.Errorf("stackHostTensors: unsupported dtype %s", spec.DType)
	}
	return out, nil
}

// preloadedBatch holds a materialized preprocessed batch in host RAM.
type preloadedBatch struct {
	tensor *tensors.Tensor
	metas  []SampleMeta
}

// preloadedDataset implements train.Dataset over in-memory preloaded batches without
// freeing them after each iteration so they can be reused across repeats.
type preloadedDataset struct {
	batches []preloadedBatch
}

var _ train.Dataset = (*preloadedDataset)(nil)

func (d *preloadedDataset) Name() string {
	return fmt.Sprintf("Preloaded(%d batches)", len(d.batches))
}

func (d *preloadedDataset) Iter() iter.Seq2[train.Batch, error] {
	return func(yield func(train.Batch, error) bool) {
		for _, b := range d.batches {
			if !yield(train.Batch{Inputs: []*tensors.Tensor{b.tensor}, Spec: b.metas}, nil) {
				return
			}
		}
	}
}

func (d *preloadedDataset) FinalizeAll() {
	for _, b := range d.batches {
		b.tensor.MustFinalizeAll()
	}
	d.batches = nil
}

// preloadBatches materializes all batches of ds into memory before the benchmark timer starts.
// When backend supports shared host/device buffers (backend.HasSharedBuffers()), each batch is
// promoted to a shared buffer up front so the first timed pass does not pay one-time shared-buffer
// allocation and copy overhead inside inference timing.
func preloadBatches(ds train.Dataset, backend compute.Backend) (*preloadedDataset, int, int64, error) {
	useShared := backend != nil && backend.HasSharedBuffers()
	var batches []preloadedBatch
	totalImages := 0
	var totalBytes int64
	cleanup := func() {
		for _, pb := range batches {
			pb.tensor.MustFinalizeAll()
		}
	}
	for b, err := range ds.Iter() {
		if err != nil {
			cleanup()
			return nil, 0, 0, err
		}
		t := b.Inputs[0]
		if useShared {
			if err := t.MaterializeOnDevice(backend, true, 0); err != nil {
				t.MustFinalizeAll()
				cleanup()
				return nil, 0, 0, fmt.Errorf("failed materializing preloaded batch on shared buffer: %w", err)
			}
		}
		metas, _ := b.Spec.([]SampleMeta)
		batches = append(batches, preloadedBatch{tensor: t, metas: metas})
		totalImages += t.Shape().Dimensions[0]
		totalBytes += int64(t.Shape().ByteSize())
	}
	return &preloadedDataset{batches: batches}, totalImages, totalBytes, nil
}

// ---------------------------------------------------------------------------
// Disk-cached preprocessed image dataset
// ---------------------------------------------------------------------------

var diskCacheMagic = [8]byte{'G', 'I', 'M', 'G', 'C', '0', '0', '1'}

type diskCacheHeader struct {
	Magic         [8]byte
	NumImages     uint64
	Height        uint32
	Width         uint32
	Channels      uint32
	ChannelsAxis  uint8
	DType         uint8
	Reserved      [2]byte
	ImageByteSize uint64
	MetaOffset    uint64
}

func diskCacheFilePath(cacheDir string, limit int, spec classify.InputSpec) string {
	p := spec.Preprocessor
	if p == nil {
		p = classify.DefaultPreprocessorConfig()
	}
	doCrop := p.DoCenterCrop != nil && *p.DoCenterCrop
	doNorm := p.DoNormalize != nil && *p.DoNormalize
	doRescale := p.DoRescale == nil || *p.DoRescale
	rf := 1.0 / 255.0
	if p.RescaleFactor != nil {
		rf = *p.RescaleFactor
	}
	key := fmt.Sprintf("ds=%s|limit=%d|h=%d|w=%d|c=%d|axis=%d|dt=%s|crop=%t|cpct=%.4f|se=%d|norm=%t|mean=%v|std=%v|resc=%t|rf=%.8f|interp=%s|res=%d",
		imagenet21k.ID, limit, spec.Height, spec.Width, spec.Channels, spec.ChannelsAxis, spec.DType,
		doCrop, p.CropPct, p.Size.ShortestEdge, doNorm, p.ImageMean, p.ImageStd, doRescale, rf, p.Interp, p.Resample)
	sum := sha256.Sum256([]byte(key))
	layout := "nhwc"
	if spec.ChannelsAxis == timages.ChannelsFirst {
		layout = "nchw"
	}
	name := fmt.Sprintf("imagenet21k_%d_%dx%d_%s_%s_%s.bin",
		limit, spec.Height, spec.Width, layout, spec.DType, hex.EncodeToString(sum[:6]))
	return filepath.Join(cacheDir, name)
}

// ensureDiskCache builds the disk cache file in streaming fashion (bounded RAM) if it does not
// already exist, returning its path and whether it was newly created.
func ensureDiskCache(cachePath string, singleImageDS train.Dataset, spec classify.InputSpec, rebuild bool) (created bool, numImages int, err error) {
	if !rebuild {
		if hdr, readErr := readDiskCacheHeader(cachePath); readErr == nil {
			if int(hdr.Height) == spec.Height && int(hdr.Width) == spec.Width &&
				int(hdr.Channels) == spec.Channels &&
				timages.ChannelsAxisConfig(hdr.ChannelsAxis) == spec.ChannelsAxis &&
				dtypes.DType(hdr.DType) == spec.DType {
				return false, int(hdr.NumImages), nil
			}
		}
	}

	if err := os.MkdirAll(filepath.Dir(cachePath), 0o755); err != nil {
		return false, 0, fmt.Errorf("failed creating cache dir: %w", err)
	}

	tmpPath := cachePath + ".tmp"
	f, err := os.Create(tmpPath)
	if err != nil {
		return false, 0, fmt.Errorf("failed creating cache file %q: %w", tmpPath, err)
	}
	cleanup := true
	defer func() {
		if f != nil {
			f.Close()
		}
		if cleanup {
			_ = os.Remove(tmpPath)
		}
	}()

	// Reserve header space.
	hdr := diskCacheHeader{
		Magic:         diskCacheMagic,
		Height:        uint32(spec.Height),
		Width:         uint32(spec.Width),
		Channels:      uint32(spec.Channels),
		ChannelsAxis:  uint8(spec.ChannelsAxis),
		DType:         uint8(spec.DType),
		ImageByteSize: uint64(spec.SingleImageShape().ByteSize()),
	}
	if err := binary.Write(f, binary.LittleEndian, &hdr); err != nil {
		return false, 0, err
	}

	bw := bufio.NewWriterSize(f, 4*1024*1024)
	var metas []SampleMeta
	start := time.Now()
	for item, iterErr := range singleImageDS.Iter() {
		if iterErr != nil {
			return false, 0, iterErr
		}
		t := item.Inputs[0]
		writeErr := writeTensorRawBytes(bw, t)
		t.MustFinalizeAll()
		if writeErr != nil {
			return false, 0, fmt.Errorf("failed writing cached image %d: %w", len(metas), writeErr)
		}
		if meta, ok := item.Spec.(SampleMeta); ok {
			metas = append(metas, meta)
		} else {
			metas = append(metas, SampleMeta{})
		}
	}
	if err := bw.Flush(); err != nil {
		return false, 0, err
	}

	metaOffset, err := f.Seek(0, io.SeekCurrent)
	if err != nil {
		return false, 0, err
	}
	metaJSON, err := json.Marshal(metas)
	if err != nil {
		return false, 0, err
	}
	if _, err := f.Write(metaJSON); err != nil {
		return false, 0, err
	}

	// Patch header with final count and metadata offset.
	hdr.NumImages = uint64(len(metas))
	hdr.MetaOffset = uint64(metaOffset)
	if _, err := f.Seek(0, io.SeekStart); err != nil {
		return false, 0, err
	}
	if err := binary.Write(f, binary.LittleEndian, &hdr); err != nil {
		return false, 0, err
	}
	if err := f.Close(); err != nil {
		f = nil
		return false, 0, err
	}
	f = nil

	if err := os.Rename(tmpPath, cachePath); err != nil {
		return false, 0, err
	}
	cleanup = false

	totalSize := int64(hdr.NumImages)*int64(hdr.ImageByteSize) + int64(len(metaJSON))
	fmt.Printf("- Wrote disk cache %q (%d images, %s) in %s\n",
		cachePath, len(metas), humanize.Bytes(totalSize), time.Since(start).Round(time.Millisecond))
	return true, len(metas), nil
}

func readDiskCacheHeader(path string) (diskCacheHeader, error) {
	var hdr diskCacheHeader
	f, err := os.Open(path)
	if err != nil {
		return hdr, err
	}
	defer f.Close()
	if err := binary.Read(f, binary.LittleEndian, &hdr); err != nil {
		return hdr, err
	}
	if hdr.Magic != diskCacheMagic {
		return hdr, fmt.Errorf("invalid disk cache magic in %q", path)
	}
	return hdr, nil
}

func writeTensorRawBytes(w io.Writer, t *tensors.Tensor) error {
	var writeErr error
	t.ConstBytes(func(data []byte) {
		_, writeErr = w.Write(data)
	})
	return writeErr
}

// diskBatchDataset implements train.Dataset reading preprocessed image batches sequentially
// from a disk cache file created by ensureDiskCache.
type diskBatchDataset struct {
	path           string
	spec           classify.InputSpec
	batchSize      int
	dropIncomplete bool
}

var _ train.Dataset = (*diskBatchDataset)(nil)

func newDiskBatchDataset(path string, spec classify.InputSpec, batchSize int, dropIncomplete bool) *diskBatchDataset {
	return &diskBatchDataset{
		path:           path,
		spec:           spec,
		batchSize:      batchSize,
		dropIncomplete: dropIncomplete,
	}
}

func (d *diskBatchDataset) Name() string {
	return fmt.Sprintf("DiskCache(%s)", filepath.Base(d.path))
}

func (d *diskBatchDataset) Iter() iter.Seq2[train.Batch, error] {
	return func(yield func(train.Batch, error) bool) {
		f, err := os.Open(d.path)
		if err != nil {
			yield(train.Batch{}, err)
			return
		}
		defer f.Close()

		var hdr diskCacheHeader
		if err := binary.Read(f, binary.LittleEndian, &hdr); err != nil {
			yield(train.Batch{}, err)
			return
		}
		if hdr.Magic != diskCacheMagic {
			yield(train.Batch{}, fmt.Errorf("invalid disk cache magic in %q", d.path))
			return
		}
		dataOffset, err := f.Seek(0, io.SeekCurrent)
		if err != nil {
			yield(train.Batch{}, err)
			return
		}

		// Read metadata trailer.
		if _, err := f.Seek(int64(hdr.MetaOffset), io.SeekStart); err != nil {
			yield(train.Batch{}, err)
			return
		}
		metaBytes, err := io.ReadAll(f)
		if err != nil {
			yield(train.Batch{}, err)
			return
		}
		var metas []SampleMeta
		if err := json.Unmarshal(metaBytes, &metas); err != nil {
			yield(train.Batch{}, err)
			return
		}

		// Seek back to start of raw image tensor data.
		if _, err := f.Seek(dataOffset, io.SeekStart); err != nil {
			yield(train.Batch{}, err)
			return
		}
		br := bufio.NewReaderSize(f, 4*1024*1024)

		total := int(hdr.NumImages)
		for offset := 0; offset < total; offset += d.batchSize {
			b := min(d.batchSize, total-offset)
			if b < d.batchSize && d.dropIncomplete {
				break
			}
			batchShape := d.spec.BatchShape(b)
			if int64(batchShape.ByteSize()) != int64(b)*int64(hdr.ImageByteSize) {
				yield(train.Batch{}, fmt.Errorf("disk cache image byte size mismatch: header=%d, shape=%s",
					hdr.ImageByteSize, batchShape))
				return
			}
			t := tensors.FromShape(batchShape)
			var readErr error
			t.MutableBytes(func(dst []byte) {
				_, readErr = io.ReadFull(br, dst)
			})
			if readErr != nil {
				t.MustFinalizeAll()
				yield(train.Batch{}, fmt.Errorf("failed reading batch at offset %d from %q: %w", offset, d.path, readErr))
				return
			}
			var batchMetas []SampleMeta
			if offset+b <= len(metas) {
				batchMetas = metas[offset : offset+b]
			}
			if !yield(train.Batch{Inputs: []*tensors.Tensor{t}, Spec: batchMetas}, nil) {
				return
			}
		}
	}
}

// Helper to verify shapes match during tests or callers.
func batchNumImages(t *tensors.Tensor) int {
	if t == nil || t.Rank() == 0 {
		return 0
	}
	return t.Shape().Dimensions[0]
}

// Ensure shapes import is used for shape checks.
var _ = shapes.Shape{}
