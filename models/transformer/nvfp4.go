package transformer

import (
	"encoding/binary"
	"math"
	"runtime"
	"sort"
	"strings"
	"sync"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/compute/support/humanize"
	"github.com/gomlx/go-huggingface/models/safetensors"
	"github.com/gomlx/gomlx/core/tensors"
	"github.com/gomlx/gomlx/ml/model"
	"github.com/pkg/errors"
	"k8s.io/klog/v2"
)

// fp8E4M3FNTable maps each 8-bit FP8 E4M3FN code to its Float32 value.
// Format: 1 sign bit, 4 exponent bits (bias=7), 3 mantissa bits, no infinities (0x7F/0xFF are NaN).
var fp8E4M3FNTable = func() [256]float32 {
	var lut [256]float32
	for i := range 256 {
		sign := float32(1.0)
		if i&0x80 != 0 {
			sign = -1.0
		}
		exp := (i >> 3) & 0x0F
		mant := i & 0x07
		switch {
		case exp == 15 && mant == 7:
			lut[i] = float32(math.NaN())
		case exp == 0:
			// Subnormal: (-1)^s * (mant / 8) * 2^-6 = (-1)^s * mant * 2^-9
			lut[i] = sign * float32(mant) * float32(1.0/512.0)
		default:
			lut[i] = sign * (1.0 + float32(mant)/8.0) * float32(math.Ldexp(1.0, exp-7))
		}
	}
	return lut
}()

// e8m0Table maps each 8-bit OCP MX E8M0 shared exponent byte to its Float32 value:
// 2^(byte - 127) for 0..254, and NaN for 255.
var e8m0Table = func() [256]float32 {
	var lut [256]float32
	for i := range 255 {
		lut[i] = float32(math.Ldexp(1.0, i-127))
	}
	lut[255] = float32(math.NaN())
	return lut
}()

// isNVFP4 reports whether the model's config.json declares a ModelOpt NVFP4 or per-tensor
// mixed-precision (NVFP4/MXFP8/BF16) quantization recipe.
func (m *Model) isNVFP4() bool {
	if m.Config.PerTensorQuantization != nil {
		return true
	}
	qc := m.Config.QuantizationConfig
	if qc == nil {
		return false
	}
	algo := strings.ToUpper(strings.TrimSpace(qc.QuantAlgo))
	if strings.Contains(algo, "NVFP4") {
		return true
	}
	if strings.EqualFold(qc.QuantMethod, "modelopt") {
		for _, spec := range qc.QuantizedLayers {
			if strings.Contains(strings.ToUpper(spec.QuantAlgo), "NVFP4") {
				return true
			}
		}
	}
	return false
}

// loadStoreNVFP4 loads NVIDIA ModelOpt NVFP4 safetensors checkpoints into store.
//
// Each NVFP4-quantized weight matrix consists of:
//   - <base>.weight: packed Uint8 [N, K/2] storing two FP4 E2M1 nibbles per byte (low nibble first)
//   - <base>.weight_scale: F8_E4M3 [N, K/16] per-16-element block scale
//   - <base>.weight_scale_2: Float32 scalar [] or [1] per-tensor global scale (amax / 2688.0)
//
// During loading, weight_scale * weight_scale_2 is folded into a single BFloat16 (or Float32 when
// forceFloat32 is set) scale tensor of shape [N, K/16], preserving full FP32 exponent range and
// higher mantissa precision than FP8 (7 bits vs 3 bits), and attached to the packed Uint8 weight
// variable as compute.QuantFP4 (BlockAxis=1, BlockSize=16, PackedDType=Uint4).
// Unmapped tensors (e.g. vision tower weights or calibration input_scale scalars) are skipped
// without reading their bytes or downloading shards that contain no mapped language-model tensors.
func (m *Model) loadStoreNVFP4(backend compute.Backend, store *model.Store, filterFn func(path string) bool) error {
	stModel := safetensors.NewEmpty(m.Repo).WithMMap(m.UseMMap())
	if err := stModel.Load(); err != nil {
		return errors.WithMessagef(err, "failed loading safetensors index for %q", m.Repo.ID)
	}
	if stModel.Index == nil {
		return errors.Errorf("safetensors index missing for %q", m.Repo.ID)
	}

	type weightEntry struct {
		tensorName string
		scopePath  []string
		varName    string
		fullPath   string
		shard      string
		scaleName  string
		scale2Name string
		isNVFP4    bool
	}

	weightMap := stModel.Index.WeightMap
	shardEntries := make(map[string][]weightEntry)
	neededShardsSet := make(map[string]struct{})

	for tensorName, shard := range weightMap {
		if strings.HasSuffix(tensorName, ".weight_scale") ||
			strings.HasSuffix(tensorName, ".weight_scale_2") ||
			strings.HasSuffix(tensorName, ".weight_scale_inv") ||
			strings.HasSuffix(tensorName, ".input_scale") {
			continue
		}
		scopePath, varName, ok := m.mapTensorName(tensorName)
		if !ok {
			continue
		}
		fullPath := "/" + strings.Join(append(append([]string(nil), scopePath...), varName), "/")
		if !filterFn(fullPath) || store.GetVariable(fullPath) != nil {
			continue
		}

		entry := weightEntry{
			tensorName: tensorName,
			scopePath:  scopePath,
			varName:    varName,
			fullPath:   fullPath,
			shard:      shard,
		}
		if strings.HasSuffix(tensorName, ".weight") {
			base := strings.TrimSuffix(tensorName, ".weight")
			scaleName := base + ".weight_scale"
			if _, hasScale := weightMap[scaleName]; hasScale {
				entry.isNVFP4 = true
				entry.scaleName = scaleName
				scale2Name := base + ".weight_scale_2"
				if _, hasScale2 := weightMap[scale2Name]; hasScale2 {
					entry.scale2Name = scale2Name
					neededShardsSet[weightMap[scale2Name]] = struct{}{}
				}
				neededShardsSet[weightMap[scaleName]] = struct{}{}
			}
		}
		neededShardsSet[shard] = struct{}{}
		shardEntries[shard] = append(shardEntries[shard], entry)
	}

	neededShards := make([]string, 0, len(neededShardsSet))
	for shard := range neededShardsSet {
		neededShards = append(neededShards, shard)
	}
	sort.Strings(neededShards)

	if len(neededShards) > 0 {
		if _, err := m.Repo.DownloadFiles(neededShards...); err != nil {
			return errors.WithMessagef(err, "failed downloading safetensors shards for %q", m.Repo.ID)
		}
	}

	// Open shard readers lazily so cross-shard scale lookups work if ever split across shards.
	readers := make(map[string]*safetensors.TensorReader, len(neededShards))
	getReader := func(shard string) (*safetensors.TensorReader, error) {
		if r, ok := readers[shard]; ok {
			return r, nil
		}
		r, err := stModel.NewTensorReader(shard)
		if err != nil {
			return nil, err
		}
		readers[shard] = r
		return r, nil
	}
	defer func() {
		for _, r := range readers {
			_ = r.Close()
		}
	}()

	var totalParams int64
	var totalBytes int64
	loadBackend := backend
	if m.forceFloat32 {
		loadBackend = nil
	}

	for _, shard := range neededShards {
		entries := shardEntries[shard]
		if len(entries) == 0 {
			continue
		}
		reader, err := getReader(shard)
		if err != nil {
			return errors.WithMessagef(err, "failed opening shard %q for %q", shard, m.Repo.ID)
		}

		// Sort by byte offset inside shard for sequential disk I/O.
		sort.Slice(entries, func(i, j int) bool {
			mi := reader.Header.Tensors[entries[i].tensorName]
			mj := reader.Header.Tensors[entries[j].tensorName]
			if mi == nil || mj == nil {
				return entries[i].tensorName < entries[j].tensorName
			}
			return mi.DataOffsets[0] < mj.DataOffsets[0]
		})

		for _, entry := range entries {
			if !entry.isNVFP4 {
				t, err := reader.ReadTensor(loadBackend, entry.tensorName)
				if err != nil {
					return errors.WithMessagef(err, "failed reading tensor %q", entry.tensorName)
				}
				if m.forceFloat32 {
					converted, err := ensureFloat32HostTensor(t)
					if err != nil {
						t.FinalizeAll()
						return errors.WithMessagef(err, "failed converting tensor %q to Float32", entry.fullPath)
					}
					t = converted
					if backend != nil {
						if err := t.ToDevice(backend, 0); err != nil {
							t.FinalizeAll()
							return errors.WithMessagef(err, "failed transferring tensor %q to device", entry.fullPath)
						}
					}
				}
				sh := t.Shape()
				totalParams += int64(sh.Size())
				totalBytes += int64(sh.ByteSize())

				subScope := store.RootScope()
				for _, part := range entry.scopePath {
					subScope = subScope.In("%s", part)
				}
				subScope.VariableWithValue(entry.varName, t)
				continue
			}

			scaleShard := weightMap[entry.scaleName]
			scaleReader, err := getReader(scaleShard)
			if err != nil {
				return errors.WithMessagef(err, "failed opening scale shard %q for %q", scaleShard, entry.scaleName)
			}
			scaleMeta, scaleRaw, err := scaleReader.ReadTensorRawBytes(entry.scaleName)
			if err != nil {
				return errors.WithMessagef(err, "failed reading weight_scale %q", entry.scaleName)
			}

			wMeta := reader.Header.Tensors[entry.tensorName]
			if wMeta != nil && (strings.EqualFold(wMeta.Dtype, "F8_E4M3") || strings.EqualFold(wMeta.Dtype, "F8_E4M3FN")) {
				// MXFP8 quantized weight: F8_E4M3 [N, K] + U8 E8M0 block-32 scale [N, K/32].
				// Decode to BFloat16 (or Float32 when forceFloat32 is set) at load time so all backends
				// execute it natively while NVFP4 matrices stay compressed as compute.QuantFP4.
				_, wRaw, err := reader.ReadTensorRawBytes(entry.tensorName)
				if err != nil {
					return errors.WithMessagef(err, "failed reading MXFP8 weight %q", entry.tensorName)
				}
				decoded, err := decodeMXFP8Tensor(wMeta, wRaw, scaleMeta, scaleRaw, m.forceFloat32)
				if err != nil {
					return errors.WithMessagef(err, "failed decoding MXFP8 weight %q", entry.tensorName)
				}
				if backend != nil {
					if err := decoded.ToDevice(backend, 0); err != nil {
						decoded.FinalizeAll()
						return errors.WithMessagef(err, "failed transferring MXFP8 weight %q to device", entry.tensorName)
					}
				}
				sh := decoded.Shape()
				totalParams += int64(sh.Size())
				totalBytes += int64(sh.ByteSize())

				subScope := store.RootScope()
				for _, part := range entry.scopePath {
					subScope = subScope.In("%s", part)
				}
				subScope.VariableWithValue(entry.varName, decoded)
				continue
			}

			// NVFP4 quantized weight: packed Uint8 [N, K/2] + F8_E4M3 [N, K/16] + optional F32 scale_2.
			wTensor, err := reader.ReadTensor(backend, entry.tensorName)
			if err != nil {
				return errors.WithMessagef(err, "failed reading NVFP4 weight %q", entry.tensorName)
			}
			if wTensor.DType() != dtypes.Uint8 || wTensor.Rank() != 2 {
				wTensor.FinalizeAll()
				return errors.Errorf("expected 2D Uint8 packed NVFP4 weight for %q, got %s", entry.tensorName, wTensor.Shape())
			}

			scale2 := float32(1.0)
			if entry.scale2Name != "" {
				s2Shard := weightMap[entry.scale2Name]
				s2Reader, err := getReader(s2Shard)
				if err != nil {
					wTensor.FinalizeAll()
					return errors.WithMessagef(err, "failed opening scale_2 shard %q for %q", s2Shard, entry.scale2Name)
				}
				s2Meta, s2Raw, err := s2Reader.ReadTensorRawBytes(entry.scale2Name)
				if err != nil {
					wTensor.FinalizeAll()
					return errors.WithMessagef(err, "failed reading NVFP4 weight_scale_2 %q", entry.scale2Name)
				}
				scale2, err = parseScalarFloat32(s2Meta.Dtype, s2Raw)
				if err != nil {
					wTensor.FinalizeAll()
					return errors.WithMessagef(err, "failed parsing NVFP4 weight_scale_2 %q", entry.scale2Name)
				}
			}

			scaleTensor, err := decodeNVFP4ScaleTensor(scaleMeta, scaleRaw, scale2, m.forceFloat32)
			if err != nil {
				wTensor.FinalizeAll()
				return errors.WithMessagef(err, "failed decoding NVFP4 scale %q", entry.scaleName)
			}
			if backend != nil {
				if err := scaleTensor.ToDevice(backend, 0); err != nil {
					wTensor.FinalizeAll()
					scaleTensor.FinalizeAll()
					return errors.WithMessagef(err, "failed transferring NVFP4 scale %q to device", entry.scaleName)
				}
			}

			wDims := wTensor.Shape().Dimensions
			logicalN := wDims[0]
			logicalK := wDims[1] * 2
			blockSize := 16
			if len(scaleMeta.Shape) == 2 && scaleMeta.Shape[1] > 0 && logicalK%scaleMeta.Shape[1] == 0 {
				blockSize = logicalK / scaleMeta.Shape[1]
			}

			totalParams += int64(logicalN) * int64(logicalK)
			totalBytes += int64(wTensor.Shape().ByteSize()) + int64(scaleTensor.Shape().ByteSize())

			subScope := store.RootScope()
			for _, part := range entry.scopePath {
				subScope = subScope.In("%s", part)
			}
			scaleVar := subScope.VariableWithValue(entry.varName+"_scale", scaleTensor)
			wVar := subScope.VariableWithValue(entry.varName, wTensor)
			wVar.WithQuantization(&model.Quantization{
				Scheme:      compute.QuantFP4,
				Scale:       scaleVar,
				BlockAxis:   1,
				BlockSize:   blockSize,
				PackedDType: dtypes.Uint4,
			})
		}

		// Close shard reader if no later shard needs it for cross-shard scales.
		_ = reader.Close()
		delete(readers, shard)
	}

	klog.V(1).Infof("loadStoreNVFP4: Loaded %s logical parameters (%s compressed/in-memory bytes)",
		humanize.Count(totalParams), humanize.Bytes(totalBytes))
	m.totalParameters = &totalParams
	m.totalBytes = &totalBytes
	return nil
}

func parseScalarFloat32(dtype string, raw []byte) (float32, error) {
	switch strings.ToUpper(dtype) {
	case "F32":
		if len(raw) < 4 {
			return 0, errors.Errorf("F32 scalar has %d bytes, expected 4", len(raw))
		}
		return math.Float32frombits(binary.LittleEndian.Uint32(raw[:4])), nil
	case "BF16":
		if len(raw) < 2 {
			return 0, errors.Errorf("BF16 scalar has %d bytes, expected 2", len(raw))
		}
		return bfloat16.BFloat16(binary.LittleEndian.Uint16(raw[:2])).Float32(), nil
	default:
		return 0, errors.Errorf("unsupported weight_scale_2 dtype %q", dtype)
	}
}

// decodeNVFP4ScaleTensor decodes raw F8_E4M3 block scales multiplied by the per-tensor scale2
// into a BFloat16 (or Float32 when forceFloat32 is true) host tensor.
func decodeNVFP4ScaleTensor(meta *safetensors.TensorMetadata, raw []byte, scale2 float32, forceFloat32 bool) (*tensors.Tensor, error) {
	if !strings.EqualFold(meta.Dtype, "F8_E4M3") && !strings.EqualFold(meta.Dtype, "F8_E4M3FN") {
		return nil, errors.Errorf("unsupported NVFP4 weight_scale dtype %q (expected F8_E4M3)", meta.Dtype)
	}
	nElems := 1
	for _, d := range meta.Shape {
		nElems *= d
	}
	if len(raw) != nElems {
		return nil, errors.Errorf("NVFP4 weight_scale byte length %d does not match shape %v (%d elements)", len(raw), meta.Shape, nElems)
	}

	// Pre-multiply the 256-entry FP8 LUT by scale2 once so the inner loop is a single table lookup!
	if forceFloat32 {
		var scaledF32 [256]float32
		for i := range 256 {
			scaledF32[i] = fp8E4M3FNTable[i] * scale2
		}
		out := tensors.FromShape(shapes.Make(dtypes.Float32, meta.Shape...))
		_ = out.MutableFlatData(func(dstAny any) {
			dst := dstAny.([]float32)
			parallelChunkBytes(nElems, func(start, end int) {
				for i := start; i < end; i++ {
					dst[i] = scaledF32[raw[i]]
				}
			})
		})
		return out, nil
	}

	var scaledBF16 [256]bfloat16.BFloat16
	for i := range 256 {
		scaledBF16[i] = bfloat16.FromFloat32(fp8E4M3FNTable[i] * scale2)
	}
	out := tensors.FromShape(shapes.Make(dtypes.BFloat16, meta.Shape...))
	_ = out.MutableFlatData(func(dstAny any) {
		dst := dstAny.([]bfloat16.BFloat16)
		parallelChunkBytes(nElems, func(start, end int) {
			for i := start; i < end; i++ {
				dst[i] = scaledBF16[raw[i]]
			}
		})
	})
	return out, nil
}

// decodeMXFP8Tensor decodes an OCP MXFP8 2D weight tensor (F8_E4M3 [N, K] + U8 E8M0 block scales
// [N, K/blockSize], typically blockSize=32) into a BFloat16 (or Float32 when forceFloat32 is true)
// host tensor of shape [N, K].
func decodeMXFP8Tensor(
	wMeta *safetensors.TensorMetadata, wRaw []byte,
	scaleMeta *safetensors.TensorMetadata, scaleRaw []byte,
	forceFloat32 bool,
) (*tensors.Tensor, error) {
	if len(wMeta.Shape) != 2 || len(scaleMeta.Shape) != 2 {
		return nil, errors.Errorf("MXFP8 requires 2D weight %v and 2D scale %v", wMeta.Shape, scaleMeta.Shape)
	}
	if !strings.EqualFold(scaleMeta.Dtype, "U8") && !strings.EqualFold(scaleMeta.Dtype, "F8_E8M0") {
		return nil, errors.Errorf("unsupported MXFP8 weight_scale dtype %q (expected U8 E8M0)", scaleMeta.Dtype)
	}
	nRows, nCols := wMeta.Shape[0], wMeta.Shape[1]
	sRows, numBlocks := scaleMeta.Shape[0], scaleMeta.Shape[1]
	if sRows != nRows || numBlocks <= 0 || nCols%numBlocks != 0 {
		return nil, errors.Errorf("MXFP8 weight shape %v incompatible with scale shape %v", wMeta.Shape, scaleMeta.Shape)
	}
	if len(wRaw) != nRows*nCols {
		return nil, errors.Errorf("MXFP8 weight byte length %d != %d", len(wRaw), nRows*nCols)
	}
	if len(scaleRaw) != sRows*numBlocks {
		return nil, errors.Errorf("MXFP8 scale byte length %d != %d", len(scaleRaw), sRows*numBlocks)
	}
	blockSize := nCols / numBlocks

	if forceFloat32 {
		out := tensors.FromShape(shapes.Make(dtypes.Float32, nRows, nCols))
		_ = out.MutableFlatData(func(dstAny any) {
			dst := dstAny.([]float32)
			parallelChunkBytes(nRows*numBlocks, func(startBlk, endBlk int) {
				for flatBlk := startBlk; flatBlk < endBlk; flatBlk++ {
					scale := e8m0Table[scaleRaw[flatBlk]]
					base := flatBlk * blockSize
					src := wRaw[base : base+blockSize]
					d := dst[base : base+blockSize]
					for j := range blockSize {
						d[j] = fp8E4M3FNTable[src[j]] * scale
					}
				}
			})
		})
		return out, nil
	}

	out := tensors.FromShape(shapes.Make(dtypes.BFloat16, nRows, nCols))
	_ = out.MutableFlatData(func(dstAny any) {
		dst := dstAny.([]bfloat16.BFloat16)
		parallelChunkBytes(nRows*numBlocks, func(startBlk, endBlk int) {
			for flatBlk := startBlk; flatBlk < endBlk; flatBlk++ {
				scale := e8m0Table[scaleRaw[flatBlk]]
				base := flatBlk * blockSize
				src := wRaw[base : base+blockSize]
				d := dst[base : base+blockSize]
				for j := range blockSize {
					d[j] = bfloat16.FromFloat32(fp8E4M3FNTable[src[j]] * scale)
				}
			}
		})
	})
	return out, nil
}

func parallelChunkBytes(n int, fn func(start, end int)) {
	const minPerWorker = 65536
	workers := runtime.GOMAXPROCS(0)
	if workers <= 1 || n < minPerWorker*2 {
		fn(0, n)
		return
	}
	if maxW := n / minPerWorker; maxW < workers {
		workers = maxW
	}
	chunk := (n + workers - 1) / workers
	var wg sync.WaitGroup
	for w := range workers {
		start := w * chunk
		if start >= n {
			break
		}
		end := min(start+chunk, n)
		wg.Add(1)
		go func(s, e int) {
			defer wg.Done()
			fn(s, e)
		}(start, end)
	}
	wg.Wait()
}
