// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

// Image classification benchmark CLI iterating over ImageNet-21K and classifying images
// using HuggingFace SafeTensors (ViT / DeiT, ResNet) or ONNX vision models on GoMLX.
package main

import (
	"flag"
	"fmt"
	"math"
	"os"
	"runtime"
	"slices"
	"syscall"
	"time"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/compute/support/humanize"
	"github.com/gomlx/go-huggingface/hub"
	"github.com/gomlx/go-huggingface/models/image/classify"
	_ "github.com/gomlx/gomlx/backends/default"
	"github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/core/tensors"
	"github.com/gomlx/gomlx/ml/dataset"
	"github.com/gomlx/gomlx/ml/model"
	modelonnx "github.com/gomlx/gomlx/ml/model/onnx"
	"github.com/gomlx/gomlx/ml/train"
	"github.com/gomlx/gomlx/ui/commandline"
	"k8s.io/klog/v2"
)

var (
	flagModel = flag.String("model", "google/vit-base-patch16-224",
		"HuggingFace image classification model repo (SafeTensors ViT/DeiT/ResNet or ONNX), optionally with @<revision> and/or :<dtype>. "+
			"Examples: \"google/vit-base-patch16-224\", \"microsoft/resnet-50\", \"Xenova/convnext-tiny-224:f16\".")
	flagDType = flag.String("dtype", "",
		"Model data type / quantization version to load (e.g. f32, f16, bf16, q8, int8, uint8, q4, q4f16, bnb4). "+
			"Case-insensitive with common aliases (fp32/float32, fp16/float16, bfloat16, quantized->q8). "+
			"Can also be passed via -model=<repo>:<dtype>. "+
			"When a repository provides multiple data type versions and neither -dtype nor -onnx_file is set, "+
			"the recognized versions are printed and the program exits with an error.")
	flagONNXFile = flag.String("onnx_file", "",
		"Optional path to a specific .onnx file inside the repo (forces ONNX mode even if SafeTensors exist; mutually exclusive with -dtype).")
	flagLimit = flag.Int("limit", 256,
		"Number of ImageNet-21K images to process. Keep modest (e.g. <= 1500) to avoid downloading extra ~700MB Parquet shards.")
	flagBatchSize = flag.Int("batch", 16,
		"Batch size for inference.")
	flagDropIncomplete = flag.Bool("drop_incomplete", true,
		"Drop trailing incomplete batch so static backends do not compile an extra batch shape.")
	flagWorkers = flag.Int("workers", runtime.NumCPU(),
		"Number of parallel CPU goroutines for image decoding and resizing.")
	flagBuffer = flag.Int("buffer", 4,
		"Number of preprocessed batches to buffer/prefetch. Set -buffer=-1 or >= total batches (or set -preload) "+
			"to materialize all preprocessed batches in RAM before starting the benchmark timer.")
	flagPreload = flag.Bool("preload", false,
		"Materialize all preprocessed batches in RAM before starting the benchmark timer so image decoding/resizing has zero impact on inference timing.")
	flagRepeat = flag.Int("repeat", 1,
		"Number of passes over the dataset (reuses in-memory batches when preloaded, or disk cache when -cache_dir is set).")
	flagCacheDir = flag.String("cache_dir", "",
		"Optional directory to cache preprocessed/scaled/normalized image tensors on disk (streams with bounded RAM for large benchmarks).")
	flagRebuildCache = flag.Bool("rebuild_cache", false,
		"Force rebuilding the disk cache file in -cache_dir even if one already exists.")
	flagInterp = flag.String("interp", "auto",
		"CPU interpolation kernel for resizing: auto, bilinear, bicubic, approx.")
	flagSize = flag.Int("size", 0,
		"Optional override for target image height & width (0 uses the model's preprocessor_config.json / config.json).")
	flagWarmup = flag.Int("warmup", 5,
		"Number of warmup batches to run before starting the benchmark timer (0 disables warmup; first batch includes JIT compilation).")
	flagShow = flag.Int("show", 0,
		"Optional: print predicted class ID/label alongside ImageNet-21K ground-truth class for the first N images.")
	flagForceFloat32 = flag.Bool("force_f32", false,
		"Force Float32 weights and inputs even when the model stores Float16/BFloat16 weights.")
	flagApproxGelu = flag.Bool("approx_gelu", false,
		"Use tanh-approximate GELU instead of exact erf GELU (ViT/DeiT).")
	flagMMap = flag.Bool("mmap", false,
		"Use memory-mapped file I/O when loading SafeTensors weights (disabling avoids counting file size toward MaxRSS).")
	flagDynamic = flag.Bool("dynamic", true,
		"Use dynamic batch axis if supported by the backend.")
	flagTestBackend = flag.String("test_backend", "",
		"Optional secondary backend config (e.g. \"go\" or \"xla:cpu\") to verify ArgMax and logit parity on the first batch.")
	flagSaveONNX = flag.String("save_onnx", "",
		"Optional file path to export the compiled GoMLX graph as an .onnx model (requires -tags=onnx and GOMLX_BACKEND=onnx).")
)

type loadedClassifier struct {
	kind      string // "safetensors" or "onnx"
	dtype     string // canonical dtype version selected (e.g. "f32", "f16", "q4", ...)
	detail    string
	inputSpec classify.InputSpec
	forward   func(scope *model.Scope, images *graph.Node) *graph.Node
	loadStore func(backend compute.Backend, store *model.Store) error
	labelFn   func(classID int) string
}

func loadClassifierFromVariant(repo *hub.Repo, v modelVariant) (*loadedClassifier, error) {
	switch v.kind {
	case "safetensors":
		stModel := v.stModel
		if stModel == nil {
			var err error
			stModel, err = classify.LoadModel(repo)
			if err != nil {
				return nil, err
			}
		}
		stModel.WithMMap(*flagMMap).WithForceFloat32(*flagForceFloat32).WithApproximateGelu(*flagApproxGelu)
		return &loadedClassifier{
			kind:      "safetensors",
			dtype:     v.dtype,
			detail:    stModel.Config.ModelType,
			inputSpec: stModel.InputSpec(),
			forward:   stModel.Forward,
			loadStore: stModel.LoadStore,
			labelFn:   stModel.Label,
		}, nil
	case "onnx":
		oc, err := loadONNXClassifier(repo, v.file, *flagForceFloat32)
		if err != nil {
			return nil, err
		}
		return &loadedClassifier{
			kind:      "onnx",
			dtype:     v.dtype,
			detail:    v.file,
			inputSpec: oc.inputSpec,
			forward:   oc.Forward,
			loadStore: func(_ compute.Backend, store *model.Store) error {
				return oc.onnxModel.VariablesToScope(store.RootScope())
			},
			labelFn: oc.Label,
		}, nil
	default:
		return nil, fmt.Errorf("unsupported model variant kind %q", v.kind)
	}
}

func buildArgMaxExec(backend compute.Backend, store *model.Store, clf *loadedClassifier, dynamicBatch bool) (*model.Exec, error) {
	exec, err := model.NewExec(backend, store, func(scope *model.Scope, images *graph.Node) *graph.Node {
		g := images.Graph()
		scope.SetTraining(g, false)
		logits := clf.forward(scope, images)
		return graph.ArgMax(logits, -1, dtypes.Int32)
	})
	if err != nil {
		return nil, err
	}
	if dynamicBatch && backend.Capabilities().HasDynamicShapes() {
		exec.WithDynamicAxes([]string{"batch", "", "", ""})
	}
	return exec, nil
}

func buildLogitsExec(backend compute.Backend, store *model.Store, clf *loadedClassifier) (*model.Exec, error) {
	return model.NewExec(backend, store, func(scope *model.Scope, images *graph.Node) *graph.Node {
		g := images.Graph()
		scope.SetTraining(g, false)
		logits := clf.forward(scope, images)
		if logits.DType() != dtypes.Float32 {
			logits = graph.ConvertDType(logits, dtypes.Float32)
		}
		return logits
	})
}

func mustRunTimed[T any](label string, fn func() (T, error)) T {
	start := time.Now()
	val, err := fn()
	if err != nil {
		klog.Fatalf("%s failed: %+v", label, err)
	}
	fmt.Printf("- %s: %s\n", label, time.Since(start).Round(time.Millisecond))
	return val
}

func getMaxRSSBytes() uint64 {
	var rusage syscall.Rusage
	if err := syscall.Getrusage(syscall.RUSAGE_SELF, &rusage); err != nil {
		return 0
	}
	// On Linux ru_maxrss is in KiB; on macOS it is in bytes.
	if runtime.GOOS == "darwin" {
		return uint64(rusage.Maxrss)
	}
	return uint64(rusage.Maxrss) * 1024
}

func main() {
	store := model.NewStore()
	settings := commandline.CreateSettingsFlag(store, "")
	profFlags := commandline.CreateProfileFlags()
	klog.InitFlags(nil)
	flag.Parse()

	if *flagBatchSize <= 0 {
		klog.Fatalf("-batch must be > 0, got %d", *flagBatchSize)
	}
	if *flagLimit <= 0 {
		klog.Fatalf("-limit must be > 0 (full ImageNet-21K is 3.88 TB), got %d", *flagLimit)
	}
	if *flagRepeat <= 0 {
		klog.Fatalf("-repeat must be >= 1, got %d", *flagRepeat)
	}

	interpMode, err := classify.ParseInterpMode(*flagInterp)
	if err != nil {
		klog.Fatalf("%v", err)
	}

	paramsSet, err := commandline.ParseSettings(store, *settings)
	if err != nil {
		klog.Fatalf("Failed to parse -set settings: %+v", err)
	}
	if err := profFlags.Setup(); err != nil {
		klog.Fatalf("Failed to configure profiling flags: %+v", err)
	}

	fmt.Printf("ImageNet-21K Image Classification Benchmark\n")
	fmt.Printf("- Model: %q, limit=%d, batch=%d, repeat=%d, workers=%d, buffer=%d, preload=%t, interp=%s\n",
		*flagModel, *flagLimit, *flagBatchSize, *flagRepeat, *flagWorkers, *flagBuffer, *flagPreload, interpMode)
	if len(paramsSet) > 0 {
		fmt.Printf("- Modified settings:\n%s\n", commandline.SprintModifiedSettings(store, paramsSet))
	}

	repo := hub.New(*flagModel)
	requestedDType, err := resolveRequestedDType(*flagDType, repo.Variant(), *flagONNXFile)
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		os.Exit(1)
	}
	if err := repo.DownloadInfo(false); err != nil {
		klog.Fatalf("Failed to load repo info for %q: %+v", *flagModel, err)
	}

	var selectedVariant modelVariant
	if *flagONNXFile != "" {
		tag, explicit := parseONNXFileDType(*flagONNXFile)
		if !explicit {
			tag = "f32"
		} else if tag == "quantized" {
			tag = "q8"
		}
		selectedVariant = modelVariant{
			dtype:  tag,
			kind:   "onnx",
			detail: *flagONNXFile,
			file:   *flagONNXFile,
		}
	} else {
		variants, err := discoverModelVariants(repo)
		if err != nil {
			fmt.Fprintf(os.Stderr, "Error: %v\n", err)
			os.Exit(1)
		}
		selectedVariant, err = selectModelVariant(repo.ID, variants, requestedDType)
		if err != nil {
			fmt.Fprintf(os.Stderr, "Error: %v\n", err)
			os.Exit(1)
		}
	}

	clf := mustRunTimed("Loading model configuration", func() (*loadedClassifier, error) {
		return loadClassifierFromVariant(repo, selectedVariant)
	})

	// Apply CLI preprocessing overrides.
	if clf.inputSpec.Preprocessor == nil {
		clf.inputSpec.Preprocessor = classify.DefaultPreprocessorConfig()
	}
	clf.inputSpec.Preprocessor.Interp = interpMode
	if *flagSize > 0 {
		clf.inputSpec.Height = *flagSize
		clf.inputSpec.Width = *flagSize
	}

	backend := mustRunTimed("Initializing backend", func() (compute.Backend, error) {
		return compute.New()
	})
	defer backend.Finalize()

	fmt.Printf("- Backend: %s\n", backend.Description())
	fmt.Printf("- Format: %s (%s, dtype=%s)\n", clf.kind, clf.detail, clf.dtype)

	mustRunTimed("Loading model weights", func() (any, error) {
		return nil, clf.loadStore(backend, store)
	})
	fmt.Printf("- Input spec: %s\n", clf.inputSpec)

	classifyExec, err := buildArgMaxExec(backend, store, clf, *flagDynamic)
	if err != nil {
		klog.Fatalf("Failed creating classification executor: %+v", err)
	}
	defer classifyExec.Finalize()

	if *flagSaveONNX != "" {
		exportShape := clf.inputSpec.BatchShape(*flagBatchSize)
		if *flagDynamic && backend.Capabilities().HasDynamicShapes() {
			dims := slices.Clone(exportShape.Dimensions)
			dims[0] = shapes.DynamicDim
			exportShape = shapes.MakeDynamic(exportShape.DType, dims, []string{"batch", "", "", ""})
		}
		mustRunTimed(fmt.Sprintf("Saving ONNX model to %q", *flagSaveONNX), func() (any, error) {
			return nil, modelonnx.SaveToFile(backend, classifyExec, *flagSaveONNX,
				[]shapes.Shape{exportShape}, []string{"images"}, []string{"class_ids"})
		})
	}
	// Donate weights to the inference executor so backends that prefer constant weights
	// (such as "onnx", enabling ORT weight pre-packing and NCHWc/activation fusions) or
	// shared backend constants (such as "go") embed weights directly without extra copies.
	classifyExec.DonateStore()

	// Determine expected number of batches so -buffer >= totalBatches or -buffer < 0 triggers preload.
	totalBatches := *flagLimit / *flagBatchSize
	if !*flagDropIncomplete && *flagLimit%*flagBatchSize != 0 {
		totalBatches++
	}
	if totalBatches == 0 {
		klog.Fatalf("-limit (%d) is smaller than -batch (%d) with -drop_incomplete=true", *flagLimit, *flagBatchSize)
	}

	// Build preprocessing / disk-cache / buffered dataset pipeline.
	var batchedDS train.Dataset
	if *flagCacheDir != "" {
		cachePath := diskCacheFilePath(*flagCacheDir, *flagLimit, clf.inputSpec)
		rawDS := newImageNet21KRawDataset(*flagLimit)
		singlePreprocDS := newParallelPreprocessedDataset(rawDS, clf.inputSpec, *flagWorkers)
		created, numCached, cacheErr := ensureDiskCache(cachePath, singlePreprocDS, clf.inputSpec, *flagRebuildCache)
		if cacheErr != nil {
			klog.Fatalf("Failed preparing disk cache: %+v", cacheErr)
		}
		if !created {
			fmt.Printf("- Reusing disk cache %q (%d images)\n", cachePath, numCached)
		}
		batchedDS = newDiskBatchDataset(cachePath, clf.inputSpec, *flagBatchSize, *flagDropIncomplete)
	} else {
		rawDS := newImageNet21KRawDataset(*flagLimit)
		singlePreprocDS := newParallelPreprocessedDataset(rawDS, clf.inputSpec, *flagWorkers)
		batchedDS = newHostBatchDataset(singlePreprocDS, clf.inputSpec, *flagBatchSize, *flagDropIncomplete)
	}

	shouldPreload := *flagPreload || *flagBuffer < 0 || *flagBuffer >= totalBatches
	var preloaded *preloadedDataset
	var preloadElapsed time.Duration
	var benchDS train.Dataset

	if shouldPreload {
		start := time.Now()
		var nImgs int
		var nBytes int64
		preloaded, nImgs, nBytes, err = preloadBatches(batchedDS, backend)
		if err != nil {
			klog.Fatalf("Failed preloading preprocessed batches: %+v", err)
		}
		defer preloaded.FinalizeAll()
		preloadElapsed = time.Since(start)
		storageNote := ""
		if backend.HasSharedBuffers() {
			storageNote = ", shared buffers"
		}
		fmt.Printf("- Preloaded %d images (%d batches, %s%s) in %s (%.1f img/s)\n",
			nImgs, len(preloaded.batches), humanize.Bytes(nBytes), storageNote,
			preloadElapsed.Round(time.Millisecond), float64(nImgs)/preloadElapsed.Seconds())
		benchDS = preloaded
	} else {
		bufSize := max(*flagBuffer, 1)
		fmt.Printf("- Streaming mode: parallel workers=%d, prefetch buffer=%d batches\n", *flagWorkers, bufSize)
		benchDS = dataset.Buffer(batchedDS, bufSize)
	}

	// Optional warmup (compiles the execution graph and warms thread pools/caches before starting the timer).
	var compileElapsed, warmupElapsed time.Duration
	var paritySample *tensors.Tensor
	if *flagWarmup < 0 {
		klog.Fatalf("-warmup must be >= 0, got %d", *flagWarmup)
	}
	if *flagWarmup > 0 {
		var synthWarmup *tensors.Tensor
		if preloaded == nil || len(preloaded.batches) == 0 {
			synthWarmup = tensors.FromShape(clf.inputSpec.BatchShape(*flagBatchSize))
			defer synthWarmup.MustFinalizeAll()
		}
		warmupStart := time.Now()
		for i := range *flagWarmup {
			warmupTensor := synthWarmup
			if preloaded != nil && len(preloaded.batches) > 0 {
				warmupTensor = preloaded.batches[i%len(preloaded.batches)].tensor
			}
			iterStart := time.Now()
			pred := classifyExec.MustExec1(warmupTensor)
			_ = tensors.MustCopyFlatData[int32](pred) // Synchronize device->host.
			pred.MustFinalizeAll()
			if preloaded != nil {
				_ = warmupTensor.InvalidateOnDevice()
			}
			if i == 0 {
				compileElapsed = time.Since(iterStart)
			}
		}
		warmupElapsed = time.Since(warmupStart)
		if *flagWarmup == 1 {
			fmt.Printf("- Warmup / JIT compile (batch=%d): %s\n", *flagBatchSize, compileElapsed.Round(time.Millisecond))
		} else {
			fmt.Printf("- Warmup (%d batches, batch=%d): %s (first/JIT: %s)\n",
				*flagWarmup, *flagBatchSize, warmupElapsed.Round(time.Millisecond), compileElapsed.Round(time.Millisecond))
		}
	}

	// Optional secondary backend parity check on the first real batch.
	if *flagTestBackend != "" && preloaded != nil && len(preloaded.batches) > 0 {
		paritySample = preloaded.batches[0].tensor
	}

	// Timed benchmark loop.
	var batchLatencies []time.Duration
	totalImages := 0
	shown := 0

	benchStart := time.Now()
	for pass := range *flagRepeat {
		for batch, iterErr := range benchDS.Iter() {
			if iterErr != nil {
				klog.Fatalf("Dataset error on pass %d: %+v", pass, iterErr)
			}
			inTensor := batch.Inputs[0]
			metas, _ := batch.Spec.([]SampleMeta)

			if *flagTestBackend != "" && paritySample == nil {
				// Clone first real batch if streaming so we can run parity check after the timed loop.
				var cloneErr error
				paritySample, cloneErr = inTensor.Clone()
				if cloneErr != nil {
					klog.Fatalf("Failed cloning sample batch for parity check: %+v", cloneErr)
				}
			}

			batchSize := inTensor.Shape().Dimensions[0]
			t0 := time.Now()
			predTensor := classifyExec.MustExec1(inTensor)
			// Transfer ArgMax class IDs ([B] int32) to host to ensure full computation completion.
			preds := tensors.MustCopyFlatData[int32](predTensor)
			batchDur := time.Since(t0)

			predTensor.MustFinalizeAll()
			if preloaded == nil {
				inTensor.MustFinalizeAll()
			} else {
				// Release the cached device buffer so large preloaded datasets do not accumulate
				// in accelerator VRAM and repeated passes always include H2D transfer.
				_ = inTensor.InvalidateOnDevice()
			}

			batchLatencies = append(batchLatencies, batchDur)
			totalImages += batchSize

			if *flagShow > 0 && shown < *flagShow && len(preds) == batchSize {
				for i, clsID := range preds {
					if shown >= *flagShow {
						break
					}
					label := clf.labelFn(int(clsID))
					if label == "" {
						label = "<no id2label>"
					}
					meta := SampleMeta{}
					if i < len(metas) {
						meta = metas[i]
					}
					fmt.Printf("  Sample #%02d (%s): predicted=[%d] %q | dataset_class=%q\n",
						shown+1, meta.ID, clsID, label, meta.Class)
					shown++
				}
			}
		}
	}
	benchElapsed := time.Since(benchStart)

	if paritySample != nil && *flagTestBackend != "" {
		if preloaded == nil {
			defer paritySample.MustFinalizeAll()
		}
		runParityCheck(backend, clf, *settings, *flagTestBackend, paritySample)
	}

	// Compute summary statistics.
	var sumExec time.Duration
	for _, d := range batchLatencies {
		sumExec += d
	}
	sortedLat := make([]time.Duration, len(batchLatencies))
	copy(sortedLat, batchLatencies)
	slices.Sort(sortedLat)
	p50 := percentileDuration(sortedLat, 0.50)
	p95 := percentileDuration(sortedLat, 0.95)
	meanBatch := time.Duration(0)
	if len(batchLatencies) > 0 {
		meanBatch = sumExec / time.Duration(len(batchLatencies))
	}

	wallImgPerSec := float64(totalImages) / benchElapsed.Seconds()
	execImgPerSec := float64(totalImages) / sumExec.Seconds()
	msPerImg := float64(benchElapsed.Microseconds()) / 1000.0 / float64(totalImages)
	maxRSS := getMaxRSSBytes()

	fmt.Printf("\n=== Summary ===\n")
	fmt.Printf("- Images classified : %d (%d batches, batch=%d, passes=%d)\n",
		totalImages, len(batchLatencies), *flagBatchSize, *flagRepeat)
	if warmupElapsed > 0 {
		if *flagWarmup == 1 {
			fmt.Printf("- Warmup / compile  : %s\n", compileElapsed.Round(time.Millisecond))
		} else {
			fmt.Printf("- Warmup / compile  : %s (%d batches, first/JIT: %s)\n",
				warmupElapsed.Round(time.Millisecond), *flagWarmup, compileElapsed.Round(time.Millisecond))
		}
	}
	if preloadElapsed > 0 {
		fmt.Printf("- Preload time      : %s\n", preloadElapsed.Round(time.Millisecond))
	}
	fmt.Printf("- Wall time         : %s (%.1f img/s, %.2f ms/img)\n",
		benchElapsed.Round(time.Millisecond), wallImgPerSec, msPerImg)
	fmt.Printf("- Inference-only    : %s (%.1f img/s, mean=%s/batch, p50=%s, p95=%s)\n",
		sumExec.Round(time.Millisecond), execImgPerSec,
		meanBatch.Round(time.Microsecond), p50.Round(time.Microsecond), p95.Round(time.Microsecond))
	if maxRSS > 0 {
		fmt.Printf("- Peak MaxRSS       : %s\n", humanize.Bytes(maxRSS))
	}

	if os.Getenv("GOMLX_PROFILE_EXIT") != "" {
		return
	}
}

func percentileDuration(sorted []time.Duration, p float64) time.Duration {
	if len(sorted) == 0 {
		return 0
	}
	idx := int(math.Ceil(p*float64(len(sorted)))) - 1
	idx = max(0, min(idx, len(sorted)-1))
	return sorted[idx]
}

func runParityCheck(primaryBackend compute.Backend, clf *loadedClassifier, settingsStr, testBackendCfg string, sample *tensors.Tensor) {
	fmt.Printf("\n- Parity check vs secondary backend %q (batch=%d):\n", testBackendCfg, sample.Shape().Dimensions[0])
	secBackend, err := compute.NewWithConfig(testBackendCfg)
	if err != nil {
		klog.Fatalf("Failed initializing test backend %q: %+v", testBackendCfg, err)
	}
	defer secBackend.Finalize()

	primaryStore := model.NewStore()
	if _, err := commandline.ParseSettings(primaryStore, settingsStr); err != nil {
		klog.Fatalf("Failed parsing -set settings for primary parity store: %+v", err)
	}
	if err := clf.loadStore(primaryBackend, primaryStore); err != nil {
		klog.Fatalf("Failed loading weights on primary backend for parity check: %+v", err)
	}

	secStore := model.NewStore()
	if _, err := commandline.ParseSettings(secStore, settingsStr); err != nil {
		klog.Fatalf("Failed parsing -set settings for test store: %+v", err)
	}
	if err := clf.loadStore(secBackend, secStore); err != nil {
		klog.Fatalf("Failed loading weights on test backend %q: %+v", testBackendCfg, err)
	}

	primaryLogitsExec, err := buildLogitsExec(primaryBackend, primaryStore, clf)
	if err != nil {
		klog.Fatalf("Failed creating primary logits exec: %+v", err)
	}
	primaryLogitsExec.DonateStore()
	defer primaryLogitsExec.Finalize()

	secLogitsExec, err := buildLogitsExec(secBackend, secStore, clf)
	if err != nil {
		klog.Fatalf("Failed creating secondary logits exec: %+v", err)
	}
	secLogitsExec.DonateStore()
	defer secLogitsExec.Finalize()

	pOut := primaryLogitsExec.MustExec1(sample)
	defer pOut.MustFinalizeAll()
	secSample, err := sample.LocalClone()
	if err != nil {
		klog.Fatalf("Failed cloning sample tensor for secondary backend: %+v", err)
	}
	defer secSample.MustFinalizeAll()
	sOut := secLogitsExec.MustExec1(secSample)
	defer sOut.MustFinalizeAll()

	pData := tensors.MustCopyFlatData[float32](pOut)
	sData := tensors.MustCopyFlatData[float32](sOut)
	batchSize := pOut.Shape().Dimensions[0]
	perBatch := len(pData) / batchSize

	var maxDiff float64
	argMaxMatches := 0
	for b := range batchSize {
		pBest, sBest := 0, 0
		pMax, sMax := float32(math.Inf(-1)), float32(math.Inf(-1))
		base := b * perBatch
		for c := range perBatch {
			pv, sv := pData[base+c], sData[base+c]
			if d := math.Abs(float64(pv - sv)); d > maxDiff {
				maxDiff = d
			}
			if pv > pMax {
				pMax, pBest = pv, c
			}
			if sv > sMax {
				sMax, sBest = sv, c
			}
		}
		if pBest == sBest {
			argMaxMatches++
		}
	}
	fmt.Printf("  ArgMax matches: %d/%d, max |logit diff| = %.6g\n", argMaxMatches, batchSize, maxDiff)
}
