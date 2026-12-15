// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package classify

import (
	"fmt"
	"strings"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/dtypes/float16"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/go-huggingface/hub"
	"github.com/gomlx/go-huggingface/models/safetensors"
	"github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/core/tensors"
	timages "github.com/gomlx/gomlx/core/tensors/images"
	"github.com/gomlx/gomlx/ml/layers/activation"
	"github.com/gomlx/gomlx/ml/model"
	"github.com/gomlx/gomlx/support/exceptions"
)

// Model represents a HuggingFace SafeTensors image classification model (ViT or ResNet)
// ready to load weights into a GoMLX model.Store and build inference graphs.
type Model struct {
	Repo         *hub.Repo
	Config       *Config
	Preprocessor *PreprocessorConfig

	useMMapSet   bool
	useMMap      bool
	forceFloat32 bool
	approxGelu   bool
	weightDType  dtypes.DType
}

// LoadModel loads config.json and preprocessor_config.json from repo and returns a Model.
func LoadModel(repo *hub.Repo) (*Model, error) {
	if repo == nil {
		return nil, fmt.Errorf("classify.LoadModel: repo cannot be nil")
	}
	cfg, err := LoadConfig(repo)
	if err != nil {
		return nil, err
	}
	preproc, err := LoadPreprocessorConfig(repo)
	if err != nil {
		return nil, err
	}
	return &Model{
		Repo:         repo,
		Config:       cfg,
		Preprocessor: preproc,
		useMMapSet:   true,
		useMMap:      safetensors.DefaultUseMMap(),
		weightDType:  cfg.PreferredDType(),
	}, nil
}

// NewModelFromConfig constructs a Model directly from a Config and optional PreprocessorConfig
// (useful for unit tests without downloading from HuggingFace).
func NewModelFromConfig(cfg *Config, preproc *PreprocessorConfig) (*Model, error) {
	if cfg == nil {
		return nil, fmt.Errorf("classify.NewModelFromConfig: config cannot be nil")
	}
	cfg.applyDefaults()
	if err := cfg.validate(); err != nil {
		return nil, err
	}
	if preproc == nil {
		preproc = DefaultPreprocessorConfig()
	} else {
		preproc.applyDefaults()
	}
	return &Model{
		Config:       cfg,
		Preprocessor: preproc,
		weightDType:  cfg.PreferredDType(),
	}, nil
}

// WithMMap configures whether to use memory-mapped file I/O when reading SafeTensors weights.
func (m *Model) WithMMap(useMMap bool) *Model {
	if !safetensors.DefaultUseMMap() {
		useMMap = false
	}
	m.useMMapSet = true
	m.useMMap = useMMap
	return m
}

// UseMMap reports whether memory-mapped file I/O is enabled.
func (m *Model) UseMMap() bool {
	if m.useMMapSet {
		return m.useMMap
	}
	return safetensors.DefaultUseMMap()
}

// WithForceFloat32 forces weights and computation to Float32 even if the checkpoint stores
// Float16/BFloat16 weights.
func (m *Model) WithForceFloat32(force bool) *Model {
	m.forceFloat32 = force
	if force {
		m.weightDType = dtypes.Float32
	}
	return m
}

// WithApproximateGelu configures whether GELU activations use the tanh approximation.
func (m *Model) WithApproximateGelu(approx bool) *Model {
	m.approxGelu = approx
	return m
}

// DType returns the computation/input dtype used by this model.
func (m *Model) DType() dtypes.DType {
	if m.forceFloat32 || m.weightDType == dtypes.InvalidDType {
		return dtypes.Float32
	}
	return m.weightDType
}

// InputSpec returns the exact input image shape, layout (ChannelsLast), dtype, and
// preprocessor configuration expected by Forward.
func (m *Model) InputSpec() InputSpec {
	h, w := m.Preprocessor.TargetSize(m.Config.ImageSize, m.Config.ImageSize)
	if strings.ToLower(m.Config.ModelType) == "vit" || strings.ToLower(m.Config.ModelType) == "deit" {
		// ViT fixed positional embeddings require config.ImageSize x config.ImageSize.
		h, w = m.Config.ImageSize, m.Config.ImageSize
	}
	return InputSpec{
		Height:       h,
		Width:        w,
		Channels:     m.Config.NumChannels,
		ChannelsAxis: timages.ChannelsLast,
		DType:        m.DType(),
		Preprocessor: m.Preprocessor,
	}
}

// Label returns the human-readable label for classID (or "" if not in config.json).
func (m *Model) Label(classID int) string {
	return m.Config.Label(classID)
}

// LoadStore loads SafeTensors weights from m.Repo into store using backend.
func (m *Model) LoadStore(backend compute.Backend, store *model.Store) error {
	if m.Repo == nil {
		return fmt.Errorf("classify.LoadStore: model has no repository")
	}
	switch strings.ToLower(m.Config.ModelType) {
	case "vit", "deit":
		return m.loadViTWeights(backend, store)
	case "resnet":
		return m.loadResNetWeights(backend, store)
	default:
		return fmt.Errorf("classify.LoadStore: unsupported model_type %q", m.Config.ModelType)
	}
}

// Forward builds the classification forward graph.
// Input images must have shape [batch, height, width, channels] (ChannelsLast).
// Returns logits of shape [batch, num_labels].
func (m *Model) Forward(scope *model.Scope, images *graph.Node) *graph.Node {
	if images.Rank() != 4 {
		exceptions.Panicf("classify.Forward: expected rank-4 image batch [B, H, W, C], got shape %s", images.Shape())
	}
	if images.DType() != m.DType() {
		images = graph.ConvertDType(images, m.DType())
	}
	switch strings.ToLower(m.Config.ModelType) {
	case "vit", "deit":
		return m.forwardViT(scope, images)
	case "resnet":
		return m.forwardResNet(scope, images)
	default:
		exceptions.Panicf("classify.Forward: unsupported model_type %q", m.Config.ModelType)
		return nil
	}
}

func (m *Model) resolveActivation(name string) activation.Type {
	switch strings.ToLower(name) {
	case "gelu":
		if m.approxGelu {
			return activation.TypeGeluApprox
		}
		return activation.TypeGelu
	case "gelu_new", "gelu_fast", "gelu_pytorch_tanh", "quick_gelu":
		return activation.TypeGeluApprox
	case "relu":
		return activation.TypeRelu
	case "silu", "swish":
		return activation.TypeSilu
	case "", "none":
		return activation.TypeNone
	default:
		return activation.FromName(name)
	}
}

// setStoreVariable inserts tensor into store at the slash-separated path derived from a
// dotted PyTorch parameter name (e.g. "vit.encoder.layer.0.layernorm_before.weight").
func setStoreVariable(store *model.Store, dottedName string, t *tensors.Tensor) error {
	idx := strings.LastIndex(dottedName, ".")
	if idx < 0 {
		return fmt.Errorf("unexpected parameter name %q", dottedName)
	}
	scopePath := strings.ReplaceAll(dottedName[:idx], ".", model.ScopeSeparator)
	varName := dottedName[idx+1:]
	scope := store.Scope(scopePath)
	v := scope.GetVariable(varName)
	if v == nil {
		v = scope.VariableWithValue(varName, t)
	} else {
		if err := v.SetValue(t); err != nil {
			return fmt.Errorf("failed setting variable %s/%s: %w", scopePath, varName, err)
		}
	}
	v.SetTrainable(false)
	return nil
}

// getVar retrieves a named weight variable from scope (panicking with a clear message if missing).
func getVar(scope *model.Scope, g *graph.Graph, name string) *graph.Node {
	v := scope.GetVariable(name)
	if v == nil {
		exceptions.Panicf("classify: missing weight variable %s/%s", scope.Scope(), name)
	}
	return v.ValueGraph(g)
}

// getOptionalVar retrieves a named weight variable from scope, returning nil if not present.
func getOptionalVar(scope *model.Scope, g *graph.Graph, name string) *graph.Node {
	v := scope.GetVariable(name)
	if v == nil {
		return nil
	}
	return v.ValueGraph(g)
}

// convertTensorToFloat32 converts a Float16/BFloat16 tensor to Float32 on host.
func convertTensorToFloat32(t *tensors.Tensor) (*tensors.Tensor, error) {
	if t.DType() == dtypes.Float32 {
		return t, nil
	}
	outShape := t.Shape().Clone()
	outShape.DType = dtypes.Float32
	out := tensors.FromShape(outShape)
	switch t.DType() {
	case dtypes.Float16:
		tensors.ConstFlatData[float16.Float16](t, func(src []float16.Float16) {
			tensors.MutableFlatData[float32](out, func(dst []float32) {
				for i, v := range src {
					dst[i] = v.Float32()
				}
			})
		})
	case dtypes.BFloat16:
		tensors.ConstFlatData[bfloat16.BFloat16](t, func(src []bfloat16.BFloat16) {
			tensors.MutableFlatData[float32](out, func(dst []float32) {
				for i, v := range src {
					dst[i] = v.Float32()
				}
			})
		})
	default:
		out.MustFinalizeAll()
		return nil, fmt.Errorf("unsupported dtype conversion from %s to Float32", t.DType())
	}
	return out, nil
}

// transposeConv2DWeightOIHWToHWIO transposes a PyTorch Conv2d weight [outC, inC, kH, kW]
// into GoMLX ChannelsLast kernel layout [kH, kW, inC, outC].
func transposeConv2DWeightOIHWToHWIO(t *tensors.Tensor) (*tensors.Tensor, error) {
	dims := t.Shape().Dimensions
	if len(dims) != 4 {
		return nil, fmt.Errorf("expected 4D conv weight, got shape %s", t.Shape())
	}
	outC, inC, kH, kW := dims[0], dims[1], dims[2], dims[3]
	dstShape := shapes.Make(t.DType(), kH, kW, inC, outC)
	dst := tensors.FromShape(dstShape)

	transpose := func(copyFn func(dstIdx, srcIdx int)) {
		for oc := range outC {
			for ic := range inC {
				for h := range kH {
					for w := range kW {
						srcIdx := ((oc*inC+ic)*kH+h)*kW + w
						dstIdx := ((h*kW+w)*inC+ic)*outC + oc
						copyFn(dstIdx, srcIdx)
					}
				}
			}
		}
	}

	switch t.DType() {
	case dtypes.Float32:
		tensors.ConstFlatData[float32](t, func(s []float32) {
			tensors.MutableFlatData[float32](dst, func(d []float32) {
				transpose(func(di, si int) { d[di] = s[si] })
			})
		})
	case dtypes.Float16:
		tensors.ConstFlatData[float16.Float16](t, func(s []float16.Float16) {
			tensors.MutableFlatData[float16.Float16](dst, func(d []float16.Float16) {
				transpose(func(di, si int) { d[di] = s[si] })
			})
		})
	case dtypes.BFloat16:
		tensors.ConstFlatData[bfloat16.BFloat16](t, func(s []bfloat16.BFloat16) {
			tensors.MutableFlatData[bfloat16.BFloat16](dst, func(d []bfloat16.BFloat16) {
				transpose(func(di, si int) { d[di] = s[si] })
			})
		})
	default:
		dst.MustFinalizeAll()
		return nil, fmt.Errorf("unsupported conv weight dtype %s", t.DType())
	}
	return dst, nil
}
