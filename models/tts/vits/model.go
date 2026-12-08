// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package vits

import (
	"fmt"
	"math"
	"strings"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/go-huggingface/hub"
	"github.com/gomlx/go-huggingface/models/safetensors"
	"github.com/gomlx/go-huggingface/tokenizers"
	"github.com/gomlx/gomlx/core/tensors"
	"github.com/gomlx/gomlx/ml/model"
)

// Model holds a loaded VITS configuration and reference to its Hugging Face repository.
type Model struct {
	Repo   *hub.Repo
	Config *Config

	useMMapSet bool
	useMMap    bool
	tokenizer  tokenizers.Tokenizer
}

// LoadModel loads config.json from repo and returns a VITS Model ready for weight loading.
func LoadModel(repo *hub.Repo) (*Model, error) {
	if repo == nil {
		return nil, fmt.Errorf("vits.LoadModel: repo cannot be nil")
	}
	cfg, err := LoadConfig(repo)
	if err != nil {
		return nil, err
	}
	return &Model{
		Repo:       repo,
		Config:     cfg,
		useMMapSet: true,
		useMMap:    safetensors.DefaultUseMMap(),
	}, nil
}

// NewModelFromConfig constructs a Model directly from a Config (useful for unit tests
// without a Hugging Face repository).
func NewModelFromConfig(cfg *Config) (*Model, error) {
	if cfg == nil {
		return nil, fmt.Errorf("vits.NewModelFromConfig: config cannot be nil")
	}
	cfg.applyDefaults()
	if err := cfg.validate(); err != nil {
		return nil, err
	}
	return &Model{Config: cfg}, nil
}

// WithMMap configures whether to use memory-mapped file I/O when reading safetensors weights.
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

// GetTokenizer lazily loads and caches the repository's tokenizer.
func (m *Model) GetTokenizer() (tokenizers.Tokenizer, error) {
	if m.tokenizer != nil {
		return m.tokenizer, nil
	}
	if m.Repo == nil {
		return nil, fmt.Errorf("vits: cannot load tokenizer without a repository")
	}
	tok, err := tokenizers.New(m.Repo)
	if err != nil {
		return nil, fmt.Errorf("vits: failed to load tokenizer: %w", err)
	}
	m.tokenizer = tok
	return tok, nil
}

// WithTokenizer overrides the tokenizer used by this model (for instance, to attach a
// custom Romanizer or Phonemizer to a *tokenizers/vits.Tokenizer).
func (m *Model) WithTokenizer(tok tokenizers.Tokenizer) *Model {
	m.tokenizer = tok
	return m
}

// isTrainingOnlyTensor reports whether a PyTorch checkpoint tensor is only used during
// VITS training and can be skipped for inference.
func isTrainingOnlyTensor(name string) bool {
	return strings.HasPrefix(name, "posterior_encoder.") ||
		strings.HasPrefix(name, "duration_predictor.post_")
}

// isConvTransposeWeight reports whether the given normalized tensor name (ending in ".weight")
// belongs to a PyTorch nn.ConvTranspose1d layer (HiFi-GAN upsampler).
func isConvTransposeWeight(name string) bool {
	return strings.HasPrefix(name, "decoder.upsampler.") && strings.HasSuffix(name, ".weight")
}

// isLinearWeight reports whether a 2D weight tensor belongs to an nn.Linear projection
// (as opposed to an embedding table).
func isLinearWeight(name string) bool {
	return strings.HasSuffix(name, ".q_proj.weight") ||
		strings.HasSuffix(name, ".k_proj.weight") ||
		strings.HasSuffix(name, ".v_proj.weight") ||
		strings.HasSuffix(name, ".out_proj.weight")
}

// LoadStore loads all inference weights from the repository's safetensors files into store.
//
// During loading, LoadStore performs three one-time transformations so inference graphs stay fast
// and clean across all GoMLX backends:
//  1. Skips training-only tensors (posterior_encoder.* and duration_predictor.post_*), saving ~22% RAM.
//  2. Folds PyTorch weight_norm pairs (weight_g/weight_v or parametrizations.weight.original0/original1)
//     into a single convolution weight tensor.
//  3. Converts PyTorch tensor layouts once to GoMLX ChannelsLast conventions:
//     - Conv1d weights [C_out, C_in, K] -> [K, C_in, C_out]
//     - ConvTranspose1d weights [C_in, C_out, K] -> spatially reversed [K_rev, C_in, C_out]
//     - Linear weights [C_out, C_in] -> [C_in, C_out]
//     - ElementwiseAffine translate/log_scale [C, 1] -> [C]
//     - Attention relative embeddings [1, 2W+1, D] -> [2W+1, D]
func (m *Model) LoadStore(backend compute.Backend, store *model.Store) error {
	if m.Repo == nil {
		return fmt.Errorf("vits.LoadStore: repo is nil")
	}
	stModel := safetensors.NewEmpty(m.Repo).WithMMap(m.UseMMap())
	if err := stModel.Load(); err != nil {
		return fmt.Errorf("vits.LoadStore: failed to load safetensors headers: %w", err)
	}

	// Collect weight_norm pairs (g, v) while streaming all other inference tensors directly.
	type wnPair struct {
		g, v *tensors.Tensor
	}
	wnPairs := make(map[string]*wnPair)

	// Load on CPU host (backend == nil) so weight-norm folding and kernel transposes happen
	// cheaply in Go memory before transferring final weights to the target backend.
	for twName, err := range stModel.IterTensors(nil) {
		if err != nil {
			return fmt.Errorf("vits.LoadStore: failed iterating safetensors: %w", err)
		}
		name := twName.Name
		t := twName.Tensor

		if isTrainingOnlyTensor(name) {
			t.FinalizeAll()
			continue
		}

		// Handle legacy weight_norm (weight_g / weight_v) and modern parametrizations.weight.original{0,1}.
		if base, kind, ok := splitWeightNormName(name); ok {
			pair := wnPairs[base]
			if pair == nil {
				pair = &wnPair{}
				wnPairs[base] = pair
			}
			if kind == "g" {
				pair.g = t
			} else {
				pair.v = t
			}
			continue
		}

		if err := storeProcessedTensor(store, name, t); err != nil {
			t.FinalizeAll()
			return err
		}
	}

	// Fold collected weight_norm pairs into standard ".weight" tensors.
	for base, pair := range wnPairs {
		if pair.g == nil || pair.v == nil {
			if pair.g != nil {
				pair.g.FinalizeAll()
			}
			if pair.v != nil {
				pair.v.FinalizeAll()
			}
			return fmt.Errorf("vits.LoadStore: incomplete weight_norm pair for %q", base)
		}
		folded, err := foldWeightNorm(pair.g, pair.v)
		pair.g.FinalizeAll()
		pair.v.FinalizeAll()
		if err != nil {
			return fmt.Errorf("vits.LoadStore: failed folding weight_norm for %q: %w", base, err)
		}
		if err := storeProcessedTensor(store, base+".weight", folded); err != nil {
			folded.FinalizeAll()
			return err
		}
	}

	return nil
}

func splitWeightNormName(name string) (base, kind string, ok bool) {
	switch {
	case strings.HasSuffix(name, ".weight_g"):
		return strings.TrimSuffix(name, ".weight_g"), "g", true
	case strings.HasSuffix(name, ".weight_v"):
		return strings.TrimSuffix(name, ".weight_v"), "v", true
	case strings.HasSuffix(name, ".parametrizations.weight.original0"):
		return strings.TrimSuffix(name, ".parametrizations.weight.original0"), "g", true
	case strings.HasSuffix(name, ".parametrizations.weight.original1"):
		return strings.TrimSuffix(name, ".parametrizations.weight.original1"), "v", true
	default:
		return "", "", false
	}
}

// foldWeightNorm computes w = g * v / ||v||_2 along all dimensions except dim 0 (PyTorch default).
func foldWeightNorm(gTensor, vTensor *tensors.Tensor) (*tensors.Tensor, error) {
	vShape := vTensor.Shape()
	if vShape.Rank() < 2 {
		return nil, fmt.Errorf("unexpected weight_v rank %d", vShape.Rank())
	}
	gData, err := tensorAsFloat32(gTensor)
	if err != nil {
		return nil, err
	}
	vData, err := tensorAsFloat32(vTensor)
	if err != nil {
		return nil, err
	}

	dim0 := vShape.Dimensions[0]
	if len(gData) != dim0 {
		return nil, fmt.Errorf("weight_g size %d != weight_v dim0 %d", len(gData), dim0)
	}
	inner := len(vData) / dim0
	out := make([]float32, len(vData))
	for o := range dim0 {
		row := vData[o*inner : (o+1)*inner]
		var sumSq float64
		for _, val := range row {
			fv := float64(val)
			sumSq += fv * fv
		}
		scale := 0.0
		if sumSq > 0 {
			scale = float64(gData[o]) / math.Sqrt(sumSq)
		}
		dst := out[o*inner : (o+1)*inner]
		for j, val := range row {
			dst[j] = float32(float64(val) * scale)
		}
	}
	return tensors.FromFlatDataAndDimensions(out, vShape.Dimensions...), nil
}

// storeProcessedTensor transforms a raw PyTorch tensor to GoMLX layout and stores it under
// its scope path (dots converted to "/").
func storeProcessedTensor(store *model.Store, ptName string, raw *tensors.Tensor) error {
	shape := raw.Shape()
	var processed *tensors.Tensor
	var err error

	switch {
	case isConvTransposeWeight(ptName) && shape.Rank() == 3:
		// PyTorch ConvTranspose1d: [C_in, C_out, K] -> GoMLX ChannelsLast reversed: [K_rev, C_in, C_out]
		processed, err = convertConvTranspose1dWeight(raw)
		raw.FinalizeAll()

	case strings.HasSuffix(ptName, ".weight") && shape.Rank() == 3:
		// PyTorch Conv1d: [C_out, C_in/G, K] -> GoMLX ChannelsLast: [K, C_in/G, C_out]
		processed, err = convertConv1dWeight(raw)
		raw.FinalizeAll()

	case isLinearWeight(ptName) && shape.Rank() == 2:
		// PyTorch Linear: [C_out, C_in] -> GoMLX Dense: [C_in, C_out]
		processed, err = transpose2D(raw)
		raw.FinalizeAll()

	case (strings.HasSuffix(ptName, ".translate") || strings.HasSuffix(ptName, ".log_scale")) &&
		shape.Rank() == 2 && shape.Dimensions[1] == 1:
		// ElementwiseAffine [C, 1] -> [C]
		data, convErr := tensorAsFloat32(raw)
		raw.FinalizeAll()
		if convErr != nil {
			return convErr
		}
		processed = tensors.FromFlatDataAndDimensions(data, shape.Dimensions[0])

	case (strings.HasSuffix(ptName, ".emb_rel_k") || strings.HasSuffix(ptName, ".emb_rel_v")) &&
		shape.Rank() == 3 && shape.Dimensions[0] == 1:
		// Attention relative embeddings [1, 2W+1, D] -> [2W+1, D]
		data, convErr := tensorAsFloat32(raw)
		raw.FinalizeAll()
		if convErr != nil {
			return convErr
		}
		processed = tensors.FromFlatDataAndDimensions(data, shape.Dimensions[1], shape.Dimensions[2])

	default:
		// Keep embeddings [V, D], LayerNorm weights/biases [C], conv biases [C], etc. in Float32.
		if shape.DType != dtypes.Float32 {
			data, convErr := tensorAsFloat32(raw)
			raw.FinalizeAll()
			if convErr != nil {
				return convErr
			}
			processed = tensors.FromFlatDataAndDimensions(data, shape.Dimensions...)
		} else {
			processed = raw
		}
	}

	if err != nil {
		return fmt.Errorf("vits.LoadStore: failed transforming tensor %q: %w", ptName, err)
	}

	scopePath, varName := splitStorePath(ptName)
	scope := store.Scope(scopePath)
	v := scope.GetVariable(varName)
	if v == nil {
		v = scope.VariableWithValue(varName, processed)
	} else {
		if err := v.SetValue(processed); err != nil {
			processed.FinalizeAll()
			return fmt.Errorf("vits.LoadStore: failed setting variable %q: %w", ptName, err)
		}
	}
	v.SetTrainable(false)
	return nil
}

// splitStorePath splits "a.b.c.weight" into scope "a/b/c" and varName "weight".
func splitStorePath(ptName string) (scopePath, varName string) {
	idx := strings.LastIndex(ptName, ".")
	if idx < 0 {
		return "", ptName
	}
	return strings.ReplaceAll(ptName[:idx], ".", "/"), ptName[idx+1:]
}

func tensorAsFloat32(t *tensors.Tensor) ([]float32, error) {
	switch t.DType() {
	case dtypes.Float32:
		var out []float32
		t.ConstFlatData(func(flat any) {
			src := flat.([]float32)
			out = make([]float32, len(src))
			copy(out, src)
		})
		return out, nil
	case dtypes.Float64:
		var out []float32
		t.ConstFlatData(func(flat any) {
			src := flat.([]float64)
			out = make([]float32, len(src))
			for i, v := range src {
				out[i] = float32(v)
			}
		})
		return out, nil
	default:
		return nil, fmt.Errorf("unsupported tensor dtype %s (expected Float32 or Float64)", t.DType())
	}
}

// transpose2D transposes [R, C] -> [C, R].
func transpose2D(t *tensors.Tensor) (*tensors.Tensor, error) {
	data, err := tensorAsFloat32(t)
	if err != nil {
		return nil, err
	}
	rows, cols := t.Shape().Dimensions[0], t.Shape().Dimensions[1]
	out := make([]float32, len(data))
	for r := range rows {
		for c := range cols {
			out[c*rows+r] = data[r*cols+c]
		}
	}
	return tensors.FromFlatDataAndDimensions(out, cols, rows), nil
}

// convertConv1dWeight transposes PyTorch Conv1d [C_out, C_in, K] -> GoMLX ChannelsLast [K, C_in, C_out].
func convertConv1dWeight(t *tensors.Tensor) (*tensors.Tensor, error) {
	data, err := tensorAsFloat32(t)
	if err != nil {
		return nil, err
	}
	cOut, cIn, kSize := t.Shape().Dimensions[0], t.Shape().Dimensions[1], t.Shape().Dimensions[2]
	out := make([]float32, len(data))
	for o := range cOut {
		for i := range cIn {
			srcBase := (o*cIn + i) * kSize
			for k := range kSize {
				out[(k*cIn+i)*cOut+o] = data[srcBase+k]
			}
		}
	}
	return tensors.FromFlatDataAndDimensions(out, kSize, cIn, cOut), nil
}

// convertConvTranspose1dWeight converts PyTorch ConvTranspose1d [C_in, C_out, K]
// to GoMLX ChannelsLast [K_rev, C_in, C_out] with spatial kernel reversed for ConvGeneral inputDilations.
func convertConvTranspose1dWeight(t *tensors.Tensor) (*tensors.Tensor, error) {
	data, err := tensorAsFloat32(t)
	if err != nil {
		return nil, err
	}
	cIn, cOut, kSize := t.Shape().Dimensions[0], t.Shape().Dimensions[1], t.Shape().Dimensions[2]
	out := make([]float32, len(data))
	for i := range cIn {
		for o := range cOut {
			srcBase := (i*cOut + o) * kSize
			for k := range kSize {
				kRev := kSize - 1 - k
				out[(kRev*cIn+i)*cOut+o] = data[srcBase+k]
			}
		}
	}
	return tensors.FromFlatDataAndDimensions(out, kSize, cIn, cOut), nil
}
