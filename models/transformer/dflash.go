package transformer

import (
	"encoding/json"
	"fmt"
	"path/filepath"
	"strings"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/support/humanize"
	"github.com/gomlx/go-huggingface/hub"
	"github.com/gomlx/go-huggingface/models/gguf"
	"github.com/gomlx/go-huggingface/models/safetensors"
	"github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/ml/layers/activation"
	"github.com/gomlx/gomlx/ml/layers/attention/pos"
	"github.com/gomlx/gomlx/ml/model"
	"github.com/gomlx/gomlx/ml/zoo/transformer/dflash"
	"github.com/pkg/errors"
	"k8s.io/klog/v2"
)

// DFlashSubConfig mirrors the nested "dflash_config" object in HuggingFace DFlash / DFlash2
// config.json files (e.g. DFlash2DraftModel).
type DFlashSubConfig struct {
	BlockSize             int     `json:"block_size"`
	MaskTokenID           int32   `json:"mask_token_id"`
	TargetLayerIDs        []int   `json:"target_layer_ids"`
	ConvKernelSize        int     `json:"conv_kernel_size"`
	ConvGroupSize         int     `json:"conv_group_size"`
	SelectorRank          int     `json:"selector_rank"`
	SelectorTopK          int     `json:"selector_top_k"`
	OutputMultiplier      float64 `json:"output_multiplier"`
	FinalLogitSoftcapping float64 `json:"final_logit_softcapping"`
}

// DFlashConfig holds the architecture and DFlash/DFlash2 parameters for a block-diffusion
// speculative decoding draft model, populated either from GGUF metadata or HuggingFace config.json.
type DFlashConfig struct {
	Architectures         []string            `json:"architectures"`
	ModelType             string              `json:"model_type"`
	VocabSize             int                 `json:"vocab_size"`
	HiddenSize            int                 `json:"hidden_size"`
	IntermediateSize      int                 `json:"intermediate_size"`
	NumHiddenLayers       int                 `json:"num_hidden_layers"`
	NumAttentionHeads     int                 `json:"num_attention_heads"`
	NumKeyValueHeads      int                 `json:"num_key_value_heads"`
	HeadDim               int                 `json:"head_dim"`
	SlidingWindow         int                 `json:"sliding_window"`
	RMSNormEps            float64             `json:"rms_norm_eps"`
	RoPETheta             float64             `json:"rope_theta"`
	RoPEParameters        map[string]any      `json:"rope_parameters"`
	HiddenAct             string              `json:"hidden_act"`
	AttentionBias         bool                `json:"attention_bias"`
	OutputMultiplier      float64             `json:"output_multiplier"`
	FinalLogitSoftcapping float64             `json:"final_logit_softcapping"`
	TorchDtype            string              `json:"torch_dtype"`
	DType                 string              `json:"dtype"`
	DFlash                DFlashSubConfig     `json:"dflash_config"`
	QuantizationCfg       *QuantizationConfig `json:"quantization_config,omitempty"`
}

// DFlashModel represents a DFlash or DFlash2 speculative decoding draft model loaded from
// either a GGUF file (such as dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf) or a HuggingFace
// SafeTensors / NVFP4 repository.
type DFlashModel struct {
	Repo       *hub.Repo
	Config     DFlashConfig
	GGUFFile   string
	isGGUF     bool
	parsedGGUF *gguf.File

	scopeName       string
	forceFloat32    bool
	dtypeOverride   dtypes.DType
	kvCacheDType    dtypes.DType
	useMMap         bool
	ropeInterleaved bool

	totalParameters *int64
	totalBytes      *int64
}

// DraftGGUFFiles returns all auxiliary DFlash draft GGUF files (filenames whose basename starts
// with "dflash" and ends with ".gguf") discovered in m.Repo.
func (m *Model) DraftGGUFFiles() []string {
	if len(m.ggufFiles) == 0 && m.Repo != nil {
		m.detectRepoFormats()
	}
	var res []string
	for _, f := range m.ggufFiles {
		base := strings.ToLower(filepath.Base(f))
		if strings.HasPrefix(base, "dflash") && strings.HasSuffix(base, ".gguf") {
			res = append(res, f)
		}
	}
	return res
}

// SelectDFlashGGUFFile picks the best matching DFlash GGUF filename from candidates for a given
// target GGUF filename (preferring a drafter whose name shares the target's quantization tag
// such as "Q4_K" if multiple drafter files exist).
func SelectDFlashGGUFFile(candidates []string, targetGGUFFile string) (string, error) {
	if len(candidates) == 0 {
		return "", errors.New("no DFlash GGUF draft files found")
	}
	if len(candidates) == 1 || targetGGUFFile == "" {
		return candidates[0], nil
	}
	targetLower := strings.ToLower(strings.TrimSuffix(filepath.Base(targetGGUFFile), ".gguf"))
	// Extract trailing quantization token after last '-' (e.g. "q4_k", "q4_k_m", "q8_0").
	if idx := strings.LastIndexByte(targetLower, '-'); idx >= 0 && idx+1 < len(targetLower) {
		quantTag := targetLower[idx+1:]
		for _, cand := range candidates {
			if strings.Contains(strings.ToLower(filepath.Base(cand)), quantTag) {
				return cand, nil
			}
		}
	}
	return candidates[0], nil
}

// LoadDFlash loads a DFlash / DFlash2 draft model companion for m.
//
// If draftRepo is nil, it searches m.Repo for a companion `dflash*.gguf` file matching m.GGUFFile().
// If draftRepo is non-nil, it loads from draftRepo (either an explicit ggufFile, a `dflash*.gguf`
// / `.gguf` file in draftRepo, or a HuggingFace SafeTensors/NVFP4 draft repo with `config.json`).
//
// Calling LoadDFlash also updates m.WithDraftBlockSize(dm.Config.DFlash.BlockSize) so m's
// sliding-window KV cache allocates sufficient headroom for multi-token verification blocks.
func (m *Model) LoadDFlash(draftRepo *hub.Repo, draftGGUFFile ...string) (*DFlashModel, error) {
	repo := draftRepo
	var explicitFile string
	if len(draftGGUFFile) > 0 {
		explicitFile = strings.TrimSpace(draftGGUFFile[0])
	}
	if repo == nil {
		repo = m.Repo
		if explicitFile == "" {
			selected, err := SelectDFlashGGUFFile(m.DraftGGUFFiles(), m.ggufFile)
			if err != nil {
				return nil, errors.WithMessagef(err, "no companion DFlash draft model found in %q", m.Repo.String())
			}
			explicitFile = selected
		}
	}
	dm, err := LoadDFlashModel(repo, explicitFile)
	if err != nil {
		return nil, err
	}
	dm.forceFloat32 = m.forceFloat32
	dm.dtypeOverride = m.dtypeOverride
	dm.kvCacheDType = m.kvCacheDType
	dm.useMMap = m.UseMMap()
	if dm.Config.VocabSize == 0 {
		dm.Config.VocabSize = m.Config.VocabSize
	}
	if dm.Config.DFlash.BlockSize > 0 {
		m.WithDraftBlockSize(dm.Config.DFlash.BlockSize)
	}
	return dm, nil
}

// LoadDFlashModel loads a DFlash / DFlash2 draft model from repo.
// If explicitGGUFFile is non-empty, that GGUF file is loaded directly from repo.
// Otherwise, it auto-detects either a GGUF file (preferring `dflash*.gguf`) or `config.json`.
func LoadDFlashModel(repo *hub.Repo, explicitGGUFFile ...string) (*DFlashModel, error) {
	if repo == nil {
		return nil, errors.New("transformer.LoadDFlashModel: repo must not be nil")
	}
	dm := &DFlashModel{
		Repo:      repo,
		scopeName: "dflash",
		useMMap:   safetensors.DefaultUseMMap(),
	}
	if len(explicitGGUFFile) > 0 && strings.TrimSpace(explicitGGUFFile[0]) != "" {
		dm.GGUFFile = strings.TrimSpace(explicitGGUFFile[0])
		dm.isGGUF = true
	}

	hasInfo := repo.DownloadInfo(false) == nil
	if !dm.isGGUF && hasInfo {
		var dflashGGUFs, allGGUFs []string
		hasSafeTensors := false
		for filename, err := range repo.IterFileNames() {
			if err != nil {
				break
			}
			lower := strings.ToLower(filename)
			base := strings.ToLower(filepath.Base(filename))
			switch {
			case strings.HasSuffix(lower, ".gguf"):
				allGGUFs = append(allGGUFs, filename)
				if strings.HasPrefix(base, "dflash") {
					dflashGGUFs = append(dflashGGUFs, filename)
				}
			case strings.HasSuffix(lower, ".safetensors") || strings.HasSuffix(lower, ".safetensors.index.json"):
				hasSafeTensors = true
			}
		}
		if len(dflashGGUFs) > 0 {
			dm.GGUFFile = dflashGGUFs[0]
			dm.isGGUF = true
		} else if len(allGGUFs) > 0 && !hasSafeTensors {
			selected, err := gguf.SelectGGUFFileForVariant(allGGUFs, repo.Variant())
			if err != nil {
				selected = allGGUFs[0]
			}
			dm.GGUFFile = selected
			dm.isGGUF = true
		}
	}

	if dm.isGGUF {
		if err := dm.ensureGGUFHeader(); err != nil {
			return nil, err
		}
		return dm, nil
	}

	// SafeTensors / HuggingFace config.json path.
	data, err := repo.ReadFile("config.json")
	if err != nil {
		return nil, errors.Wrapf(err, "transformer.LoadDFlashModel: failed reading config.json from %q", repo.String())
	}
	if err := json.Unmarshal(data, &dm.Config); err != nil {
		return nil, errors.Wrapf(err, "transformer.LoadDFlashModel: failed parsing config.json from %q", repo.String())
	}
	if dm.Config.RoPETheta == 0 && dm.Config.RoPEParameters != nil {
		if theta, ok := dm.Config.RoPEParameters["rope_theta"].(float64); ok && theta > 0 {
			dm.Config.RoPETheta = theta
		}
	}
	return dm, nil
}

// WithForceFloat32 forces draft weights and computation to Float32.
func (dm *DFlashModel) WithForceFloat32(force bool) *DFlashModel {
	dm.forceFloat32 = force
	return dm
}

// WithDType overrides the draft model computation / activation dtype (e.g., dtypes.BFloat16
// or dtypes.Float16 for quantized GGUF drafters while preserving Float32 RMSNorm weights).
func (dm *DFlashModel) WithDType(dtype dtypes.DType) *DFlashModel {
	dm.dtypeOverride = dtype
	return dm
}

// WithKVCacheDType overrides the tensor dtype used for the draft model's attention KV cache
// buffers (e.g., dtypes.Float16 or dtypes.BFloat16).
func (dm *DFlashModel) WithKVCacheDType(dtype dtypes.DType) *DFlashModel {
	dm.kvCacheDType = dtype
	return dm
}

// WithScopeName sets the variable scope prefix under which draft weights are stored (default "dflash").
func (dm *DFlashModel) WithScopeName(name string) *DFlashModel {
	if name != "" {
		dm.scopeName = name
	}
	return dm
}

// WithRoPEInterleaved overrides whether the draft model's RoPE uses interleaved (adjacent-pair)
// rotation instead of NEOX split-half rotation.
func (dm *DFlashModel) WithRoPEInterleaved(interleaved bool) *DFlashModel {
	dm.ropeInterleaved = interleaved
	return dm
}

// TargetLayerIDs returns a copy of the 0-based target model layer indices tapped for DFlash
// hidden-state feature fusion (e.g. [1, 13, 25, 37, 49]).
func (dm *DFlashModel) TargetLayerIDs() []int {
	return append([]int(nil), dm.Config.DFlash.TargetLayerIDs...)
}

// BlockSize returns the draft block size (1 anchor token + BlockSize-1 speculated tokens).
func (dm *DFlashModel) BlockSize() int {
	if dm.Config.DFlash.BlockSize > 0 {
		return dm.Config.DFlash.BlockSize
	}
	return 16
}

// Description returns a concise human-readable summary of the DFlash draft model configuration.
func (dm *DFlashModel) Description() string {
	src := "SafeTensors"
	if dm.isGGUF {
		src = fmt.Sprintf("GGUF (%s)", filepath.Base(dm.GGUFFile))
	}
	c := dm.Config
	dc := c.DFlash
	extra := ""
	if dm.totalBytes != nil && *dm.totalBytes > 0 {
		extra = fmt.Sprintf(", size=%s", humanize.Bytes(*dm.totalBytes))
	}
	return fmt.Sprintf("DFlash2 [%s]: layers=%d, hidden=%d, heads=%d (kv=%d, head_dim=%d), block=%d, mask_id=%d, target_layers=%v, conv=(k=%d,g=%d), selector=(rank=%d,topK=%d)%s",
		src, c.NumHiddenLayers, c.HiddenSize, c.NumAttentionHeads, c.NumKeyValueHeads, c.HeadDim,
		dc.BlockSize, dc.MaskTokenID, dc.TargetLayerIDs,
		dc.ConvKernelSize, dc.ConvGroupSize, dc.SelectorRank, dc.SelectorTopK, extra)
}

func (dm *DFlashModel) ensureGGUFHeader() error {
	if dm.parsedGGUF != nil {
		return nil
	}
	paths, err := dm.Repo.DownloadFiles(dm.GGUFFile)
	if err != nil {
		return errors.Wrapf(err, "transformer: download DFlash GGUF file %q", dm.GGUFFile)
	}
	f, err := gguf.Open(paths[0])
	if err != nil {
		return errors.Wrapf(err, "transformer: parse DFlash GGUF file %q", dm.GGUFFile)
	}
	dm.parsedGGUF = f
	dm.applyGGUFMetadata(f)
	return nil
}

func (dm *DFlashModel) applyGGUFMetadata(f *gguf.File) {
	if f == nil {
		return
	}
	arch := strings.ToLower(strings.TrimSpace(f.Architecture()))
	if arch == "" {
		arch = "dflash"
	}
	dm.Config.ModelType = arch
	dm.Config.Architectures = []string{"DFlash2DraftModel"}

	getInt := func(key string) int {
		if kv, ok := f.GetKeyValue(key); ok {
			return int(kv.Int64())
		}
		return 0
	}
	getFloat := func(key string) float64 {
		if kv, ok := f.GetKeyValue(key); ok {
			return kv.Float64()
		}
		return 0
	}

	dm.Config.NumHiddenLayers = getInt(arch + ".block_count")
	dm.Config.HiddenSize = getInt(arch + ".embedding_length")
	dm.Config.IntermediateSize = getInt(arch + ".feed_forward_length")
	dm.Config.NumAttentionHeads = getInt(arch + ".attention.head_count")
	dm.Config.NumKeyValueHeads = getInt(arch + ".attention.head_count_kv")
	dm.Config.HeadDim = getInt(arch + ".attention.key_length")
	dm.Config.SlidingWindow = getInt(arch + ".attention.sliding_window")
	dm.Config.RoPETheta = getFloat(arch + ".rope.freq_base")
	dm.Config.RMSNormEps = getFloat(arch + ".attention.layer_norm_rms_epsilon")
	if dm.Config.RMSNormEps == 0 {
		dm.Config.RMSNormEps = 1e-5
	}
	dm.Config.OutputMultiplier = getFloat(arch + ".logit_scale")
	dm.Config.FinalLogitSoftcapping = getFloat(arch + ".final_logit_softcapping")
	if dm.Config.HiddenAct == "" {
		dm.Config.HiddenAct = "silu"
	}

	dm.Config.DFlash.BlockSize = getInt(arch + ".block_size")
	dm.Config.DFlash.ConvKernelSize = getInt(arch + ".conv_kernel_size")
	dm.Config.DFlash.ConvGroupSize = getInt(arch + ".conv_group_size")
	dm.Config.DFlash.SelectorRank = getInt(arch + ".selector_rank")
	dm.Config.DFlash.SelectorTopK = getInt(arch + ".selector_top_k")
	dm.Config.DFlash.MaskTokenID = int32(getInt("tokenizer.ggml.mask_token_id"))

	if kv, ok := f.GetKeyValue(gguf.KeyTokenizerTokens); ok {
		dm.Config.VocabSize = len(kv.Strings())
	} else if ti, ok := f.GetTensorInfo("selector_predecessor.weight"); ok && len(ti.Shape) == 2 {
		dm.Config.VocabSize = int(ti.Shape[1])
	}

	// GGUF `dflash.target_layers` uses HuggingFace's hidden_states indexing (1-based:
	// hidden_states[0] is post-embedding input, hidden_states[k] is output of 0-based layer k-1;
	// e.g. [2, 14, 26, 38, 50] in GGUF corresponds to 0-based target_layer_ids [1, 13, 25, 37, 49]).
	if kv, ok := f.GetKeyValue(arch + ".target_layers"); ok {
		var rawIDs []int
		switch arr := kv.Raw().(type) {
		case []int32:
			for _, v := range arr {
				rawIDs = append(rawIDs, int(v))
			}
		case []uint32:
			for _, v := range arr {
				rawIDs = append(rawIDs, int(v))
			}
		case []int64:
			for _, v := range arr {
				rawIDs = append(rawIDs, int(v))
			}
		case []uint64:
			for _, v := range arr {
				rawIDs = append(rawIDs, int(v))
			}
		}
		if len(rawIDs) > 0 {
			ids := make([]int, len(rawIDs))
			for i, v := range rawIDs {
				if v > 0 {
					ids[i] = v - 1
				} else {
					ids[i] = v
				}
			}
			dm.Config.DFlash.TargetLayerIDs = ids
		}
	}
}

// DTypes returns the compute dtype and RMSNorm parameter dtype for the draft model.
func (dm *DFlashModel) DTypes() (modelDType, normDType dtypes.DType) {
	if dm.forceFloat32 {
		return dtypes.Float32, dtypes.Float32
	}
	if dm.isGGUF {
		if dm.dtypeOverride != dtypes.InvalidDType && dm.dtypeOverride.IsFloat() {
			// Match normDType to modelDType so backends can execute fused RMSNorm / sandwich-norm
			// kernels (internal RMS reduction still accumulates in Float32).
			return dm.dtypeOverride, dm.dtypeOverride
		}
		if dm.parsedGGUF != nil {
			for _, info := range dm.parsedGGUF.TensorInfos {
				if _, quantOK := info.Type.ToGGMLQuantType(); quantOK {
					return dtypes.Float32, dtypes.Float32
				}
			}
		}
		return dtypes.Float32, dtypes.Float32
	}
	if dm.dtypeOverride != dtypes.InvalidDType && dm.dtypeOverride.IsFloat() {
		return dm.dtypeOverride, dm.dtypeOverride
	}
	dtStr := dm.Config.TorchDtype
	if dtStr == "" {
		dtStr = dm.Config.DType
	}
	switch dtStr {
	case "bfloat16":
		return dtypes.BFloat16, dtypes.BFloat16
	case "float16":
		return dtypes.Float16, dtypes.Float16
	default:
		return dtypes.Float32, dtypes.Float32
	}
}

// LoadStore loads the DFlash / DFlash2 draft model weights into store under the configured
// scope prefix (default "/dflash").
func (dm *DFlashModel) LoadStore(backend compute.Backend, store *model.Store) error {
	if dm.isGGUF {
		return dm.loadStoreGGUF(backend, store)
	}
	return dm.loadStoreSafeTensors(backend, store)
}

func (dm *DFlashModel) loadStoreGGUF(backend compute.Backend, store *model.Store) error {
	if err := dm.ensureGGUFHeader(); err != nil {
		return err
	}
	reader, err := gguf.NewReader(dm.parsedGGUF)
	if err != nil {
		return err
	}
	defer reader.Close()

	targetModelDType, targetNormDType := dm.DTypes()
	var totalParams, totalBytes int64

	for _, info := range dm.parsedGGUF.TensorInfos {
		scopePath, varName, ok := mapGGUFDFlashTensorName(info.Name)
		if !ok {
			klog.V(1).Infof("Skipping unmapped DFlash GGUF tensor %q in %s", info.Name, filepath.Base(dm.GGUFFile))
			continue
		}

		subScope := store.RootScope().At("%s", dm.scopeName)
		for _, part := range scopePath {
			subScope = subScope.At("%s", part)
		}
		if subScope.GetVariable(varName) != nil {
			continue
		}

		if ggmlType, quantOK := info.Type.ToGGMLQuantType(); quantOK && len(info.Shape) == 2 {
			rawTensor, err := reader.ReadTensorRaw(backend, info.Name)
			if err != nil {
				return errors.WithMessagef(err, "failed loading raw DFlash GGUF tensor %q", info.Name)
			}
			v := subScope.VariableWithValue(varName, rawTensor)
			v.WithQuantization(&model.Quantization{
				Scheme:   compute.QuantGGML,
				GGMLType: ggmlType,
			})
			totalParams += int64(info.NumElements())
			totalBytes += info.NumBytes()
			continue
		}

		hostTensor, err := reader.ReadTensor(nil, info.Name)
		if err != nil {
			return errors.WithMessagef(err, "failed loading DFlash GGUF tensor %q", info.Name)
		}
		isNorm := varName == "scale"
		desiredDType := targetModelDType
		if isNorm {
			desiredDType = targetNormDType
		}
		tensorToLoad := hostTensor
		if tensorToLoad.DType().IsFloat() && desiredDType.IsFloat() && tensorToLoad.DType() != desiredDType {
			converted, err := convertHostFloatTensor(tensorToLoad, desiredDType)
			if err != nil {
				tensorToLoad.FinalizeAll()
				return errors.WithMessagef(err, "failed converting DFlash GGUF tensor %q to %s", info.Name, desiredDType)
			}
			tensorToLoad = converted
		} else if tensorToLoad.DType() == dtypes.Float64 {
			converted, err := ensureFloat32HostTensor(tensorToLoad)
			if err != nil {
				tensorToLoad.FinalizeAll()
				return errors.WithMessagef(err, "failed converting DFlash GGUF tensor %q to Float32", info.Name)
			}
			tensorToLoad = converted
		}
		if backend != nil {
			if err := tensorToLoad.ToDevice(backend, 0); err != nil {
				tensorToLoad.FinalizeAll()
				return errors.WithMessagef(err, "failed moving DFlash GGUF tensor %q to device #0", info.Name)
			}
		}
		sh := tensorToLoad.Shape()
		subScope.VariableWithValue(varName, tensorToLoad)
		totalParams += int64(sh.Size())
		totalBytes += int64(sh.ByteSize())
	}

	dm.totalParameters = &totalParams
	dm.totalBytes = &totalBytes
	klog.V(1).Infof("DFlash loadStoreGGUF (%s): loaded %s logical params (%s bytes)",
		filepath.Base(dm.GGUFFile), humanize.Count(totalParams), humanize.Bytes(totalBytes))
	return nil
}

func (dm *DFlashModel) loadStoreSafeTensors(backend compute.Backend, store *model.Store) error {
	targetModelDType, _ := dm.DTypes()
	var totalParams, totalBytes int64

	loadBackend := backend
	if targetModelDType == dtypes.Float32 {
		loadBackend = nil
	}
	for st, err := range safetensors.IterTensorsFromRepoWithMMap(loadBackend, dm.Repo, dm.useMMap) {
		if err != nil {
			return errors.WithMessagef(err, "failed iterating DFlash safetensors in %q", dm.Repo.String())
		}
		scopePath, varName, ok := mapSafeTensorsDFlashName(st.Name)
		if !ok {
			st.Tensor.FinalizeAll()
			continue
		}
		subScope := store.RootScope().At("%s", dm.scopeName)
		for _, part := range scopePath {
			subScope = subScope.At("%s", part)
		}
		if subScope.GetVariable(varName) != nil {
			st.Tensor.FinalizeAll()
			continue
		}
		t := st.Tensor
		if targetModelDType == dtypes.Float32 && t.DType() != dtypes.Float32 {
			converted, err := ensureFloat32HostTensor(t)
			if err != nil {
				t.FinalizeAll()
				return errors.WithMessagef(err, "failed converting DFlash tensor %q to Float32", st.Name)
			}
			t = converted
		}
		if loadBackend == nil && backend != nil {
			if err := t.ToDevice(backend, 0); err != nil {
				t.FinalizeAll()
				return errors.WithMessagef(err, "failed moving DFlash tensor %q to device #0", st.Name)
			}
		}
		sh := t.Shape()
		subScope.VariableWithValue(varName, t)
		totalParams += int64(sh.Size())
		totalBytes += int64(sh.ByteSize())
	}

	dm.totalParameters = &totalParams
	dm.totalBytes = &totalBytes
	return nil
}

// CreateGoMLXModel builds the GoMLX *dflash.Model bound to store's draft scope (default "/dflash")
// and sharing targetModel's token embeddings and LM head when targetModel != nil.
func (dm *DFlashModel) CreateGoMLXModel(targetModel *Model, store *model.Store) *dflash.Model {
	if dm.isGGUF && dm.parsedGGUF == nil {
		_ = dm.ensureGGUFHeader()
	}
	c := dm.Config
	dc := c.DFlash
	modelDType, normDType := dm.DTypes()

	ropeTheta := c.RoPETheta
	if ropeTheta == 0 {
		ropeTheta = 500000.0
	}
	rope := pos.NewRoPE(ropeTheta)
	if dm.ropeInterleaved {
		rope.WithInterleaved(true)
	}

	actName := c.HiddenAct
	if actName == "" {
		actName = "silu"
	}

	targetHiddenSize := c.HiddenSize
	if targetModel != nil && targetModel.Config.HiddenSize > 0 {
		targetHiddenSize = targetModel.Config.HiddenSize
	}

	draftScope := store.RootScope().In("%s", dm.scopeName)
	m := dflash.New(draftScope).
		WithVocabSize(c.VocabSize).
		WithHiddenSize(c.HiddenSize).
		WithTargetHiddenSize(targetHiddenSize).
		WithIntermediateSize(c.IntermediateSize).
		WithNumLayers(c.NumHiddenLayers).
		WithNumHeads(c.NumAttentionHeads).
		WithNumKVHeads(c.NumKeyValueHeads).
		WithHeadDim(c.HeadDim).
		WithSlidingWindow(c.SlidingWindow).
		WithRMSNormEps(c.RMSNormEps).
		WithRMSNormOffset(0.0).
		WithPositionalEncoder(rope).
		WithActivation(activation.FromName(actName)).
		WithBias(c.AttentionBias).
		WithQKNorm(true).
		WithTransposedWeights(true).
		WithDType(modelDType).
		WithNormDType(normDType).
		WithBlockSize(dm.BlockSize()).
		WithMaskTokenID(dc.MaskTokenID).
		WithTargetLayerIDs(dc.TargetLayerIDs).
		WithConv(dc.ConvKernelSize, dc.ConvGroupSize).
		WithCandidateSelector(dc.SelectorRank, dc.SelectorTopK)
	if dm.kvCacheDType != dtypes.InvalidDType {
		m.WithKVCacheDType(dm.kvCacheDType)
	}

	if targetModel != nil {
		// DFlash / DFlash2 drafts share the target's raw embedding lookup and raw LM head
		// projection (without the target's embedding RMSNorm, output_multiplier, or logit
		// softcap unless the draft model itself specifies them in its own config/metadata).
		draftLogitScale := c.DFlash.OutputMultiplier
		if draftLogitScale == 0 {
			draftLogitScale = c.OutputMultiplier
		}
		draftLogitSoftcap := c.DFlash.FinalLogitSoftcapping
		if draftLogitSoftcap == 0 {
			draftLogitSoftcap = c.FinalLogitSoftcapping
		}
		m.WithSharedEmbedFn(func(s *model.Scope, tokens *graph.Node) *graph.Node {
			root := s.Store().RootScope()
			tm := targetModel.CreateGoMLXModel(root)
			return tm.EmbedTokens(tokens)
		})
		m.WithSharedLMHeadFn(func(s *model.Scope, hidden *graph.Node) *graph.Node {
			root := s.Store().RootScope()
			tm := targetModel.CreateGoMLXModel(root)
			tm.FinalLogitScale = draftLogitScale
			tm.FinalLogitSoftCap = draftLogitSoftcap
			return tm.LogitsFromEmbeddings(hidden)
		})
	}
	m.PopulateKVCacheConfigs()
	return m
}

// mapGGUFDFlashTensorName maps GGUF tensor names in a DFlash / DFlash2 drafter GGUF file
// (such as dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf) to GoMLX dflash.Model scope paths.
func mapGGUFDFlashTensorName(ggufName string) (scopePath []string, varName string, ok bool) {
	switch ggufName {
	case "fc.weight":
		return []string{"fc", "dense"}, "weights", true
	case "enc.output_norm.weight", "hidden_norm.weight":
		return []string{"hidden_norm", "rms_norm"}, "scale", true
	case "output_norm.weight":
		return []string{"final_norm", "rms_norm"}, "scale", true
	case "token_embd.weight":
		return []string{"token_embed"}, "embeddings", true
	case "output.weight":
		return []string{"output", "dense"}, "weights", true
	case "selector_hidden.weight":
		return []string{"candidate_selector", "hidden_projection", "dense"}, "weights", true
	case "selector_predecessor.weight":
		return []string{"candidate_selector"}, "predecessor_codebook", true
	case "selector_successor.weight":
		return []string{"candidate_selector"}, "successor_codebook", true
	}

	var layerNum int
	var rest string
	if n, err := fmt.Sscanf(ggufName, "blk.%d.%s", &layerNum, &rest); n == 2 && err == nil {
		layerScope := fmt.Sprintf("layer_%d", layerNum)
		switch rest {
		case "attn_norm.weight":
			return []string{layerScope, "input_norm", "rms_norm"}, "scale", true
		case "attn_conv_base":
			return []string{layerScope, "attention_conv"}, "base_kernel", true
		case "attn_conv_proj.weight":
			return []string{layerScope, "attention_conv", "kernel_projection", "dense"}, "weights", true
		case "attn_conv_proj.bias":
			return []string{layerScope, "attention_conv", "kernel_projection", "dense"}, "biases", true
		case "attn_q.weight":
			return []string{layerScope, "self_attn", "MultiHeadAttention", "query", "dense"}, "weights", true
		case "attn_q.bias":
			return []string{layerScope, "self_attn", "MultiHeadAttention", "query", "dense"}, "biases", true
		case "attn_k.weight":
			return []string{layerScope, "self_attn", "MultiHeadAttention", "key", "dense"}, "weights", true
		case "attn_k.bias":
			return []string{layerScope, "self_attn", "MultiHeadAttention", "key", "dense"}, "biases", true
		case "attn_v.weight":
			return []string{layerScope, "self_attn", "MultiHeadAttention", "value", "dense"}, "weights", true
		case "attn_v.bias":
			return []string{layerScope, "self_attn", "MultiHeadAttention", "value", "dense"}, "biases", true
		case "attn_output.weight":
			return []string{layerScope, "self_attn", "MultiHeadAttention", "output", "dense"}, "weights", true
		case "attn_output.bias":
			return []string{layerScope, "self_attn", "MultiHeadAttention", "output", "dense"}, "biases", true
		case "attn_q_norm.weight":
			return []string{layerScope, "self_attn", "MultiHeadAttention", "query", "rms_norm"}, "scale", true
		case "attn_k_norm.weight":
			return []string{layerScope, "self_attn", "MultiHeadAttention", "key", "rms_norm"}, "scale", true
		case "ffn_norm.weight", "post_attention_norm.weight":
			return []string{layerScope, "post_attention_norm", "rms_norm"}, "scale", true
		case "ffn_conv_base":
			return []string{layerScope, "mlp_conv"}, "base_kernel", true
		case "ffn_conv_proj.weight":
			return []string{layerScope, "mlp_conv", "kernel_projection", "dense"}, "weights", true
		case "ffn_conv_proj.bias":
			return []string{layerScope, "mlp_conv", "kernel_projection", "dense"}, "biases", true
		case "ffn_gate.weight":
			return []string{layerScope, "mlp", "gate_proj", "dense"}, "weights", true
		case "ffn_up.weight":
			return []string{layerScope, "mlp", "up_proj", "dense"}, "weights", true
		case "ffn_down.weight":
			return []string{layerScope, "mlp", "down_proj", "dense"}, "weights", true
		}
	}
	return nil, "", false
}

// mapSafeTensorsDFlashName maps HuggingFace DFlash2DraftModel safetensors tensor names
// (with optional "draft." or "model." prefixes) to GoMLX dflash.Model scope paths.
func mapSafeTensorsDFlashName(name string) (scopePath []string, varName string, ok bool) {
	name = strings.TrimPrefix(name, "draft.")
	name = strings.TrimPrefix(name, "model.")

	switch name {
	case "fc.weight":
		return []string{"fc", "dense"}, "weights", true
	case "hidden_norm.weight":
		return []string{"hidden_norm", "rms_norm"}, "scale", true
	case "norm.weight":
		return []string{"final_norm", "rms_norm"}, "scale", true
	case "embed_tokens.weight":
		return []string{"token_embed"}, "embeddings", true
	case "lm_head.weight":
		return []string{"output", "dense"}, "weights", true
	case "candidate_selector.hidden_projection.weight":
		return []string{"candidate_selector", "hidden_projection", "dense"}, "weights", true
	case "candidate_selector.predecessor_codebook":
		return []string{"candidate_selector"}, "predecessor_codebook", true
	case "candidate_selector.successor_codebook":
		return []string{"candidate_selector"}, "successor_codebook", true
	}

	var layerNum int
	var rest string
	if n, err := fmt.Sscanf(name, "layers.%d.%s", &layerNum, &rest); n == 2 && err == nil {
		layerScope := fmt.Sprintf("layer_%d", layerNum)
		switch rest {
		case "input_layernorm.weight":
			return []string{layerScope, "input_norm", "rms_norm"}, "scale", true
		case "post_attention_layernorm.weight":
			return []string{layerScope, "post_attention_norm", "rms_norm"}, "scale", true
		case "attention_conv.base_kernel":
			return []string{layerScope, "attention_conv"}, "base_kernel", true
		case "attention_conv.kernel_projection.weight":
			return []string{layerScope, "attention_conv", "kernel_projection", "dense"}, "weights", true
		case "attention_conv.kernel_projection.bias":
			return []string{layerScope, "attention_conv", "kernel_projection", "dense"}, "biases", true
		case "mlp_conv.base_kernel":
			return []string{layerScope, "mlp_conv"}, "base_kernel", true
		case "mlp_conv.kernel_projection.weight":
			return []string{layerScope, "mlp_conv", "kernel_projection", "dense"}, "weights", true
		case "mlp_conv.kernel_projection.bias":
			return []string{layerScope, "mlp_conv", "kernel_projection", "dense"}, "biases", true
		case "self_attn.q_proj.weight":
			return []string{layerScope, "self_attn", "MultiHeadAttention", "query", "dense"}, "weights", true
		case "self_attn.k_proj.weight":
			return []string{layerScope, "self_attn", "MultiHeadAttention", "key", "dense"}, "weights", true
		case "self_attn.v_proj.weight":
			return []string{layerScope, "self_attn", "MultiHeadAttention", "value", "dense"}, "weights", true
		case "self_attn.o_proj.weight":
			return []string{layerScope, "self_attn", "MultiHeadAttention", "output", "dense"}, "weights", true
		case "self_attn.q_norm.weight":
			return []string{layerScope, "self_attn", "MultiHeadAttention", "query", "rms_norm"}, "scale", true
		case "self_attn.k_norm.weight":
			return []string{layerScope, "self_attn", "MultiHeadAttention", "key", "rms_norm"}, "scale", true
		case "mlp.gate_proj.weight":
			return []string{layerScope, "mlp", "gate_proj", "dense"}, "weights", true
		case "mlp.up_proj.weight":
			return []string{layerScope, "mlp", "up_proj", "dense"}, "weights", true
		case "mlp.down_proj.weight":
			return []string{layerScope, "mlp", "down_proj", "dense"}, "weights", true
		}
	}
	return nil, "", false
}
