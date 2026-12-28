package transformer

import (
	"encoding/json"
	"fmt"
	"strings"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/support/humanize"
	"github.com/gomlx/compute/support/xslices"
	"github.com/gomlx/go-huggingface/hub"
	"github.com/gomlx/go-huggingface/models/gguf"
	"github.com/gomlx/go-huggingface/models/safetensors"
	"github.com/gomlx/go-huggingface/tokenizers"
	"github.com/gomlx/gomlx/ml/layers/attention"
	"github.com/gomlx/gomlx/ml/model"
	mltransformer "github.com/gomlx/gomlx/ml/zoo/transformer"
	"github.com/pkg/errors"
	"k8s.io/klog/v2"
)

// Model holds all the configuration loaded about the model.
type Model struct {
	Repo *hub.Repo

	Config                    Config
	SentenceTransformerConfig *SentenceTransformerConfig
	Modules                   []ModuleConfig
	PoolingConfig             *PoolingConfig

	// useCausalMask controls whether attention layers use a causal mask.
	// Initialized automatically in LoadModel based on model configuration,
	// and can be overridden via WithCausalMask.
	useCausalMask bool

	// useMMapSet and useMMap control whether safetensors weights are loaded via mmap or standard file I/O.
	useMMapSet bool
	useMMap    bool

	// Cached parameter count and bytes for Description
	totalParameters *int64
	totalBytes      *int64

	// GGUF support and GELU precision override
	isGGUF              bool
	ggufFiles           []string
	ggufFile            string
	parsedGGUF          *gguf.File
	approximateGelu     *bool
	forceFloat32        bool
	dtypeOverride        dtypes.DType
	kvCacheDType         dtypes.DType
	onlyLastTokenLogits  bool
	draftBlockSize       int
	numRecurrentLoops    int
	recurrentKVCacheMode string

	tokenizer tokenizers.Tokenizer
	KVCache   *mltransformer.KVCache
}

// WithForceFloat32 forces weights and computation to Float32, converting any
// half-precision (Float16/BFloat16) tensors to Float32 during loading.
// This is useful for backends that do not support half-precision operations.
func (m *Model) WithForceFloat32(force bool) *Model {
	m.forceFloat32 = force
	return m
}

// ForceFloat32 returns whether weights and computation are forced to Float32.
func (m *Model) ForceFloat32() bool {
	return m.forceFloat32
}

// WithDType overrides the primary model computation / activation dtype (e.g., dtypes.BFloat16
// or dtypes.Float16 for quantized GGUF checkpoints while keeping Float32 normalization parameters).
// Passing dtypes.InvalidDType restores automatic dtype detection.
// Note: WithForceFloat32(true) takes precedence over WithDType.
func (m *Model) WithDType(dtype dtypes.DType) *Model {
	m.dtypeOverride = dtype
	return m
}

// DTypeOverride returns the explicitly configured computation dtype override (InvalidDType if automatic).
func (m *Model) DTypeOverride() dtypes.DType {
	return m.dtypeOverride
}

// WithKVCacheDType overrides the tensor dtype used for attention KV cache buffers
// (e.g., dtypes.Float16 or dtypes.BFloat16 to halve KV cache VRAM and memory bandwidth while
// keeping Float32 activations on quantized GGUF models). Passing dtypes.InvalidDType restores
// the default behavior of matching the model's activation dtype.
func (m *Model) WithKVCacheDType(dtype dtypes.DType) *Model {
	m.kvCacheDType = dtype
	if m.KVCache != nil {
		m.KVCache.WithDType(dtype)
	}
	return m
}

// KVCacheDType returns the configured KV cache dtype override (InvalidDType if matching model dtype).
func (m *Model) KVCacheDType() dtypes.DType {
	return m.kvCacheDType
}

// WithOnlyLastTokenLogits configures Forward to slice the final hidden states to only the last
// sequence position [batchSize, 1, hiddenSize] before projecting through the vocabulary head (lm_head).
// This avoids computing unused logits for earlier prompt tokens during autoregressive prefill.
func (m *Model) WithOnlyLastTokenLogits(enabled bool) *Model {
	m.onlyLastTokenLogits = enabled
	return m
}

// OnlyLastTokenLogits returns whether Forward projects only the last token through lm_head.
func (m *Model) OnlyLastTokenLogits() bool {
	return m.onlyLastTokenLogits
}

// WithDraftBlockSize configures the speculative decoding block size (e.g. 16 for DFlash2)
// so sliding-window (LocalLayer) KV caches allocate at least SlidingWindow + draftBlockSize
// slots, preventing multi-token verification writes from overwriting valid tokens inside the
// anchor's sliding window before attention runs.
func (m *Model) WithDraftBlockSize(blockSize int) *Model {
	if blockSize < 0 {
		blockSize = 0
	}
	m.draftBlockSize = blockSize
	return m
}

// DraftBlockSize returns the configured speculative decoding block size (0 if disabled).
func (m *Model) DraftBlockSize() int {
	return m.draftBlockSize
}

// WithNumRecurrentLoops overrides the number of recurrent loops executed by looped transformer
// models (e.g. 1..4 for NVIDIA Dory2.0). Passing <= 0 restores the model config default.
func (m *Model) WithNumRecurrentLoops(loops int) *Model {
	m.numRecurrentLoops = loops
	return m
}

// NumRecurrentLoops returns the effective number of recurrent loops configured for looped models.
func (m *Model) NumRecurrentLoops() int {
	if m.numRecurrentLoops > 0 {
		return m.numRecurrentLoops
	}
	if m.Config.NumRecurrentLoops > 0 {
		return m.Config.NumRecurrentLoops
	}
	return 1
}

// WithRecurrentKVCacheMode overrides how recurrent attention layers cache KV entries across loops
// ("per_loop" or "last_loop"). Passing "" restores the model config default.
func (m *Model) WithRecurrentKVCacheMode(mode string) *Model {
	m.recurrentKVCacheMode = mode
	return m
}

// RecurrentKVCacheMode returns the effective recurrent KV cache mode ("per_loop" or "last_loop").
func (m *Model) RecurrentKVCacheMode() string {
	if m.recurrentKVCacheMode != "" {
		return m.recurrentKVCacheMode
	}
	if m.Config.RecurrentKVCacheMode != "" {
		return m.Config.RecurrentKVCacheMode
	}
	return mltransformer.RecurrentKVCachePerLoop
}

// WithMMap configures whether to use memory-mapped files (mmap) when reading tensors,
// as opposed to standard file I/O.
//
// It defaults to true in platforms that support it (e.g., Linux, macOS, Windows),
// and false on platforms that do not (e.g., WebAssembly, Plan 9).
//
// When useMMap is false, tensors are read using standard file I/O (ReadAt), which uses the OS kernel's
// page cache for buffering rather than mapping the weights file into the process's address space
// (avoiding adding the file size to the process's Resident Set Size / RSS).
func (m *Model) WithMMap(useMMap bool) *Model {
	if !safetensors.DefaultUseMMap() {
		useMMap = false
	}
	m.useMMapSet = true
	m.useMMap = useMMap
	return m
}

// UseMMap returns whether memory-mapped file reading is enabled for this model.
// It defaults to true in platforms that support it.
func (m *Model) UseMMap() bool {
	if m.useMMapSet {
		return m.useMMap
	}
	return safetensors.DefaultUseMMap()
}

func defaultKVCache() *mltransformer.KVCache {
	return mltransformer.NewKVCache().
		WithLayout(attention.LayoutBSHD).
		WithSinkPositions(0)
}

// LoadModel loads the configurations into the Model struct.
// It loads config.json as mandatory, and gracefully handles the optional presence
// of sentence_transformer and pooling configurations.
func LoadModel(repo *hub.Repo) (*Model, error) {
	m := &Model{
		Repo:       repo,
		KVCache:    defaultKVCache(),
		useMMapSet: true,
		useMMap:    safetensors.DefaultUseMMap(),
	}

	hasInfo := repo.DownloadInfo(false) == nil
	if hasInfo {
		hasSafeTensors := m.detectRepoFormats()
		if len(m.ggufFiles) > 0 {
			if !hasSafeTensors {
				selected, err := gguf.SelectGGUFFileForVariant(m.ggufFiles, repo.Variant())
				if err != nil {
					return nil, fmt.Errorf("failed to select GGUF file in repo %q: %w", repo.String(), err)
				}
				m.isGGUF = true
				m.ggufFile = selected
			} else if repo.Variant() != "" {
				if selected, err := gguf.SelectGGUFFileForVariant(m.ggufFiles, repo.Variant()); err == nil {
					m.isGGUF = true
					m.ggufFile = selected
				}
			}
		}
		if !repo.HasFile("config.json") && !m.isGGUF {
			return nil, fmt.Errorf("config.json is missing or failed to download from repo")
		}
		var configFiles []string
		for _, candidate := range []string{
			"config.json",
			"config_sentence_transformers.json",
			"modules.json",
			"1_Pooling/config.json",
		} {
			if repo.HasFile(candidate) {
				configFiles = append(configFiles, candidate)
			}
		}
		if len(configFiles) > 0 {
			if err := repo.FetchFiles(configFiles...); err != nil {
				return nil, fmt.Errorf("failed to download model configurations: %w", err)
			}
		}
	}

	loadFile := func(filename string, v any) (bool, error) {
		if hasInfo && !repo.HasFile(filename) {
			return false, nil
		}
		b, err := repo.ReadFile(filename)
		if err != nil {
			// File likely doesn't exist or network error. We treat as missing.
			return false, nil
		}
		if err := json.Unmarshal(b, v); err != nil {
			return true, fmt.Errorf("failed to unmarshal %s: %w", filename, err)
		}
		return true, nil
	}

	// config.json is required unless loading a self-contained GGUF repository.
	if ok, err := loadFile("config.json", &m.Config); err != nil {
		return nil, err
	} else if !ok {
		if !m.isGGUF {
			return nil, fmt.Errorf("config.json is missing or failed to download from repo")
		}
		if err := m.ensureGGUFHeader(); err != nil {
			return nil, err
		}
	}

	// Optional files
	stc := &SentenceTransformerConfig{}
	if ok, _ := loadFile("config_sentence_transformers.json", stc); ok {
		m.SentenceTransformerConfig = stc
	}

	var mods []ModuleConfig
	if ok, _ := loadFile("modules.json", &mods); ok {
		m.Modules = mods
	}

	pc := &PoolingConfig{}
	if ok, _ := loadFile("1_Pooling/config.json", pc); ok {
		m.PoolingConfig = pc
	} else {
		for _, mod := range m.Modules {
			if mod.Type == "sentence_transformers.models.Pooling" {
				if mod.Path != "" && mod.Path != "1_Pooling" {
					if ok, _ := loadFile(mod.Path+"/config.json", pc); ok {
						m.PoolingConfig = pc
						break
					}
				}
				// Default sentence_transformers Pooling when 1_Pooling/config.json is omitted is mean pooling.
				m.PoolingConfig = &PoolingConfig{PoolingModeMeanTokens: true}
				break
			}
		}
	}

	m.useCausalMask = m.detectCausalMask()

	return m, nil
}

// UseCausalMask returns whether causal masking will be used in attention layers.
func (m *Model) UseCausalMask() bool {
	return m.useCausalMask
}

// detectCausalMask inspects the loaded model configurations to determine whether
// attention layers should use a causal mask.
//
// Decoder models (such as Gemma, LLaMA, GPT, etc.) and sentence embedding models
// with last-token pooling default to true.
// Bidirectional encoder models (such as BERT, RoBERTa, DeBERTa, etc.) default to false.
// If unknown, it defaults to true (the standard for modern autoregressive models and GoMLX default).
func (m *Model) detectCausalMask() bool {
	// 1. Explicit is_decoder in config.Extra:
	if isDecoderRaw, ok := m.Config.Extra["is_decoder"]; ok {
		if isDecoder, ok := isDecoderRaw.(bool); ok {
			return isDecoder
		}
	}

	modelType := strings.ToLower(strings.TrimSpace(m.Config.ModelType))

	// 2. Known bidirectional encoder types:
	switch modelType {
	case "bert", "roberta", "deberta", "deberta-v2", "distilbert", "albert", "electra", "camembert", "xlm-roberta", "modernbert":
		return false
	}

	for _, arch := range m.Config.Architectures {
		archLower := strings.ToLower(arch)
		if strings.Contains(archLower, "bert") ||
			strings.Contains(archLower, "roberta") ||
			strings.Contains(archLower, "deberta") ||
			strings.Contains(archLower, "electra") ||
			strings.Contains(archLower, "albert") ||
			strings.HasSuffix(archLower, "formaskedlm") {
			return false
		}
	}

	// 3. Known decoder types:
	switch modelType {
	case "gemma", "gemma2", "gemma3", "gemma3_text", "gemma4", "gemma4_text",
		"muse_glimmer", "muse_glimmer_text", "muse-glimmer",
		"dory2",
		"llama", "mistral", "qwen", "qwen2", "qwen3", "qwen3_5", "qwen3_5_text", "qwen35",
		"gpt2", "gpt_neox", "opt", "phi", "phi3", "starcoder", "starcoder2", "falcon", "deepseek":
		return true
	}

	for _, arch := range m.Config.Architectures {
		archLower := strings.ToLower(arch)
		if strings.Contains(archLower, "causallm") ||
			strings.Contains(archLower, "conditionalgeneration") ||
			strings.Contains(archLower, "lmheadmodel") ||
			strings.Contains(archLower, "gemma") ||
			strings.Contains(archLower, "llama") ||
			strings.Contains(archLower, "mistral") ||
			strings.Contains(archLower, "qwen") ||
			strings.Contains(archLower, "gpt2") ||
			strings.Contains(archLower, "phi") {
			return true
		}
	}

	// 4. Sentence transformer pooling mode: last-token pooling is typically used for causal decoders.
	if m.PoolingConfig != nil && m.PoolingConfig.PoolingModeLastToken {
		return true
	}

	// 5. Default fallback to true (GoMLX default and modern autoregressive LLM default).
	return true
}

// LoadStore uses models/safetensors to load the variables of the model into a GoMLX's [model.Store].
//
// If a backend is provided (not nil), the variables are immediately loaded into the backend
// device #0, saving host memory space or accelerating the loading in some cases.
//
// For distributed execution, better to leave backend and nil, and let the executor decide
// on which devices to place the variables.
func (m *Model) LoadStore(backend compute.Backend, store *model.Store) error {
	return m.LoadStoreFiltered(backend, store, func(path string) bool { return true })
}

// LoadStoreFiltered is like LoadStore but takes a filter function.
// Only variables where filterFn(fullPath) returns true will be loaded.
// Other tensors will be finalized immediately to conserve memory.
func (m *Model) LoadStoreFiltered(backend compute.Backend, store *model.Store, filterFn func(path string) bool) error {
	if m.isGGUF {
		return m.loadStoreGGUF(backend, store, filterFn)
	}
	if m.isNVFP4() {
		return m.loadStoreNVFP4(backend, store, filterFn)
	}
	var totalParams int64
	var totalBytes int64

	isBert := m.Config.ModelType == "bert" || (len(m.Config.Architectures) > 0 && m.Config.Architectures[0] == "BertModel")

	kvSharedStart := -1
	if m.Config.NumKVSharedLayers > 0 && m.Config.NumHiddenLayers > m.Config.NumKVSharedLayers {
		kvSharedStart = m.Config.NumHiddenLayers - m.Config.NumKVSharedLayers
	}

	loadBackend := backend
	if m.forceFloat32 {
		loadBackend = nil
	}
	for tensorAndName, err := range safetensors.IterTensorsFromRepoWithMMap(loadBackend, m.Repo, m.UseMMap()) {
		if err != nil {
			return errors.WithMessagef(err, "failed loading variables of models %q", m.Repo.ID)
		}
		if kvSharedStart >= 0 && isUnusedKVSharedTensor(tensorAndName.Name, kvSharedStart) {
			tensorAndName.Tensor.FinalizeAll()
			continue
		}
		scopePath, varName, ok := m.mapTensorName(tensorAndName.Name)
		if !ok {
			tensorAndName.Tensor.FinalizeAll()
			name := strings.TrimPrefix(tensorAndName.Name, "model.")
			if isBert && (name == "embeddings.position_ids" || strings.HasPrefix(name, "pooler.")) {
				continue
			}
			klog.V(1).Infof("Skipping unmapped tensor: %s\n", tensorAndName.Name)
			continue
		}

		// Build the path check
		var pathParts []string
		pathParts = append(pathParts, scopePath...)
		pathParts = append(pathParts, varName)
		fullPath := "/" + strings.Join(pathParts, "/")

		tensorToLoad := tensorAndName.Tensor

		if !filterFn(fullPath) {
			tensorToLoad.FinalizeAll()
			continue
		}

		if store.GetVariable(fullPath) != nil {
			// Variable is already initialized in store (e.g. loaded from checkpoint).
			// Do not overwrite it with base weights, and free the unused tensor immediately.
			tensorToLoad.FinalizeAll()
			continue
		}

		if m.forceFloat32 {
			converted, err := ensureFloat32HostTensor(tensorToLoad)
			if err != nil {
				tensorToLoad.FinalizeAll()
				return errors.WithMessagef(err, "failed converting tensor %q to Float32", fullPath)
			}
			tensorToLoad = converted
			if backend != nil {
				if err := tensorToLoad.ToDevice(backend, 0); err != nil {
					tensorToLoad.FinalizeAll()
					return errors.WithMessagef(err, "failed transferring tensor %q to device", fullPath)
				}
			}
		}

		// Track size
		shape := tensorToLoad.Shape()
		totalParams += int64(shape.Size())
		totalBytes += int64(shape.ByteSize())

		subScope := store.RootScope()
		for _, subScopeName := range scopePath {
			subScope = subScope.In("%s", subScopeName)
		}

		subScope.VariableWithValue(varName, tensorToLoad)
	}

	klog.V(1).Infof("LoadStoreFiltered: Loaded %s parameters (%s bytes)",
		humanize.Count(totalParams), humanize.Bytes(totalBytes))
	m.totalParameters = &totalParams
	m.totalBytes = &totalBytes

	// Note: when m.isTieWordEmbeddings() is true and lm_head.weight is omitted from the checkpoint,
	// CreateGoMLXModel enables tm.WithTieWordEmbeddings(true) so LogitsFromEmbeddings directly
	// reuses /token_embed/embeddings with DenseLayoutOutputsInput (zero VRAM duplication and zero
	// CPU transpose).
	return nil
}

// isTieWordEmbeddings reports whether the model shares /token_embed/embeddings as its LM head
// projection when no explicit lm_head.weight tensor is present.
func (m *Model) isTieWordEmbeddings() bool {
	if m.Config.TieWordEmbeddings != nil {
		return *m.Config.TieWordEmbeddings
	}
	if tieVal, ok := m.Config.Extra["tie_word_embeddings"]; ok {
		if b, ok := tieVal.(bool); ok {
			return b
		}
	}
	switch m.Config.ModelType {
	case "gemma", "gemma2", "gemma3", "gemma4", "gemma4_text", "llama":
		return true
	}
	return false
}

// isUnusedKVSharedTensor reports whether safetensorsName is a K/V projection or K-norm weight
// belonging to a KV-shared layer (layerNum >= kvSharedStart), which reuses KV states from an
// earlier layer and never executes its own K/V projections.
func isUnusedKVSharedTensor(safetensorsName string, kvSharedStart int) bool {
	name := strings.TrimPrefix(safetensorsName, "model.language_model.")
	name = strings.TrimPrefix(name, "language_model.model.")
	name = strings.TrimPrefix(name, "language_model.")
	name = strings.TrimPrefix(name, "model.")
	var layerNum int
	var sub string
	if n, err := fmt.Sscanf(name, "layers.%d.self_attn.%s", &layerNum, &sub); n == 2 && err == nil {
		if layerNum >= kvSharedStart {
			switch sub {
			case "k_proj.weight", "k_proj.bias", "v_proj.weight", "v_proj.bias", "k_norm.weight":
				return true
			}
		}
	}
	return false
}

// Description returns a string summarizing the model architecture, size, and loaded configurations.
func (m *Model) Description() string {
	var sb strings.Builder

	sb.WriteString(fmt.Sprintf("Model: %s\n", m.Repo.ID))
	if m.isGGUF && m.ggufFile != "" {
		sb.WriteString(fmt.Sprintf("GGUF File: %s\n", m.ggufFile))
	}
	sb.WriteString(fmt.Sprintf("Architecture: %s\n", strings.Join(m.Config.Architectures, ", ")))
	sb.WriteString(fmt.Sprintf("Layers: %d\n", m.Config.NumHiddenLayers))
	sb.WriteString(fmt.Sprintf("Hidden Size: %d\n", m.Config.HiddenSize))
	sb.WriteString(fmt.Sprintf("Attention Heads: %d\n", m.Config.NumAttentionHeads))
	if m.Config.NumKeyValueHeads > 0 {
		sb.WriteString(fmt.Sprintf("KV Heads: %d\n", m.Config.NumKeyValueHeads))
	}
	sb.WriteString(fmt.Sprintf("Causal Mask: %v\n", m.useCausalMask))

	// Calculate and summarize total parameters/bytes if we haven't already and safetensors index is available
	if m.totalParameters == nil {
		m.estimateSizeFromIndex()
	}
	if m.totalParameters != nil {
		sb.WriteString(fmt.Sprintf("Total Parameters: %.1fM\n", float64(*m.totalParameters)/1e6))
	}
	if m.totalBytes != nil {
		sb.WriteString(fmt.Sprintf("Total Bytes: %.2f GB\n", float64(*m.totalBytes)/(1024*1024*1024)))
	}

	sb.WriteString("Configurations:\n")
	sb.WriteString(fmt.Sprintf(" - config.json: loaded, vocab_size=%d\n", m.Config.VocabSize))
	if m.SentenceTransformerConfig != nil {
		sb.WriteString(" - config_sentence_transformers.json: loaded\n")
	}
	if len(m.Modules) > 0 {
		sb.WriteString(fmt.Sprintf(" - modules.json: loaded (%d modules)\n", len(m.Modules)))
	}
	if m.PoolingConfig != nil {
		sb.WriteString(" - 1_Pooling/config.json: loaded\n")
	}
	return sb.String()
}

func (m *Model) estimateSizeFromIndex() {
	if !m.Repo.HasFile("model.safetensors.index.json") {
		return
	}
	// Try to see if there is an index with total_size metadata
	b, err := m.Repo.ReadFile("model.safetensors.index.json")
	if err == nil {
		var index struct {
			Metadata struct {
				TotalSize int64 `json:"total_size"`
			} `json:"metadata"`
		}
		if json.Unmarshal(b, &index) == nil && index.Metadata.TotalSize > 0 {
			size := index.Metadata.TotalSize
			m.totalBytes = &size
		}
	}
}

// mapTensorName maps safetensors tensor names to GoMLX context variable names,
// using m.Config.LayerTypes when needed to disambiguate layer-type-specific names (e.g. Dory2.0 mixers).
func (m *Model) mapTensorName(safetensorsName string) (scopePath []string, varName string, ok bool) {
	return mapTensorNameWithLayerTypes(safetensorsName, m.Config.LayerTypes)
}

// mapTensorName maps safetensors tensor names to GoMLX context variable names
// HF format (e.g. LLaMA/Gemma): layers.{N}.{component}.weight
// GoMLX format: layer_{N}/{component}/rms_norm/scale, layer_{N}/self_attn/..., etc.
func mapTensorName(safetensorsName string) (scopePath []string, varName string, ok bool) {
	return mapTensorNameWithLayerTypes(safetensorsName, nil)
}

func mapTensorNameWithLayerTypes(safetensorsName string, layerTypes []string) (scopePath []string, varName string, ok bool) {
	for {
		old := safetensorsName
		safetensorsName = strings.TrimPrefix(safetensorsName, "model.")
		safetensorsName = strings.TrimPrefix(safetensorsName, "language_model.")
		if safetensorsName == old {
			break
		}
	}

	// BERT specific mappings
	if strings.HasPrefix(safetensorsName, "embeddings.") {
		name := strings.TrimPrefix(safetensorsName, "embeddings.")
		switch name {
		case "word_embeddings.weight":
			return []string{"token_embed"}, "embeddings", true
		case "position_embeddings.weight":
			return []string{"pos_embed"}, "embeddings", true
		case "token_type_embeddings.weight":
			return []string{"token_type_embed"}, "embeddings", true
		case "LayerNorm.weight":
			return []string{"embed_norm", "layer_normalization"}, "gain", true
		case "LayerNorm.bias":
			return []string{"embed_norm", "layer_normalization"}, "offset", true
		}
	}

	if strings.HasPrefix(safetensorsName, "encoder.layer.") {
		parts := strings.Split(safetensorsName, ".")
		// parts: [encoder layer {N} component ...]
		if len(parts) >= 4 {
			var layerNum int
			fmt.Sscanf(parts[2], "%d", &layerNum)
			layerScope := fmt.Sprintf("layer_%d", layerNum)
			component := strings.Join(parts[3:], ".")

			switch component {
			case "attention.self.query.weight":
				return []string{layerScope, "attn", "MultiHeadAttention", "query", "dense"}, "weights", true
			case "attention.self.query.bias":
				return []string{layerScope, "attn", "MultiHeadAttention", "query", "dense"}, "biases", true
			case "attention.self.key.weight":
				return []string{layerScope, "attn", "MultiHeadAttention", "key", "dense"}, "weights", true
			case "attention.self.key.bias":
				return []string{layerScope, "attn", "MultiHeadAttention", "key", "dense"}, "biases", true
			case "attention.self.value.weight":
				return []string{layerScope, "attn", "MultiHeadAttention", "value", "dense"}, "weights", true
			case "attention.self.value.bias":
				return []string{layerScope, "attn", "MultiHeadAttention", "value", "dense"}, "biases", true
			case "attention.output.dense.weight":
				return []string{layerScope, "attn", "MultiHeadAttention", "output", "dense"}, "weights", true
			case "attention.output.dense.bias":
				return []string{layerScope, "attn", "MultiHeadAttention", "output", "dense"}, "biases", true
			case "attention.output.LayerNorm.weight":
				return []string{layerScope, "norm1", "layer_normalization"}, "gain", true
			case "attention.output.LayerNorm.bias":
				return []string{layerScope, "norm1", "layer_normalization"}, "offset", true

			case "intermediate.dense.weight":
				return []string{layerScope, "ff1", "dense"}, "weights", true
			case "intermediate.dense.bias":
				return []string{layerScope, "ff1", "dense"}, "biases", true
			case "output.dense.weight":
				return []string{layerScope, "ff2", "dense"}, "weights", true
			case "output.dense.bias":
				return []string{layerScope, "ff2", "dense"}, "biases", true
			case "output.LayerNorm.weight":
				return []string{layerScope, "norm2", "layer_normalization"}, "gain", true
			case "output.LayerNorm.bias":
				return []string{layerScope, "norm2", "layer_normalization"}, "offset", true
			}
		}
	}

	if safetensorsName == "embed_tokens.weight" {
		return []string{"token_embed"}, "embeddings", true
	}
	if safetensorsName == "embed_tokens_per_layer.weight" {
		return []string{"token_embed_per_layer"}, "embeddings", true
	}
	if safetensorsName == "per_layer_model_projection.weight" {
		return []string{"per_layer_model_projection", "dense"}, "weights", true
	}
	if safetensorsName == "per_layer_projection_norm.weight" {
		return []string{"per_layer_projection_norm", "rms_norm"}, "scale", true
	}
	if safetensorsName == "norm.weight" || safetensorsName == "norm_f.weight" {
		return []string{"final_norm", "rms_norm"}, "scale", true
	}
	if safetensorsName == "lm_head.weight" {
		return []string{"output", "dense"}, "weights", true
	}

	// Dory2.0 top-level looped-transformer weights.
	switch safetensorsName {
	case "loop_conditioner.mlp.0.weight":
		return []string{"loop_conditioner", "mlp_0", "dense"}, "weights", true
	case "loop_conditioner.mlp.0.bias":
		return []string{"loop_conditioner", "mlp_0", "dense"}, "biases", true
	case "loop_conditioner.mlp.2.weight":
		return []string{"loop_conditioner", "mlp_2", "dense"}, "weights", true
	case "loop_conditioner.mlp.2.bias":
		return []string{"loop_conditioner", "mlp_2", "dense"}, "biases", true
	case "loop_seam.entry_norm.weight":
		return []string{"loop_seam", "entry_norm", "rms_norm"}, "scale", true
	case "loop_seam.entry_gamma.weight":
		return []string{"loop_seam", "entry_gamma", "dense"}, "weights", true
	case "loop_seam.entry_gamma.bias":
		return []string{"loop_seam", "entry_gamma", "dense"}, "biases", true
	case "loop_seam.entry_beta.weight":
		return []string{"loop_seam", "entry_beta", "dense"}, "weights", true
	case "loop_seam.entry_beta.bias":
		return []string{"loop_seam", "entry_beta", "dense"}, "biases", true
	case "loop_seam.exit_gate.weight":
		return []string{"loop_seam", "exit_gate", "dense"}, "weights", true
	case "loop_seam.exit_gate.bias":
		return []string{"loop_seam", "exit_gate", "dense"}, "biases", true
	case "loop_seam.input_mix.weight":
		return []string{"loop_seam", "input_mix", "dense"}, "weights", true
	case "loop_seam.input_mix.bias":
		return []string{"loop_seam", "input_mix", "dense"}, "biases", true
	case "state_update.proj.weight":
		return []string{"state_update", "proj", "dense"}, "weights", true
	case "state_update.proj.bias":
		return []string{"state_update", "proj", "dense"}, "biases", true
	case "state_update.base_alpha_raw":
		return []string{"state_update"}, "base_alpha_raw", true
	}

	var layerNum int
	var component, sub1, sub2 string

	// Parse layer-specific components
	if n, err := fmt.Sscanf(safetensorsName, "layers.%d.%s", &layerNum, &component); n == 2 && err == nil {
		layerScope := fmt.Sprintf("layer_%d", layerNum)

		switch component {
		case "input_layernorm.weight", "norm.weight":
			return []string{layerScope, "input_norm", "rms_norm"}, "scale", true
		case "post_attention_layernorm.weight":
			return []string{layerScope, "post_attention_norm", "rms_norm"}, "scale", true
		case "pre_feedforward_layernorm.weight":
			return []string{layerScope, "pre_feedforward_norm", "rms_norm"}, "scale", true
		case "post_feedforward_layernorm.weight":
			return []string{layerScope, "post_feedforward_norm", "rms_norm"}, "scale", true
		case "per_layer_input_gate.weight":
			return []string{layerScope, "per_layer_input_gate", "dense"}, "weights", true
		case "per_layer_projection.weight":
			return []string{layerScope, "per_layer_projection", "dense"}, "weights", true
		case "post_per_layer_input_norm.weight":
			return []string{layerScope, "post_per_layer_input_norm", "rms_norm"}, "scale", true
		case "layer_scalar":
			return []string{layerScope}, "layer_scalar", true
		}
	}

	// Parse attention blocks
	if n, err := fmt.Sscanf(safetensorsName, "layers.%d.self_attn.%s", &layerNum, &sub1); n == 2 && err == nil {
		layerScope := fmt.Sprintf("layer_%d", layerNum)
		switch sub1 {
		case "q_proj.weight":
			return []string{layerScope, "self_attn", "MultiHeadAttention", "query", "dense"}, "weights", true
		case "k_proj.weight":
			return []string{layerScope, "self_attn", "MultiHeadAttention", "key", "dense"}, "weights", true
		case "v_proj.weight":
			return []string{layerScope, "self_attn", "MultiHeadAttention", "value", "dense"}, "weights", true
		case "o_proj.weight":
			return []string{layerScope, "self_attn", "MultiHeadAttention", "output", "dense"}, "weights", true
		case "gate_proj.weight":
			return []string{layerScope, "self_attn", "MultiHeadAttention", "gate", "dense"}, "weights", true
		case "q_norm.weight":
			return []string{layerScope, "self_attn", "MultiHeadAttention", "query", "rms_norm"}, "scale", true
		case "k_norm.weight":
			return []string{layerScope, "self_attn", "MultiHeadAttention", "key", "rms_norm"}, "scale", true
		}
	}

	// Parse linear attention blocks (e.g., Qwen3.5 Gated DeltaNet)
	if n, err := fmt.Sscanf(safetensorsName, "layers.%d.linear_attn.%s", &layerNum, &sub1); n == 2 && err == nil {
		layerScope := fmt.Sprintf("layer_%d", layerNum)
		switch sub1 {
		case "in_proj_qkv.weight":
			return []string{layerScope, "linear_attn", "in_proj_qkv", "dense"}, "weights", true
		case "in_proj_z.weight":
			return []string{layerScope, "linear_attn", "in_proj_z", "dense"}, "weights", true
		case "in_proj_b.weight":
			return []string{layerScope, "linear_attn", "in_proj_b", "dense"}, "weights", true
		case "in_proj_a.weight":
			return []string{layerScope, "linear_attn", "in_proj_a", "dense"}, "weights", true
		case "out_proj.weight":
			return []string{layerScope, "linear_attn", "out_proj", "dense"}, "weights", true
		case "conv1d.weight":
			return []string{layerScope, "linear_attn"}, "conv1d_weight", true
		case "A_log":
			return []string{layerScope, "linear_attn"}, "A_log", true
		case "dt_bias":
			return []string{layerScope, "linear_attn"}, "dt_bias", true
		case "norm.weight":
			return []string{layerScope, "linear_attn", "norm"}, "weight", true
		}
	}

	// Parse Dory2.0 per-layer loop conditioning weights.
	if n, err := fmt.Sscanf(safetensorsName, "layers.%d.loop_conditioning.%s", &layerNum, &sub1); n == 2 && err == nil {
		layerScope := fmt.Sprintf("layer_%d", layerNum)
		switch sub1 {
		case "gamma_head.weight":
			return []string{layerScope, "loop_conditioning", "gamma_head", "dense"}, "weights", true
		case "gamma_head.bias":
			return []string{layerScope, "loop_conditioning", "gamma_head", "dense"}, "biases", true
		case "beta_head.weight":
			return []string{layerScope, "loop_conditioning", "beta_head", "dense"}, "weights", true
		case "beta_head.bias":
			return []string{layerScope, "loop_conditioning", "beta_head", "dense"}, "biases", true
		case "gate_head.weight":
			return []string{layerScope, "loop_conditioning", "gate_head", "dense"}, "weights", true
		case "gate_head.bias":
			return []string{layerScope, "loop_conditioning", "gate_head", "dense"}, "biases", true
		case "adapter_gate.weight":
			return []string{layerScope, "loop_conditioning", "adapter_gate", "dense"}, "weights", true
		case "adapter_gate.bias":
			return []string{layerScope, "loop_conditioning", "adapter_gate", "dense"}, "biases", true
		case "up_proj.weight":
			return []string{layerScope, "loop_conditioning", "up_proj", "dense"}, "weights", true
		case "down_proj.weight":
			return []string{layerScope, "loop_conditioning", "down_proj", "dense"}, "weights", true
		}
	}

	// Parse Dory2.0 per-layer mixer weights (linear_attention GDP, full_attention NoPE GQA, or mlp).
	if n, err := fmt.Sscanf(safetensorsName, "layers.%d.mixer.%s", &layerNum, &sub1); n == 2 && err == nil {
		layerScope := fmt.Sprintf("layer_%d", layerNum)
		layerType := ""
		if layerNum >= 0 && layerNum < len(layerTypes) {
			layerType = layerTypes[layerNum]
		}
		switch sub1 {
		case "up_proj.weight":
			return []string{layerScope, "mlp", "up_proj", "dense"}, "weights", true
		case "down_proj.weight":
			return []string{layerScope, "mlp", "down_proj", "dense"}, "weights", true
		case "o_proj.weight":
			return []string{layerScope, "self_attn", "MultiHeadAttention", "output", "dense"}, "weights", true
		case "z_proj.weight":
			return []string{layerScope, "linear_attn", "z_proj", "dense"}, "weights", true
		case "b_proj.weight":
			return []string{layerScope, "linear_attn", "b_proj", "dense"}, "weights", true
		case "a_proj.weight":
			return []string{layerScope, "linear_attn", "a_proj", "dense"}, "weights", true
		case "out_proj.weight":
			return []string{layerScope, "linear_attn", "out_proj", "dense"}, "weights", true
		case "conv1d.weight":
			return []string{layerScope, "linear_attn"}, "conv1d_weight", true
		case "A_log":
			return []string{layerScope, "linear_attn"}, "A_log", true
		case "dt_bias":
			return []string{layerScope, "linear_attn"}, "dt_bias", true
		case "norm.weight":
			return []string{layerScope, "linear_attn", "norm"}, "weight", true
		case "q_proj.weight":
			if layerType == "full_attention" {
				return []string{layerScope, "self_attn", "MultiHeadAttention", "query", "dense"}, "weights", true
			}
			return []string{layerScope, "linear_attn", "q_proj", "dense"}, "weights", true
		case "k_proj.weight":
			if layerType == "full_attention" {
				return []string{layerScope, "self_attn", "MultiHeadAttention", "key", "dense"}, "weights", true
			}
			return []string{layerScope, "linear_attn", "k_proj", "dense"}, "weights", true
		case "v_proj.weight":
			if layerType == "full_attention" {
				return []string{layerScope, "self_attn", "MultiHeadAttention", "value", "dense"}, "weights", true
			}
			return []string{layerScope, "linear_attn", "v_proj", "dense"}, "weights", true
		}
	}

	// Parse MLP blocks
	if n, err := fmt.Sscanf(safetensorsName, "layers.%d.mlp.%s", &layerNum, &sub2); n == 2 && err == nil {
		layerScope := fmt.Sprintf("layer_%d", layerNum)
		switch sub2 {
		case "gate_proj.weight":
			return []string{layerScope, "mlp", "gate_proj", "dense"}, "weights", true
		case "up_proj.weight":
			return []string{layerScope, "mlp", "up_proj", "dense"}, "weights", true
		case "down_proj.weight":
			return []string{layerScope, "mlp", "down_proj", "dense"}, "weights", true
		}
	}

	return nil, "", false
}

// SetTokenizer sets the tokenizer of the Model.
func (m *Model) SetTokenizer(tok tokenizers.Tokenizer) {
	m.tokenizer = tok
}

// GetTokenizer returns the tokenizer for the model if it exists, or if it hasn't been set yet, attempts to create the default tokenizer for the repo.
func (m *Model) GetTokenizer() (tokenizers.Tokenizer, error) {
	if m.tokenizer != nil {
		return m.tokenizer, nil
	}
	var err error
	m.tokenizer, err = tokenizers.New(m.Repo)
	if err != nil && m.isGGUF {
		var ggufErr error
		m.tokenizer, ggufErr = m.loadGGUFTokenizer()
		if ggufErr == nil {
			return m.tokenizer, nil
		}
	}
	return m.tokenizer, err
}

// ChatTemplate returns the raw Jinja chat template string for the model.
// It checks repository files ("chat_template.jinja", then "tokenizer_config.json") via
// tokenizers.ReadChatTemplate, and falls back to the embedded "tokenizer.chat_template"
// metadata key for self-contained GGUF models.
//
// Returns tokenizers.ErrNoChatTemplate if no chat template is available.
func (m *Model) ChatTemplate() (string, error) {
	if tmpl, err := tokenizers.ReadChatTemplate(m.Repo); err == nil {
		return tmpl, nil
	}
	if m.isGGUF {
		if err := m.ensureGGUFHeader(); err != nil {
			return "", err
		}
		if m.parsedGGUF != nil {
			if kv, ok := m.parsedGGUF.GetKeyValue("tokenizer.chat_template"); ok {
				if tmpl := kv.String(); strings.TrimSpace(tmpl) != "" {
					return tmpl, nil
				}
			}
		}
	}
	return "", tokenizers.ErrNoChatTemplate
}

// DefaultSystemPrompt performs a best-effort extraction of the model's default system
// prompt from its chat template (from "chat_template.jinja", "tokenizer_config.json",
// or embedded GGUF "tokenizer.chat_template" metadata).
//
// Returns:
//   - ("", tokenizers.ErrNoChatTemplate) if the model has no chat template.
//   - ("", nil) if the template does not define a default system prompt.
//   - (prompt, nil) if a default system prompt was extracted.
//   - ("", tokenizers.ErrUnsupportedChatTemplate) if the template uses custom Jinja logic
//     that cannot be safely interpreted.
func (m *Model) DefaultSystemPrompt(opts ...tokenizers.DefaultSystemPromptOptions) (string, error) {
	tmpl, err := m.ChatTemplate()
	if err != nil {
		return "", err
	}
	return tokenizers.ExtractDefaultSystemPrompt(tmpl, opts...)
}

// BuildPrompt builds the full sentence prompt, based on a promptName, an index to the
// list of prompts in the SentenceTransformerConfig.
// If the code is not found, it attempts to use the default one. If a default one is
// not defined, it returns the original sentence.
func (m *Model) BuildPrompt(sentence, promptName string) string {
	if m.SentenceTransformerConfig == nil || m.SentenceTransformerConfig.Prompts == nil {
		return sentence
	}
	if promptName == "" {
		promptName = m.SentenceTransformerConfig.DefaultPromptName
	}
	if promptName == "" {
		return sentence
	}
	if taskPrompt, ok := m.SentenceTransformerConfig.Prompts[promptName]; ok {
		return taskPrompt + sentence
	}
	return sentence
}

// BuildQueryPrompt builds the full query prompt, based on a promptName.
// It's exactly like BuildPrompt but if a default prompt doesn't exist it uses
// "Instruct: Given a query, retrieve documents that answer the query \nQuery: " as
// a prompt prefix.
func (m *Model) BuildQueryPrompt(query, promptName string) string {
	if m.SentenceTransformerConfig == nil || m.SentenceTransformerConfig.Prompts == nil {
		return query
	}
	var prompt string
	if promptName == "" {
		promptName = m.SentenceTransformerConfig.DefaultPromptName
	}
	if promptName != "" {
		prompt = m.SentenceTransformerConfig.Prompts[promptName]
	}
	if prompt == "" {
		return query
	}
	return prompt + query
}

// RegisteredPromptTasks returns a list of all task codes for which prompts are registered.
func (m *Model) RegisteredPromptTasks() []string {
	if m.SentenceTransformerConfig == nil || m.SentenceTransformerConfig.Prompts == nil {
		return nil
	}
	return xslices.SortedKeys(m.SentenceTransformerConfig.Prompts)
}

// GetTaskPrompt returns the prompt string for the given task code.
// Returns an empty string if the task code is not found or no prompts are registered.
func (m *Model) GetTaskPrompt(taskCode string) string {
	if m.SentenceTransformerConfig == nil || m.SentenceTransformerConfig.Prompts == nil {
		return ""
	}
	if taskCode == "" {
		taskCode = m.SentenceTransformerConfig.DefaultPromptName
	}
	if taskCode == "" {
		return ""
	}
	if promptStr, ok := m.SentenceTransformerConfig.Prompts[taskCode]; ok {
		return promptStr
	}
	return ""
}

// KVCacheConfig returns the KVCache configuration struct for the model.
// The user can modify this configuration as needed.
//
// Standard HuggingFace causal/sliding-window transformers do not use StreamingLLM
// attention sinks (SinkPositions=0) and project keys/values in BSHD layout, so this
// configures LayoutBSHD (eliminating full-cache transposes on GQA models) and
// SinkPositions=0 (enabling zero-copy WithSeqLens decode attention).
func (m *Model) KVCacheConfig() *mltransformer.KVCache {
	if m.KVCache == nil {
		m.KVCache = defaultKVCache()
	}
	if m.kvCacheDType != dtypes.InvalidDType {
		m.KVCache.WithDType(m.kvCacheDType)
	}
	return m.KVCache
}
