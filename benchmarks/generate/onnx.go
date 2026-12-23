package main

import (
	"encoding/json"
	"fmt"
	"path"
	"path/filepath"
	"strings"
	"time"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/compute/support"
	"github.com/gomlx/compute/support/humanize"
	"github.com/gomlx/go-huggingface/hub"
	"github.com/gomlx/go-huggingface/tokenizers"
	tapi "github.com/gomlx/go-huggingface/tokenizers/api"
	. "github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/core/tensors"
	"github.com/gomlx/gomlx/ml/layers"
	"github.com/gomlx/gomlx/ml/model"
	"github.com/gomlx/gomlx/ml/zoo/transformer/generate/sample"
	"github.com/gomlx/onnx-gomlx/onnx"
	"github.com/gomlx/onnx-gomlx/onnx/parser"
)

// intOrInts unmarshals a JSON field that may be either a single int or an array of ints
// (e.g. eos_token_id in genai_config.json).
type intOrInts []int

func (v *intOrInts) UnmarshalJSON(data []byte) error {
	if string(data) == "null" {
		*v = nil
		return nil
	}
	var single int
	if err := json.Unmarshal(data, &single); err == nil {
		*v = []int{single}
		return nil
	}
	var list []int
	if err := json.Unmarshal(data, &list); err != nil {
		return err
	}
	*v = list
	return nil
}

// genAIConfig represents ONNX Runtime GenAI's genai_config.json schema.
type genAIConfig struct {
	Model struct {
		Type          string    `json:"type"`
		VocabSize     int       `json:"vocab_size"`
		ContextLength int       `json:"context_length"`
		BOSTokenID    int       `json:"bos_token_id"`
		EOSTokenID    intOrInts `json:"eos_token_id"`
		PadTokenID    int       `json:"pad_token_id"`
		Decoder       struct {
			SessionOptions struct {
				ProviderOptions []map[string]map[string]string `json:"provider_options"`
			} `json:"session_options"`
			Filename          string `json:"filename"`
			HeadSize          int    `json:"head_size"`
			HiddenSize        int    `json:"hidden_size"`
			NumAttentionHeads int    `json:"num_attention_heads"`
			NumHiddenLayers   int    `json:"num_hidden_layers"`
			NumKeyValueHeads  int    `json:"num_key_value_heads"`
			Inputs            struct {
				InputIDs       string `json:"input_ids"`
				AttentionMask  string `json:"attention_mask"`
				PositionIDs    string `json:"position_ids"`
				PastKeyNames   string `json:"past_key_names"`
				PastValueNames string `json:"past_value_names"`
			} `json:"inputs"`
			Outputs struct {
				Logits            string `json:"logits"`
				PresentKeyNames   string `json:"present_key_names"`
				PresentValueNames string `json:"present_value_names"`
			} `json:"outputs"`
		} `json:"decoder"`
	} `json:"model"`
	Search struct {
		PastPresentShareBuffer bool `json:"past_present_share_buffer"`
	} `json:"search"`
}

// onnxModelState holds a loaded ONNX causal LM and its resolved input/output KV-cache layout.
type onnxModelState struct {
	model     onnx.Model
	genaiCfg  *genAIConfig
	onnxFile  string

	inputIDsName  string
	inputIDsDType dtypes.DType
	attnMaskName  string
	attnMaskDType dtypes.DType
	posIDsName    string
	posIDsDType   dtypes.DType

	logitsName        string
	logitsDType       dtypes.DType
	vocabSize         int
	numLayers         int
	kvHeads          int
	headDim          int
	kvDType          dtypes.DType
	pastKeyNames     []string
	pastValueNames   []string
	presentKeyNames  []string
	presentValueNames []string
	requestedOutputs []string
	shareBuffer      bool
}

func (s *onnxModelState) close() {
	if s.model != nil {
		_ = s.model.Close()
	}
}

func repoHasSafetensorsOrGGUF(repo *hub.Repo) bool {
	for filename, err := range repo.IterFileNames() {
		if err != nil {
			continue
		}
		ext := strings.ToLower(filepath.Ext(filename))
		if ext == ".safetensors" || ext == ".gguf" {
			return true
		}
	}
	return false
}

func findONNXFile(repo *hub.Repo) (string, bool) {
	for _, preferred := range []string{"model.onnx", "onnx/model.onnx"} {
		if repo.HasFile(preferred) {
			return preferred, true
		}
	}
	for filename, err := range repo.IterFileNames() {
		if err != nil {
			continue
		}
		if strings.ToLower(filepath.Ext(filename)) == ".onnx" {
			return filename, true
		}
	}
	return "", false
}

func shouldLoadONNX(repo *hub.Repo) bool {
	if repoHasSafetensorsOrGGUF(repo) {
		return false
	}
	if repo.HasFile("genai_config.json") {
		return true
	}
	_, ok := findONNXFile(repo)
	return ok
}

func loadGenAIConfig(repo *hub.Repo) (*genAIConfig, error) {
	if !repo.HasFile("genai_config.json") {
		return nil, nil
	}
	data, err := repo.ReadFile("genai_config.json")
	if err != nil {
		return nil, fmt.Errorf("reading genai_config.json: %w", err)
	}
	var cfg genAIConfig
	if err := json.Unmarshal(data, &cfg); err != nil {
		return nil, fmt.Errorf("parsing genai_config.json: %w", err)
	}
	return &cfg, nil
}

// downloadONNXWithExternalData downloads the .onnx file and any sibling external data files
// (such as model.onnx.data or model.onnx_data) into the repo snapshot directory.
func downloadONNXWithExternalData(repo *hub.Repo, onnxFile string) (string, error) {
	onnxDir := path.Dir(onnxFile)
	onnxBase := path.Base(onnxFile)
	toFetch := []string{onnxFile}
	for filename, err := range repo.IterFileNames() {
		if err != nil || filename == onnxFile {
			continue
		}
		if path.Dir(filename) != onnxDir {
			continue
		}
		base := path.Base(filename)
		if strings.HasPrefix(base, onnxBase+".data") ||
			strings.HasPrefix(base, onnxBase+"_data") ||
			strings.HasSuffix(base, ".onnx.data") ||
			strings.HasSuffix(base, ".onnx_data") {
			toFetch = append(toFetch, filename)
		}
	}
	if len(toFetch) > 1 {
		if err := repo.FetchFiles(toFetch...); err != nil {
			return "", fmt.Errorf("downloading ONNX model files %v: %w", toFetch, err)
		}
	}
	localPath, err := repo.DownloadFile(onnxFile)
	if err != nil {
		return "", fmt.Errorf("downloading %q: %w", onnxFile, err)
	}
	return localPath, nil
}

func parseONNXModelState(onnxModel onnx.Model, genaiCfg *genAIConfig, onnxFile string) (*onnxModelState, error) {
	inNames, inShapes := onnxModel.Inputs()
	outNames, outShapes := onnxModel.Outputs()

	inMap := make(map[string]shapes.Shape, len(inNames))
	for i, name := range inNames {
		inMap[name] = inShapes[i]
	}
	outMap := make(map[string]shapes.Shape, len(outNames))
	for i, name := range outNames {
		outMap[name] = outShapes[i]
	}

	st := &onnxModelState{
		model:        onnxModel,
		genaiCfg:     genaiCfg,
		onnxFile:     onnxFile,
		inputIDsName: "input_ids",
		attnMaskName: "attention_mask",
		logitsName:   "logits",
	}

	pastKeyPattern := "past_key_values.%d.key"
	pastValPattern := "past_key_values.%d.value"
	presentKeyPattern := "present.%d.key"
	presentValPattern := "present.%d.value"

	if genaiCfg != nil {
		dec := genaiCfg.Model.Decoder
		if dec.Inputs.InputIDs != "" {
			st.inputIDsName = dec.Inputs.InputIDs
		}
		if dec.Inputs.AttentionMask != "" {
			st.attnMaskName = dec.Inputs.AttentionMask
		}
		if dec.Inputs.PositionIDs != "" {
			st.posIDsName = dec.Inputs.PositionIDs
		}
		if dec.Inputs.PastKeyNames != "" {
			pastKeyPattern = dec.Inputs.PastKeyNames
		}
		if dec.Inputs.PastValueNames != "" {
			pastValPattern = dec.Inputs.PastValueNames
		}
		if dec.Outputs.Logits != "" {
			st.logitsName = dec.Outputs.Logits
		}
		if dec.Outputs.PresentKeyNames != "" {
			presentKeyPattern = dec.Outputs.PresentKeyNames
		}
		if dec.Outputs.PresentValueNames != "" {
			presentValPattern = dec.Outputs.PresentValueNames
		}
		st.numLayers = dec.NumHiddenLayers
		st.kvHeads = dec.NumKeyValueHeads
		st.headDim = dec.HeadSize
		st.vocabSize = genaiCfg.Model.VocabSize
		st.shareBuffer = genaiCfg.Search.PastPresentShareBuffer
	}

	if sh, ok := inMap[st.inputIDsName]; ok {
		st.inputIDsDType = sh.DType
	} else {
		return nil, fmt.Errorf("ONNX model missing expected input %q (available: %v)", st.inputIDsName, inNames)
	}
	if sh, ok := inMap[st.attnMaskName]; ok {
		st.attnMaskDType = sh.DType
	} else {
		st.attnMaskName = ""
	}
	if st.posIDsName == "" {
		if _, ok := inMap["position_ids"]; ok {
			st.posIDsName = "position_ids"
		}
	}
	if st.posIDsName != "" {
		if sh, ok := inMap[st.posIDsName]; ok {
			st.posIDsDType = sh.DType
		} else {
			st.posIDsName = ""
		}
	}
	if sh, ok := outMap[st.logitsName]; ok {
		st.logitsDType = sh.DType
		if st.vocabSize == 0 && sh.Rank() == 3 && sh.Dimensions[2] > 0 {
			st.vocabSize = sh.Dimensions[2]
		}
	} else if len(outNames) > 0 {
		st.logitsName = outNames[0]
		st.logitsDType = outShapes[0].DType
		if st.vocabSize == 0 && outShapes[0].Rank() == 3 && outShapes[0].Dimensions[2] > 0 {
			st.vocabSize = outShapes[0].Dimensions[2]
		}
	} else {
		return nil, fmt.Errorf("ONNX model has no outputs")
	}

	// Discover KV layers if not provided by genai_config.json.
	if st.numLayers == 0 {
		for layer := 0; ; layer++ {
			if _, ok := inMap[fmt.Sprintf(pastKeyPattern, layer)]; !ok {
				break
			}
			st.numLayers = layer + 1
		}
	}

	if st.numLayers > 0 {
		st.pastKeyNames = make([]string, st.numLayers)
		st.pastValueNames = make([]string, st.numLayers)
		st.presentKeyNames = make([]string, st.numLayers)
		st.presentValueNames = make([]string, st.numLayers)
		for i := range st.numLayers {
			pk := fmt.Sprintf(pastKeyPattern, i)
			pv := fmt.Sprintf(pastValPattern, i)
			shK, okK := inMap[pk]
			_, okV := inMap[pv]
			if !okK || !okV {
				return nil, fmt.Errorf("ONNX model missing KV cache inputs %q / %q", pk, pv)
			}
			st.pastKeyNames[i] = pk
			st.pastValueNames[i] = pv
			if i == 0 {
				st.kvDType = shK.DType
				if shK.Rank() == 4 {
					if st.kvHeads == 0 && shK.Dimensions[1] > 0 {
						st.kvHeads = shK.Dimensions[1]
					}
					if st.headDim == 0 && shK.Dimensions[3] > 0 {
						st.headDim = shK.Dimensions[3]
					}
				}
			}

			presK := fmt.Sprintf(presentKeyPattern, i)
			presV := fmt.Sprintf(presentValPattern, i)
			if _, ok := outMap[presK]; !ok {
				altK := fmt.Sprintf("present_key_values.%d.key", i)
				if _, ok := outMap[altK]; ok {
					presK = altK
				}
			}
			if _, ok := outMap[presV]; !ok {
				altV := fmt.Sprintf("present_key_values.%d.value", i)
				if _, ok := outMap[altV]; ok {
					presV = altV
				}
			}
			if _, okK := outMap[presK]; !okK {
				return nil, fmt.Errorf("ONNX model missing KV cache output %q", presK)
			}
			if _, okV := outMap[presV]; !okV {
				return nil, fmt.Errorf("ONNX model missing KV cache output %q", presV)
			}
			st.presentKeyNames[i] = presK
			st.presentValueNames[i] = presV
		}
	}

	st.requestedOutputs = make([]string, 0, 1+2*st.numLayers)
	st.requestedOutputs = append(st.requestedOutputs, st.logitsName)
	for i := range st.numLayers {
		st.requestedOutputs = append(st.requestedOutputs, st.presentKeyNames[i], st.presentValueNames[i])
	}

	return st, nil
}

func (s *onnxModelState) description() string {
	var parts []string
	if s.genaiCfg != nil {
		m := s.genaiCfg.Model
		d := m.Decoder
		parts = append(parts,
			fmt.Sprintf("Format: ONNX (%s, genai_config.json)", s.onnxFile),
			fmt.Sprintf("Model type: %s, vocab=%d, context_length=%d", m.Type, m.VocabSize, m.ContextLength),
			fmt.Sprintf("Layers: %d, hidden=%d, heads=%d, kv_heads=%d, head_dim=%d, kv_dtype=%s",
				d.NumHiddenLayers, d.HiddenSize, d.NumAttentionHeads, d.NumKeyValueHeads, d.HeadSize, s.kvDType),
		)
	} else {
		parts = append(parts,
			fmt.Sprintf("Format: ONNX (%s)", s.onnxFile),
			fmt.Sprintf("Layers: %d, kv_heads=%d, head_dim=%d, kv_dtype=%s",
				s.numLayers, s.kvHeads, s.headDim, s.kvDType),
		)
	}
	parts = append(parts, fmt.Sprintf("KV cache: past_present_share_buffer=%t", s.shareBuffer))
	return strings.Join(parts, "\n\t")
}

func (s *onnxModelState) initKVTensors(cacheCap int) []*tensors.Tensor {
	kv := make([]*tensors.Tensor, 2*s.numLayers)
	seqLen := 0
	if s.shareBuffer {
		seqLen = cacheCap
	}
	sh := shapes.Make(s.kvDType, 1, s.kvHeads, seqLen, s.headDim)
	for i := range kv {
		kv[i] = tensors.FromShape(sh)
	}
	return kv
}

func (s *onnxModelState) growKVTensors(backend compute.Backend, cur []*tensors.Tensor, neededLen int) ([]*tensors.Tensor, bool, error) {
	if !s.shareBuffer || len(cur) == 0 {
		return cur, false, nil
	}
	curCap := cur[0].Shape().Dimensions[2]
	if neededLen <= curCap {
		return cur, false, nil
	}
	newCap := max(curCap*2, neededLen)
	padAfter := newCap - curCap

	padExec, err := model.NewExec(backend, model.NewStore(), func(_ *model.Scope, x *Node) *Node {
		g := x.Graph()
		return Pad(x, ScalarZero(g, x.DType()), PadAxis{}, PadAxis{}, PadAxis{End: padAfter}, PadAxis{})
	})
	if err != nil {
		return cur, false, err
	}
	defer padExec.Finalize()

	grown := make([]*tensors.Tensor, len(cur))
	for i, t := range cur {
		outs, err := padExec.Call(t)
		if err != nil {
			for j := 0; j < i; j++ {
				grown[j].FinalizeAll()
			}
			return cur, false, err
		}
		grown[i] = outs[0]
		t.FinalizeAll()
	}
	return grown, true, nil
}

func (s *onnxModelState) buildPromptGraph(scope *model.Scope, inputs []*Node, useDynamic bool) []*Node {
	tokens := inputs[0]
	var seqLenNode *Node
	var kvInputs []*Node
	if useDynamic {
		kvInputs = inputs[1:]
	} else {
		seqLenNode = inputs[1]
		kvInputs = inputs[2:]
	}

	g := tokens.Graph()
	scope.SetTraining(g, false)

	onnxInputs := make(map[string]*Node, 3+len(kvInputs))
	onnxInputs[s.inputIDsName] = ConvertDType(tokens, s.inputIDsDType)

	if s.attnMaskName != "" {
		if s.shareBuffer && len(kvInputs) > 0 {
			cacheCap := kvInputs[0].Shape().Dimensions[2]
			idx := Iota(g, shapes.Make(dtypes.Int32, cacheCap), 0)
			var validLen *Node
			if tokens.Shape().Dimensions[1] == shapes.DynamicDim {
				validLen = ConvertDType(DimensionSize(tokens, 1), dtypes.Int32)
			} else {
				// Use bucketLen so seqlens_k + 1 - qSeqLen == 0 (startPos = 0).
				validLen = Scalar(g, dtypes.Int32, int32(tokens.Shape().Dimensions[1]))
			}
			mask := ConvertDType(LessThan(idx, validLen), s.attnMaskDType)
			onnxInputs[s.attnMaskName] = ExpandDims(mask, 0)
		} else {
			onnxInputs[s.attnMaskName] = OnesLike(ConvertDType(tokens, s.attnMaskDType))
		}
	}

	if s.posIDsName != "" {
		if tokens.Shape().IsDynamic() {
			onnxInputs[s.posIDsName] = DynamicIota(g, s.posIDsDType, 1, DimensionSpecFor(tokens, 0), DimensionSpecFor(tokens, 1))
		} else {
			onnxInputs[s.posIDsName] = Iota(g, shapes.Make(s.posIDsDType, tokens.Shape().Dimensions[0], tokens.Shape().Dimensions[1]), 1)
		}
	}

	for i := range s.numLayers {
		onnxInputs[s.pastKeyNames[i]] = kvInputs[2*i]
		onnxInputs[s.pastValueNames[i]] = kvInputs[2*i+1]
	}

	outs := s.model.CallGraph(scope, g, onnxInputs, s.requestedOutputs...)
	logits := outs[0]

	var lastLogits *Node
	if useDynamic && logits.Shape().Dimensions[1] == shapes.DynamicDim {
		seqLen := DimensionSize(logits, 1)
		lastIdx := SubScalar(seqLen, 1)
		flat := DynamicReshape(logits, DimensionSpecFor(logits, 1), StaticDim(logits.Shape().Dimensions[2]))
		lastLogits = ExpandDims(Gather(flat, lastIdx), 0)
	} else if !useDynamic && seqLenNode != nil {
		lastIdx := SubScalar(seqLenNode, 1)
		flat := Reshape(logits, logits.Shape().Dimensions[1], logits.Shape().Dimensions[2])
		lastLogits = ExpandDims(Gather(flat, lastIdx), 0)
	} else {
		lastLogits = Squeeze(Slice(logits, AxisRange(), AxisElem(-1), AxisRange()), 1)
	}

	nextToken := sample.SampleWithStrategy(scope, lastLogits, sample.StrategyGreedy, 0, 0, 0)
	res := make([]*Node, 1+len(outs)-1)
	res[0] = nextToken
	copy(res[1:], outs[1:])
	return res
}

func (s *onnxModelState) buildDecodeGraph(scope *model.Scope, inputs []*Node) []*Node {
	token := inputs[0]
	positionNode := inputs[1]
	kvInputs := inputs[2:]

	g := token.Graph()
	scope.SetTraining(g, false)

	token2D := ExpandDims(token, -1) // [1, 1]
	onnxInputs := make(map[string]*Node, 3+len(kvInputs))
	onnxInputs[s.inputIDsName] = ConvertDType(token2D, s.inputIDsDType)

	if s.attnMaskName != "" {
		if s.shareBuffer && len(kvInputs) > 0 {
			cacheCap := kvInputs[0].Shape().Dimensions[2]
			idx := Iota(g, shapes.Make(dtypes.Int32, cacheCap), 0)
			mask := ConvertDType(LessOrEqual(idx, positionNode), s.attnMaskDType)
			onnxInputs[s.attnMaskName] = ExpandDims(mask, 0)
		} else if len(kvInputs) > 0 {
			pastLen := kvInputs[0].Shape().Dimensions[2]
			onnxInputs[s.attnMaskName] = Ones(g, shapes.Make(s.attnMaskDType, 1, pastLen+1))
		} else {
			onnxInputs[s.attnMaskName] = Ones(g, shapes.Make(s.attnMaskDType, 1, 1))
		}
	}

	if s.posIDsName != "" {
		onnxInputs[s.posIDsName] = Reshape(ConvertDType(positionNode, s.posIDsDType), 1, 1)
	}

	for i := range s.numLayers {
		onnxInputs[s.pastKeyNames[i]] = kvInputs[2*i]
		onnxInputs[s.pastValueNames[i]] = kvInputs[2*i+1]
	}

	outs := s.model.CallGraph(scope, g, onnxInputs, s.requestedOutputs...)
	lastLogits := Squeeze(outs[0], 1)
	nextToken := sample.SampleWithStrategy(scope, lastLogits, sample.StrategyGreedy, 0, 0, 0)
	res := make([]*Node, 1+len(outs)-1)
	res[0] = nextToken
	copy(res[1:], outs[1:])
	return res
}

func newONNXGeneratorRunner(backend compute.Backend, repo *hub.Repo, modelRepo string, refDate time.Time) (*generatorRunner, error) {
	fmt.Printf("- Loading ONNX model configurations... ")
	start := time.Now()
	genaiCfg, err := loadGenAIConfig(repo)
	if err != nil {
		return nil, err
	}
	var onnxFile string
	if genaiCfg != nil && genaiCfg.Model.Decoder.Filename != "" {
		onnxFile = genaiCfg.Model.Decoder.Filename
	} else {
		var ok bool
		onnxFile, ok = findONNXFile(repo)
		if !ok {
			return nil, fmt.Errorf("no .onnx model file found in repo %q", modelRepo)
		}
	}
	localPath, err := downloadONNXWithExternalData(repo, onnxFile)
	if err != nil {
		return nil, err
	}
	onnxModel, err := parser.ParseFile(localPath)
	if err != nil {
		return nil, fmt.Errorf("failed to parse ONNX model %q: %w", onnxFile, err)
	}
	onnxState, err := parseONNXModelState(onnxModel, genaiCfg, onnxFile)
	if err != nil {
		_ = onnxModel.Close()
		return nil, err
	}
	fmt.Printf("done (%s)\n", humanize.Duration(time.Since(start)))
	fmt.Printf("- Model description:\n\t%s\n", onnxState.description())

	store := model.NewStore()
	store.SetParams(map[string]any{
		layers.ParamQuantizedMatmul: true,
	})
	fmt.Printf("- Loading ONNX weights into store... ")
	start = time.Now()
	if err := onnxModel.VariablesToScope(store.RootScope()); err != nil {
		onnxState.close()
		return nil, fmt.Errorf("failed to load ONNX weights into store: %w", err)
	}
	fmt.Printf("done (%s, MaxRSS=%s)\n", humanize.Duration(time.Since(start)), humanize.Bytes(support.MaxRSS()))

	tokenizer, err := tokenizers.New(repo)
	if err != nil {
		onnxState.close()
		return nil, fmt.Errorf("failed to load tokenizer: %w", err)
	}

	stopTokens := make(map[int]bool)
	if eosTokenID, err := tokenizer.SpecialTokenID(tapi.TokEndOfSentence); err == nil {
		stopTokens[eosTokenID] = true
	}
	if genaiCfg != nil {
		for _, id := range genaiCfg.Model.EOSTokenID {
			if id >= 0 {
				stopTokens[id] = true
			}
		}
	}

	padTokenID := 0
	if padID, err := tokenizer.SpecialTokenID(tapi.TokPad); err == nil && padID >= 0 {
		padTokenID = padID
	} else if genaiCfg != nil && genaiCfg.Model.PadTokenID >= 0 {
		padTokenID = genaiCfg.Model.PadTokenID
	}

	tmpl := detectChatTemplate(tokenizer)
	if tmpl.stopToken != "" {
		if ttid, ok := tokenizer.(interface {
			TokenToID(token string) (int, bool)
		}); ok {
			if stopID, ok := ttid.TokenToID(tmpl.stopToken); ok {
				stopTokens[stopID] = true
			}
		}
	}

	sysPrompt := resolveSystemPrompt(*flagSystemPrompt, refDate, func(opts tokenizers.DefaultSystemPromptOptions) (string, error) {
		return tokenizers.DefaultSystemPrompt(repo, opts)
	})

	var prefixIDs, suffixIDs []int
	if fullPrefix := tmpl.fullPrefix(sysPrompt); fullPrefix != "" {
		prefixIDs = tokenizer.Encode(fullPrefix)
	}
	if tmpl.suffix != "" {
		suffixIDs = encodeWithoutSpecialTokens(tokenizer, tmpl.suffix)
	}

	fmt.Println()
	return &generatorRunner{
		backend:        backend,
		store:          store,
		onnxState:      onnxState,
		numKVHeads:     onnxState.kvHeads,
		headDim:        onnxState.headDim,
		dtype:          onnxState.kvDType,
		tokenizer:      tokenizer,
		compiledShapes: make(map[string]bool),
		template:       tmpl,
		systemPrompt:   sysPrompt,
		prefixIDs:      prefixIDs,
		suffixIDs:      suffixIDs,
		stopTokens:     stopTokens,
		padTokenID:     padTokenID,
	}, nil
}
