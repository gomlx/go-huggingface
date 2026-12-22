package main

import (
	"fmt"
	"runtime"
	"strings"
	"time"

	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/support"
	"github.com/gomlx/compute/support/humanize"
	"github.com/gomlx/go-huggingface/benchmarks/generate/internal/ort"
	"github.com/gomlx/go-huggingface/examples/dolly"
	"github.com/gomlx/go-huggingface/hub"
	"github.com/gomlx/go-huggingface/tokenizers"
	tapi "github.com/gomlx/go-huggingface/tokenizers/api"
	"github.com/gomlx/onnx-gomlx/onnx/parser"
)

type ortRunner struct {
	modelName  string
	ep         string
	version    string
	state      *onnxModelState
	session    *ort.Session
	cpuMem     *ort.MemoryInfo
	kvMem      *ort.MemoryInfo
	kvAlloc    *ort.Allocator
	cpuAlloc   *ort.Allocator
	kvElemType ort.ElemType
	logitsType ort.ElemType
	tokenizer    tokenizers.Tokenizer
	template     chatTemplate
	systemPrompt string
	prefixIDs    []int
	suffixIDs    []int
	stopTokens   map[int]bool
}

func newORTRunner(modelRepo, ep, libPath string, refDate time.Time) (*ortRunner, error) {
	if ep == "" {
		ep = "cuda"
	}
	ep = strings.ToLower(ep)

	version, err := ort.Init(libPath)
	if err != nil {
		return nil, fmt.Errorf("failed to initialize ONNX Runtime: %w", err)
	}
	fmt.Printf("- ONNX Runtime: v%s (EP=%s)\n", version, ep)

	fmt.Printf("- Loading ONNX repository %q for ORT... ", modelRepo)
	start := time.Now()
	repo := hub.New(modelRepo)
	if err := repo.DownloadInfo(false); err != nil {
		return nil, fmt.Errorf("failed to load repo %q: %w", modelRepo, err)
	}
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
	// Parse only the lightweight .onnx protobuf header to discover input/output names & dtypes.
	onnxMeta, err := parser.ParseFile(localPath)
	if err != nil {
		return nil, fmt.Errorf("failed to parse ONNX header %q: %w", onnxFile, err)
	}
	state, err := parseONNXModelState(onnxMeta, genaiCfg, onnxFile)
	_ = onnxMeta.Close()
	if err != nil {
		return nil, err
	}
	state.model = nil // not used by ORT runner
	fmt.Printf("done (%s)\n", humanize.Duration(time.Since(start)))

	// Extract CUDA provider options from genai_config.json if present.
	cudaOpts := make(map[string]string)
	if genaiCfg != nil {
		for _, po := range genaiCfg.Model.Decoder.SessionOptions.ProviderOptions {
			if cOpts, ok := po["cuda"]; ok {
				for k, v := range cOpts {
					cudaOpts[k] = v
				}
			}
		}
	}

	fmt.Printf("- Creating ORT session (%s, %s)... ", onnxFile, ep)
	start = time.Now()
	session, err := ort.NewSession(localPath, ep, cudaOpts)
	if err != nil {
		return nil, fmt.Errorf("failed to create ORT session: %w", err)
	}
	fmt.Printf("done (%s, MaxRSS=%s)\n", humanize.Duration(time.Since(start)), humanize.Bytes(support.MaxRSS()))

	cpuMem, err := ort.NewCPUMemoryInfo()
	if err != nil {
		session.Close()
		return nil, err
	}
	cpuAlloc, err := ort.DefaultAllocator()
	if err != nil {
		cpuMem.Close()
		session.Close()
		return nil, err
	}

	var kvMem *ort.MemoryInfo
	var kvAlloc *ort.Allocator
	if ep == "cuda" {
		kvMem, err = ort.NewCUDAMemoryInfo(0)
		if err != nil {
			cpuMem.Close()
			session.Close()
			return nil, err
		}
		kvAlloc, err = session.NewAllocator(kvMem)
		if err != nil {
			kvMem.Close()
			cpuMem.Close()
			session.Close()
			return nil, err
		}
	} else {
		kvMem = cpuMem
		kvAlloc = cpuAlloc
	}

	kvElemType, err := ort.ElemTypeFromDType(state.kvDType)
	if err != nil {
		if kvAlloc != cpuAlloc {
			kvAlloc.Close()
		}
		if kvMem != cpuMem {
			kvMem.Close()
		}
		cpuMem.Close()
		session.Close()
		return nil, err
	}
	logitsType, err := ort.ElemTypeFromDType(state.logitsDType)
	if err != nil {
		logitsType = ort.ElemFloat16
	}

	tokenizer, err := tokenizers.New(repo)
	if err != nil {
		if kvAlloc != cpuAlloc {
			kvAlloc.Close()
		}
		if kvMem != cpuMem {
			kvMem.Close()
		}
		cpuMem.Close()
		session.Close()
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

	return &ortRunner{
		modelName:    modelRepo,
		ep:           ep,
		version:      version,
		state:        state,
		session:      session,
		cpuMem:       cpuMem,
		kvMem:        kvMem,
		kvAlloc:      kvAlloc,
		cpuAlloc:     cpuAlloc,
		kvElemType:   kvElemType,
		logitsType:   logitsType,
		tokenizer:    tokenizer,
		template:     tmpl,
		systemPrompt: sysPrompt,
		prefixIDs:    prefixIDs,
		suffixIDs:    suffixIDs,
		stopTokens:   stopTokens,
	}, nil
}

func (r *ortRunner) close() {
	if r == nil {
		return
	}
	if r.kvAlloc != nil && r.kvAlloc != r.cpuAlloc {
		r.kvAlloc.Close()
	}
	if r.kvMem != nil && r.kvMem != r.cpuMem {
		r.kvMem.Close()
	}
	if r.cpuMem != nil {
		r.cpuMem.Close()
	}
	if r.session != nil {
		r.session.Close()
	}
}

func (r *ortRunner) encodePrompt(record dolly.Record, maxPromptTokens int) []int {
	var bodyIDs []int
	if len(r.prefixIDs) > 0 {
		bodyIDs = encodeWithoutSpecialTokens(r.tokenizer, formatUserPrompt(record))
	} else {
		bodyIDs = r.tokenizer.Encode(formatUserPrompt(record))
	}
	if maxPromptTokens > 0 {
		overhead := len(r.prefixIDs) + len(r.suffixIDs)
		maxBody := max(maxPromptTokens-overhead, 1)
		if len(bodyIDs) > maxBody {
			bodyIDs = bodyIDs[:maxBody]
		}
	}
	promptIDs := make([]int, 0, len(r.prefixIDs)+len(bodyIDs)+len(r.suffixIDs))
	promptIDs = append(promptIDs, r.prefixIDs...)
	promptIDs = append(promptIDs, bodyIDs...)
	promptIDs = append(promptIDs, r.suffixIDs...)
	return promptIDs
}

func (r *ortRunner) makeIntTensor(dt dtypes.DType, shape []int64, vals64 []int64, vals32 []int32) (*ort.Value, error) {
	if dt == dtypes.Int32 {
		return ort.NewCPUTensorInt32(r.cpuMem, shape, vals32)
	}
	return ort.NewCPUTensorInt64(r.cpuMem, shape, vals64)
}

func (r *ortRunner) generate(record dolly.Record, maxPromptTokens, maxGenTokens int) (genResult, error) {
	promptIDs := r.encodePrompt(record, maxPromptTokens)
	promptLen := len(promptIDs)
	maxTotalLen := promptLen + maxGenTokens

	st := r.state
	binding, err := r.session.NewIoBinding()
	if err != nil {
		return genResult{}, err
	}
	defer binding.Close()

	// Pre-allocate KV tensors on device (GPU for CUDA EP, CPU for CPU EP).
	kvVals := make([]*ort.Value, 2*st.numLayers)
	defer func() {
		for _, v := range kvVals {
			if v != nil {
				v.Close()
			}
		}
	}()

	kvSeqLen := int64(0)
	if st.shareBuffer {
		kvSeqLen = int64(maxTotalLen)
	}
	kvShape := []int64{1, int64(st.kvHeads), kvSeqLen, int64(st.headDim)}
	for i := range kvVals {
		v, err := ort.NewTensor(r.kvAlloc, kvShape, r.kvElemType)
		if err != nil {
			return genResult{}, fmt.Errorf("allocating KV tensor %d: %w", i, err)
		}
		kvVals[i] = v
	}

	// Bind KV inputs & outputs.
	// In past_present_share_buffer mode, past and present share the exact same device OrtValue
	// for the entire prefill + decode sequence (matching onnxruntime-genai).
	for i := range st.numLayers {
		if err := binding.BindInput(st.pastKeyNames[i], kvVals[2*i]); err != nil {
			return genResult{}, err
		}
		if err := binding.BindInput(st.pastValueNames[i], kvVals[2*i+1]); err != nil {
			return genResult{}, err
		}
	}
	if err := binding.BindOutputToDevice(st.logitsName, r.cpuMem); err != nil {
		return genResult{}, err
	}
	for i := range st.numLayers {
		if st.shareBuffer {
			if err := binding.BindOutput(st.presentKeyNames[i], kvVals[2*i]); err != nil {
				return genResult{}, err
			}
			if err := binding.BindOutput(st.presentValueNames[i], kvVals[2*i+1]); err != nil {
				return genResult{}, err
			}
		} else {
			if err := binding.BindOutputToDevice(st.presentKeyNames[i], r.kvMem); err != nil {
				return genResult{}, err
			}
			if err := binding.BindOutputToDevice(st.presentValueNames[i], r.kvMem); err != nil {
				return genResult{}, err
			}
		}
	}

	// Reusable host slices for attention_mask (all 1s) and position_ids.
	ones64 := make([]int64, maxTotalLen)
	ones32 := make([]int32, maxTotalLen)
	for i := range maxTotalLen {
		ones64[i] = 1
		ones32[i] = 1
	}

	// Prefill inputs.
	prompt64 := make([]int64, promptLen)
	prompt32 := make([]int32, promptLen)
	for i, id := range promptIDs {
		prompt64[i] = int64(id)
		prompt32[i] = int32(id)
	}
	inIDsVal, err := r.makeIntTensor(st.inputIDsDType, []int64{1, int64(promptLen)}, prompt64, prompt32)
	if err != nil {
		return genResult{}, err
	}
	if err := binding.BindInput(st.inputIDsName, inIDsVal); err != nil {
		inIDsVal.Close()
		return genResult{}, err
	}

	var attnMaskVal *ort.Value
	if st.attnMaskName != "" {
		attnMaskVal, err = r.makeIntTensor(st.attnMaskDType, []int64{1, int64(promptLen)}, ones64[:promptLen], ones32[:promptLen])
		if err != nil {
			inIDsVal.Close()
			return genResult{}, err
		}
		if err := binding.BindInput(st.attnMaskName, attnMaskVal); err != nil {
			attnMaskVal.Close()
			inIDsVal.Close()
			return genResult{}, err
		}
	}

	var posVal *ort.Value
	if st.posIDsName != "" {
		pos64 := make([]int64, promptLen)
		pos32 := make([]int32, promptLen)
		for i := range promptLen {
			pos64[i] = int64(i)
			pos32[i] = int32(i)
		}
		posVal, err = r.makeIntTensor(st.posIDsDType, []int64{1, int64(promptLen)}, pos64, pos32)
		if err != nil {
			if attnMaskVal != nil {
				attnMaskVal.Close()
			}
			inIDsVal.Close()
			return genResult{}, err
		}
		if err := binding.BindInput(st.posIDsName, posVal); err != nil {
			posVal.Close()
			if attnMaskVal != nil {
				attnMaskVal.Close()
			}
			inIDsVal.Close()
			return genResult{}, err
		}
	}

	prefillStart := time.Now()
	err = binding.Run()
	runtime.KeepAlive(prompt64)
	runtime.KeepAlive(prompt32)
	runtime.KeepAlive(ones64)
	runtime.KeepAlive(ones32)
	if posVal != nil {
		posVal.Close()
	}
	if attnMaskVal != nil {
		attnMaskVal.Close()
	}
	inIDsVal.Close()
	if err != nil {
		return genResult{}, fmt.Errorf("ORT prefill failed: %w", err)
	}

	outVals, err := binding.GetBoundOutputValues()
	if err != nil {
		return genResult{}, fmt.Errorf("ORT prefill GetBoundOutputValues: %w", err)
	}
	predicted, err := outVals[0].ArgMaxLastToken()
	outVals[0].Close()
	if st.shareBuffer {
		for _, v := range outVals[1:] {
			v.Close()
		}
	} else {
		for i, v := range kvVals {
			v.Close()
			kvVals[i] = outVals[1+i]
		}
	}
	if err != nil {
		return genResult{}, err
	}
	ttft := time.Since(prefillStart)

	allGenIDs := make([]int, 0, maxGenTokens)
	displayIDs := make([]int, 0, maxGenTokens)
	allGenIDs = append(allGenIDs, predicted)
	if !r.stopTokens[predicted] {
		displayIDs = append(displayIDs, predicted)
	}

	var decodeTime, decodeCPUTime time.Duration
	if !r.stopTokens[predicted] && maxGenTokens > 1 {
		// Pre-bind a reusable CPU logits tensor [1, 1, vocabSize] for decode when vocabSize is known
		// and past_present_share_buffer is enabled, avoiding GetBoundOutputValues/ReleaseValue per step.
		var decodeLogitsVal *ort.Value
		if st.shareBuffer && st.vocabSize > 0 {
			decodeLogitsVal, err = ort.NewTensor(r.cpuAlloc, []int64{1, 1, int64(st.vocabSize)}, r.logitsType)
			if err != nil {
				return genResult{}, fmt.Errorf("allocating decode logits tensor: %w", err)
			}
			defer decodeLogitsVal.Close()
			if err := binding.BindOutput(st.logitsName, decodeLogitsVal); err != nil {
				return genResult{}, err
			}
		}

		tok64 := []int64{0}
		tok32 := []int32{0}
		posBuf64 := []int64{0}
		posBuf32 := []int32{0}
		tokVal, err := r.makeIntTensor(st.inputIDsDType, []int64{1, 1}, tok64, tok32)
		if err != nil {
			return genResult{}, err
		}
		defer tokVal.Close()

		var decodePosVal *ort.Value
		if st.posIDsName != "" {
			decodePosVal, err = r.makeIntTensor(st.posIDsDType, []int64{1, 1}, posBuf64, posBuf32)
			if err != nil {
				return genResult{}, err
			}
			defer decodePosVal.Close()
		}

		decodeStart := time.Now()
		decodeStartCPU := support.CPUTime()

		for step := 1; step < maxGenTokens; step++ {
			pos := promptLen + step - 1
			tok64[0] = int64(predicted)
			tok32[0] = int32(predicted)
			posBuf64[0] = int64(pos)
			posBuf32[0] = int32(pos)

			// Re-bind CPU input tensors on each step so ORT copies updated values to GPU.
			if err := binding.BindInput(st.inputIDsName, tokVal); err != nil {
				return genResult{}, err
			}
			if decodePosVal != nil {
				if err := binding.BindInput(st.posIDsName, decodePosVal); err != nil {
					return genResult{}, err
				}
			}

			if !st.shareBuffer {
				for i := range st.numLayers {
					if err := binding.BindInput(st.pastKeyNames[i], kvVals[2*i]); err != nil {
						return genResult{}, err
					}
					if err := binding.BindInput(st.pastValueNames[i], kvVals[2*i+1]); err != nil {
						return genResult{}, err
					}
				}
			}

			var maskVal *ort.Value
			if st.attnMaskName != "" {
				totalLen := pos + 1
				maskVal, err = r.makeIntTensor(st.attnMaskDType, []int64{1, int64(totalLen)}, ones64[:totalLen], ones32[:totalLen])
				if err != nil {
					return genResult{}, err
				}
				if err := binding.BindInput(st.attnMaskName, maskVal); err != nil {
					maskVal.Close()
					return genResult{}, err
				}
			}

			err = binding.Run()
			runtime.KeepAlive(tok64)
			runtime.KeepAlive(tok32)
			runtime.KeepAlive(posBuf64)
			runtime.KeepAlive(posBuf32)
			runtime.KeepAlive(ones64)
			runtime.KeepAlive(ones32)
			if maskVal != nil {
				maskVal.Close()
			}
			if err != nil {
				return genResult{}, fmt.Errorf("ORT decode step %d (pos %d) failed: %w", step, pos, err)
			}

			if decodeLogitsVal != nil {
				predicted, err = decodeLogitsVal.ArgMaxLastToken()
				if err != nil {
					return genResult{}, err
				}
			} else {
				stepOuts, err := binding.GetBoundOutputValues()
				if err != nil {
					return genResult{}, err
				}
				predicted, err = stepOuts[0].ArgMaxLastToken()
				stepOuts[0].Close()
				if st.shareBuffer {
					for _, v := range stepOuts[1:] {
						v.Close()
					}
				} else {
					for i, v := range kvVals {
						v.Close()
						kvVals[i] = stepOuts[1+i]
					}
				}
				if err != nil {
					return genResult{}, err
				}
			}

			allGenIDs = append(allGenIDs, predicted)
			if !r.stopTokens[predicted] {
				displayIDs = append(displayIDs, predicted)
			}
			if r.stopTokens[predicted] {
				break
			}
		}

		decodeTime = time.Since(decodeStart)
		decodeCPUTime = support.CPUTime() - decodeStartCPU
	}

	rawText := r.tokenizer.Decode(displayIDs)
	stoppedOnEOS := len(allGenIDs) > 0 && r.stopTokens[allGenIDs[len(allGenIDs)-1]]
	return genResult{
		text:          strings.TrimSpace(rawText),
		rawText:       rawText,
		allGenIDs:     allGenIDs,
		stoppedOnEOS:  stoppedOnEOS,
		promptTokens:  promptLen,
		bucketLen:     promptLen,
		genTokens:     len(allGenIDs),
		ttft:          ttft,
		decodeTime:    decodeTime,
		decodeCPUTime: decodeCPUTime,
		totalTime:     ttft + decodeTime,
	}, nil
}
