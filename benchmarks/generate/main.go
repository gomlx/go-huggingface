package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"os"
	"runtime/pprof"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/compute/support"
	"github.com/gomlx/compute/support/humanize"
	"github.com/gomlx/go-huggingface/hub"
	"github.com/gomlx/go-huggingface/internal/ollamaclient"
	"github.com/gomlx/go-huggingface/models/transformer"
	"github.com/gomlx/go-huggingface/tokenizers"
	tapi "github.com/gomlx/go-huggingface/tokenizers/api"
	_ "github.com/gomlx/gomlx/backends/default"
	. "github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/core/tensors"
	"github.com/gomlx/gomlx/ml/layers"
	"github.com/gomlx/gomlx/ml/layers/attention"
	"github.com/gomlx/gomlx/ml/layers/attention/kvcache"
	"github.com/gomlx/gomlx/ml/model"
	"github.com/gomlx/gomlx/ml/zoo/transformer/dflash"
	"github.com/gomlx/gomlx/ml/zoo/transformer/generate/draft"
	"github.com/gomlx/gomlx/ml/zoo/transformer/generate/sample"
	"github.com/gomlx/gomlx/ui/commandline"
	"k8s.io/klog/v2"
)

var (
	flagNum           = flag.Int("n", 1, "Number of examples to print from the dataset.")
	flagExample       = flag.Int("ex", 1, "1-based example number to start from in the dataset.")
	flagWarmup        = flag.Int("warmup", 1, "Number of initial examples skipped from summary timing averages (warm-up). Set to 0 to include all examples.")
	flagDataset       = flag.String("dataset", datasetDolly, "Dataset to read prompts from: \"dolly\" (databricks-dolly-15k) or \"swebench\" (princeton-nlp/SWE-bench_Verified).")
	flagModel         = flag.String("model", "", "HuggingFace model repository to use for generation (e.g. \"google/gemma-4-E2B-it\"). If empty, only browses the dataset.")
	flagDraft         = flag.String("draft", "#auto", "Speculative decoding draft model (DFlash / DFlash2 / loop_draft): \"#auto\" (default) auto-loads a companion dflash*.gguf in -model's repo when present or enables loop_draft on looped models (e.g. Dory2.0), \"loop_draft\" forces self-speculative loop drafting, a \".gguf\" filename loads it from -model's repo, a HuggingFace repo spec loads an external draft repo, and \"\"/\"none\"/\"off\" disables drafting.")
	flagDraftBlock      = flag.Int("draft_block", 0, "Draft block size (1 anchor + block-1 speculated tokens; e.g. 4 = 3 draft tokens for loop_draft, 5 = 4 draft tokens for DFlash2). 0 defaults to the teacher-forced baseline's draft_block (for -model), 5 for Ollama llamacpp (8 for mlx) when a DRAFT layer is present, or the draft model's configured block_size (4 for loop_draft, 8 when -draft_confidence > 0). Set to 1 (or -draft=none) to disable drafting.")
	flagDraftLoops      = flag.Int("draft_loops", 1, "Recurrent loop count for self-speculative loop_draft drafting on looped models such as Dory2.0 (default 1).")
	flagDraftConfidence = flag.Float64("draft_confidence", 0, "Optional cumulative softmax confidence threshold in (0, 1] for dynamic loop_draft length (0 uses fixed -draft_block; when > 0 and -draft_block == 0, defaults max block size to 8).")
	flagOllama        = flag.String("ollama", "", "Ollama model name to use for generation (e.g. \"gemma4:e2b-it-bf16\"). If both -model and -ollama are set, compares their outputs.")
	flagOllamaHost    = flag.String("ollama_host", "", "Ollama server base URL (defaults to OLLAMA_HOST env var or http://localhost:11434).")
	flagOllamaRaw     = flag.Bool("ollama_raw", false, "Send pre-formatted raw prompts (raw: true) to Ollama bypassing its Modelfile template/renderer, matching GoMLX's chat template and -system_prompt.")
	flagORT           = flag.String("ort", "", "HuggingFace ONNX model repository to run directly via ONNX Runtime (e.g. \"KnightsAnalytics/qwen3-4B-int4\"). Can be used alone with -save to produce a reference baseline, or alongside -model to compare.")
	flagORTEP         = flag.String("ort_ep", "cuda", "ONNX Runtime execution provider for -ort: \"cuda\" or \"cpu\".")
	flagORTLib        = flag.String("ort_lib", "", "Path to libonnxruntime shared library for -ort (defaults to ORT_SO_PATH or standard install locations).")
	flagPromptTokens  = flag.Int("prompt_tokens", 1024, "Maximum number of tokens used for prompt+context.")
	flagGenTokens     = flag.Int("gen_tokens", 128, "Maximum number of tokens to generate.")
	flagSystemPrompt  = flag.String("system_prompt", "#auto", "System prompt to prepend to each example. \"#auto\" extracts the model's default system prompt from its chat template (if defined); set to \"\" to disable, or pass any custom string.")
	flagDonateStore   = flag.Bool("donate_store", true, "Donate model weights to shared backend constants for pre-packing without duplicating memory.")
	flagMMap          = flag.Bool("mmap", false, "Use memory-mapped file I/O (mmap) when loading safetensors weights. Disabling mmap avoids counting the file size toward MaxRSS.")
	flagForceF32      = flag.Bool("force_f32", false, "Force Float32 weights and computation instead of native Float16/BFloat16.")
	flagDType            = flag.String("dtype", "", "Optional computation/activation dtype override for GoMLX models (\"\", \"f32\", \"f16\", \"bf16\"). Useful for testing half-precision activations on quantized GGUF models.")
	flagKVDType          = flag.String("kv_dtype", "", "Optional KV cache dtype override for GoMLX models (\"\", \"f32\", \"f16\", \"bf16\"). Useful for half-precision KV cache with Float32 activations on quantized GGUF models.")
	flagLoops            = flag.Int("loops", 0, "Optional recurrent loop count override for looped models (e.g. 1..4 for Dory2.0). 0 uses the model config default.")
	flagRecurrentKVMode  = flag.String("recurrent_kv_cache_mode", "", "Optional recurrent KV cache mode override for looped models (\"per_loop\" or \"last_loop\"). Empty uses the model config default.")
	flagCPUProf       = flag.String("cpuprof", "", "If set, writes a CPU profile of the generation loop to this file.")
	flagQuiet         = flag.Bool("quiet", false, "Only print the final summary averages, suppressing item-by-item output.")
	flagSave          = flag.String("save", "", "If set, writes generated sentences, timings, speeds, and flags to this JSON file indexed by example number.")
	flagTeacherForced = flag.String("teacher_forced", "", "Path to a JSON file produced by -save; forces GoMLX generation to follow the saved responses for performance comparison while tracking exact matches.")
)

type chatTemplate struct {
	bosPrefix    string
	systemPrefix string
	systemSuffix string
	userPrefix   string
	suffix       string
	stopToken    string
}

func (t chatTemplate) fullPrefix(systemPrompt string) string {
	if t.userPrefix == "" {
		if systemPrompt != "" {
			return systemPrompt + "\n\n"
		}
		return ""
	}
	var sb strings.Builder
	sb.WriteString(t.bosPrefix)
	if systemPrompt != "" && t.systemPrefix != "" {
		sb.WriteString(t.systemPrefix)
		sb.WriteString(systemPrompt)
		sb.WriteString(t.systemSuffix)
	}
	sb.WriteString(t.userPrefix)
	return sb.String()
}

func detectChatTemplate(tok tokenizers.Tokenizer) chatTemplate {
	ttid, ok := tok.(interface {
		TokenToID(token string) (int, bool)
	})
	if !ok {
		return chatTemplate{}
	}
	if _, hasStart := ttid.TokenToID("<|start|>"); hasStart {
		if _, hasMsg := ttid.TokenToID("<|message|>"); hasMsg {
			if _, hasEot := ttid.TokenToID("<|eot|>"); hasEot {
				return chatTemplate{
					systemPrefix: "<|start|>system<|message|>",
					systemSuffix: "<|eot|>",
					userPrefix:   "<|start|>user<|message|>",
					suffix:       "<|eot|><|start|>assistant to=user<|message|>",
					stopToken:    "<|eot|>",
				}
			}
		}
	}
	if _, hasStart := ttid.TokenToID("<|turn>"); hasStart {
		if _, hasEnd := ttid.TokenToID("<turn|>"); hasEnd {
			return chatTemplate{
				bosPrefix:    "<bos>",
				systemPrefix: "<|turn>system\n",
				systemSuffix: "<turn|>\n",
				userPrefix:   "<|turn>user\n",
				suffix:       "<turn|>\n<|turn>model\n",
				stopToken:    "<turn|>",
			}
		}
	}
	if _, hasStart := ttid.TokenToID("<start_of_turn>"); hasStart {
		if _, hasEnd := ttid.TokenToID("<end_of_turn>"); hasEnd {
			return chatTemplate{
				bosPrefix:    "<bos>",
				systemPrefix: "<start_of_turn>system\n",
				systemSuffix: "<end_of_turn>\n",
				userPrefix:   "<start_of_turn>user\n",
				suffix:       "<end_of_turn>\n<start_of_turn>model\n",
				stopToken:    "<end_of_turn>",
			}
		}
	}
	if _, hasStart := ttid.TokenToID("<|im_start|>"); hasStart {
		if _, hasEnd := ttid.TokenToID("<|im_end|>"); hasEnd {
			return chatTemplate{
				systemPrefix: "<|im_start|>system\n",
				systemSuffix: "<|im_end|>\n",
				userPrefix:   "<|im_start|>user\n",
				suffix:       "<|im_end|>\n<|im_start|>assistant\n",
				stopToken:    "<|im_end|>",
			}
		}
	}
	return chatTemplate{}
}

func resolveSystemPrompt(flagVal string, refDate time.Time, fetchDefault func(tokenizers.DefaultSystemPromptOptions) (string, error)) string {
	if flagVal == "" {
		return ""
	}
	if flagVal != "#auto" {
		fmt.Printf("- System prompt: custom (%d chars)\n", len(flagVal))
		return flagVal
	}
	prompt, err := fetchDefault(tokenizers.DefaultSystemPromptOptions{Date: refDate})
	if err != nil {
		if !errors.Is(err, tokenizers.ErrNoChatTemplate) {
			fmt.Fprintf(os.Stderr, "WARNING: could not extract default system prompt (#auto): %v; proceeding without a system prompt\n", err)
		}
		return ""
	}
	if prompt != "" {
		fmt.Printf("- System prompt (#auto): %d chars\n", len(prompt))
	}
	return prompt
}

type generatorRunner struct {
	backend           compute.Backend
	store             *model.Store
	hfModel           *transformer.Model
	onnxState         *onnxModelState
	kvCacheConfig     *kvcache.KVCache
	numKVHeads        int
	headDim           int
	dtype             dtypes.DType
	tokenizer         tokenizers.Tokenizer
	promptExec             *model.Exec
	promptExecDynamic      *model.Exec
	genExec                *model.Exec
	dflashModel            *transformer.DFlashModel
	drafter                draft.Drafter
	draftName              string
	draftTargetLayers      []int
	draftSlidingWindow     int
	draftPromptExec        *model.Exec
	draftPromptExecDynamic *model.Exec
	draftVerifyExec        *model.Exec
	compiledShapes         map[string]bool
	template          chatTemplate
	systemPrompt      string
	prefixIDs         []int
	suffixIDs         []int
	stopTokens        map[int]bool
	padTokenID        int
}

// resolveDraftBlockSize picks the effective speculative block size (1 anchor + block-1 drafted tokens):
// explicit CLI override (-draft_block >= 2) > teacher baseline draft_block (>= 2) > draft model default.
func resolveDraftBlockSize(cliOverride, teacherBlock, modelDefault int) int {
	if cliOverride >= 2 {
		return cliOverride
	}
	if teacherBlock >= 2 {
		return teacherBlock
	}
	return modelDefault
}

// parseOptionalFloatDType parses a CLI float dtype flag value ("", "f32"/"float32", "f16"/"float16", "bf16"/"bfloat16").
func parseOptionalFloatDType(s string) (dtypes.DType, error) {
	switch strings.ToLower(strings.TrimSpace(s)) {
	case "", "auto":
		return dtypes.InvalidDType, nil
	case "f32", "fp32", "float32":
		return dtypes.Float32, nil
	case "f16", "fp16", "float16":
		return dtypes.Float16, nil
	case "bf16", "bfloat16":
		return dtypes.BFloat16, nil
	default:
		return dtypes.InvalidDType, fmt.Errorf("unsupported float dtype %q (expected f32, f16, or bf16)", s)
	}
}

func newGeneratorRunner(modelRepo string, refDate time.Time, teacherDraftBlock int) (*generatorRunner, error) {
	backend, err := compute.New()
	if err != nil {
		return nil, fmt.Errorf("failed to initialize backend: %w", err)
	}

	fmt.Printf("- Backend: %s\n", backend.Description())
	fmt.Printf("- Loading model repository %q... ", modelRepo)
	start := time.Now()
	repo := hub.New(modelRepo)
	if err := repo.DownloadInfo(false); err != nil {
		backend.Finalize()
		return nil, fmt.Errorf("failed to load repo %q: %w", modelRepo, err)
	}
	fmt.Printf("done (%s)\n", humanize.Duration(time.Since(start)))

	if shouldLoadONNX(repo) {
		runner, err := newONNXGeneratorRunner(backend, repo, modelRepo, refDate)
		if err != nil {
			backend.Finalize()
			return nil, err
		}
		return runner, nil
	}

	fmt.Printf("- Loading model configurations... ")
	start = time.Now()
	hfModel, err := transformer.LoadModel(repo)
	if err != nil {
		backend.Finalize()
		return nil, fmt.Errorf("failed to load model config: %w", err)
	}
	overrideDType, err := parseOptionalFloatDType(*flagDType)
	if err != nil {
		backend.Finalize()
		return nil, fmt.Errorf("invalid -dtype: %w", err)
	}
	overrideKVDType, err := parseOptionalFloatDType(*flagKVDType)
	if err != nil {
		backend.Finalize()
		return nil, fmt.Errorf("invalid -kv_dtype: %w", err)
	}
	hfModel.WithCausalMask(true).WithMMap(*flagMMap).WithForceFloat32(*flagForceF32).WithOnlyLastTokenLogits(true)
	if overrideDType != dtypes.InvalidDType {
		hfModel.WithDType(overrideDType)
	}
	if overrideKVDType != dtypes.InvalidDType {
		hfModel.WithKVCacheDType(overrideKVDType)
	}
	if *flagLoops > 0 {
		hfModel.WithNumRecurrentLoops(*flagLoops)
	}
	if *flagRecurrentKVMode != "" {
		hfModel.WithRecurrentKVCacheMode(*flagRecurrentKVMode)
	}
	fmt.Printf("done (%s)\n", humanize.Duration(time.Since(start)))

	descLines := strings.Split(hfModel.Description(), "\n")
	if len(descLines) > 2 {
		descLines = descLines[1 : len(descLines)-1]
	}
	fmt.Printf("- Model description:\n\t%s\n", strings.Join(descLines, "\n\t"))

	store := model.NewStore()
	store.SetParams(map[string]any{
		layers.ParamQuantizedMatmul: true,
	})
	fmt.Printf("- Loading model weights into store... ")
	start = time.Now()
	if err := hfModel.LoadStore(backend, store); err != nil {
		backend.Finalize()
		return nil, fmt.Errorf("failed to load weights into store: %w", err)
	}
	fmt.Printf("done (%s, MaxRSS=%s)\n", humanize.Duration(time.Since(start)), humanize.Bytes(support.MaxRSS()))

	var (
		dflashModel        *transformer.DFlashModel
		drafter            draft.Drafter
		draftTargetLayers  []int
		draftSlidingWindow int
		draftName          string
	)
	draftSpec := strings.TrimSpace(*flagDraft)
	draftLower := strings.ToLower(draftSpec)
	draftDisabled := draftSpec == "" || draftLower == "none" || draftLower == "false" || draftLower == "off"
	draftAuto := draftLower == "#auto" || draftLower == "auto"
	wantLoopDraft := draftLower == "loop_draft" || draftLower == "loop"
	if !draftDisabled && (wantLoopDraft || (draftAuto && len(hfModel.DraftGGUFFiles()) == 0 && hfModel.CanLoopDraft() && hfModel.NumRecurrentLoops() > *flagDraftLoops)) {
		if !hfModel.CanLoopDraft() {
			backend.Finalize()
			return nil, fmt.Errorf("loop_draft requires a looped model with NumRecurrentLoops > 1 (got model_type=%q, loops=%d)", hfModel.Config.ModelType, hfModel.NumRecurrentLoops())
		}
		draftLoops := *flagDraftLoops
		if draftLoops <= 0 {
			draftLoops = 1
		}
		if draftLoops >= hfModel.NumRecurrentLoops() {
			backend.Finalize()
			return nil, fmt.Errorf("loop_draft requires -draft_loops (%d) < target loops (%d)", draftLoops, hfModel.NumRecurrentLoops())
		}
		// Preserve target-only loop seam weights (only used on loop > 0) when donating shared Store weights.
		store.WithKeepUnusedOnDonate(true)
		modelDefaultBlock := 4 // NVIDIA's recommended num_speculative_tokens=3 (1 anchor + 3 draft tokens)
		if *flagDraftConfidence > 0 {
			modelDefaultBlock = 8 // dynamic confidence-gated upper bound (up to 7 drafted tokens)
		}
		effectiveBlock := resolveDraftBlockSize(*flagDraftBlock, teacherDraftBlock, modelDefaultBlock)
		if effectiveBlock < 2 {
			effectiveBlock = modelDefaultBlock
		}
		ld := hfModel.NewLoopDrafter(store, draftLoops, effectiveBlock).
			WithDonateStore(*flagDonateStore)
		if *flagDraftConfidence > 0 {
			ld.WithConfidenceThreshold(float32(*flagDraftConfidence))
			draftName = fmt.Sprintf("loop_draft(loops=%d,conf=%.2f)", draftLoops, *flagDraftConfidence)
			fmt.Printf("- Draft description: self-speculative loop_draft (draft_loops=%d -> target_loops=%d, max_block=%d, conf=%.2f, 0 extra weights)\n",
				draftLoops, hfModel.NumRecurrentLoops(), effectiveBlock, *flagDraftConfidence)
		} else {
			draftName = fmt.Sprintf("loop_draft(loops=%d)", draftLoops)
			fmt.Printf("- Draft description: self-speculative loop_draft (draft_loops=%d -> target_loops=%d, block=%d, 0 extra weights)\n",
				draftLoops, hfModel.NumRecurrentLoops(), effectiveBlock)
		}
		drafter = ld
	} else if !draftDisabled && (!draftAuto || len(hfModel.DraftGGUFFiles()) > 0) {
		fmt.Printf("- Loading DFlash draft model (%q)... ", draftSpec)
		start = time.Now()
		var draftErr error
		switch {
		case draftAuto:
			dflashModel, draftErr = hfModel.LoadDFlash(nil)
		case strings.HasSuffix(draftLower, ".gguf") && !strings.Contains(draftSpec, "/"):
			dflashModel, draftErr = hfModel.LoadDFlash(nil, draftSpec)
		default:
			dflashModel, draftErr = hfModel.LoadDFlash(hub.New(draftSpec))
		}
		if draftErr != nil {
			backend.Finalize()
			return nil, fmt.Errorf("failed to load draft model %q: %w", draftSpec, draftErr)
		}
		if err := dflashModel.LoadStore(backend, store); err != nil {
			backend.Finalize()
			return nil, fmt.Errorf("failed to load draft weights into store: %w", err)
		}
		fmt.Printf("done (%s, MaxRSS=%s)\n", humanize.Duration(time.Since(start)), humanize.Bytes(support.MaxRSS()))
		fmt.Printf("- Draft description: %s\n", dflashModel.Description())
		draftTargetLayers = dflashModel.TargetLayerIDs()
		draftSlidingWindow = dflashModel.Config.SlidingWindow
		if dflashModel.GGUFFile != "" {
			draftName = dflashModel.GGUFFile
		} else {
			draftName = draftSpec
		}
		// Preserve /dflash/* variables across target graph compilations when donating weights
		// into shared backend constants so both target and draft weights get pre-packed zero-copy.
		store.WithKeepUnusedOnDonate(true)
		dflashGoMLX := dflashModel.CreateGoMLXModel(hfModel, store)
		modelDefaultBlock := dflashModel.BlockSize()
		effectiveBlock := resolveDraftBlockSize(*flagDraftBlock, teacherDraftBlock, modelDefaultBlock)
		if effectiveBlock >= 2 && effectiveBlock != modelDefaultBlock {
			dflashGoMLX.WithBlockSize(effectiveBlock)
			hfModel.WithDraftBlockSize(effectiveBlock)
			if *flagDraftBlock >= 2 {
				fmt.Printf("- Draft block size: %d (from -draft_block; model default is %d)\n", effectiveBlock, modelDefaultBlock)
			} else {
				fmt.Printf("- Draft block size: %d (from teacher-forced baseline; model default is %d)\n", effectiveBlock, modelDefaultBlock)
			}
		} else if teacherDraftBlock >= 2 && *flagDraftBlock < 2 {
			fmt.Printf("- Draft block size: %d (matches teacher-forced baseline)\n", effectiveBlock)
		}
		drafter = dflash.NewDrafter(dflashGoMLX).
			WithDonateStore(*flagDonateStore)
	}

	tokenizer, err := hfModel.GetTokenizer()
	if err != nil {
		backend.Finalize()
		return nil, fmt.Errorf("failed to get tokenizer: %w", err)
	}

	kvCacheConfig := hfModel.KVCacheConfig()
	tm := hfModel.CreateGoMLXModel(store.RootScope())
	tm.PopulateKVCacheConfigs()
	if drafter != nil && kvCacheConfig.HasLinearLayers() {
		kvCacheConfig.LinearState.HistorySlots = drafter.BlockSize()
	}
	if pruneLayer := tm.PrefillPruneLayer(); pruneLayer >= 0 && pruneLayer < tm.NumLayers {
		fmt.Printf("- Prefill last-token pruning: from layer %d/%d (%d trailing stateless layer(s) + final_norm + lm_head)\n",
			pruneLayer, tm.NumLayers, tm.NumLayers-pruneLayer)
	}
	fmt.Printf("- Compute dtype: %s (norm: %s, KV cache: %s)\n",
		tm.DType,
		func() dtypes.DType {
			if tm.NormDType != dtypes.InvalidDType {
				return tm.NormDType
			}
			return tm.DType
		}(),
		kvCacheConfig.EffectiveDType(tm.DType),
	)

	stopTokens := make(map[int]bool)
	if eosTokenID, err := tokenizer.SpecialTokenID(tapi.TokEndOfSentence); err == nil {
		stopTokens[eosTokenID] = true
	}

	padTokenID := 0
	if padID, err := tokenizer.SpecialTokenID(tapi.TokPad); err == nil && padID >= 0 {
		padTokenID = padID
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
		return hfModel.DefaultSystemPrompt(opts)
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
		backend:           backend,
		store:             store,
		hfModel:           hfModel,
		dflashModel:       dflashModel,
		drafter:            drafter,
		draftName:          draftName,
		draftTargetLayers:  draftTargetLayers,
		draftSlidingWindow: draftSlidingWindow,
		kvCacheConfig:     kvCacheConfig,
		numKVHeads:     tm.NumKVHeads,
		headDim:        tm.HeadDim,
		dtype:          tm.DType,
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

func (r *generatorRunner) close() {
	if r.promptExec != nil {
		r.promptExec.Finalize()
	}
	if r.promptExecDynamic != nil {
		r.promptExecDynamic.Finalize()
	}
	if r.genExec != nil {
		r.genExec.Finalize()
	}
	if r.draftPromptExec != nil {
		r.draftPromptExec.Finalize()
	}
	if r.draftPromptExecDynamic != nil {
		r.draftPromptExecDynamic.Finalize()
	}
	if r.draftVerifyExec != nil {
		r.draftVerifyExec.Finalize()
	}
	if f, ok := r.drafter.(interface{ Finalize() }); ok {
		f.Finalize()
	}
	if r.onnxState != nil {
		r.onnxState.close()
	}
	if r.backend != nil {
		r.backend.Finalize()
	}
}

func (r *generatorRunner) encodePrompt(record promptExample, maxPromptTokens int) []int {
	var bodyIDs []int
	if len(r.prefixIDs) > 0 {
		bodyIDs = encodeWithoutSpecialTokens(r.tokenizer, record.Prompt)
	} else {
		bodyIDs = r.tokenizer.Encode(record.Prompt)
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

func encodeWithoutSpecialTokens(tok tokenizers.Tokenizer, text string) []int {
	_ = tok.With(tapi.EncodeOptions{AddSpecialTokens: false})
	ids := tok.Encode(text)
	_ = tok.With(tapi.EncodeOptions{AddSpecialTokens: true})
	return ids
}

type teacherRef struct {
	tokenIDs   []int  // content token IDs to force step-by-step
	expectStop bool   // if true, expect a stop/EOS token immediately after tokenIDs
	rawText    string // untrimmed reference response text
	text       string // trimmed reference response text
	source     string // "Ollama" or "GoMLX"
}

func buildTeacherRef(tok tokenizers.Tokenizer, stopTokens map[int]bool, savedEx *savedExample, savedModelName, currentModelName string, maxGenTokens int) *teacherRef {
	if !savedEx.hasReference() {
		return nil
	}

	var (
		rawText    string
		text       string
		doneReason string
		source     string
		tokenIDs   []int
		expectStop bool
	)

	if savedEx.Ollama != nil {
		source = "Ollama"
		text = savedEx.Ollama.Text
		rawText = savedEx.Ollama.RawResponse
		if rawText == "" {
			rawText = text
		}
		doneReason = savedEx.Ollama.DoneReason
		tokenIDs = encodeWithoutSpecialTokens(tok, rawText)
		expectStop = len(stopTokens) > 0 && (doneReason == "stop" || (doneReason == "" && (maxGenTokens <= 0 || len(tokenIDs) < maxGenTokens)))
	} else if savedEx.ORT != nil {
		source = "ORT"
		text = savedEx.ORT.Text
		rawText = savedEx.ORT.RawResponse
		if rawText == "" {
			rawText = text
		}
		doneReason = savedEx.ORT.DoneReason
		if savedModelName != "" && savedModelName == currentModelName && len(savedEx.ORT.TokenIDs) > 0 {
			ids := slices.Clone(savedEx.ORT.TokenIDs)
			if stopTokens[ids[len(ids)-1]] {
				tokenIDs = ids[:len(ids)-1]
				expectStop = true
			} else {
				tokenIDs = ids
				expectStop = false
			}
		} else {
			tokenIDs = encodeWithoutSpecialTokens(tok, rawText)
			expectStop = len(stopTokens) > 0 && (doneReason == "stop" || (doneReason == "" && (maxGenTokens <= 0 || len(tokenIDs) < maxGenTokens)))
		}
	} else {
		source = "GoMLX"
		text = savedEx.GoMLX.Text
		rawText = savedEx.GoMLX.RawResponse
		if rawText == "" {
			rawText = text
		}
		doneReason = savedEx.GoMLX.DoneReason
		if savedModelName != "" && savedModelName == currentModelName && len(savedEx.GoMLX.TokenIDs) > 0 {
			ids := slices.Clone(savedEx.GoMLX.TokenIDs)
			if stopTokens[ids[len(ids)-1]] {
				tokenIDs = ids[:len(ids)-1]
				expectStop = true
			} else {
				tokenIDs = ids
				expectStop = false
			}
		} else {
			tokenIDs = encodeWithoutSpecialTokens(tok, rawText)
			expectStop = len(stopTokens) > 0 && (doneReason == "stop" || (doneReason == "" && (maxGenTokens <= 0 || len(tokenIDs) < maxGenTokens)))
		}
	}

	if maxGenTokens > 0 && len(tokenIDs) >= maxGenTokens {
		tokenIDs = tokenIDs[:maxGenTokens]
		expectStop = false
	}
	if len(tokenIDs) == 0 && len(stopTokens) > 0 {
		expectStop = true
	}

	return &teacherRef{
		tokenIDs:   tokenIDs,
		expectStop: expectStop,
		rawText:    rawText,
		text:       text,
		source:     source,
	}
}

type genResult struct {
	text                 string
	rawText              string
	allGenIDs            []int
	stoppedOnEOS         bool
	promptTokens         int
	bucketLen            int
	genTokens            int
	ttft                 time.Duration
	decodeTime           time.Duration
	decodeCPUTime        time.Duration
	totalTime            time.Duration
	compileTime          time.Duration
	compileCount         int
	draftSteps           int
	draftProposed        int
	draftAccepted        int
	draftPosAccepted     []int
	teacherForced        bool
	teacherExactMatch    bool
	teacherMatchedTokens int
	teacherTotalTokens   int
	firstMismatchStep    int
	firstMismatchGot     int
	firstMismatchWant    int // -1 indicates a stop token was expected
}

func (r *generatorRunner) ensureCompiled(exec *model.Exec, tag string, dynamicFirstSeqAxis bool, inputShapes []shapes.Shape) (compiled bool, dur time.Duration, err error) {
	var sb strings.Builder
	sb.WriteString(tag)
	for i, sh := range inputShapes {
		sb.WriteByte('|')
		if dynamicFirstSeqAxis && i == 0 && sh.Rank() >= 2 {
			norm := sh.Clone()
			norm.Dimensions[1] = shapes.DynamicDim
			sb.WriteString(norm.String())
		} else {
			sb.WriteString(sh.String())
		}
	}
	key := sb.String()
	if r.compiledShapes[key] {
		return false, 0, nil
	}
	start := time.Now()
	if _, err := exec.Compile(inputShapes...); err != nil {
		return false, 0, err
	}
	dur = time.Since(start)
	r.compiledShapes[key] = true
	return true, dur, nil
}

func (r *generatorRunner) getPromptExec(useDynamic bool) (*model.Exec, error) {
	if useDynamic && r.promptExecDynamic != nil {
		return r.promptExecDynamic, nil
	}
	if !useDynamic && r.promptExec != nil {
		return r.promptExec, nil
	}

	exec, err := model.NewExec(r.backend, r.store, func(scope *model.Scope, inputs []*Node) []*Node {
		if r.onnxState != nil {
			return r.onnxState.buildPromptGraph(scope, inputs, useDynamic)
		}
		tokens := inputs[0]
		var seqLenNode *Node
		var cacheInputs []*Node
		if useDynamic {
			cacheInputs = inputs[1:]
		} else {
			seqLenNode = inputs[1]
			cacheInputs = inputs[2:]
		}
		cache := r.kvCacheConfig.DeserializeNodes(cacheInputs)
		g := tokens.Graph()
		positionNode := Const(g, int32(0))
		logits, updatedCache := r.hfModel.Forward(scope, tokens, positionNode, seqLenNode, nil, cache)
		serializedUpdatedCache, err := r.kvCacheConfig.SerializeNodes(updatedCache)
		if err != nil {
			panic(err)
		}
		var lastLogits *Node
		if logits.Shape().Dimensions[1] == shapes.DynamicDim {
			seqLen := DimensionSize(logits, 1)
			lastIdx := SubScalar(seqLen, 1)
			if logits.Shape().Dimensions[0] == 1 {
				flat := DynamicReshape(logits, DimensionSpecFor(logits, 1), StaticDim(logits.Shape().Dimensions[2]))
				lastLogits = ExpandDims(Gather(flat, lastIdx), 0)
			} else {
				transposed := Transpose(logits, 0, 1)
				lastLogits = Gather(transposed, lastIdx)
			}
		} else {
			lastLogits = Slice(logits, AxisRange(), AxisElem(-1), AxisRange())
			lastLogits = Squeeze(lastLogits, 1)
		}
		nextToken := sample.SampleWithStrategy(scope, lastLogits, sample.StrategyGreedy, 0, 0, 0)
		res := make([]*Node, 1+len(serializedUpdatedCache))
		res[0] = nextToken
		copy(res[1:], serializedUpdatedCache)
		return res
	})
	if err != nil {
		return nil, fmt.Errorf("failed to create prompt exec: %w", err)
	}
	if *flagDonateStore {
		exec.DonateStore()
	}
	if useDynamic {
		exec.WithDynamicAxes([]string{"", "seq_len"})
		r.promptExecDynamic = exec
		return r.promptExecDynamic, nil
	}
	exec.SetMaxCache(-1)
	r.promptExec = exec
	return r.promptExec, nil
}

func (r *generatorRunner) getGenExec() (*model.Exec, error) {
	if r.genExec != nil {
		return r.genExec, nil
	}
	exec, err := model.NewExec(r.backend, r.store, func(scope *model.Scope, inputs []*Node) []*Node {
		if r.onnxState != nil {
			return r.onnxState.buildDecodeGraph(scope, inputs)
		}
		token := inputs[0]
		positionNode := inputs[1]
		cache := r.kvCacheConfig.DeserializeNodes(inputs[2:])
		tokenReshaped := ExpandDims(token, -1)
		logits, updatedCache := r.hfModel.Forward(scope, tokenReshaped, positionNode, nil, nil, cache)
		serializedUpdatedCache, err := r.kvCacheConfig.SerializeNodes(updatedCache)
		if err != nil {
			panic(err)
		}
		lastLogits := Squeeze(logits, 1)
		nextToken := sample.SampleWithStrategy(scope, lastLogits, sample.StrategyGreedy, 0, 0, 0)
		res := make([]*Node, 1+len(serializedUpdatedCache))
		res[0] = nextToken
		copy(res[1:], serializedUpdatedCache)
		return res
	})
	if err != nil {
		return nil, fmt.Errorf("failed to create decode exec: %w", err)
	}
	if *flagDonateStore {
		exec.DonateStore()
	}
	r.genExec = exec
	return r.genExec, nil
}

func extractSingleToken(t *tensors.Tensor) (int, error) {
	switch v := t.Value().(type) {
	case []int32:
		if len(v) == 0 {
			return 0, fmt.Errorf("empty int32 token tensor")
		}
		return int(v[0]), nil
	case int32:
		return int(v), nil
	case []int64:
		if len(v) == 0 {
			return 0, fmt.Errorf("empty int64 token tensor")
		}
		return int(v[0]), nil
	case int64:
		return int(v), nil
	case []int:
		if len(v) == 0 {
			return 0, fmt.Errorf("empty int token tensor")
		}
		return v[0], nil
	case int:
		return v, nil
	default:
		return 0, fmt.Errorf("unsupported token tensor value type %T", v)
	}
}

// generate runs KV-cached prefill + incremental decode using compiled executors.
// On backends without dynamic shapes (e.g. XLA), prompts are right-padded using TwoBits bucketing
// (support.TwoBitBucketLen) to bound the number of compiled prefill graphs. Any graph compilation
// is triggered explicitly before timing so JIT compilation time is discounted from TTFT, decode,
// and total execution timings.
//
// When ref != nil, each decode step feeds the saved reference token while checking whether GoMLX's
// own greedy prediction matches it. When ref == nil, it runs free-running greedy generation.
func (r *generatorRunner) generate(record promptExample, maxPromptTokens, maxGenTokens int, ref *teacherRef) (genResult, error) {
	if r.drafter != nil {
		return r.generateWithDraft(record, maxPromptTokens, maxGenTokens, ref)
	}
	promptIDs := r.encodePrompt(record, maxPromptTokens)
	promptLen := len(promptIDs)
	maxTotalLen := maxPromptTokens + maxGenTokens

	initSeqLen := promptLen
	if maxTotalLen > initSeqLen && maxTotalLen <= 4096 {
		initSeqLen = maxTotalLen
	}

	var kvCacheTensors map[string]*tensors.Tensor
	var onnxKVTensors []*tensors.Tensor
	defer func() {
		for _, ct := range kvCacheTensors {
			if ct != nil {
				ct.FinalizeAll()
			}
		}
		for _, ct := range onnxKVTensors {
			if ct != nil {
				ct.FinalizeAll()
			}
		}
	}()

	var kvSerialized []*tensors.Tensor
	var err error
	minCacheCap := initSeqLen
	if r.onnxState != nil {
		onnxKVTensors = r.onnxState.initKVTensors(initSeqLen)
		kvSerialized = onnxKVTensors
	} else {
		kvCacheTensors = r.kvCacheConfig.InitializeTensors(1, r.numKVHeads, r.headDim, r.dtype, initSeqLen)
		kvSerialized, err = r.kvCacheConfig.SerializeTensors(kvCacheTensors)
		if err != nil {
			return genResult{}, err
		}
		for _, scopePath := range r.kvCacheConfig.OrderedScopes {
			lt := r.kvCacheConfig.GetLayerType(scopePath)
			if lt == attention.LinearLayer {
				continue
			}
			if capLen := r.kvCacheConfig.CacheSeqLen(lt, initSeqLen); capLen < minCacheCap {
				minCacheCap = capLen
			}
		}
	}
	useDynamicPrompt := r.backend.Capabilities().HasDynamicShapes() && promptLen <= minCacheCap

	bucketLen := promptLen
	if !useDynamicPrompt && promptLen <= minCacheCap {
		bucketLen = min(support.TwoBitBucketLen(promptLen), minCacheCap)
	}

	promptExec, err := r.getPromptExec(useDynamicPrompt)
	if err != nil {
		return genResult{}, err
	}

	promptInt32 := make([]int32, bucketLen)
	for i, id := range promptIDs {
		promptInt32[i] = int32(id)
	}
	for i := promptLen; i < bucketLen; i++ {
		promptInt32[i] = int32(r.padTokenID)
	}
	promptTensor := tensors.FromFlatDataAndDimensions(promptInt32, 1, bucketLen)

	var seqLenTensor *tensors.Tensor
	var promptShapes []shapes.Shape
	var promptTag string
	if useDynamicPrompt {
		promptTag = "prompt_dyn"
		promptShapes = make([]shapes.Shape, 1+len(kvSerialized))
		promptShapes[0] = promptTensor.Shape()
		for i, ct := range kvSerialized {
			promptShapes[i+1] = ct.Shape()
		}
	} else {
		promptTag = "prompt"
		seqLenTensor = tensors.FromValue(int32(promptLen))
		promptShapes = make([]shapes.Shape, 2+len(kvSerialized))
		promptShapes[0] = promptTensor.Shape()
		promptShapes[1] = seqLenTensor.Shape()
		for i, ct := range kvSerialized {
			promptShapes[i+2] = ct.Shape()
		}
	}

	var compileTime time.Duration
	var compileCount int
	if compiled, dur, err := r.ensureCompiled(promptExec, promptTag, useDynamicPrompt, promptShapes); err != nil {
		promptTensor.FinalizeAll()
		if seqLenTensor != nil {
			seqLenTensor.FinalizeAll()
		}
		return genResult{}, fmt.Errorf("prompt compile failed: %w", err)
	} else if compiled {
		compileTime += dur
		compileCount++
	}

	var promptInputs []any
	if useDynamicPrompt {
		promptInputs = make([]any, 1+len(kvSerialized))
		promptInputs[0] = promptTensor
	} else {
		promptInputs = make([]any, 2+len(kvSerialized))
		promptInputs[0] = promptTensor
		promptInputs[1] = seqLenTensor
	}
	kvOffset := len(promptInputs) - len(kvSerialized)
	for i, ct := range kvSerialized {
		donated, err := DonateTensorBuffer(ct, r.backend, 0)
		if err != nil {
			promptTensor.FinalizeAll()
			if seqLenTensor != nil {
				seqLenTensor.FinalizeAll()
			}
			return genResult{}, err
		}
		promptInputs[kvOffset+i] = donated
	}
	kvCacheTensors = nil // buffers donated into promptExec
	onnxKVTensors = nil

	prefillStart := time.Now()
	outputs, err := promptExec.Call(promptInputs...)
	promptTensor.FinalizeAll()
	if seqLenTensor != nil {
		seqLenTensor.FinalizeAll()
	}
	if err != nil {
		return genResult{}, fmt.Errorf("prompt prefill failed: %w", err)
	}

	firstToken := outputs[0]
	if r.onnxState != nil {
		onnxKVTensors = outputs[1:]
	} else {
		kvCacheTensors = r.kvCacheConfig.DeserializeTensors(outputs[1:])
	}

	predicted, err := extractSingleToken(firstToken)
	firstToken.FinalizeAll()
	if err != nil {
		return genResult{}, err
	}

	ttft := time.Since(prefillStart)

	totalSteps := maxGenTokens
	if ref != nil {
		totalSteps = len(ref.tokenIDs)
		if ref.expectStop {
			totalSteps++
		}
		if totalSteps == 0 {
			totalSteps = 1
		}
	}

	allGenIDs := make([]int, 0, totalSteps)
	displayIDs := make([]int, 0, totalSteps)
	allGenIDs = append(allGenIDs, predicted)
	if !r.stopTokens[predicted] {
		displayIDs = append(displayIDs, predicted)
	}

	matchedTokens := 0
	firstMismatchStep := -1
	firstMismatchGot := 0
	firstMismatchWant := 0

	checkTeacherStep := func(step, pred int) {
		if ref == nil {
			return
		}
		if step < len(ref.tokenIDs) {
			want := ref.tokenIDs[step]
			if pred == want {
				matchedTokens++
			} else if firstMismatchStep == -1 {
				firstMismatchStep = step
				firstMismatchGot = pred
				firstMismatchWant = want
			}
		} else if ref.expectStop {
			if r.stopTokens[pred] {
				matchedTokens++
			} else if firstMismatchStep == -1 {
				firstMismatchStep = step
				firstMismatchGot = pred
				firstMismatchWant = -1
			}
		}
	}

	checkTeacherStep(0, predicted)

	shouldContinue := true
	if ref == nil && r.stopTokens[predicted] {
		shouldContinue = false
	}

	var decodeTime, decodeCPUTime time.Duration
	if shouldContinue && totalSteps > 1 {
		genExec, err := r.getGenExec()
		if err != nil {
			return genResult{}, err
		}

		// Pre-compile genExec before starting decode timers so initial decode JIT compilation
		// is discounted from decodeTime, decodeCPUTime, and totalTime.
		var initialKVSer []*tensors.Tensor
		if r.onnxState != nil {
			initialKVSer = onnxKVTensors
		} else {
			initialKVSer, err = r.kvCacheConfig.SerializeTensors(kvCacheTensors)
			if err != nil {
				return genResult{}, err
			}
		}
		genShapes := make([]shapes.Shape, 2+len(initialKVSer))
		genShapes[0] = shapes.Make(dtypes.Int32, 1)
		genShapes[1] = shapes.Make(dtypes.Int32)
		for i, ct := range initialKVSer {
			genShapes[i+2] = ct.Shape()
		}
		if compiled, dur, err := r.ensureCompiled(genExec, "gen", false, genShapes); err != nil {
			return genResult{}, fmt.Errorf("decode compile failed: %w", err)
		} else if compiled {
			compileTime += dur
			compileCount++
		}

		decodeStart := time.Now()
		decodeStartCPU := support.CPUTime()
		var decodeCompileWall, decodeCompileCPU time.Duration

		for step := 1; step < totalSteps; step++ {
			position := promptLen + step - 1

			cacheGrew := false
			if r.onnxState != nil {
				grown, grew, err := r.onnxState.growKVTensors(r.backend, onnxKVTensors, position+1)
				if err != nil {
					return genResult{}, err
				}
				onnxKVTensors = grown
				kvSerialized = onnxKVTensors
				cacheGrew = grew
				if !r.onnxState.shareBuffer {
					// Growing KV cache changes shape every step.
					cacheGrew = true
				}
			} else {
				padded, err := r.kvCacheConfig.PadTensors(kvCacheTensors, position+1)
				if err != nil {
					return genResult{}, err
				}
				for path, oldT := range kvCacheTensors {
					if newT, ok := padded[path]; ok && newT != oldT {
						oldT.FinalizeAll()
						cacheGrew = true
					}
				}
				kvCacheTensors = padded

				kvSerialized, err = r.kvCacheConfig.SerializeTensors(kvCacheTensors)
				if err != nil {
					return genResult{}, err
				}
			}

			if cacheGrew {
				cWallStart := time.Now()
				cCPUStart := support.CPUTime()
				for i, ct := range kvSerialized {
					genShapes[i+2] = ct.Shape()
				}
				compiled, dur, err := r.ensureCompiled(genExec, "gen", false, genShapes)
				if err != nil {
					return genResult{}, fmt.Errorf("decode compile at step %d (position %d) failed: %w", step, position, err)
				}
				if compiled {
					compileTime += dur
					compileCount++
					decodeCompileWall += time.Since(cWallStart)
					decodeCompileCPU += support.CPUTime() - cCPUStart
				}
			}

			var prevToken int
			if ref != nil {
				prevToken = ref.tokenIDs[step-1]
			} else {
				prevToken = predicted
			}
			prevTokenTensor := tensors.FromValue([]int32{int32(prevToken)})
			positionTensor := tensors.FromValue(int32(position))

			stepInputs := make([]any, 2+len(kvSerialized))
			stepInputs[0] = prevTokenTensor
			stepInputs[1] = positionTensor
			for i, ct := range kvSerialized {
				donated, err := DonateTensorBuffer(ct, r.backend, 0)
				if err != nil {
					prevTokenTensor.FinalizeAll()
					positionTensor.FinalizeAll()
					return genResult{}, err
				}
				stepInputs[i+2] = donated
			}
			kvCacheTensors = nil // buffers donated into genExec
			onnxKVTensors = nil

			outputs, err := genExec.Call(stepInputs...)
			prevTokenTensor.FinalizeAll()
			positionTensor.FinalizeAll()
			if err != nil {
				return genResult{}, fmt.Errorf("generation step %d (position %d) failed: %w", step, position, err)
			}

			nextToken := outputs[0]
			if r.onnxState != nil {
				onnxKVTensors = outputs[1:]
			} else {
				kvCacheTensors = r.kvCacheConfig.DeserializeTensors(outputs[1:])
			}

			predicted, err = extractSingleToken(nextToken)
			nextToken.FinalizeAll()
			if err != nil {
				return genResult{}, err
			}

			allGenIDs = append(allGenIDs, predicted)
			if !r.stopTokens[predicted] {
				displayIDs = append(displayIDs, predicted)
			}

			checkTeacherStep(step, predicted)

			if ref == nil && r.stopTokens[predicted] {
				break
			}
		}

		endCPU := support.CPUTime()
		decodeTime = max(time.Since(decodeStart)-decodeCompileWall, 0)
		decodeCPUTime = max((endCPU-decodeStartCPU)-decodeCompileCPU, 0)
	}

	totalTime := ttft + decodeTime

	rawText := r.tokenizer.Decode(displayIDs)
	stoppedOnEOS := len(allGenIDs) > 0 && r.stopTokens[allGenIDs[len(allGenIDs)-1]]

	res := genResult{
		text:          strings.TrimSpace(rawText),
		rawText:       rawText,
		allGenIDs:     allGenIDs,
		stoppedOnEOS:  stoppedOnEOS,
		promptTokens:  promptLen,
		bucketLen:     bucketLen,
		genTokens:     len(allGenIDs),
		ttft:          ttft,
		decodeTime:    decodeTime,
		decodeCPUTime: decodeCPUTime,
		totalTime:     totalTime,
		compileTime:   compileTime,
		compileCount:  compileCount,
	}
	if ref != nil {
		comparedTotal := len(ref.tokenIDs)
		if ref.expectStop {
			comparedTotal++
		}
		res.teacherForced = true
		res.teacherMatchedTokens = matchedTokens
		res.teacherTotalTokens = comparedTotal
		res.teacherExactMatch = comparedTotal > 0 && matchedTokens == comparedTotal
		res.firstMismatchStep = firstMismatchStep
		res.firstMismatchGot = firstMismatchGot
		res.firstMismatchWant = firstMismatchWant
	}
	return res, nil
}

type ollamaRunner struct {
	client          *ollamaclient.Client
	model           string
	version         string
	runner          string
	raw             bool
	hasDraft        bool
	draftBlock      int
	draftNumPredict *int
	template        chatTemplate
	systemPrompt    string
	stopTokens      []string
}

// hasOllamaDraft reports whether an Ollama model includes a speculative draft model:
// either a `DRAFT ` directive in Modelfile (GGUF/llamacpp) or `draft.*` tensors in
// `/api/show` verbose metadata (safetensors/mlx).
func hasOllamaDraft(show *ollamaclient.ShowResponse) bool {
	if show == nil {
		return false
	}
	for _, line := range strings.Split(show.Modelfile, "\n") {
		trimmed := strings.TrimSpace(line)
		if strings.HasPrefix(strings.ToUpper(trimmed), "DRAFT ") {
			return true
		}
	}
	for _, t := range show.Tensors {
		if strings.HasPrefix(t.Name, "draft.") {
			return true
		}
	}
	return false
}

// parseOllamaDraftNumPredict extracts an explicit `draft_num_predict <N>` setting from
// Ollama's `/api/show` parameters text, if present.
func parseOllamaDraftNumPredict(parameters string) (int, bool) {
	for _, line := range strings.Split(parameters, "\n") {
		fields := strings.Fields(line)
		if len(fields) >= 2 && strings.EqualFold(fields[0], "draft_num_predict") {
			if n, err := strconv.Atoi(fields[1]); err == nil {
				return n, true
			}
		}
	}
	return 0, false
}

// resolveOllamaDraftBlock determines the effective speculative block size (1 anchor + n_draft)
// and optional `options.draft_num_predict` value to send to Ollama.
//
// When hasDraft is false, drafting is inactive (blockSize=0, draftNumPredict=nil).
// When hasDraft is true:
//   - `-draft=none|off|false|""` or `-draft_block=1` disables drafting (blockSize=0, draftNumPredict=0).
//   - `-draft_block >= 2` sets blockSize=cliDraftBlock and sends draft_num_predict=cliDraftBlock-1.
//   - `-draft_block == 0` defaults to 8 on mlxrunner (dflash2Depth=7) or 5 on llamacpp
//     (Ollama's default DraftNumPredict=4, honoring any Modelfile `draft_num_predict` parameter).
func resolveOllamaDraftBlock(hasDraft bool, runner, modelfileParams string, cliDraftBlock int, cliDraftSpec string) (blockSize int, draftNumPredict *int) {
	if !hasDraft {
		return 0, nil
	}
	draftSpec := strings.TrimSpace(cliDraftSpec)
	draftLower := strings.ToLower(draftSpec)
	draftDisabled := draftSpec == "" || draftLower == "none" || draftLower == "false" || draftLower == "off"
	if draftDisabled || cliDraftBlock == 1 {
		zero := 0
		return 0, &zero
	}
	if cliDraftBlock >= 2 {
		dnp := cliDraftBlock - 1
		return cliDraftBlock, &dnp
	}
	if strings.Contains(strings.ToLower(runner), "mlx") {
		// Ollama's mlxrunner uses fixed dflash2Depth=7 (block size 8) for DFlash2 models
		// and does not read options.draft_num_predict.
		return 8, nil
	}
	if n, ok := parseOllamaDraftNumPredict(modelfileParams); ok {
		if n <= 0 {
			return 0, nil
		}
		return n + 1, &n
	}
	const defaultOllamaDraftNumPredict = 4
	dnp := defaultOllamaDraftNumPredict
	return dnp + 1, &dnp
}

func detectOllamaChatTemplate(show *ollamaclient.ShowResponse) (tmpl chatTemplate, stopTokens []string) {
	if show == nil {
		return chatTemplate{}, nil
	}
	renderer := strings.ToLower(show.Renderer)
	arch := ""
	if v, ok := show.ModelInfo["general.architecture"].(string); ok {
		arch = strings.ToLower(v)
	}
	rawTmpl := show.Template
	addBOS := false
	if v, ok := show.ModelInfo["tokenizer.ggml.add_bos_token"].(bool); ok {
		addBOS = v
	}

	switch {
	case strings.Contains(renderer, "glimmer") || strings.Contains(arch, "glimmer"):
		tmpl = chatTemplate{
			bosPrefix:    "<|begin_of_text|>",
			systemPrefix: "<|start|>system<|message|>",
			systemSuffix: "<|eot|>",
			userPrefix:   "<|start|>user<|message|>",
			suffix:       "<|eot|><|start|>assistant to=user<|message|>",
			stopToken:    "<|eot|>",
		}
		stopTokens = []string{"<|eot|>", "<|end_of_text|>"}
	case strings.Contains(renderer, "gemma4") || strings.Contains(rawTmpl, "<|turn>"):
		tmpl = chatTemplate{
			bosPrefix:    "<bos>",
			systemPrefix: "<|turn>system\n",
			systemSuffix: "<turn|>\n",
			userPrefix:   "<|turn>user\n",
			suffix:       "<turn|>\n<|turn>model\n",
			stopToken:    "<turn|>",
		}
		stopTokens = []string{"<turn|>"}
	case strings.Contains(arch, "gemma") || strings.Contains(rawTmpl, "<start_of_turn>"):
		tmpl = chatTemplate{
			bosPrefix:    "<bos>",
			systemPrefix: "<start_of_turn>system\n",
			systemSuffix: "<end_of_turn>\n",
			userPrefix:   "<start_of_turn>user\n",
			suffix:       "<end_of_turn>\n<start_of_turn>model\n",
			stopToken:    "<end_of_turn>",
		}
		stopTokens = []string{"<end_of_turn>"}
	case strings.Contains(arch, "qwen") || strings.Contains(rawTmpl, "<|im_start|>"):
		tmpl = chatTemplate{
			systemPrefix: "<|im_start|>system\n",
			systemSuffix: "<|im_end|>\n",
			userPrefix:   "<|im_start|>user\n",
			suffix:       "<|im_end|>\n<|im_start|>assistant\n",
			stopToken:    "<|im_end|>",
		}
		stopTokens = []string{"<|im_end|>"}
	}
	if addBOS {
		// Ollama automatically prepends BOS in raw mode when add_bos_token is true.
		tmpl.bosPrefix = ""
	}
	return tmpl, stopTokens
}

func newOllamaRunner(baseURL, modelName string, raw bool, refDate time.Time, modelRunner *generatorRunner) (*ollamaRunner, error) {
	client := ollamaclient.New(baseURL)
	ver, err := client.Version(context.Background())
	if err != nil {
		return nil, fmt.Errorf("failed to connect to Ollama at %s: %w", client.BaseURL(), err)
	}
	r := &ollamaRunner{
		client:  client,
		model:   modelName,
		version: ver,
		raw:     raw,
	}
	show, showErr := client.Show(context.Background(), modelName)
	if showErr == nil && show != nil {
		r.runner = show.Details.Runner
		r.hasDraft = hasOllamaDraft(show)
		r.draftBlock, r.draftNumPredict = resolveOllamaDraftBlock(
			r.hasDraft, r.runner, show.Parameters, *flagDraftBlock, *flagDraft,
		)
	}
	metaParts := []string{fmt.Sprintf("raw=%t", raw)}
	if r.runner != "" {
		metaParts = append(metaParts, fmt.Sprintf("runner=%s", r.runner))
	}
	if r.draftBlock >= 2 {
		metaParts = append(metaParts, fmt.Sprintf("draft_block=%d", r.draftBlock))
	} else if r.hasDraft {
		metaParts = append(metaParts, "draft=disabled")
	}
	fmt.Printf("- Ollama: %s (version %s), model %q (%s)\n", client.BaseURL(), ver, modelName, strings.Join(metaParts, ", "))
	if raw {
		if showErr != nil {
			return nil, fmt.Errorf("failed to inspect Ollama model %q for -ollama_raw: %w", modelName, showErr)
		}
		tmpl, stops := detectOllamaChatTemplate(show)
		if modelRunner != nil {
			tmpl = modelRunner.template
			if v, ok := show.ModelInfo["tokenizer.ggml.add_bos_token"].(bool); ok && v {
				tmpl.bosPrefix = ""
			}
			r.systemPrompt = modelRunner.systemPrompt
		} else {
			r.systemPrompt = resolveSystemPrompt(*flagSystemPrompt, refDate, func(opts tokenizers.DefaultSystemPromptOptions) (string, error) {
				if ct, ok := show.ModelInfo["tokenizer.chat_template"].(string); ok && strings.TrimSpace(ct) != "" {
					return tokenizers.ExtractDefaultSystemPrompt(ct, opts)
				}
				return "", tokenizers.ErrNoChatTemplate
			})
		}
		if len(stops) == 0 && tmpl.stopToken != "" {
			stops = []string{tmpl.stopToken}
		}
		r.template = tmpl
		r.stopTokens = stops
	}
	return r, nil
}

func (o *ollamaRunner) generate(record promptExample, maxPromptTokens, maxGenTokens int) (*ollamaclient.GenerateResponse, error) {
	temp := 0.0
	numPredict := maxGenTokens
	numCtx := maxPromptTokens + maxGenTokens
	req := &ollamaclient.GenerateRequest{
		Model: o.model,
		Options: &ollamaclient.Options{
			Temperature:     &temp,
			NumPredict:      &numPredict,
			NumCtx:          &numCtx,
			DraftNumPredict: o.draftNumPredict,
		},
	}
	if o.raw {
		req.Raw = true
		req.Prompt = o.template.fullPrefix(o.systemPrompt) + record.Prompt + o.template.suffix
		req.Options.Stop = o.stopTokens
	} else {
		think := false
		req.Prompt = record.Prompt
		req.Think = &think
		if *flagSystemPrompt != "#auto" && *flagSystemPrompt != "" {
			req.System = *flagSystemPrompt
		}
	}
	return o.client.Generate(context.Background(), req)
}

func firstDiffByte(a, b string) int {
	n := min(len(a), len(b))
	for i := range n {
		if a[i] != b[i] {
			return i
		}
	}
	if len(a) != len(b) {
		return n
	}
	return -1
}

func durationFromSec(sec float64) time.Duration {
	return time.Duration(sec * float64(time.Second))
}

func main() {
	profFlags := commandline.CreateProfileFlags()
	klog.InitFlags(nil)
	flag.Parse()
	if err := profFlags.Setup(); err != nil {
		klog.Fatalf("Failed to configure profiling flags: %+v", err)
	}

	if *flagExample < 1 {
		klog.Fatalf("-ex must be >= 1, got %d", *flagExample)
	}
	if *flagWarmup < 0 {
		klog.Fatalf("-warmup must be >= 0, got %d", *flagWarmup)
	}

	datasetName, err := normalizeDatasetName(*flagDataset)
	if err != nil {
		klog.Fatalf("%v", err)
	}

	if *flagModel != "" || *flagOllama != "" || *flagORT != "" {
		if *flagPromptTokens <= 0 {
			klog.Fatalf("-prompt_tokens must be > 0, got %d", *flagPromptTokens)
		}
		if *flagGenTokens <= 0 {
			klog.Fatalf("-gen_tokens must be > 0, got %d", *flagGenTokens)
		}
	}

	var teacherSaved *savedBenchmark
	if *flagTeacherForced != "" {
		var err error
		teacherSaved, err = loadBenchmark(*flagTeacherForced)
		if err != nil {
			fmt.Fprintf(os.Stderr, "\n%v\n", err)
			os.Exit(1)
		}
		if *flagModel == "" {
			fmt.Fprintf(os.Stderr, "WARNING: -teacher_forced=%q has no effect without -model\n", *flagTeacherForced)
		} else {
			for _, warn := range validateTeacherForced(teacherSaved, *flagTeacherForced, datasetName, *flagPromptTokens, *flagGenTokens, *flagExample, *flagNum) {
				fmt.Fprintf(os.Stderr, "WARNING: %s\n", warn)
			}
		}
	}

	if *flagSave != "" && *flagModel == "" && *flagOllama == "" && *flagORT == "" {
		fmt.Fprintf(os.Stderr, "WARNING: -save=%q has no effect without -model, -ollama, or -ort\n", *flagSave)
	}

	refDate := time.Now()
	if teacherSaved != nil {
		if d := teacherSaved.parsedDate(); !d.IsZero() {
			refDate = d
		}
	}

	var runner *generatorRunner
	var profSession *commandline.ProfileSession
	if *flagModel != "" {
		teacherDraftBlock := 0
		if teacherSaved != nil {
			teacherDraftBlock = teacherSaved.Flags.DraftBlock
		}
		var err error
		runner, err = newGeneratorRunner(*flagModel, refDate, teacherDraftBlock)
		if err != nil {
			fmt.Fprintf(os.Stderr, "\n%v\n", err)
			os.Exit(1)
		}
		defer runner.close()
		profSession, err = profFlags.Start(runner.backend)
		if err != nil {
			fmt.Fprintf(os.Stderr, "\nFailed to start profiler: %+v\n", err)
			os.Exit(1)
		}
		defer func() {
			if err := profSession.Finish(); err != nil {
				fmt.Fprintf(os.Stderr, "\nFailed to finish profiling: %+v\n", err)
			}
		}()
	}

	var ollama *ollamaRunner
	if *flagOllama != "" {
		var err error
		ollama, err = newOllamaRunner(*flagOllamaHost, *flagOllama, *flagOllamaRaw, refDate, runner)
		if err != nil {
			fmt.Fprintf(os.Stderr, "\n%v\n", err)
			os.Exit(1)
		}
		if runner == nil {
			fmt.Println()
		}
	}

	var ortRun *ortRunner
	if *flagORT != "" {
		var err error
		ortRun, err = newORTRunner(*flagORT, *flagORTEP, *flagORTLib, refDate)
		if err != nil {
			fmt.Fprintf(os.Stderr, "\n%v\n", err)
			os.Exit(1)
		}
		defer ortRun.close()
		if runner == nil && ollama == nil {
			fmt.Println()
		}
	}

	if teacherSaved != nil && runner != nil {
		refDesc := ""
		if teacherSaved.Flags.Ollama != "" {
			refDesc = fmt.Sprintf("ollama=%q", teacherSaved.Flags.Ollama)
		} else if teacherSaved.Flags.ORT != "" {
			refDesc = fmt.Sprintf("ort=%q (%s)", teacherSaved.Flags.ORT, teacherSaved.Flags.ORTEP)
		} else if teacherSaved.Flags.Model != "" {
			refDesc = fmt.Sprintf("model=%q", teacherSaved.Flags.Model)
		}
		draftDesc := ""
		if teacherSaved.Flags.DraftBlock >= 2 {
			draftDesc = fmt.Sprintf(", draft_block=%d", teacherSaved.Flags.DraftBlock)
		}
		fmt.Printf("- Teacher-forced reference: %q (%d examples, %s, prompt_tokens=%d, gen_tokens=%d%s)\n\n",
			*flagTeacherForced, len(teacherSaved.Examples), refDesc,
			teacherSaved.Flags.PromptTokens, teacherSaved.Flags.GenTokens, draftDesc)
	}

	var savedOut *savedBenchmark
	if *flagSave != "" && (runner != nil || ollama != nil || ortRun != nil) {
		flags := savedFlags{
			Num:           *flagNum,
			Example:       *flagExample,
			Warmup:        *flagWarmup,
			Dataset:       datasetName,
			Model:         *flagModel,
			Ollama:        *flagOllama,
			ORT:           *flagORT,
			PromptTokens:  *flagPromptTokens,
			GenTokens:     *flagGenTokens,
			DonateStore:   *flagDonateStore,
			MMap:          *flagMMap,
			ForceF32:      *flagForceF32,
			TeacherForced: *flagTeacherForced,
		}
		if runner != nil {
			flags.Backend = runner.backend.Description()
			flags.SystemPrompt = runner.systemPrompt
			flags.Draft = runner.draftName
			if runner.drafter != nil {
				flags.DraftBlock = runner.drafter.BlockSize()
			}
		} else if ortRun != nil {
			flags.SystemPrompt = ortRun.systemPrompt
		} else if ollama != nil && ollama.raw {
			flags.SystemPrompt = ollama.systemPrompt
		} else if *flagSystemPrompt != "#auto" {
			flags.SystemPrompt = *flagSystemPrompt
		}
		if ollama != nil {
			flags.OllamaHost = ollama.client.BaseURL()
			flags.OllamaVersion = ollama.version
			flags.OllamaRunner = ollama.runner
			flags.OllamaRaw = ollama.raw
			if flags.DraftBlock == 0 && ollama.draftBlock >= 2 {
				flags.DraftBlock = ollama.draftBlock
			}
		}
		if ortRun != nil {
			flags.ORTEP = ortRun.ep
			flags.ORTVersion = ortRun.version
		}
		savedOut = &savedBenchmark{
			CreatedAt: time.Now().Format(time.RFC3339),
			Flags:     flags,
			Examples:  make(map[int]*savedExample),
		}
	}

	examplesIter, err := iterDatasetExamples(datasetName)
	if err != nil {
		klog.Fatalf("Failed to open dataset %q: %+v", datasetName, err)
	}
	recordIdx := 0
	count := 0
	type gomlxTotals struct {
		promptTokens, genTokens, decodeTokens     int
		draftSteps, draftProposed, draftAccepted  int
		draftPosAccepted                          []int
		ttft, decodeTime, decodeCPUTime, totalTime time.Duration
	}
	type ollamaTotals struct {
		promptTokens, genTokens int
		prefillTime, decodeTime, wallTime time.Duration
	}
	type ortTotals struct {
		promptTokens, genTokens, decodeTokens int
		prefillTime, decodeTime, decodeCPUTime, wallTime time.Duration
	}
	var allGoMLX, warmGoMLX gomlxTotals
	var totalCompileTime time.Duration
	var totalCompileCount int
	var allOllama, warmOllama ollamaTotals
	var allORT, warmORT ortTotals
	var exactMatches int

	// Teacher-forced tracking & saved baseline accumulation.
	var teacherCompared, teacherExactMatches, teacherMatchedTokens, teacherTotalTokens int
	var savedOllamaCount, savedORTCount, savedGoMLXCount int
	var allSavedOllama, warmSavedOllama ollamaTotals
	var allSavedORT, warmSavedORT ortTotals
	var allSavedGoMLX, warmSavedGoMLX gomlxTotals

	if *flagCPUProf != "" {
		f, err := os.Create(*flagCPUProf)
		if err != nil {
			klog.Fatalf("Could not create CPU profile %q: %v", *flagCPUProf, err)
		}
		defer f.Close()
		if err := pprof.StartCPUProfile(f); err != nil {
			klog.Fatalf("Could not start CPU profile: %v", err)
		}
		defer pprof.StopCPUProfile()
	}

	for record, err := range examplesIter {
		if err != nil {
			klog.Fatalf("Failed to read record: %+v", err)
		}
		recordIdx++
		if recordIdx < *flagExample {
			continue
		}
		if *flagNum > 0 && count >= *flagNum {
			break
		}
		count++
		if !*flagQuiet {
			fmt.Printf("=== Example #%d [%s] ===\n", recordIdx, record.Category)
			fmt.Printf("Instruction:\n%s\n", record.Instruction)
			if record.Context != "" {
				fmt.Printf("\n%s:\n%s\n", record.ContextLabel, record.Context)
			}
			fmt.Printf("\n%s:\n%s\n", record.ReferenceLabel, record.Reference)
		} else if runner != nil || ollama != nil || ortRun != nil {
			if *flagNum > 0 {
				fmt.Printf("\r- Generating example %d/%d...%s", count, *flagNum, humanize.EraseToEndOfLine)
			} else {
				fmt.Printf("\r- Generating example %d...%s", count, humanize.EraseToEndOfLine)
			}
		}

		var savedExOut *savedExample
		if savedOut != nil {
			savedExOut = &savedExample{Category: record.Category}
			savedOut.Examples[recordIdx] = savedExOut
		}

		var gomlxText string
		if runner != nil {
			var (
				res     genResult
				ref     *teacherRef
				savedEx *savedExample
			)
			if teacherSaved != nil {
				savedEx = teacherSaved.Examples[recordIdx]
				savedModelName := teacherSaved.Flags.Model
				if savedEx != nil && savedEx.ORT != nil {
					savedModelName = teacherSaved.Flags.ORT
				}
				ref = buildTeacherRef(runner.tokenizer, runner.stopTokens, savedEx, savedModelName, *flagModel, *flagGenTokens)
			}
			res, err = runner.generate(record, *flagPromptTokens, *flagGenTokens, ref)
			if err != nil {
				klog.Fatalf("Failed to generate with GoMLX for example #%d: %+v", recordIdx, err)
			}
			totalCompileTime += res.compileTime
			totalCompileCount += res.compileCount
			gomlxText = res.text
			decodeToks := max(res.genTokens-1, 0)
			addGoMLX := func(dst *gomlxTotals) {
				dst.promptTokens += res.promptTokens
				dst.genTokens += res.genTokens
				dst.decodeTokens += decodeToks
				dst.draftSteps += res.draftSteps
				dst.draftProposed += res.draftProposed
				dst.draftAccepted += res.draftAccepted
				if len(res.draftPosAccepted) > len(dst.draftPosAccepted) {
					grown := make([]int, len(res.draftPosAccepted))
					copy(grown, dst.draftPosAccepted)
					dst.draftPosAccepted = grown
				}
				for i, c := range res.draftPosAccepted {
					dst.draftPosAccepted[i] += c
				}
				dst.ttft += res.ttft
				dst.decodeTime += res.decodeTime
				dst.decodeCPUTime += res.decodeCPUTime
				dst.totalTime += res.totalTime
			}
			addGoMLX(&allGoMLX)
			if count > *flagWarmup {
				addGoMLX(&warmGoMLX)
			}

			var prefillTPS, decodeTPS, cpuCores float64
			var cpuPerTok time.Duration
			if res.ttft.Seconds() > 0 {
				prefillTPS = float64(res.promptTokens) / res.ttft.Seconds()
			}
			if decodeToks > 0 {
				if res.decodeTime.Seconds() > 0 {
					decodeTPS = float64(decodeToks) / res.decodeTime.Seconds()
					cpuCores = res.decodeCPUTime.Seconds() / res.decodeTime.Seconds()
				}
				cpuPerTok = res.decodeCPUTime / time.Duration(decodeToks)
			}

			if res.teacherForced {
				teacherCompared++
				teacherMatchedTokens += res.teacherMatchedTokens
				teacherTotalTokens += res.teacherTotalTokens
				if res.teacherExactMatch {
					teacherExactMatches++
				}
				if savedEx.Ollama != nil {
					savedOllamaCount++
					prefillDur := durationFromSec(savedEx.Ollama.PrefillDurationSec)
					decodeDur := durationFromSec(savedEx.Ollama.DecodeDurationSec)
					wallDur := durationFromSec(savedEx.Ollama.WallDurationSec)
					add := func(dst *ollamaTotals) {
						dst.promptTokens += savedEx.Ollama.PromptTokens
						dst.genTokens += savedEx.Ollama.GenTokens
						dst.prefillTime += prefillDur
						dst.decodeTime += decodeDur
						dst.wallTime += wallDur
					}
					add(&allSavedOllama)
					if count > *flagWarmup {
						add(&warmSavedOllama)
					}
				} else if savedEx.ORT != nil {
					savedORTCount++
					prefillDur := durationFromSec(savedEx.ORT.PrefillDurationSec)
					decodeDur := durationFromSec(savedEx.ORT.DecodeDurationSec)
					wallDur := durationFromSec(savedEx.ORT.WallDurationSec)
					sDecToks := max(savedEx.ORT.GenTokens-1, 0)
					add := func(dst *ortTotals) {
						dst.promptTokens += savedEx.ORT.PromptTokens
						dst.genTokens += savedEx.ORT.GenTokens
						dst.decodeTokens += sDecToks
						dst.prefillTime += prefillDur
						dst.decodeTime += decodeDur
						dst.wallTime += wallDur
					}
					add(&allSavedORT)
					if count > *flagWarmup {
						add(&warmSavedORT)
					}
				} else if savedEx.GoMLX != nil {
					savedGoMLXCount++
					ttftDur := durationFromSec(savedEx.GoMLX.TTFTDurationSec)
					decodeDur := durationFromSec(savedEx.GoMLX.DecodeDurationSec)
					totalDur := durationFromSec(savedEx.GoMLX.TotalDurationSec)
					sDecToks := max(savedEx.GoMLX.GenTokens-1, 0)
					add := func(dst *gomlxTotals) {
						dst.promptTokens += savedEx.GoMLX.PromptTokens
						dst.genTokens += savedEx.GoMLX.GenTokens
						dst.decodeTokens += sDecToks
						dst.ttft += ttftDur
						dst.decodeTime += decodeDur
						dst.totalTime += totalDur
					}
					add(&allSavedGoMLX)
					if count > *flagWarmup {
						add(&warmSavedGoMLX)
					}
				}
			}

			if savedExOut != nil {
				doneReason := "length"
				if res.stoppedOnEOS {
					doneReason = "stop"
				}
				run := &savedGoMLXRun{
					Text:               res.text,
					TokenIDs:           res.allGenIDs,
					DoneReason:         doneReason,
					PromptTokens:       res.promptTokens,
					GenTokens:          res.genTokens,
					TTFTDurationSec:    res.ttft.Seconds(),
					PrefillTokPerSec:   prefillTPS,
					DecodeDurationSec:  res.decodeTime.Seconds(),
					DecodeCPUTimeSec:   res.decodeCPUTime.Seconds(),
					DecodeTokPerSec:    decodeTPS,
					TotalDurationSec:   res.totalTime.Seconds(),
					CompileDurationSec: res.compileTime.Seconds(),
					CompileCount:       res.compileCount,
					DraftSteps:         res.draftSteps,
					DraftProposed:      res.draftProposed,
					DraftAccepted:      res.draftAccepted,
				}
				if res.rawText != res.text {
					run.RawResponse = res.rawText
				}
				if res.teacherForced {
					exact := res.teacherExactMatch
					run.TeacherMatchedToks = res.teacherMatchedTokens
					run.TeacherTotalToks = res.teacherTotalTokens
					run.TeacherExactMatch = &exact
				}
				savedExOut.GoMLX = run
			}

			if !*flagQuiet {
				header := "Generated Response"
				if res.teacherForced {
					header = "Generated Response (GoMLX, teacher-forced predictions)"
				} else if ollama != nil || ortRun != nil {
					header = "Generated Response (GoMLX)"
				}
				fmt.Printf("\n%s:\n%s\n", header, res.text)
				promptDesc := fmt.Sprintf("%d tok", res.promptTokens)
				if res.bucketLen > res.promptTokens {
					promptDesc = fmt.Sprintf("%d tok (bucket=%d)", res.promptTokens, res.bucketLen)
				}
				compileDesc := ""
				if res.compileCount > 0 {
					compileDesc = fmt.Sprintf(", compile=%s (%d)", humanize.Duration(res.compileTime), res.compileCount)
				}
				draftDesc := ""
				if res.draftSteps > 0 {
					accPct := 0.0
					if res.draftProposed > 0 {
						accPct = 100.0 * float64(res.draftAccepted) / float64(res.draftProposed)
					}
					meanLen := float64(res.draftAccepted+res.draftSteps) / float64(res.draftSteps)
					draftDesc = fmt.Sprintf(", draft=%.2f tok/step (%.1f%% acc, %d steps)", meanLen, accPct, res.draftSteps)
				}
				fmt.Printf("\n[GoMLX Stats: prompt=%s, gen=%d tok, TTFT=%s (%.2f tok/s), decode=%s (%.2f tok/s, CPUTime/tok=%s, avg_cores=%.2f), total=%s%s%s, MaxRSS=%s]\n",
					promptDesc, res.genTokens,
					humanize.Duration(res.ttft), prefillTPS,
					humanize.Duration(res.decodeTime), decodeTPS,
					humanize.Duration(cpuPerTok), cpuCores,
					humanize.Duration(res.totalTime),
					compileDesc, draftDesc,
					humanize.Bytes(support.MaxRSS()))

				if res.teacherForced {
					if res.teacherExactMatch {
						fmt.Printf("\n[Teacher-forced (%s): EXACT MATCH (%d/%d tokens)]\n",
							ref.source, res.teacherMatchedTokens, res.teacherTotalTokens)
					} else {
						pct := 0.0
						if res.teacherTotalTokens > 0 {
							pct = 100.0 * float64(res.teacherMatchedTokens) / float64(res.teacherTotalTokens)
						}
						formatTok := func(id int) string {
							if id < 0 {
								return "<STOP>"
							}
							return fmt.Sprintf("%q (id=%d)", runner.tokenizer.Decode([]int{id}), id)
						}
						fmt.Printf("\nSaved Reference (%s):\n%s\n", ref.source, ref.text)
						fmt.Printf("\n[Teacher-forced (%s): DIFFERS — matched %d/%d tokens (%.1f%%), first diff at token %d (GoMLX=%s vs Ref=%s)]\n",
							ref.source, res.teacherMatchedTokens, res.teacherTotalTokens, pct,
							res.firstMismatchStep, formatTok(res.firstMismatchGot), formatTok(res.firstMismatchWant))
					}
					if savedEx.Ollama != nil && ollama == nil {
						fmt.Printf("[Saved Ollama Stats: prompt=%d tok, gen=%d tok, prefill=%s (%.2f tok/s), decode=%s (%.2f tok/s), wall=%s]\n",
							savedEx.Ollama.PromptTokens, savedEx.Ollama.GenTokens,
							humanize.Duration(durationFromSec(savedEx.Ollama.PrefillDurationSec)), savedEx.Ollama.PrefillTokPerSec,
							humanize.Duration(durationFromSec(savedEx.Ollama.DecodeDurationSec)), savedEx.Ollama.DecodeTokPerSec,
							humanize.Duration(durationFromSec(savedEx.Ollama.WallDurationSec)))
					} else if savedEx.ORT != nil && ortRun == nil {
						fmt.Printf("[Saved ORT Stats: prompt=%d tok, gen=%d tok, prefill=%s (%.2f tok/s), decode=%s (%.2f tok/s), wall=%s]\n",
							savedEx.ORT.PromptTokens, savedEx.ORT.GenTokens,
							humanize.Duration(durationFromSec(savedEx.ORT.PrefillDurationSec)), savedEx.ORT.PrefillTokPerSec,
							humanize.Duration(durationFromSec(savedEx.ORT.DecodeDurationSec)), savedEx.ORT.DecodeTokPerSec,
							humanize.Duration(durationFromSec(savedEx.ORT.WallDurationSec)))
					}
				} else if teacherSaved != nil {
					fmt.Printf("\n[Teacher-forced: example #%d not in saved file, ran free-running]\n", recordIdx)
				}
			}
		}

		var ollamaText string
		if ollama != nil {
			ores, err := ollama.generate(record, *flagPromptTokens, *flagGenTokens)
			if err != nil {
				klog.Fatalf("Failed to generate with Ollama for example #%d: %+v", recordIdx, err)
			}
			ollamaText = strings.TrimSpace(ores.Response)
			addOllama := func(dst *ollamaTotals) {
				dst.promptTokens += ores.PromptEvalCount
				dst.genTokens += ores.EvalCount
				dst.prefillTime += ores.PromptEvalDuration
				dst.decodeTime += ores.EvalDuration
				dst.wallTime += ores.WallDuration
			}
			addOllama(&allOllama)
			if count > *flagWarmup {
				addOllama(&warmOllama)
			}

			if savedExOut != nil {
				run := &savedOllamaRun{
					Text:               ollamaText,
					DoneReason:         ores.DoneReason,
					PromptTokens:       ores.PromptEvalCount,
					GenTokens:          ores.EvalCount,
					PrefillDurationSec: ores.PromptEvalDuration.Seconds(),
					PrefillTokPerSec:   ores.PrefillTokensPerSec(),
					DecodeDurationSec:  ores.EvalDuration.Seconds(),
					DecodeTokPerSec:    ores.DecodeTokensPerSec(),
					WallDurationSec:    ores.WallDuration.Seconds(),
					LoadDurationSec:    ores.LoadDuration.Seconds(),
				}
				if ores.Response != ollamaText {
					run.RawResponse = ores.Response
				}
				savedExOut.Ollama = run
			}

			if !*flagQuiet {
				header := "Generated Response"
				if runner != nil {
					header = "Generated Response (Ollama)"
				}
				fmt.Printf("\n%s:\n%s\n", header, ollamaText)
				fmt.Printf("\n[Ollama Stats: prompt=%d tok, gen=%d tok, prefill=%s (%.2f tok/s), decode=%s (%.2f tok/s), wall=%s]\n",
					ores.PromptEvalCount, ores.EvalCount,
					humanize.Duration(ores.PromptEvalDuration), ores.PrefillTokensPerSec(),
					humanize.Duration(ores.EvalDuration), ores.DecodeTokensPerSec(),
					humanize.Duration(ores.WallDuration))
			}
		}

		var ortText string
		if ortRun != nil {
			ores, err := ortRun.generate(record, *flagPromptTokens, *flagGenTokens)
			if err != nil {
				klog.Fatalf("Failed to generate with ORT for example #%d: %+v", recordIdx, err)
			}
			ortText = ores.text
			decodeToks := max(ores.genTokens-1, 0)
			addORT := func(dst *ortTotals) {
				dst.promptTokens += ores.promptTokens
				dst.genTokens += ores.genTokens
				dst.decodeTokens += decodeToks
				dst.prefillTime += ores.ttft
				dst.decodeTime += ores.decodeTime
				dst.decodeCPUTime += ores.decodeCPUTime
				dst.wallTime += ores.totalTime
			}
			addORT(&allORT)
			if count > *flagWarmup {
				addORT(&warmORT)
			}

			var prefillTPS, decodeTPS, cpuCores float64
			var cpuPerTok time.Duration
			if ores.ttft.Seconds() > 0 {
				prefillTPS = float64(ores.promptTokens) / ores.ttft.Seconds()
			}
			if decodeToks > 0 {
				if ores.decodeTime.Seconds() > 0 {
					decodeTPS = float64(decodeToks) / ores.decodeTime.Seconds()
					cpuCores = ores.decodeCPUTime.Seconds() / ores.decodeTime.Seconds()
				}
				cpuPerTok = ores.decodeCPUTime / time.Duration(decodeToks)
			}

			if savedExOut != nil {
				doneReason := "length"
				if ores.stoppedOnEOS {
					doneReason = "stop"
				}
				run := &savedORTRun{
					Text:               ores.text,
					TokenIDs:           ores.allGenIDs,
					DoneReason:         doneReason,
					PromptTokens:       ores.promptTokens,
					GenTokens:          ores.genTokens,
					PrefillDurationSec: ores.ttft.Seconds(),
					PrefillTokPerSec:   prefillTPS,
					DecodeDurationSec:  ores.decodeTime.Seconds(),
					DecodeCPUTimeSec:   ores.decodeCPUTime.Seconds(),
					DecodeTokPerSec:    decodeTPS,
					WallDurationSec:    ores.totalTime.Seconds(),
				}
				if ores.rawText != ores.text {
					run.RawResponse = ores.rawText
				}
				savedExOut.ORT = run
			}

			if !*flagQuiet {
				header := "Generated Response"
				if runner != nil || ollama != nil {
					header = fmt.Sprintf("Generated Response (ORT/%s)", ortRun.ep)
				}
				fmt.Printf("\n%s:\n%s\n", header, ores.text)
				fmt.Printf("\n[ORT/%s Stats: prompt=%d tok, gen=%d tok, prefill=%s (%.2f tok/s), decode=%s (%.2f tok/s, CPUTime/tok=%s, avg_cores=%.2f), wall=%s, MaxRSS=%s]\n",
					ortRun.ep, ores.promptTokens, ores.genTokens,
					humanize.Duration(ores.ttft), prefillTPS,
					humanize.Duration(ores.decodeTime), decodeTPS,
					humanize.Duration(cpuPerTok), cpuCores,
					humanize.Duration(ores.totalTime),
					humanize.Bytes(support.MaxRSS()))
			}
		}

		if runner != nil && (ollama != nil || ortRun != nil) && teacherSaved == nil {
			otherLabel, otherText := "Ollama", ollamaText
			if ollama == nil && ortRun != nil {
				otherLabel, otherText = "ORT", ortText
			}
			if gomlxText == otherText {
				exactMatches++
				if !*flagQuiet {
					fmt.Printf("\n[Comparison (%s): EXACT MATCH]\n", otherLabel)
				}
			} else if !*flagQuiet {
				diffIdx := firstDiffByte(gomlxText, otherText)
				fmt.Printf("\n[Comparison (%s): DIFFERS at byte %d (GoMLX len=%d, %s len=%d)]\n",
					otherLabel, diffIdx, len(gomlxText), otherLabel, len(otherText))
			}
		}
		if !*flagQuiet {
			fmt.Println()
		}
	}

	if runner != nil || ollama != nil || ortRun != nil {
		if *flagQuiet && count > 0 {
			fmt.Printf("\r%s", humanize.EraseToEndOfLine)
		}
		// Report warm averages skipping the first -warmup examples (when more than -warmup examples ran).
		sumGoMLX := warmGoMLX
		sumOllama := warmOllama
		sumORT := warmORT
		sumSavedOllama := warmSavedOllama
		sumSavedORT := warmSavedORT
		sumSavedGoMLX := warmSavedGoMLX
		skippedWarmup := *flagWarmup
		warmExamples := count - skippedWarmup
		if count <= *flagWarmup {
			sumGoMLX = allGoMLX
			sumOllama = allOllama
			sumORT = allORT
			sumSavedOllama = allSavedOllama
			sumSavedORT = allSavedORT
			sumSavedGoMLX = allSavedGoMLX
			skippedWarmup = 0
			warmExamples = count
		}
		sumPromptTokens, sumGenTokens, sumDecodeTokens := sumGoMLX.promptTokens, sumGoMLX.genTokens, sumGoMLX.decodeTokens
		sumTTFT, sumDecodeTime, sumDecodeCPUTime, sumTime := sumGoMLX.ttft, sumGoMLX.decodeTime, sumGoMLX.decodeCPUTime, sumGoMLX.totalTime
		sumOllamaPromptTokens, sumOllamaGenTokens := sumOllama.promptTokens, sumOllama.genTokens
		sumOllamaPrefillTime, sumOllamaDecodeTime, sumOllamaWallTime := sumOllama.prefillTime, sumOllama.decodeTime, sumOllama.wallTime
		sumORTPromptTokens, sumORTGenTokens, sumORTDecodeTokens := sumORT.promptTokens, sumORT.genTokens, sumORT.decodeTokens
		sumORTPrefillTime, sumORTDecodeTime, sumORTDecodeCPUTime, sumORTWallTime := sumORT.prefillTime, sumORT.decodeTime, sumORT.decodeCPUTime, sumORT.wallTime
		sumSavedOllamaPrompt, sumSavedOllamaGen := sumSavedOllama.promptTokens, sumSavedOllama.genTokens
		sumSavedOllamaPrefill, sumSavedOllamaDecode, sumSavedOllamaWall := sumSavedOllama.prefillTime, sumSavedOllama.decodeTime, sumSavedOllama.wallTime
		sumSavedORTPrompt, sumSavedORTGen, sumSavedORTDecodeToks := sumSavedORT.promptTokens, sumSavedORT.genTokens, sumSavedORT.decodeTokens
		sumSavedORTPrefill, sumSavedORTDecode, sumSavedORTWall := sumSavedORT.prefillTime, sumSavedORT.decodeTime, sumSavedORT.wallTime
		sumSavedGoMLXPrompt, sumSavedGoMLXGen, sumSavedGoMLXDecodeToks := sumSavedGoMLX.promptTokens, sumSavedGoMLX.genTokens, sumSavedGoMLX.decodeTokens
		sumSavedGoMLXTTFT, sumSavedGoMLXDecode, sumSavedGoMLXTotal := sumSavedGoMLX.ttft, sumSavedGoMLX.decodeTime, sumSavedGoMLX.totalTime

		var summaryOut *savedSummary
		if savedOut != nil {
			summaryOut = &savedSummary{
				ExamplesCount: count,
				WarmExamples:  warmExamples,
			}
			savedOut.Summary = summaryOut
		}

		if skippedWarmup > 0 {
			fmt.Printf("=== Summary (%d warm examples, skipping first %d) ===\n", warmExamples, skippedWarmup)
		} else if count > 1 || (count == 1 && (*flagQuiet || (runner != nil && (ollama != nil || ortRun != nil || teacherSaved != nil)))) {
			if count == 1 {
				fmt.Printf("=== Summary (1 example) ===\n")
			} else {
				fmt.Printf("=== Summary (%d examples) ===\n", count)
			}
		}
		if runner != nil {
			var avgPrefillTPS, avgDecodeTPS, avgCPUCores float64
			var avgCPUPerTok time.Duration
			if sumTTFT.Seconds() > 0 {
				avgPrefillTPS = float64(sumPromptTokens) / sumTTFT.Seconds()
			}
			if sumDecodeTokens > 0 {
				if sumDecodeTime.Seconds() > 0 {
					avgDecodeTPS = float64(sumDecodeTokens) / sumDecodeTime.Seconds()
					avgCPUCores = sumDecodeCPUTime.Seconds() / sumDecodeTime.Seconds()
				}
				avgCPUPerTok = sumDecodeCPUTime / time.Duration(sumDecodeTokens)
			}
			maxRSS := support.MaxRSS()
			if summaryOut != nil {
				summaryOut.GoMLX = &savedGoMLXSummary{
					PromptTokens:       sumPromptTokens,
					GenTokens:          sumGenTokens,
					DecodeTokens:       sumDecodeTokens,
					PrefillDurationSec: sumTTFT.Seconds(),
					PrefillTokPerSec:   avgPrefillTPS,
					DecodeDurationSec:  sumDecodeTime.Seconds(),
					DecodeCPUTimeSec:   sumDecodeCPUTime.Seconds(),
					DecodeTokPerSec:    avgDecodeTPS,
					TotalDurationSec:   sumTime.Seconds(),
					CompileDurationSec: totalCompileTime.Seconds(),
					CompileCount:       totalCompileCount,
					DraftSteps:         sumGoMLX.draftSteps,
					DraftProposed:      sumGoMLX.draftProposed,
					DraftAccepted:      sumGoMLX.draftAccepted,
					MaxRSSBytes:        maxRSS,
				}
			}
			if count > 1 || (count == 1 && (ollama != nil || ortRun != nil || teacherSaved != nil || *flagQuiet)) {
				fmt.Printf("GoMLX  - Prompt: %d tok, Gen: %d tok, Prefill: %s (%.2f tok/s), Decode: %s (%.2f tok/s, CPUTime/tok=%s, avg_cores=%.2f), Total: %s\n",
					sumPromptTokens, sumGenTokens,
					humanize.Duration(sumTTFT), avgPrefillTPS,
					humanize.Duration(sumDecodeTime), avgDecodeTPS,
					humanize.Duration(avgCPUPerTok), avgCPUCores,
					humanize.Duration(sumTime))
			}
			if sumGoMLX.draftSteps > 0 {
				accPct := 0.0
				if sumGoMLX.draftProposed > 0 {
					accPct = 100.0 * float64(sumGoMLX.draftAccepted) / float64(sumGoMLX.draftProposed)
				}
				meanLen := float64(sumGoMLX.draftAccepted+sumGoMLX.draftSteps) / float64(sumGoMLX.draftSteps)
				posSummary := ""
				if len(sumGoMLX.draftPosAccepted) > 0 {
					showN := min(len(sumGoMLX.draftPosAccepted), 6)
					parts := make([]string, showN)
					for i := range showN {
						parts[i] = fmt.Sprintf("%.3f", float64(sumGoMLX.draftPosAccepted[i])/float64(sumGoMLX.draftSteps))
					}
					posSummary = fmt.Sprintf(", acc/pos=(%s)", strings.Join(parts, ", "))
				}
				fmt.Printf("GoMLX  - Draft: %.2f tok/step (%.1f%% accepted, %d/%d draft tokens across %d steps%s)\n",
					meanLen, accPct, sumGoMLX.draftAccepted, sumGoMLX.draftProposed, sumGoMLX.draftSteps, posSummary)
			}
			if totalCompileCount > 0 {
				fmt.Printf("GoMLX  - JIT Compile: %s (%d graph(s), discounted from timings)\n",
					humanize.Duration(totalCompileTime), totalCompileCount)
			}
			fmt.Printf("GoMLX  - MaxRSS: %s\n", humanize.Bytes(maxRSS))
		}
		if ollama != nil {
			var avgPrefillTPS, avgDecodeTPS float64
			if sumOllamaPrefillTime.Seconds() > 0 {
				avgPrefillTPS = float64(sumOllamaPromptTokens) / sumOllamaPrefillTime.Seconds()
			}
			if sumOllamaDecodeTime.Seconds() > 0 {
				avgDecodeTPS = float64(sumOllamaGenTokens) / sumOllamaDecodeTime.Seconds()
			}
			if summaryOut != nil {
				summaryOut.Ollama = &savedOllamaSummary{
					PromptTokens:       sumOllamaPromptTokens,
					GenTokens:          sumOllamaGenTokens,
					PrefillDurationSec: sumOllamaPrefillTime.Seconds(),
					PrefillTokPerSec:   avgPrefillTPS,
					DecodeDurationSec:  sumOllamaDecodeTime.Seconds(),
					DecodeTokPerSec:    avgDecodeTPS,
					WallDurationSec:    sumOllamaWallTime.Seconds(),
				}
			}
			if count > 1 || (count == 1 && (runner != nil || ortRun != nil || *flagQuiet)) {
				fmt.Printf("Ollama - Prompt: %d tok, Gen: %d tok, Prefill: %s (%.2f tok/s), Decode: %s (%.2f tok/s), Wall: %s\n",
					sumOllamaPromptTokens, sumOllamaGenTokens,
					humanize.Duration(sumOllamaPrefillTime), avgPrefillTPS,
					humanize.Duration(sumOllamaDecodeTime), avgDecodeTPS,
					humanize.Duration(sumOllamaWallTime))
			}
		}
		if ortRun != nil {
			var avgPrefillTPS, avgDecodeTPS, avgCPUCores float64
			var avgCPUPerTok time.Duration
			if sumORTPrefillTime.Seconds() > 0 {
				avgPrefillTPS = float64(sumORTPromptTokens) / sumORTPrefillTime.Seconds()
			}
			if sumORTDecodeTokens > 0 {
				if sumORTDecodeTime.Seconds() > 0 {
					avgDecodeTPS = float64(sumORTDecodeTokens) / sumORTDecodeTime.Seconds()
					avgCPUCores = sumORTDecodeCPUTime.Seconds() / sumORTDecodeTime.Seconds()
				}
				avgCPUPerTok = sumORTDecodeCPUTime / time.Duration(sumORTDecodeTokens)
			}
			maxRSS := support.MaxRSS()
			if summaryOut != nil {
				summaryOut.ORT = &savedORTSummary{
					PromptTokens:       sumORTPromptTokens,
					GenTokens:          sumORTGenTokens,
					DecodeTokens:       sumORTDecodeTokens,
					PrefillDurationSec: sumORTPrefillTime.Seconds(),
					PrefillTokPerSec:   avgPrefillTPS,
					DecodeDurationSec:  sumORTDecodeTime.Seconds(),
					DecodeCPUTimeSec:   sumORTDecodeCPUTime.Seconds(),
					DecodeTokPerSec:    avgDecodeTPS,
					WallDurationSec:    sumORTWallTime.Seconds(),
					MaxRSSBytes:        maxRSS,
				}
			}
			if count > 1 || (count == 1 && (runner != nil || ollama != nil || *flagQuiet)) {
				fmt.Printf("ORT/%s - Prompt: %d tok, Gen: %d tok, Prefill: %s (%.2f tok/s), Decode: %s (%.2f tok/s, CPUTime/tok=%s, avg_cores=%.2f), Wall: %s\n",
					ortRun.ep, sumORTPromptTokens, sumORTGenTokens,
					humanize.Duration(sumORTPrefillTime), avgPrefillTPS,
					humanize.Duration(sumORTDecodeTime), avgDecodeTPS,
					humanize.Duration(avgCPUPerTok), avgCPUCores,
					humanize.Duration(sumORTWallTime))
			}
			fmt.Printf("ORT/%s - MaxRSS: %s\n", ortRun.ep, humanize.Bytes(maxRSS))
		}
		if runner != nil && teacherSaved != nil && teacherCompared > 0 {
			if ollama == nil && savedOllamaCount > 0 && sumSavedOllamaGen > 0 {
				var avgPrefillTPS, avgDecodeTPS float64
				if sumSavedOllamaPrefill.Seconds() > 0 {
					avgPrefillTPS = float64(sumSavedOllamaPrompt) / sumSavedOllamaPrefill.Seconds()
				}
				if sumSavedOllamaDecode.Seconds() > 0 {
					avgDecodeTPS = float64(sumSavedOllamaGen) / sumSavedOllamaDecode.Seconds()
				}
				fmt.Printf("Ollama (saved) - Prompt: %d tok, Gen: %d tok, Prefill: %s (%.2f tok/s), Decode: %s (%.2f tok/s), Wall: %s\n",
					sumSavedOllamaPrompt, sumSavedOllamaGen,
					humanize.Duration(sumSavedOllamaPrefill), avgPrefillTPS,
					humanize.Duration(sumSavedOllamaDecode), avgDecodeTPS,
					humanize.Duration(sumSavedOllamaWall))
			} else if ortRun == nil && savedORTCount > 0 && sumSavedORTGen > 0 {
				var avgPrefillTPS, avgDecodeTPS float64
				if sumSavedORTPrefill.Seconds() > 0 {
					avgPrefillTPS = float64(sumSavedORTPrompt) / sumSavedORTPrefill.Seconds()
				}
				if sumSavedORTDecodeToks > 0 && sumSavedORTDecode.Seconds() > 0 {
					avgDecodeTPS = float64(sumSavedORTDecodeToks) / sumSavedORTDecode.Seconds()
				}
				fmt.Printf("ORT    (saved) - Prompt: %d tok, Gen: %d tok, Prefill: %s (%.2f tok/s), Decode: %s (%.2f tok/s), Wall: %s\n",
					sumSavedORTPrompt, sumSavedORTGen,
					humanize.Duration(sumSavedORTPrefill), avgPrefillTPS,
					humanize.Duration(sumSavedORTDecode), avgDecodeTPS,
					humanize.Duration(sumSavedORTWall))
			} else if savedGoMLXCount > 0 && sumSavedGoMLXGen > 0 {
				var avgPrefillTPS, avgDecodeTPS float64
				if sumSavedGoMLXTTFT.Seconds() > 0 {
					avgPrefillTPS = float64(sumSavedGoMLXPrompt) / sumSavedGoMLXTTFT.Seconds()
				}
				if sumSavedGoMLXDecodeToks > 0 && sumSavedGoMLXDecode.Seconds() > 0 {
					avgDecodeTPS = float64(sumSavedGoMLXDecodeToks) / sumSavedGoMLXDecode.Seconds()
				}
				fmt.Printf("GoMLX  (saved) - Prompt: %d tok, Gen: %d tok, Prefill: %s (%.2f tok/s), Decode: %s (%.2f tok/s), Total: %s\n",
					sumSavedGoMLXPrompt, sumSavedGoMLXGen,
					humanize.Duration(sumSavedGoMLXTTFT), avgPrefillTPS,
					humanize.Duration(sumSavedGoMLXDecode), avgDecodeTPS,
					humanize.Duration(sumSavedGoMLXTotal))
			}

			tokPct := 0.0
			if teacherTotalTokens > 0 {
				tokPct = 100.0 * float64(teacherMatchedTokens) / float64(teacherTotalTokens)
			}
			extra := ""
			if teacherCompared < count {
				extra = fmt.Sprintf("; %d/%d examples not in saved file", count-teacherCompared, count)
			}
			fmt.Printf("Teacher-forced comparison: %d/%d exact matches (%d/%d tokens matched, %.2f%%%s)\n",
				teacherExactMatches, teacherCompared, teacherMatchedTokens, teacherTotalTokens, tokPct, extra)

			if summaryOut != nil {
				em, cc, mt, tt := teacherExactMatches, teacherCompared, teacherMatchedTokens, teacherTotalTokens
				summaryOut.ExactMatches = &em
				summaryOut.ComparedCount = &cc
				summaryOut.MatchedTokens = &mt
				summaryOut.TotalTokens = &tt
			}
		} else if runner != nil && (ollama != nil || ortRun != nil) {
			fmt.Printf("Comparison: %d/%d exact matches\n", exactMatches, count)
			if summaryOut != nil {
				em, cc := exactMatches, count
				summaryOut.ExactMatches = &em
				summaryOut.ComparedCount = &cc
			}
		}

		if savedOut != nil {
			if err := saveBenchmark(*flagSave, savedOut); err != nil {
				fmt.Fprintf(os.Stderr, "Failed to save results to %q: %v\n", *flagSave, err)
				os.Exit(1)
			}
			fmt.Printf("Saved results to %q\n", *flagSave)
		}
	}
}
