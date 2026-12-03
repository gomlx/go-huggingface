// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

// Command yzma generates modeltests spec.json and binary .f32 reference files for GGUF
// models using llama.cpp via github.com/hybridgroup/yzma.
//
// It lives in its own Go module so hybridgroup/yzma does not enter go-huggingface's
// dependency graph. Tokenization ground truth is generated directly by llama.cpp
// (llama.Tokenize / llama.Detokenize) so go-huggingface's embedded GGUF tokenizer is
// tested against an independent implementation.
//
// Usage:
//
//	cd modeltests/internal/generators/yzma
//	go run . -model second-state/All-MiniLM-L6-v2-Embedding-GGUF -all_quants -out ../../../testdata/minilm-l6-v2-gguf
//	go run . -model ChristianAzinn/bge-base-en-v1.5-gguf -quant Q4_0 -out ../../../testdata/bge-base-en-v1.5-gguf
package main

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"sort"
	"strings"
	"time"

	"github.com/gomlx/go-huggingface/hub"
	"github.com/gomlx/go-huggingface/models/gguf"
	"github.com/gomlx/go-huggingface/models/transformer"
	"github.com/hybridgroup/yzma/pkg/download"
	"github.com/hybridgroup/yzma/pkg/llama"
	"k8s.io/klog/v2"
)

var (
	flagModel        = flag.String("model", "", "HuggingFace GGUF model repository ID (required)")
	flagTask         = flag.String("task", "embed", "Task mode: embed or generate")
	flagGGUFFile     = flag.String("gguf_file", "", "Specific .gguf filename to export (mutually exclusive with -quant / -all_quants)")
	flagQuant        = flag.String("quant", "", "GGUF quantization tag to select (e.g. Q4_0, Q4_K_M, Q8_0, F16)")
	flagAllQuants    = flag.Bool("all_quants", false, "Export all non-mmproj .gguf files in the repository as variants")
	flagOutDir       = flag.String("out", "", "Output directory under modeltests/testdata/<name> (required)")
	flagName         = flag.String("name", "", "Model slug name (defaults to basename of -out)")
	flagTier         = flag.String("tier", "small", "Model size tier: small, medium, or large")
	flagTags         = flag.String("tags", "", "Optional comma-separated tags (defaults to gguf,<task>)")
	flagQueryPrefix  = flag.String("query_prefix", "", "Optional prefix prepended to shared query sentences")
	flagDocPrefix    = flag.String("doc_prefix", "", "Optional prefix prepended to shared document sentences")
	flagRefSentences = flag.String("ref_sentences", "../../../testdata/reference_sentences.json", "Path to shared reference_sentences.json")
	flagRefPrompts   = flag.String("ref_prompts", "../../../testdata/reference_prompts.json", "Path to shared reference_prompts.json (for -task=generate)")
	flagChatPrefix   = flag.String("chat_prefix", "", "Chat prefix prepended to non-raw prompts (for -task=generate)")
	flagChatSuffix   = flag.String("chat_suffix", "", "Chat suffix appended to non-raw prompts (for -task=generate)")
	flagStopTokens   = flag.String("stop_tokens", "", "Comma-separated extra stop token strings (for -task=generate)")
	flagMaxNewTokens = flag.Int("max_new_tokens", 32, "Maximum new tokens for greedy generation (for -task=generate)")
	flagTopK         = flag.Int("top_k", 16, "Number of prefill top-K logits to record (for -task=generate)")
	flagLogitMaxAbs  = flag.Float64("logit_max_abs_diff", 1.0, "Logit max abs diff tolerance (for -task=generate)")
	flagMinPrefix    = flag.Int("min_prefix_tokens", 0, "Min matching greedy tokens in teacher_forced_generate (0 = min(16, len))")
	flagMinCosine    = flag.Float64("min_cosine", 0.9995, "Minimum cosine similarity tolerance")
	flagMaxAbsDiff   = flag.Float64("max_abs_diff", 6e-3, "Maximum absolute element diff tolerance")
	flagMaxMeanDiff  = flag.Float64("max_mean_diff", 1.5e-3, "Maximum mean absolute diff tolerance")

	// llama.cpp / yzma options.
	flagLibDir    = flag.String("lib", defaultLibDir(), "Directory to install/load llama.cpp shared libraries")
	flagProcessor = flag.String("processor", "cpu", "llama.cpp processor library variant (cpu, cuda, vulkan, metal)")
	flagNGL       = flag.Int("ngl", 0, "Number of GPU layers to offload (0 = CPU only)")
	flagThreads   = flag.Int("threads", 0, "Number of CPU threads (0 = llama.cpp default)")
	flagVerbose   = flag.Bool("verbose_llama", false, "Enable llama.cpp internal logging")
)

func defaultLibDir() string {
	home, err := os.UserHomeDir()
	if err != nil {
		return "/tmp/yzma_lib"
	}
	return filepath.Join(home, ".cache", "yzma", "lib")
}

// Schema structs matching modeltests/runner.go.
type sharedSentences struct {
	Queries            []string `json:"queries"`
	Documents          []string `json:"documents"`
	TokenizerEdgeCases []string `json:"tokenizer_edge_cases"`
}

type sharedPrompt struct {
	Name   string `json:"name"`
	Prompt string `json:"prompt"`
	Raw    bool   `json:"raw"`
}

type sharedPrompts struct {
	Prompts []sharedPrompt `json:"prompts"`
}

type modelSpec struct {
	Name         string         `json:"name"`
	Family       string         `json:"family"`
	Format       string         `json:"format"`
	RepoID       string         `json:"repo_id"`
	Revision     string         `json:"revision,omitempty"`
	SizeTier     string         `json:"size_tier"`
	Tags         []string       `json:"tags,omitempty"`
	ModelOptions modelOptions   `json:"model_options,omitempty"`
	Provenance   provenance     `json:"provenance,omitempty"`
	Tokenizer    *tokenizerSpec `json:"tokenizer,omitempty"`
	Variants     []variantSpec  `json:"variants"`
}

type modelOptions struct {
	CausalMask      *bool `json:"causal_mask,omitempty"`
	ApproximateGelu *bool `json:"approximate_gelu,omitempty"`
}

type provenance struct {
	Generator      string `json:"generator,omitempty"`
	Command        string `json:"command,omitempty"`
	RuntimeVersion string `json:"runtime_version,omitempty"`
	DType          string `json:"dtype,omitempty"`
	Device         string `json:"device,omitempty"`
	GeneratedAt    string `json:"generated_at,omitempty"`
}

type tokenizerSpec struct {
	SpecialTokens map[string]int  `json:"special_tokens,omitempty"`
	Cases         []tokenizerCase `json:"cases"`
}

type tokenizerCase struct {
	Text               string `json:"text"`
	TokenIDs           []int  `json:"token_ids"`
	Decoded            string `json:"decoded,omitempty"`
	DecodedSkipSpecial string `json:"decoded_skip_special,omitempty"`
	SkipDecodeCheck    bool   `json:"skip_decode_check,omitempty"`
}

type variantSpec struct {
	Name      string         `json:"name"`
	GGUFFile  string         `json:"gguf_file,omitempty"`
	Embedding *embeddingSpec `json:"embedding,omitempty"`
	Generate  *generateSpec  `json:"generate,omitempty"`
}

type generateSpec struct {
	ChatTemplatePrefix string         `json:"chat_template_prefix,omitempty"`
	ChatTemplateSuffix string         `json:"chat_template_suffix,omitempty"`
	StopTokens         []string       `json:"stop_tokens,omitempty"`
	MaxNewTokens       int            `json:"max_new_tokens,omitempty"`
	Cases              []generateCase `json:"cases"`
}

type generateCase struct {
	Name            string             `json:"name"`
	Prompt          string             `json:"prompt"`
	FormattedPrompt string             `json:"formatted_prompt,omitempty"`
	PromptTokenIDs  []int              `json:"prompt_token_ids"`
	PrefillTopK     []topKLogit        `json:"prefill_top_k,omitempty"`
	GreedyTokenIDs  []int              `json:"greedy_token_ids,omitempty"`
	GreedyText      string             `json:"greedy_text,omitempty"`
	Tolerances      generateTolerances `json:"tolerances,omitempty"`
}

type topKLogit struct {
	TokenID int     `json:"token_id"`
	Text    string  `json:"text,omitempty"`
	Logit   float32 `json:"logit"`
}

type generateTolerances struct {
	LogitMaxAbsDiff      float64 `json:"logit_max_abs_diff,omitempty"`
	LogitMinCosineSim    float64 `json:"logit_min_cosine_sim,omitempty"`
	Top1MarginTolerance  float64 `json:"top1_margin_tolerance,omitempty"`
	MinExactPrefixTokens int     `json:"min_exact_prefix_tokens,omitempty"`
	KVCacheParityTokens  int     `json:"kvcache_parity_tokens,omitempty"`
}

type embeddingSpec struct {
	UseSharedSentences bool                `json:"use_shared_sentences,omitempty"`
	QueryPrefix        string              `json:"query_prefix,omitempty"`
	DocumentPrefix     string              `json:"document_prefix,omitempty"`
	EmbeddingDim       int                 `json:"embedding_dim"`
	EmbeddingsFile     string              `json:"embeddings_file"`
	SimilarityMatrix   [][]float32         `json:"similarity_matrix,omitempty"`
	Tolerances         embeddingTolerances `json:"tolerances,omitempty"`
}

type embeddingTolerances struct {
	MinCosineSim       float64 `json:"min_cosine_sim,omitempty"`
	MaxAbsDiff         float64 `json:"max_abs_diff,omitempty"`
	MaxMeanAbsDiff     float64 `json:"max_mean_abs_diff,omitempty"`
	SimilarityMaxDelta float64 `json:"similarity_max_delta,omitempty"`
}

func ensureLlamaLoaded(libDir, processor string, verbose bool) {
	if err := os.MkdirAll(libDir, 0755); err != nil {
		klog.Fatalf("Failed to create lib dir %q: %v", libDir, err)
	}
	if !download.AlreadyInstalled(libDir) {
		fmt.Fprintf(os.Stderr, "Downloading llama.cpp (%s, %s) into %s...\n", download.DefaultVersion, processor, libDir)
		if err := download.Get(runtime.GOARCH, runtime.GOOS, processor, download.DefaultVersion, libDir); err != nil {
			klog.Fatalf("download.Get failed: %v", err)
		}
	}
	if err := llama.Load(libDir); err != nil {
		klog.Fatalf("llama.Load(%q) failed: %v", libDir, err)
	}
	if !verbose {
		llama.LogSet(llama.LogSilent())
	}
	llama.Init()
}

func poolingFromHFModel(m *transformer.Model) (llama.PoolingType, bool) {
	if m.PoolingConfig != nil {
		switch {
		case m.PoolingConfig.PoolingModeClsToken:
			return llama.PoolingTypeCLS, shouldNormalizeHFModel(m)
		case m.PoolingConfig.PoolingModeLastToken:
			return llama.PoolingTypeLast, shouldNormalizeHFModel(m)
		case m.PoolingConfig.PoolingModeMeanTokens:
			return llama.PoolingTypeMean, shouldNormalizeHFModel(m)
		}
	}
	if m.UseCausalMask() {
		return llama.PoolingTypeLast, shouldNormalizeHFModel(m)
	}
	return llama.PoolingTypeMean, shouldNormalizeHFModel(m)
}

func shouldNormalizeHFModel(m *transformer.Model) bool {
	if len(m.Modules) == 0 {
		return true
	}
	for _, mod := range m.Modules {
		if mod.Type == "sentence_transformers.models.Normalize" {
			return true
		}
	}
	return false
}

func variantNameFromFile(ggufFile string) string {
	base := filepath.Base(ggufFile)
	base = strings.TrimSuffix(base, filepath.Ext(base))
	// Extract standard quantization suffix if present.
	knownTags := []string{
		"Q2_K", "Q3_K_S", "Q3_K_M", "Q3_K_L",
		"Q4_0", "Q4_1", "Q4_K_S", "Q4_K_M",
		"Q5_0", "Q5_1", "Q5_K_S", "Q5_K_M",
		"Q6_K", "Q8_0", "Q8_K", "IQ4_NL",
		"BF16", "F16", "F32",
	}
	upper := strings.ToUpper(base)
	for _, tag := range knownTags {
		if strings.HasSuffix(upper, "-"+tag) || strings.HasSuffix(upper, "_"+tag) || strings.HasSuffix(upper, "."+tag) || upper == tag {
			return tag
		}
	}
	return base
}

func selectFiles(files []string, ggufFile, quant string, allQuants bool) []string {
	var nonMMProj []string
	for _, f := range files {
		if !strings.HasPrefix(strings.ToLower(filepath.Base(f)), "mmproj") {
			nonMMProj = append(nonMMProj, f)
		}
	}
	if allQuants {
		slices.Sort(nonMMProj)
		return nonMMProj
	}
	if ggufFile != "" {
		return []string{ggufFile}
	}
	if quant != "" {
		tag := strings.ToUpper(strings.TrimSuffix(strings.TrimSpace(quant), ".gguf"))
		for _, f := range nonMMProj {
			if strings.EqualFold(variantNameFromFile(f), tag) {
				return []string{f}
			}
		}
		klog.Fatalf("No .gguf file matching quant %q (available: %v)", quant, nonMMProj)
	}
	return []string{gguf.SelectGGUFFile(nonMMProj)}
}

func embedWithLlama(llamaModel llama.Model, pooling llama.PoolingType, normalize bool, tokenIDs [][]llama.Token) ([][]float32, int) {
	nEmbd := int(llama.ModelNEmbd(llamaModel))
	hasEncoder := llama.ModelHasEncoder(llamaModel)
	hasDecoder := llama.ModelHasDecoder(llamaModel)

	maxLen := 512
	for _, toks := range tokenIDs {
		if len(toks) > maxLen {
			maxLen = len(toks)
		}
	}

	buildParams := func(p llama.PoolingType) llama.ContextParams {
		cp := llama.ContextDefaultParams()
		cp.NCtx = uint32(maxLen)
		cp.NBatch = uint32(maxLen)
		cp.NUbatch = uint32(maxLen)
		cp.NSeqMax = 1
		cp.PoolingType = p
		cp.Embeddings = 1
		if *flagThreads > 0 {
			cp.NThreads = int32(*flagThreads)
			cp.NThreadsBatch = int32(*flagThreads)
		}
		return cp
	}

	lctx, err := llama.InitFromModel(llamaModel, buildParams(pooling))
	if err != nil || lctx == 0 {
		klog.Fatalf("llama.InitFromModel failed: %v", err)
	}
	if llama.GetPoolingType(lctx) == llama.PoolingTypeNone {
		llama.Free(lctx)
		fallback := llama.PoolingTypeMean
		if hasDecoder && !hasEncoder {
			fallback = llama.PoolingTypeLast
		}
		lctx, err = llama.InitFromModel(llamaModel, buildParams(fallback))
		if err != nil || lctx == 0 {
			klog.Fatalf("llama.InitFromModel (fallback pooling) failed: %v", err)
		}
	}
	defer llama.Free(lctx)

	useEncode := (hasEncoder && !hasDecoder) || !llama.GetCausalAttn(lctx)
	mem, _ := llama.GetMemory(lctx)
	batch := llama.BatchInit(int32(maxLen), 0, 1)
	defer llama.BatchFree(batch)

	results := make([][]float32, len(tokenIDs))
	seqZero := []llama.SeqId{0}
	for i, toks := range tokenIDs {
		if mem != 0 {
			_ = llama.MemoryClear(mem, false)
		}
		_ = batch.Clear()
		for pos, tok := range toks {
			if err := batch.Add(tok, llama.Pos(pos), seqZero, true); err != nil {
				klog.Fatalf("batch.Add failed: %v", err)
			}
		}
		var ret int32
		if useEncode {
			ret, err = llama.Encode(lctx, batch)
		} else {
			ret, err = llama.Decode(lctx, batch)
		}
		if err != nil || ret != 0 {
			klog.Fatalf("llama forward failed (prompt %d): ret=%d err=%v", i, ret, err)
		}
		vec, err := llama.GetEmbeddingsSeq(lctx, 0, int32(nEmbd))
		if err != nil || len(vec) == 0 {
			klog.Fatalf("GetEmbeddingsSeq failed (prompt %d): %v", i, err)
		}
		out := make([]float32, nEmbd)
		copy(out, vec)
		if normalize {
			var normSq float64
			for _, v := range out {
				normSq += float64(v) * float64(v)
			}
			norm := float32(math.Sqrt(normSq))
			if norm > 1e-12 {
				for j := range out {
					out[j] /= norm
				}
			}
		}
		results[i] = out
	}
	return results, nEmbd
}

func generateWithLlama(
	llamaModel llama.Model,
	vocab llama.Vocab,
	prompts []sharedPrompt,
	chatPrefix, chatSuffix string,
	stopTokenStrings []string,
	maxNewTokens, topK int,
	logitMaxAbsDiff float64,
	minPrefixFlag int,
) *generateSpec {
	nVocab := int(llama.VocabNTokens(vocab))

	stopIDs := make(map[llama.Token]bool)
	if eos := llama.VocabEOS(vocab); eos >= 0 {
		stopIDs[eos] = true
	}
	if eot := llama.VocabEOT(vocab); eot >= 0 {
		stopIDs[eot] = true
	}
	for _, s := range stopTokenStrings {
		toks := llama.Tokenize(vocab, s, false, true)
		if len(toks) == 1 {
			stopIDs[toks[0]] = true
		}
	}

	cp := llama.ContextDefaultParams()
	cp.NCtx = 2048
	cp.NBatch = 512
	cp.NUbatch = 512
	cp.NSeqMax = 1
	cp.Embeddings = 0
	if *flagThreads > 0 {
		cp.NThreads = int32(*flagThreads)
		cp.NThreadsBatch = int32(*flagThreads)
	}

	lctx, err := llama.InitFromModel(llamaModel, cp)
	if err != nil || lctx == 0 {
		klog.Fatalf("llama.InitFromModel (generate) failed: %v", err)
	}
	defer llama.Free(lctx)

	mem, _ := llama.GetMemory(lctx)
	batch := llama.BatchInit(512, 0, 1)
	defer llama.BatchFree(batch)

	seqZero := []llama.SeqId{0}
	var cases []generateCase

	for _, entry := range prompts {
		formatted := entry.Prompt
		if !entry.Raw && (chatPrefix != "" || chatSuffix != "") {
			formatted = chatPrefix + entry.Prompt + chatSuffix
		}
		promptToks := llama.Tokenize(vocab, formatted, true, true)
		promptIDs := make([]int, len(promptToks))
		for i, t := range promptToks {
			promptIDs[i] = int(t)
		}

		// Clear both metadata and data buffers so recurrent/SSM states (e.g. Qwen3.5 DeltaNet) reset cleanly.
		if mem != 0 {
			_ = llama.MemoryClear(mem, true)
		}
		_ = batch.Clear()
		for pos, tok := range promptToks {
			wantLogits := pos == len(promptToks)-1
			if err := batch.Add(tok, llama.Pos(pos), seqZero, wantLogits); err != nil {
				klog.Fatalf("batch.Add failed for prompt %q: %v", entry.Name, err)
			}
		}
		if ret, err := llama.Decode(lctx, batch); err != nil || ret != 0 {
			klog.Fatalf("llama.Decode prefill failed for %q: ret=%d err=%v", entry.Name, ret, err)
		}

		logits, err := llama.GetLogitsIth(lctx, int32(len(promptToks)-1), nVocab)
		if err != nil || len(logits) != nVocab {
			klog.Fatalf("llama.GetLogitsIth prefill failed for %q: len=%d err=%v", entry.Name, len(logits), err)
		}

		// Record top-K prefill logits.
		type idxVal struct {
			id  int
			val float32
		}
		top := make([]idxVal, 0, topK+1)
		for id, v := range logits {
			if len(top) < topK || v > top[len(top)-1].val {
				top = append(top, idxVal{id: id, val: v})
				sort.Slice(top, func(i, j int) bool { return top[i].val > top[j].val })
				if len(top) > topK {
					top = top[:topK]
				}
			}
		}
		prefillTopK := make([]topKLogit, len(top))
		for i, item := range top {
			prefillTopK[i] = topKLogit{
				TokenID: item.id,
				Text:    llama.Detokenize(vocab, []llama.Token{llama.Token(item.id)}, false, true),
				Logit:   float32(math.Round(float64(item.val)*1e5) / 1e5),
			}
		}

		// Deterministic greedy generation loop.
		var greedyToks []llama.Token
		nextTok := llama.Token(top[0].id)
		curPos := len(promptToks)
		for step := 0; step < maxNewTokens; step++ {
			if llama.VocabIsEOG(vocab, nextTok) || stopIDs[nextTok] {
				break
			}
			greedyToks = append(greedyToks, nextTok)
			if len(greedyToks) >= maxNewTokens {
				break
			}
			_ = batch.Clear()
			if err := batch.Add(nextTok, llama.Pos(curPos), seqZero, true); err != nil {
				klog.Fatalf("batch.Add decode failed for %q step %d: %v", entry.Name, step, err)
			}
			curPos++
			if ret, err := llama.Decode(lctx, batch); err != nil || ret != 0 {
				klog.Fatalf("llama.Decode step %d failed for %q: ret=%d err=%v", step, entry.Name, ret, err)
			}
			stepLogits, err := llama.GetLogitsIth(lctx, 0, nVocab)
			if err != nil || len(stepLogits) != nVocab {
				klog.Fatalf("llama.GetLogitsIth step %d failed for %q: err=%v", step, entry.Name, err)
			}
			bestID := 0
			bestVal := stepLogits[0]
			for id := 1; id < len(stepLogits); id++ {
				if stepLogits[id] > bestVal {
					bestVal = stepLogits[id]
					bestID = id
				}
			}
			nextTok = llama.Token(bestID)
		}

		greedyIDs := make([]int, len(greedyToks))
		for i, t := range greedyToks {
			greedyIDs[i] = int(t)
		}
		greedyText := llama.Detokenize(vocab, greedyToks, false, true)
		minPrefix := minPrefixFlag
		if minPrefix <= 0 {
			minPrefix = min(16, len(greedyIDs))
		}
		kvParity := min(8, len(greedyIDs))

		fmt.Fprintf(os.Stderr, "  [%s] top1=%q (%.3f), greedy=%q\n",
			entry.Name, prefillTopK[0].Text, prefillTopK[0].Logit, greedyText)

		cases = append(cases, generateCase{
			Name:            entry.Name,
			Prompt:          entry.Prompt,
			FormattedPrompt: formatted,
			PromptTokenIDs:  promptIDs,
			PrefillTopK:     prefillTopK,
			GreedyTokenIDs:  greedyIDs,
			GreedyText:      greedyText,
			Tolerances: generateTolerances{
				LogitMaxAbsDiff:      logitMaxAbsDiff,
				LogitMinCosineSim:    0.995,
				Top1MarginTolerance:  0.25,
				MinExactPrefixTokens: minPrefix,
				KVCacheParityTokens:  kvParity,
			},
		})
	}

	return &generateSpec{
		ChatTemplatePrefix: chatPrefix,
		ChatTemplateSuffix: chatSuffix,
		StopTokens:         stopTokenStrings,
		MaxNewTokens:       maxNewTokens,
		Cases:              cases,
	}
}

func extractLlamaTokenizerSpec(vocab llama.Vocab, ggufFile *gguf.File, texts []string, skipDecodeCheck bool) *tokenizerSpec {
	hasKey := func(key string) bool {
		if ggufFile == nil {
			return true
		}
		_, ok := ggufFile.GetKeyValue(key)
		return ok
	}
	specials := make(map[string]int)
	if hasKey(gguf.KeyTokenizerPaddingID) {
		if id := int(llama.VocabPAD(vocab)); id >= 0 {
			specials["pad"] = id
		}
	}
	if hasKey(gguf.KeyTokenizerBosID) {
		if id := int(llama.VocabBOS(vocab)); id >= 0 {
			specials["bos"] = id
		}
	}
	if hasKey(gguf.KeyTokenizerEosID) {
		if id := int(llama.VocabEOS(vocab)); id >= 0 {
			specials["eos"] = id
		}
	}
	if hasKey(gguf.KeyTokenizerMaskID) {
		if id := int(llama.VocabMASK(vocab)); id >= 0 {
			specials["mask"] = id
		}
	}

	seen := make(map[string]bool)
	var cases []tokenizerCase
	for _, text := range texts {
		if seen[text] {
			continue
		}
		seen[text] = true
		toks := llama.Tokenize(vocab, text, true, true)
		ids := make([]int, len(toks))
		for i, t := range toks {
			ids[i] = int(t)
		}
		dec := llama.Detokenize(vocab, toks, false, true)
		decSkip := llama.Detokenize(vocab, toks, true, false)
		cases = append(cases, tokenizerCase{
			Text:               text,
			TokenIDs:           ids,
			Decoded:            dec,
			DecodedSkipSpecial: decSkip,
			SkipDecodeCheck:    skipDecodeCheck,
		})
	}
	return &tokenizerSpec{
		SpecialTokens: specials,
		Cases:         cases,
	}
}

func writeF32(path string, vecs [][]float32) error {
	total := 0
	for _, v := range vecs {
		total += len(v)
	}
	buf := make([]byte, total*4)
	offset := 0
	for _, v := range vecs {
		for _, f := range v {
			binary.LittleEndian.PutUint32(buf[offset:offset+4], math.Float32bits(f))
			offset += 4
		}
	}
	return os.WriteFile(path, buf, 0644)
}

func similarityMatrix(vecs [][]float32) [][]float32 {
	n := len(vecs)
	mat := make([][]float32, n)
	for i := range n {
		mat[i] = make([]float32, n)
		for j := range n {
			var dot, na, nb float64
			for k := range vecs[i] {
				a, b := float64(vecs[i][k]), float64(vecs[j][k])
				dot += a * b
				na += a * a
				nb += b * b
			}
			sim := 0.0
			if denom := math.Sqrt(na) * math.Sqrt(nb); denom > 0 {
				sim = dot / denom
			}
			mat[i][j] = float32(math.Round(sim*1e6) / 1e6)
		}
	}
	return mat
}

func boolPtr(b bool) *bool { return &b }

func main() {
	klog.InitFlags(nil)
	flag.Parse()
	if *flagModel == "" || *flagOutDir == "" {
		klog.Fatalf("-model and -out are required")
	}

	if err := os.MkdirAll(*flagOutDir, 0755); err != nil {
		klog.Fatalf("Failed to create output dir %q: %v", *flagOutDir, err)
	}

	refBytes, err := os.ReadFile(*flagRefSentences)
	if err != nil {
		klog.Fatalf("Failed to read %q: %v", *flagRefSentences, err)
	}
	var shared sharedSentences
	if err := json.Unmarshal(refBytes, &shared); err != nil {
		klog.Fatalf("Failed to parse %q: %v", *flagRefSentences, err)
	}

	var sentences []string
	var prompts []sharedPrompt
	var tokTexts []string
	var stopTokens []string

	task := strings.ToLower(strings.TrimSpace(*flagTask))
	switch task {
	case "embed":
		for _, q := range shared.Queries {
			sentences = append(sentences, *flagQueryPrefix+q)
		}
		for _, d := range shared.Documents {
			sentences = append(sentences, *flagDocPrefix+d)
		}
		tokTexts = append(append([]string(nil), sentences...), shared.TokenizerEdgeCases...)
	case "generate":
		promptBytes, err := os.ReadFile(*flagRefPrompts)
		if err != nil {
			klog.Fatalf("Failed to read %q: %v", *flagRefPrompts, err)
		}
		var sp sharedPrompts
		if err := json.Unmarshal(promptBytes, &sp); err != nil {
			klog.Fatalf("Failed to parse %q: %v", *flagRefPrompts, err)
		}
		prompts = sp.Prompts
		for _, p := range prompts {
			formatted := p.Prompt
			if !p.Raw && (*flagChatPrefix != "" || *flagChatSuffix != "") {
				formatted = *flagChatPrefix + p.Prompt + *flagChatSuffix
			}
			tokTexts = append(tokTexts, formatted)
		}
		tokTexts = append(tokTexts, shared.TokenizerEdgeCases...)
		if *flagStopTokens != "" {
			for _, st := range strings.Split(*flagStopTokens, ",") {
				if st = strings.TrimSpace(st); st != "" {
					stopTokens = append(stopTokens, st)
				}
			}
		}
	default:
		klog.Fatalf("Unsupported -task %q (expected embed or generate)", *flagTask)
	}

	repo := hub.New(*flagModel)
	if err := repo.DownloadInfo(false); err != nil {
		klog.Fatalf("Failed to load repo info for %q: %v", *flagModel, err)
	}
	revision := ""
	if info := repo.Info(); info != nil {
		revision = info.CommitHash
	}

	hfModel, err := transformer.LoadModel(repo)
	if err != nil {
		klog.Fatalf("transformer.LoadModel(%q) failed: %v", *flagModel, err)
	}
	if !hfModel.IsGGUF() {
		klog.Fatalf("Repository %q does not contain GGUF files", *flagModel)
	}

	selectedFiles := selectFiles(hfModel.GGUFFiles(), *flagGGUFFile, *flagQuant, *flagAllQuants)
	fmt.Fprintf(os.Stderr, "Selected %d GGUF file(s) from %s: %v\n", len(selectedFiles), *flagModel, selectedFiles)

	ensureLlamaLoaded(*flagLibDir, *flagProcessor, *flagVerbose)
	defer llama.Close()

	var tokSpec *tokenizerSpec
	var variants []variantSpec
	var causalMask bool

	for idx, ggufFile := range selectedFiles {
		vName := variantNameFromFile(ggufFile)
		fmt.Fprintf(os.Stderr, "[%d/%d] Processing %s (variant %s)...\n", idx+1, len(selectedFiles), ggufFile, vName)

		hfModel.WithGGUFFile(ggufFile)
		pooling, normalize := poolingFromHFModel(hfModel)
		if idx == 0 {
			causalMask = hfModel.UseCausalMask()
		}

		localPath, err := repo.DownloadFile(ggufFile)
		if err != nil {
			klog.Fatalf("DownloadFile(%q) failed: %v", ggufFile, err)
		}

		mparams := llama.ModelDefaultParams()
		mparams.NGpuLayers = int32(*flagNGL)
		lm, err := llama.ModelLoadFromFile(localPath, mparams)
		if err != nil || lm == 0 {
			klog.Fatalf("ModelLoadFromFile(%q) failed: %v", localPath, err)
		}

		vocab := llama.ModelGetVocab(lm)
		if tokSpec == nil {
			gf, _ := gguf.Open(localPath)
			// llama.cpp Detokenize concatenates WordPiece special tokens without spaces (e.g. "china?[SEP]"),
			// so skip decode check for embed mode; enable for BPE/generate models where Detokenize matches HF.
			tokSpec = extractLlamaTokenizerSpec(vocab, gf, tokTexts, task == "embed")
		}

		if task == "generate" {
			genSpec := generateWithLlama(
				lm, vocab, prompts,
				*flagChatPrefix, *flagChatSuffix, stopTokens,
				*flagMaxNewTokens, *flagTopK, *flagLogitMaxAbs, *flagMinPrefix,
			)
			llama.ModelFree(lm)
			variants = append(variants, variantSpec{
				Name:     vName,
				GGUFFile: ggufFile,
				Generate: genSpec,
			})
			continue
		}

		promptToks := make([][]llama.Token, len(sentences))
		for i, s := range sentences {
			promptToks[i] = llama.Tokenize(vocab, s, true, true)
		}

		embs, nEmbd := embedWithLlama(lm, pooling, normalize, promptToks)
		llama.ModelFree(lm)

		embFile := fmt.Sprintf("embeddings_%s.f32", vName)
		if err := writeF32(filepath.Join(*flagOutDir, embFile), embs); err != nil {
			klog.Fatalf("Failed writing %q: %v", embFile, err)
		}

		variants = append(variants, variantSpec{
			Name:     vName,
			GGUFFile: ggufFile,
			Embedding: &embeddingSpec{
				UseSharedSentences: true,
				QueryPrefix:        *flagQueryPrefix,
				DocumentPrefix:     *flagDocPrefix,
				EmbeddingDim:       nEmbd,
				EmbeddingsFile:     embFile,
				SimilarityMatrix:   similarityMatrix(embs),
				Tolerances: embeddingTolerances{
					MinCosineSim:       *flagMinCosine,
					MaxAbsDiff:         *flagMaxAbsDiff,
					MaxMeanAbsDiff:     *flagMaxMeanDiff,
					SimilarityMaxDelta: 0.01,
				},
			},
		})
	}

	modelName := *flagName
	if modelName == "" {
		modelName = filepath.Base(*flagOutDir)
	}

	tags := []string{"gguf", task}
	if *flagTags != "" {
		tags = nil
		for _, tag := range strings.Split(*flagTags, ",") {
			if tag = strings.TrimSpace(tag); tag != "" {
				tags = append(tags, tag)
			}
		}
	}

	mOpts := modelOptions{
		CausalMask: boolPtr(causalMask),
	}
	if task == "embed" {
		mOpts.ApproximateGelu = boolPtr(true) // llama.cpp uses tanh-approximate GELU
	}

	spec := modelSpec{
		Name:         modelName,
		Family:       "transformer",
		Format:       "gguf",
		RepoID:       *flagModel,
		Revision:     revision,
		SizeTier:     *flagTier,
		Tags:         tags,
		ModelOptions: mOpts,
		Provenance: provenance{
			Generator:      "modeltests/internal/generators/yzma",
			Command:        "go run . " + strings.Join(os.Args[1:], " "),
			RuntimeVersion: fmt.Sprintf("yzma/%s (llama.cpp %s)", "v1.32.0", download.DefaultVersion),
			DType:          "fp32",
			Device:         *flagProcessor,
			GeneratedAt:    time.Now().Format("2006-01-02"),
		},
		Tokenizer: tokSpec,
		Variants:  variants,
	}

	var specBuf bytes.Buffer
	enc := json.NewEncoder(&specBuf)
	enc.SetEscapeHTML(false)
	enc.SetIndent("", "  ")
	if err := enc.Encode(spec); err != nil {
		klog.Fatalf("json.Encode failed: %v", err)
	}
	specPath := filepath.Join(*flagOutDir, "spec.json")
	if err := os.WriteFile(specPath, specBuf.Bytes(), 0644); err != nil {
		klog.Fatalf("Failed writing %q: %v", specPath, err)
	}
	fmt.Fprintf(os.Stderr, "Wrote %s (%d variants)\n", specPath, len(variants))
}
