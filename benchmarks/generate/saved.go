package main

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"
)

// savedBenchmark is the JSON structure written by -save and read by -teacher_forced.
type savedBenchmark struct {
	CreatedAt string                `json:"created_at,omitempty"`
	Flags     savedFlags            `json:"flags"`
	Summary   *savedSummary         `json:"summary,omitempty"`
	Examples  map[int]*savedExample `json:"examples"`
}

// parsedDate parses CreatedAt (RFC3339 or YYYY-MM-DD) into a time.Time, or returns the zero Time.
func (s *savedBenchmark) parsedDate() time.Time {
	if s == nil || strings.TrimSpace(s.CreatedAt) == "" {
		return time.Time{}
	}
	for _, layout := range []string{time.RFC3339Nano, time.RFC3339, "2006-01-02"} {
		if t, err := time.Parse(layout, strings.TrimSpace(s.CreatedAt)); err == nil {
			return t
		}
	}
	return time.Time{}
}

// savedFlags records the CLI flags and runtime environment used to produce the saved file.
type savedFlags struct {
	Num           int    `json:"n"`
	Example       int    `json:"ex"`
	Warmup        int    `json:"warmup,omitempty"`
	Dataset       string `json:"dataset,omitempty"`
	Model         string `json:"model,omitempty"`
	Draft         string `json:"draft,omitempty"`
	DraftBlock    int    `json:"draft_block,omitempty"`
	Ollama        string `json:"ollama,omitempty"`
	OllamaHost    string `json:"ollama_host,omitempty"`
	OllamaVersion string `json:"ollama_version,omitempty"`
	OllamaRunner  string `json:"ollama_runner,omitempty"`
	OllamaRaw     bool   `json:"ollama_raw,omitempty"`
	ORT           string `json:"ort,omitempty"`
	ORTEP         string `json:"ort_ep,omitempty"`
	ORTVersion    string `json:"ort_version,omitempty"`
	Backend       string `json:"backend,omitempty"`
	PromptTokens  int    `json:"prompt_tokens"`
	GenTokens     int    `json:"gen_tokens"`
	SystemPrompt  string `json:"system_prompt,omitempty"`
	DonateStore   bool   `json:"donate_store"`
	MMap          bool   `json:"mmap"`
	ForceF32      bool   `json:"force_f32"`
	TeacherForced string `json:"teacher_forced,omitempty"`
}

// savedSummary stores aggregate warm-run timings, throughput, and match statistics.
type savedSummary struct {
	ExamplesCount int                 `json:"examples_count"`
	WarmExamples  int                 `json:"warm_examples"`
	Ollama        *savedOllamaSummary `json:"ollama,omitempty"`
	ORT           *savedORTSummary    `json:"ort,omitempty"`
	GoMLX         *savedGoMLXSummary  `json:"gomlx,omitempty"`
	ExactMatches  *int                `json:"exact_matches,omitempty"`
	ComparedCount *int                `json:"compared_count,omitempty"`
	MatchedTokens *int                `json:"matched_tokens,omitempty"`
	TotalTokens   *int                `json:"total_tokens,omitempty"`
}

// savedOllamaSummary holds aggregate Ollama stats across the summarized examples.
type savedOllamaSummary struct {
	PromptTokens       int     `json:"prompt_tokens"`
	GenTokens          int     `json:"gen_tokens"`
	PrefillDurationSec float64 `json:"prefill_duration_sec"`
	PrefillTokPerSec   float64 `json:"prefill_tok_per_sec"`
	DecodeDurationSec  float64 `json:"decode_duration_sec"`
	DecodeTokPerSec    float64 `json:"decode_tok_per_sec"`
	WallDurationSec    float64 `json:"wall_duration_sec"`
}

// savedORTSummary holds aggregate ONNX Runtime stats across the summarized examples.
type savedORTSummary struct {
	PromptTokens       int     `json:"prompt_tokens"`
	GenTokens          int     `json:"gen_tokens"`
	DecodeTokens       int     `json:"decode_tokens"`
	PrefillDurationSec float64 `json:"prefill_duration_sec"`
	PrefillTokPerSec   float64 `json:"prefill_tok_per_sec"`
	DecodeDurationSec  float64 `json:"decode_duration_sec"`
	DecodeCPUTimeSec   float64 `json:"decode_cpu_time_sec"`
	DecodeTokPerSec    float64 `json:"decode_tok_per_sec"`
	WallDurationSec    float64 `json:"wall_duration_sec"`
	MaxRSSBytes        int64   `json:"max_rss_bytes,omitempty"`
}

// savedGoMLXSummary holds aggregate GoMLX stats across the summarized examples.
type savedGoMLXSummary struct {
	PromptTokens       int     `json:"prompt_tokens"`
	GenTokens          int     `json:"gen_tokens"`
	DecodeTokens       int     `json:"decode_tokens"`
	PrefillDurationSec float64 `json:"prefill_duration_sec"`
	PrefillTokPerSec   float64 `json:"prefill_tok_per_sec"`
	DecodeDurationSec  float64 `json:"decode_duration_sec"`
	DecodeCPUTimeSec   float64 `json:"decode_cpu_time_sec"`
	DecodeTokPerSec    float64 `json:"decode_tok_per_sec"`
	TotalDurationSec   float64 `json:"total_duration_sec"`
	CompileDurationSec float64 `json:"compile_duration_sec,omitempty"`
	CompileCount       int     `json:"compile_count,omitempty"`
	DraftSteps         int     `json:"draft_steps,omitempty"`
	DraftProposed      int     `json:"draft_proposed,omitempty"`
	DraftAccepted      int     `json:"draft_accepted,omitempty"`
	MaxRSSBytes        int64   `json:"max_rss_bytes,omitempty"`
}

// savedExample stores generated outputs and metrics for a single 1-based dataset example.
type savedExample struct {
	Category string          `json:"category,omitempty"`
	Ollama   *savedOllamaRun `json:"ollama,omitempty"`
	ORT      *savedORTRun    `json:"ort,omitempty"`
	GoMLX    *savedGoMLXRun  `json:"gomlx,omitempty"`
}

// savedORTRun records the output and timing metrics of a single ONNX Runtime generation.
type savedORTRun struct {
	Text               string  `json:"text"`
	RawResponse        string  `json:"raw_response,omitempty"`
	TokenIDs           []int   `json:"token_ids,omitempty"`
	DoneReason         string  `json:"done_reason,omitempty"`
	PromptTokens       int     `json:"prompt_tokens"`
	GenTokens          int     `json:"gen_tokens"`
	PrefillDurationSec float64 `json:"prefill_duration_sec"`
	PrefillTokPerSec   float64 `json:"prefill_tok_per_sec"`
	DecodeDurationSec  float64 `json:"decode_duration_sec"`
	DecodeCPUTimeSec   float64 `json:"decode_cpu_time_sec"`
	DecodeTokPerSec    float64 `json:"decode_tok_per_sec"`
	WallDurationSec    float64 `json:"wall_duration_sec"`
}

// savedOllamaRun records the output and timing metrics of a single Ollama generation.
type savedOllamaRun struct {
	Text               string  `json:"text"`
	RawResponse        string  `json:"raw_response,omitempty"`
	DoneReason         string  `json:"done_reason,omitempty"`
	PromptTokens       int     `json:"prompt_tokens"`
	GenTokens          int     `json:"gen_tokens"`
	PrefillDurationSec float64 `json:"prefill_duration_sec"`
	PrefillTokPerSec   float64 `json:"prefill_tok_per_sec"`
	DecodeDurationSec  float64 `json:"decode_duration_sec"`
	DecodeTokPerSec    float64 `json:"decode_tok_per_sec"`
	WallDurationSec    float64 `json:"wall_duration_sec"`
	LoadDurationSec    float64 `json:"load_duration_sec,omitempty"`
}

// savedGoMLXRun records the output and timing metrics of a single GoMLX generation.
type savedGoMLXRun struct {
	Text               string  `json:"text"`
	RawResponse        string  `json:"raw_response,omitempty"`
	TokenIDs           []int   `json:"token_ids,omitempty"`
	DoneReason         string  `json:"done_reason,omitempty"`
	PromptTokens       int     `json:"prompt_tokens"`
	GenTokens          int     `json:"gen_tokens"`
	TTFTDurationSec    float64 `json:"ttft_duration_sec"`
	PrefillTokPerSec   float64 `json:"prefill_tok_per_sec"`
	DecodeDurationSec  float64 `json:"decode_duration_sec"`
	DecodeCPUTimeSec   float64 `json:"decode_cpu_time_sec"`
	DecodeTokPerSec    float64 `json:"decode_tok_per_sec"`
	TotalDurationSec   float64 `json:"total_duration_sec"`
	CompileDurationSec float64 `json:"compile_duration_sec,omitempty"`
	CompileCount       int     `json:"compile_count,omitempty"`
	DraftSteps         int     `json:"draft_steps,omitempty"`
	DraftProposed      int     `json:"draft_proposed,omitempty"`
	DraftAccepted      int     `json:"draft_accepted,omitempty"`
	TeacherMatchedToks int     `json:"teacher_matched_tokens,omitempty"`
	TeacherTotalToks   int     `json:"teacher_total_tokens,omitempty"`
	TeacherExactMatch  *bool   `json:"teacher_exact_match,omitempty"`
}

// hasReference returns true if ex contains at least one saved model response.
func (ex *savedExample) hasReference() bool {
	return ex != nil && (ex.Ollama != nil || ex.ORT != nil || ex.GoMLX != nil)
}

func saveBenchmark(path string, data *savedBenchmark) error {
	encoded, err := json.MarshalIndent(data, "", "  ")
	if err != nil {
		return fmt.Errorf("marshaling benchmark JSON: %w", err)
	}
	encoded = append(encoded, '\n')

	dir := filepath.Dir(path)
	if dir != "" && dir != "." {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return fmt.Errorf("creating directory %q: %w", dir, err)
		}
	}

	tmpPath := path + ".tmp"
	if err := os.WriteFile(tmpPath, encoded, 0o644); err != nil {
		return fmt.Errorf("writing temporary file %q: %w", tmpPath, err)
	}
	if err := os.Rename(tmpPath, path); err != nil {
		_ = os.Remove(tmpPath)
		return fmt.Errorf("renaming %q to %q: %w", tmpPath, path, err)
	}
	return nil
}

func loadBenchmark(path string) (*savedBenchmark, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("reading saved benchmark %q: %w", path, err)
	}
	var data savedBenchmark
	if err := json.Unmarshal(raw, &data); err != nil {
		return nil, fmt.Errorf("parsing saved benchmark JSON %q: %w", path, err)
	}
	if data.Examples == nil {
		data.Examples = make(map[int]*savedExample)
	}
	return &data, nil
}

// validateTeacherForced checks whether the saved benchmark matches the current
// generation flags (-dataset, -prompt_tokens, -gen_tokens) and covers all examples requested
// by -ex and -n, returning human-readable warning messages for any discrepancies.
func validateTeacherForced(saved *savedBenchmark, path, dataset string, promptTokens, genTokens, startEx, numEx int) []string {
	var warnings []string

	savedDataset := saved.Flags.Dataset
	if savedDataset == "" {
		savedDataset = datasetDolly
	}
	if dataset != "" && savedDataset != dataset {
		warnings = append(warnings, fmt.Sprintf(
			"-dataset=%q does not match saved file %q (-dataset=%q)",
			dataset, path, savedDataset))
	}
	if saved.Flags.PromptTokens != promptTokens {
		warnings = append(warnings, fmt.Sprintf(
			"-prompt_tokens=%d does not match saved file %q (-prompt_tokens=%d)",
			promptTokens, path, saved.Flags.PromptTokens))
	}
	if saved.Flags.GenTokens != genTokens {
		warnings = append(warnings, fmt.Sprintf(
			"-gen_tokens=%d does not match saved file %q (-gen_tokens=%d)",
			genTokens, path, saved.Flags.GenTokens))
	}

	if numEx <= 0 {
		// Unbounded run from startEx to end of dataset: warn with saved coverage summary.
		minEx, maxEx := savedExampleBounds(saved.Examples)
		if len(saved.Examples) == 0 {
			warnings = append(warnings, fmt.Sprintf(
				"saved file %q contains no examples, but -ex=%d -n=%d requests all remaining examples",
				path, startEx, numEx))
		} else {
			warnings = append(warnings, fmt.Sprintf(
				"-ex=%d -n=%d requests all remaining examples, but saved file %q only covers %d examples (#%d..#%d)",
				startEx, numEx, path, len(saved.Examples), minEx, maxEx))
		}
		return warnings
	}

	var missing []int
	for idx := startEx; idx < startEx+numEx; idx++ {
		if !saved.Examples[idx].hasReference() {
			missing = append(missing, idx)
		}
	}
	if len(missing) > 0 {
		minEx, maxEx := savedExampleBounds(saved.Examples)
		coverage := "none"
		if len(saved.Examples) > 0 {
			coverage = fmt.Sprintf("%d examples (#%d..#%d)", len(saved.Examples), minEx, maxEx)
		}
		warnings = append(warnings, fmt.Sprintf(
			"%d/%d requested examples (-ex=%d -n=%d) are not covered by saved file %q (missing: %s; saved coverage: %s)",
			len(missing), numEx, startEx, numEx, path, formatMissingRanges(missing), coverage))
	}

	return warnings
}

func savedExampleBounds(examples map[int]*savedExample) (minEx, maxEx int) {
	first := true
	for idx, ex := range examples {
		if !ex.hasReference() {
			continue
		}
		if first {
			minEx, maxEx = idx, idx
			first = false
			continue
		}
		if idx < minEx {
			minEx = idx
		}
		if idx > maxEx {
			maxEx = idx
		}
	}
	return minEx, maxEx
}

func formatMissingRanges(missing []int) string {
	if len(missing) == 0 {
		return ""
	}
	sorted := slices.Clone(missing)
	slices.Sort(sorted)

	var parts []string
	rangeStart := sorted[0]
	rangeEnd := sorted[0]
	flush := func() {
		if rangeStart == rangeEnd {
			parts = append(parts, fmt.Sprintf("#%d", rangeStart))
		} else {
			parts = append(parts, fmt.Sprintf("#%d..#%d", rangeStart, rangeEnd))
		}
	}
	for _, v := range sorted[1:] {
		if v == rangeEnd+1 {
			rangeEnd = v
		} else {
			flush()
			rangeStart = v
			rangeEnd = v
		}
	}
	flush()
	return strings.Join(parts, ", ")
}
