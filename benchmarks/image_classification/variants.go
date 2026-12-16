// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package main

import (
	"fmt"
	"path"
	"path/filepath"
	"slices"
	"strings"

	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/support/humanize"
	"github.com/gomlx/go-huggingface/hub"
	"github.com/gomlx/go-huggingface/models/image/classify"
)

// modelVariant represents a single loadable model version (format + data type / quantization)
// discovered inside a HuggingFace repository.
type modelVariant struct {
	dtype    string          // canonical dtype tag, e.g. "f32", "f16", "bf16", "q8", "int8", "uint8", "q4", "q4f16", "bnb4"
	aliases  []string        // extra human-readable aliases shown/accepted (e.g. "quantized" for "q8")
	kind     string          // "safetensors" or "onnx"
	detail   string          // architecture name (SafeTensors) or repo-relative file path (ONNX)
	file     string          // primary repo-relative file path (e.g. "onnx/model_fp16.onnx" or "model.safetensors")
	size     int64           // total weight file size in bytes (including external ONNX data sidecars when known)
	stModel  *classify.Model // non-nil when kind == "safetensors"
	rawTag   string          // raw parsed suffix before promotion (e.g. "quantized" before promoting to "q8")
	inferred bool            // true when no explicit dtype token was present in the filename
}

// canonicalDTypeOrder defines the display order for recognized data types (highest precision first).
var canonicalDTypeOrder = []string{
	"f64",
	"f32",
	"bf16",
	"f16",
	"fp8",
	"fp8_e4m3",
	"fp8_e5m2",
	"q8",
	"quantized",
	"int8",
	"uint8",
	"q4f16",
	"q4",
	"int4",
	"uint4",
	"bnb4",
	"nf4",
}

// dtypeAliasMap maps lower-cased user or filename tokens to canonical dtype names.
// Note: "quantized"/"quant" are handled separately so they map to "q8" unless an explicit
// *_q8.onnx file also exists in the same repository.
var dtypeAliasMap = map[string]string{
	"f64":        "f64",
	"fp64":       "f64",
	"float64":    "f64",
	"f32":        "f32",
	"fp32":       "f32",
	"float32":    "f32",
	"full":       "f32",
	"bf16":       "bf16",
	"bfloat16":   "bf16",
	"f16":        "f16",
	"fp16":       "f16",
	"float16":    "f16",
	"half":       "f16",
	"fp8":        "fp8",
	"f8":         "fp8",
	"float8":     "fp8",
	"fp8_e4m3":   "fp8_e4m3",
	"fp8-e4m3":   "fp8_e4m3",
	"fp8e4m3":    "fp8_e4m3",
	"f8e4m3":     "fp8_e4m3",
	"fp8_e4m3fn": "fp8_e4m3",
	"fp8-e4m3fn": "fp8_e4m3",
	"fp8_e5m2":   "fp8_e5m2",
	"fp8-e5m2":   "fp8_e5m2",
	"fp8e5m2":    "fp8_e5m2",
	"f8e5m2":     "fp8_e5m2",
	"q8":         "q8",
	"int8":       "int8",
	"i8":         "int8",
	"s8":         "int8",
	"qint8":      "int8",
	"uint8":      "uint8",
	"u8":         "uint8",
	"quint8":     "uint8",
	"q4f16":      "q4f16",
	"q4_f16":     "q4f16",
	"q4-f16":     "q4f16",
	"q4fp16":     "q4f16",
	"q4_fp16":    "q4f16",
	"q4-fp16":    "q4f16",
	"q4":         "q4",
	"int4":       "int4",
	"i4":         "int4",
	"s4":         "int4",
	"qint4":      "int4",
	"uint4":      "uint4",
	"u4":         "uint4",
	"quint4":     "uint4",
	"bnb4":       "bnb4",
	"nf4":        "nf4",
}

// normalizeDTypeToken normalizes a single dtype/quantization token (case-insensitive)
// to its canonical name. Returns ("", false) if the token is not a recognized dtype tag.
func normalizeDTypeToken(raw string) (string, bool) {
	key := strings.ToLower(strings.TrimSpace(raw))
	if key == "" {
		return "", false
	}
	if canonical, ok := dtypeAliasMap[key]; ok {
		return canonical, true
	}
	if key == "quantized" || key == "quant" {
		return "quantized", true
	}
	return "", false
}

// canonicalDTypeFromGoMLX maps a GoMLX dtypes.DType to our canonical dtype tag.
func canonicalDTypeFromGoMLX(dt dtypes.DType) string {
	switch dt {
	case dtypes.Float64:
		return "f64"
	case dtypes.Float32:
		return "f32"
	case dtypes.BFloat16:
		return "bf16"
	case dtypes.Float16:
		return "f16"
	case dtypes.Int8:
		return "int8"
	case dtypes.Uint8:
		return "uint8"
	default:
		return strings.ToLower(dt.String())
	}
}

// splitTokens splits a filename stem or directory name into alphanumeric tokens
// separated by '_', '-', or '.'.
func splitTokens(s string) []string {
	return strings.FieldsFunc(s, func(r rune) bool {
		return r == '_' || r == '-' || r == '.'
	})
}

// parseONNXFileDType parses the data type / quantization tag from a repo-relative .onnx file path.
// Returns:
//   - tag: canonical dtype tag (or "quantized" before repo-level resolution, or "" if no explicit tag)
//   - explicit: true if an explicit dtype token was recognized from the filename or parent directory
func parseONNXFileDType(fileName string) (tag string, explicit bool) {
	norm := path.Clean(filepath.ToSlash(fileName))
	base := path.Base(norm)
	lowerBase := strings.ToLower(base)
	stem := base
	if strings.HasSuffix(lowerBase, ".onnx") {
		stem = base[:len(base)-len(".onnx")]
	}

	tokens := splitTokens(stem)
	// Check compound two-token suffixes first (e.g. "model_q4_f16.onnx", "model_fp8_e4m3.onnx").
	if len(tokens) >= 2 {
		compound := tokens[len(tokens)-2] + "_" + tokens[len(tokens)-1]
		if canonical, ok := normalizeDTypeToken(compound); ok {
			return canonical, true
		}
	}
	// Check single-token suffix (e.g. "model_fp16.onnx", "model_q4f16.onnx", "model_quantized.onnx").
	if len(tokens) >= 1 {
		if canonical, ok := normalizeDTypeToken(tokens[len(tokens)-1]); ok {
			return canonical, true
		}
	}

	// Check parent directory names (excluding generic folder names like "onnx", "model", "models").
	dir := path.Dir(norm)
	for dir != "." && dir != "/" && dir != "" {
		part := path.Base(dir)
		lowerPart := strings.ToLower(part)
		if lowerPart != "onnx" && lowerPart != "model" && lowerPart != "models" {
			if canonical, ok := normalizeDTypeToken(part); ok {
				return canonical, true
			}
			dirTokens := splitTokens(part)
			if len(dirTokens) >= 2 {
				compound := dirTokens[len(dirTokens)-2] + "_" + dirTokens[len(dirTokens)-1]
				if canonical, ok := normalizeDTypeToken(compound); ok {
					return canonical, true
				}
			}
			if len(dirTokens) >= 1 {
				if canonical, ok := normalizeDTypeToken(dirTokens[len(dirTokens)-1]); ok {
					return canonical, true
				}
			}
		}
		dir = path.Dir(dir)
	}

	return "", false
}

// isDefaultONNXStem reports whether a filename stem (without .onnx) is a generic
// un-suffixed ONNX model name (e.g. "model.onnx", "inference.onnx").
func isDefaultONNXStem(fileName string) bool {
	base := strings.ToLower(path.Base(filepath.ToSlash(fileName)))
	stem := strings.TrimSuffix(base, ".onnx")
	switch stem {
	case "model", "inference", "network":
		return true
	default:
		return false
	}
}

// parseONNXVariants turns a list of repo-relative .onnx files (with optional sizes) into
// normalized modelVariants, resolving Transformers.js conventions (such as mapping
// model_quantized.onnx -> q8 when no explicit model_q8.onnx exists) and avoiding
// false collisions between multiple un-suffixed files.
func parseONNXVariants(files []onnxFileEntry) []modelVariant {
	if len(files) == 0 {
		return nil
	}

	variants := make([]modelVariant, 0, len(files))
	hasExplicitQ8 := false
	inferredIndices := make([]int, 0)

	for _, f := range files {
		tag, explicit := parseONNXFileDType(f.name)
		if explicit && tag == "q8" {
			hasExplicitQ8 = true
		}
		v := modelVariant{
			dtype:    tag,
			rawTag:   tag,
			kind:     "onnx",
			detail:   f.name,
			file:     f.name,
			size:     f.size,
			inferred: !explicit,
		}
		if !explicit {
			inferredIndices = append(inferredIndices, len(variants))
		}
		variants = append(variants, v)
	}

	// Promote Transformers.js "*_quantized.onnx" to canonical "q8" (with alias "quantized")
	// unless the repository also contains an explicit "*_q8.onnx".
	for i := range variants {
		if variants[i].rawTag == "quantized" {
			if !hasExplicitQ8 {
				variants[i].dtype = "q8"
				variants[i].aliases = []string{"quantized"}
			} else {
				variants[i].dtype = "quantized"
			}
		}
	}

	// Resolve un-suffixed / inferred .onnx files (e.g. "model.onnx", "onnx/model.onnx", "inference.onnx").
	if len(inferredIndices) == 1 {
		variants[inferredIndices[0]].dtype = "f32"
	} else if len(inferredIndices) > 1 {
		// Check if exactly one of the un-suffixed files has a default stem like "model" or "inference".
		defaultCount := 0
		for _, idx := range inferredIndices {
			if isDefaultONNXStem(variants[idx].file) {
				defaultCount++
			}
		}
		for _, idx := range inferredIndices {
			if defaultCount == 1 && isDefaultONNXStem(variants[idx].file) {
				variants[idx].dtype = "f32"
			} else {
				stem := strings.TrimSuffix(path.Base(filepath.ToSlash(variants[idx].file)), ".onnx")
				variants[idx].dtype = strings.ToLower(stem)
			}
		}
	}

	sortModelVariants(variants)
	return variants
}

type onnxFileEntry struct {
	name string
	size int64
}

func fileInfoSize(fi *hub.FileInfo) int64 {
	if fi == nil {
		return 0
	}
	if fi.Size > 0 {
		return fi.Size
	}
	if fi.LFS != nil {
		return fi.LFS.Size
	}
	return 0
}

// discoverModelVariants inspects repo metadata to discover all loadable model versions
// (SafeTensors and/or ONNX) without downloading model weights.
func discoverModelVariants(repo *hub.Repo) ([]modelVariant, error) {
	var stFiles []string
	var stTotalSize int64
	var onnxFiles []onnxFileEntry
	var allInfos []*hub.FileInfo

	for fi, err := range repo.IterFileInfos() {
		if err != nil {
			return nil, fmt.Errorf("failed listing repository files for %q: %w", repo.ID, err)
		}
		allInfos = append(allInfos, fi)
		lower := strings.ToLower(fi.Name)
		if strings.HasSuffix(lower, ".safetensors") {
			stFiles = append(stFiles, fi.Name)
			stTotalSize += fileInfoSize(fi)
		} else if strings.HasSuffix(lower, ".onnx") {
			onnxFiles = append(onnxFiles, onnxFileEntry{
				name: fi.Name,
				size: fileInfoSize(fi),
			})
		}
	}

	// Add external ONNX data sidecar sizes (.onnx_data / .onnx.data) to their parent .onnx entry.
	for _, fi := range allInfos {
		dir := path.Dir(fi.Name)
		base := path.Base(fi.Name)
		for idx, entry := range onnxFiles {
			if path.Dir(entry.name) != dir {
				continue
			}
			onnxBase := path.Base(entry.name)
			if strings.HasPrefix(base, onnxBase+"_data") || strings.HasPrefix(base, onnxBase+".data") {
				onnxFiles[idx].size += fileInfoSize(fi)
			}
		}
	}

	var variants []modelVariant
	var stErr error
	stDTypes := make(map[string]bool)

	if len(stFiles) > 0 {
		stModel, err := classify.LoadModel(repo)
		if err == nil {
			stDType := canonicalDTypeFromGoMLX(stModel.DType())
			fileDesc := stFiles[0]
			if len(stFiles) > 1 {
				fileDesc = fmt.Sprintf("%d safetensors shards", len(stFiles))
			}
			variants = append(variants, modelVariant{
				dtype:   stDType,
				kind:    "safetensors",
				detail:  stModel.Config.ModelType,
				file:    fileDesc,
				size:    stTotalSize,
				stModel: stModel,
			})
			stDTypes[stDType] = true
		} else {
			stErr = err
		}
	}

	onnxVariants := parseONNXVariants(onnxFiles)
	for _, ov := range onnxVariants {
		// If SafeTensors already provides the same dtype (e.g. f32), prefer SafeTensors
		// unless the user explicitly overrides via -onnx_file.
		if stDTypes[ov.dtype] {
			continue
		}
		variants = append(variants, ov)
	}

	sortModelVariants(variants)

	if len(variants) == 0 {
		if stErr != nil {
			return nil, stErr
		}
		return nil, fmt.Errorf("no supported SafeTensors or .onnx model found in %q", repo.ID)
	}
	return variants, nil
}

func dtypeSortRank(dtype string) int {
	if idx := slices.Index(canonicalDTypeOrder, dtype); idx >= 0 {
		return idx
	}
	return len(canonicalDTypeOrder)
}

func sortModelVariants(variants []modelVariant) {
	slices.SortFunc(variants, func(a, b modelVariant) int {
		ra, rb := dtypeSortRank(a.dtype), dtypeSortRank(b.dtype)
		if ra != rb {
			return ra - rb
		}
		if a.dtype != b.dtype {
			return strings.Compare(a.dtype, b.dtype)
		}
		if a.kind != b.kind {
			if a.kind == "safetensors" {
				return -1
			}
			return 1
		}
		return strings.Compare(a.file, b.file)
	})
}

// formatModelVariants renders a readable bulleted list of available model variants.
func formatModelVariants(variants []modelVariant) string {
	maxWidth := 0
	for _, v := range variants {
		if len(v.dtype) > maxWidth {
			maxWidth = len(v.dtype)
		}
	}
	var sb strings.Builder
	for _, v := range variants {
		fmt.Fprintf(&sb, "  - %-*s  (%s: %s", maxWidth, v.dtype, v.kind, v.detail)
		if v.size > 0 {
			fmt.Fprintf(&sb, ", %s", humanize.Bytes(v.size))
		}
		sb.WriteString(")")
		if len(v.aliases) > 0 {
			fmt.Fprintf(&sb, " [alias: %s]", strings.Join(v.aliases, ", "))
		}
		sb.WriteByte('\n')
	}
	return strings.TrimRight(sb.String(), "\n")
}

// variantMatchesDType checks whether v matches the user's requested dtype string.
// Returns (matched, exact), where exact is true for direct dtype matches and false for alias matches.
func variantMatchesDType(v modelVariant, requested string) (matched bool, exact bool) {
	reqLower := strings.ToLower(strings.TrimSpace(requested))
	if reqLower == "" {
		return false, false
	}
	if strings.EqualFold(v.dtype, reqLower) {
		return true, true
	}
	for _, alias := range v.aliases {
		if strings.EqualFold(alias, reqLower) {
			return true, false
		}
	}
	if norm, ok := normalizeDTypeToken(reqLower); ok {
		if strings.EqualFold(v.dtype, norm) {
			return true, true
		}
		for _, alias := range v.aliases {
			if strings.EqualFold(alias, norm) {
				return true, false
			}
		}
	}
	return false, false
}

// selectModelVariant chooses a single modelVariant from variants according to requestedDType.
//
//   - If requestedDType is empty and len(variants) == 1, that single variant is returned.
//   - If requestedDType is empty and len(variants) > 1, an error listing all recognized
//     versions is returned so the user must choose explicitly.
//   - If requestedDType is non-empty, the uniquely matching variant is returned (or an error
//     listing all recognized versions if zero or multiple match).
func selectModelVariant(repoID string, variants []modelVariant, requestedDType string) (modelVariant, error) {
	if len(variants) == 0 {
		return modelVariant{}, fmt.Errorf("no supported SafeTensors or .onnx model found in %q", repoID)
	}

	req := strings.TrimSpace(requestedDType)
	if req == "" {
		if len(variants) == 1 {
			return variants[0], nil
		}
		return modelVariant{}, fmt.Errorf(
			"repository %q provides %d data type versions; please choose one with -dtype=<version> (or -model=%s:<version>, or -onnx_file=<path>):\n%s",
			repoID, len(variants), repoID, formatModelVariants(variants))
	}

	var exactMatches, aliasMatches []modelVariant
	for _, v := range variants {
		if matched, exact := variantMatchesDType(v, req); matched {
			if exact {
				exactMatches = append(exactMatches, v)
			} else {
				aliasMatches = append(aliasMatches, v)
			}
		}
	}

	matches := exactMatches
	if len(matches) == 0 {
		matches = aliasMatches
	}

	if len(matches) == 1 {
		return matches[0], nil
	}
	if len(matches) > 1 {
		return modelVariant{}, fmt.Errorf(
			"data type %q is ambiguous in %q (%d matching files); specify -onnx_file=<path> to disambiguate:\n%s",
			req, repoID, len(matches), formatModelVariants(matches))
	}
	return modelVariant{}, fmt.Errorf(
		"data type %q is not available in %q; available data type versions:\n%s",
		req, repoID, formatModelVariants(variants))
}

// resolveRequestedDType reconciles -dtype and any inline :variant on -model.
func resolveRequestedDType(flagDType, repoVariant, flagONNXFile string) (string, error) {
	flagDType = strings.TrimSpace(flagDType)
	repoVariant = strings.TrimSpace(repoVariant)
	flagONNXFile = strings.TrimSpace(flagONNXFile)

	if flagONNXFile != "" {
		if flagDType != "" || repoVariant != "" {
			return "", fmt.Errorf("-onnx_file (%q) cannot be combined with -dtype or a :variant suffix", flagONNXFile)
		}
		return "", nil
	}
	if flagDType != "" && repoVariant != "" {
		n1, ok1 := normalizeDTypeToken(flagDType)
		n2, ok2 := normalizeDTypeToken(repoVariant)
		same := strings.EqualFold(flagDType, repoVariant) || (ok1 && ok2 && n1 == n2)
		if !same {
			return "", fmt.Errorf("conflicting data types specified: -dtype=%q vs model variant %q", flagDType, repoVariant)
		}
		return flagDType, nil
	}
	if flagDType != "" {
		return flagDType, nil
	}
	return repoVariant, nil
}
